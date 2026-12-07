"""CUDA's register-blocked GEMM, GEMV and conv kernels against the CPU, word for
word, at shapes past their launch gates.

Each fast kernel ``cuda/gemm_backend.h`` dispatches to takes a call only when
the call is large enough (a tile count, or ``M * N * batch >= 16384``); a
smaller call runs the 16x16 ``custom_matmul_kernel``, so a test at small shapes
holds that kernel to the CPU, not the fast one. Every case here is sized past
the gates, and checks through ``torch.profiler`` that the kernel it names ran:
a gate that moves fails the test instead of leaving a kernel untested.

The layouts cover the kernels' load paths: partial tiles, float4 loads (K, N
and the strides multiples of 4, 16-byte aligned), transposed operands, views
one element off a 16-byte boundary (the scalar fallback), a batch with a
broadcast operand, and float16 / bfloat16 storage.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from mptorch import (
    MXFP8_E4M3,
    AccumulateAlgorithm,
    BinaryK,
    FixedPoint,
    Overflow,
    RoundMode,
    SaturationMode,
    SuperFP,
)
from mptorch.quant import BlockMac, FusedMac, GemmFormats, QConv2d, SplitMac, qmatmul
from tests.markers import cuda_devices

SAT = SaturationMode.SAT_FINITE
BLOCK = AccumulateAlgorithm.BLOCK
RNE, RNA, RU, RD, RZ, RO = (
    RoundMode.RNE,
    RoundMode.RNA,
    RoundMode.RU,
    RoundMode.RD,
    RoundMode.RZ,
    RoundMode.RO,
)

MUL = BinaryK(8, 4, saturation=SAT)
ACC = BinaryK(16, 11, saturation=SAT)
SFP_MUL = SuperFP(3, 4, 4, 7, saturation=SAT)
SFP_ACC = SuperFP(7, 5, 8, 15, saturation=SAT)
FX_MUL = FixedPoint(8, 4)
FX_ACC = FixedPoint(16, 8)


def _same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    """Equal words, NaNs compared by position only (CUDA's NaN is canonical)."""
    got, want = got.detach().cpu().contiguous(), want.detach().cpu().contiguous()
    assert got.shape == want.shape and got.dtype == want.dtype
    nan_g, nan_w = got.isnan(), want.isnan()
    assert torch.equal(nan_g, nan_w), "NaN positions differ"
    iv = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16}
    g, w = got.view(iv[got.dtype])[~nan_g], want.view(iv[want.dtype])[~nan_w]
    differ = (g != w).sum().item()
    assert differ == 0, f"{differ} of {g.numel()} words differ"


def _kernels(fn: Callable[[], Any]) -> set[str] | None:
    """The unqualified names of the CUDA kernels ``fn`` launches, or ``None``
    when the profiler records no CUDA activity at all (no CUPTI tracing)."""
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = set()
    for event in prof.events():
        if event.device_type.name != "CUDA":
            continue
        name = event.name.replace("(anonymous namespace)::", "").removeprefix("void ")
        names.add(name.split("<")[0].split("(")[0].split("::")[-1])
    return names or None


def _reference(fn: Callable[[], Any], dtype: torch.dtype) -> Any:
    """The CPU result, or a skip when a narrower storage dtype cannot hold the
    mac's formats (the storage rule's refusal, a ValueError on every device)."""
    try:
        return fn()
    except ValueError as e:
        if dtype is torch.float32:
            raise
        pytest.skip(f"{dtype} cannot store the result: {e}")


def _assert_ran(ran: set[str] | None, kernel: str) -> None:
    if ran is not None:
        assert kernel in ran, f"{kernel} did not run; ran {sorted(ran)}"


def _data(shape: tuple[int, ...], kind: str, gen: torch.Generator) -> torch.Tensor:
    """``normal``: moderate values. ``wide``: magnitudes over 2^-24 .. 2^24, so
    the formats overflow, saturate and go subnormal. ``specials``: ``wide``
    with infinities, NaNs, signed zeros and binary32 subnormals in the first
    rows (of A) and columns (of B) only, so most outputs stay finite."""
    x = torch.randn(shape, generator=gen)
    if kind == "normal":
        return x * 0.5
    x = x * torch.exp2(torch.randint(-24, 25, shape, generator=gen).float())
    if kind == "specials":
        specials = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), 0.0, -0.0, 1e-40, -3e-39, 1e30]
        )
        flat = x.view(-1, shape[-1])
        flat[:2, : specials.numel()] = specials
    return x


# (id, mac, the kernel an above-gate float32 call runs)
_GEMMS: list[tuple[str, Any, str]] = [
    ("carrier", FusedMac(None), "carrier_sgemm_dense_kernel"),
    ("binaryK_split_rne", SplitMac(MUL, ACC), "fast_rne_binaryK_split_kernel"),
    ("binaryK_split_rne_noacc", SplitMac(MUL, None), "fast_rne_binaryK_split_kernel"),
    ("binaryK_fused_rne", FusedMac(ACC), "fast_rne_binaryK_fused_kernel"),
    *[
        (
            f"binaryK_split_{rm.name}",
            SplitMac(MUL, ACC, rounding=rm),
            "regblock_binaryK_split_kernel",
        )
        for rm in (RNA, RU, RD, RZ, RO)
    ],
    *[
        (f"binaryK_fused_{rm.name}", FusedMac(ACC, rounding=rm), "regblock_binaryK_fused_kernel")
        for rm in (RNA, RU, RD, RZ, RO)
    ],
    ("superfp_split_rne", SplitMac(SFP_MUL, SFP_ACC), "fast_rne_superfp_split_kernel"),
    ("superfp_split_rne_noacc", SplitMac(SFP_MUL, None), "fast_rne_superfp_split_kernel"),
    ("superfp_fused_rne", FusedMac(SFP_ACC), "fast_rne_superfp_fused_kernel"),
    *[
        (
            f"fixedpoint_split_{rm.name}",
            SplitMac(FX_MUL, FX_ACC, rounding=rm),
            "fast_fixedpoint_split_kernel",
        )
        for rm in (RNE, RU, RD, RZ)
    ],
    *[
        (
            f"fixedpoint_fused_{rm.name}",
            FusedMac(FX_ACC, rounding=rm),
            "regblock_fixedpoint_int_fused_kernel",
        )
        for rm in (RNE, RNA, RU, RD, RZ, RO)
    ],
    *[
        (
            f"fixedpoint_fused_wrap_{rm.name}",
            FusedMac(FX_ACC, rounding=rm, overflow=Overflow.WRAP),
            "regblock_fixedpoint_int_fused_kernel",
        )
        for rm in (RNE, RD, RO)
    ],
    *[
        (
            f"carrier_block{bs}_{'none' if outer is None else type(outer).__name__}_{rm.name}",
            FusedMac(None, accumulate_algorithm=BLOCK, block_size=bs, outer=outer, rounding=rm),
            "carrier_sgemm_block_acc_kernel",
        )
        for bs, outer, rm in (
            (16, ACC, RNE),
            (32, ACC, RD),
            (64, ACC, RU),
            (32, ACC, RO),
            (32, None, RNE),
            (16, SFP_ACC, RNE),
            (64, SFP_ACC, RZ),
        )
    ],
    ("block_carrier", BlockMac(MXFP8_E4M3), "carrier_sgemm_block_kernel"),
    ("block_carrier_fused", BlockMac(MXFP8_E4M3, fused=True), "carrier_sgemm_block_kernel"),
    ("block_acc", BlockMac(MXFP8_E4M3, acc=ACC), "fast_rne_block_binaryK_kernel"),
    (
        "block_acc_fused",
        BlockMac(MXFP8_E4M3, acc=ACC, fused=True),
        "fast_rne_block_binaryK_kernel",
    ),
    *[
        (
            f"block_blockalg{bs}{'_fused' if fused else ''}",
            BlockMac(MXFP8_E4M3, accumulate_algorithm=BLOCK, block_size=bs, outer=ACC, fused=fused),
            "carrier_sgemm_block_acc_block_kernel",
        )
        for bs, fused in ((32, False), (64, True))
    ],
]


def _operands(layout: str, gen: torch.Generator, data: str) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU operands for one layout; every layout clears every gate."""
    if layout == "partial":  # partial tiles in M and N, K % 4 != 0: scalar loads
        return _data((131, 67), data, gen), _data((67, 129), data, gen)
    if layout == "vec4":  # K, N, strides multiples of 4: float4 loads and stores
        return _data((192, 96), data, gen), _data((96, 160), data, gen)
    if layout == "transposed":  # transposed contiguous operands: the kernels' trans flags
        return _data((68, 131), data, gen).T, _data((129, 68), data, gen).T
    if layout == "batched":  # a batch whose A is broadcast
        a = _data((1, 75, 68), data, gen).expand(3, 75, 68)
        return a, _data((3, 68, 80), data, gen)
    if layout in ("float16", "bfloat16"):
        dtype = getattr(torch, layout)
        return _data((131, 68), data, gen).to(dtype), _data((68, 129), data, gen).to(dtype)
    raise AssertionError(layout)


def _misaligned(t: torch.Tensor) -> torch.Tensor:
    """A copy of ``t`` on the device whose storage starts one element past a
    16-byte boundary, so the float4 loads fall back to scalar ones."""
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device="cuda")
    view = buf[1:].view(t.shape)
    view.copy_(t)
    assert view.data_ptr() % 16 != 0
    return view


_LAYOUTS = [
    *[pytest.param("partial", d, id=f"partial-{d}") for d in ("normal", "wide", "specials")],
    pytest.param("vec4", "wide", id="vec4"),
    pytest.param("transposed", "wide", id="transposed"),
    pytest.param("misaligned", "wide", id="misaligned"),
    pytest.param("batched", "wide", id="batched"),
    pytest.param("float16", "normal", id="float16"),
    pytest.param("bfloat16", "wide", id="bfloat16"),
]


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("layout,data", _LAYOUTS)
@pytest.mark.parametrize("name,mac,kernel", _GEMMS, ids=[g[0] for g in _GEMMS])
def test_gemm_kernel_is_the_cpus(device, name, mac, kernel, layout, data):
    gen = torch.Generator().manual_seed(sum(map(ord, name + layout + data)))
    a, b = _operands("vec4" if layout == "misaligned" else layout, gen, data)
    formats = GemmFormats(fwd_mac=mac)
    want = _reference(lambda: qmatmul(a, b, formats=formats), a.dtype)
    if layout == "misaligned":
        a_dev, b_dev = _misaligned(a), _misaligned(b)
    else:
        a_dev, b_dev = a.to(device), b.to(device)
    out: list[torch.Tensor] = []
    ran = _kernels(lambda: out.append(qmatmul(a_dev, b_dev, formats=formats)))
    _assert_ran(ran, kernel)
    _same_bits(out[0], want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "name,mac,kernel",
    [
        ("carrier", FusedMac(None), "carrier_sgemm_dense_kernel"),
        ("block_carrier", BlockMac(MXFP8_E4M3), "carrier_sgemm_block_kernel"),
    ],
)
def test_the_128_tile_is_the_cpus(device, name, mac, kernel):
    """The carrier kernels' 128 x 128 tile, taken from 24 tiles of 128."""
    gen = torch.Generator().manual_seed(17)
    a, b = _data((650, 40), "wide", gen), _data((40, 645), "wide", gen)
    formats = GemmFormats(fwd_mac=mac)
    want = qmatmul(a, b, formats=formats)
    out: list[torch.Tensor] = []
    ran = _kernels(lambda: out.append(qmatmul(a.to(device), b.to(device), formats=formats)))
    _assert_ran(ran, kernel)
    _same_bits(out[0], want)


_GEMV = [
    ("carrier", FusedMac(None)),
    ("binaryK_split_rne", SplitMac(MUL, ACC)),
    ("binaryK_fused_rne", FusedMac(ACC)),
    ("binaryK_fused_rd", FusedMac(ACC, rounding=RD)),
    ("superfp_split_rne", SplitMac(SFP_MUL, SFP_ACC)),
    ("superfp_fused_rne", FusedMac(SFP_ACC)),
    ("fixedpoint_split_rne", SplitMac(FX_MUL, FX_ACC)),
    ("fixedpoint_split_rz", SplitMac(FX_MUL, FX_ACC, rounding=RZ)),
]


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("data", ["wide", "specials"])
@pytest.mark.parametrize("name,mac", _GEMV, ids=[g[0] for g in _GEMV])
def test_gemv_is_the_cpus(device, name, mac, data):
    """M == 1 runs the GEMV kernel whatever its size."""
    gen = torch.Generator().manual_seed(sum(map(ord, name + data)))
    a, b = _data((1, 301), data, gen), _data((301, 700), data, gen)
    formats = GemmFormats(fwd_mac=mac)
    want = qmatmul(a, b, formats=formats)
    out: list[torch.Tensor] = []
    ran = _kernels(lambda: out.append(qmatmul(a.to(device), b.to(device), formats=formats)))
    _assert_ran(ran, "gemv_m1_nb_kernel")
    _same_bits(out[0], want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("rounding", [RoundMode.SR, RoundMode.SR_C])
def test_stochastic_rounding_keeps_the_16x16_kernel(device, rounding):
    """No fast kernel draws: an above-gate SR call runs the 16x16 kernel.

    CUDA draws from its own generator, so its words are not the CPU's. They
    repeat under a repeated seed, and lie between the RD and RU runs: every
    step's rounding lies between those modes' roundings of the same value,
    and they are monotone, so by induction on the steps so does each sum.
    """
    gen = torch.Generator().manual_seed(23)
    a, b = _data((131, 67), "normal", gen).to(device), _data((67, 129), "normal", gen).to(device)
    mul, acc = (
        BinaryK(8, 4, saturation=SAT, prng_bits=8),
        BinaryK(16, 11, saturation=SAT, prng_bits=8),
    )

    def run(rm: RoundMode) -> torch.Tensor:
        return qmatmul(a, b, formats=GemmFormats(fwd_mac=SplitMac(mul, acc, rounding=rm)))

    torch.cuda.manual_seed(5)
    out: list[torch.Tensor] = []
    ran = _kernels(lambda: out.append(run(rounding)))
    _assert_ran(ran, "custom_matmul_kernel")
    torch.cuda.manual_seed(5)
    _same_bits(run(rounding), out[0])
    low, high = run(RD), run(RU)
    assert bool((low <= out[0]).all()) and bool((out[0] <= high).all())
    assert bool((low < high).any())


_CONVS = [
    ("carrier", FusedMac(None), "carrier_sgemm_conv_kernel"),
    ("binaryK_split_rne", SplitMac(MUL, ACC), "fast_conv_step_kernel"),
    ("binaryK_split_rne_noacc", SplitMac(MUL, None), "fast_conv_step_kernel"),
    ("binaryK_fused_rne", FusedMac(ACC), "fast_conv_step_kernel"),
    ("superfp_split_rne", SplitMac(SFP_MUL, SFP_ACC), "fast_conv_step_kernel"),
    ("superfp_fused_rne", FusedMac(SFP_ACC), "fast_conv_step_kernel"),
    ("fixedpoint_split_rne", SplitMac(FX_MUL, FX_ACC), "fast_conv_step_kernel"),
    ("fixedpoint_split_rd", SplitMac(FX_MUL, FX_ACC, rounding=RD), "fast_conv_step_kernel"),
]


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "geometry",
    [
        pytest.param(dict(kernel_size=3, padding=1, groups=1), id="3x3"),
        pytest.param(
            dict(kernel_size=(3, 5), stride=(2, 1), dilation=(1, 2), padding=(1, 2), groups=2),
            id="strided-grouped",
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name,mac,kernel", _CONVS, ids=[c[0] for c in _CONVS])
def test_conv_kernel_is_the_cpus(device, name, mac, kernel, geometry, dtype):
    """Forward and both gradients of a QConv2d whose passes clear the gates."""
    torch.manual_seed(sum(map(ord, name)))
    formats = GemmFormats(fwd_mac=mac, igrad_mac=mac, wgrad_mac=mac)
    conv = QConv2d(16, 64, bias=True, formats=formats, **geometry).to(dtype)
    conv_dev = QConv2d(16, 64, bias=True, formats=formats, **geometry).to(device, dtype)
    conv_dev.load_state_dict(conv.state_dict())
    x = (torch.randn(4, 16, 18, 18) * 0.5).to(dtype).requires_grad_()
    x_dev = x.detach().to(device).requires_grad_()
    g = (torch.randn(_reference(lambda: conv(x), dtype).shape) * 0.5).to(dtype)

    y = _reference(lambda: conv(x), dtype)
    y.backward(g)
    out: list[torch.Tensor] = []

    def run() -> None:
        y_dev = conv_dev(x_dev)
        y_dev.backward(g.to(device))
        out.append(y_dev)

    ran = _kernels(run)
    _assert_ran(ran, kernel)
    _same_bits(out[0], y)
    assert x.grad is not None and x_dev.grad is not None
    _same_bits(x_dev.grad, x.grad)
    assert conv.weight.grad is not None and conv_dev.weight.grad is not None
    _same_bits(conv_dev.weight.grad, conv.weight.grad)
