"""Bit-for-bit parity, VRAM, opcheck, and compile tests for fused Triton load-quantize GEMM."""

from __future__ import annotations

import pytest
import torch

from mptorch import (
    OCP_E2M1,
    OFP8_E4M3,
    OFP8_E5M2,
    BinaryK,
    FixedPoint,
    RoundMode,
    SaturationMode,
    SuperFP,
)
from mptorch.quant import FusedMac, GemmFormats, QLinear, QMatmul, Quant
from tests.markers import cuda_devices

triton = pytest.importorskip("triton")

SAT = SaturationMode.SAT_FINITE

_INT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
}

FAMILIES = [
    pytest.param(BinaryK(8, 4, saturation=SAT), id="binaryK_e4m3"),
    pytest.param(OFP8_E4M3, id="ocp_e4m3"),
    pytest.param(OFP8_E5M2, id="ocp_e5m2"),
    pytest.param(OCP_E2M1, id="ocp_e2m1"),
    pytest.param(FixedPoint(8, 5), id="fixedpoint"),
    pytest.param(SuperFP(3, 4, 2, 7, saturation=SAT), id="superfp"),
]


def _assert_bit_equal(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype is want.dtype
    assert got.shape == want.shape
    iv = _INT_VIEW[got.dtype]
    assert torch.equal(got.contiguous().view(iv), want.contiguous().view(iv)), (
        f"Bit mismatch: max_abs={(got - want).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("device", cuda_devices)
def test_opcheck_triton_fused_quant_gemm(device):
    from mptorch.quant._triton.casts import encode_rne_slot
    from mptorch.quant._triton.fused_gemm import _triton_fused_quant_gemm_op

    enc_a = encode_rne_slot(Quant(OFP8_E4M3))
    enc_b = encode_rne_slot(Quant(BinaryK(8, 4, saturation=SAT)))
    assert enc_a is not None and enc_b is not None
    a = torch.randn(2, 17, 37, device=device, dtype=torch.float32)
    b = torch.randn(2, 37, 23, device=device, dtype=torch.float32)
    bias = torch.randn(23, device=device, dtype=torch.float32)
    torch.library.opcheck(
        _triton_fused_quant_gemm_op,
        (a, b, bias, False, False, list(enc_a[0]), list(enc_a[1]), list(enc_b[0]), list(enc_b[1])),
    )


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("fmt", FAMILIES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_qlinear_inference_bit_identity(device, fmt, dtype, bias, monkeypatch):
    torch.manual_seed(17)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        input_quant=Quant(fmt),
        weight_quant=Quant(fmt),
    )
    layer = QLinear(137, 53, bias=bias, device=device, dtype=dtype, formats=gf)
    x = torch.randn(3, 19, 137, device=device, dtype=dtype) * 0.25

    with torch.no_grad():
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "1")
        got = layer(x)
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "0")
        want = layer(x)

    _assert_bit_equal(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("recompute_input", [False, True])
@pytest.mark.parametrize("recompute_weight", [False, True])
@pytest.mark.parametrize("compact_saved", [True, False])
def test_qlinear_training_fwd_bwd_bit_identity(
    device, recompute_input, recompute_weight, compact_saved, monkeypatch
):
    torch.manual_seed(23)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(BinaryK(8, 4, saturation=SAT)),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    fmt = gf.affine()
    fmt.recompute_input = recompute_input
    fmt.recompute_weight = recompute_weight
    fmt.compact_saved = compact_saved

    layer = QLinear(129, 73, bias=True, device=device, dtype=torch.float32, formats=fmt)
    x0 = torch.randn(2, 17, 129, device=device, dtype=torch.float32) * 0.2
    go = torch.randn(2, 17, 73, device=device, dtype=torch.float32) * 0.2

    results = []
    for flag in ("1", "0"):
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", flag)
        layer.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        y = layer(x)
        y.backward(go)
        assert x.grad is not None and layer.weight.grad is not None and layer.bias.grad is not None
        results.append(
            (y.detach(), x.grad.detach(), layer.weight.grad.detach(), layer.bias.grad.detach())
        )

    for g, w in zip(results[0], results[1], strict=True):
        _assert_bit_equal(g, w)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("recompute", [False, True])
def test_qmatmul_batched_fwd_bwd_bit_identity(device, recompute, monkeypatch):
    torch.manual_seed(31)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(FixedPoint(8, 5)),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    fmts = gf.matmul()
    fmts.recompute_a = recompute
    fmts.recompute_b = recompute
    mm = QMatmul(fmts)

    a0 = torch.randn(3, 19, 65, device=device, dtype=torch.float32) * 0.2
    b0 = torch.randn(1, 65, 41, device=device, dtype=torch.float32) * 0.2
    go = torch.randn(3, 19, 41, device=device, dtype=torch.float32) * 0.2

    results = []
    for flag in ("1", "0"):
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", flag)
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        y = mm(a, b)
        y.backward(go)
        assert a.grad is not None and b.grad is not None
        results.append((y.detach(), a.grad.detach(), b.grad.detach()))

    for g, w in zip(results[0], results[1], strict=True):
        _assert_bit_equal(g, w)


@pytest.mark.parametrize("device", cuda_devices)
def test_qlinear_fused_reduces_peak_vram_inference(device, monkeypatch):
    torch.manual_seed(7)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(OFP8_E4M3),
    )
    layer = QLinear(2048, 2048, bias=False, device=device, dtype=torch.float32, formats=gf)
    x = torch.randn(2048, 2048, device=device, dtype=torch.float32) * 0.1

    # Warmup autotune/allocators
    with torch.no_grad():
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "1")
        _ = layer(x)
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "0")
        _ = layer(x)
    torch.cuda.synchronize()

    peaks = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", flag)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        with torch.no_grad():
            y = layer(x)
        torch.cuda.synchronize()
        peaks[flag] = torch.cuda.max_memory_allocated(device) - base
        del y

    # Unfused allocates 2 extra operand buffers + output (~48 MiB);
    # fused allocates only the output buffer (~16 MiB).
    assert peaks["1"] < peaks["0"] * 0.6, (
        f"Expected fused peak extra VRAM ({peaks['1'] / 1e6:.1f} MB) << "
        f"unfused ({peaks['0'] / 1e6:.1f} MB)"
    )


@pytest.mark.parametrize("device", cuda_devices)
def test_qlinear_fused_torch_compile_fullgraph(device, monkeypatch):
    monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "1")
    torch.manual_seed(13)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(OFP8_E4M3),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    layer = QLinear(128, 64, bias=True, device=device, dtype=torch.float32, formats=gf)
    compiled = torch.compile(layer, fullgraph=True)

    x = torch.randn(32, 128, device=device, dtype=torch.float32, requires_grad=True)
    y_c = compiled(x)
    y_c.sum().backward()
    assert x.grad is not None and layer.weight.grad is not None
    gx_c, gw_c = x.grad.detach().clone(), layer.weight.grad.detach().clone()

    layer.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    y_e = layer(x2)
    y_e.sum().backward()
    assert x2.grad is not None and layer.weight.grad is not None

    _assert_bit_equal(y_c.detach(), y_e.detach())
    _assert_bit_equal(gx_c, x2.grad.detach())
    _assert_bit_equal(gw_c, layer.weight.grad.detach())


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "fmt,rm",
    [
        pytest.param(OFP8_E4M3, RoundMode.RNA, id="ocp_rna"),
        pytest.param(OFP8_E4M3, RoundMode.RU, id="ocp_ru"),
        pytest.param(OFP8_E4M3, RoundMode.RD, id="ocp_rd"),
        pytest.param(OFP8_E4M3, RoundMode.RZ, id="ocp_rz"),
        pytest.param(OFP8_E4M3, RoundMode.RO, id="ocp_ro"),
        pytest.param(FixedPoint(8, 4), RoundMode.RU, id="fp_ru"),
        pytest.param(FixedPoint(8, 4), RoundMode.RD, id="fp_rd"),
        pytest.param(FixedPoint(8, 4), RoundMode.RZ, id="fp_rz"),
    ],
)
def test_qlinear_fused_directed_rounding_bit_exact(device, fmt, rm, monkeypatch):
    torch.manual_seed(55)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        input_quant=Quant(fmt, rm),
        weight_quant=Quant(fmt, rm),
    )
    layer = QLinear(128, 64, bias=True, device=device, dtype=torch.float32, formats=gf)
    x = torch.randn(37, 128, device=device, dtype=torch.float32) * 0.5
    with torch.no_grad():
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "1")
        y_fused = layer(x)
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "0")
        y_ref = layer(x)
    _assert_bit_equal(y_fused, y_ref)


def _fused_kernel_ran(fn) -> bool | None:
    """Whether ``fn`` launched the fused Triton GEMM, or ``None`` when the
    profiler records no CUDA activity."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    return any("_fused_quant_gemm_kernel" in n for n in names) if names else None


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("layer_kind", ["linear", "matmul"])
@pytest.mark.parametrize("batched", [False, True])
def test_an_in_place_op_after_a_fused_layer(device, layer_kind, batched, monkeypatch):
    """The fused path returns a tensor autograd does not take for a view of a
    Function's output, so an in-place activation after the layer works and
    the gradients are the unfused path's, word for word."""
    q = Quant(BinaryK(8, 4, saturation=SAT))
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        input_quant=q,
        weight_quant=q,
        recompute_input=True,
        recompute_weight=True,
    )
    lead = (3,) if batched else ()
    torch.manual_seed(31)
    if layer_kind == "linear":
        layer = QLinear(137, 53, device=device, formats=gf)
        args = [torch.randn(*lead, 19, 137, device=device)]
    else:
        layer = QMatmul(formats=gf).to(device)
        args = [
            torch.randn(*lead, 19, 37, device=device),
            torch.randn(*lead, 37, 23, device=device),
        ]

    results = {}
    for fuse in ("1", "0"):
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", fuse)
        leaves = [t.detach().clone().requires_grad_() for t in args]
        if layer_kind == "linear":
            layer.zero_grad(set_to_none=True)
        out: list[torch.Tensor] = []

        def step(leaves=leaves, out=out) -> None:
            y = torch.relu_(layer(*leaves))
            y.sum().backward()
            out.append(y)

        ran = _fused_kernel_ran(step)
        if ran is not None:
            assert ran == (fuse == "1")
        grads = [t.grad for t in leaves]
        if isinstance(layer, QLinear):
            grads.append(layer.weight.grad)
        results[fuse] = (out[0].detach(), grads)
    (y1, g1), (y0, g0) = results["1"], results["0"]
    _assert_bit_equal(y1, y0)
    for a, b in zip(g1, g0, strict=True):
        assert a is not None and b is not None
        _assert_bit_equal(a, b)


def _config_ids():
    from mptorch.quant._triton.fused_gemm import _FUSED_GEMM_CONFIGS

    return [
        "x".join(str(c.kwargs[k]) for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
        + f"-s{c.num_stages}w{c.num_warps}"
        for c in _FUSED_GEMM_CONFIGS
    ]


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("config", range(len(_config_ids())), ids=_config_ids())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_autotune_config_gives_the_same_words(device, config, dtype, monkeypatch):
    """Each of the autotuner's tile schedules gives the unfused path's words.
    The suite's ``MPTORCH_TRITON_FAST_AUTOTUNE=1`` keeps only the last
    config, and a user's autotuning may pick any of them: ``tl.dot`` in IEEE
    float32 adds K in order whatever ``BLOCK_K`` is. The shape leaves a
    partial tile on every axis of every config."""
    from mptorch.quant._triton import fused_gemm

    cfg = fused_gemm._FUSED_GEMM_CONFIGS[config]
    monkeypatch.setattr(fused_gemm._fused_quant_gemm_kernel, "configs", [cfg])
    torch.manual_seed(23)
    gf = GemmFormats(
        fwd_mac=FusedMac(None),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(BinaryK(8, 4, saturation=SAT)),
    )
    layer = QLinear(137, 133, device=device, dtype=dtype, formats=gf)
    x = torch.randn(3, 45, 137, device=device, dtype=dtype) * 0.25

    with torch.no_grad():
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "1")
        out = []
        ran = _fused_kernel_ran(lambda: out.append(layer(x)))
        if ran is not None:
            assert ran
        monkeypatch.setenv("MPTORCH_TRITON_FUSE_GEMM", "0")
        want = layer(x)

    _assert_bit_equal(out[0], want)
