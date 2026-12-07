"""Bit-for-bit parity and fusion tests for TorchInductor quantizer lowerings."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from mptorch import (
    OCP_E2M1,
    OFP8_E4M3,
    OFP8_E5M2,
    BinaryK,
    Domain,
    FixedPoint,
    RoundMode,
    SaturationMode,
    SubnormalsMode,
    SuperFP,
)
from mptorch.quant import Quant
from tests.markers import cuda_devices

_INT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
}

FORMATS = [
    pytest.param(BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE), id="binaryK_sat"),
    pytest.param(
        BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_NONE, domain=Domain.EXTENDED),
        id="binaryK_nonsat_ext",
    ),
    pytest.param(
        BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_NONE, domain=Domain.FINITE),
        id="binaryK_nonsat_fin",
    ),
    pytest.param(
        BinaryK(8, 4, is_signed=False, saturation=SaturationMode.SAT_FINITE),
        id="binaryK_unsigned",
    ),
    pytest.param(BinaryK(14, 8), id="binary14p8"),
    pytest.param(OFP8_E4M3, id="ocp_e4m3_sat"),
    pytest.param(
        dataclasses.replace(OFP8_E4M3, saturation=SaturationMode.SAT_NONE, domain=Domain.FINITE),
        id="ocp_e4m3_nonsat",
    ),
    pytest.param(OFP8_E5M2, id="ocp_e5m2_nonsat"),
    pytest.param(
        dataclasses.replace(OFP8_E5M2, saturation=SaturationMode.SAT_FINITE, domain=Domain.FINITE),
        id="ocp_e5m2_sat",
    ),
    pytest.param(OCP_E2M1, id="ocp_e2m1"),
    pytest.param(
        BinaryK(
            8,
            4,
            bias=7,
            saturation=SaturationMode.SAT_FINITE,
            subnormals=SubnormalsMode.NORMALS,
        ),
        id="binaryK_normals",
    ),
    pytest.param(
        BinaryK(
            8,
            4,
            bias=7,
            saturation=SaturationMode.SAT_FINITE,
            subnormals=SubnormalsMode.EXTENDED_NORMALS,
        ),
        id="binaryK_ext_normals",
    ),
    pytest.param(
        SuperFP(3, 4, 4, 7, saturation=SaturationMode.SAT_FINITE),
        id="superfp_sat",
    ),
    pytest.param(
        SuperFP(3, 4, 4, 7, is_signed=False, saturation=SaturationMode.SAT_FINITE),
        id="superfp_unsigned",
    ),
    pytest.param(FixedPoint(8, 5), id="fixedpoint_signed"),
    pytest.param(FixedPoint(8, 5, is_signed=False), id="fixedpoint_unsigned"),
]


def _special_and_random(device: str, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(9)
    vals = torch.randn(4096, device=device, dtype=torch.float32) * 100.0
    special = torch.tensor(
        [
            0.0,
            -0.0,
            1e-38,
            -1e-38,
            2.0**-10,
            -(2.0**-10),
            448.0,
            -448.0,
            464.0,
            -464.0,
            57344.0,
            -57344.0,
            61440.0,
            -61440.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        device=device,
        dtype=torch.float32,
    )
    return torch.cat([vals, special]).to(dtype)


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    iv = _INT_VIEW[got.dtype]
    assert torch.equal(got.contiguous().view(iv), want.contiguous().view(iv)), (
        f"Bit mismatch for {got.dtype}"
    )


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("inplace", [False, True])
def test_inductor_lowering_bit_identity(device, dtype, inplace):
    """Every lowered RNE format matches eager bit-for-bit across dtypes and in-place,
    bundled into one compiled graph per (dtype, inplace) to avoid 96 cold compiles."""
    torch._dynamo.reset()
    x = _special_and_random(device, dtype)
    quants = [Quant(p.values[0], inplace=inplace) for p in FORMATS]  # ty: ignore[invalid-argument-type]
    if inplace:

        def fn(t):
            outs = []
            for q in quants:
                y = t.clone()
                q(y)
                outs.append(y)
            return tuple(outs)

    else:

        def fn(t):
            return tuple(q(t) for q in quants)

    compiled = torch.compile(fn, fullgraph=True)
    gots = compiled(x)
    wants = fn(x)
    for got, want in zip(gots, wants, strict=True):
        _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
def test_inductor_fuses_pointwise_and_quant(device):
    """Compiled exp + Quant should fuse into Inductor Triton with no C++ fallback."""
    from torch.profiler import ProfilerActivity

    q = Quant(BinaryK(14, 8))

    def fn(x):
        return q(torch.exp(x - x.amax(dim=-1, keepdim=True)))

    compiled = torch.compile(fn, fullgraph=True)
    x = torch.randn(16, 1024, device=device, dtype=torch.float32)
    got = compiled(x)
    want = fn(x)
    _assert_same_bits(got, want)

    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        _ = compiled(x)
    torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages()]
    assert not any("mptorch::binaryK_quant" in n for n in names), (
        f"Expected Inductor to fuse binaryK_quant, but saw fallback in {names}"
    )


@pytest.mark.parametrize("device", cuda_devices)
def test_inductor_directed_and_superfp_bit_identity(device):
    """All lowered directed BinaryK/OCPFloat/FixedPoint modes match eager bit-for-bit."""
    torch._dynamo.reset()
    x = _special_and_random(device, torch.float32)
    quants = [
        Quant(OFP8_E4M3, RoundMode.RNA),
        Quant(OFP8_E4M3, RoundMode.RU),
        Quant(OFP8_E4M3, RoundMode.RD),
        Quant(OFP8_E4M3, RoundMode.RZ),
        Quant(OFP8_E4M3, RoundMode.RO),
        Quant(OFP8_E5M2, RoundMode.RU),
        Quant(BinaryK(8, 4, is_signed=False, saturation=SaturationMode.SAT_FINITE), RoundMode.RD),
        Quant(
            BinaryK(
                8,
                4,
                bias=7,
                saturation=SaturationMode.SAT_FINITE,
                subnormals=SubnormalsMode.NORMALS,
            ),
            RoundMode.RU,
        ),
        Quant(FixedPoint(8, 5), RoundMode.RU),
        Quant(FixedPoint(8, 5), RoundMode.RD),
        Quant(FixedPoint(8, 5), RoundMode.RZ),
        Quant(FixedPoint(8, 5, is_signed=False), RoundMode.RZ),
    ]

    def fn(t):
        return tuple(q(t) for q in quants)

    compiled = torch.compile(fn, fullgraph=True)
    for got, want in zip(compiled(x), fn(x), strict=True):
        _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
def test_inductor_fuses_superfp_and_directed_no_fallback(device):
    """SuperFP RNE and directed FixedPoint/OCPFloat should fuse with no C++ fallback."""
    from torch.profiler import ProfilerActivity

    x = torch.randn(16, 1024, device=device, dtype=torch.float32)
    cases = [
        (
            Quant(SuperFP(3, 4, 4, 7, saturation=SaturationMode.SAT_FINITE)),
            "mptorch::superfp_quant",
        ),
        (Quant(OFP8_E4M3, RoundMode.RU), "mptorch::ocp_quant"),
        (Quant(FixedPoint(8, 5), RoundMode.RD), "mptorch::fixedpoint_quant"),
    ]
    for q, op_name in cases:
        torch._dynamo.reset()

        def fn(t, _q=q):
            # Single addition (not a*b+c) so bit-identity does not depend on
            # Inductor contracting user arithmetic into an FMA.
            return _q(t + 0.5)

        compiled = torch.compile(fn, fullgraph=True)
        _assert_same_bits(compiled(x), fn(x))
        with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            _ = compiled(x)
        torch.cuda.synchronize()
        names = [e.key for e in p.key_averages()]
        assert not any(op_name in n for n in names), (
            f"Expected Inductor to fuse {op_name}, but saw fallback in {names}"
        )


@pytest.mark.parametrize("device", cuda_devices)
def test_inductor_fallback_sr_and_fp64(device):
    x32 = torch.randn(256, device=device, dtype=torch.float32)
    q_sr = Quant(BinaryK(8, 4, saturation=SaturationMode.SAT_FINITE), RoundMode.SR, prng_bits=8)
    # Deterministic check: just ensure it compiles and runs without error
    out = torch.compile(q_sr, fullgraph=True)(x32)
    assert out.shape == x32.shape

    x64 = torch.randn(256, device=device, dtype=torch.float64)
    q64 = Quant(BinaryK(8, 4, saturation=SaturationMode.SAT_FINITE))
    assert torch.equal(
        torch.compile(q64, fullgraph=True)(x64).view(torch.int64),
        q64(x64).view(torch.int64),
    )


@pytest.mark.parametrize("device", cuda_devices)
def test_every_saturation_code_lowers_as_the_kernels_decode_it(device):
    """A raw op call carries any saturation code, including the pairs the
    format classes normalize away (code 5, SatPropagate in the finite domain,
    which the kernels decode as SatFinite: ``common/modes.h``'s
    ``saturation_of``). Compiled must match eager for each, in every lowered
    mode."""
    torch._dynamo.reset()
    x = _special_and_random(device, torch.float32)
    ops = torch.ops.mptorch
    codes = (0, 1, 2, 4, 5, 6)
    binary_modes = [RoundMode.RNE, RoundMode.RNA, RoundMode.RU, RoundMode.RD, RoundMode.RZ]

    def fn(t):
        outs = []
        for code in codes:
            for rm in binary_modes:
                outs.append(ops.binaryK_quant(t, 8, 4, 7, 0, True, rm.value, code, 0))
            outs.append(ops.superfp_quant(t, 3, 4, 4, 7, 0, True, RoundMode.RNE.value, code))
            outs.append(ops.ocp_quant(t, 3, 4, 7, 1, 0, RoundMode.RNE.value, code, True))
        return tuple(outs)

    want = fn(x)
    got = torch.compile(fn, fullgraph=True)(x)
    labels = [
        f"code {code} {kind}"
        for code in codes
        for kind in [f"binaryK {rm.name}" for rm in binary_modes] + ["superfp", "ocp"]
    ]
    moved = [
        lab
        for lab, g, w in zip(labels, got, want, strict=True)
        if not torch.equal(g.view(torch.int32), w.view(torch.int32))
    ]
    assert not moved, f"compiled differs from eager: {moved}"
