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
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("inplace", [False, True])
def test_inductor_lowering_bit_identity(device, fmt, dtype, inplace):
    torch._dynamo.reset()
    x = _special_and_random(device, dtype)
    q = Quant(fmt, inplace=inplace)
    if inplace:

        def fn(t):
            y = t.clone()
            q(y)
            return y

    else:
        fn = q

    compiled = torch.compile(fn, fullgraph=True)
    got = compiled(x)
    want = fn(x)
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
def test_inductor_fallback_non_rne_and_fp64(device):
    x32 = torch.randn(256, device=device, dtype=torch.float32)
    q_ru = Quant(OFP8_E4M3, RoundMode.RU)
    _assert_same_bits(torch.compile(q_ru, fullgraph=True)(x32), q_ru(x32))

    x64 = torch.randn(256, device=device, dtype=torch.float64)
    q64 = Quant(BinaryK(8, 4, saturation=SaturationMode.SAT_FINITE))
    assert torch.equal(
        torch.compile(q64, fullgraph=True)(x64).view(torch.int64),
        q64(x64).view(torch.int64),
    )
