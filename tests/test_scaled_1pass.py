"""Bit-for-bit parity tests for 1-pass fused CUDA rowwise and blockwise ScaledQuant.

Compares ``ScaledQuant``'s single-pass CUDA dispatch against its unfused
reference (``_unfused_call``) across all four elementwise families, all four
storage dtypes, warp/CTA/block kernel paths, edge cases (zeros, NaNs, ±Inf,
non-contiguous inputs, odd block counts), deterministic and stochastic
rounding modes, and ``torch.compile(fullgraph=True)``.
"""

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
from mptorch.quant import ScaledQuant
from mptorch.quant.ops._checks import _call_carrier
from tests.markers import cuda_devices

SAT = SaturationMode.SAT_FINITE

FAMILIES = [
    pytest.param(BinaryK(8, 4, saturation=SAT), id="binaryK_e4m3"),
    pytest.param(SuperFP(3, 4, 2, 7, saturation=SAT), id="superfp"),
    pytest.param(FixedPoint(8, 5), id="fixedpoint"),
    pytest.param(OFP8_E4M3, id="ocp_e4m3"),
    pytest.param(OFP8_E5M2, id="ocp_e5m2"),
    pytest.param(OCP_E2M1, id="ocp_e2m1"),
]

_INT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype is want.dtype
    assert got.shape == want.shape
    nan_g = got.isnan()
    nan_w = want.isnan()
    assert torch.equal(nan_g, nan_w), "NaN mask mismatch"
    iv = _INT_VIEW[got.dtype]
    gb = got.contiguous().view(iv)[~nan_g]
    wb = want.contiguous().view(iv)[~nan_w]
    assert torch.equal(gb, wb), (
        f"Bit mismatch: {(gb != wb).sum().item()} / {gb.numel()} elements differ"
    )


def _seed_cuda(seed: int = 1234) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compare(sq: ScaledQuant, x: torch.Tensor, seed: int = 77) -> None:
    wide, _ = _call_carrier(sq.carrier, x.dtype)
    _seed_cuda(seed)
    got = sq(x)
    _seed_cuda(seed)
    want = sq._unfused_call(x, wide)
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("fmt", FAMILIES)
@pytest.mark.parametrize("cols", [1, 7, 32, 128, 129, 513, 1024, 2048, 4096, 4097, 8192, 16384])
def test_rowwise_widths_all_families(device, fmt, cols):
    torch.manual_seed(cols)
    x = torch.randn(11, cols, device=device, dtype=torch.float32) * 0.05
    sq = ScaledQuant(fmt, granularity="row")
    _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("cols", [8193, 50257])
def test_rowwise_wide_vocab_sizes(device, cols):
    torch.manual_seed(cols)
    x = torch.randn(4, cols, device=device, dtype=torch.float32) * 0.05
    for fmt in (OFP8_E4M3, BinaryK(8, 4, saturation=SAT), FixedPoint(8, 5)):
        sq = ScaledQuant(fmt, granularity="row")
        _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("fmt", FAMILIES)
@pytest.mark.parametrize(
    "block_size,cols",
    [
        (1, 17),
        (5, 23),
        (16, 48),
        (16, 53),
        (17, 51),
        (32, 128),
        (32, 137),
        (64, 192),
        (128, 256),
        (128, 300),
        (256, 512),
        (256, 600),
        (512, 1024),  # fallback above 256
    ],
)
def test_blockwise_sizes_all_families(device, fmt, block_size, cols):
    torch.manual_seed(block_size * 1000 + cols)
    # Odd row count so total_blocks can be odd (exercises half-warp mask safety)
    x = torch.randn(7, cols, device=device, dtype=torch.float32) * 0.02
    sq = ScaledQuant(fmt, granularity="block", block_size=block_size)
    _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("granularity,block_size", [("row", None), ("block", 32), ("block", 128)])
@pytest.mark.parametrize("pow2", [False, True])
@pytest.mark.parametrize("margin", [0, 1])
def test_dtypes_pow2_margin(device, dtype, granularity, block_size, pow2, margin):
    torch.manual_seed(42)
    # Exercise both warp (<=128) and CTA (>128) widths for rowwise, plus fp64 boundary
    for cols in (64, 300, 2048, 2049):
        x = (torch.randn(5, cols, dtype=torch.float64) * 0.03).to(dtype).to(device)
        for fmt in (BinaryK(8, 4, saturation=SAT), OFP8_E4M3, FixedPoint(8, 5)):
            sq = ScaledQuant(
                fmt,
                granularity=granularity,
                block_size=block_size,
                pow2=pow2,
                margin=margin,
            )
            _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "rounding",
    [
        RoundMode.RNE,
        RoundMode.RNA,
        RoundMode.RU,
        RoundMode.RD,
        RoundMode.RZ,
        RoundMode.RO,
        RoundMode.SR,
        RoundMode.SR_B,
        RoundMode.SR_C,
    ],
)
@pytest.mark.parametrize("granularity,block_size", [("row", None), ("block", 32)])
def test_all_rounding_modes(device, rounding, granularity, block_size):
    torch.manual_seed(11)
    x = torch.randn(9, 320, device=device, dtype=torch.float32) * 0.01
    for fmt in (
        BinaryK(8, 4, saturation=SAT, prng_bits=8),
        SuperFP(3, 4, 2, 7, saturation=SAT, prng_bits=8),
        FixedPoint(8, 5, prng_bits=8),
        OFP8_E4M3,
    ):
        prng = 8 if rounding.is_stochastic else None
        sq = ScaledQuant(
            fmt,
            rounding,
            granularity=granularity,
            block_size=block_size,
            prng_bits=prng,
        )
        _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("granularity,block_size", [("row", None), ("block", 16), ("block", 64)])
def test_special_values_zeros_inf_nan(device, granularity, block_size):
    x = torch.randn(8, 256, device=device, dtype=torch.float32) * 0.05
    x[0].zero_()  # all-zero row -> scale = 1
    x[1, 0] = float("nan")  # NaN propagates to amax -> scale = 1
    x[2, 13] = float("inf")  # +Inf -> scale = 1
    x[3, 19] = float("-inf")  # -Inf -> scale = 1
    x[4].fill_(1e-35)  # below eps floor
    x[5, 0] = -0.0  # signed zero
    x[6].fill_(1e38)  # extreme magnitude
    for fmt in (BinaryK(8, 4, saturation=SAT), OFP8_E4M3, OFP8_E5M2, FixedPoint(8, 5)):
        sq = ScaledQuant(fmt, granularity=granularity, block_size=block_size)
        _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
def test_non_contiguous_and_3d_input(device):
    torch.manual_seed(9)
    base = torch.randn(4, 200, 12, device=device, dtype=torch.float32)
    x = base.transpose(1, 2)  # non-contiguous, last dim = 200
    for granularity, block_size in (("row", None), ("block", 32)):
        sq = ScaledQuant(OFP8_E4M3, granularity=granularity, block_size=block_size)
        _compare(sq, x)


@pytest.mark.parametrize("device", cuda_devices)
def test_torch_compile_fullgraph(device):
    torch.manual_seed(5)
    x = torch.randn(16, 512, device=device, dtype=torch.float32)
    for granularity, block_size in (("row", None), ("block", 32)):
        sq = ScaledQuant(OFP8_E4M3, granularity=granularity, block_size=block_size)
        compiled = torch.compile(sq, fullgraph=True)
        got = compiled(x)
        want = sq(x)
        _assert_same_bits(got, want)
