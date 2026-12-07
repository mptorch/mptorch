"""Independent OCP OFP8 rev 1.0 & MX v1.0 conformance oracle against ``gfloat``."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
import torch

from mptorch import (
    E8M0,
    MXFP4_E2M1,
    MXFP6_E2M3,
    MXFP6_E3M2,
    MXFP8_E4M3,
    MXFP8_E5M2,
    OCP_E2M1,
    OCP_E2M3,
    OCP_E3M2,
    OFP8_E4M3,
    OFP8_E5M2,
    BlockFormat,
    Domain,
    OCPFloat,
    RoundMode,
    SaturationMode,
    bfp,
)
from mptorch.quant import Quant, block_pack, block_quantize
from tests.markers import cuda_devices

gfloat = pytest.importorskip("gfloat")
import gfloat.block as gb  # noqa: E402
import gfloat.formats as gf  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning:gfloat")

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

_ROUND_MODES = [
    pytest.param((RoundMode.RNE, gfloat.RoundMode.TiesToEven), id="RNE"),
    pytest.param((RoundMode.RNA, gfloat.RoundMode.TiesToAway), id="RNA"),
    pytest.param((RoundMode.RU, gfloat.RoundMode.TowardPositive), id="RU"),
    pytest.param((RoundMode.RD, gfloat.RoundMode.TowardNegative), id="RD"),
    pytest.param((RoundMode.RZ, gfloat.RoundMode.TowardZero), id="RZ"),
    pytest.param((RoundMode.RO, gfloat.RoundMode.ToOdd), id="RO"),
]

_OFP8_E4M3_NONSAT = dataclasses.replace(
    OFP8_E4M3, saturation=SaturationMode.SAT_NONE, domain=Domain.FINITE
)
_OFP8_E5M2_SAT = dataclasses.replace(
    OFP8_E5M2, saturation=SaturationMode.SAT_FINITE, domain=Domain.EXTENDED
)

_SCALAR_OCP_FORMATS = [
    pytest.param((OFP8_E4M3, gf.format_info_ocp_e4m3, True, True), id="OFP8_E4M3_SAT"),
    pytest.param((_OFP8_E4M3_NONSAT, gf.format_info_ocp_e4m3, False, True), id="OFP8_E4M3_NONSAT"),
    pytest.param((_OFP8_E5M2_SAT, gf.format_info_ocp_e5m2, True, True), id="OFP8_E5M2_SAT"),
    pytest.param((OFP8_E5M2, gf.format_info_ocp_e5m2, False, True), id="OFP8_E5M2_NONSAT"),
    pytest.param((OCP_E2M3, gf.format_info_ocp_e2m3, True, False), id="OCP_E2M3"),
    pytest.param((OCP_E3M2, gf.format_info_ocp_e3m2, True, False), id="OCP_E3M2"),
    pytest.param((OCP_E2M1, gf.format_info_ocp_e2m1, True, False), id="OCP_E2M1"),
]

_MX_BLOCK_FORMATS = [
    pytest.param((MXFP8_E4M3, gf.format_info_mxfp8_e4m3, True), id="MXFP8_E4M3"),
    pytest.param((MXFP8_E5M2, gf.format_info_mxfp8_e5m2, True), id="MXFP8_E5M2"),
    pytest.param((MXFP6_E2M3, gf.format_info_mxfp6_e2m3, False), id="MXFP6_E2M3"),
    pytest.param((MXFP6_E3M2, gf.format_info_mxfp6_e3m2, False), id="MXFP6_E3M2"),
    pytest.param((MXFP4_E2M1, gf.format_info_mxfp4_e2m1, False), id="MXFP4_E2M1"),
    pytest.param((bfp(8, 32), gf.format_info_mxint8, False), id="MXINT8_bfp8"),
]


def _f32_sample_words(n: int = 8192) -> np.ndarray:
    rng = np.random.default_rng(12345)
    words = rng.integers(0, 2**32, size=n, dtype=np.uint32)
    edges = np.array(
        [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x7F800000,  # +Inf
            0xFF800000,  # -Inf
            0x7FC00000,  # +qNaN
            0xFFC00000,  # -qNaN
            0x00000001,  # +min subnormal
            0x80000001,  # -min subnormal
            0x007FFFFF,  # +max subnormal
            0x00800000,  # +min normal
            0x7F7FFFFF,  # +max finite
            0xFF7FFFFF,  # -max finite
            0x43E00000,  # +448.0
            0xC3E00000,  # -448.0
            0x43E80000,  # +464.0 (E4M3 overflow midpoint)
            0xC3E80000,  # -464.0
            0x47600000,  # +57344.0
            0xC7600000,  # -57344.0
            0x47700000,  # +61440.0 (E5M2 overflow midpoint)
            0xC7700000,  # -61440.0
        ],
        dtype=np.uint32,
    )
    return np.concatenate([words, edges]).view(np.float32)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fmt_spec", _SCALAR_OCP_FORMATS)
@pytest.mark.parametrize("rm_spec", _ROUND_MODES)
def test_scalar_ocp_matches_gfloat_f32(
    device: str,
    fmt_spec: tuple[OCPFloat, Any, bool, bool],
    rm_spec: tuple[RoundMode, Any],
) -> None:
    """Every scalar OCP preset matches gfloat bit-for-bit (values, -0.0, NaN sign)."""
    mfmt, gfmt, sat, has_nan = fmt_spec
    mrm, grm = rm_spec

    vals = _f32_sample_words(4096)
    if not has_nan:
        vals = vals[~np.isnan(vals)]

    x = torch.from_numpy(vals.copy()).to(device)
    got = Quant(mfmt, rounding=mrm)(x).cpu().numpy()
    want = gfloat.round_ndarray(gfmt, vals, sat=sat, rnd=grm).astype(np.float32)

    both_nan = np.isnan(got) & np.isnan(want)
    assert np.all((got == want) | both_nan), "value mismatch against gfloat"
    # Signed zero parity (OFP8 §5.2.1 & MX v1.0 Tables 4-5)
    got_bits = got.view(np.uint32)
    want_bits = want.view(np.uint32)
    zero_mask = (got == 0) & (want == 0)
    assert np.array_equal(got_bits[zero_mask], want_bits[zero_mask]), "signed-zero mismatch"
    # NaN sign bit parity
    if has_nan:
        assert np.array_equal(got_bits[both_nan] >> 31, want_bits[both_nan] >> 31)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("fmt_spec", _SCALAR_OCP_FORMATS)
def test_scalar_ocp_matches_gfloat_narrow_and_f64(
    device: str,
    dtype: torch.dtype,
    fmt_spec: tuple[OCPFloat, Any, bool, bool],
) -> None:
    """RNE parity against gfloat on float16, bfloat16, and float64 inputs."""
    mfmt, gfmt, sat, has_nan = fmt_spec
    vals = _f32_sample_words(1024)
    if not has_nan:
        vals = vals[~np.isnan(vals)]
    x = torch.from_numpy(vals.copy()).to(dtype=dtype, device=device)
    # Round-trip through carrier dtype for exact gfloat comparison
    x_np = x.cpu().to(torch.float64 if dtype is torch.float64 else torch.float32).numpy()
    if not has_nan:
        valid = ~np.isnan(x_np)
        x = x[torch.from_numpy(valid).to(device)]
        x_np = x_np[valid]

    got = Quant(mfmt, rounding=RoundMode.RNE)(x).cpu()
    want_f64 = gfloat.round_ndarray(gfmt, x_np, sat=sat, rnd=gfloat.RoundMode.TiesToEven)
    want = torch.from_numpy(want_f64).to(dtype=dtype)

    both_nan = torch.isnan(got) & torch.isnan(want)
    assert torch.all((got == want) | both_nan)
    zero_mask = (got == 0) & (want == 0)
    assert torch.equal(torch.signbit(got[zero_mask]), torch.signbit(want[zero_mask]))


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("fmt_spec", _SCALAR_OCP_FORMATS)
def test_scalar_ocp_inductor_matches_gfloat(
    device: str,
    fmt_spec: tuple[OCPFloat, Any, bool, bool],
) -> None:
    """TorchInductor-lowered OCP RNE quantizer matches gfloat bit-for-bit."""
    mfmt, gfmt, sat, has_nan = fmt_spec
    vals = _f32_sample_words(2048)
    if not has_nan:
        vals = vals[~np.isnan(vals)]
    x = torch.from_numpy(vals.copy()).to(device)
    q = Quant(mfmt, rounding=RoundMode.RNE)
    compiled = torch.compile(lambda t: q(t + 0.0), fullgraph=True)

    got = compiled(x).cpu().numpy()
    want = gfloat.round_ndarray(gfmt, vals, sat=sat, rnd=gfloat.RoundMode.TiesToEven).astype(
        np.float32
    )
    both_nan = np.isnan(got) & np.isnan(want)
    assert np.all((got == want) | both_nan)
    zero_mask = (got == 0) & (want == 0)
    assert np.array_equal(got.view(np.uint32)[zero_mask], want.view(np.uint32)[zero_mask])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mx_spec", _MX_BLOCK_FORMATS)
def test_mx_block_formats_match_gfloat(
    device: str,
    mx_spec: tuple[BlockFormat, Any, bool],
) -> None:
    """All six OCP MX v1.0 concrete block formats match gfloat.block.quantize_block."""
    mfmt, gfmt, is_fp8 = mx_spec
    rng = np.random.default_rng(777)

    blocks = [
        (rng.standard_normal(32) * (2.0 ** rng.integers(-100, 100))).astype(np.float32)
        for _ in range(128)
    ]
    blocks.append(np.zeros(32, dtype=np.float32))
    blocks.append(np.full(32, -0.0, dtype=np.float32))
    blocks.append(np.full(32, 1e-38, dtype=np.float32))
    blocks.append(np.full(32, 2.0**-127, dtype=np.float32))
    blocks.append(np.full(32, 3.4e38, dtype=np.float32))
    X = np.stack(blocks, axis=0)

    x_t = torch.from_numpy(X.copy()).to(device)
    got = block_quantize(x_t, mfmt).cpu().numpy()
    packed = block_pack(x_t, mfmt)
    scales_got = packed.scales.cpu().numpy()[:, 0]

    for row_i in range(X.shape[0]):
        gq = np.asarray(
            gb.quantize_block(gfmt, X[row_i], gb.compute_scale_amax),
            dtype=np.float32,
        )
        mr = got[row_i]
        both_nan = np.isnan(mr) & np.isnan(gq)
        q_scale = gb.compute_scale_amax(gfmt.etype.emax, X[row_i])
        # bfp(8, 32) omits the asymmetric -2.0 two's-complement code per MX v1.0 §5.3.4;
        # gfloat's format_info_mxint8 keeps -2.0, so those lanes clamp to -1.984375*scale.
        if gfmt == gf.format_info_mxint8 and np.isfinite(q_scale):
            neg2 = np.float32(np.clip(-2.0 * float(q_scale), -3.4028235e38, 3.4028235e38))
            neg198 = np.float32(np.clip(-1.984375 * float(q_scale), -3.4028235e38, 3.4028235e38))
            asym = (gq == neg2) & (mr == neg198)
            assert np.all((mr == gq) | both_nan | asym), f"row {row_i} mismatch for {mfmt}"
        else:
            assert np.all((mr == gq) | both_nan), f"row {row_i} mismatch for {mfmt}"
        # Verify E8M0 scale code matches gfloat's compute_scale_amax on non-zero blocks
        if np.max(np.abs(X[row_i])) > 0:
            want_code = gfloat.encode_float(gf.format_info_ocp_e8m0, q_scale)
            assert int(scales_got[row_i]) == int(want_code)

    # Documented MX v1.0 §5.1 behavior for MXFP8 on a block with one NaN + 31 finite elements:
    # mptorch preserves the finite scale and isolates NaN to its lane via elem nan_code=0x7F.
    if is_fp8:
        b_nan = np.ones((1, 32), dtype=np.float32)
        b_nan[0, 0] = np.nan
        q_nan = block_quantize(torch.from_numpy(b_nan).to(device), mfmt).cpu().numpy()[0]
        assert np.isnan(q_nan[0])
        assert np.all(q_nan[1:] == 1.0)


def test_e8m0_scalar_reaches_2_pow_127() -> None:
    """Standalone E8M0 preset uses finite domain so 2**127 is representable (not +Inf)."""
    x = torch.tensor([2.0**-126, 1.0, 2.0**126, 2.0**127], dtype=torch.float64)
    q = Quant(E8M0)(x)
    assert torch.equal(q, x)
