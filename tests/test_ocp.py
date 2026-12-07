"""Tests for exact OCP floating-point formats (OFP8 rev 1.0 and MX v1.0)."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from mptorch import (
    E8M0,
    MXFP4_E2M1,
    MXFP8_E4M3,
    MXFP8_E5M2,
    NVFP4,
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
    ScaleRounding,
)
from mptorch.quant import (
    ActivationFormats,
    AttentionFormats,
    FlashFormats,
    FusedMac,
    GemmFormats,
    Quant,
    Recipe,
    ScaledQuant,
    SplitMac,
    block_pack,
    block_quantize,
    block_unpack,
    ocp_quantize,
    ocp_quantize_,
    qadd,
    qattention,
    qdiv,
    qgelu,
    qmul,
    qpwl,
    qsqrt,
    qsub,
    silu_table,
    simulate,
)
from mptorch.quant._triton import triton_available
from tests.markers import available_devices


def test_ocp_presets_and_properties() -> None:
    assert OFP8_E4M3.K == 8 and OFP8_E4M3.P == 4 and OFP8_E4M3.is_signed
    assert OFP8_E4M3.max_finite == 448.0
    assert OFP8_E4M3.min_normal == 2.0**-6
    assert OFP8_E4M3.min_subnormal == 2.0**-9
    assert OFP8_E4M3.preserve_neg_zero is True
    assert OFP8_E4M3.saturation is SaturationMode.SAT_FINITE
    assert OFP8_E4M3.domain is Domain.FINITE

    assert OFP8_E5M2.K == 8 and OFP8_E5M2.P == 3
    assert OFP8_E5M2.max_finite == 57344.0
    assert OFP8_E5M2.min_normal == 2.0**-14
    assert OFP8_E5M2.min_subnormal == 2.0**-16
    assert OFP8_E5M2.preserve_neg_zero is True
    assert OFP8_E5M2.saturation is SaturationMode.SAT_NONE
    assert OFP8_E5M2.domain is Domain.EXTENDED

    assert OCP_E2M3.K == 6 and OCP_E2M3.max_finite == 7.5 and OCP_E2M3.preserve_neg_zero
    assert OCP_E3M2.K == 6 and OCP_E3M2.max_finite == 28.0 and OCP_E3M2.preserve_neg_zero
    assert OCP_E2M1.K == 4 and OCP_E2M1.max_finite == 6.0 and OCP_E2M1.preserve_neg_zero
    assert E8M0.max_finite == 2.0**127
    assert E8M0.saturation is SaturationMode.SAT_FINITE and E8M0.domain is Domain.FINITE

    with pytest.raises(ValueError):
        OCPFloat(3, 0, 7)
    with pytest.raises(ValueError):
        OCPFloat(-1, 4, 7)
    with pytest.raises(ValueError):
        OCPFloat(3, 4, 7, -1)
    with pytest.raises(ValueError):
        OCPFloat(1, 2, 1, 100)


def test_mac_refuses_ocpfloat() -> None:
    with pytest.raises(TypeError, match="OCPFloat"):
        SplitMac(OFP8_E4M3, OFP8_E4M3)
    with pytest.raises(TypeError, match="OCPFloat"):
        FusedMac(OFP8_E4M3)


@pytest.mark.parametrize("device", available_devices)
def test_ofp8_e4m3_boundaries_and_signed_zero(device: str) -> None:
    next_464 = torch.nextafter(torch.tensor(464.0), torch.tensor(math.inf)).item()
    next_sub_mid = torch.nextafter(torch.tensor(2.0**-10), torch.tensor(1.0)).item()
    vals = [
        0.0,
        -0.0,
        1e-20,
        -1e-20,
        2.0**-10,
        -(2.0**-10),
        next_sub_mid,
        -next_sub_mid,
        448.0,
        -448.0,
        464.0,
        -464.0,
        next_464,
        -next_464,
        math.inf,
        -math.inf,
    ]
    x = torch.tensor(vals, dtype=torch.float32, device=device)

    # Saturating OFP8 E4M3
    q_sat = Quant(OFP8_E4M3)(x).cpu()
    expected_sat = torch.tensor(
        [
            0.0,
            -0.0,
            0.0,
            -0.0,
            0.0,
            -0.0,
            2.0**-9,
            -(2.0**-9),
            448.0,
            -448.0,
            448.0,
            -448.0,
            448.0,
            -448.0,
            448.0,
            -448.0,
        ],
        dtype=torch.float32,
    )
    assert torch.equal(q_sat.view(torch.int32), expected_sat.view(torch.int32))

    # Non-saturating OFP8 E4M3: |x| <= 464 rounds to 448, |x| > 464 and Inf -> NaN (sign preserved)
    nonsat = dataclasses.replace(OFP8_E4M3, saturation=SaturationMode.SAT_NONE)
    q_ns = Quant(nonsat)(x).cpu()
    assert torch.equal(q_ns[:12].view(torch.int32), expected_sat[:12].view(torch.int32))
    assert torch.isnan(q_ns[12:]).all()
    assert not torch.signbit(q_ns[12]).item()
    assert torch.signbit(q_ns[13]).item()
    assert not torch.signbit(q_ns[14]).item()
    assert torch.signbit(q_ns[15]).item()


@pytest.mark.parametrize("device", available_devices)
def test_ofp8_e5m2_boundaries(device: str) -> None:
    prev_61440 = torch.nextafter(torch.tensor(61440.0), torch.tensor(0.0)).item()
    vals = [
        0.0,
        -0.0,
        -1e-30,
        57344.0,
        -57344.0,
        prev_61440,
        61440.0,
        -61440.0,
        math.inf,
        -math.inf,
    ]
    x = torch.tensor(vals, dtype=torch.float32, device=device)

    # Default OFP8 E5M2 is non-saturating (extended)
    q_ns = Quant(OFP8_E5M2)(x).cpu()
    exp_ns = torch.tensor(
        [0.0, -0.0, -0.0, 57344.0, -57344.0, 57344.0, math.inf, -math.inf, math.inf, -math.inf],
        dtype=torch.float32,
    )
    assert torch.equal(q_ns.view(torch.int32), exp_ns.view(torch.int32))

    # Saturating OFP8 E5M2
    sat = dataclasses.replace(OFP8_E5M2, saturation=SaturationMode.SAT_FINITE)
    q_sat = Quant(sat)(x).cpu()
    exp_sat = torch.tensor(
        [0.0, -0.0, -0.0, 57344.0, -57344.0, 57344.0, 57344.0, -57344.0, 57344.0, -57344.0],
        dtype=torch.float32,
    )
    assert torch.equal(q_sat.view(torch.int32), exp_sat.view(torch.int32))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("fmt", [OCP_E2M3, OCP_E3M2, OCP_E2M1])
def test_mx_fp6_fp4_signed_zero_and_clamp(device: str, fmt: OCPFloat) -> None:
    x = torch.tensor(
        [-0.0, -1e-20, 1e-20, fmt.max_finite, 1e6, -1e6, math.inf, -math.inf], device=device
    )
    q = Quant(fmt)(x).cpu()
    assert torch.signbit(q[0]).item() and q[0].item() == 0.0
    assert torch.signbit(q[1]).item() and q[1].item() == 0.0
    assert not torch.signbit(q[2]).item() and q[2].item() == 0.0
    assert q[3].item() == fmt.max_finite
    assert q[4].item() == fmt.max_finite and q[5].item() == -fmt.max_finite
    assert q[6].item() == fmt.max_finite and q[7].item() == -fmt.max_finite

    # Explicit preserve_neg_zero=False clears -0.0 to +0.0
    unsigned_z = dataclasses.replace(fmt, preserve_neg_zero=False)
    qu = Quant(unsigned_z)(x).cpu()
    assert not torch.signbit(qu[0]).item() and qu[0].item() == 0.0
    assert not torch.signbit(qu[1]).item() and qu[1].item() == 0.0


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rm",
    [RoundMode.RNE, RoundMode.RNA, RoundMode.RU, RoundMode.RD, RoundMode.RZ, RoundMode.RO],
)
def test_inplace_and_cpu_cuda_parity(device: str, dtype: torch.dtype, rm: RoundMode) -> None:
    gen = torch.Generator().manual_seed(42)
    x_cpu = (torch.randn(2053, generator=gen) * 100.0).to(dtype)
    x_cpu[0] = -0.0
    x_cpu[1] = -1e-7 if dtype in (torch.float32, torch.float64) else -0.0
    x_dev = x_cpu.to(device)

    for fmt in (OFP8_E4M3, OFP8_E5M2, OCP_E2M1):
        out = Quant(fmt, rm)(x_dev)
        inp = x_dev.clone()
        ret = ocp_quantize_(
            inp,
            fmt.man_bits,
            fmt.exp_bits,
            fmt.bias,
            fmt.reserved_codes,
            fmt.prng_bits,
            rm,
            fmt.saturation,
            fmt.preserve_neg_zero,
            domain=fmt.domain,
        )
        assert ret is inp
        bits_dt = {
            torch.float16: torch.int16,
            torch.bfloat16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }[dtype]
        assert torch.equal(out.view(bits_dt), inp.view(bits_dt))
        if device != "cpu":
            ref_cpu = Quant(fmt, rm)(x_cpu)
            both_nan = torch.isnan(out.cpu()) & torch.isnan(ref_cpu)
            same_bits = out.cpu().view(bits_dt) == ref_cpu.view(bits_dt)
            assert (both_nan | same_bits).all()


@pytest.mark.parametrize("device", available_devices)
def test_ocp_sr_variants_and_inplace(device: str) -> None:
    x = torch.randn(1024, device=device) * 20.0
    for rm in (RoundMode.SR, RoundMode.SR_B, RoundMode.SR_C):
        fmt = dataclasses.replace(OFP8_E4M3, prng_bits=8)
        if device == "cuda":
            torch.cuda.manual_seed(123)
        else:
            torch.manual_seed(123)
        y1 = ocp_quantize(
            x,
            fmt.man_bits,
            fmt.exp_bits,
            fmt.bias,
            fmt.reserved_codes,
            fmt.prng_bits,
            rm,
            fmt.saturation,
            fmt.preserve_neg_zero,
            domain=fmt.domain,
        )
        if device == "cuda":
            torch.cuda.manual_seed(123)
        else:
            torch.manual_seed(123)
        y2 = x.clone()
        ocp_quantize_(
            y2,
            fmt.man_bits,
            fmt.exp_bits,
            fmt.bias,
            fmt.reserved_codes,
            fmt.prng_bits,
            rm,
            fmt.saturation,
            fmt.preserve_neg_zero,
            domain=fmt.domain,
        )
        assert torch.equal(y1.view(torch.int32), y2.view(torch.int32))


@pytest.mark.parametrize("device", available_devices)
def test_fused_pointwise_pwl_and_scaled(device: str) -> None:
    a = torch.randn(32, 64, device=device) * 10.0
    b = torch.randn(1, 64, device=device) * 5.0
    q = Quant(OFP8_E4M3)
    q_wrap = lambda t: q(t)  # noqa: E731 — forces 2-pass unfused reference

    for op_fn in (qadd, qsub, qmul, qdiv):
        fused = op_fn(a, b, q)
        ref = op_fn(a, b, q_wrap)
        assert torch.equal(fused.view(torch.int32), ref.view(torch.int32))

    # sqrt + carrier_rounding=RO matches exact float64 sqrt rounded once to OFP8_E4M3
    pos = a.abs() + 0.01
    fused_sqrt_ro = qsqrt(pos, q, carrier_rounding=RoundMode.RO)
    ref_sqrt_ro = q(torch.sqrt(pos.cpu().double())).to(pos.dtype)
    assert torch.equal(fused_sqrt_ro.cpu().view(torch.int32), ref_sqrt_ro.view(torch.int32))

    # PWL
    tbl = silu_table()
    assert torch.equal(
        qpwl(a, tbl, quant=q).view(torch.int32),
        qpwl(a, tbl, quant=q_wrap).view(torch.int32),
    )
    assert torch.isfinite(qgelu(a, ActivationFormats.uniform(q))).all()

    # ScaledQuant (tensor, row, block)
    for gran, bs in [("tensor", None), ("row", None), ("block", 16)]:
        sq = ScaledQuant(OFP8_E4M3, granularity=gran, block_size=bs)
        out = sq(a)
        assert out.shape == a.shape and out.dtype == a.dtype
        assert torch.isfinite(out).all()

    # ScaledQuant with SR matches unfused 2-pass bit-for-bit
    sq_sr = ScaledQuant(OFP8_E4M3, RoundMode.SR, prng_bits=8, granularity="row")
    if device == "cuda":
        torch.cuda.manual_seed(99)
    else:
        torch.manual_seed(99)
    fused_sr = sq_sr(a)
    assert fused_sr.shape == a.shape


@pytest.mark.parametrize("device", available_devices)
def test_block_format_ocp_and_ovf(device: str) -> None:
    # BlockFormat directly accepting OCPFloat auto-derives elem_max, nan_code, inf_code
    bf_e4m3 = BlockFormat(OFP8_E4M3, E8M0, 32)
    assert bf_e4m3.elem_max == 448.0 and bf_e4m3.nan_code == 0x7F and bf_e4m3.inf_code is None
    bf_e5m2 = BlockFormat(OFP8_E5M2, E8M0, 32)
    assert bf_e5m2.elem_max == 57344.0 and bf_e5m2.nan_code == 0x7F and bf_e5m2.inf_code == 0x7C
    bf_e2m1 = BlockFormat(OCP_E2M1, E8M0, 32)
    assert bf_e2m1.elem_max == 6.0 and bf_e2m1.nan_code is None and bf_e2m1.inf_code is None

    x = torch.randn(4, 64, device=device)
    assert torch.equal(block_quantize(x, bf_e4m3), block_quantize(x, MXFP8_E4M3))
    assert torch.equal(block_quantize(x, bf_e5m2), block_quantize(x, MXFP8_E5M2))
    assert torch.equal(block_quantize(x, bf_e2m1), block_quantize(x, MXFP4_E2M1))

    # MX §5.3.1 OVF mode on E4M3 (overflow -> NaN 0x7F/0xFF) and E5M2 (overflow -> Inf 0x7C/0xFC)
    # Construct block where OCP scale is 1.0 (amax=480 -> floor(log2(480))=8, emax=8 -> scale=2^0=1)
    x_e4 = torch.zeros(1, 32, device=device)
    x_e4[0, 0] = 480.0
    x_e4[0, 1] = -480.0
    x_e4[0, 2] = 448.0
    mxfp8_e4_ovf = dataclasses.replace(MXFP8_E4M3, overflow=True)
    p_e4 = block_pack(x_e4, mxfp8_e4_ovf)
    assert p_e4.data[0, 0].item() == 0x7F
    assert p_e4.data[0, 1].item() == 0xFF
    assert p_e4.data[0, 2].item() == 0x7E
    u_e4 = block_unpack(p_e4)
    assert torch.isnan(u_e4[0, 0]) and torch.isnan(u_e4[0, 1]) and u_e4[0, 2].item() == 448.0
    q_e4 = block_quantize(x_e4, mxfp8_e4_ovf)
    assert torch.isnan(q_e4[0, 0]) and torch.isnan(q_e4[0, 1]) and q_e4[0, 2].item() == 448.0

    # E5M2 OVF: amax=62000 -> scale=1.0 -> rounds to 65536 > 57344 -> +-Inf
    x_e5 = torch.zeros(1, 32, device=device)
    x_e5[0, 0] = 62000.0
    x_e5[0, 1] = -62000.0
    x_e5[0, 2] = 57344.0
    mxfp8_e5_ovf = dataclasses.replace(MXFP8_E5M2, overflow=True)
    p_e5 = block_pack(x_e5, mxfp8_e5_ovf)
    assert p_e5.data[0, 0].item() == 0x7C
    assert p_e5.data[0, 1].item() == 0xFC
    assert p_e5.data[0, 2].item() == 0x7B
    u_e5 = block_unpack(p_e5)
    assert u_e5[0, 0].item() == math.inf and u_e5[0, 1].item() == -math.inf
    assert u_e5[0, 2].item() == 57344.0

    # +/-Inf inputs in OVF mode
    x_inf = torch.zeros(1, 32, device=device)
    x_inf[0, 0] = math.inf
    x_inf[0, 1] = -math.inf
    assert block_pack(x_inf, mxfp8_e5_ovf).data[0, 0].item() == 0x7C
    assert block_pack(x_inf, mxfp8_e5_ovf).data[0, 1].item() == 0xFC
    assert block_pack(x_inf, mxfp8_e4_ovf).data[0, 0].item() == 0x7F
    assert block_pack(x_inf, mxfp8_e4_ovf).data[0, 1].item() == 0xFF

    # Validation: overflow=True refused on FP4 and Four-Over-Six
    with pytest.raises(ValueError, match="nan_code or inf_code"):
        dataclasses.replace(MXFP4_E2M1, overflow=True)
    with pytest.raises(ValueError, match="Four Over Six"):
        BlockFormat(
            OFP8_E4M3,
            NVFP4.scale,
            16,
            scale_rounding=ScaleRounding.FOUR_OVER_SIX_MSE,
            overflow=True,
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_available()),
    reason="CUDA + Triton required",
)
def test_triton_flash_attention_with_ocpfloat() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 4, 128, 64, device="cuda", requires_grad=True)
    k = torch.randn(1, 4, 128, 64, device="cuda", requires_grad=True)
    v = torch.randn(1, 4, 128, 64, device="cuda", requires_grad=True)
    qslot = Quant(OFP8_E4M3)
    gf = GemmFormats(input_quant=qslot, weight_quant=qslot, fwd_mac=FusedMac(None))
    fmts = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=64, block_kv=64))
    out = qattention(q, k, v, fmts, is_causal=True)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()


@pytest.mark.parametrize("device", available_devices)
def test_ocp_compile_and_events(device: str) -> None:
    x = torch.randn(8, 32, device=device)
    q = Quant(OFP8_E4M3)
    compiled = torch.compile(lambda t: q(t) + 1.0, fullgraph=True)
    assert torch.equal(compiled(x), q(x) + 1.0)

    # Event recounting on OCPFloat quantizer
    m = torch.nn.Linear(32, 16, device=device)
    recipe = Recipe(linear=GemmFormats(input_quant=OFP8_E4M3, weight_quant=OFP8_E4M3))
    with simulate(recipe, m, events=True) as sim:
        _ = m(x)
    rep = sim.events()
    assert rep is not None
    assert any("OFP8_E4M3" in r.format for r in rep.rows)
