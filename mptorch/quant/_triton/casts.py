"""Triton device casts & host parameter builders mirroring ``mptorch/csrc/common/``.

Every cast matches the corresponding binary32 CUDA cast bit for bit (including
P3109 unsigned zero, OCP ``preserve_neg_zero``, NaN payload preservation,
saturation rules, and Philox4x32-10 stochastic rounding). Non-contracting PTX
``.rn.f32`` inline assembly is used for Veltkamp splits and subnormal
magic-additions so Triton's default FP fusion cannot contract them into FMAs.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from mptorch.number import (
    BinaryK,
    FixedPoint,
    OCPFloat,
    RoundMode,
    SubnormalsMode,
    SuperFP,
)
from mptorch.quant.ops._params import (
    SAT_RULE_FINITE,
    SAT_RULE_NONE_FINITE,
    SUB_SUBNORMALS,
)
from mptorch.quant.ops._params import (
    BinaryKParams as BinaryKParams,
)
from mptorch.quant.ops._params import (
    FixedPointFastParams as FixedPointFastParams,
)
from mptorch.quant.ops._params import (
    StochasticBinaryKParams as StochasticBinaryKParams,
)
from mptorch.quant.ops._params import (
    SuperFPFastParams as SuperFPFastParams,
)
from mptorch.quant.ops._params import (
    make_binaryK_params as make_binaryK_params,
)
from mptorch.quant.ops._params import (
    make_fixedpoint_fast_params as make_fixedpoint_fast_params,
)
from mptorch.quant.ops._params import (
    make_stochastic_binaryK_params as make_stochastic_binaryK_params,
)
from mptorch.quant.ops._params import (
    make_superfp_fast_params as make_superfp_fast_params,
)

_TL_SAT_FINITE = tl.constexpr(SAT_RULE_FINITE)
_TL_SAT_NONE_FINITE = tl.constexpr(SAT_RULE_NONE_FINITE)

# Slot kind codes for generic Triton slot dispatch
SLOT_NONE = 0
SLOT_BINARYK_RNE = 1
SLOT_FIXEDPOINT_RNE = 2
SLOT_SUPERFP_RNE = 3
SLOT_FIXEDPOINT_RU = 4
SLOT_FIXEDPOINT_RD = 5
SLOT_FIXEDPOINT_RZ = 6
SLOT_BINARYK_RNA = 7
SLOT_BINARYK_RU = 8
SLOT_BINARYK_RD = 9
SLOT_BINARYK_RZ = 10
SLOT_BINARYK_RO = 11
_TL_SLOT_NONE = tl.constexpr(SLOT_NONE)
_TL_SLOT_BINARYK_RNE = tl.constexpr(SLOT_BINARYK_RNE)
_TL_SLOT_FIXEDPOINT_RNE = tl.constexpr(SLOT_FIXEDPOINT_RNE)
_TL_SLOT_SUPERFP_RNE = tl.constexpr(SLOT_SUPERFP_RNE)
_TL_SLOT_FIXEDPOINT_RU = tl.constexpr(SLOT_FIXEDPOINT_RU)
_TL_SLOT_FIXEDPOINT_RD = tl.constexpr(SLOT_FIXEDPOINT_RD)
_TL_SLOT_FIXEDPOINT_RZ = tl.constexpr(SLOT_FIXEDPOINT_RZ)
_TL_SLOT_BINARYK_RNA = tl.constexpr(SLOT_BINARYK_RNA)
_TL_SLOT_BINARYK_RU = tl.constexpr(SLOT_BINARYK_RU)
_TL_SLOT_BINARYK_RD = tl.constexpr(SLOT_BINARYK_RD)
_TL_SLOT_BINARYK_RZ = tl.constexpr(SLOT_BINARYK_RZ)
_TL_SLOT_BINARYK_RO = tl.constexpr(SLOT_BINARYK_RO)


# ---------------------------------------------------------------------------
# Generic RNE slot encoding for Triton kernel dispatch
# ---------------------------------------------------------------------------

# Fixed layout per encoded slot:
#   ints   (7): [kind, is_signed, i0, i1, i2, i3, i4]
#   floats (5): [f0, f1, f2, f3, f4]
SLOT_INT_LEN = 7
SLOT_FLOAT_LEN = 5
EMPTY_SLOT_INTS: tuple[int, ...] = (SLOT_NONE, 1, 0, 0, 0, 0, 0)
EMPTY_SLOT_FLOATS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


def encode_rne_slot(slot: Any) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    """Encode a deterministic binary32 RNE ``Quant`` slot into flat constexpr-safe
    tuples, or return ``None`` if the slot is not supported by the Triton casts.

    Intentionally does NOT unwrap event-counting wrappers so profiled/counted
    runs fall back to the host-instrumented path.
    """
    from mptorch.quant.mac import Quant

    if slot is None:
        return EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS
    if type(slot) is not Quant:
        return None
    if slot.inplace:
        return None
    if slot.rounding != RoundMode.RNE:
        return None
    if slot.carrier is not None and slot.carrier != _torch_float32():
        return None
    return encode_rne_format(slot.fmt)


_DIR_BK_KIND = {
    RoundMode.RNA: SLOT_BINARYK_RNA,
    RoundMode.RU: SLOT_BINARYK_RU,
    RoundMode.RD: SLOT_BINARYK_RD,
    RoundMode.RZ: SLOT_BINARYK_RZ,
    RoundMode.RO: SLOT_BINARYK_RO,
}
_DIR_FP_KIND = {
    RoundMode.RU: SLOT_FIXEDPOINT_RU,
    RoundMode.RD: SLOT_FIXEDPOINT_RD,
    RoundMode.RZ: SLOT_FIXEDPOINT_RZ,
}


_UNENCODED = object()


def encode_det_slot(slot: Any) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    """Encode a deterministic binary32 ``Quant`` slot (RNE or directed) into flat
    constexpr-safe tuples, or return ``None`` if unsupported.

    The encoding depends only on the slot's frozen fields, so it is built once
    per slot and kept in the slot's ``__dict__`` beside its resolved ``_spec``
    (rebuilding it cost 1-3.6 us a slot, several slots a call). While Dynamo
    traces, it is built without being kept: the trace runs once, and keeping
    it would be a mutation in the traced code."""
    from mptorch.quant.mac import Quant

    if slot is None:
        return EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS
    if type(slot) is not Quant or slot.inplace:
        return None
    if torch.compiler.is_compiling():
        return _encode_det_slot(slot)
    enc = slot.__dict__.get("_triton_det", _UNENCODED)
    if enc is _UNENCODED:
        enc = _encode_det_slot(slot)
        object.__setattr__(slot, "_triton_det", enc)
    return enc


def _encode_det_slot(slot: Any) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    if slot.carrier is not None and slot.carrier != _torch_float32():
        return None
    if slot.rounding == RoundMode.RNE:
        return encode_rne_format(slot.fmt)
    fmt = slot.fmt
    if isinstance(fmt, FixedPoint) and slot.rounding in _DIR_FP_KIND:
        fp = make_fixedpoint_fast_params(fmt.wl, fmt.fl, fmt.is_signed, fmt.symmetric)
        if not fp.on:
            return None
        return (
            (_DIR_FP_KIND[slot.rounding], int(fmt.is_signed), 0, 0, 0, 0, 0),
            (fp.magic, fp.lo, fp.hi, 0.0, 0.0),
        )
    if isinstance(fmt, BinaryK | OCPFloat) and slot.rounding in _DIR_BK_KIND:
        if isinstance(fmt, OCPFloat):
            p = make_binaryK_params(
                fmt.K,
                fmt.P,
                bias=fmt.bias,
                is_signed=True,
                saturation_mode=fmt.saturation,
                domain=fmt.domain,
                subnormals_mode=SubnormalsMode.SUBNORMALS,
                reserved_codes=fmt.reserved_codes,
            )
            preserve_neg_zero = int(fmt.preserve_neg_zero)
        else:
            p = make_binaryK_params(
                fmt.K,
                fmt.P,
                bias=fmt.bias,
                is_signed=fmt.is_signed,
                saturation_mode=fmt.saturation,
                domain=fmt.domain,
                subnormals_mode=fmt.subnormals,
            )
            preserve_neg_zero = 0
        if p.man_bits < 1 or p.man_bits > 22 or p.min_num == 0 or p.max_num == 0:
            return None
        if not (-126 <= p.min_exp <= 126) or not (-256 <= p.subnormal_min_exponent_store <= 255):
            return None
        allow_sub = 1 if p.subnormals_mode == SUB_SUBNORMALS else 0
        packed = (
            (p.man_bits & 0x1F)
            | (((p.min_exp + 128) & 0x1FF) << 5)
            | (((p.subnormal_min_exponent_store + 256) & 0x3FF) << 14)
            | ((p.saturation_rule & 0x3) << 24)
            | (allow_sub << 26)
            | (preserve_neg_zero << 27)
        )
        return (
            (
                _DIR_BK_KIND[slot.rounding],
                int(p.is_signed),
                p.min_num,
                p.max_num,
                p.ovf_away_bits,
                p.half_num,
                packed,
            ),
            (0.0, 0.0, 0.0, 0.0, 0.0),
        )
    return None


def encode_rne_format(fmt: Any) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    """Encode a deterministic binary32 RNE number format directly (no ``Quant`` construction)."""
    if isinstance(fmt, BinaryK):
        if fmt.subnormals != SubnormalsMode.SUBNORMALS:
            return None
        p = make_binaryK_params(
            fmt.K,
            fmt.P,
            bias=fmt.bias,
            is_signed=fmt.is_signed,
            saturation_mode=fmt.saturation,
            domain=fmt.domain,
            subnormals_mode=fmt.subnormals,
        )
        if not p.fast_rne:
            return None
        return (
            (SLOT_BINARYK_RNE, int(p.is_signed), p.min_num, p.max_num, p.fast_ovf_bits, 0, 0),
            (
                p.fast_split_c,
                p.fast_magic,
                p.fast_min_normal,
                p.fast_max_finite,
                p.fast_clamp_hi,
            ),
        )
    if isinstance(fmt, OCPFloat):
        p = make_binaryK_params(
            fmt.K,
            fmt.P,
            bias=fmt.bias,
            is_signed=True,
            saturation_mode=fmt.saturation,
            domain=fmt.domain,
            subnormals_mode=SubnormalsMode.SUBNORMALS,
            reserved_codes=fmt.reserved_codes,
        )
        if not p.fast_rne:
            return None
        return (
            (
                SLOT_BINARYK_RNE,
                1,
                p.min_num,
                p.max_num,
                p.fast_ovf_bits,
                int(fmt.preserve_neg_zero),
                0,
            ),
            (
                p.fast_split_c,
                p.fast_magic,
                p.fast_min_normal,
                p.fast_max_finite,
                p.fast_clamp_hi,
            ),
        )
    if isinstance(fmt, FixedPoint):
        fp = make_fixedpoint_fast_params(fmt.wl, fmt.fl, fmt.is_signed, fmt.symmetric)
        if not fp.on:
            return None
        return (
            (SLOT_FIXEDPOINT_RNE, int(fmt.is_signed), 0, 0, 0, 0, 0),
            (fp.magic, fp.lo, fp.hi, 0.0, 0.0),
        )
    if isinstance(fmt, SuperFP):
        sp = make_superfp_fast_params(
            fmt.man_bits,
            fmt.exp_bits,
            fmt.normal_binades,
            fmt.bias,
            is_signed=fmt.is_signed,
            saturation_mode=fmt.saturation,
            domain=fmt.domain,
        )
        if not sp.fast_rne:
            return None
        return (
            (
                SLOT_SUPERFP_RNE,
                int(sp.is_signed),
                sp.normal_bits,
                sp.min_bits,
                sp.lo_bits,
                sp.half_bits,
                sp.fast_ovf_bits,
            ),
            (
                sp.fast_split_c,
                sp.fast_max_finite,
                sp.fast_clamp_hi,
                0.0,
                0.0,
            ),
        )
    return None


def _torch_float32():
    import torch

    return torch.float32


# ---------------------------------------------------------------------------
# Non-contracting FP32 arithmetic primitives (exact PTX .rn instructions)
# ---------------------------------------------------------------------------


@triton.jit
def rn_mul_f32(a, b):
    """Exact non-contracting binary32 multiply (PTX ``mul.rn.f32``)."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def rn_sub_f32(a, b):
    """Exact non-contracting binary32 subtract (PTX ``sub.rn.f32``)."""
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def rn_add_f32(a, b):
    """Exact non-contracting binary32 add (PTX ``add.rn.f32``)."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def rp_add_f32(a, b):
    """Exact directed round-up binary32 add (PTX ``add.rp.f32``)."""
    return tl.inline_asm_elementwise(
        "add.rp.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def rm_add_f32(a, b):
    """Exact directed round-down binary32 add (PTX ``add.rm.f32``)."""
    return tl.inline_asm_elementwise(
        "add.rm.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _u32(v: tl.constexpr):
    return tl.cast(v, tl.uint32)


@triton.jit
def _u64(v: tl.constexpr):
    return tl.cast(v, tl.uint64)


@triton.jit
def _copysign_f32(mag_f32, sign_src_u32):
    mag_u = mag_f32.to(tl.uint32, bitcast=True) & _u32(0x7FFFFFFF)
    return (mag_u | (sign_src_u32 & _u32(0x80000000))).to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# BinaryK RNE fast cast (Veltkamp split + subnormal magic add)
# ---------------------------------------------------------------------------


@triton.jit
def cast_binaryK_rne_fast(
    x,
    IS_SIGNED: tl.constexpr,
    MIN_NUM: tl.constexpr,
    MAX_NUM: tl.constexpr,
    FAST_SPLIT_C: tl.constexpr,
    FAST_MAGIC: tl.constexpr,
    FAST_MIN_NORMAL: tl.constexpr,
    FAST_MAX_FINITE: tl.constexpr,
    FAST_CLAMP_HI: tl.constexpr,
    FAST_OVF_BITS: tl.constexpr,
    GUARD_NORMAL: tl.constexpr = False,
):
    """Exact Triton port of ``cast_binaryK_rne_fast`` (``common/cast_binaryK.h``)."""
    orig_u = x.to(tl.uint32, bitcast=True)
    ax_u = orig_u & _u32(0x7FFFFFFF)
    c_splat = tl.full(x.shape, FAST_SPLIT_C, tl.float32)

    if GUARD_NORMAL:
        if IS_SIGNED:
            in_norm = (ax_u - _u32(MIN_NUM)) <= _u32(MAX_NUM - MIN_NUM)
        else:
            in_norm = (orig_u - _u32(MIN_NUM)) <= _u32(MAX_NUM - MIN_NUM)
        if tl.min(in_norm.to(tl.int32)) != 0:
            t_fast = rn_mul_f32(c_splat, x)
            return rn_sub_f32(t_fast, rn_sub_f32(t_fast, x))

    ax = ax_u.to(tl.float32, bitcast=True)
    clamp_hi = tl.full(x.shape, FAST_CLAMP_HI, tl.float32)
    magic = tl.full(x.shape, FAST_MAGIC, tl.float32)
    xc_mag = tl.where(ax < clamp_hi, ax, clamp_hi)
    xc = _copysign_f32(xc_mag, orig_u)

    sub = rn_sub_f32(rn_add_f32(xc, magic), magic)
    t = rn_mul_f32(c_splat, xc)
    nrm = rn_sub_f32(t, rn_sub_f32(t, xc))
    y = tl.where(ax < FAST_MIN_NORMAL, sub, nrm)

    ovf_f = tl.full(x.shape, FAST_OVF_BITS, tl.uint32).to(tl.float32, bitcast=True)
    ovf_signed = _copysign_f32(ovf_f, orig_u)
    y = tl.where(tl.abs(y) > FAST_MAX_FINITE, ovf_signed, y)

    out = tl.where(ax_u <= _u32(0x7F800000), y, x)
    if not IS_SIGNED:
        out = tl.where(x < 0.0, 0.0, out)
    return out


@triton.jit
def cast_binaryK_rne_fast_contracted(
    x,
    IS_SIGNED: tl.constexpr,
    FAST_SPLIT_C: tl.constexpr,
    FAST_MAGIC: tl.constexpr,
    FAST_MIN_NORMAL: tl.constexpr,
    FAST_MAX_FINITE: tl.constexpr,
    FAST_CLAMP_HI: tl.constexpr,
    FAST_OVF_BITS: tl.constexpr,
):
    """Negative control allowing FMA contraction in the Veltkamp split."""
    orig_u = x.to(tl.uint32, bitcast=True)
    ax_u = orig_u & _u32(0x7FFFFFFF)
    ax = ax_u.to(tl.float32, bitcast=True)
    xc_mag = tl.where(ax < FAST_CLAMP_HI, ax, FAST_CLAMP_HI)
    xc = _copysign_f32(xc_mag, orig_u)
    sub = (xc + FAST_MAGIC) - FAST_MAGIC
    t = FAST_SPLIT_C * xc
    nrm = t - (t - xc)
    y = tl.where(ax < FAST_MIN_NORMAL, sub, nrm)
    ovf_f = tl.full(x.shape, FAST_OVF_BITS, tl.uint32).to(tl.float32, bitcast=True)
    ovf_signed = _copysign_f32(ovf_f, orig_u)
    y = tl.where(tl.abs(y) > FAST_MAX_FINITE, ovf_signed, y)
    out = tl.where(ax_u <= _u32(0x7F800000), y, x)
    if not IS_SIGNED:
        out = tl.where(x < 0.0, 0.0, out)
    return out


# ---------------------------------------------------------------------------
# BinaryK directed RU cast (bitwise integer path, all 2^32 inputs)
# ---------------------------------------------------------------------------


@triton.jit
def cast_binaryK_up(
    x,
    IS_SIGNED: tl.constexpr,
    ALLOW_SUB: tl.constexpr,
    MAN_BITS: tl.constexpr,
    MIN_EXP: tl.constexpr,
    ROUND_BYPASS: tl.constexpr,
    ROUND_MASK: tl.constexpr,
    SAT_RULE: tl.constexpr,
    MIN_NUM: tl.constexpr,
    MAX_NUM: tl.constexpr,
    SUB_MIN_EXP_STORE: tl.constexpr,
    OVF_AWAY_BITS: tl.constexpr,
    GUARD_NORMAL: tl.constexpr = False,
):
    """Exact Triton port of ``cast_binaryK_up`` (``common/cast_binaryK.h``)."""
    target = x.to(tl.uint32, bitcast=True)
    sign = target & _u32(0x80000000)
    ax = target & _u32(0x7FFFFFFF)
    away = sign == _u32(0)

    if GUARD_NORMAL and (MIN_NUM != 0 and MAX_NUM != 0):
        wmask: tl.constexpr = 0x7FFFFFFF if IS_SIGNED else 0xFFFFFFFF
        in_norm = ((target & _u32(wmask)) - _u32(MIN_NUM)) < _u32(0x7F800000 - MIN_NUM)
        if tl.min(in_norm.to(tl.int32)) != 0:
            q_n = (ax + tl.where(away, _u32(ROUND_MASK), _u32(0))) & _u32(
                (~ROUND_MASK) & 0xFFFFFFFF
            )
            ovf_n = tl.where(away, _u32(OVF_AWAY_BITS), _u32(MAX_NUM))
            q_n = tl.where(q_n > _u32(MAX_NUM), ovf_n, q_n)
            return (q_n | sign).to(tl.float32, bitcast=True)

    target_exp = ((ax >> _u32(23)) & _u32(0xFF)).to(tl.int32) - 127
    is_nonfinite = target_exp == 128
    is_sub = (target_exp < MIN_EXP) & ALLOW_SUB

    is_nan = (ax & _u32(0x7FFFFF)) != _u32(0)
    if SAT_RULE == _TL_SAT_FINITE:
        inf_sat = _u32(MAX_NUM) | sign
    elif SAT_RULE == _TL_SAT_NONE_FINITE:
        inf_sat = _u32(0x7FC00000) | sign
    else:
        inf_sat = target
    nonfin_bits = tl.where(is_nan, target, inf_sat)

    exp_diff = MAN_BITS - (MIN_EXP - target_exp)
    ed_up = tl.maximum(exp_diff, 0)
    sh_up = tl.maximum(0, tl.minimum(23, 23 - ed_up)).to(tl.uint32)
    mask_sub_up = (_u32(1) << sh_up) - _u32(1)
    q_sub_up = tl.where(ed_up >= 23, ax, (ax + mask_sub_up) & (~mask_sub_up))
    q_sub_up_exp = ((q_sub_up >> _u32(23)) & _u32(0xFF)).to(tl.int32)
    q_sub_up = tl.where(
        ax == _u32(0),
        _u32(0),
        tl.where(
            q_sub_up_exp < SUB_MIN_EXP_STORE,
            _u32(max(SUB_MIN_EXP_STORE, 0) << 23)
            if SUB_MIN_EXP_STORE > 0
            else _u32(1 << max(23 + SUB_MIN_EXP_STORE - 1, 0)),
            q_sub_up,
        ),
    )
    q_nrm_up = ax if ROUND_BYPASS else ((ax + _u32(ROUND_MASK)) & _u32((~ROUND_MASK) & 0xFFFFFFFF))
    if MIN_NUM == 0 or MAX_NUM == 0:
        q_nrm_up = tl.where(ax == _u32(0), _u32(0), _u32(OVF_AWAY_BITS))
    else:
        q_nrm_up = tl.where(
            ax == _u32(0),
            _u32(0),
            tl.where(
                q_nrm_up < _u32(MIN_NUM),
                _u32(MIN_NUM),
                tl.where(q_nrm_up > _u32(MAX_NUM), _u32(OVF_AWAY_BITS), q_nrm_up),
            ),
        )
    pos_bits = tl.where(is_sub, q_sub_up, q_nrm_up)

    sh_dn = tl.maximum(0, tl.minimum(23, 23 - ed_up)).to(tl.uint32)
    mask_sub_dn = (_u32(1) << sh_dn) - _u32(1)
    q_sub_dn = tl.where(exp_diff < 0, _u32(0), tl.where(ed_up >= 23, ax, ax & (~mask_sub_dn)))
    q_sub_dn_exp = ((q_sub_dn >> _u32(23)) & _u32(0xFF)).to(tl.int32)
    q_sub_dn = tl.where(q_sub_dn_exp < SUB_MIN_EXP_STORE, _u32(0), q_sub_dn)
    q_nrm_dn = ax if ROUND_BYPASS else (ax & _u32((~ROUND_MASK) & 0xFFFFFFFF))
    if MIN_NUM == 0 or MAX_NUM == 0:
        q_nrm_dn = _u32(0)
    else:
        q_nrm_dn = tl.where(
            q_nrm_dn < _u32(MIN_NUM),
            _u32(0),
            tl.where(q_nrm_dn > _u32(MAX_NUM), _u32(MAX_NUM), q_nrm_dn),
        )
    neg_mag = tl.where(is_sub, q_sub_dn, q_nrm_dn)
    neg_bits = tl.where(neg_mag == _u32(0), _u32(0), neg_mag | sign)

    fin_bits = tl.where(away, pos_bits, neg_bits)
    if not IS_SIGNED:
        fin_bits = tl.where(x < 0.0, _u32(0), fin_bits)
    out_bits = tl.where(is_nonfinite, nonfin_bits, fin_bits)
    return out_bits.to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# FixedPoint RNE fast cast
# ---------------------------------------------------------------------------


@triton.jit
def cast_fixedpoint_rne_fast(
    x,
    MAGIC: tl.constexpr,
    LO: tl.constexpr,
    HI: tl.constexpr,
):
    """Exact Triton port of ``cast_fixedpoint_rne_fast`` (``common/fixedpoint_gemm.h``)."""
    magic = tl.full(x.shape, MAGIC, tl.float32)
    q = rn_sub_f32(rn_add_f32(x, magic), magic)
    q = tl.where(q > HI, HI, q)
    q = tl.where(q < LO, LO, q)
    return tl.where(x == x, q, x)


@triton.jit
def cast_fixedpoint_directed_fast(
    x,
    KIND: tl.constexpr,
    MAGIC: tl.constexpr,
    LO: tl.constexpr,
    HI: tl.constexpr,
):
    """Exact Triton port of ``cast_fixedpoint_{up,down,zero}_fast``."""
    magic = tl.full(x.shape, MAGIC, tl.float32)
    clamped = tl.where(x > HI, HI, tl.where(x < LO, LO, x))
    if KIND == _TL_SLOT_FIXEDPOINT_RU:
        added = rp_add_f32(clamped, magic)
    elif KIND == _TL_SLOT_FIXEDPOINT_RD:
        added = rm_add_f32(clamped, magic)
    else:
        added = tl.where(clamped >= 0.0, rm_add_f32(clamped, magic), rp_add_f32(clamped, magic))
    q = rn_sub_f32(added, magic)
    q_bits = q.to(tl.uint32, bitcast=True)
    q = tl.where(q_bits == _u32(0x80000000), 0.0, q)
    return tl.where(x == x, q, x)


@triton.jit
def cast_binaryK_directed(
    x,
    KIND: tl.constexpr,
    IS_SIGNED: tl.constexpr,
    MIN_NUM: tl.constexpr,
    MAX_NUM: tl.constexpr,
    OVF_AWAY_BITS: tl.constexpr,
    HALF_NUM: tl.constexpr,
    PACKED: tl.constexpr,
):
    """Exact Triton port of BinaryK/OCPFloat directed casts (RNA, RU, RD, RZ, RO)."""
    MAN_BITS: tl.constexpr = PACKED & 0x1F
    MIN_EXP: tl.constexpr = ((PACKED >> 5) & 0x1FF) - 128
    SUB_MIN_EXP_STORE: tl.constexpr = ((PACKED >> 14) & 0x3FF) - 256
    SAT_RULE: tl.constexpr = (PACKED >> 24) & 0x3
    ALLOW_SUB: tl.constexpr = ((PACKED >> 26) & 1) != 0
    PRESERVE_NEG0: tl.constexpr = ((PACKED >> 27) & 1) != 0
    ROUND_SHIFT: tl.constexpr = 23 - MAN_BITS
    ROUND_MASK: tl.constexpr = (1 << ROUND_SHIFT) - 1
    KEEP_MASK: tl.constexpr = (~ROUND_MASK) & 0x7FFFFFFF
    ROUND_TIE: tl.constexpr = 1 << (ROUND_SHIFT - 1)
    LSB_BIT: tl.constexpr = ROUND_MASK + 1

    w = x.to(tl.uint32, bitcast=True)
    ax = w & _u32(0x7FFFFFFF)
    sign = w & _u32(0x80000000)
    is_neg = sign != _u32(0)
    is_nonfinite = ax >= _u32(0x7F800000)
    is_nan = ax > _u32(0x7F800000)
    is_zero = ax == _u32(0)

    if SAT_RULE == _TL_SAT_FINITE:
        inf_mag = _u32(MAX_NUM)
    elif SAT_RULE == _TL_SAT_NONE_FINITE:
        inf_mag = _u32(0x7FC00000)
    else:
        inf_mag = _u32(0x7F800000)
    nonfin_bits = tl.where(is_nan, w, sign | inf_mag)

    target_exp = (ax >> _u32(23)).to(tl.int32) - 127
    is_sub = (target_exp < MIN_EXP) & ALLOW_SUB
    exp_diff = (MAN_BITS - MIN_EXP) + target_exp
    ed_clamped = tl.maximum(0, tl.minimum(23, exp_diff))
    sh_sub = (23 - ed_clamped).to(tl.uint32)
    mask_sub = (_u32(1) << sh_sub) - _u32(1)
    keep_sub = (~mask_sub) & _u32(0x7FFFFFFF)
    SUB_FLOOR: tl.constexpr = (
        (SUB_MIN_EXP_STORE << 23)
        if SUB_MIN_EXP_STORE > 0
        else (1 << max(23 + SUB_MIN_EXP_STORE - 1, 0))
    )

    if KIND == _TL_SLOT_BINARYK_RNA:
        q_nrm = (ax + _u32(ROUND_TIE)) & _u32(KEEP_MASK)
        q_nrm = tl.where(
            is_zero,
            _u32(0),
            tl.where(
                q_nrm > _u32(MAX_NUM),
                _u32(OVF_AWAY_BITS),
                tl.where(
                    q_nrm < _u32(MIN_NUM),
                    tl.where(ax >= _u32(HALF_NUM), _u32(MIN_NUM), _u32(0)),
                    q_nrm,
                ),
            ),
        )
        if ALLOW_SUB:
            tie_sub = (mask_sub + _u32(1)) >> _u32(1)
            q_sub_raw = tl.where(exp_diff >= 23, ax, (ax + tie_sub) & keep_sub)
            q_sub = tl.where(
                exp_diff >= -1,
                tl.where(
                    (q_sub_raw >> _u32(23)).to(tl.int32) < SUB_MIN_EXP_STORE,
                    _u32(SUB_FLOOR),
                    q_sub_raw,
                ),
                _u32(0),
            )
            mag = tl.where(is_sub, q_sub, q_nrm)
        else:
            mag = q_nrm
    elif KIND == _TL_SLOT_BINARYK_RO:
        sticky_n = tl.where((ax & _u32(ROUND_MASK)) != _u32(0), _u32(LSB_BIT), _u32(0))
        q_nrm = (ax & _u32(KEEP_MASK)) | sticky_n
        q_nrm = tl.where(
            is_zero,
            _u32(0),
            tl.where(
                q_nrm > _u32(MAX_NUM),
                _u32(OVF_AWAY_BITS),
                tl.where(q_nrm < _u32(MIN_NUM), _u32(MIN_NUM), q_nrm),
            ),
        )
        if ALLOW_SUB:
            lsb_sub = mask_sub + _u32(1)
            sticky_s = tl.where((ax & mask_sub) != _u32(0), lsb_sub, _u32(0))
            q_sub_pos = tl.where(exp_diff >= 23, ax, (ax & keep_sub) | sticky_s)
            q_sub_raw = tl.where(exp_diff > 0, q_sub_pos, ax & _u32(0x7F800000))
            q_sub = tl.where(
                is_zero,
                _u32(0),
                tl.where(
                    (q_sub_raw >> _u32(23)).to(tl.int32) < SUB_MIN_EXP_STORE,
                    _u32(SUB_FLOOR),
                    q_sub_raw,
                ),
            )
            mag = tl.where(is_sub, q_sub, q_nrm)
        else:
            mag = q_nrm
    else:
        q_nrm_up = (ax + _u32(ROUND_MASK)) & _u32(KEEP_MASK)
        q_nrm_up = tl.where(
            is_zero,
            _u32(0),
            tl.where(
                q_nrm_up < _u32(MIN_NUM),
                _u32(MIN_NUM),
                tl.where(q_nrm_up > _u32(MAX_NUM), _u32(OVF_AWAY_BITS), q_nrm_up),
            ),
        )
        q_nrm_dn = ax & _u32(KEEP_MASK)
        q_nrm_dn = tl.where(
            q_nrm_dn < _u32(MIN_NUM),
            _u32(0),
            tl.where(q_nrm_dn > _u32(MAX_NUM), _u32(MAX_NUM), q_nrm_dn),
        )
        if ALLOW_SUB:
            q_sub_up_raw = tl.where(exp_diff >= 23, ax, (ax + mask_sub) & keep_sub)
            q_sub_up = tl.where(
                is_zero,
                _u32(0),
                tl.where(
                    (q_sub_up_raw >> _u32(23)).to(tl.int32) < SUB_MIN_EXP_STORE,
                    _u32(SUB_FLOOR),
                    q_sub_up_raw,
                ),
            )
            q_sub_dn_raw = tl.where(
                exp_diff < 0, _u32(0), tl.where(exp_diff >= 23, ax, ax & keep_sub)
            )
            q_sub_dn = tl.where(
                (q_sub_dn_raw >> _u32(23)).to(tl.int32) < SUB_MIN_EXP_STORE, _u32(0), q_sub_dn_raw
            )
            mag_up = tl.where(is_sub, q_sub_up, q_nrm_up)
            mag_dn = tl.where(is_sub, q_sub_dn, q_nrm_dn)
        else:
            mag_up = q_nrm_up
            mag_dn = q_nrm_dn
        if KIND == _TL_SLOT_BINARYK_RZ:
            mag = mag_dn
        elif KIND == _TL_SLOT_BINARYK_RU:
            mag = tl.where(is_neg, mag_dn, mag_up)
        else:
            mag = tl.where(is_neg, mag_up, mag_dn)

    if PRESERVE_NEG0:
        signed_bits = sign | mag
    else:
        signed_bits = tl.where(mag == _u32(0), _u32(0), sign | mag)
    res_bits = tl.where(is_nonfinite, nonfin_bits, signed_bits)
    if not IS_SIGNED:
        res_bits = tl.where(is_neg & (~is_nan), _u32(0), res_bits)
    return res_bits.to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# SuperFP RNE fast cast
# ---------------------------------------------------------------------------


@triton.jit
def cast_superfp_rne_fast(
    x,
    IS_SIGNED: tl.constexpr,
    NORMAL_BITS: tl.constexpr,
    MIN_BITS: tl.constexpr,
    LO_BITS: tl.constexpr,
    HALF_BITS: tl.constexpr,
    FAST_SPLIT_C: tl.constexpr,
    FAST_MAX_FINITE: tl.constexpr,
    FAST_CLAMP_HI: tl.constexpr,
    FAST_OVF_BITS: tl.constexpr,
):
    """Exact Triton port of ``cast_superfp_rne_fast`` (``common/cast_superfp.h``)."""
    w = x.to(tl.uint32, bitcast=True)
    ab = w & _u32(0x7FFFFFFF)
    sign = w & _u32(0x80000000)

    # Supernormal region: nearest power of two, ties to even exponent
    q_sup = (w + _u32(0x003FFFFF) + (((~w) >> _u32(23)) & _u32(1))) & _u32(0xFF800000)

    # Normal region (including inf): Veltkamp split + saturate
    ax = ab.to(tl.float32, bitcast=True)
    clamp_hi = tl.full(x.shape, FAST_CLAMP_HI, tl.float32)
    c_splat = tl.full(x.shape, FAST_SPLIT_C, tl.float32)
    xc = tl.where(ax < clamp_hi, ax, clamp_hi)
    t = rn_mul_f32(c_splat, xc)
    nrm = rn_sub_f32(t, rn_sub_f32(t, xc))
    ovf_f = tl.full(x.shape, FAST_OVF_BITS, tl.uint32).to(tl.float32, bitcast=True)
    nrm = tl.where(nrm > FAST_MAX_FINITE, ovf_f, nrm)
    q_nrm = nrm.to(tl.uint32, bitcast=True) | sign

    # Rare region: NaN, flush to 0, or floor
    q_rare = tl.where(
        ab > _u32(0x7F800000),
        w,
        tl.where(ab > _u32(HALF_BITS), _u32(MIN_BITS) | sign, _u32(0)),
    )

    in_sup = (ab - _u32(LO_BITS)) < _u32(NORMAL_BITS - LO_BITS)
    in_nrm = (ab - _u32(NORMAL_BITS)) <= _u32(0x7F800000 - NORMAL_BITS)
    out_u = tl.where(in_sup, q_sup, tl.where(in_nrm, q_nrm, q_rare))
    out = out_u.to(tl.float32, bitcast=True)
    if not IS_SIGNED:
        out = tl.where(x < 0.0, 0.0, out)
    return out


# ---------------------------------------------------------------------------
# Generic encoded RNE slot cast
# ---------------------------------------------------------------------------


@triton.jit
def apply_rne_slot(
    x,
    KIND: tl.constexpr,
    IS_SIGNED: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    I2: tl.constexpr,
    I3: tl.constexpr,
    I4: tl.constexpr,
    F0: tl.constexpr,
    F1: tl.constexpr,
    F2: tl.constexpr,
    F3: tl.constexpr,
    F4: tl.constexpr,
):
    """Apply an encoded RNE quantizer slot (compile-time specialized)."""
    if KIND == _TL_SLOT_NONE:
        return x
    if KIND == _TL_SLOT_BINARYK_RNE:
        y = cast_binaryK_rne_fast(
            x,
            IS_SIGNED=IS_SIGNED != 0,
            MIN_NUM=I0,
            MAX_NUM=I1,
            FAST_SPLIT_C=F0,
            FAST_MAGIC=F1,
            FAST_MIN_NORMAL=F2,
            FAST_MAX_FINITE=F3,
            FAST_CLAMP_HI=F4,
            FAST_OVF_BITS=I2,
        )
        if I3 != 0:
            y = _copysign_f32(y, x.to(tl.uint32, bitcast=True))
        return y
    if KIND == _TL_SLOT_FIXEDPOINT_RNE:
        return cast_fixedpoint_rne_fast(x, MAGIC=F0, LO=F1, HI=F2)
    if KIND == _TL_SLOT_SUPERFP_RNE:
        return cast_superfp_rne_fast(
            x,
            IS_SIGNED=IS_SIGNED != 0,
            NORMAL_BITS=I0,
            MIN_BITS=I1,
            LO_BITS=I2,
            HALF_BITS=I3,
            FAST_SPLIT_C=F0,
            FAST_MAX_FINITE=F1,
            FAST_CLAMP_HI=F2,
            FAST_OVF_BITS=I4,
        )
    if (
        KIND == _TL_SLOT_FIXEDPOINT_RU
        or KIND == _TL_SLOT_FIXEDPOINT_RD
        or KIND == _TL_SLOT_FIXEDPOINT_RZ
    ):
        return cast_fixedpoint_directed_fast(x, KIND=KIND, MAGIC=F0, LO=F1, HI=F2)
    if (
        KIND == _TL_SLOT_BINARYK_RNA
        or KIND == _TL_SLOT_BINARYK_RU
        or KIND == _TL_SLOT_BINARYK_RD
        or KIND == _TL_SLOT_BINARYK_RZ
        or KIND == _TL_SLOT_BINARYK_RO
    ):
        return cast_binaryK_directed(
            x,
            KIND=KIND,
            IS_SIGNED=IS_SIGNED != 0,
            MIN_NUM=I0,
            MAX_NUM=I1,
            OVF_AWAY_BITS=I2,
            HALF_NUM=I3,
            PACKED=I4,
        )
    return x


# ---------------------------------------------------------------------------
# Philox4x32-10 PRNG + BinaryK Stochastic Rounding (SR / SR_B / SR_C)
# ---------------------------------------------------------------------------


@triton.jit
def _philox_round(c0, c1, c2, c3, k0, k1):
    SA = _u32(0xD2511F53)
    SB = _u32(0xCD9E8D57)
    lo0 = SA * c0
    hi0 = tl.umulhi(SA, c0)
    lo1 = SB * c2
    hi1 = tl.umulhi(SB, c2)
    return hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0


@triton.jit
def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """Exact 10-round Philox4x32 matching ``common/philox.h``."""
    K_A = _u32(0x9E3779B9)
    K_B = _u32(0xBB67AE85)
    for r in tl.static_range(10):
        c0, c1, c2, c3 = _philox_round(c0, c1, c2, c3, k0, k1)
        if r < 9:
            k0 = k0 + K_A
            k1 = k1 + K_B
    return c0, c1, c2, c3


@triton.jit
def cast_binaryK_sr(
    x,
    rand_u32,
    IS_SIGNED: tl.constexpr,
    MAN_BITS: tl.constexpr,
    MIN_EXP: tl.constexpr,
    SAT_RULE: tl.constexpr,
    MAX_NUM: tl.constexpr,
    OVF_AWAY_BITS: tl.constexpr,
    ST_BITS: tl.constexpr,
    ST_VARIANT: tl.constexpr,
    ST_SHIFT: tl.constexpr,
    ST_FIELD: tl.constexpr,
    ST_DRAW: tl.constexpr,
    ST_OR_V: tl.constexpr,
    ST_TIE: tl.constexpr,
    ST_KEEP: tl.constexpr,
    ST_WMASK: tl.constexpr,
    ST_LO: tl.constexpr,
    ST_SPAN: tl.constexpr,
    SUB_STEP_WORD: tl.constexpr,
    GUARD_NORMAL: tl.constexpr = False,
):
    """Exact Triton port of ``cast_binaryK_stochastic`` (SUBNORMALS mode)."""
    target = x.to(tl.uint32, bitcast=True)
    sign = target & _u32(0x80000000)
    ax = target & _u32(0x7FFFFFFF)

    in_norm = ((target & _u32(ST_WMASK)) - _u32(ST_LO)) < _u32(ST_SPAN)
    t_nrm = (
        target
        + (rand_u32 & _u32(ST_DRAW))
        + _u32(ST_OR_V)
        - ((rand_u32 >> _u32(ST_SHIFT)) & _u32(ST_TIE))
    )
    q_nrm = t_nrm & _u32(ST_KEEP)
    q_nrm_mag = q_nrm & _u32(0x7FFFFFFF)
    q_nrm_ovf = tl.where(
        q_nrm_mag > _u32(MAX_NUM),
        _u32(OVF_AWAY_BITS) | sign,
        q_nrm,
    )
    if GUARD_NORMAL:
        if tl.min(in_norm.to(tl.int32)) != 0:
            return q_nrm_ovf.to(tl.float32, bitcast=True)

    target_exp = ((ax >> _u32(23)) & _u32(0xFF)).to(tl.int32) - 127
    is_nonfinite = target_exp == 128

    is_nan = (ax & _u32(0x7FFFFF)) != _u32(0)
    if SAT_RULE == _TL_SAT_FINITE:
        inf_sat = _u32(MAX_NUM) | sign
    elif SAT_RULE == _TL_SAT_NONE_FINITE:
        inf_sat = _u32(0x7FC00000) | sign
    else:
        inf_sat = target
    nonfin_bits = tl.where(is_nan, target, inf_sat)

    is_carrier_sub = target_exp == -127
    e = tl.where(is_carrier_sub, -126, target_exp)
    m = (ax & _u32(0x7FFFFF)) | tl.where(is_carrier_sub, _u32(0), _u32(1 << 23))
    q_exp: tl.constexpr = MIN_EXP - MAN_BITS
    exp_diff = e - q_exp
    r = ((rand_u32 & _u32(0x7FFFFF)) >> _u32(ST_SHIFT)) & _u32(ST_FIELD)

    sh = 23 - exp_diff - ST_BITS - 1
    c_sh = tl.maximum(0, tl.minimum(31, sh)).to(tl.uint32)
    top2 = m >> c_sh
    low_mask = (_u32(1) << c_sh) - _u32(1)
    sticky = tl.where(sh >= 32, m != _u32(0), (m & low_mask) != _u32(0))
    if ST_VARIANT == 0:
        d_below = _u32(0)
    elif ST_VARIANT == 1:
        d_below = _u32(1)
    else:
        k_even = (ST_BITS >= 1) & ((r & _u32(1)) == _u32(0))
        d_below = tl.where(sticky | k_even, _u32(1), _u32(0))
    up_below = (top2 + (r << _u32(1)) + d_below) >= _u32(1 << (ST_BITS + 1))
    below_bits = tl.where(up_below, _u32(SUB_STEP_WORD) | sign, _u32(0))

    s_sub = tl.maximum(0, tl.minimum(31, 23 - exp_diff - ST_BITS)).to(tl.uint32)
    if ST_VARIANT == 0:
        or_sub = _u32(0)
        tie_sub = _u32(0)
    else:
        has_half = s_sub >= _u32(1)
        half_u = _u32(1) << tl.where(has_half, s_sub - _u32(1), _u32(0))
        if ST_VARIANT == 1:
            or_sub = tl.where(has_half, half_u, _u32(0))
            tie_sub = _u32(0)
        elif ST_BITS >= 1:
            or_sub = tl.where(has_half, half_u, _u32(0))
            tie_sub = tl.where(has_half, _u32(1), _u32(0))
        else:
            or_sub = tl.where(has_half, half_u - _u32(1), _u32(0))
            tie_sub = _u32(0)
    keep_sh = tl.minimum(_u32(31), s_sub + _u32(ST_BITS))
    keep_sub = ~((_u32(1) << keep_sh) - _u32(1))
    mag_sub = (ax + (r << s_sub) + or_sub - (r & tie_sub)) & keep_sub
    on_grid_bits = tl.where(mag_sub == _u32(0), _u32(0), mag_sub | sign)

    sub_bits = tl.where(exp_diff < 0, below_bits, on_grid_bits)
    outside_bits = tl.where(is_nonfinite, nonfin_bits, sub_bits)

    out_bits = tl.where(in_norm, q_nrm_ovf, outside_bits)
    out = out_bits.to(tl.float32, bitcast=True)
    if not IS_SIGNED:
        out = tl.where(x < 0.0, 0.0, out)
    return out
