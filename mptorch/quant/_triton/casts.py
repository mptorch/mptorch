"""Triton device casts & host parameter builders mirroring ``mptorch/csrc/common/``.

Every cast matches the corresponding binary32 CUDA cast bit for bit (including
unsigned zero, NaN payload preservation, saturation rules, and Philox4x32-10
stochastic rounding). Non-contracting PTX ``.rn.f32`` inline assembly is used
for Veltkamp splits and subnormal magic-additions so Triton's default FP fusion
cannot contract them into FMAs.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

import triton
import triton.language as tl

from mptorch.number import (
    BinaryK,
    Domain,
    FixedPoint,
    OCPFloat,
    RoundMode,
    SaturationMode,
    SubnormalsMode,
    SuperFP,
)

# SaturationRule enum values mirroring common/bit_helper.h
SAT_RULE_FINITE = 0
SAT_RULE_PROPAGATE = 1
SAT_RULE_NONE_EXTENDED = 2
SAT_RULE_NONE_FINITE = 3
_TL_SAT_FINITE = tl.constexpr(SAT_RULE_FINITE)
_TL_SAT_NONE_FINITE = tl.constexpr(SAT_RULE_NONE_FINITE)

# SubnormalsMode integer codes mirroring common/modes.h
SUB_SUBNORMALS = 0
SUB_NORMALS = 1
SUB_EXTENDED_NORMALS = 2

# Slot kind codes for generic Triton slot dispatch
SLOT_NONE = 0
SLOT_BINARYK_RNE = 1
SLOT_FIXEDPOINT_RNE = 2
SLOT_SUPERFP_RNE = 3
_TL_SLOT_NONE = tl.constexpr(SLOT_NONE)
_TL_SLOT_BINARYK_RNE = tl.constexpr(SLOT_BINARYK_RNE)
_TL_SLOT_FIXEDPOINT_RNE = tl.constexpr(SLOT_FIXEDPOINT_RNE)
_TL_SLOT_SUPERFP_RNE = tl.constexpr(SLOT_SUPERFP_RNE)


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _pow2_f32(e: int) -> float:
    return math.ldexp(1.0, e)


def _saturation_rule(sat: SaturationMode, domain: Domain) -> int:
    if sat == SaturationMode.SAT_FINITE:
        return SAT_RULE_FINITE
    if sat == SaturationMode.SAT_PROPAGATE:
        return SAT_RULE_PROPAGATE
    return SAT_RULE_NONE_FINITE if domain == Domain.FINITE else SAT_RULE_NONE_EXTENDED


def _resolve_domain(sat: SaturationMode, domain: Domain | None) -> Domain:
    if domain is not None:
        return domain
    return Domain.FINITE if sat == SaturationMode.SAT_FINITE else Domain.EXTENDED


# ---------------------------------------------------------------------------
# Host parameter builders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinaryKParams:
    man_bits: int
    exp_bits: int
    bias: int
    is_signed: bool
    subnormals_mode: int
    min_exp: int
    round_bypass: bool
    round_mask: int
    round_tie: int
    round_shift: int
    saturation_rule: int
    min_num: int
    half_num: int
    max_num: int
    subnormal_min_exponent_store: int
    fast_rne: bool
    fast_split_c: float
    fast_magic: float
    fast_min_normal: float
    fast_max_finite: float
    fast_clamp_hi: float
    fast_ovf_bits: int
    ovf_away_bits: int


def make_binaryK_params(
    K: int,
    P: int,
    bias: int | None = None,
    is_signed: bool = True,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    reserved_codes: int | None = None,
) -> BinaryKParams:
    """Exact Python mirror of ``make_binaryK_params<float>`` in ``common/cast_binaryK.h``."""
    dom = _resolve_domain(saturation_mode, domain)
    man_bits = P - 1
    exp_bits = (K - P) if is_signed else (K - P + 1)
    if bias is None:
        bias = 1 << (K - P - 1) if is_signed else 1 << (K - P)
    min_exp = -bias + 1

    round_bypass = man_bits >= 23
    if round_bypass:
        round_mask = 0
        round_tie = 0
        round_shift = 0
    else:
        round_shift = 23 - man_bits
        round_mask = (1 << round_shift) - 1
        round_tie = 1 << (round_shift - 1)

    sat_rule = _saturation_rule(saturation_mode, dom)
    if reserved_codes is None:
        reserved_codes = (1 if dom == Domain.EXTENDED else 0) + (0 if is_signed else 1)
    extended_normals = subnormals_mode == SubnormalsMode.EXTENDED_NORMALS
    man = min(man_bits, 23)
    min_exponent_store = -(bias - 1) + 127 - (1 if extended_normals else 0)
    floor_field = min_exponent_store + (1 if (extended_normals and man == 0) else 0)
    if floor_field <= 0 or floor_field > 254:
        min_num = 0
        half_num = 0
    else:
        min_num = (min_exponent_store << 23) + ((1 << (23 - man)) if extended_normals else 0)
        floor_bits = min_num >> 23
        if floor_bits >= 2:
            half_num = min_num - (1 << 23)
        else:
            sig = (min_num & 0x7FFFFF) | (1 << 23)
            half_num = (sig >> 1) + (sig & (sig >> 1) & 1)

    codes = 1 << man
    top_code = codes - 1 - reserved_codes
    top_field = (1 << exp_bits) - 1
    while top_code < 0:
        top_code += codes
        top_field -= 1
    top_exp = top_field - bias
    if top_field < 1 or top_exp < -126:
        max_num = 0
    elif top_exp > 127:
        max_num = (254 << 23) | ((codes - 1) << (23 - man))
    else:
        max_num = ((top_exp + 127) << 23) | (top_code << (23 - man))

    sub_min_exp_store = -(bias - 1) - man_bits + 127

    e_split = 23 - man_bits
    e_magic = 23 + min_exp - man_bits
    max_exp = (max_num >> 23) - 127
    fast_rne = (
        1 <= man_bits <= 22
        and saturation_mode != SaturationMode.SAT_PROPAGATE
        and max_num != 0
        and -126 <= min_exp <= 126
        and min_exp - man_bits >= -125
        and -126 <= e_magic <= 126
        and max_exp <= 126
        and max_exp + e_split + 3 <= 128
        and min_exp <= max_exp
    )
    qnan_bits = 0x7FC00000
    inf_bits = 0x7F800000
    ovf_away_bits = (
        inf_bits
        if sat_rule == SAT_RULE_NONE_EXTENDED
        else (qnan_bits if sat_rule == SAT_RULE_NONE_FINITE else max_num)
    )
    if fast_rne:
        fast_split_c = _pow2_f32(e_split) + 1.0
        fast_magic = 1.5 * _pow2_f32(e_magic)
        fast_min_normal = _pow2_f32(min_exp)
        fast_max_finite = _u32_to_f32(max_num)
        fast_clamp_hi = 2.0 * fast_max_finite
        fast_ovf_bits = ovf_away_bits if saturation_mode == SaturationMode.SAT_NONE else max_num
    else:
        fast_split_c = 1.0
        fast_magic = 1.0
        fast_min_normal = 0.0
        fast_max_finite = 0.0
        fast_clamp_hi = 0.0
        fast_ovf_bits = 0

    sub_code = (
        SUB_SUBNORMALS
        if subnormals_mode == SubnormalsMode.SUBNORMALS
        else (SUB_NORMALS if subnormals_mode == SubnormalsMode.NORMALS else SUB_EXTENDED_NORMALS)
    )
    return BinaryKParams(
        man_bits=man_bits,
        exp_bits=exp_bits,
        bias=bias,
        is_signed=is_signed,
        subnormals_mode=sub_code,
        min_exp=min_exp,
        round_bypass=round_bypass,
        round_mask=round_mask,
        round_tie=round_tie,
        round_shift=round_shift,
        saturation_rule=sat_rule,
        min_num=min_num,
        half_num=half_num,
        max_num=max_num,
        subnormal_min_exponent_store=sub_min_exp_store,
        fast_rne=fast_rne,
        fast_split_c=fast_split_c,
        fast_magic=fast_magic,
        fast_min_normal=fast_min_normal,
        fast_max_finite=fast_max_finite,
        fast_clamp_hi=fast_clamp_hi,
        fast_ovf_bits=fast_ovf_bits,
        ovf_away_bits=ovf_away_bits,
    )


@dataclass(frozen=True)
class StochasticBinaryKParams:
    bits: int
    variant: int
    shift: int
    field: int
    draw: int
    or_v: int
    tie: int
    keep: int
    wmask: int
    lo: int
    span: int
    sub_step_word: int


def _sr_pow2_word(e: int) -> int:
    if e >= -126:
        return (e + 127) << 23
    if e >= -149:
        return 1 << (e + 149)
    return 0


def _sr_field_word(e: int) -> int:
    f = e + 127
    if f <= 0:
        return 0
    if f >= 0xFF:
        return 0xFF << 23
    return f << 23


def make_stochastic_binaryK_params(
    p: BinaryKParams, prng_bits: int, variant: int = 0
) -> StochasticBinaryKParams:
    """Exact Python mirror of ``make_stochastic_binaryK<float>``."""
    shift = 23 - p.man_bits - prng_bits
    field = (1 << prng_bits) - 1
    draw = field << shift
    or_v = 0
    tie = 0
    if shift >= 1 and variant != 0:
        half_unit = 1 << (shift - 1)
        if variant == 1:
            or_v = half_unit
        elif prng_bits >= 1:
            or_v = half_unit
            tie = 1
        else:
            or_v = half_unit - 1
    keep = (~((1 << (shift + prng_bits)) - 1)) & 0xFFFFFFFF
    wmask = 0x7FFFFFFF if p.is_signed else 0xFFFFFFFF
    lo = _sr_field_word(p.min_exp) if p.subnormals_mode == SUB_SUBNORMALS else p.min_num
    inf = 0x7F800000
    span = (inf - lo) if lo < inf else 0
    sub_step_word = _sr_pow2_word(p.min_exp - p.man_bits)
    return StochasticBinaryKParams(
        bits=prng_bits,
        variant=variant,
        shift=shift,
        field=field,
        draw=draw,
        or_v=or_v,
        tie=tie,
        keep=keep,
        wmask=wmask,
        lo=lo,
        span=span,
        sub_step_word=sub_step_word,
    )


@dataclass(frozen=True)
class FixedPointFastParams:
    on: bool
    magic: float
    lo: float
    hi: float


def make_fixedpoint_fast_params(
    wl: int, fl: int, is_signed: bool = True, symmetric: bool = False
) -> FixedPointFastParams:
    """Exact Python mirror of ``make_fixedpoint_fast`` in ``common/fixedpoint_gemm.h``."""
    mag_bits = wl - (1 if is_signed else 0)
    on = (1 <= mag_bits <= 22) and (-103 <= fl <= 125)
    step = math.ldexp(1.0, -fl) if on else 1.0
    if is_signed:
        max_code = (1 << (wl - 1)) - 1
        min_code = -max_code if symmetric else -(1 << (wl - 1))
    else:
        max_code = (1 << wl) - 1
        min_code = 0
    magic = 1.5 * _pow2_f32(23 - fl) if on else 1.0
    return FixedPointFastParams(on=on, magic=magic, lo=min_code * step, hi=max_code * step)


@dataclass(frozen=True)
class SuperFPFastParams:
    fast_rne: bool
    is_signed: bool
    normal_bits: int
    min_bits: int
    lo_bits: int
    half_bits: int
    fast_split_c: float
    fast_max_finite: float
    fast_clamp_hi: float
    fast_ovf_bits: int


def make_superfp_fast_params(
    man_bits: int,
    exp_bits: int,
    normal_binades: int,
    bias: int,
    is_signed: bool = True,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
) -> SuperFPFastParams:
    """Exact Python mirror of ``make_superfp_params<float>`` fast-path constants."""
    dom = _resolve_domain(saturation_mode, domain)
    normal_cutoff = ((1 << exp_bits) - 1 - bias) - normal_binades + 1
    span = (1 << exp_bits) - normal_binades
    cutoff = normal_cutoff - span * (1 << man_bits) + 1
    floor = -(1 << 30)
    supernormal_cutoff = (floor + ((cutoff - floor) & 1)) if cutoff < floor else cutoff

    sat_rule = _saturation_rule(saturation_mode, dom)
    reserved_codes = (1 if dom == Domain.EXTENDED else 0) + (0 if is_signed else 1)
    man = min(man_bits, 23)
    codes = 1 << man
    top_code = codes - 1 - reserved_codes
    top_field = (1 << exp_bits) - 1
    while top_code < 0:
        top_code += codes
        top_field -= 1
    top_exp = top_field - bias
    if top_field < 1 or top_exp < -126:
        max_num = 0
    elif top_exp > 127:
        max_num = (254 << 23) | ((codes - 1) << (23 - man))
    else:
        max_num = ((top_exp + 127) << 23) | (top_code << (23 - man))

    no_underflow = supernormal_cutoff <= -127
    e_split = 23 - man_bits
    max_exp = (max_num >> 23) - 127
    fast_rne = (
        1 <= man_bits <= 22
        and saturation_mode != SaturationMode.SAT_PROPAGATE
        and max_num != 0
        and -126 <= normal_cutoff <= 126
        and (no_underflow or (-125 <= supernormal_cutoff <= 126))
        and max_exp <= 126
        and max_exp + e_split + 3 <= 128
        and normal_cutoff <= max_exp
    )
    if fast_rne:
        fast_split_c = _pow2_f32(e_split) + 1.0
        normal_bits = _f32_to_u32(_pow2_f32(normal_cutoff))
        min_bits = 0 if no_underflow else _f32_to_u32(_pow2_f32(supernormal_cutoff))
        lo_bits = min_bits | 0x00400000
        half_bits = 0x003FFFFF if no_underflow else _f32_to_u32(_pow2_f32(supernormal_cutoff - 1))
        fast_max_finite = _u32_to_f32(max_num)
        fast_clamp_hi = 2.0 * fast_max_finite
        qnan_bits = 0x7FC00000
        inf_bits = 0x7F800000
        ovf_bits = qnan_bits if sat_rule == SAT_RULE_NONE_FINITE else inf_bits
        fast_ovf_bits = ovf_bits if saturation_mode == SaturationMode.SAT_NONE else max_num
    else:
        fast_split_c = 1.0
        normal_bits = 0
        min_bits = 0
        lo_bits = 0
        half_bits = 0
        fast_max_finite = 0.0
        fast_clamp_hi = 0.0
        fast_ovf_bits = 0
    return SuperFPFastParams(
        fast_rne=fast_rne,
        is_signed=is_signed,
        normal_bits=normal_bits,
        min_bits=min_bits,
        lo_bits=lo_bits,
        half_bits=half_bits,
        fast_split_c=fast_split_c,
        fast_max_finite=fast_max_finite,
        fast_clamp_hi=fast_clamp_hi,
        fast_ovf_bits=fast_ovf_bits,
    )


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
    fmt = slot.fmt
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
