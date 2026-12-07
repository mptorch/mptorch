"""Pure-Python binary32 cast parameter builders mirroring ``mptorch/csrc/common/``.

Shared between TorchInductor lowerings (``_inductor.py``), validation helpers
(``mac.py``), and optional Triton device casts (``_triton/casts.py``) with zero
``triton`` dependency so macOS and CPU-only environments never import ``triton``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from mptorch.number import (
    BinaryK,
    BlockFormat,
    Domain,
    OCPFloat,
    SaturationMode,
    SubnormalsMode,
)
from mptorch.number.presets import E8M0

# SaturationRule enum values mirroring common/bit_helper.h
SAT_RULE_FINITE = 0
SAT_RULE_PROPAGATE = 1
SAT_RULE_NONE_EXTENDED = 2
SAT_RULE_NONE_FINITE = 3

# SubnormalsMode integer codes mirroring common/modes.h
SUB_SUBNORMALS = 0
SUB_NORMALS = 1
SUB_EXTENDED_NORMALS = 2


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


def mxfp8_format_is_e5m2(fmt: BlockFormat) -> bool | None:
    """Return ``False`` for MXFP8 E4M3, ``True`` for MXFP8 E5M2, or ``None``."""
    if (
        not isinstance(fmt, BlockFormat)
        or fmt.block_size != 32
        or fmt.block_rows != 1
        or fmt.scale != E8M0
        or fmt.has_tensor_scale
    ):
        return None
    elem = fmt.elem
    if isinstance(elem, OCPFloat):
        if (
            elem.man_bits == 3
            and elem.exp_bits == 4
            and elem.bias == 7
            and elem.reserved_codes == 1
        ):
            return False
        if (
            elem.man_bits == 2
            and elem.exp_bits == 5
            and elem.bias == 15
            and elem.reserved_codes == 4
        ):
            return True
        return None
    if isinstance(elem, BinaryK):
        if (
            elem.K == 8
            and elem.P == 4
            and elem.bias == 7
            and elem.is_signed
            and fmt.elem_max == 448.0
            and fmt.nan_code == 0x7F
            and fmt.inf_code is None
        ):
            return False
        if (
            elem.K == 8
            and elem.P == 3
            and elem.bias == 15
            and elem.is_signed
            and fmt.elem_max == 57344.0
            and fmt.nan_code == 0x7F
            and fmt.inf_code == 0x7C
        ):
            return True
    return None
