"""TorchInductor lowerings for deterministic binary32 elementwise quantizers.

Allows ``torch.compile`` on CUDA to fuse ``binaryK_quant`` / ``binaryK_quant_``,
``ocp_quant`` / ``ocp_quant_``, ``superfp_quant`` / ``superfp_quant_``, and
``fixedpoint_quant`` / ``fixedpoint_quant_`` (across supported deterministic
rounding modes) directly into adjacent Triton pointwise kernels (e.g.,
``exp``/``sub``/``div`` in softmax, activations, and norms), eliminating DRAM
round-trips while keeping exact bit-for-bit parity via non-contracting PTX
``.rn.f32`` / ``.rp.f32`` / ``.rm.f32`` inline assembly.

Registered lazily when ``torch._inductor.lowering`` is imported so importing
``mptorch`` pays zero TorchInductor import overhead. Disable with
``MPTORCH_INDUCTOR_LOWERING=0`` or ``MPTORCH_TRITON=0``.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from typing import Any

import torch

from mptorch.number.modes import Domain, RoundMode, SaturationMode, SubnormalsMode

_REGISTERED = False
_HOOK_INSTALLED = False


def _decode_sat_code(sat_code: int) -> tuple[SaturationMode, Domain]:
    """The pair the kernels decode from a saturation code (``common/modes.h``'s
    ``saturation_of`` and ``domain_of``): SatPropagate in the finite domain is
    SatFinite, as P3109 makes them one."""
    sat_mode = SaturationMode(sat_code & 3)
    default_dom = Domain.FINITE if sat_mode is SaturationMode.SAT_FINITE else Domain.EXTENDED
    if sat_code & 4:
        domain = Domain.EXTENDED if default_dom is Domain.FINITE else Domain.FINITE
    else:
        domain = default_dom
    if sat_mode is SaturationMode.SAT_PROPAGATE and domain is Domain.FINITE:
        sat_mode = SaturationMode.SAT_FINITE
    return sat_mode, domain


def _lowering_enabled(x: Any) -> bool:
    if os.environ.get("MPTORCH_INDUCTOR_LOWERING", "1") == "0":
        return False
    if os.environ.get("MPTORCH_TRITON", "1") == "0":
        return False
    dev = x.get_device()
    if dev is None or dev.type != "cuda":
        return False
    return x.get_dtype() in (torch.float32, torch.float16, torch.bfloat16)


def _rn_mul_f32(ops: Any, a: Any, b: Any) -> Any:
    return ops.inline_asm_elementwise(
        a, b, asm="mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", dtype=torch.float32
    )


def _rn_sub_f32(ops: Any, a: Any, b: Any) -> Any:
    return ops.inline_asm_elementwise(
        a, b, asm="sub.rn.f32 $0, $1, $2;", constraints="=f,f,f", dtype=torch.float32
    )


def _rn_add_f32(ops: Any, a: Any, b: Any) -> Any:
    return ops.inline_asm_elementwise(
        a, b, asm="add.rn.f32 $0, $1, $2;", constraints="=f,f,f", dtype=torch.float32
    )


def _rp_add_f32(ops: Any, a: Any, b: Any) -> Any:
    return ops.inline_asm_elementwise(
        a, b, asm="add.rp.f32 $0, $1, $2;", constraints="=f,f,f", dtype=torch.float32
    )


def _rm_add_f32(ops: Any, a: Any, b: Any) -> Any:
    return ops.inline_asm_elementwise(
        a, b, asm="add.rm.f32 $0, $1, $2;", constraints="=f,f,f", dtype=torch.float32
    )


def _emit_binaryK_rne_fast(
    ops: Any,
    x: Any,
    orig_dtype: torch.dtype,
    p: Any,
    preserve_neg_zero: bool,
) -> Any:
    if orig_dtype is not torch.float32:
        x = ops.to_dtype(x, torch.float32)

    c_zero = ops.constant(0, torch.int32)
    c_abs_mask = ops.constant(0x7FFFFFFF, torch.int32)
    c_sign_mask = ops.constant(-0x80000000, torch.int32)
    c_inf = ops.constant(0x7F800000, torch.int32)
    c_min_num = ops.constant(p.min_num, torch.int32)
    c_max_num = ops.constant(p.max_num, torch.int32)
    c_ovf = ops.constant(p.fast_ovf_bits, torch.int32)

    x_bits = ops.to_dtype_bitcast(x, torch.int32, torch.float32)
    ax_bits = ops.bitwise_and(x_bits, c_abs_mask)
    sign_bits = ops.bitwise_and(x_bits, c_sign_mask)
    is_nan = ops.gt(ax_bits, c_inf)

    ax = ops.to_dtype_bitcast(ax_bits, torch.float32, torch.int32)
    cx = ops.minimum(ax, ops.constant(p.fast_clamp_hi, torch.float32))
    t = _rn_mul_f32(ops, cx, ops.constant(p.fast_split_c, torch.float32))
    hi_normal = _rn_sub_f32(ops, t, _rn_sub_f32(ops, t, cx))
    hi_normal_bits = ops.to_dtype_bitcast(hi_normal, torch.int32, torch.float32)

    is_sub = ops.lt(ax_bits, c_min_num)
    if p.subnormals_mode == 0:  # SUBNORMALS
        magic = ops.constant(p.fast_magic, torch.float32)
        hi_sub = _rn_sub_f32(ops, _rn_add_f32(ops, cx, magic), magic)
        hi_sub_bits = ops.to_dtype_bitcast(hi_sub, torch.int32, torch.float32)
        mag_bits = ops.where(is_sub, hi_sub_bits, hi_normal_bits)
    else:
        c_half_num = ops.constant(p.half_num, torch.int32)
        uflow_bits = ops.where(ops.gt(ax_bits, c_half_num), c_min_num, c_zero)
        mag_bits = ops.where(is_sub, uflow_bits, hi_normal_bits)

    is_ovf = ops.gt(mag_bits, c_max_num)
    out_mag = ops.where(is_ovf, c_ovf, mag_bits)

    if preserve_neg_zero:
        signed_bits = ops.bitwise_or(sign_bits, out_mag)
    else:
        is_zero = ops.eq(out_mag, c_zero)
        signed_bits = ops.where(is_zero, c_zero, ops.bitwise_or(sign_bits, out_mag))

    if not p.is_signed:
        is_neg = ops.lt(x_bits, c_zero)
        signed_bits = ops.where(is_neg, c_zero, signed_bits)

    res_bits = ops.where(is_nan, x_bits, signed_bits)
    res = ops.to_dtype_bitcast(res_bits, torch.float32, torch.int32)
    if orig_dtype is not torch.float32:
        res = ops.to_dtype(res, orig_dtype)
    return res


def _emit_binaryK_directed(
    ops: Any,
    x: Any,
    orig_dtype: torch.dtype,
    p: Any,
    round_mode: int,
    preserve_neg_zero: bool,
) -> Any:
    """Bit-exact Inductor IR lowering for BinaryK / OCPFloat directed modes
    (RNA, RU, RD, RZ, RO) in binary32."""
    if orig_dtype is not torch.float32:
        x = ops.to_dtype(x, torch.float32)

    c_zero = ops.constant(0, torch.int32)
    c_one = ops.constant(1, torch.int32)
    c_abs_mask = ops.constant(0x7FFFFFFF, torch.int32)
    c_sign_mask = ops.constant(-0x80000000, torch.int32)
    c_inf = ops.constant(0x7F800000, torch.int32)
    c_man_mask = ops.constant(0x007FFFFF, torch.int32)
    c_23 = ops.constant(23, torch.int32)
    c_min_num = ops.constant(p.min_num, torch.int32)
    c_half_num = ops.constant(p.half_num, torch.int32)
    c_max_num = ops.constant(p.max_num, torch.int32)
    c_ovf_away = ops.constant(p.ovf_away_bits, torch.int32)
    c_round_mask = ops.constant(p.round_mask, torch.int32)
    c_keep_mask = ops.constant((~p.round_mask) & 0x7FFFFFFF, torch.int32)
    c_round_tie = ops.constant(p.round_tie, torch.int32)
    c_lsb = ops.constant(p.round_mask + 1, torch.int32)

    x_bits = ops.to_dtype_bitcast(x, torch.int32, torch.float32)
    ax = ops.bitwise_and(x_bits, c_abs_mask)
    sign_bits = ops.bitwise_and(x_bits, c_sign_mask)
    is_neg = ops.lt(x_bits, c_zero)
    is_nonfinite = ops.ge(ax, c_inf)
    is_nan = ops.gt(ax, c_inf)
    is_zero_in = ops.eq(ax, c_zero)

    # Non-finite (Inf saturation; NaN passes through unchanged)
    if p.saturation_rule == 0:  # SAT_FINITE
        inf_mag = c_max_num
    elif p.saturation_rule == 3:  # SAT_NONE_FINITE
        inf_mag = ops.constant(0x7FC00000, torch.int32)
    else:
        inf_mag = c_inf
    nonfin_bits = ops.where(is_nan, x_bits, ops.bitwise_or(sign_bits, inf_mag))

    allow_sub = p.subnormals_mode == 0
    target_exp = ops.sub(ops.rshift(ax, c_23), ops.constant(127, torch.int32))
    is_sub = ops.lt(target_exp, ops.constant(p.min_exp, torch.int32)) if allow_sub else None

    # Precompute subnormal shift parameters (all in [0, 23], non-negative int32)
    if allow_sub:
        exp_diff = ops.sub(ops.constant(p.man_bits - p.min_exp, torch.int32), ops.neg(target_exp))
        ed_clamped = ops.maximum(c_zero, ops.minimum(c_23, exp_diff))
        sh_sub = ops.sub(c_23, ed_clamped)
        mask_sub = ops.sub(ops.lshift(c_one, sh_sub), c_one)
        keep_sub = ops.bitwise_and(ops.bitwise_not(mask_sub), c_abs_mask)
        sub_min_exp_store = p.subnormal_min_exponent_store
        if sub_min_exp_store > 0:
            sub_floor_word = ops.constant(sub_min_exp_store << 23, torch.int32)
        else:
            sub_floor_word = ops.constant(1 << max(23 + sub_min_exp_store - 1, 0), torch.int32)
        c_sub_min_store = ops.constant(sub_min_exp_store, torch.int32)

    if round_mode == RoundMode.RNA.value:
        # Normal arm: add tie, clear mask
        q_nrm = ax if p.round_bypass else ops.bitwise_and(ops.add(ax, c_round_tie), c_keep_mask)
        q_nrm = ops.where(
            is_zero_in,
            c_zero,
            ops.where(
                ops.gt(q_nrm, c_max_num),
                c_ovf_away,
                ops.where(
                    ops.lt(q_nrm, c_min_num),
                    ops.where(ops.ge(ax, c_half_num), c_min_num, c_zero),
                    q_nrm,
                ),
            ),
        )
        if allow_sub:
            assert is_sub is not None
            tie_sub = ops.rshift(ops.add(mask_sub, c_one), c_one)
            q_sub_raw = ops.where(
                ops.ge(exp_diff, c_23),
                ax,
                ops.bitwise_and(ops.add(ax, tie_sub), keep_sub),
            )
            # exp_diff == -1 rounds up to min subnormal (tie goes away)
            not_uflow = ops.ge(exp_diff, ops.constant(-1, torch.int32))
            q_sub = ops.where(
                not_uflow,
                ops.where(
                    ops.lt(ops.rshift(q_sub_raw, c_23), c_sub_min_store),
                    sub_floor_word,
                    q_sub_raw,
                ),
                c_zero,
            )
            mag_bits = ops.where(is_sub, q_sub, q_nrm)
        else:
            mag_bits = q_nrm
    elif round_mode == RoundMode.RO.value:
        # Normal arm: truncate + OR sticky into kept LSB
        if p.round_bypass:
            q_nrm = ax
        else:
            sticky_n = ops.where(ops.ne(ops.bitwise_and(ax, c_round_mask), c_zero), c_lsb, c_zero)
            q_nrm = ops.bitwise_or(ops.bitwise_and(ax, c_keep_mask), sticky_n)
        q_nrm = ops.where(
            is_zero_in,
            c_zero,
            ops.where(
                ops.gt(q_nrm, c_max_num),
                c_ovf_away,
                ops.where(ops.lt(q_nrm, c_min_num), c_min_num, q_nrm),
            ),
        )
        if allow_sub:
            assert is_sub is not None
            lsb_sub = ops.add(mask_sub, c_one)
            sticky_sub = ops.where(ops.ne(ops.bitwise_and(ax, mask_sub), c_zero), lsb_sub, c_zero)
            q_sub_pos = ops.where(
                ops.ge(exp_diff, c_23),
                ax,
                ops.bitwise_or(ops.bitwise_and(ax, keep_sub), sticky_sub),
            )
            q_sub_raw = ops.where(
                ops.gt(exp_diff, c_zero),
                q_sub_pos,
                ops.bitwise_and(ax, ops.bitwise_and(ops.bitwise_not(c_man_mask), c_abs_mask)),
            )
            q_sub = ops.where(
                is_zero_in,
                c_zero,
                ops.where(
                    ops.lt(ops.rshift(q_sub_raw, c_23), c_sub_min_store),
                    sub_floor_word,
                    q_sub_raw,
                ),
            )
            mag_bits = ops.where(is_sub, q_sub, q_nrm)
        else:
            mag_bits = q_nrm
    else:
        # RU, RD, RZ: combine magnitude-away and magnitude-toward-zero
        # Away arm
        q_nrm_up = ax if p.round_bypass else ops.bitwise_and(ops.add(ax, c_round_mask), c_keep_mask)
        q_nrm_up = ops.where(
            is_zero_in,
            c_zero,
            ops.where(
                ops.lt(q_nrm_up, c_min_num),
                c_min_num,
                ops.where(ops.gt(q_nrm_up, c_max_num), c_ovf_away, q_nrm_up),
            ),
        )
        # Toward-zero arm
        q_nrm_dn = ax if p.round_bypass else ops.bitwise_and(ax, c_keep_mask)
        q_nrm_dn = ops.where(
            ops.lt(q_nrm_dn, c_min_num),
            c_zero,
            ops.where(ops.gt(q_nrm_dn, c_max_num), c_max_num, q_nrm_dn),
        )
        if allow_sub:
            assert is_sub is not None
            q_sub_up_raw = ops.where(
                ops.ge(exp_diff, c_23),
                ax,
                ops.bitwise_and(ops.add(ax, mask_sub), keep_sub),
            )
            q_sub_up = ops.where(
                is_zero_in,
                c_zero,
                ops.where(
                    ops.lt(ops.rshift(q_sub_up_raw, c_23), c_sub_min_store),
                    sub_floor_word,
                    q_sub_up_raw,
                ),
            )
            q_sub_dn_raw = ops.where(
                ops.lt(exp_diff, c_zero),
                c_zero,
                ops.where(ops.ge(exp_diff, c_23), ax, ops.bitwise_and(ax, keep_sub)),
            )
            q_sub_dn = ops.where(
                ops.lt(ops.rshift(q_sub_dn_raw, c_23), c_sub_min_store),
                c_zero,
                q_sub_dn_raw,
            )
            mag_up = ops.where(is_sub, q_sub_up, q_nrm_up)
            mag_dn = ops.where(is_sub, q_sub_dn, q_nrm_dn)
        else:
            mag_up = q_nrm_up
            mag_dn = q_nrm_dn

        if round_mode == RoundMode.RZ.value:
            mag_bits = mag_dn
        elif round_mode == RoundMode.RU.value:
            mag_bits = ops.where(is_neg, mag_dn, mag_up)
        else:  # RoundMode.RD
            mag_bits = ops.where(is_neg, mag_up, mag_dn)

    if preserve_neg_zero:
        signed_bits = ops.bitwise_or(sign_bits, mag_bits)
    else:
        signed_bits = ops.where(
            ops.eq(mag_bits, c_zero), c_zero, ops.bitwise_or(sign_bits, mag_bits)
        )

    res_bits = ops.where(is_nonfinite, nonfin_bits, signed_bits)
    if not p.is_signed:
        res_bits = ops.where(ops.and_(is_neg, ops.le(ax, c_inf)), c_zero, res_bits)
    res = ops.to_dtype_bitcast(res_bits, torch.float32, torch.int32)
    if orig_dtype is not torch.float32:
        res = ops.to_dtype(res, orig_dtype)
    return res


def _emit_superfp_rne_fast(
    ops: Any,
    x: Any,
    orig_dtype: torch.dtype,
    sp: Any,
) -> Any:
    if orig_dtype is not torch.float32:
        x = ops.to_dtype(x, torch.float32)

    c_zero = ops.constant(0, torch.int32)
    c_one = ops.constant(1, torch.int32)
    c_23 = ops.constant(23, torch.int32)
    c_abs_mask = ops.constant(0x7FFFFFFF, torch.int32)
    c_sign_mask = ops.constant(-0x80000000, torch.int32)
    c_inf = ops.constant(0x7F800000, torch.int32)
    c_exp_mask = ops.constant(0x7F800000, torch.int32)
    c_lo = ops.constant(sp.lo_bits, torch.int32)
    c_normal = ops.constant(sp.normal_bits, torch.int32)
    c_min = ops.constant(sp.min_bits, torch.int32)
    c_half = ops.constant(sp.half_bits, torch.int32)
    c_ovf = ops.constant(sp.fast_ovf_bits, torch.int32)

    x_bits = ops.to_dtype_bitcast(x, torch.int32, torch.float32)
    ab = ops.bitwise_and(x_bits, c_abs_mask)
    sign_bits = ops.bitwise_and(x_bits, c_sign_mask)

    # Supernormal region: nearest power of two, ties to even exponent.
    # ab < normal_bits <= 0x7F000000 so positive int32 arithmetic cannot overflow bit 31.
    even_field = ops.bitwise_xor(ops.bitwise_and(ops.rshift(ab, c_23), c_one), c_one)
    q_sup_mag = ops.bitwise_and(
        ops.add(ops.add(ab, ops.constant(0x003FFFFF, torch.int32)), even_field),
        c_exp_mask,
    )
    q_sup = ops.bitwise_or(q_sup_mag, sign_bits)

    # Normal region (including inf): Veltkamp split + saturate
    ax = ops.to_dtype_bitcast(ab, torch.float32, torch.int32)
    xc = ops.minimum(ax, ops.constant(sp.fast_clamp_hi, torch.float32))
    t = _rn_mul_f32(ops, xc, ops.constant(sp.fast_split_c, torch.float32))
    nrm = _rn_sub_f32(ops, t, _rn_sub_f32(ops, t, xc))
    nrm_bits = ops.to_dtype_bitcast(nrm, torch.int32, torch.float32)
    max_bits = ops.constant(
        int(torch.tensor(sp.fast_max_finite, dtype=torch.float32).view(torch.int32).item()),
        torch.int32,
    )
    q_nrm = ops.bitwise_or(ops.where(ops.gt(nrm_bits, max_bits), c_ovf, nrm_bits), sign_bits)

    # Rare region: NaN passes through, below half flushes to +0.0, else floor
    q_rare = ops.where(
        ops.gt(ab, c_inf),
        x_bits,
        ops.where(ops.gt(ab, c_half), ops.bitwise_or(c_min, sign_bits), c_zero),
    )

    in_sup = ops.and_(ops.ge(ab, c_lo), ops.lt(ab, c_normal))
    in_nrm = ops.and_(ops.ge(ab, c_normal), ops.le(ab, c_inf))
    res_bits = ops.where(in_sup, q_sup, ops.where(in_nrm, q_nrm, q_rare))

    if not sp.is_signed:
        is_neg_nonnan = ops.and_(ops.lt(x_bits, c_zero), ops.le(ab, c_inf))
        res_bits = ops.where(is_neg_nonnan, c_zero, res_bits)

    res = ops.to_dtype_bitcast(res_bits, torch.float32, torch.int32)
    if orig_dtype is not torch.float32:
        res = ops.to_dtype(res, orig_dtype)
    return res


def _emit_fixedpoint_fast(
    ops: Any,
    x: Any,
    orig_dtype: torch.dtype,
    fp: Any,
    round_mode: int,
) -> Any:
    if orig_dtype is not torch.float32:
        x = ops.to_dtype(x, torch.float32)

    c_zero = ops.constant(0, torch.int32)
    c_abs_mask = ops.constant(0x7FFFFFFF, torch.int32)
    c_neg_zero = ops.constant(-0x80000000, torch.int32)
    c_inf = ops.constant(0x7F800000, torch.int32)

    x_bits = ops.to_dtype_bitcast(x, torch.int32, torch.float32)
    ax_bits = ops.bitwise_and(x_bits, c_abs_mask)
    is_nan = ops.gt(ax_bits, c_inf)

    magic = ops.constant(fp.magic, torch.float32)
    clamped = ops.minimum(
        ops.maximum(x, ops.constant(fp.lo, torch.float32)),
        ops.constant(fp.hi, torch.float32),
    )
    if round_mode == RoundMode.RNE.value:
        rounded = _rn_sub_f32(ops, _rn_add_f32(ops, clamped, magic), magic)
    else:
        if round_mode == RoundMode.RU.value:
            added = _rp_add_f32(ops, clamped, magic)
        elif round_mode == RoundMode.RD.value:
            added = _rm_add_f32(ops, clamped, magic)
        else:  # RoundMode.RZ
            added = ops.where(
                ops.ge(clamped, ops.constant(0.0, torch.float32)),
                _rm_add_f32(ops, clamped, magic),
                _rp_add_f32(ops, clamped, magic),
            )
        rounded = _rn_sub_f32(ops, added, magic)

    r_bits = ops.to_dtype_bitcast(rounded, torch.int32, torch.float32)
    is_neg_zero = ops.eq(r_bits, c_neg_zero)
    r_bits = ops.where(is_neg_zero, c_zero, r_bits)
    res_bits = ops.where(is_nan, x_bits, r_bits)
    res = ops.to_dtype_bitcast(res_bits, torch.float32, torch.int32)
    if orig_dtype is not torch.float32:
        res = ops.to_dtype(res, orig_dtype)
    return res


def register_inductor_lowerings() -> None:
    """Register TorchInductor lowerings for deterministic binary32 quantizers."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from torch._inductor import ir, lowering
    from torch._inductor.virtualized import ops

    from ._params import (
        make_binaryK_params,
        make_fixedpoint_fast_params,
        make_superfp_fast_params,
    )

    _BINARYK_DIRECTED = (
        RoundMode.RNA.value,
        RoundMode.RU.value,
        RoundMode.RD.value,
        RoundMode.RZ.value,
        RoundMode.RO.value,
    )
    _FP_FAST_MODES = (
        RoundMode.RNE.value,
        RoundMode.RU.value,
        RoundMode.RD.value,
        RoundMode.RZ.value,
    )

    def _build_binaryK(
        a: Any,
        K: int,
        P: int,
        bias: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
        subnormals_mode: int,
        reserved_codes: int | None = None,
        preserve_neg_zero: bool = False,
    ) -> Any:
        if not _lowering_enabled(a):
            return None
        sat, dom = _decode_sat_code(saturation_mode)
        sub_enum = SubnormalsMode(subnormals_mode)
        p = make_binaryK_params(
            K,
            P,
            bias=bias,
            is_signed=is_signed,
            saturation_mode=sat,
            domain=dom,
            subnormals_mode=sub_enum,
            reserved_codes=reserved_codes,
        )
        orig_dtype = a.get_dtype()
        loader = a.make_loader()
        if round_mode == RoundMode.RNE.value:
            if not p.fast_rne:
                return None
            if sub_enum != SubnormalsMode.SUBNORMALS and p.min_num == 0:
                return None

            def inner_rne(idx: Any) -> Any:
                return _emit_binaryK_rne_fast(ops, loader(idx), orig_dtype, p, preserve_neg_zero)

            return ir.Pointwise.create(
                device=a.get_device(),
                dtype=orig_dtype,
                inner_fn=inner_rne,
                ranges=a.get_size(),
            )
        if round_mode in _BINARYK_DIRECTED:
            if p.man_bits < 1 or p.man_bits > 22 or p.min_num == 0 or p.max_num == 0:
                return None

            def inner_dir(idx: Any) -> Any:
                return _emit_binaryK_directed(
                    ops, loader(idx), orig_dtype, p, round_mode, preserve_neg_zero
                )

            return ir.Pointwise.create(
                device=a.get_device(),
                dtype=orig_dtype,
                inner_fn=inner_dir,
                ranges=a.get_size(),
            )
        return None

    def _build_superfp(
        a: Any,
        man_bits: int,
        exp_bits: int,
        normal_binades: int,
        bias: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
    ) -> Any:
        if not _lowering_enabled(a):
            return None
        if round_mode != RoundMode.RNE.value:
            return None
        sat, dom = _decode_sat_code(saturation_mode)
        sp = make_superfp_fast_params(
            man_bits,
            exp_bits,
            normal_binades,
            bias,
            is_signed=is_signed,
            saturation_mode=sat,
            domain=dom,
        )
        if not sp.fast_rne:
            return None
        orig_dtype = a.get_dtype()
        loader = a.make_loader()

        def inner_fn(idx: Any) -> Any:
            return _emit_superfp_rne_fast(ops, loader(idx), orig_dtype, sp)

        return ir.Pointwise.create(
            device=a.get_device(),
            dtype=orig_dtype,
            inner_fn=inner_fn,
            ranges=a.get_size(),
        )

    def _build_fixedpoint(
        a: Any,
        wl: int,
        fl: int,
        is_signed: bool,
        symmetric: bool,
        round_mode: int,
    ) -> Any:
        if not _lowering_enabled(a):
            return None
        if round_mode not in _FP_FAST_MODES:
            return None
        fp = make_fixedpoint_fast_params(wl, fl, is_signed, symmetric)
        if not fp.on:
            return None
        orig_dtype = a.get_dtype()
        loader = a.make_loader()

        def inner_fn(idx: Any) -> Any:
            return _emit_fixedpoint_fast(ops, loader(idx), orig_dtype, fp, round_mode)

        return ir.Pointwise.create(
            device=a.get_device(),
            dtype=orig_dtype,
            inner_fn=inner_fn,
            ranges=a.get_size(),
        )

    def _inplace_layout_constraint(node: Any, *args: Any, **kwargs: Any) -> Any:
        if args and _lowering_enabled(args[0]):
            return args, kwargs
        return lowering.constrain_to_fx_strides(node, *args, **kwargs)

    for _op in (
        torch.ops.mptorch.binaryK_quant_.default,
        torch.ops.mptorch.ocp_quant_.default,
        torch.ops.mptorch.fixedpoint_quant_.default,
        torch.ops.mptorch.superfp_quant_.default,
    ):
        lowering.add_layout_constraint(_op, _inplace_layout_constraint)

    @lowering.register_lowering(torch.ops.mptorch.binaryK_quant.default, type_promotion_kind=None)
    def _lower_binaryK_quant(
        a: Any,
        K: int,
        P: int,
        bias: int,
        prng_bits: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
        subnormals_mode: int,
    ) -> Any:
        out = _build_binaryK(a, K, P, bias, is_signed, round_mode, saturation_mode, subnormals_mode)
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.binaryK_quant.default)(
                a, K, P, bias, prng_bits, is_signed, round_mode, saturation_mode, subnormals_mode
            )
        return out

    @lowering.register_lowering(torch.ops.mptorch.binaryK_quant_.default, type_promotion_kind=None)
    def _lower_binaryK_quant_(
        a: Any,
        K: int,
        P: int,
        bias: int,
        prng_bits: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
        subnormals_mode: int,
    ) -> Any:
        out = _build_binaryK(a, K, P, bias, is_signed, round_mode, saturation_mode, subnormals_mode)
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.binaryK_quant_.default)(
                a, K, P, bias, prng_bits, is_signed, round_mode, saturation_mode, subnormals_mode
            )
        lowering.mutate_to(a, out)
        return None

    @lowering.register_lowering(torch.ops.mptorch.ocp_quant.default, type_promotion_kind=None)
    def _lower_ocp_quant(
        a: Any,
        man_bits: int,
        exp_bits: int,
        bias: int,
        reserved_codes: int,
        prng_bits: int,
        round_mode: int,
        saturation_mode: int,
        preserve_neg_zero: bool,
    ) -> Any:
        K = 1 + exp_bits + man_bits
        P = 1 + man_bits
        out = _build_binaryK(
            a,
            K,
            P,
            bias,
            True,
            round_mode,
            saturation_mode,
            SubnormalsMode.SUBNORMALS.value,
            reserved_codes=reserved_codes,
            preserve_neg_zero=preserve_neg_zero,
        )
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.ocp_quant.default)(
                a,
                man_bits,
                exp_bits,
                bias,
                reserved_codes,
                prng_bits,
                round_mode,
                saturation_mode,
                preserve_neg_zero,
            )
        return out

    @lowering.register_lowering(torch.ops.mptorch.ocp_quant_.default, type_promotion_kind=None)
    def _lower_ocp_quant_(
        a: Any,
        man_bits: int,
        exp_bits: int,
        bias: int,
        reserved_codes: int,
        prng_bits: int,
        round_mode: int,
        saturation_mode: int,
        preserve_neg_zero: bool,
    ) -> Any:
        K = 1 + exp_bits + man_bits
        P = 1 + man_bits
        out = _build_binaryK(
            a,
            K,
            P,
            bias,
            True,
            round_mode,
            saturation_mode,
            SubnormalsMode.SUBNORMALS.value,
            reserved_codes=reserved_codes,
            preserve_neg_zero=preserve_neg_zero,
        )
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.ocp_quant_.default)(
                a,
                man_bits,
                exp_bits,
                bias,
                reserved_codes,
                prng_bits,
                round_mode,
                saturation_mode,
                preserve_neg_zero,
            )
        lowering.mutate_to(a, out)
        return None

    @lowering.register_lowering(
        torch.ops.mptorch.fixedpoint_quant.default, type_promotion_kind=None
    )
    def _lower_fixedpoint_quant(
        a: Any,
        wl: int,
        fl: int,
        prng_bits: int,
        is_signed: bool,
        symmetric: bool,
        round_mode: int,
    ) -> Any:
        out = _build_fixedpoint(a, wl, fl, is_signed, symmetric, round_mode)
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.fixedpoint_quant.default)(
                a, wl, fl, prng_bits, is_signed, symmetric, round_mode
            )
        return out

    @lowering.register_lowering(
        torch.ops.mptorch.fixedpoint_quant_.default, type_promotion_kind=None
    )
    def _lower_fixedpoint_quant_(
        a: Any,
        wl: int,
        fl: int,
        prng_bits: int,
        is_signed: bool,
        symmetric: bool,
        round_mode: int,
    ) -> Any:
        out = _build_fixedpoint(a, wl, fl, is_signed, symmetric, round_mode)
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.fixedpoint_quant_.default)(
                a, wl, fl, prng_bits, is_signed, symmetric, round_mode
            )
        lowering.mutate_to(a, out)
        return None

    @lowering.register_lowering(torch.ops.mptorch.superfp_quant.default, type_promotion_kind=None)
    def _lower_superfp_quant(
        a: Any,
        man_bits: int,
        exp_bits: int,
        normal_binades: int,
        bias: int,
        prng_bits: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
    ) -> Any:
        out = _build_superfp(
            a, man_bits, exp_bits, normal_binades, bias, is_signed, round_mode, saturation_mode
        )
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.superfp_quant.default)(
                a,
                man_bits,
                exp_bits,
                normal_binades,
                bias,
                prng_bits,
                is_signed,
                round_mode,
                saturation_mode,
            )
        return out

    @lowering.register_lowering(torch.ops.mptorch.superfp_quant_.default, type_promotion_kind=None)
    def _lower_superfp_quant_(
        a: Any,
        man_bits: int,
        exp_bits: int,
        normal_binades: int,
        bias: int,
        prng_bits: int,
        is_signed: bool,
        round_mode: int,
        saturation_mode: int,
    ) -> Any:
        out = _build_superfp(
            a, man_bits, exp_bits, normal_binades, bias, is_signed, round_mode, saturation_mode
        )
        if out is None:
            return lowering.fallback_handler(torch.ops.mptorch.superfp_quant_.default)(
                a,
                man_bits,
                exp_bits,
                normal_binades,
                bias,
                prng_bits,
                is_signed,
                round_mode,
                saturation_mode,
            )
        lowering.mutate_to(a, out)
        return None


class _InductorLoaderWrapper(importlib.abc.Loader):
    """Wraps ``torch._inductor.lowering``'s loader to register lowerings once loaded."""

    def __init__(self, wrapped: importlib.abc.Loader) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        register_inductor_lowerings()


class _InductorImportHook(importlib.abc.MetaPathFinder):
    """One-shot import hook triggering when ``torch._inductor.lowering`` is imported."""

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "torch._inductor.lowering":
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _InductorLoaderWrapper(spec.loader)
        return spec


def install_lazy_inductor_hook() -> None:
    """Register lowerings immediately if Inductor is loaded, else on its first import."""
    global _HOOK_INSTALLED
    if _REGISTERED or _HOOK_INSTALLED:
        return
    if "torch._inductor.lowering" in sys.modules:
        register_inductor_lowerings()
        return
    _HOOK_INSTALLED = True
    sys.meta_path.insert(0, _InductorImportHook())
