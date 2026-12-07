"""TorchInductor lowerings for deterministic binary32 RNE elementwise quantizers.

Allows ``torch.compile`` on CUDA to fuse ``binaryK_quant`` / ``binaryK_quant_``,
``ocp_quant`` / ``ocp_quant_``, and ``fixedpoint_quant`` / ``fixedpoint_quant_``
directly into adjacent Triton pointwise kernels (e.g., ``exp``/``sub``/``div``
in softmax, activations, and norms), eliminating DRAM round-trips while keeping
exact bit-for-bit parity via non-contracting PTX ``.rn.f32`` inline assembly.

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
    sat_mode = SaturationMode(sat_code & 3)
    default_dom = Domain.FINITE if sat_mode is SaturationMode.SAT_FINITE else Domain.EXTENDED
    if sat_code & 4:
        domain = Domain.EXTENDED if default_dom is Domain.FINITE else Domain.FINITE
    else:
        domain = default_dom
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

    magic = ops.constant(p.fast_magic, torch.float32)
    hi_sub = _rn_sub_f32(ops, _rn_add_f32(ops, cx, magic), magic)

    is_sub = ops.lt(ax_bits, c_min_num)
    mag = ops.where(is_sub, hi_sub, hi_normal)
    mag_bits = ops.to_dtype_bitcast(mag, torch.int32, torch.float32)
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


def _emit_fixedpoint_rne_fast(
    ops: Any,
    x: Any,
    orig_dtype: torch.dtype,
    fp: Any,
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

    clamped = ops.minimum(
        ops.maximum(x, ops.constant(fp.lo, torch.float32)),
        ops.constant(fp.hi, torch.float32),
    )
    magic = ops.constant(fp.magic, torch.float32)
    rounded = _rn_sub_f32(ops, _rn_add_f32(ops, clamped, magic), magic)

    r_bits = ops.to_dtype_bitcast(rounded, torch.int32, torch.float32)
    is_neg_zero = ops.eq(r_bits, c_neg_zero)
    r_bits = ops.where(is_neg_zero, c_zero, r_bits)
    res_bits = ops.where(is_nan, x_bits, r_bits)
    res = ops.to_dtype_bitcast(res_bits, torch.float32, torch.int32)
    if orig_dtype is not torch.float32:
        res = ops.to_dtype(res, orig_dtype)
    return res


def register_inductor_lowerings() -> None:
    """Register TorchInductor lowerings for deterministic RNE elementwise quantizers."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from torch._inductor import ir, lowering
    from torch._inductor.virtualized import ops

    from mptorch.quant._triton.casts import make_binaryK_params, make_fixedpoint_fast_params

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
        if round_mode != RoundMode.RNE.value or subnormals_mode != SubnormalsMode.SUBNORMALS.value:
            return None
        sat, dom = _decode_sat_code(saturation_mode)
        p = make_binaryK_params(
            K,
            P,
            bias=bias,
            is_signed=is_signed,
            saturation_mode=sat,
            domain=dom,
            subnormals_mode=SubnormalsMode.SUBNORMALS,
            reserved_codes=reserved_codes,
        )
        if not p.fast_rne:
            return None
        orig_dtype = a.get_dtype()
        loader = a.make_loader()

        def inner_fn(idx: Any) -> Any:
            return _emit_binaryK_rne_fast(ops, loader(idx), orig_dtype, p, preserve_neg_zero)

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
        if round_mode != RoundMode.RNE.value:
            return None
        fp = make_fixedpoint_fast_params(wl, fl, is_signed, symmetric)
        if not fp.on:
            return None
        orig_dtype = a.get_dtype()
        loader = a.make_loader()

        def inner_fn(idx: Any) -> Any:
            return _emit_fixedpoint_rne_fast(ops, loader(idx), orig_dtype, fp)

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
