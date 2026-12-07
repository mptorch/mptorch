"""Differentiable quantized matrix multiplication: ``CustomArithMatmul`` and ``QMatmul``.

The low-level GEMM ops have no autograd derivative because the dispatcher
cannot differentiate through custom quantized arithmetic. This module provides
differentiation following the same pattern as ``QLinear``. A
``torch.autograd.Function`` quantizes operands and calls ``formats.fwd_math``
in the forward pass. Its backward pass quantizes the incoming gradient
separately for each operand before calling that path's math hook.

Because matrix multiplication is symmetric between its two operands, slots are
named ``a`` and ``b`` (``a_quant``, ``b_quant``, ``agrad_quant``,
``bgrad_quant``). The function follows PyTorch's ``torch.matmul`` broadcasting
and 1D promotion rules, reducing gradients back to each operand's original
shape.
"""

import torch

from .._opaque import _opaque_backward
from .._triton import triton_fused_gemm_enabled
from ..mac import Quant
from ._saved import load, quantize_operand, restore, save
from .linear import _TRITON_GEMM_DTYPES, _fuseable_fwd_slot, _NoGradCtx, _replay_quant


def _promote(x: torch.Tensor | None, was_1d: bool, dim: int) -> torch.Tensor | None:
    """Put back onto a saved operand the dimension ``torch.matmul`` added to it.

    ``torch.matmul`` gives a 1D ``a`` a leading row dimension and a 1D ``b`` a
    trailing column dimension, and removes both from the result, so backward
    has to add them back before it can transpose anything. Returns a view, or
    ``None`` for an operand that was not saved because no gradient needs it.
    """
    return x.unsqueeze(dim) if (was_1d and x is not None) else x


def _restore(grad: torch.Tensor, a_1d: bool, b_1d: bool) -> torch.Tensor:
    """Put the dimensions that ``torch.matmul`` added and removed back onto an
    incoming gradient.

    ``b``'s column goes first: for a scalar output (both operands 1D) there is
    no dimension -2 at which to insert ``a``'s row until ``b``'s column is
    there.
    """
    if b_1d:
        grad = grad.unsqueeze(-1)
    if a_1d:
        grad = grad.unsqueeze(-2)
    return grad


def _reduce(grad: torch.Tensor, shape: tuple[int, ...], was_1d: bool, dim: int) -> torch.Tensor:
    """Return one operand's gradient in that operand's own shape.

    ``shape`` is the operand's shape after ``torch.matmul``'s 1D promotion.
    ``sum_to_size`` sums away every batch dimension the forward broadcast,
    including those a rank-2 operand never had, and the squeeze removes the
    dimension the 1D promotion added.
    """
    grad = grad.sum_to_size(shape)
    return grad.squeeze(dim) if was_1d else grad


#: What a ``None`` recompute flag means in ``CustomArithMatmul``, as
#: (a, b): the quantized copies of both are kept. A matmul's operands are
#: activations, and whether anything else keeps one alive depends on the
#: model. In attention's ``softmax(...) @ V``, ``a`` could be recomputed,
#: since softmax keeps it, but ``V`` could not: it is a Linear's output that
#: nothing else keeps (``_saved`` keeps a raw operand only where it is known
#: to stay alive anyway). It is a module constant for ``torch.compile``'s
#: sake, as in ``modules/linear.py``.
_MATMUL_RECOMPUTE_DEFAULT = (False, False)


class CustomArithMatmul(torch.autograd.Function):
    """Autograd Function for ``a @ b`` with per-operand quantization and custom math.

    Mirrors ``CustomArithLinear``. ``forward(a, b, formats)`` quantizes both
    operands and calls ``formats.fwd_math``. ``backward`` quantizes the
    incoming gradient separately for each requested operand gradient, runs its
    math hook, and reduces the result back to the operand shape. Unset hooks
    fall back to ``torch.matmul``, so an empty ``QMatmulFormats()`` matches
    standard PyTorch ``torch.matmul``. ``formats`` receives no gradient.
    """

    @staticmethod
    def _default_fwd(q_a: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
        """The forward without a custom hook: ``a @ b``."""
        return torch.matmul(q_a, q_b)

    @staticmethod
    def _default_agrad(q_grad: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
        """``a``'s gradient without a custom hook: ``grad @ b^T``."""
        return torch.matmul(q_grad, q_b.transpose(-2, -1))

    @staticmethod
    def _default_bgrad(q_grad: torch.Tensor, q_a: torch.Tensor) -> torch.Tensor:
        """``b``'s gradient without a custom hook: ``a^T @ grad``."""
        return torch.matmul(q_a.transpose(-2, -1), q_grad)

    @staticmethod
    def forward(ctx, a, b, formats):
        """Quantize operands, save backward state, and run the matmul forward pass."""
        # hidden from torch function modes, as in CustomArithLinear
        with torch._C.DisableTorchFunction():
            ctx.formats = formats
            recompute_a, recompute_b = _MATMUL_RECOMPUTE_DEFAULT

            # Save only what backward reads, as CustomArithLinear does: q_b
            # feeds a's gradient and q_a feeds b's, so a call that needs only
            # one gradient does not hold quantized copies of both operands. For
            # an operand that is read, what is saved is either its quantized
            # value or the raw operand, quantized again in backward (see
            # _saved). A quantizer result that is not a tensor (a packed block
            # format, which the square-tiled slots of block_matmul_formats
            # return) is kept as it is.
            compact_saved = getattr(formats, "compact_saved", True)
            flag_a = getattr(formats, "recompute_a", None)
            flag_b = getattr(formats, "recompute_b", None)
            need_a = ctx.needs_input_grad[1]
            need_b = ctx.needs_input_grad[0]

            if getattr(formats.fwd_math, "_tensor_core_hook", False):
                from .._triton import require_fp8_tensor_core

                require_fp8_tensor_core(a.device)
                from .._triton.tensorcore_gemm import (
                    compute_fp8_tc_scale,
                    fp8_slot_spec,
                    triton_fp8_tc_gemm_nd,
                )

                spec_a = fp8_slot_spec(formats.a_quant, allow_row=True)
                spec_b = fp8_slot_spec(formats.b_quant, allow_row=False)
                if spec_a is None or spec_b is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or compatible ScaledQuant slots for a_quant and b_quant"
                    )
                fmt_a, sm_a, sq_a = spec_a
                fmt_b, sm_b, sq_b = spec_b
                if a.dim() < 2 or b.dim() < 2:
                    raise ValueError("FusedMac(None, tensor_core=True) requires 2D or ND operands")
                if _fuseable_fwd_slot(formats.a_quant, need_a, flag_a, recompute_a):
                    q_a = a
                    saved_a = a if need_a else None
                    ctx.replay_a = (formats.a_quant, None) if need_a else None
                else:
                    q_a, saved_a, ctx.replay_a = quantize_operand(
                        a,
                        formats.a_quant,
                        flag_a,
                        recompute_a,
                        need_a,
                        compact=compact_saved,
                    )
                if _fuseable_fwd_slot(formats.b_quant, need_b, flag_b, recompute_b):
                    q_b = b
                    saved_b = b if need_b else None
                    ctx.replay_b = (formats.b_quant, None) if need_b else None
                else:
                    q_b, saved_b, ctx.replay_b = quantize_operand(
                        b,
                        formats.b_quant,
                        flag_b,
                        recompute_b,
                        need_b,
                        compact=compact_saved,
                    )
                sa = compute_fp8_tc_scale(q_a, sq_a, sm_a)
                sb = compute_fp8_tc_scale(q_b, sq_b, sm_b)
                output = triton_fp8_tc_gemm_nd(
                    q_a,
                    q_b,
                    trans_a=False,
                    trans_b=False,
                    fmt_a=fmt_a,
                    fmt_b=fmt_b,
                    scale_a=sa,
                    scale_b=sb,
                    scale_a_mode=sm_a,
                    scale_b_mode=sm_b,
                )
                save(ctx, saved_a, saved_b)
                ctx.promotion = (False, False)
                ctx.shapes = (a.shape, b.shape)
                return output

            if (
                getattr(formats.fwd_math, "_carrier_fma_hook", False)
                and isinstance(a, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and a.dim() >= 2
                and b.dim() >= 2
                and a.is_cuda
                and b.is_cuda
                and a.dtype in _TRITON_GEMM_DTYPES
                and b.dtype is a.dtype
                and triton_fused_gemm_enabled()
            ):
                fuse_a = (
                    formats.a_quant
                    if _fuseable_fwd_slot(formats.a_quant, need_a, flag_a, recompute_a)
                    else None
                )
                fuse_b = (
                    formats.b_quant
                    if _fuseable_fwd_slot(formats.b_quant, need_b, flag_b, recompute_b)
                    else None
                )
                if fuse_a is not None or fuse_b is not None:
                    from .._triton.fused_gemm import can_fuse_quant_gemm, triton_fused_quant_gemm_nd

                    encoded = can_fuse_quant_gemm(a, b, fuse_a, fuse_b)
                    if encoded is not None:
                        a_ints, a_floats, b_ints, b_floats = encoded
                        if fuse_a is not None:
                            q_a = a
                            saved_a = a if need_a else None
                            ctx.replay_a = (fuse_a, None) if need_a else None
                        else:
                            q_a, saved_a, ctx.replay_a = quantize_operand(
                                a,
                                formats.a_quant,
                                flag_a,
                                recompute_a,
                                need_a,
                                compact=compact_saved,
                            )
                        if fuse_b is not None:
                            q_b = b
                            saved_b = b if need_b else None
                            ctx.replay_b = (fuse_b, None) if need_b else None
                        else:
                            q_b, saved_b, ctx.replay_b = quantize_operand(
                                b,
                                formats.b_quant,
                                flag_b,
                                recompute_b,
                                need_b,
                                compact=compact_saved,
                            )
                        output = triton_fused_quant_gemm_nd(
                            q_a,
                            q_b,
                            trans_a=False,
                            trans_b=False,
                            a_ints=a_ints,
                            a_floats=a_floats,
                            b_ints=b_ints,
                            b_floats=b_floats,
                        )
                        save(ctx, saved_a, saved_b)
                        ctx.promotion = (False, False)
                        ctx.shapes = (a.shape, b.shape)
                        return output

            q_a, saved_a, ctx.replay_a = quantize_operand(
                a,
                formats.a_quant,
                flag_a,
                recompute_a,
                need_a,
                compact=compact_saved,
            )
            q_b, saved_b, ctx.replay_b = quantize_operand(
                b,
                formats.b_quant,
                flag_b,
                recompute_b,
                need_b,
                compact=compact_saved,
            )

            fwd_math = formats.fwd_math or CustomArithMatmul._default_fwd
            output = fwd_math(q_a, q_b)

            save(ctx, saved_a, saved_b)
            ctx.promotion = (a.dim() == 1, b.dim() == 1)
            ctx.shapes = (a.shape, b.shape)
            return output

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Quantize output gradients per path and compute gradients for ``a`` and ``b``."""
        with _opaque_backward():  # as in forward, except under compile (_opaque.py)
            formats = ctx.formats
            saved_a, saved_b = load(ctx)
            a_1d, b_1d = ctx.promotion
            a_shape, b_shape = ctx.shapes
            grad_a = grad_b = None

            grad = _restore(grad_outputs[0], a_1d, b_1d)

            agrad_tc = None
            bgrad_tc = None
            if ctx.needs_input_grad[0] and getattr(
                formats.bwd_agrad_math, "_tensor_core_hook", False
            ):
                from .._triton.tensorcore_gemm import fp8_slot_spec

                spec_g = fp8_slot_spec(formats.agrad_quant, allow_row=True)
                spec_b = fp8_slot_spec(formats.b_quant, allow_row=True)
                if spec_g is None or spec_b is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or compatible ScaledQuant slots for agrad_quant and b_quant"
                    )
                agrad_tc = (spec_g, spec_b)
            if ctx.needs_input_grad[1] and getattr(
                formats.bwd_bgrad_math, "_tensor_core_hook", False
            ):
                from .._triton.tensorcore_gemm import fp8_slot_spec

                spec_g = fp8_slot_spec(formats.bgrad_quant, allow_row=False)
                spec_a = fp8_slot_spec(formats.a_quant, allow_row=False)
                if spec_g is None or spec_a is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or tensor-granularity ScaledQuant slots for bgrad_quant and a_quant"
                    )
                bgrad_tc = (spec_a, spec_g)

            agrad_fused = None
            bgrad_fused = None
            if (
                not a_1d
                and not b_1d
                and grad.is_cuda
                and grad.dtype in _TRITON_GEMM_DTYPES
                and triton_fused_gemm_enabled()
            ):
                if (
                    ctx.needs_input_grad[0]
                    and getattr(formats.bwd_agrad_math, "_carrier_fma_hook", False)
                    and isinstance(saved_b, torch.Tensor)
                    and saved_b.is_cuda
                ):
                    b_dtype = (
                        ctx.replay_b if isinstance(ctx.replay_b, torch.dtype) else saved_b.dtype
                    )
                    if b_dtype is grad.dtype:
                        fg = formats.agrad_quant if type(formats.agrad_quant) is Quant else None
                        fb = _replay_quant(ctx.replay_b)
                        if fg is not None or fb is not None:
                            from .._triton.fused_gemm import can_fuse_quant_gemm

                            enc = can_fuse_quant_gemm(grad, grad, fg, fb)
                            if enc is not None:
                                agrad_fused = (fg, fb, enc)
                if (
                    ctx.needs_input_grad[1]
                    and getattr(formats.bwd_bgrad_math, "_carrier_fma_hook", False)
                    and isinstance(saved_a, torch.Tensor)
                    and saved_a.is_cuda
                ):
                    a_dtype = (
                        ctx.replay_a if isinstance(ctx.replay_a, torch.dtype) else saved_a.dtype
                    )
                    if a_dtype is grad.dtype:
                        fg = formats.bgrad_quant if type(formats.bgrad_quant) is Quant else None
                        fa = _replay_quant(ctx.replay_a)
                        if fg is not None or fa is not None:
                            from .._triton.fused_gemm import can_fuse_quant_gemm

                            enc = can_fuse_quant_gemm(grad, grad, fa, fg)
                            if enc is not None:
                                bgrad_fused = (fa, fg, enc)

            # Quantize the gradient only for the paths that use it, and run both
            # quantizations before both math calls, in this order, so that a
            # stochastic quantizer draws from the global random generator in the
            # same order whichever gradients are requested.
            q_agrad = (
                (
                    grad
                    if (
                        agrad_tc is not None
                        or (agrad_fused is not None and agrad_fused[0] is not None)
                    )
                    else (formats.agrad_quant(grad) if formats.agrad_quant else grad)
                )
                if ctx.needs_input_grad[0]
                else None
            )
            q_bgrad = (
                (
                    grad
                    if (
                        bgrad_tc is not None
                        or (bgrad_fused is not None and bgrad_fused[1] is not None)
                    )
                    else (formats.bgrad_quant(grad) if formats.bgrad_quant else grad)
                )
                if ctx.needs_input_grad[1]
                else None
            )

            if q_agrad is not None:
                if agrad_tc is not None:
                    from .._triton.tensorcore_gemm import (
                        compute_fp8_tc_scale,
                        triton_fp8_tc_gemm_nd,
                    )

                    (fmt_g, sm_g, sq_g), (fmt_b, sm_b, sq_b) = agrad_tc
                    b_t = (
                        saved_b
                        if _replay_quant(ctx.replay_b) is not None
                        else restore(saved_b, ctx.replay_b)
                    )
                    assert b_t is not None
                    sa = compute_fp8_tc_scale(q_agrad, sq_g, sm_g)
                    sb = compute_fp8_tc_scale(b_t, sq_b, sm_b)
                    raw_ga = triton_fp8_tc_gemm_nd(
                        q_agrad,
                        b_t,
                        trans_a=False,
                        trans_b=True,
                        fmt_a=fmt_g,
                        fmt_b=fmt_b,
                        scale_a=sa,
                        scale_b=sb,
                        scale_a_mode=sm_g,
                        scale_b_mode=sm_b,
                    )
                    grad_a = _reduce(raw_ga, tuple(a_shape), False, -2)
                elif agrad_fused is not None:
                    from .._triton.fused_gemm import triton_fused_quant_gemm_nd

                    _, fb, (a_ints, a_floats, b_ints, b_floats) = agrad_fused
                    b_t = saved_b if fb is not None else restore(saved_b, ctx.replay_b)
                    assert b_t is not None
                    raw_ga = triton_fused_quant_gemm_nd(
                        q_agrad,
                        b_t,
                        trans_a=False,
                        trans_b=True,
                        a_ints=a_ints,
                        a_floats=a_floats,
                        b_ints=b_ints,
                        b_floats=b_floats,
                    )
                    grad_a = _reduce(raw_ga, tuple(a_shape), False, -2)
                else:
                    # A recomputed operand is quantized again only here, so its
                    # quantized copy exists only for this one GEMM.
                    q_b = _promote(restore(saved_b, ctx.replay_b), b_1d, -1)
                    assert q_b is not None  # saved exactly when a's gradient is requested
                    agrad_math = formats.bwd_agrad_math or CustomArithMatmul._default_agrad
                    promoted = (1, *a_shape) if a_1d else tuple(a_shape)
                    grad_a = _reduce(agrad_math(q_agrad, q_b), promoted, a_1d, -2)
                    del q_b

            if q_bgrad is not None:
                if bgrad_tc is not None:
                    from .._triton.tensorcore_gemm import (
                        compute_fp8_tc_scale,
                        triton_fp8_tc_gemm_nd,
                    )

                    (fmt_a, sm_a, sq_a), (fmt_g, sm_g, sq_g) = bgrad_tc
                    a_t = (
                        saved_a
                        if _replay_quant(ctx.replay_a) is not None
                        else restore(saved_a, ctx.replay_a)
                    )
                    assert a_t is not None
                    sa = compute_fp8_tc_scale(a_t, sq_a, sm_a)
                    sb = compute_fp8_tc_scale(q_bgrad, sq_g, sm_g)
                    raw_gb = triton_fp8_tc_gemm_nd(
                        a_t,
                        q_bgrad,
                        trans_a=True,
                        trans_b=False,
                        fmt_a=fmt_a,
                        fmt_b=fmt_g,
                        scale_a=sa,
                        scale_b=sb,
                        scale_a_mode=sm_a,
                        scale_b_mode=sm_g,
                    )
                    grad_b = _reduce(raw_gb, tuple(b_shape), False, -1)
                elif bgrad_fused is not None:
                    from .._triton.fused_gemm import triton_fused_quant_gemm_nd

                    fa, _, (a_ints, a_floats, b_ints, b_floats) = bgrad_fused
                    a_t = saved_a if fa is not None else restore(saved_a, ctx.replay_a)
                    assert a_t is not None
                    raw_gb = triton_fused_quant_gemm_nd(
                        a_t,
                        q_bgrad,
                        trans_a=True,
                        trans_b=False,
                        a_ints=a_ints,
                        a_floats=a_floats,
                        b_ints=b_ints,
                        b_floats=b_floats,
                    )
                    grad_b = _reduce(raw_gb, tuple(b_shape), False, -1)
                else:
                    q_a = _promote(restore(saved_a, ctx.replay_a), a_1d, 0)
                    assert q_a is not None  # saved exactly when b's gradient is requested
                    bgrad_math = formats.bwd_bgrad_math or CustomArithMatmul._default_bgrad
                    promoted = (*b_shape, 1) if b_1d else tuple(b_shape)
                    grad_b = _reduce(bgrad_math(q_bgrad, q_a), promoted, b_1d, -1)

            return grad_a, grad_b, None


class QMatmul(torch.nn.Module):
    """``torch.matmul`` wrapped as an ``nn.Module`` with one :class:`QMatmulFormats`.

    Module counterpart of :func:`mptorch.quant.qmatmul`. Like ``QLinear``, it
    is an ``nn.Module`` so stateful quantizers (such as QAT observers) held in
    its ``QMatmulFormats`` are registered in the parent model's ``state_dict``.
    A quantized attention block uses two instances: one for ``Q @ K^T`` and one
    for attention probabilities multiplied by ``V``.

    For the backward pass, quantized copies of both operands are saved by
    default. Set ``recompute_a`` or ``recompute_b`` on ``formats`` to keep an
    operand raw and requantize it during the backward pass instead (useful for
    softmax probabilities already retained by softmax).

    Args:
        formats: Matmul format specification. Accepts ``None`` (plain
            ``torch.matmul``), a :class:`~mptorch.Number`,
            :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
            :class:`~mptorch.quant.BlockMac`, :class:`~mptorch.quant.GemmFormats`
            (converted via :meth:`~mptorch.quant.GemmFormats.matmul`), or
            :class:`QMatmulFormats`, converted once via
            :func:`mptorch.quant.functional.matmul.as_matmul_formats`.
            Default: ``None``

    Shape:
        - Input: ``a`` and ``b`` in any shapes accepted by ``torch.matmul``.
        - Output: Standard ``torch.matmul`` output shape.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QMatmul, SplitMac
        >>> mm = QMatmul(SplitMac(BinaryK(8, 4), BinaryK(16, 11)))
        >>> mm(torch.randn(2, 4, 8), torch.randn(8, 3)).shape
        torch.Size([2, 4, 3])
    """

    #: ``mptorch.quant.simulate`` passes through every call made inside this
    #: layer: the layer already runs in mptorch's arithmetic.
    _mptorch_owned = True

    def __init__(self, formats=None):
        super().__init__()
        # The conversion is defined next to qmatmul, and imported here rather
        # than at module level because that module imports this one.
        from ..functional.matmul import as_matmul_formats
        from ..instrument.recipe import GemmFormats

        # Build a fresh QMatmulFormats per module instance for GemmFormats so
        # two QMatmul(gf) modules never share submodules or palette buffers.
        self.formats = (
            formats.matmul() if isinstance(formats, GemmFormats) else as_matmul_formats(formats)
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute ``a @ b`` using the quantizers and math hooks in ``formats``."""
        if not torch.is_grad_enabled():
            return CustomArithMatmul.forward(_NoGradCtx(), a, b, self.formats)
        return CustomArithMatmul.apply(a, b, self.formats)
