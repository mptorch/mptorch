"""Quantized linear layers: ``CustomArithLinear``, ``QLinear``, and ``QPackedLinear``.

``QLinear`` subclasses ``nn.Linear`` and dispatches its forward pass through a
``torch.autograd.Function``. The function quantizes each operand and gradient
path once. Its ``formats`` container can round input, weight, and bias before
the forward GEMM, round gradients separately for input-gradient and
weight-gradient GEMMs, and replace each GEMM with custom arithmetic. Any
``None`` slot uses standard PyTorch, so a ``QLinear`` with empty formats
matches ``nn.Linear`` identically.

``QPackedLinear`` is a block-format ``QLinear`` storing its weight solely as
packed block codes. :func:`freeze_packed_` switches a layer's class to
``QPackedLinear`` in place, and :meth:`QPackedLinear.unfreeze_packed_` switches
it back.
"""

import copy
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from mptorch.number.block import _block_label

from .._opaque import _opaque_backward
from .._triton import triton_fused_gemm_enabled
from ..functional.rotation import Hadamard, _RotatedQuant, hadamard_rotate
from ..mac import BlockQuant, Quant
from ..ops import BlockPacked, block_unpack
from ..ops._checks import _CARRIER, _call_carrier
from ..ops.block import _block_format_ints
from ..scaled import ScaledQuant
from ._saved import load, quantize_operand, restore, save
from .format import (
    _reject_positional_formats,
    _resolve_affine_formats,
)

#: What a ``None`` recompute flag means in ``CustomArithLinear``, as
#: (input, weight). The weight is quantized again in backward rather than
#: kept, since the raw weight stays alive anyway as the layer's parameter. The
#: input's quantized copy is kept, since a Linear's input usually comes from
#: an op that keeps its own input rather than its output (LayerNorm, GELU,
#: SiLU), so the raw input would stay alive only for this layer (``_saved``
#: keeps a raw operand only where it stays alive anyway). This is a module
#: constant, not a class attribute, because Dynamo cannot read an attribute
#: of an autograd Function inside its forward: that read broke every layer's
#: graph under ``torch.compile`` (graph break gb4841, torch 2.15).
_LINEAR_RECOMPUTE_DEFAULT = (False, True)
_TRITON_GEMM_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _fuseable_fwd_slot(q: Any, needed: bool, flag: bool | None, default: bool) -> bool:
    """True when forward operand ``q`` is a stateless ``Quant`` or ``ScaledQuant``
    that does not need a materialized quantized copy saved for backward."""
    if type(q) is Quant:
        if q.inplace:
            return False
    elif type(q) is not ScaledQuant:
        return False
    if not needed:
        return True
    return default if flag is None else bool(flag)


def _replay_quant(replay: Any) -> Any:
    """Extract a stateless ``Quant`` or ``ScaledQuant`` from a backward recompute replay tuple."""
    if isinstance(replay, tuple) and len(replay) == 2 and replay[1] is None:
        q = replay[0]
        if (type(q) is Quant and not q.inplace) or type(q) is ScaledQuant:
            return q
    return None


class _NoGradCtx:
    """Lightweight context for running ``CustomArithLinear.forward`` under ``no_grad``."""

    needs_input_grad = (False, False, False, False)

    def save_for_backward(self, *args: Any) -> None:
        pass


class CustomArithLinear(torch.autograd.Function):
    """Autograd Function for a quantized linear layer.

    ``forward(input, weight, bias, formats)`` quantizes the three operands via
    the ``*_quant`` slots of ``formats`` and computes the output using
    ``formats.fwd_math`` or ``F.linear``. ``backward`` quantizes the incoming
    gradient separately for the input-gradient path (``igrad_quant``) and
    weight-gradient path (``wgrad_quant``). It then runs ``bwd_igrad_math`` and
    ``bwd_wgrad_math``, falling back to standard PyTorch matmuls when unset.
    The bias gradient sums ``bgrad_quant(grad_output)`` across all leading
    dimensions. ``formats`` receives no gradient.
    """

    @staticmethod
    def _default_bwd_igrad(grad_output: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The input gradient without a custom hook: ``grad_output @ weight``,
        keeping ``grad_output``'s leading dimensions."""
        return grad_output.matmul(weight)

    @staticmethod
    def _default_bwd_wgrad(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        """The weight gradient without a custom hook: ``grad_output^T @ input``,
        with every leading dimension of both merged into the row dimension."""
        gO_flat = grad_output.reshape(-1, grad_output.shape[-1])
        i_flat = input.reshape(-1, input.shape[-1])
        return gO_flat.t().matmul(i_flat)

    @staticmethod
    def forward(ctx, input, weight, bias, formats):
        """Quantize operands, save backward state, and run the linear forward pass."""
        # Every mptorch autograd Function runs its forward and its backward
        # with torch function modes (and tensor subclasses' __torch_function__)
        # disabled. A mode that intercepts a model's calls then sees this
        # layer's call but none of the torch calls made in here, which it
        # would otherwise handle a second time. It also hides
        # torch.set_default_device and `with torch.device(...)`, which are
        # modes too, from the factory calls in here, so each of them names its
        # device or means the CPU. Entering and leaving costs about 0.1 us.
        with torch._C.DisableTorchFunction():
            ctx.formats = formats
            recompute_input, recompute_weight = _LINEAR_RECOMPUTE_DEFAULT

            # Save only what backward will read. q_bias is never read there,
            # and each of the other two feeds exactly one gradient path:
            # q_input the weight gradient, q_weight the input gradient. A layer
            # whose weight is frozen therefore does not hold a quantized copy
            # of its whole input for the length of the backward pass, on top of
            # the input autograd already holds. ctx.needs_input_grad is set
            # before forward runs and is the same tuple backward sees. For an
            # operand that is read, what is saved is either its quantized value
            # or the raw operand, quantized again in backward (see _saved).
            compact_saved = getattr(formats, "compact_saved", True)
            flag_in = getattr(formats, "recompute_input", None)
            flag_w = getattr(formats, "recompute_weight", None)
            need_in = ctx.needs_input_grad[1]
            need_w = ctx.needs_input_grad[0]

            if getattr(formats.fwd_math, "_tensor_core_hook", False):
                from .._triton import require_fp8_tensor_core

                require_fp8_tensor_core(input.device)
                from .._triton.tensorcore_gemm import (
                    compute_fp8_tc_scale,
                    fp8_slot_spec,
                    triton_fp8_tc_gemm_2d,
                )

                spec_in = fp8_slot_spec(formats.input_quant, allow_row=True)
                spec_w = fp8_slot_spec(formats.weight_quant, allow_row=True)
                if spec_in is None or spec_w is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or ScaledQuant(tensor/row) slots for input_quant and weight_quant"
                    )
                fmt_in, sm_in, sq_in = spec_in
                fmt_w, sm_w, sq_w = spec_w
                if _fuseable_fwd_slot(formats.input_quant, need_in, flag_in, recompute_input):
                    q_input = input
                    saved_input = input if need_in else None
                    ctx.replay_input = (formats.input_quant, None) if need_in else None
                else:
                    q_input, saved_input, ctx.replay_input = quantize_operand(
                        input,
                        formats.input_quant,
                        flag_in,
                        recompute_input,
                        need_in,
                        compact=compact_saved,
                    )
                if _fuseable_fwd_slot(formats.weight_quant, need_w, flag_w, recompute_weight):
                    q_weight = weight
                    saved_weight = weight if need_w else None
                    ctx.replay_weight = (formats.weight_quant, None) if need_w else None
                else:
                    q_weight, saved_weight, ctx.replay_weight = quantize_operand(
                        weight,
                        formats.weight_quant,
                        flag_w,
                        recompute_weight,
                        need_w,
                        compact=compact_saved,
                    )
                q_bias = (
                    formats.bias_quant(bias) if formats.bias_quant and bias is not None else bias
                )
                x_shape = q_input.shape
                x_flat = q_input.reshape(-1, x_shape[-1])
                sa = compute_fp8_tc_scale(x_flat, sq_in, sm_in)
                sb = compute_fp8_tc_scale(q_weight, sq_w, sm_w)
                output = triton_fp8_tc_gemm_2d(
                    x_flat,
                    q_weight,
                    trans_a=False,
                    trans_b=True,
                    bias=q_bias,
                    fmt_a=fmt_in,
                    fmt_b=fmt_w,
                    scale_a=sa,
                    scale_b=sb,
                    scale_a_mode=sm_in,
                    scale_b_mode=sm_w,
                )
                if q_input.dim() != 2:
                    output = output.reshape(*x_shape[:-1], q_weight.shape[0]).detach()
                save(ctx, saved_input, saved_weight)
                ctx.needs_bias_grad = bias is not None
                return output

            if (
                getattr(formats.fwd_math, "_carrier_fma_hook", False)
                and isinstance(input, torch.Tensor)
                and isinstance(weight, torch.Tensor)
                and input.is_cuda
                and weight.is_cuda
                and input.dtype in _TRITON_GEMM_DTYPES
                and weight.dtype is input.dtype
                and triton_fused_gemm_enabled()
            ):
                fuse_in = (
                    formats.input_quant
                    if _fuseable_fwd_slot(formats.input_quant, need_in, flag_in, recompute_input)
                    else None
                )
                fuse_w = (
                    formats.weight_quant
                    if _fuseable_fwd_slot(formats.weight_quant, need_w, flag_w, recompute_weight)
                    else None
                )
                if fuse_in is not None or fuse_w is not None:
                    from .._triton.fused_gemm import can_fuse_quant_gemm, triton_fused_quant_gemm_2d

                    encoded = can_fuse_quant_gemm(input, weight, fuse_in, fuse_w)
                    if encoded is not None:
                        a_ints, a_floats, b_ints, b_floats = encoded
                        if fuse_in is not None:
                            q_input = input
                            saved_input = input if need_in else None
                            ctx.replay_input = (fuse_in, None) if need_in else None
                        else:
                            q_input, saved_input, ctx.replay_input = quantize_operand(
                                input,
                                formats.input_quant,
                                flag_in,
                                recompute_input,
                                need_in,
                                compact=compact_saved,
                            )
                        if fuse_w is not None:
                            q_weight = weight
                            saved_weight = weight if need_w else None
                            ctx.replay_weight = (fuse_w, None) if need_w else None
                        else:
                            q_weight, saved_weight, ctx.replay_weight = quantize_operand(
                                weight,
                                formats.weight_quant,
                                flag_w,
                                recompute_weight,
                                need_w,
                                compact=compact_saved,
                            )
                        q_bias = (
                            formats.bias_quant(bias)
                            if formats.bias_quant and bias is not None
                            else bias
                        )
                        x_shape = q_input.shape
                        x_flat = q_input.reshape(-1, x_shape[-1])
                        output = triton_fused_quant_gemm_2d(
                            x_flat,
                            q_weight,
                            trans_a=False,
                            trans_b=True,
                            bias=q_bias,
                            a_ints=a_ints,
                            a_floats=a_floats,
                            b_ints=b_ints,
                            b_floats=b_floats,
                        )
                        if q_input.dim() != 2:
                            output = output.reshape(*x_shape[:-1], q_weight.shape[0]).detach()
                        save(ctx, saved_input, saved_weight)
                        ctx.needs_bias_grad = bias is not None
                        return output

            q_input, saved_input, ctx.replay_input = quantize_operand(
                input,
                formats.input_quant,
                flag_in,
                recompute_input,
                need_in,
                compact=compact_saved,
            )
            q_weight, saved_weight, ctx.replay_weight = quantize_operand(
                weight,
                formats.weight_quant,
                flag_w,
                recompute_weight,
                need_w,
                compact=compact_saved,
            )
            q_bias = formats.bias_quant(bias) if formats.bias_quant and bias is not None else bias

            if formats.fwd_math is not None:
                output = formats.fwd_math(q_input, q_weight, q_bias)
            else:
                output = F.linear(q_input, q_weight, q_bias)

            save(ctx, saved_input, saved_weight)
            ctx.needs_bias_grad = bias is not None

            return output

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Quantize output gradients per path and compute input, weight, and bias gradients."""
        with _opaque_backward():  # as in forward, except under compile (_opaque.py)
            grad_output = grad_outputs[0]
            formats = ctx.formats

            saved_input, saved_weight = load(ctx)

            grad_input = grad_weight = grad_bias = None

            igrad_tc = None
            wgrad_tc = None
            if ctx.needs_input_grad[0] and getattr(
                formats.bwd_igrad_math, "_tensor_core_hook", False
            ):
                from .._triton.tensorcore_gemm import fp8_slot_spec

                spec_g = fp8_slot_spec(formats.igrad_quant, allow_row=True)
                spec_w = fp8_slot_spec(formats.weight_quant, allow_row=False)
                if spec_g is None or spec_w is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or compatible ScaledQuant slots for igrad_quant and weight_quant"
                    )
                igrad_tc = (spec_g, spec_w)
            if ctx.needs_input_grad[1] and getattr(
                formats.bwd_wgrad_math, "_tensor_core_hook", False
            ):
                from .._triton.tensorcore_gemm import fp8_slot_spec

                spec_g = fp8_slot_spec(formats.wgrad_quant, allow_row=False)
                spec_x = fp8_slot_spec(formats.input_quant, allow_row=False)
                if spec_g is None or spec_x is None:
                    raise ValueError(
                        "FusedMac(None, tensor_core=True) requires RNE OFP8_E4M3 or OFP8_E5M2 "
                        "Quant or tensor ScaledQuant slots for wgrad_quant and input_quant"
                    )
                wgrad_tc = (spec_g, spec_x)

            # Check whether backward GEMMs can fuse deterministic RNE operand casts
            # directly into Triton carrier GEMMs (skipping host temporaries without
            # affecting any stochastic RNG stream).
            igrad_fused = None
            wgrad_fused = None
            if (
                grad_output.is_cuda
                and grad_output.dtype in _TRITON_GEMM_DTYPES
                and triton_fused_gemm_enabled()
            ):
                if (
                    ctx.needs_input_grad[0]
                    and getattr(formats.bwd_igrad_math, "_carrier_fma_hook", False)
                    and isinstance(saved_weight, torch.Tensor)
                    and saved_weight.is_cuda
                ):
                    w_dtype = (
                        ctx.replay_weight
                        if isinstance(ctx.replay_weight, torch.dtype)
                        else saved_weight.dtype
                    )
                    if w_dtype is grad_output.dtype:
                        fg = formats.igrad_quant if type(formats.igrad_quant) is Quant else None
                        fw = _replay_quant(ctx.replay_weight)
                        if fg is not None or fw is not None:
                            from .._triton.fused_gemm import can_fuse_quant_gemm

                            enc = can_fuse_quant_gemm(grad_output, grad_output, fg, fw)
                            if enc is not None:
                                igrad_fused = (fg, fw, enc)
                if (
                    ctx.needs_input_grad[1]
                    and getattr(formats.bwd_wgrad_math, "_carrier_fma_hook", False)
                    and isinstance(saved_input, torch.Tensor)
                    and saved_input.is_cuda
                ):
                    x_dtype = (
                        ctx.replay_input
                        if isinstance(ctx.replay_input, torch.dtype)
                        else saved_input.dtype
                    )
                    if x_dtype is grad_output.dtype:
                        fg = formats.wgrad_quant if type(formats.wgrad_quant) is Quant else None
                        fx = _replay_quant(ctx.replay_input)
                        if fg is not None or fx is not None:
                            from .._triton.fused_gemm import can_fuse_quant_gemm

                            enc = can_fuse_quant_gemm(grad_output, grad_output, fg, fx)
                            if enc is not None:
                                wgrad_fused = (fg, fx, enc)

            # Quantize grad_output only for the paths that use it, so that a
            # frozen layer, or the first layer of a network, does not pay for
            # quantizing and allocating a grad_output-sized tensor it then
            # discards. Both quantizations run before both math calls, in this
            # order, so a stochastic quantizer draws from the global random
            # generator in the same order whichever gradients are requested;
            # the *_math hooks may draw random numbers of their own afterwards.
            q_igrad_output = (
                (
                    grad_output
                    if (
                        igrad_tc is not None
                        or (igrad_fused is not None and igrad_fused[0] is not None)
                    )
                    else (formats.igrad_quant(grad_output) if formats.igrad_quant else grad_output)
                )
                if ctx.needs_input_grad[0]
                else None
            )
            q_wgrad_output = (
                (
                    grad_output
                    if (
                        wgrad_tc is not None
                        or (wgrad_fused is not None and wgrad_fused[0] is not None)
                    )
                    else (formats.wgrad_quant(grad_output) if formats.wgrad_quant else grad_output)
                )
                if ctx.needs_input_grad[1]
                else None
            )

            if q_igrad_output is not None:
                if igrad_tc is not None:
                    from .._triton.tensorcore_gemm import (
                        compute_fp8_tc_scale,
                        triton_fp8_tc_gemm_2d,
                    )

                    (fmt_g, sm_g, sq_g), (fmt_w, sm_w, sq_w) = igrad_tc
                    w_t = (
                        saved_weight
                        if _replay_quant(ctx.replay_weight) is not None
                        else restore(saved_weight, ctx.replay_weight)
                    )
                    g_shape = q_igrad_output.shape
                    g_flat = q_igrad_output.reshape(-1, g_shape[-1])
                    sa = compute_fp8_tc_scale(g_flat, sq_g, sm_g)
                    sb = compute_fp8_tc_scale(w_t, sq_w, sm_w)
                    grad_input = triton_fp8_tc_gemm_2d(
                        g_flat,
                        w_t,
                        trans_a=False,
                        trans_b=False,
                        fmt_a=fmt_g,
                        fmt_b=fmt_w,
                        scale_a=sa,
                        scale_b=sb,
                        scale_a_mode=sm_g,
                        scale_b_mode=sm_w,
                    ).reshape(*g_shape[:-1], w_t.shape[1])
                elif igrad_fused is not None:
                    from .._triton.fused_gemm import triton_fused_quant_gemm_2d

                    _, fw, (a_ints, a_floats, b_ints, b_floats) = igrad_fused
                    w_t = (
                        saved_weight if fw is not None else restore(saved_weight, ctx.replay_weight)
                    )
                    g_shape = q_igrad_output.shape
                    g_flat = q_igrad_output.reshape(-1, g_shape[-1])
                    grad_input = triton_fused_quant_gemm_2d(
                        g_flat,
                        w_t,
                        trans_a=False,
                        trans_b=False,
                        a_ints=a_ints,
                        a_floats=a_floats,
                        b_ints=b_ints,
                        b_floats=b_floats,
                    ).reshape(*g_shape[:-1], w_t.shape[1])
                else:
                    bwd_igrad_math = (
                        formats.bwd_igrad_math
                        if formats.bwd_igrad_math
                        else CustomArithLinear._default_bwd_igrad
                    )
                    # A recomputed operand is quantized again only here, so its
                    # quantized copy exists only for this one GEMM.
                    grad_input = bwd_igrad_math(
                        q_igrad_output, restore(saved_weight, ctx.replay_weight)
                    )

            if q_wgrad_output is not None:
                if wgrad_tc is not None:
                    from .._triton.tensorcore_gemm import (
                        compute_fp8_tc_scale,
                        triton_fp8_tc_gemm_2d,
                    )

                    (fmt_g, sm_g, sq_g), (fmt_x, sm_x, sq_x) = wgrad_tc
                    x_t = (
                        saved_input
                        if _replay_quant(ctx.replay_input) is not None
                        else restore(saved_input, ctx.replay_input)
                    )
                    g_flat = q_wgrad_output.reshape(-1, q_wgrad_output.shape[-1])
                    i_flat = x_t.reshape(-1, x_t.shape[-1])
                    sa = compute_fp8_tc_scale(g_flat, sq_g, sm_g)
                    sb = compute_fp8_tc_scale(i_flat, sq_x, sm_x)
                    grad_weight = triton_fp8_tc_gemm_2d(
                        g_flat,
                        i_flat,
                        trans_a=True,
                        trans_b=False,
                        fmt_a=fmt_g,
                        fmt_b=fmt_x,
                        scale_a=sa,
                        scale_b=sb,
                        scale_a_mode=sm_g,
                        scale_b_mode=sm_x,
                    )
                elif wgrad_fused is not None:
                    from .._triton.fused_gemm import triton_fused_quant_gemm_2d

                    _, fx, (a_ints, a_floats, b_ints, b_floats) = wgrad_fused
                    x_t = saved_input if fx is not None else restore(saved_input, ctx.replay_input)
                    g_flat = q_wgrad_output.reshape(-1, q_wgrad_output.shape[-1])
                    i_flat = x_t.reshape(-1, x_t.shape[-1])
                    grad_weight = triton_fused_quant_gemm_2d(
                        g_flat,
                        i_flat,
                        trans_a=True,
                        trans_b=False,
                        a_ints=a_ints,
                        a_floats=a_floats,
                        b_ints=b_ints,
                        b_floats=b_floats,
                    )
                else:
                    bwd_wgrad_math = (
                        formats.bwd_wgrad_math
                        if formats.bwd_wgrad_math
                        else CustomArithLinear._default_bwd_wgrad
                    )
                    grad_weight = bwd_wgrad_math(
                        q_wgrad_output, restore(saved_input, ctx.replay_input)
                    )

            if ctx.needs_bias_grad and ctx.needs_input_grad[2]:
                q_bgrad_output = (
                    formats.bgrad_quant(grad_output) if formats.bgrad_quant else grad_output
                )
                # The bias gradient is the output gradient summed over every
                # leading (batch) dimension.
                grad_bias = q_bgrad_output.reshape(-1, q_bgrad_output.shape[-1]).sum(0)

            return grad_input, grad_weight, grad_bias, None


class QLinear(nn.Linear):
    """``torch.nn.Linear`` with per-tensor quantizers and custom arithmetic.

    Holds the same parameters as ``nn.Linear`` and computes
    ``input @ weight.T + bias`` via ``CustomArithLinear``. The input, weight,
    bias, and gradients can be rounded by quantizers in ``formats``, and each
    GEMM can run in custom arithmetic (see
    :func:`mptorch.quant.binaryK_gemm_formats`). Leaving ``formats`` as
    ``None`` or passing an empty ``QAffineFormats()`` matches ``nn.Linear``
    numerically.

    Because ``formats`` is a submodule, any stateful quantizer it holds appears
    in the layer's ``state_dict``. For the backward pass, the layer saves a
    quantized copy of its input and keeps its weight raw to requantize it when
    ``weight_quant`` is a stateless MPTorch quantizer, unless
    ``recompute_input`` or ``recompute_weight`` overrides this (see
    :class:`QAffineFormats`). Layers configured with
    :func:`mptorch.quant.block_gemm_formats` can replace their float weight
    with packed block codes via :meth:`freeze_packed_`.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: Whether the layer learns an additive bias. Default: ``True``
        device: Target device (``torch.device``, string, or ``None``), as for
            ``nn.Linear``. Default: ``None``
        dtype: Parameter data type (``torch.dtype`` or ``None``), as for
            ``nn.Linear``. Default: ``None``
        formats: Quantizers and math hooks (:class:`QAffineFormats`,
            :class:`~mptorch.quant.GemmFormats`, or ``None``). A
            ``GemmFormats`` is converted via :meth:`~mptorch.quant.GemmFormats.affine`;
            ``None`` constructs an empty ``QAffineFormats()``. Default: ``None``

    Shape:
        - Input: ``(*, in_features)``, any number of leading dimensions.
        - Output: ``(*, out_features)``.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QLinear, Quant, binaryK_gemm_formats
        >>> formats = binaryK_gemm_formats(mul_K=8, mul_P=4, acc_K=16, acc_P=11)
        >>> formats.input_quant = Quant(BinaryK(8, 4))
        >>> formats.weight_quant = Quant(BinaryK(8, 4))
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """

    #: ``mptorch.quant.simulate`` passes through every call made inside this
    #: layer: the layer already runs in mptorch's arithmetic.
    _mptorch_owned = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        formats: Any = None,
    ):
        _reject_positional_formats(
            type(self).__name__,
            (("bias", bias), ("device", device), ("dtype", dtype)),
        )
        super().__init__(in_features, out_features, bias, device, dtype)
        self.formats = _resolve_affine_formats(formats, "affine")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the layer to ``input``, quantizing and computing as ``formats`` says."""
        if not torch.is_grad_enabled():
            return CustomArithLinear.forward(
                _NoGradCtx(), input, self.weight, self.bias, self.formats
            )
        return CustomArithLinear.apply(input, self.weight, self.bias, self.formats)

    @classmethod
    def from_float(cls, linear: nn.Linear, formats: Any = None) -> QLinear:
        """Wrap an ``nn.Linear`` as a ``QLinear`` sharing its parameters.

        The new layer shares the original ``weight`` and ``bias`` parameters
        without copying or reinitializing them, so training either updates
        both. ``linear`` itself is unchanged, and hooks registered afterward are
        not shared. Use :func:`mptorch.quant.convert_` to convert a model's
        layers in place instead.

        Raises:
            TypeError: Unless ``linear`` is an exact ``nn.Linear`` instance (a
                subclass would lose its custom behavior).
        """
        return _from_float(linear, cls, nn.Linear, formats)

    def freeze_packed_(self, *, pack: bool = True) -> QPackedLinear:
        """Replace the float weight with its packed block codes in place.

        The layer becomes a :class:`QPackedLinear` with ``weight`` set to
        ``None`` and two ``uint8`` buffers (``weight_codes`` and
        ``weight_scales``) holding the weight packed along input features. The
        stored codes match what the forward pass multiplies, so outputs remain
        unchanged. Stored codes depend on ``formats.weight_quant``:

        - Unset: the weight packed in the weight format of
          :func:`mptorch.quant.block_gemm_formats`.
        - ``BlockQuant(fmt, axis=1).pack``: that quantizer's packing, reusing
          the cached result from the last forward pass if the weight has not
          changed (including stochastic rounding draws). The cache is then
          cleared so it does not retain extra memory.
        - Any other quantizer: the packing of its output in the weight format.

        No float weight is retained, freeing its memory once unreferenced;
        freeze before creating an optimizer or parameter copies. A
        square-tiled weight still computes input gradients so upstream layers
        can train. Frozen layers have no weight gradient, while bias stays a
        float parameter.

        Args:
            pack: Whether to pack the weight immediately. ``False`` allocates
                zero-filled buffers of the expected shapes on the weight device
                for :meth:`~torch.nn.Module.load_state_dict` to populate from a
                frozen checkpoint (allocating nothing on the meta device).
                Default: ``True``

        Returns:
            This layer, now an instance of :class:`QPackedLinear`.

        Raises:
            ValueError: If formats do not come from
                :func:`mptorch.quant.block_gemm_formats`, if ``pack=True`` on a
                meta-device weight, or if ``weight_quant`` produces a value the
                block hooks cannot multiply (wrong type, shape, or axis).
            TypeError: If the layer is already frozen (re-quantizing codes is
                not always idempotent) or is a ``QLinear`` subclass whose class
                would be dropped.

        Example::

            >>> import torch
            >>> from mptorch import BinaryK, MXFP8_E4M3
            >>> from mptorch.quant import QLinear, block_gemm_formats
            >>> layer = QLinear(64, 32, formats=block_gemm_formats(MXFP8_E4M3, MXFP8_E4M3))
            >>> x = torch.randn(4, 64)
            >>> with torch.no_grad():
            ...     before = layer(x)
            ...     _ = layer.freeze_packed_()
            ...     torch.equal(layer(x), before), layer.weight
            (True, None)
            >>> sorted(layer.state_dict())
            ['_extra_state', 'bias', 'weight_codes', 'weight_scales']
        """
        if type(self) is not QLinear:
            if isinstance(self, QPackedLinear):
                raise TypeError(
                    "this layer is frozen already: freezing it again would quantize its codes "
                    "a second time, which is not always the identity"
                )
            raise TypeError(
                f"freeze_packed_ switches a QLinear's class to QPackedLinear, and this layer is "
                f"a {type(self).__name__}, whose own class the switch would drop"
            )
        packed = _frozen_codes(self, pack)
        self.register_parameter("weight", None)
        self.register_buffer("weight_codes", packed.data)
        self.register_buffer("weight_scales", packed.scales)
        self._packing = (
            packed.fmt,
            packed.shape,
            packed.tensor_scale,
            packed.dtype,
            packed.carrier,
        )
        _switch_class(self, QPackedLinear)
        return cast(QPackedLinear, self)


def _switch_class(layer: Any, cls: type) -> None:
    """Change ``layer``'s class in place, as ``torch.nn.utils.parametrize``
    does to the modules it wraps: the object itself, its parameters, buffers,
    hooks and submodules are unchanged."""
    layer.__class__ = cls


def _from_float(module: nn.Module, qcls: type, base: type, formats: Any) -> Any:
    """``qcls.from_float``: a shallow copy of ``module`` with its class switched.

    The copy refers to the same Parameters and buffers, through dictionaries
    of its own (every dict and set in the module's ``__dict__``: parameters,
    buffers, submodules and each kind of hook), so registering on one does not
    register on the other."""
    if type(module) is not base:
        raise TypeError(
            f"{qcls.__name__}.from_float takes an {base.__name__}, got a "
            f"{type(module).__name__}, whose own class the conversion would drop"
        )
    q = copy.copy(module)
    for key, value in vars(q).items():
        if isinstance(value, dict | set):
            vars(q)[key] = copy.copy(value)
    _switch_class(q, qcls)
    q.formats = _resolve_affine_formats(formats, "affine" if base is nn.Linear else "conv")
    return q


#: The version of a frozen layer's checkpoint layout, stored in its extra
#: state. Once a checkpoint file has been written in a layout, that layout
#: must stay readable, which is why the extra state has carried a version
#: number from the first layout on. Layout 2 is layout 1 plus the weight's
#: rotation (``GemmFormats.rotation``), and a layer without one still writes
#: layout 1, so its checkpoints stay what they were.
_PACKED_LAYOUT = 1
_PACKED_LAYOUT_ROTATED = 2

#: The dtypes a packing can record, keyed by the names its extra state uses.
_DTYPES = {
    str(d).removeprefix("torch."): d
    for d in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
}


def _frozen_codes(layer: QLinear, pack: bool) -> BlockPacked:
    """Return what ``freeze_packed_`` stores: the packing that the layer's
    forward pass multiplies, along the weight's input features."""
    formats = layer.formats
    qw = getattr(formats, "_block_weight", None)
    if not isinstance(qw, BlockQuant):
        raise ValueError(
            "freeze_packed_ stores the weight in the block format the layer multiplies it in, "
            "and this layer's formats do not come from mptorch.quant.block_gemm_formats, whose "
            "hooks are the ones that take a packed weight"
        )
    weight_quant = formats.weight_quant
    # Is the slot a BlockQuant's own .pack method, which caches its packing so
    # that the weight is packed only once? A rotated slot runs it after the
    # rotation, and its codes are those of the rotated weight.
    inner = weight_quant.quant if isinstance(weight_quant, _RotatedQuant) else weight_quant
    owner = getattr(inner, "__self__", None)
    packer = owner if getattr(inner, "__func__", None) is BlockQuant.pack else None
    weight = layer.weight
    if not pack:
        if isinstance(packer, BlockQuant):
            packer._memo[0] = None
        return _zeroed_codes(weight, packer if isinstance(packer, BlockQuant) else qw)
    if weight.is_meta:
        raise ValueError(
            "this layer's weight is on the meta device and has no values to pack: freeze it "
            "with pack=False, then load a frozen checkpoint (load_state_dict(..., assign=True))"
        )
    # the codes carry no gradient, and the packing ops refuse a weight that
    # requires grad while grad mode is on
    with torch.no_grad():
        q_weight = weight_quant(weight) if weight_quant else weight
        if isinstance(q_weight, torch.Tensor):
            return qw.pack_fresh(q_weight, 1)
    if isinstance(packer, BlockQuant):
        packer._memo[0] = None
    if isinstance(q_weight, BlockPacked):
        if q_weight.shape != tuple(weight.shape) or q_weight.axis != 1:
            raise ValueError(
                f"freeze_packed_ stores the weight packed along its input features (axis 1), and "
                f"this layer's weight_quant packed it as {q_weight}"
            )
        return q_weight
    raise ValueError(
        f"freeze_packed_ stores what the layer's forward multiplies, and its weight_quant "
        f"returns a {type(q_weight).__name__}, which the block hooks do not take"
    )


def _zeroed_codes(weight: torch.Tensor, q: BlockQuant) -> BlockPacked:
    """Return a packing of ``weight``'s shape in ``q``'s format, with every
    code zero, for a checkpoint to fill. The buffer shapes come from
    ``block_pack``'s Meta kernel, so nothing is actually packed."""
    fmt = q.fmt
    wide, _ = _call_carrier(q.carrier, weight.dtype)
    carrier = _CARRIER[wide]
    meta = torch.empty(weight.shape, dtype=carrier, device="meta")
    data, scales = torch.ops.mptorch.block_pack.default(
        meta, _block_format_ints(fmt), fmt.elem_max, fmt.scale_max, 1.0, q.rounding.value
    )
    codes = torch.zeros(data.shape, dtype=torch.uint8, device=weight.device)
    scale_codes = torch.zeros(scales.shape, dtype=torch.uint8, device=weight.device)
    return BlockPacked(codes, scale_codes, fmt, tuple(weight.shape), 1, 1.0, weight.dtype, carrier)


def _rotation_state(rotation: Hadamard | None) -> dict[str, Any] | None:
    """A rotation as the plain values a frozen layer's extra state holds."""
    if rotation is None:
        return None
    carrier = None if rotation.carrier is None else str(rotation.carrier).removeprefix("torch.")
    return {
        "size": rotation.size,
        "signed": rotation.signed,
        "seed": rotation.seed,
        "carrier": carrier,
    }


class QPackedLinear(QLinear):
    """A :class:`QLinear` whose weight is stored solely as packed block codes.

    :meth:`QLinear.freeze_packed_` and :func:`mptorch.quant.freeze_packed_`
    convert a ``QLinear`` using :func:`mptorch.quant.block_gemm_formats` into
    this class in place; it is not constructed directly. It remains a
    ``QLinear`` (``isinstance`` holds) and matches the unfrozen forward pass
    output at a fraction of the memory. Codes and scales live in two ``uint8``
    buffers (``weight_codes`` and ``weight_scales``) that follow ``.to()`` and
    stay ``uint8`` under ``.half()``, while ``weight`` is ``None``. Format,
    shape, tensor scale, dtype, and carrier metadata are stored in
    ``state_dict`` under ``_extra_state``.

    The block format itself is reconstructed by model-building code rather than
    serialized. To load a frozen checkpoint, build the model with the same
    formats, call ``freeze_packed_(..., pack=False)`` to allocate zeroed
    buffers without packing, and load the ``state_dict``. Building on the meta
    device and loading with ``assign=True`` avoids ever allocating float
    weights. Loading a checkpoint with a mismatched format or shape raises an
    error naming both.

    :attr:`packed_weight` exposes the buffers as a
    :class:`mptorch.quant.BlockPacked`, and :meth:`unfreeze_packed_` restores a
    ``QLinear`` in place.
    """

    weight_codes: torch.Tensor
    weight_scales: torch.Tensor
    _packing: tuple[Any, tuple[int, ...], float, torch.dtype, torch.dtype]

    def __init__(self, *args: Any, **kwargs: Any):
        raise TypeError(
            "a QPackedLinear is made from a QLinear over block_gemm_formats, by "
            "layer.freeze_packed_() or mptorch.quant.freeze_packed_(model)"
        )

    @property
    def packed_weight(self) -> BlockPacked:
        """Return the packed weight as a :class:`mptorch.quant.BlockPacked`.

        Rebuilt on each access so it always wraps the current ``weight_codes``
        and ``weight_scales`` buffers after any ``.to()`` call.
        """
        fmt, shape, tensor_scale, dtype, carrier = self._packing
        return BlockPacked(
            self.weight_codes, self.weight_scales, fmt, shape, 1, tensor_scale, dtype, carrier
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the layer to ``input`` using its packed weight and ``formats``."""
        return CustomArithLinear.apply(input, self.packed_weight, self.bias, self.formats)

    def reset_parameters(self) -> None:
        """Raise ``RuntimeError`` because a frozen layer has no float weight to initialize."""
        raise RuntimeError(
            "a frozen layer has no float weight to initialize: unfreeze_packed_() it first"
        )

    def extra_repr(self) -> str:
        """Return a string summary including the block format label and packed byte size."""
        fmt = self._packing[0]
        nbytes = self.weight_codes.numel() + self.weight_scales.numel()
        return f"{super().extra_repr()}, weight={_block_label(fmt)}, packed_bytes={nbytes}"

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize packing metadata (layout, format, shape, scales, rotation) for checkpoints."""
        fmt, shape, tensor_scale, dtype, carrier = self._packing
        state = {
            "layout": _PACKED_LAYOUT,
            "format": list(_block_format_ints(fmt)),
            "elem_max": fmt.elem_max,
            "scale_max": fmt.scale_max,
            "shape": list(shape),
            "axis": 1,
            "tensor_scale": tensor_scale,
            "dtype": str(dtype).removeprefix("torch."),
            "carrier": str(carrier).removeprefix("torch."),
        }
        rotation = _rotation_state(self.formats._rotation)
        if rotation is not None:
            state["layout"] = _PACKED_LAYOUT_ROTATED
            state["rotation"] = rotation
        return state

    def set_extra_state(self, state: Any) -> None:
        """Validate checkpoint packing metadata against this layer and restore runtime state."""
        fmt, shape, _, _, _ = self._packing
        layout = state.get("layout") if isinstance(state, dict) else None
        if layout not in (_PACKED_LAYOUT, _PACKED_LAYOUT_ROTATED):
            raise ValueError(
                f"this checkpoint's frozen weight has layout version {layout!r}, and this "
                f"mptorch reads versions {_PACKED_LAYOUT} and {_PACKED_LAYOUT_ROTATED}"
            )
        own = self.get_extra_state()
        for key in ("format", "elem_max", "scale_max", "shape", "axis", "rotation"):
            if state.get(key) != own.get(key):
                raise ValueError(
                    f"this checkpoint's frozen weight has {key} {state.get(key)!r}, and this "
                    f"layer's ({_block_label(fmt)}, shape {shape}) has {own.get(key)!r}: build "
                    "the layer with the formats the checkpoint was frozen with"
                )
        dtype, carrier = _DTYPES.get(state.get("dtype")), _DTYPES.get(state.get("carrier"))
        if dtype is None or carrier not in _CARRIER:
            raise ValueError(
                f"this checkpoint's frozen weight names dtype {state.get('dtype')!r} and carrier "
                f"{state.get('carrier')!r}, which are not a float dtype and a carrier"
            )
        self._packing = (fmt, shape, float(state["tensor_scale"]), dtype, carrier)

    def unfreeze_packed_(self) -> QLinear:
        """Convert this layer back into a ``QLinear`` in place.

        Decodes the packed codes via :func:`mptorch.quant.block_unpack` into a
        float ``nn.Parameter`` in the original packed dtype (reflecting the
        quantized weight, not the pre-freeze float values). Useful for
        fine-tuning from a frozen checkpoint or exporting to tools expecting
        ``nn.Linear``. If the layer uses a weight rotation
        (``GemmFormats.rotation``), the decoded weight is inverse-rotated back.
        """
        weight = block_unpack(self.packed_weight).contiguous()
        rotation = self.formats._rotation
        if rotation is not None:
            weight = hadamard_rotate(weight, rotation, inverse=True)
        del self.weight_codes
        del self.weight_scales
        del self._packing
        _switch_class(self, QLinear)
        self.weight = nn.Parameter(weight)
        return self


def freeze_packed_(model: nn.Module, *, pack: bool = True) -> int:
    """Freeze every block-format ``QLinear`` in ``model`` in place.

    Calls :meth:`QLinear.freeze_packed_` on each ``QLinear`` whose formats come
    from :func:`mptorch.quant.block_gemm_formats`. Layers are frozen one at a
    time, requiring transient memory for only one layer's codes at once. A
    model too large for its target device in float can be frozen on CPU and
    moved afterward. All other modules are left unchanged.

    Args:
        model: Model or single layer to freeze in place.
        pack: Whether to pack weights immediately, as for
            :meth:`QLinear.freeze_packed_`. ``False`` allocates zeroed buffers
            for loading a frozen checkpoint. Default: ``True``

    Returns:
        Number of layers frozen.

    Example::

        >>> import torch
        >>> from torch import nn
        >>> from mptorch import BinaryK, MXFP8_E4M3
        >>> from mptorch.quant import QLinear, block_gemm_formats, freeze_packed_
        >>> def mlp():
        ...     return nn.Sequential(
        ...         QLinear(64, 64, formats=block_gemm_formats(MXFP8_E4M3, MXFP8_E4M3)),
        ...         nn.ReLU(),
        ...         QLinear(64, 8, formats=block_gemm_formats(MXFP8_E4M3, MXFP8_E4M3)),
        ...     )
        >>> model = mlp()
        >>> freeze_packed_(model)
        2
        >>> skeleton = mlp()  # to load: build, freeze without packing, then load
        >>> freeze_packed_(skeleton, pack=False)
        2
        >>> skeleton.load_state_dict(model.state_dict())
        <All keys matched successfully>
    """
    layers = [
        m
        for m in model.modules()
        if type(m) is QLinear and isinstance(getattr(m.formats, "_block_weight", None), BlockQuant)
    ]
    for m in layers:
        m.freeze_packed_(pack=pack)
    return len(layers)
