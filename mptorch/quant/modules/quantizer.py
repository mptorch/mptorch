"""Straight-through quantization with separate forward pass and backward pass formats.

The elementwise quantize ops (``binaryK_quantize``, ``superfp_quantize``, and
``fixedpoint_quantize``) are not differentiable and do not pretend to be.
Rounding to a coarse format has zero derivative almost everywhere, so any
gradient rule is a modeling choice rather than a property of the op. Making
that choice explicit here lets the raw ops reject tensors requiring gradients
instead of silently dropping them.

This module implements the straight-through estimator: the forward pass rounds
its input, and the backward pass passes the gradient through unchanged or
rounds it to a *different* format. That asymmetry is essential for QAT, which
commonly pairs a narrow forward pass format with a wider backward pass format.
Wrapping two quantizers in an ``nn.Module`` expresses this cleanly, unlike a
single op-level gradient hook.
"""

from collections.abc import Callable

import torch
from torch import nn

from mptorch.number import Number

from .._opaque import _opaque_backward
from ..mac import Quant


class _StraightThrough(torch.autograd.Function):
    """The straight-through estimator as an autograd Function.

    ``forward`` applies ``forward_quant`` to ``x``, and ``backward`` applies
    ``backward_quant`` to the incoming gradient; a ``None`` quantizer passes
    its tensor through unchanged. The two quantizers are not tensors and get
    no gradient, hence the two ``None`` that ``backward`` returns.
    """

    @staticmethod
    def forward(ctx, x, forward_quant, backward_quant):
        # hidden from torch function modes, as in CustomArithLinear
        with torch._C.DisableTorchFunction():
            ctx.backward_quant = backward_quant
            return forward_quant(x) if forward_quant else x

    @staticmethod
    def backward(ctx, *grad_outputs):
        with _opaque_backward():  # as in forward, except under compile (_opaque.py)
            grad = grad_outputs[0]
            q = ctx.backward_quant
            return (q(grad) if q else grad), None, None


class Quantizer(nn.Module):
    """Quantize in the forward pass, and quantize or pass through in the backward pass.

    This module implements the straight-through estimator. The output is
    ``forward_quant(x)``, and the gradient reaching ``x`` is
    ``backward_quant(grad)``. A pass whose quantizer is ``None`` is left
    unchanged. Because ``Quantizer`` subclasses ``nn.Module``, it can sit in
    any ``*_quant`` slot of ``QAffineFormats`` or ``QMatmulFormats``. Any
    stateful quantizers it wraps are registered with the parent model.

    Args:
        forward_quant: Forward pass quantizer. A :class:`mptorch.Number` format
            is wrapped in a :class:`mptorch.quant.Quant` using round-to-nearest
            ties-to-even. Any ``Tensor -> Tensor`` callable is used as given.
            ``None`` leaves the forward pass unchanged. Default: ``None``
        backward_quant: Backward pass quantizer, accepting the same forms as
            ``forward_quant``. Default: ``None``

    Shape:
        - Input: any shape.
        - Output: the same shape and dtype.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QAffineFormats, Quantizer
        >>> act = Quantizer(BinaryK(8, 4), BinaryK(8, 5))   # narrow forward, wider backward
        >>> x = torch.tensor([0.3], requires_grad=True)
        >>> y = act(x)
        >>> y
        tensor([0.3125], grad_fn=<_StraightThroughBackward>)
        >>> y.backward()
        >>> x.grad
        tensor([1.])
        >>> formats = QAffineFormats()
        >>> formats.input_quant = act   # a module, so it is in the state_dict
    """

    def __init__(
        self,
        forward_quant: Number | Callable | None = None,
        backward_quant: Number | Callable | None = None,
    ):
        super().__init__()
        self.forward_quant = (
            Quant(forward_quant) if isinstance(forward_quant, Number) else forward_quant
        )
        self.backward_quant = (
            Quant(backward_quant) if isinstance(backward_quant, Number) else backward_quant
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Round ``x`` with ``forward_quant``; its gradient is rounded with ``backward_quant``."""
        return _StraightThrough.apply(x, self.forward_quant, self.backward_quant)
