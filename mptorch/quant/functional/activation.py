"""Activations that round their results to a simulated format via ``ActivationFormats``.

``qgelu``, ``qsilu``, ``qsigmoid``, ``qtanh``, ``qhardswish``, ``qhardsigmoid``, and
``qrelu`` compute in a carrier dtype and round once. They follow the same slot,
carrier, and backward-pass rules as the ops in
:mod:`mptorch.quant.functional.pointwise`: a ``None`` slot delegates to PyTorch, and
the backward pass rounds PyTorch's derivative of the unrounded activation.

The three gated activations (GELU, SiLU, and hardswish) can also round their gate.
When ``ActivationFormats(table=...)`` is supplied, the activation evaluates a
piecewise-linear table from :mod:`mptorch.quant.functional.pwl` instead of PyTorch's
function.
"""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .._opaque import _opaque_backward
from ..mac import _as_quant
from ..ops._checks import _checked_carrier
from ..ops._spec import _round_result, _stored
from .pointwise import _SAME, _carrier_dtype, _checked_slot, _label, _with_section
from .pwl import PWLTable, _rounded

__all__ = [
    "ActivationFormats",
    "qgelu",
    "qsilu",
    "qsigmoid",
    "qtanh",
    "qhardswish",
    "qhardsigmoid",
    "qrelu",
]


@dataclass(frozen=True, kw_only=True)
class ActivationFormats:
    """Rounding configuration for an activation's gate, output, and gradient.

    Used for a recipe's ``activation`` kind and the ``formats`` argument of
    :class:`~mptorch.quant.QGELU` and its sibling layers. Any slot left ``None`` skips
    rounding; with every slot ``None``, the activation matches PyTorch.

    Args:
        inner: Rounds the gate of the three gated activations in the carrier:
            ``erf(x / sqrt(2))`` (or ``tanh(sqrt(2/pi) * (x + 0.044715 * x**3))``) for
            GELU, ``sigmoid(x)`` for SiLU, and ``hardsigmoid(x)`` for hardswish. The
            output is then ``0.5 * x * (1 + gate)`` or ``x * gate`` in the carrier.
            Ignored by sigmoid, tanh, hardsigmoid, and ReLU. Accepts a
            :class:`~mptorch.quant.Quant`, a :class:`~mptorch.Number` (converted to
            ``Quant(fmt)``), a callable, or ``None``. Default: ``None``.
        out: Rounds the forward-pass output. Accepts a :class:`~mptorch.quant.Quant`,
            a :class:`~mptorch.Number` (converted to ``Quant(fmt)``), a callable, or
            ``None``. Default: ``None``.
        grad: Rounds the input gradient (PyTorch's unrounded activation derivative
            multiplied by the incoming gradient in the carrier). Accepts a
            :class:`~mptorch.quant.Quant`, a :class:`~mptorch.Number` (converted to
            ``Quant(fmt)``), a callable, or ``None``. Default: ``None``.
        carrier: Carrier dtype used for computation and rounding, as in
            :class:`~mptorch.quant.PointwiseFormats`. Default: ``None``.
        table: Optional :class:`~mptorch.quant.PWLTable` evaluated in the carrier in
            place of PyTorch's activation, with ``out`` rounding the result. The
            backward pass still uses the analytic derivative of the approximated
            activation. Default: ``None``.

    Raises:
        TypeError: As in :class:`~mptorch.quant.PointwiseFormats`, or if ``table`` is
            not a ``PWLTable`` or ``None``.
        ValueError: As in :class:`~mptorch.quant.PointwiseFormats`, for an ``rsqrt``
            table, or if both ``table`` and ``inner`` are set (a table has no gate).

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import ActivationFormats
        >>> af = ActivationFormats(out=BinaryK(8, 4))
        >>> af.label()
        'out Quant(BinaryK(K=8, P=4, bias=8), RNE)'
    """

    inner: Any = None
    out: Any = None
    grad: Any = None
    carrier: torch.dtype | None = None
    table: Any = None

    def __post_init__(self) -> None:
        carrier = _checked_carrier(self.carrier)
        for name in ("inner", "out", "grad"):
            slot = _as_quant(getattr(self, name), name)
            _checked_slot(slot, carrier, name)
            object.__setattr__(self, name, slot)
        if self.table is not None:
            if not isinstance(self.table, PWLTable):
                raise TypeError(
                    "ActivationFormats' table is a PWLTable or None, "
                    f"got {type(self.table).__name__}"
                )
            if self.table.reduction is not None:
                raise ValueError(
                    "this is a table of 1/sqrt, which a NormFormats takes as its inverse: an "
                    "activation's table has no reduction"
                )
            if self.inner is not None:
                raise ValueError(
                    "ActivationFormats has both a table and an inner rounding: a table replaces "
                    "the whole function, which then has no gate to round -- set one of them"
                )

    @classmethod
    def uniform(
        cls, quant: Any, *, grad: Any = _SAME, carrier: torch.dtype | None = None
    ) -> ActivationFormats:
        """Build an ``ActivationFormats`` using one rounding for gate, output, and gradient.

        Pass ``grad`` to override the backward-pass rounding (or ``None`` to leave the
        gradient unrounded). Both ``quant`` and ``grad`` accept a
        :class:`~mptorch.quant.Quant`, a :class:`~mptorch.Number`, a callable, or
        ``None``.
        """
        return cls(inner=quant, out=quant, grad=quant if grad is _SAME else grad, carrier=carrier)

    @property
    def _rounds(self) -> bool:
        return (
            self.inner is not None
            or self.out is not None
            or self.grad is not None
            or self.table is not None
        )

    def label(self) -> str:
        """A one-line summary, for reports."""
        slots = {"inner": self.inner, "out": self.out, "grad": self.grad}
        if self.inner is not None and self.inner == self.out == self.grad:
            parts = [f"quant {_label(self.inner)}"]
        else:
            parts = [f"{n} {_label(q)}" for n, q in slots.items() if q is not None]
        if self.table is not None:
            parts.insert(0, self.table.label())
        if self.carrier is not None:
            parts.append(f"carrier {str(self.carrier).removeprefix('torch.')}")
        return ", ".join(parts) or "torch"


# --- the activations -------------------------------------------------------------

# GELU's constants, as ATen's GeluKernel names them
_SQRT1_2 = math.sqrt(0.5)
_BETA = math.sqrt(2.0) * (2.0 / math.sqrt(math.pi)) * 0.5
_KAPPA = 0.044715

_GATED = ("gelu", "silu", "hardswish")


def _act_plain(act: str, x: torch.Tensor, approximate: str) -> torch.Tensor:
    if act == "gelu":
        return F.gelu(x, approximate=approximate)
    if act == "silu":
        return F.silu(x)
    if act == "sigmoid":
        return torch.sigmoid(x)
    if act == "tanh":
        return torch.tanh(x)
    if act == "hardswish":
        return F.hardswish(x)
    if act == "hardsigmoid":
        return F.hardsigmoid(x)
    return torch.relu(x)


def _gate(act: str, x: torch.Tensor, approximate: str) -> torch.Tensor:
    if act == "gelu":
        if approximate == "tanh":
            return torch.tanh(_BETA * (x + _KAPPA * (x * x * x)))
        return torch.erf(x * _SQRT1_2)
    if act == "silu":
        return torch.sigmoid(x)
    return F.hardsigmoid(x)


def _combine(act: str, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if act == "gelu":
        return x * 0.5 * (1 + gate)
    return x * gate


def _act_grad(act: str, g: torch.Tensor, x: torch.Tensor, approximate: str) -> torch.Tensor:
    """torch's backward op for ``act``, which is the gradient autograd gives."""
    aten = torch.ops.aten
    if act == "gelu":
        return aten.gelu_backward(g, x, approximate=approximate)
    if act == "silu":
        return aten.silu_backward(g, x)
    if act == "sigmoid":
        return aten.sigmoid_backward(g, torch.sigmoid(x))
    if act == "tanh":
        return aten.tanh_backward(g, torch.tanh(x))
    if act == "hardswish":
        return aten.hardswish_backward(g, x)
    if act == "hardsigmoid":
        return aten.hardsigmoid_backward(g, x)
    return aten.threshold_backward(g, x, 0)


def _act_forward(ctx, act: str, x: torch.Tensor, f: ActivationFormats, approximate: str):
    ctx.save_for_backward(x)
    ctx.formats, ctx.approximate = f, approximate
    if f.table is not None:
        if f.table.name is not None and f.table.name != act:
            raise ValueError(
                f"q{act} was given a table of {f.table.name}: an activation evaluates a table of "
                "its own function, or of one of yours (a table with no name)"
            )
        return _rounded(f.table, x, f.out, f.carrier, x.dtype)
    if f.inner is None and f.out is None:
        return _act_plain(act, x, approximate)
    dtype = x.dtype
    xc = x.to(_carrier_dtype(f.carrier, dtype))
    if f.inner is not None and act in _GATED:
        gate = _round_result(f.inner, _gate(act, xc, approximate), xc.dtype)
        t = _combine(act, xc, gate)
    else:
        t = _act_plain(act, xc, approximate)
    return _stored(t, dtype) if f.out is None else _round_result(f.out, t, dtype)


def _act_backward(ctx, act: str, g: torch.Tensor):
    (x,) = ctx.saved_tensors
    f: ActivationFormats = ctx.formats
    if f.grad is None:
        return _act_grad(act, g, x, ctx.approximate), None, None
    c = _carrier_dtype(f.carrier, g.dtype)
    gx = _act_grad(act, g.to(c), x.to(c), ctx.approximate)
    return _round_result(f.grad, gx, g.dtype), None, None


class _QGELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "gelu", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "gelu", grads[0])


class _QSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "silu", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "silu", grads[0])


class _QSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "sigmoid", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "sigmoid", grads[0])


class _QTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "tanh", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "tanh", grads[0])


class _QHardswish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "hardswish", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "hardswish", grads[0])


class _QHardsigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "hardsigmoid", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "hardsigmoid", grads[0])


class _QReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, formats, approximate):
        with torch._C.DisableTorchFunction():
            return _act_forward(ctx, "relu", x, formats, approximate)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return _act_backward(ctx, "relu", grads[0])


_ACTIVATIONS = {
    "gelu": _QGELU,
    "silu": _QSiLU,
    "sigmoid": _QSigmoid,
    "tanh": _QTanh,
    "hardswish": _QHardswish,
    "hardsigmoid": _QHardsigmoid,
    "relu": _QReLU,
}


def _activation(
    act: str, x: torch.Tensor, formats: ActivationFormats | None, approximate: str = "none"
) -> torch.Tensor:
    if formats is not None and not isinstance(formats, ActivationFormats):
        raise TypeError(
            f"q{act}'s formats is an ActivationFormats or None, got {type(formats).__name__}"
        )
    if formats is None or not formats._rounds:
        with torch._C.DisableTorchFunction():  # an op, not the calls it makes
            return _act_plain(act, x, approximate)
    return _ACTIVATIONS[act].apply(x, formats, approximate)


_ACT_DOC = """
    Args:
        x: Input floating-point tensor.
        formats: Rounding configuration specifying ``inner`` (for GELU, SiLU, and
            hardswish), ``out``, and ``grad``. Default: ``None`` (native PyTorch).
"""


def qgelu(
    x: torch.Tensor, formats: ActivationFormats | None = None, approximate: str = "none"
) -> torch.Tensor:
    """Compute ``F.gelu(x, approximate=approximate)``, rounded according to ``formats``.

    Evaluates PyTorch's ``F.gelu`` in the carrier, or ``0.5 * x * (1 + gate)`` over
    the rounded gate when ``formats.inner`` is set. The gate is ``erf(x / sqrt(2))``
    for ``approximate="none"`` and ``tanh(sqrt(2/pi) * (x + 0.044715 * x**3))`` for
    ``approximate="tanh"``. ``formats.out`` rounds the forward result, and
    ``formats.grad`` rounds PyTorch's ``gelu_backward`` in the carrier.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import ActivationFormats, qgelu
        >>> qgelu(torch.tensor([-1.0, 0.0, 1.0]), ActivationFormats(out=BinaryK(8, 4)))
        tensor([-0.1562,  0.0000,  0.8125])
    """
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate is 'none' or 'tanh', got {approximate!r}")
    return _activation("gelu", x, formats, approximate)


def qsilu(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``F.silu(x)``, rounded according to ``formats``.

    Evaluates PyTorch's ``F.silu`` in the carrier, or ``x * sigmoid(x)`` over the
    rounded gate when ``formats.inner`` is set. The backward pass uses PyTorch's
    ``silu_backward`` formula in the carrier, rounded by ``formats.grad``.
    """
    return _activation("silu", x, formats)


def qsigmoid(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``torch.sigmoid(x)`` in the carrier and round with ``formats.out``.

    The backward pass uses PyTorch's ``sigmoid_backward`` formula in the carrier,
    rounded by ``formats.grad``.
    """
    return _activation("sigmoid", x, formats)


def qtanh(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``torch.tanh(x)`` in the carrier and round with ``formats.out``.

    The backward pass uses PyTorch's ``tanh_backward`` formula in the carrier,
    rounded by ``formats.grad``.
    """
    return _activation("tanh", x, formats)


def qhardswish(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``F.hardswish(x)``, rounded according to ``formats``.

    Evaluates PyTorch's ``F.hardswish`` in the carrier, or ``x * hardsigmoid(x)``
    over the rounded gate when ``formats.inner`` is set. The backward pass uses
    PyTorch's ``hardswish_backward`` formula in the carrier, rounded by
    ``formats.grad``.
    """
    return _activation("hardswish", x, formats)


def qhardsigmoid(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``F.hardsigmoid(x)`` in the carrier and round with ``formats.out``.

    The backward pass uses PyTorch's ``hardsigmoid_backward`` formula in the carrier,
    rounded by ``formats.grad``.
    """
    return _activation("hardsigmoid", x, formats)


def qrelu(x: torch.Tensor, formats: ActivationFormats | None = None) -> torch.Tensor:
    """Compute ``torch.relu(x)`` and round with ``formats.out``.

    Because ReLU is exact, the output is the format's direct rounding of each positive
    element. The backward pass uses PyTorch's ``threshold_backward`` formula, rounded
    by ``formats.grad``.
    """
    return _activation("relu", x, formats)


for _f in (qgelu, qsilu, qsigmoid, qtanh, qhardswish, qhardsigmoid, qrelu):
    _with_section(_f, _ACT_DOC)
