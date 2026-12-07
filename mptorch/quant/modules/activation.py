"""Activation modules that round according to an ``ActivationFormats``.

Each activation subclasses its PyTorch module and adds a ``formats`` attribute.
When ``formats`` is ``None``, the module runs PyTorch's standard forward pass
(honoring ``inplace`` where supported). When set to an
:class:`~mptorch.quant.ActivationFormats`, it runs the matching op in
:mod:`mptorch.quant.functional.activation` out of place, even when ``inplace``
is ``True``, because rounding always produces a new tensor.

:class:`QPWLActivation` evaluates a custom piecewise-linear table directly.
:class:`QSoftmax` lives alongside normalization layers in ``modules/norm.py``.
:func:`~mptorch.quant.convert_` replaces PyTorch activation modules with these.
"""

from typing import Any

import torch
from torch import nn

from ..functional.activation import qgelu, qhardsigmoid, qhardswish, qrelu, qsigmoid, qsilu, qtanh
from ..functional.pwl import qpwl
from .format import _reject_positional_formats


class QGELU(nn.GELU):
    """Quantized :class:`torch.nn.GELU` backed by :func:`~mptorch.quant.qgelu`.

    Forwards ``approximate`` to :class:`torch.nn.GELU`. When ``formats`` is
    ``None``, the forward pass falls back to PyTorch's :class:`torch.nn.GELU`.

    Args:
        approximate: GELU approximation mode (``"none"`` or ``"tanh"``),
            forwarded to :class:`torch.nn.GELU`. Default: ``"none"``
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import ActivationFormats, QGELU
        >>> act = QGELU(formats=ActivationFormats.uniform(BinaryK(8, 4)))
        >>> act(torch.randn(2, 4)).shape
        torch.Size([2, 4])
    """

    _mptorch_owned = True

    def __init__(self, approximate: str = "none", formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("approximate", approximate),))
        super().__init__(approximate)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply GELU rounded by ``formats``, or PyTorch's ``nn.GELU`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qgelu(input, self.formats, self.approximate)


class QSiLU(nn.SiLU):
    """Quantized :class:`torch.nn.SiLU` backed by :func:`~mptorch.quant.qsilu`.

    Forwards ``inplace`` to :class:`torch.nn.SiLU`. When ``formats`` is
    ``None``, the forward pass falls back to PyTorch's :class:`torch.nn.SiLU`
    (honoring ``inplace``); otherwise it runs out of place.

    Args:
        inplace: Whether PyTorch's fallback executes in place. Ignored when
            ``formats`` is set. Default: ``False``
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, inplace: bool = False, formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("inplace", inplace),))
        super().__init__(inplace)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply SiLU rounded by ``formats``, or PyTorch's ``nn.SiLU`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qsilu(input, self.formats)


class QSigmoid(nn.Sigmoid):
    """Quantized :class:`torch.nn.Sigmoid` backed by :func:`~mptorch.quant.qsigmoid`.

    When ``formats`` is ``None``, the forward pass falls back to PyTorch's
    :class:`torch.nn.Sigmoid`.

    Args:
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, formats: Any = None) -> None:
        super().__init__()
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply sigmoid rounded by ``formats``, or PyTorch's ``nn.Sigmoid`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qsigmoid(input, self.formats)


class QTanh(nn.Tanh):
    """Quantized :class:`torch.nn.Tanh` backed by :func:`~mptorch.quant.qtanh`.

    When ``formats`` is ``None``, the forward pass falls back to PyTorch's
    :class:`torch.nn.Tanh`.

    Args:
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, formats: Any = None) -> None:
        super().__init__()
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply tanh rounded by ``formats``, or PyTorch's ``nn.Tanh`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qtanh(input, self.formats)


class QHardswish(nn.Hardswish):
    """Quantized :class:`torch.nn.Hardswish` backed by :func:`~mptorch.quant.qhardswish`.

    Forwards ``inplace`` to :class:`torch.nn.Hardswish`. When ``formats`` is
    ``None``, the forward pass falls back to PyTorch's
    :class:`torch.nn.Hardswish` (honoring ``inplace``); otherwise it runs out
    of place.

    Args:
        inplace: Whether PyTorch's fallback executes in place. Ignored when
            ``formats`` is set. Default: ``False``
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, inplace: bool = False, formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("inplace", inplace),))
        super().__init__(inplace)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply hardswish rounded by ``formats``, or PyTorch's ``nn.Hardswish`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qhardswish(input, self.formats)


class QHardsigmoid(nn.Hardsigmoid):
    """Quantized :class:`torch.nn.Hardsigmoid` backed by :func:`~mptorch.quant.qhardsigmoid`.

    Forwards ``inplace`` to :class:`torch.nn.Hardsigmoid`. When ``formats`` is
    ``None``, the forward pass falls back to PyTorch's
    :class:`torch.nn.Hardsigmoid` (honoring ``inplace``); otherwise it runs out
    of place.

    Args:
        inplace: Whether PyTorch's fallback executes in place. Ignored when
            ``formats`` is set. Default: ``False``
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, inplace: bool = False, formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("inplace", inplace),))
        super().__init__(inplace)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply hardsigmoid rounded by ``formats``, or PyTorch's ``nn.Hardsigmoid`` if ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qhardsigmoid(input, self.formats)


class QReLU(nn.ReLU):
    """Quantized :class:`torch.nn.ReLU` backed by :func:`~mptorch.quant.qrelu`.

    Forwards ``inplace`` to :class:`torch.nn.ReLU`. When ``formats`` is
    ``None``, the forward pass falls back to PyTorch's :class:`torch.nn.ReLU`
    (honoring ``inplace``); otherwise it runs out of place.

    Args:
        inplace: Whether PyTorch's fallback executes in place. Ignored when
            ``formats`` is set. Default: ``False``
        formats: Rounding configuration, accepting an
            :class:`~mptorch.quant.ActivationFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(self, inplace: bool = False, formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("inplace", inplace),))
        super().__init__(inplace)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply ReLU rounded by ``formats``, or PyTorch's ``nn.ReLU`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qrelu(input, self.formats)


class QPWLActivation(nn.Module):
    """Piecewise-linear lookup-table activation backed by :func:`~mptorch.quant.qpwl`.

    Use this module for custom activation functions defined by a
    :class:`~mptorch.quant.PWLTable`. Standard PyTorch activations can also
    evaluate a table via the ``table`` attribute of
    :class:`~mptorch.quant.ActivationFormats`.

    Args:
        table: Piecewise-linear lookup table (:class:`~mptorch.quant.PWLTable`)
            to evaluate.
        quant: Forward pass output quantizer (:class:`~mptorch.quant.Quant`,
            callable, or ``None``), as for :func:`~mptorch.quant.qpwl`.
            Default: ``None``
        grad_quant: Backward pass gradient quantizer
            (:class:`~mptorch.quant.Quant`, callable, or ``None``), as for
            :func:`~mptorch.quant.qpwl`. Default: ``None``
        derivative: Optional analytic backward callable ``derivative(g, x)``,
            or ``None`` to use the table's default derivative. Default: ``None``
        carrier: Float carrier dtype (``torch.float32``, ``torch.float64``, or
            ``None``), as for :func:`~mptorch.quant.qpwl`. Default: ``None``
    """

    _mptorch_owned = True

    def __init__(
        self,
        table: Any,
        *,
        quant: Any = None,
        grad_quant: Any = None,
        derivative: Any = None,
        carrier: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.table, self.quant, self.grad_quant = table, quant, grad_quant
        self.derivative, self.carrier = derivative, carrier

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Evaluate ``table`` at ``input``, rounding outputs with ``quant``."""
        return qpwl(
            input,
            self.table,
            quant=self.quant,
            grad_quant=self.grad_quant,
            derivative=self.derivative,
            carrier=self.carrier,
        )

    def extra_repr(self) -> str:
        """Return the formatted label of the underlying piecewise-linear table."""
        return self.table.label()
