"""Softmax and normalization modules rounded by ``SoftmaxFormats`` or ``NormFormats``.

Each class subclasses its PyTorch counterpart and adds a ``formats`` attribute.
When ``formats`` is ``None``, the module runs PyTorch's standard forward pass.
When set to a :class:`~mptorch.quant.SoftmaxFormats` or
:class:`~mptorch.quant.NormFormats`, it runs the matching op in
:mod:`mptorch.quant.functional.norm`. Parameters, buffers, and ``state_dict``
keys match PyTorch identically. :func:`~mptorch.quant.convert_` replaces
PyTorch softmax and normalization modules with these.
"""

from typing import Any

import torch
from torch import nn

from ..functional.norm import qbatchnorm, qgroupnorm, qlayernorm, qrmsnorm, qsoftmax
from .format import _reject_positional_formats, _reject_positional_formats_args


class QSoftmax(nn.Softmax):
    """Quantized :class:`torch.nn.Softmax` backed by :func:`~mptorch.quant.qsoftmax`.

    Forwards ``dim`` to :class:`torch.nn.Softmax`. When ``formats`` is ``None``,
    the forward pass falls back to PyTorch's :class:`torch.nn.Softmax`.

    Args:
        dim: Dimension along which softmax is computed, forwarded to
            :class:`torch.nn.Softmax`. Default: ``None``
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.SoftmaxFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QSoftmax, SoftmaxFormats
        >>> fmt = BinaryK(16, 11)
        >>> sm = QSoftmax(dim=-1, formats=SoftmaxFormats.uniform(fmt, fmt))
        >>> sm(torch.randn(2, 4)).shape
        torch.Size([2, 4])
    """

    _mptorch_owned = True

    def __init__(self, dim: int | None = None, formats: Any = None) -> None:
        _reject_positional_formats(type(self).__name__, (("dim", dim),))
        super().__init__(dim)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute softmax rounded by ``formats``, or PyTorch's ``nn.Softmax`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qsoftmax(input, self.dim, self.formats)


class QLayerNorm(nn.LayerNorm):
    """Quantized :class:`torch.nn.LayerNorm` backed by :func:`~mptorch.quant.qlayernorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.LayerNorm`, keeping identical parameters and
    ``state_dict`` keys. When ``formats`` is ``None``, the forward pass falls
    back to PyTorch's :class:`torch.nn.LayerNorm`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.LayerNorm`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.LayerNorm`.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import NormFormats, QLayerNorm
        >>> fmt = BinaryK(16, 11)
        >>> ln = QLayerNorm(8, formats=NormFormats.uniform(fmt, fmt))
        >>> ln(torch.randn(2, 8)).shape
        torch.Size([2, 8])
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply layer norm rounded by ``formats``, or PyTorch's ``nn.LayerNorm`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qlayernorm(
            input, self.normalized_shape, self.weight, self.bias, self.eps, self.formats
        )


class QRMSNorm(nn.RMSNorm):
    """Quantized :class:`torch.nn.RMSNorm` backed by :func:`~mptorch.quant.qrmsnorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.RMSNorm`, keeping identical parameters and ``state_dict``
    keys. When ``formats`` is ``None``, the forward pass falls back to
    PyTorch's :class:`torch.nn.RMSNorm`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.RMSNorm`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.RMSNorm`.
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS norm rounded by ``formats``, or PyTorch's ``nn.RMSNorm`` when ``None``."""
        if self.formats is None:
            return super().forward(x)
        return qrmsnorm(x, self.normalized_shape, self.weight, self.eps, self.formats)


class QGroupNorm(nn.GroupNorm):
    """Quantized :class:`torch.nn.GroupNorm` backed by :func:`~mptorch.quant.qgroupnorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.GroupNorm`, keeping identical parameters and
    ``state_dict`` keys. When ``formats`` is ``None``, the forward pass falls
    back to PyTorch's :class:`torch.nn.GroupNorm`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.GroupNorm`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.GroupNorm`.
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply group norm rounded by ``formats``, or PyTorch's ``nn.GroupNorm`` when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qgroupnorm(input, self.num_groups, self.weight, self.bias, self.eps, self.formats)


class _QBatchNorm:
    """Shared forward pass for quantized batch normalization modules.

    Mirrors PyTorch's ``_BatchNorm`` logic (momentum, ``num_batches_tracked``,
    and selection between batch and running statistics), then dispatches to
    :func:`~mptorch.quant.qbatchnorm`.
    """

    formats: Any

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply batch norm rounded by ``formats``, or PyTorch's ``_BatchNorm`` when ``None``."""
        bn = self
        assert isinstance(bn, nn.modules.batchnorm._BatchNorm)
        if self.formats is None:
            return nn.modules.batchnorm._BatchNorm.forward(bn, input)
        # the layer's call, and none of the calls it makes, is what a torch function mode sees
        with torch._C.DisableTorchFunction():
            return self._rounded(bn, input)

    def _rounded(self, bn: nn.modules.batchnorm._BatchNorm, input: torch.Tensor) -> torch.Tensor:
        bn._check_input_dim(input)
        factor = 0.0 if bn.momentum is None else bn.momentum
        if bn.training and bn.track_running_stats and bn.num_batches_tracked is not None:
            bn.num_batches_tracked.add_(1)
            if bn.momentum is None:  # a cumulative moving average
                factor = 1.0 / float(bn.num_batches_tracked)
        if bn.training:
            training = True
        else:
            training = bn.running_mean is None and bn.running_var is None
        keep = not bn.training or bn.track_running_stats
        return qbatchnorm(
            input,
            bn.running_mean if keep else None,
            bn.running_var if keep else None,
            bn.weight,
            bn.bias,
            training,
            factor,
            bn.eps,
            self.formats,
        )


class QBatchNorm1d(_QBatchNorm, nn.BatchNorm1d):
    """Quantized :class:`torch.nn.BatchNorm1d` backed by :func:`~mptorch.quant.qbatchnorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.BatchNorm1d`, keeping identical parameters, running
    buffers, and ``state_dict`` keys. When ``formats`` is ``None``, the forward
    pass falls back to PyTorch's :class:`torch.nn.BatchNorm1d`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.BatchNorm1d`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.BatchNorm1d`.
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats


class QBatchNorm2d(_QBatchNorm, nn.BatchNorm2d):
    """Quantized :class:`torch.nn.BatchNorm2d` backed by :func:`~mptorch.quant.qbatchnorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.BatchNorm2d`, keeping identical parameters, running
    buffers, and ``state_dict`` keys. When ``formats`` is ``None``, the forward
    pass falls back to PyTorch's :class:`torch.nn.BatchNorm2d`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.BatchNorm2d`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.BatchNorm2d`.
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats


class QBatchNorm3d(_QBatchNorm, nn.BatchNorm3d):
    """Quantized :class:`torch.nn.BatchNorm3d` backed by :func:`~mptorch.quant.qbatchnorm`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.BatchNorm3d`, keeping identical parameters, running
    buffers, and ``state_dict`` keys. When ``formats`` is ``None``, the forward
    pass falls back to PyTorch's :class:`torch.nn.BatchNorm3d`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.BatchNorm3d`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.NormFormats` or ``None``. ``None`` falls
            back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.BatchNorm3d`.
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats
