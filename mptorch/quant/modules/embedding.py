"""Quantized embedding module backed by :func:`~mptorch.quant.qembedding`."""

from typing import Any

import torch
from torch import nn

from ..functional.embedding import qembedding
from .format import _reject_positional_formats_args


class QEmbedding(nn.Embedding):
    """Quantized :class:`torch.nn.Embedding` backed by :func:`~mptorch.quant.qembedding`.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.Embedding`, keeping identical parameters and
    ``state_dict`` keys. When ``formats`` is set, ``formats.quant`` rounds the
    gathered rows in the forward pass and ``formats.grad_quant`` rounds the
    weight gradient after summing over repeated indices in the backward pass.
    When ``formats`` is ``None``, the forward pass falls back to PyTorch's
    :class:`torch.nn.Embedding`.

    Args:
        *args: Positional arguments forwarded to :class:`torch.nn.Embedding`.
        formats: Rounding configuration, accepting a
            :class:`~mptorch.quant.PointwiseFormats` or ``None``. ``None``
            falls back to standard PyTorch. Default: ``None``
        **kwargs: Keyword arguments forwarded to :class:`torch.nn.Embedding`.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import PointwiseFormats, QEmbedding
        >>> emb = QEmbedding(16, 8, formats=PointwiseFormats(quant=BinaryK(8, 4)))
        >>> emb(torch.tensor([0, 3, 7])).shape
        torch.Size([3, 8])
    """

    _mptorch_owned = True

    def __init__(self, *args: Any, formats: Any = None, **kwargs: Any) -> None:
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Gather rows for ``input``, rounded by ``formats`` or PyTorch when ``None``."""
        if self.formats is None:
            return super().forward(input)
        return qembedding(
            input,
            self.weight,
            self.formats,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
