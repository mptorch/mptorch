"""Quantized PyTorch layers and their format containers.

Every layer subclasses or wraps its ``torch.nn`` counterpart and exposes a
``formats`` attribute. Leaving ``formats`` unset (``None`` or an empty
container) matches standard PyTorch behavior. All public symbols are
re-exported by :mod:`mptorch.quant`:

- **Format containers**: :class:`QAffineFormats`, :class:`QMatmulFormats`,
  :class:`QAttentionFormats`, and :class:`MultiheadAttentionFormats`.
- **Affine and matmul layers**: :class:`QLinear`, :class:`QPackedLinear`,
  :func:`freeze_packed_`, :class:`QMatmul`, :class:`QConv1d`, :class:`QConv2d`,
  and :class:`QConv3d`.
- **Straight-through quantizer**: :class:`Quantizer`.
- **Activations**: :class:`QGELU`, :class:`QSiLU`, :class:`QSigmoid`,
  :class:`QTanh`, :class:`QHardswish`, :class:`QHardsigmoid`, :class:`QReLU`,
  and :class:`QPWLActivation`.
- **Embedding, normalization, and attention**: :class:`QEmbedding`,
  :class:`QSoftmax`, :class:`QLayerNorm`, :class:`QRMSNorm`,
  :class:`QGroupNorm`, :class:`QBatchNorm1d`, :class:`QBatchNorm2d`,
  :class:`QBatchNorm3d`, and :class:`QMultiheadAttention`.
"""

from .activation import (
    QGELU,
    QHardsigmoid,
    QHardswish,
    QPWLActivation,
    QReLU,
    QSigmoid,
    QSiLU,
    QTanh,
)
from .attention import MultiheadAttentionFormats, QAttentionFormats, QMultiheadAttention
from .conv import QConv1d, QConv2d, QConv3d
from .embedding import QEmbedding
from .format import QAffineFormats, QMatmulFormats
from .linear import QLinear, QPackedLinear, freeze_packed_
from .matmul import QMatmul
from .norm import (
    QBatchNorm1d,
    QBatchNorm2d,
    QBatchNorm3d,
    QGroupNorm,
    QLayerNorm,
    QRMSNorm,
    QSoftmax,
)
from .quantizer import Quantizer

__all__ = [
    "QAffineFormats",
    "QMatmulFormats",
    "QLinear",
    "QPackedLinear",
    "freeze_packed_",
    "QMatmul",
    "QConv1d",
    "QConv2d",
    "QConv3d",
    "Quantizer",
    "QGELU",
    "QSiLU",
    "QSigmoid",
    "QTanh",
    "QHardswish",
    "QHardsigmoid",
    "QReLU",
    "QPWLActivation",
    "QEmbedding",
    "QSoftmax",
    "QLayerNorm",
    "QRMSNorm",
    "QGroupNorm",
    "QBatchNorm1d",
    "QBatchNorm2d",
    "QBatchNorm3d",
    "QAttentionFormats",
    "QMultiheadAttention",
    "MultiheadAttentionFormats",
]
