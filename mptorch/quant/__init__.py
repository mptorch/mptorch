"""Quantizers, quantized GEMMs, convolutions, differentiable ops, and layers.

Exports are grouped into seven layers of abstraction:

* Elementwise quantizers (:class:`Quant`, :class:`ScaledQuant`,
  :class:`Quantizer`, and low-level ``*_quantize`` ops).
* Low-level GEMM functions (one per kernel op, with explicit integer arguments).
* Format value types describing dot-product arithmetic (:class:`SplitMac`,
  :class:`FusedMac`, :class:`Palette`, :class:`BlockQuant`, :class:`BlockMac`).
* Block-format packing, GEMMs, and blockwise operations.
* Differentiable functional ops (``qmm``, ``qmatmul``, pointwise, activations,
  PWL tables, reductions, norms, attention, and Hadamard rotations).
* Drop-in ``torch.nn.Module`` layers and their format factories.
* Whole-model conversion, simulation, profiling, event counting, and
  ready-made recipes in :mod:`mptorch.quant.presets`.
"""

from . import presets
from .events import EVENTS, ROLES, EventCounts, EventReport, EventRow
from .factories.conv import conv_formats
from .factories.linear import (
    binaryK_gemm_formats,
    binaryK_gemm_formats_fma,
    binaryK_superfp_gemm_formats,
    block_gemm_formats,
    fixedpoint_gemm_formats,
    fixedpoint_gemm_formats_fma,
    superfp_binaryK_gemm_formats,
    superfp_gemm_formats,
    superfp_gemm_formats_fma,
)
from .factories.matmul import block_matmul_formats, matmul_formats
from .functional.activation import (
    ActivationFormats,
    qgelu,
    qhardsigmoid,
    qhardswish,
    qrelu,
    qsigmoid,
    qsilu,
    qtanh,
)
from .functional.attention import AttentionFormats, FlashFormats, qattention
from .functional.blockwise import (
    block_dot,
    block_exp,
    block_map,
    block_reduce_add,
    block_scaled_add,
    convert_to_block_max_abs_finite,
)
from .functional.embedding import qembedding
from .functional.matmul import qbmm, qmatmul, qmm
from .functional.norm import (
    NormFormats,
    SoftmaxFormats,
    qbatchnorm,
    qgroupnorm,
    qlayernorm,
    qrmsnorm,
    qsoftmax,
)
from .functional.pointwise import (
    PointwiseFormats,
    qadd,
    qdiv,
    qexp,
    qmul,
    qpow,
    qrsqrt,
    qsqrt,
    qsub,
)
from .functional.pwl import FISR, PWLTable, gelu_table, qpwl, silu_table
from .functional.reduce import ReductionFormats, qmean, qsum
from .functional.rotation import Hadamard, hadamard_rotate
from .instrument.conversion import (
    ConvertReport,
    ConvertRow,
    convert,
    convert_,
    register,
    unconvert_,
)
from .instrument.palettes import palette_maps, set_palette_maps_
from .instrument.profiling import ElementRecord, Profile, ProfileRecord, UncountedRecord, profile
from .instrument.recipe import GemmFormats, Recipe, Rule
from .instrument.simulation import (
    SimulatedModule,
    SimulateReport,
    SimulateRow,
    Simulation,
    simulate,
)
from .mac import BlockMac, BlockQuant, FusedMac, Palette, Quant, SplitMac
from .modules import (
    QGELU,
    MultiheadAttentionFormats,
    QAffineFormats,
    QAttentionFormats,
    QBatchNorm1d,
    QBatchNorm2d,
    QBatchNorm3d,
    QConv1d,
    QConv2d,
    QConv3d,
    QEmbedding,
    QGroupNorm,
    QHardsigmoid,
    QHardswish,
    QLayerNorm,
    QLinear,
    QMatmul,
    QMatmulFormats,
    QMultiheadAttention,
    QPackedLinear,
    QPWLActivation,
    QReLU,
    QRMSNorm,
    QSigmoid,
    QSiLU,
    QSoftmax,
    QTanh,
    Quantizer,
    freeze_packed_,
)
from .ops import (
    BlockPacked,
    binaryK_matmul,
    binaryK_matmul_fma,
    binaryK_matmul_fma_mixed,
    binaryK_matmul_mixed,
    binaryK_quantize,
    binaryK_quantize_,
    binaryK_superfp_matmul,
    block_matmul,
    block_pack,
    block_project,
    block_quantize,
    block_quantize_,
    block_unpack,
    fixedpoint_matmul,
    fixedpoint_matmul_fma,
    fixedpoint_quantize,
    fixedpoint_quantize_,
    superfp_binaryK_matmul,
    superfp_matmul,
    superfp_matmul_fma,
    superfp_matmul_fma_mixed,
    superfp_matmul_mixed,
    superfp_quantize,
    superfp_quantize_,
)
from .scaled import ScaledQuant
from .tensor import TensorQuant, max_finite

__all__ = [
    # elementwise quantization
    "binaryK_quantize",
    "superfp_quantize",
    "fixedpoint_quantize",
    "binaryK_quantize_",
    "superfp_quantize_",
    "fixedpoint_quantize_",
    "Quant",
    "ScaledQuant",
    "TensorQuant",
    "max_finite",
    "Quantizer",
    # the low-level GEMMs: one function per kernel op, every op argument spelled out
    "binaryK_matmul",
    "superfp_matmul",
    "binaryK_matmul_fma",
    "superfp_matmul_fma",
    "binaryK_matmul_mixed",
    "superfp_matmul_mixed",
    "binaryK_matmul_fma_mixed",
    "superfp_matmul_fma_mixed",
    "binaryK_superfp_matmul",
    "superfp_binaryK_matmul",
    "fixedpoint_matmul",
    "fixedpoint_matmul_fma",
    # format objects that describe a dot product's arithmetic
    "SplitMac",
    "FusedMac",
    "Palette",
    # block formats: packing, the block GEMM, and their format objects
    "BlockPacked",
    "block_pack",
    "block_unpack",
    "block_quantize",
    "block_quantize_",
    "block_project",
    "block_matmul",
    "BlockQuant",
    "BlockMac",
    # P3109's block operations on packed tensors, and mptorch's two reductions
    "block_map",
    "block_exp",
    "block_scaled_add",
    "convert_to_block_max_abs_finite",
    "block_reduce_add",
    "block_dot",
    # differentiable matmul functions
    "qmm",
    "qbmm",
    "qmatmul",
    # layers, and the factories that configure their arithmetic
    "QAffineFormats",
    "QMatmulFormats",
    "QLinear",
    "QPackedLinear",
    "freeze_packed_",
    "QMatmul",
    "QConv1d",
    "QConv2d",
    "QConv3d",
    "binaryK_gemm_formats",
    "superfp_gemm_formats",
    "binaryK_gemm_formats_fma",
    "superfp_gemm_formats_fma",
    "binaryK_superfp_gemm_formats",
    "superfp_binaryK_gemm_formats",
    "fixedpoint_gemm_formats",
    "fixedpoint_gemm_formats_fma",
    "matmul_formats",
    "conv_formats",
    "block_matmul_formats",
    "block_gemm_formats",
    # pointwise ops, activations and the embedding, each rounded once
    "PointwiseFormats",
    "ActivationFormats",
    "qadd",
    "qsub",
    "qmul",
    "qdiv",
    "qsqrt",
    "qrsqrt",
    "qexp",
    "qpow",
    "qgelu",
    "qsilu",
    "qsigmoid",
    "qtanh",
    "qhardswish",
    "qhardsigmoid",
    "qrelu",
    "qembedding",
    "QGELU",
    "QSiLU",
    "QSigmoid",
    "QTanh",
    "QHardswish",
    "QHardsigmoid",
    "QReLU",
    "QEmbedding",
    # piecewise-linear tables, and the approximate inverse square roots
    "PWLTable",
    "silu_table",
    "gelu_table",
    "qpwl",
    "QPWLActivation",
    "FISR",
    # reductions, softmax and the norms, each step rounded
    "ReductionFormats",
    "SoftmaxFormats",
    "NormFormats",
    "qsum",
    "qmean",
    "qsoftmax",
    "qlayernorm",
    "qrmsnorm",
    "qgroupnorm",
    "qbatchnorm",
    "QSoftmax",
    "QLayerNorm",
    "QRMSNorm",
    "QGroupNorm",
    "QBatchNorm1d",
    "QBatchNorm2d",
    "QBatchNorm3d",
    # attention, each part rounded
    "AttentionFormats",
    "FlashFormats",
    "qattention",
    "QAttentionFormats",
    "QMultiheadAttention",
    "MultiheadAttentionFormats",
    # converting or simulating a model from a recipe, and counting its products
    "GemmFormats",
    "Rule",
    "Recipe",
    "presets",
    "register",
    "convert_",
    "convert",
    "unconvert_",
    "ConvertReport",
    "ConvertRow",
    "simulate",
    "Simulation",
    "EVENTS",
    "ROLES",
    "EventCounts",
    "EventReport",
    "EventRow",
    "SimulateReport",
    "SimulateRow",
    "SimulatedModule",
    "profile",
    "Profile",
    "ProfileRecord",
    "ElementRecord",
    "UncountedRecord",
    "set_palette_maps_",
    "palette_maps",
    # rotating a product's operands before they are quantized
    "Hadamard",
    "hadamard_rotate",
]
