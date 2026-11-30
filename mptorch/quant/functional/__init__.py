"""Differentiable quantized functional operations, analogous to ``torch.nn.functional``.

Each function computes in a carrier dtype, rounds every step whose slot is set, and
defines its own backward pass. :mod:`mptorch.quant.modules` provides the matching layer
modules under the same module names. Every public symbol is importable from
:mod:`mptorch.quant`. This package intentionally leaves ``__init__.py`` without
re-exports to avoid circular imports among its submodules.
"""

# One module per operation:
#
#   pointwise    qadd, qsub, qmul, qdiv, qsqrt, qrsqrt, qexp, qpow, PointwiseFormats, and the slot,
#                carrier and fused-op helpers the other modules share
#   activation   qgelu, qsilu, qsigmoid, qtanh, qhardswish, qhardsigmoid, qrelu, ActivationFormats
#   embedding    qembedding
#   pwl          piecewise-linear tables: PWLTable, qpwl, FISR
#   reduce       qsum, qmean, ReductionFormats
#   norm         qsoftmax, qlayernorm, qrmsnorm, qgroupnorm, qbatchnorm, SoftmaxFormats, NormFormats
#   matmul       qmm, qbmm, qmatmul, and as_matmul_formats (the one name imported from its module)
#   rotation     hadamard_rotate and its value Hadamard, and the wrappers that rotate a product's
#                operand slots and gradients (GemmFormats.rotation)
#   attention    qattention, AttentionFormats, FlashFormats, and the nn.MultiheadAttention port
#   _flash       attention's flash path: FlashAttention-2's order, the loop and the batched path
#   blockwise    IEEE P3109's block operations on packed tensors, and two reductions
