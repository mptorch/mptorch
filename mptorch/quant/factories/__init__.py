"""Factories that populate a layer's format container with quantized GEMMs.

Each factory returns the container a layer reads its arithmetic from: a
``QAffineFormats`` for ``QLinear`` and the convolutions, or a
``QMatmulFormats`` for ``QMatmul``. Their math hooks call the kernel ops in
:mod:`mptorch.quant.ops`. Factories are named after the operation whose layer
they configure, matching :mod:`mptorch.quant.modules` and
:mod:`mptorch.quant.functional`. Every public name is importable from
:mod:`mptorch.quant`, and this package re-exports none.
"""

# One module per operation:
#
#   linear     the *_gemm_formats factories: binaryK, superfp, cross-family, fixed point, block
#   matmul     matmul_formats, block_matmul_formats
#   conv       conv_formats, and the plain convolution a layer runs without a hook
#   _hooks     the hook builders the factories and mptorch.quant.GemmFormats compose: one per
#              pass and per kind of GEMM, and the containers' call contract
#   _exact     fixed-point GEMMs whose every step is exact, run on a vendor GEMM
