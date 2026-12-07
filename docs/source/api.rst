.. _api-reference:

API reference
=============

This page lists MPTorch's public classes and functions, grouped to mirror the
user guides: formats, quantizers, kernels, layers, and model instrumentation.
Formats and mode enums are importable from ``mptorch``; quantizers, kernels,
layers, and instrumentation tools are importable from ``mptorch.quant``. There
are two exceptions: format-check functions live in ``mptorch.number``, and
:func:`~mptorch.quant.functional.matmul.as_matmul_formats` lives in
``mptorch.quant.functional.matmul``.

Number formats and modes
------------------------

See :doc:`concepts`. Every format object is immutable (frozen), hashable, and
compared by value:

- :class:`~mptorch.BinaryK`, :class:`~mptorch.SuperFP`, and
  :class:`~mptorch.OCPFloat`: binary floating-point families (IEEE P3109,
  SuperFP, and exact OCP OFP8/MXFP6/MXFP4);
- :class:`~mptorch.FixedPoint`: uniformly spaced fixed-point numbers;
- :class:`~mptorch.BlockFormat`: narrow element codes sharing a scale per block
  or 2D tile.

Named presets importable directly from ``mptorch`` include IEEE P3109 layouts
(``E8M0``, ``E4M3``, ``E5M2``, ``E2M1``, ``E2M3``, ``E3M2``, each a
:class:`~mptorch.BinaryK`), exact OCP floating-point formats (``OFP8_E4M3``,
``OFP8_E5M2``, ``OCP_E2M3``, ``OCP_E3M2``, ``OCP_E2M1``, each an
:class:`~mptorch.OCPFloat`), and block formats (``MXFP8_E4M3``, ``MXFP8_E5M2``,
``MXFP6_E2M3``, ``MXFP6_E3M2``, ``MXFP4_E2M1``, ``NVFP4``, each a
:class:`~mptorch.BlockFormat`). :func:`~mptorch.bfp` builds block
floating-point formats.

The enums :class:`~mptorch.RoundMode`, :class:`~mptorch.SaturationMode`,
:class:`~mptorch.SubnormalsMode`, and :class:`~mptorch.AccumulateAlgorithm`
mirror the C++ enums in ``mptorch/csrc/common/modes.h`` by name and integer
value. :class:`~mptorch.Domain` and :class:`~mptorch.Overflow` are Python-only
enums folded into kernel arguments during format resolution.

.. module:: mptorch

Formats
~~~~~~~

.. autoclass:: BinaryK
   :undoc-members:

.. autoclass:: SuperFP
   :undoc-members:

.. autoclass:: FixedPoint
   :undoc-members:

.. autoclass:: OCPFloat
   :undoc-members:

.. autoclass:: BlockFormat
   :undoc-members:

.. autoclass:: ScaleRounding
   :undoc-members:

.. autofunction:: bfp

Modes
~~~~~

.. autoclass:: RoundMode
   :undoc-members:

.. autoclass:: SaturationMode
   :undoc-members:

.. autoclass:: Domain
   :undoc-members:

.. autoclass:: SubnormalsMode
   :undoc-members:

.. autoclass:: AccumulateAlgorithm
   :undoc-members:

.. autoclass:: Overflow
   :undoc-members:

Base classes and warnings
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: Number

.. autoclass:: FloatFormat

.. autoexception:: FormatRangeWarning

Format checks
~~~~~~~~~~~~~

These functions test a format against two floating-point types: the
*carrier*, the binary float (binary32 or binary64) that a cast rounds in,
and the *storage* dtype that the result is written to, when that dtype is
narrower than the carrier. They raise :exc:`ValueError` when the format
cannot work in that type at all, and warn with
:class:`~mptorch.FormatRangeWarning` when it works over only part of its
range. A format runs them when it is built, to reject what no carrier can
hold. The quantizers and matrix products report their findings on each
call, for the carrier and the dtype of that call. The checks are importable
from ``mptorch.number``.

.. module:: mptorch.number

.. autofunction:: check_binaryK

.. autofunction:: check_binaryK_carrier

.. autofunction:: check_binaryK_storage

.. autofunction:: check_superfp

.. autofunction:: check_superfp_carrier

.. autofunction:: check_superfp_storage

.. autofunction:: check_fixedpoint

.. autofunction:: check_fixedpoint_carrier

.. autofunction:: check_fixedpoint_storage

.. autofunction:: check_ocp

.. autofunction:: check_ocp_carrier

.. autofunction:: check_ocp_storage

.. autofunction:: check_block_carrier

.. autofunction:: check_block_storage

Quantizers
----------

See :doc:`quantizers`.

.. module:: mptorch.quant

.. autofunction:: binaryK_quantize

.. autofunction:: superfp_quantize

.. autofunction:: fixedpoint_quantize

.. autofunction:: ocp_quantize

.. autofunction:: binaryK_quantize_

.. autofunction:: superfp_quantize_

.. autofunction:: fixedpoint_quantize_

.. autofunction:: ocp_quantize_

.. autoclass:: Quant
   :special-members: __call__

.. autoclass:: ScaledQuant
   :special-members: __call__

.. autoclass:: Quantizer

Block quantizers
~~~~~~~~~~~~~~~~

.. autofunction:: block_quantize

.. autofunction:: block_quantize_

.. autofunction:: block_pack

.. autofunction:: block_unpack

.. autofunction:: block_project

.. autoclass:: BlockPacked

.. autoclass:: BlockQuant
   :special-members: __call__

Block operations
~~~~~~~~~~~~~~~~

IEEE P3109 block operations on packed tensors, plus MPTorch's two block
reductions (:doc:`kernels/block`, "IEEE P3109's block operations").

.. autofunction:: block_map

.. autofunction:: block_exp

.. autofunction:: block_scaled_add

.. autofunction:: convert_to_block_max_abs_finite

.. autofunction:: block_reduce_add

.. autofunction:: block_dot

Kernels
-------

See :doc:`kernels/index`.

The arithmetic of a dot product
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A *mac* specifies one multiply-accumulate step of a dot product:
:class:`~mptorch.quant.SplitMac` rounds products and partial sums separately,
:class:`~mptorch.quant.FusedMac` rounds a single fused multiply-add, and
:class:`~mptorch.quant.BlockMac` multiplies packed block-format operands.
Placing a :class:`~mptorch.quant.Palette` in a mac's format slot lets each
output element pick from up to eight formats. All four classes are frozen and
hashable so kernel resolution is cached by value.

.. autoclass:: SplitMac

.. autoclass:: FusedMac

.. autoclass:: Palette

.. autoclass:: BlockMac

Matrix products
~~~~~~~~~~~~~~~

.. automodule:: mptorch.quant.functional.matmul
   :no-members:

.. currentmodule:: mptorch.quant

.. autofunction:: qmatmul

.. autofunction:: qmm

.. autofunction:: qbmm

.. autofunction:: mptorch.quant.functional.matmul.as_matmul_formats

.. autoclass:: QMatmulFormats

.. autoclass:: QMatmul

.. autofunction:: matmul_formats

.. autofunction:: block_matmul

.. autofunction:: block_matmul_formats

The schema tier
~~~~~~~~~~~~~~~

One function per kernel operation. Each takes every argument of the
operation explicitly, and none of them is differentiable. See
:doc:`kernels/calling` for when to use these instead of ``qmatmul``.

.. autofunction:: binaryK_matmul

.. autofunction:: superfp_matmul

.. autofunction:: binaryK_matmul_fma

.. autofunction:: superfp_matmul_fma

.. autofunction:: binaryK_matmul_mixed

.. autofunction:: superfp_matmul_mixed

.. autofunction:: binaryK_matmul_fma_mixed

.. autofunction:: superfp_matmul_fma_mixed

.. autofunction:: binaryK_superfp_matmul

.. autofunction:: superfp_binaryK_matmul

.. autofunction:: fixedpoint_matmul

.. autofunction:: fixedpoint_matmul_fma

Layers
------

See :doc:`layers`.

.. autoclass:: QAffineFormats

.. autoclass:: QLinear

.. autoclass:: QPackedLinear
   :exclude-members: forward, reset_parameters, extra_repr, get_extra_state, set_extra_state

.. autofunction:: freeze_packed_

.. autoclass:: QConv1d

.. autoclass:: QConv2d

.. autoclass:: QConv3d

Layer arithmetic factories
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: binaryK_gemm_formats

.. autofunction:: binaryK_gemm_formats_fma

.. autofunction:: superfp_gemm_formats

.. autofunction:: superfp_gemm_formats_fma

.. autofunction:: binaryK_superfp_gemm_formats

.. autofunction:: superfp_binaryK_gemm_formats

.. autofunction:: fixedpoint_gemm_formats

.. autofunction:: fixedpoint_gemm_formats_fma

.. autofunction:: conv_formats

.. autofunction:: block_gemm_formats

Pointwise ops and activations
-----------------------------

See :doc:`kernels/pointwise`, and :doc:`layers` for the modules.

.. autoclass:: PointwiseFormats
   :members: uniform, label

.. autoclass:: ActivationFormats
   :members: uniform, label

.. autofunction:: qadd

.. autofunction:: qsub

.. autofunction:: qmul

.. autofunction:: qdiv

.. autofunction:: qsqrt

.. autofunction:: qrsqrt

.. autofunction:: qexp

.. autofunction:: qpow

.. autofunction:: qgelu

.. autofunction:: qsilu

.. autofunction:: qsigmoid

.. autofunction:: qtanh

.. autofunction:: qhardswish

.. autofunction:: qhardsigmoid

.. autofunction:: qrelu

.. autofunction:: qembedding

.. autoclass:: QGELU

.. autoclass:: QSiLU

.. autoclass:: QSigmoid

.. autoclass:: QTanh

.. autoclass:: QHardswish

.. autoclass:: QHardsigmoid

.. autoclass:: QReLU

.. autoclass:: QEmbedding

Piecewise-linear tables, and the approximate inverse square roots
(:doc:`kernels/pointwise`, "Lookup-table activations";
:doc:`kernels/reductions`, "Norm variants"):

.. autoclass:: PWLTable
   :members: fit, rsqrt, max_error, label, segments

.. autofunction:: silu_table

.. autofunction:: gelu_table

.. autofunction:: qpwl

.. autoclass:: QPWLActivation

.. autoclass:: FISR

Sums, softmax and norms
-----------------------

See :doc:`kernels/reductions`, and :doc:`layers` for the modules.

.. autoclass:: ReductionFormats
   :members: uniform, label

.. autoclass:: SoftmaxFormats
   :members: uniform, label

.. autoclass:: NormFormats
   :members: uniform, label

.. autofunction:: qsum

.. autofunction:: qmean

.. autofunction:: qsoftmax

.. autofunction:: qlayernorm

.. autofunction:: qrmsnorm

.. autofunction:: qgroupnorm

.. autofunction:: qbatchnorm

.. autoclass:: QSoftmax

.. autoclass:: QLayerNorm

.. autoclass:: QRMSNorm

.. autoclass:: QGroupNorm

.. autoclass:: QBatchNorm1d

.. autoclass:: QBatchNorm2d

.. autoclass:: QBatchNorm3d

Attention
---------

See :doc:`kernels/attention`, :doc:`layers` for the module and :doc:`instrument` for the
recipes.

.. autoclass:: AttentionFormats
   :members: uniform, label

.. autoclass:: FlashFormats
   :members: label

.. autofunction:: qattention

.. autoclass:: QMultiheadAttention

.. autoclass:: QAttentionFormats

.. autoclass:: MultiheadAttentionFormats
   :members: label, container

Converting or simulating a model
--------------------------------

See :doc:`instrument`.

.. autoclass:: GemmFormats

.. autoclass:: Rule

.. autoclass:: Recipe

.. autofunction:: convert_

.. autofunction:: convert

.. autofunction:: unconvert_

.. autofunction:: simulate

.. autoclass:: Simulation
   :members: report, events, wrap

.. autoclass:: SimulateReport

.. autoclass:: SimulateRow

.. autoclass:: SimulatedModule
   :members: close

.. autofunction:: register

.. autoclass:: ConvertReport

.. autoclass:: ConvertRow

.. autofunction:: profile

.. autoclass:: Profile

.. autoclass:: ProfileRecord

.. autoclass:: ElementRecord

.. autoclass:: UncountedRecord

.. automodule:: mptorch.quant.events
   :no-members:

.. currentmodule:: mptorch.quant

.. autoclass:: EventReport
   :members: by_format

.. autoclass:: EventRow

.. autoclass:: EventCounts

.. autodata:: EVENTS

.. autodata:: ROLES

.. autofunction:: set_palette_maps_

.. autofunction:: palette_maps

Setting ``rotation`` on :class:`~mptorch.quant.GemmFormats` rotates a product's
operands along :math:`K` before quantization (:doc:`kernels/block`, "Rotating
before block quantization"):

.. autoclass:: Hadamard
   :members: block, label

.. autofunction:: hadamard_rotate

The ready-made recipes are in ``mptorch.quant.presets``:

.. autofunction:: mptorch.quant.presets.uniform

.. autofunction:: mptorch.quant.presets.fp8

.. autofunction:: mptorch.quant.presets.mx
