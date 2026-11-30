Quantized numerical kernels
===========================

A quantizer rounds the *inputs* of an operation, but a matrix product or
reduction also has intermediate rounding points at every step of every dot
product. A tensor core that takes 8-bit inputs with a 32-bit accumulator, an
accumulator that retains only 14 mantissa bits, and a fused multiply-add that
rounds once per step all produce different results on the exact same operands.
MPTorch's numerical kernels let you simulate these internal arithmetics.

Every dot-product computation in MPTorch shares **one core routine**: a batched
matrix product whose multiply-accumulate step and summation order you control.
The same routine powers dense matrix products, linear layers, implicit-GEMM
convolutions, block-format products, fixed-point GEMMs, and rounded sums.

This section covers the core routine and the functional kernels built around it:

- :doc:`arithmetic`: multiply-accumulate policies (``SplitMac``, ``FusedMac``),
  summation algorithms (``NAIVE``, ``KAHAN``, ``BLOCK``, ``TREE``),
  round-to-odd carriers, fixed-point GEMMs, and per-element palettes;
- :doc:`block`: block-format matrix products, tensor-scale placement, Hadamard
  rotations, and IEEE P3109 block operations;
- :doc:`convolutions`: 1D/2D/3D convolutions and both backward passes run as
  implicit GEMMs without unfolding tensors;
- :doc:`calling`: Python entry points (``qmatmul``, ``QMatmul``, flat ops),
  ``torch.compile`` / ``torch.export`` behavior, and performance notes;
- :doc:`pointwise`: elementwise arithmetic, activations, embeddings, fused
  one-pass ops, and piecewise-linear lookup tables (``PWLTable``);
- :doc:`reductions`: rounded sums (``qsum``, ``qmean``), ``qsoftmax``, and
  normalization ops (including L1/L∞ deviations and approximate inverse square
  roots);
- :doc:`attention`: scaled dot-product attention (``qattention``), grouped-query
  attention, and FlashAttention-2 tiling (``FlashFormats``).

.. toctree::
   :maxdepth: 1

   arithmetic
   block
   convolutions
   calling
   pointwise
   reductions
   attention

Matrix multiplication as the core routine
-----------------------------------------

The core routine computes a batched matrix product:

.. math::

   C_\beta = A_\beta B_\beta, \qquad
   A_\beta \in \mathbb{R}^{M \times K},\;
   B_\beta \in \mathbb{R}^{K \times N}, \qquad
   \beta = 1, \dots, \text{batch}.

Each output entry :math:`c_{\beta i j}` is a length-:math:`K` dot product
accumulated in a fixed, deterministic order:

.. math::

   s_0 = 0, \qquad
   s_k = \operatorname{step}\big(s_{k-1},\; a_{\beta i k},\; b_{\beta k j}\big)
   \quad (k = 1, \dots, K), \qquad
   c_{\beta i j} = s_K .

All GEMM-based operations in MPTorch share this loop and differ in only four
axes:

1. **How operands are loaded into tiles.** The kernel accesses :math:`A` and
   :math:`B` strictly through its tile loader:

   - Dense operands are read through their strides (transposition is just a
     flag; broadcasting is a zero stride).
   - Convolution operands are gathered directly from the input, weight, and
     gradient tensors with zeros inserted for padding (:doc:`convolutions`).
   - Block-format operands are decoded on the fly from packed codes and scales
     (:doc:`block`).

2. **What each step rounds.** A *mac* specifies the per-step rounding:
   ``SplitMac`` rounds products and partial sums separately, while ``FusedMac``
   rounds a single fused multiply-add. Any unrounded arithmetic runs in the
   active carrier (``binary32`` or ``binary64``; see :doc:`/concepts`,
   "Carriers").
3. **In what order terms are summed.** The *accumulate algorithm* chooses
   ``NAIVE``, ``KAHAN``, ``BLOCK``, or ``TREE`` (:doc:`arithmetic`). Because
   floating-point rounding is order-dependent, the summation order is fixed and
   identical across all devices.
4. **Per-element format and RNG state.** An optional *palette* lets an integer
   map pick a different format for each output element (:doc:`arithmetic`).
   Under stochastic rounding, each output element draws from a Philox stream
   keyed on its global output index :math:`(\beta, i, j)` from one seed per
   call.

Because summation order and random streams are independent of tiling and thread
scheduling, deterministic modes are bit-identical across CPU and CUDA, and
Apple GPUs match the CPU bit for bit—including stochastic rounding—modulo Metal
subnormal flush-to-zero between roundings (:ref:`apple-gpu`).

Inside the kernel, GPU thread blocks stage :math:`16 \times 16` operand tiles
in shared/threadgroup memory (16 steps of :math:`K` at a time), while CPU tasks
pack :math:`32 \times 32` tiles (32 steps at a time). Only the tile loader
changes between dense GEMMs, convolutions, and block products—so every entry
point matches the core routine on explicit matrices bit for bit:

.. list-table:: Operations built on the core routine
   :header-rows: 1
   :widths: 28 44 28

   * - Entry point
     - Matrix products computed
     - Operand loading
   * - ``qmatmul``, ``QMatmul``
     - :math:`AB` forward; :math:`G B^\top` and :math:`A^\top G` backward
       (float or fixed point)
     - Dense; transpose is a flag; ``[..., M, K] @ [K, N]`` folds into one GEMM
   * - ``QLinear`` (``*_gemm_formats``)
     - :math:`x W^\top` forward; :math:`G W` (igrad) and :math:`G^\top x`
       (wgrad)
     - Dense
   * - ``QConv1d``/``2d``/``3d`` (``conv_formats``)
     - One GEMM for forward and wgrad; one per stride residue class for igrad
     - Gathered on the fly from input, weight, and gradient
   * - ``block_matmul``, ``BlockMac``, ``block_gemm_formats``
     - Same passes as above, operands packed along their reduction axis
     - Decoded on the fly from ``uint8`` codes and scales
   * - ``qsum``, ``qmean``
     - :math:`\mathbf{1} \cdot x` along the reduced dimensions
     - Dense, paired with a ones vector

The snippet below verifies that four entry points (batched matmul, linear
layer, convolution, and block matmul) match the core routine on explicit
matrices bit for bit:

.. literalinclude:: ../../snippets/kernels_core.py
   :language: python
   :caption: docs/snippets/kernels_core.py

.. literalinclude:: ../../snippets/kernels_core.out
   :language: text
   :caption: output
