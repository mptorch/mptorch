Block matrix products
=====================

A **block format** (:ref:`block-formats`) stores narrow element codes grouped
into blocks (or 2D tiles) that share a scale. Multiplying two block-format
tensors runs on the same core GEMM routine as dense products (:doc:`index`),
differing only in its tile loader—which decodes each element on the fly from
its packed code and block scale.

This page covers:

- where rounding happens inside a block matrix product;
- why blocks must run along the summed dimension :math:`K`;
- when a block product matches OCP MX v1.0's two-level dot product;
- applying per-tensor scales inside the loop versus in an epilogue;
- Hadamard rotations before block quantization;
- IEEE P3109's operations on packed blocks.

See :doc:`calling` for the Python functions (``block_matmul``, ``BlockMac``)
and :doc:`/layers` for layer recipes (``block_gemm_formats``,
``freeze_packed_``).

Quantization in the loop
------------------------

For :math:`C = AB` with :math:`A \in \mathbb{R}^{M \times K}` and
:math:`B \in \mathbb{R}^{K \times N}`, rounding occurs in two places:

**1. Packing the operands (once per product).** Each operand is block-quantized
along :math:`K`: rows of :math:`A` and columns of :math:`B` are split into
blocks of :math:`\beta` consecutive elements (or 2D tiles of :math:`\rho`
rows/columns by :math:`\beta` elements). During the GEMM, the tile loader
decodes each element in the active carrier (``binary64`` if either operand was
packed in ``binary64`` or ``carrier=torch.float64`` is set, else ``binary32``):

.. math::

   \tilde a_{ik} = e^A_{ik}\, \sigma^A_{\lfloor i/\rho \rfloor,\, \lfloor k/\beta \rfloor},
   \qquad
   \tilde b_{kj} = e^B_{kj}\, \sigma^B_{\lfloor j/\rho \rfloor,\, \lfloor k/\beta \rfloor}.

These decoded values match :func:`~mptorch.quant.block_unpack` bit for bit.

**2. Accumulating the sum (every step).** Because block-format hardware
multiplies narrow decoded elements directly, there is no separate multiply
format—each product uses the carrier's multiplication, and only the running sum
rounds to the optional :class:`~mptorch.BinaryK` accumulate format:

.. math::

   s_k = Q_{\text{acc}}\big(s_{k-1} + \operatorname{fl}(\tilde a_{ik}\, \tilde b_{kj})\big)
   \quad \text{(split)}, \qquad
   s_k = Q_{\text{acc}}\big(\tilde a_{ik}\, \tilde b_{kj} + s_{k-1}\big)
   \quad \text{(fused)}.

When ``acc=None``, the step uses plain carrier addition or FMA. All four
accumulate algorithms from :doc:`arithmetic` (``NAIVE``, ``KAHAN``, ``BLOCK``,
``TREE``) apply, and :math:`c_{ij} = s_K`.

On CUDA ``sm_89+`` with Triton installed, ``BlockMac(MXFP8_E4M3, acc=None,
tensor_core=True)`` (and ``MXFP8_E5M2``) opts into native hardware FP8 Tensor
Core MMA with per-block ``E8M0`` rescaling (hardware MMA accumulation order
rather than sequential FP32 FMA; never enabled by default).

Why the blocks run along K
--------------------------

When :math:`\beta` consecutive elements along :math:`K` share both operands'
scales, those scales factor cleanly out of the inner block dot product:

.. math::

   \sum_{k \in \kappa} \tilde a_{ik}\, \tilde b_{kj}
   \;=\; \sigma^A_{i\kappa}\, \sigma^B_{\kappa j}
   \sum_{k \in \kappa} e^A_{ik}\, e^B_{kj} .

OCP MX v1.0 defines block dot products this way so hardware can accumulate
narrow element products first and apply scales once per block. Factoring scales
out requires blocking along the reduction dimension :math:`K`.

During training, a linear layer's three passes sum over three different
dimensions:

.. list-table::
   :header-rows: 1
   :widths: 20 16 20 44

   * - Pass
     - Product
     - Reduction axis
     - Packed axes
   * - Forward
     - :math:`x W^\top`
     - Input features
     - :math:`x` along features, :math:`W` along input features
   * - Input gradient
     - :math:`G W`
     - Output features
     - :math:`G` along features, :math:`W` along output features
   * - Weight gradient
     - :math:`G^\top x`
     - Batch
     - :math:`G` and :math:`x` along the batch

Each tensor therefore participates along two axes across a training step. With
1D blocks, quantizing a weight along rows produces different values than
quantizing it along columns, so the input gradient sees a differently quantized
weight than the forward pass. Using **square 2D tiles** (:math:`\rho = \beta`,
such as NVFP4's 16×16 weight tiles) resolves this: one packing of :math:`W`
serves both the forward pass and (transposed) the input gradient (see
:doc:`/layers`, "Block formats").

Exact products, and OCP's order of summation
--------------------------------------------

Under an ``E8M0`` power-of-two scale, each decoded value is an element of at
most 8 significant bits times a power of two. Multiplying two such values
produces at most 16 significand bits, which is **exact in ``binary32``**
(within the normal range), and power-of-two scales commute with rounding. Two
consequences follow for all OCP MX formats:

- Split and fused steps produce identical results because
  :math:`\operatorname{fl}(\tilde a \tilde b) = \tilde a \tilde b`.
- Using ``AccumulateAlgorithm.BLOCK`` with ``block_size`` :math:`= \beta` and
  ``outer=None`` reproduces OCP MX's exact two-level dot product:

  .. math::

     c_{ij} = \sum_\kappa \operatorname{fl}\Big( \sigma^A_{i\kappa} \sigma^B_{\kappa j}
     \, D_{ij\kappa} \Big),
     \qquad D_{ij\kappa} = \sum_{k \in \kappa} e^A_{ik}\, e^B_{kj},

  where ``acc`` sets the inner block-sum precision and the outer sum runs in
  ``binary32``. (By contrast, the default ``NAIVE`` algorithm keeps a single
  running sum across all blocks and generally differs.)

Tensor scales: in the loop or after it
--------------------------------------

Mantissa-scaled formats (such as NVFP4's ``E4M3`` or ``SuperFP`` scales) also
carry a per-tensor scale :math:`S_t`. MPTorch supports applying :math:`S_t` in
two ways:

**1. In the loop (default).** Each block's scale is folded into its decode
factor :math:`\sigma = \operatorname{fl}(s\, S_t)`, so
:math:`\tilde a_{ik} = \operatorname{fl}(e^A_{ik} \cdot \sigma^A)`. Because
:math:`\sigma` uses full carrier precision, both decode and product may round,
while the accumulator sees true operand magnitudes.

**2. In the epilogue (``tensor_scale_epilogue=True``).** Matches NVIDIA's NVFP4
hardware GEMMs. The inner loop multiplies only elements and block scales
(:math:`e^A s^A`), and multiplies the final output once by
:math:`\alpha = \operatorname{fl}(S^A_t S^B_t)`:

.. math::

   c_{ij} = \operatorname{fl}\big(\alpha\, s_K\big), \qquad
   \alpha = \operatorname{fl}\big(S^A_t S^B_t\big), \qquad
   s_k = Q_{\text{acc}}\big(s_{k-1} + \operatorname{fl}(e^A s^A \, e^B s^B)\big).

For NVFP4 (``E2M1`` elements × ``E4M3`` scales), each :math:`e\,s` has at most
6 significant bits and each product at most 12, so the inner loop rounds only
the sum.

Three practical differences between the two modes (for non-power-of-two tensor
scales):

- **Accuracy:** With a ``binary32`` sum, the epilogue avoids decode/product
  roundings and is typically 2–3× closer to exact arithmetic.
- **Accumulator range:** Because unscaled values are summed inside the loop,
  NVFP4's peak decoded element is :math:`6 \times 448 = 2688` (products up to
  :math:`\sim 7 \times 10^6`). Narrow accumulators can therefore overflow in
  epilogue mode where in-loop scaling does not (NVIDIA hardware accumulates in
  ``float32``).
- **Output values:** The final epilogue multiplication :math:`\alpha s_K`
  rounds in the carrier, so the output does not sit on ``acc``'s grid.

Power-of-two scale formats (like MX ``E8M0``) have no tensor scale, so
``tensor_scale_epilogue`` has no effect on them.

.. literalinclude:: ../../snippets/kernels_block.py
   :language: python
   :caption: docs/snippets/kernels_block.py

.. literalinclude:: ../../snippets/kernels_block.out
   :language: text
   :caption: output

Rotating before block quantization
----------------------------------

Because a single outlier dictates a block's scale, all remaining elements in
that block lose precision. Applying an orthonormal rotation before quantization
spreads outliers evenly across each block—the idea behind QuaRot and SpinQuant.

Setting ``GemmFormats(rotation=Hadamard(size))`` rotates both operands of a
forward product along :math:`K` before quantization:

.. math::

   y = Q(xR)\,Q(WR)^\top, \qquad R = D\,\operatorname{diag}(H_r, \dots, H_r),

where :math:`H_r` is the orthonormal Walsh-Hadamard matrix of order :math:`r`
and :math:`D` is a random :math:`\pm 1` sign diagonal (enabled by default via
``signed=True``). Because :math:`RR^\top = I`, exact matrix products are
unchanged, preserving pretrained model weights. For :math:`a b`, operands
become :math:`a R` and :math:`R^\top b`.

Key implementation details:

- **Exact STE gradients:** Backward passes run in the rotated basis and rotate
  each gradient back along :math:`K`:
  :math:`\partial x = (\partial y\, Q(WR))\,R^\top` and
  :math:`\partial W = (\partial y^\top Q(xR))\,R^\top`. (Gradient passes pack
  along :math:`N` or batch, which the rotation does not mix.)
- **Automatic block size fallback:** If ``size`` does not divide :math:`K`, the
  rotation uses :math:`r = \gcd(\text{size}, K)` (largest shared power of two);
  odd :math:`K` is left unrotated.
- **Deterministic butterfly transform:** :func:`~mptorch.quant.hadamard_rotate`
  runs an :math:`O(K \log r)` butterfly of carrier additions followed by
  scaling by :math:`1/\sqrt{r}`—avoiding CUDA TF32 matmul drift. Random signs
  come from a deterministic integer hash of ``seed`` and channel index on the
  operand's device (without touching PyTorch's RNG streams), yielding
  bit-identical results across CPU, CUDA, and MPS. On CUDA when ``triton`` is
  installed (disable with ``MPTORCH_TRITON=0``), eligible rotations (:math:`r \le
  1024`) and fused rotate-plus-quantize steps run in a single SRAM/register
  Triton FWHT kernel with strided loading for arbitrary ``dim``.
- **Integration:** ``presets.mx(rotation=Hadamard(128))`` enables rotation
  across all linear layers, :meth:`~mptorch.quant.QLinear.freeze_packed_`
  stores rotated weight codes (recording the rotation in checkpoints), and
  :func:`~mptorch.quant.profile` counts rotations as element records.
  Convolutions do not support ``rotation``.

Impact on pretrained GPT-2 small
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluating Hugging Face's pretrained GPT-2 small on the first 32,768 tokens of
WikiText-2 test (all projections except tied ``lm_head``, float32 baseline
**26.76** perplexity; ``dev/experiments/hadamard_rotation.py perplexity
--library``, RTX 4060, 2026-11-25):

==========  ========  ======  ======================  ======  ======
Format      None      H, 1×   DH, 1× (seeds 0, 1, 2)  H, 4×   DH, 4×
==========  ========  ======  ======================  ======  ======
MXFP8 E4M3  27.83     27.29   26.94, 27.24, 26.94     26.99   27.01
MXFP4 E2M1  123.23    49.84   41.07, 41.67, 41.82     41.44   39.19
NVFP4       33.15     37.68   36.05, 35.89, 34.95     33.66   35.24
==========  ========  ======  ======================  ======  ======

*(1× uses the format's block size—32 for MX, 16 for NVFP4; 4× uses four times
that size.)*

- **MXFP4 and MXFP8 gain substantially:** Rotation removes up to 87% of
  MXFP4's perplexity degradation (DH, 4×) and 55–83% of MXFP8's (DH, 1×).
- **NVFP4 degrades slightly:** Rotation Gaussianizes each block. While MXFP4's
  power-of-two scale handles Gaussian blocks better than raw outlier-heavy GPT-2
  activations, NVFP4's fine E4M3 scale over 16 elements already outperforms its
  Gaussian error level on GPT-2 activations—so Gaussianizing raises error.
- **Runtime overhead:** Four elementwise rotation passes add 9–22% to a
  forward+backward MXFP8 linear step on CUDA (20–22% on 8 CPU threads).

.. literalinclude:: ../../snippets/kernels_block_rotation.py
   :language: python
   :caption: docs/snippets/kernels_block_rotation.py

.. literalinclude:: ../../snippets/kernels_block_rotation.out
   :language: text
   :caption: output

IEEE P3109's block operations
-----------------------------

MPTorch implements the packed-block operations defined in Section VIII of the
IEEE P3109 paper (`arXiv:2606.04028 <https://arxiv.org/abs/2606.04028>`__),
plus two reduction operations (``block_reduce_add`` and ``block_dot``). Every
operation decodes operands into the carrier, computes there, and packs/stores
the result:

.. list-table:: Packed-block operations
   :header-rows: 1
   :widths: 30 28 42

   * - MPTorch function
     - P3109 name
     - Behavior
   * - :func:`~mptorch.quant.block_project`
     - ``BlockProject``
     - Pack a tensor under caller-supplied ``scales`` instead of computing them
   * - :func:`~mptorch.quant.block_map`
     - ``BlockMap``
     - Apply a function to decoded packed tensor(s) and re-pack (given or auto scales)
   * - :func:`~mptorch.quant.block_exp`
     - ``BlockExp``
     - Elementwise exponential on a packed tensor
   * - :func:`~mptorch.quant.block_scaled_add`
     - ``ScaledAdd``
     - Elementwise sum of two packed tensors of the same shape
   * - :func:`~mptorch.quant.convert_to_block_max_abs_finite`
     - ``ConvertToBlockMaxAbsFinite``
     - Choose scales by rounding :math:`\max|x|` to nearest (peak lands near :math:`\pm 1`)
   * - :func:`~mptorch.quant.block_reduce_add`
     - ``BlockReduceAdd`` (MPTorch)
     - Sum each block's decoded values via :func:`~mptorch.quant.qsum`
   * - :func:`~mptorch.quant.block_dot`
     - ``BlockDotProduct`` (MPTorch)
     - Dot product per pair of blocks via :func:`~mptorch.quant.qbmm`

Key behavioral details:

- **``block_project`` rules:** With :math:`S` denoting the decoded block scale
  (including tensor scale for mantissa scales), each element :math:`X_i` maps
  to:

  .. math::

     Z_i = \begin{cases}
       \text{NaN} & \text{if } S \text{ or } X_i \text{ is NaN,} \\
       0 & \text{if } S = 0 \text{ (even for infinite } X_i\text{),} \\
       X_i / S & \text{otherwise,}
     \end{cases}

  and rounds once under ``SAT_FINITE`` clamped to ``elem_max``. Projecting onto
  ``block_pack``'s own scales matches ``block_pack`` bit for bit (except when a
  NaN scale zeroes elements instead of keeping prior codes; both decode to
  NaN). Passing a NaN element under a non-NaN scale in a format without a
  ``nan_code`` (E2M1, E2M3, E3M2) raises—which requires checking on-device and
  therefore synchronizes GPUs.
- **``convert_to_block_max_abs_finite``:** Unlike OCP's rule (which places the
  block maximum near ``elem_max``), this rounds each block's maximum finite
  magnitude directly to nearest in the scale format (ties to even exponent for
  power-of-two scales; divided by ``tensor_scale`` defaulting to
  :math:`\max|x| / \text{scale\_max}` for cast scales), placing the block peak
  near :math:`\pm 1`.
- **Reductions:** ``block_reduce_add`` and ``block_dot`` accept any mac (so all
  rounding modes and accumulate algorithms apply) and return one value per
  1D block of length :math:`\beta` (one row of a 2D tile) in the carrier dtype.
- **Performance:** ``block_project`` is a dedicated kernel on CPU, CUDA, and
  MPS (0.81–0.94× ``block_pack``'s time on CPU and 0.99–1.35× on an RTX 4060 at
  :math:`4096^2`, since it skips the max-reduction pass). The other functions
  compose existing ops.

.. literalinclude:: ../../snippets/kernels_block_p3109.py
   :language: python
   :caption: docs/snippets/kernels_block_p3109.py

.. literalinclude:: ../../snippets/kernels_block_p3109.out
   :language: text
   :caption: output

How the kernel decodes
----------------------

Before starting its reduction loop, each CUDA thread block, CPU task, or Metal
threadgroup builds two 256-entry lookup tables per operand: one mapping each
element code to its decoded value, and one mapping each scale code to its scale
factor (already multiplied by the tensor scale unless
``tensor_scale_epilogue=True``). Every tile load simply reads the element and
scale codes, indexes both tables, multiplies them in the carrier, and
normalizes zeros to ``+0.0``.

- **Element width limit:** Because the lookup tables have 256 entries, the
  block GEMM supports element codes up to **8 bits** (covering all OCP MX
  formats, NVFP4, byte-sized ``SuperFP``, and ``bfp(2)``–``bfp(8)``). Wider
  elements (up to 16 bits) work in ``block_pack``/``block_unpack``/``block_quantize``
  and can be unpacked before calling a dense float GEMM. (Keeping an arithmetic
  fallback in CUDA increased register pressure from 30–38 to 48–80 registers.)
- **Transposed reads:** Square-tiled weights packed along the other trailing
  dimension are read transposed at the cost of a single index select.
- **Carrier support:** Computes in ``binary32`` or ``binary64`` on CPU and CUDA
  (``binary32`` only on Apple GPUs).

.. note::

   **Decode overhead:** At :math:`1024^3` on an RTX 4060 laptop GPU compared
   with dense GEMMs on already-decoded ``float32`` operands
   (``dev/benchmarks/timing/benchmark_block.py``):

   - **Fused mac, ``RNE``:** 1.29–1.30× (cheapest inner step, so decode is most
     visible).
   - **Fused mac, ``SR``:** 1.07–1.09×.
   - **Split mac:** 0.40–0.41× (``RNE``) and 0.54–0.55× (``SR``)—faster than
     dense split mac because the block product skips the multiply-format cast.
