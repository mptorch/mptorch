Calling the kernels
===================

This page documents the Python entry points to MPTorch's core matrix-product
routine (:doc:`index`)—from high-level value objects and differentiable
functions down to the explicit low-level kernel wrappers—along with
``torch.compile`` / ``torch.export`` behavior and performance notes. See
:doc:`arithmetic`, :doc:`block`, and :doc:`convolutions` for the mathematical
equations behind each operation.

Saying which arithmetic
-----------------------

Four frozen, hashable dataclasses describe dot-product arithmetic. Construct
them once and reuse them so MPTorch can cache the resolved kernel calls:

:class:`~mptorch.quant.SplitMac` ``(mul, acc, *, rounding=RNE, accumulate_algorithm=NAIVE, carrier=None, block_size=None, outer=None, carrier_rounding=RNE, overflow=SATURATE)``
   Rounds each product to ``mul`` and each partial sum to ``acc``. Both
   arguments are required; pass ``acc=None`` explicitly to leave sums unrounded
   in the carrier. Each slot accepts a single format or a
   :class:`~mptorch.quant.Palette`. ``mul`` and ``acc`` may mix ``BinaryK`` and
   ``SuperFP`` (one format per slot), or both hold ``FixedPoint`` formats for
   exact-sum fixed-point GEMMs (:doc:`arithmetic`, "Fixed-point macs").

:class:`~mptorch.quant.FusedMac` ``(fma, *, rounding=RNE, accumulate_algorithm=NAIVE, carrier=None, block_size=None, outer=None, carrier_rounding=RNE, overflow=SATURATE, tensor_core=False)``
   Rounds each fused multiply-add to ``fma`` (a format, a palette, or ``None``
   for unrounded carrier FMAs). ``fma`` is required. Set ``tensor_core=True``
   with ``fma=None`` to opt into hardware FP8 Tensor Core GEMMs on CUDA
   ``sm_89+`` (with ``OFP8_E4M3``/``OFP8_E5M2`` ``Quant`` or tensor/row
   ``ScaledQuant`` operands).

:class:`~mptorch.quant.Palette` ``(formats)``
   Up to eight formats of a single family selected per output element via
   ``prec_idx``. Plain Python lists/tuples work anywhere a ``Palette`` does;
   the class validates shared fields up front.

:class:`~mptorch.quant.BlockMac` ``(a, b=None, acc=None, *, fused=False, rounding=RNE, accumulate_algorithm=NAIVE, carrier=None, block_size=None, outer=None, tensor_scale_epilogue=False, tensor_core=False)``
   Multiplies two block-format operands. ``a`` and ``b`` (defaulting to ``a``)
   each accept a :class:`~mptorch.BlockFormat` or
   :class:`~mptorch.quant.BlockQuant`. ``acc`` is a ``BinaryK`` format or
   ``None``; products always use carrier multiplication (:doc:`block`). Set
   ``tensor_core=True`` with ``acc=None`` to opt into hardware MXFP8 Tensor
   Core GEMMs on CUDA ``sm_89+``.

Shared keyword arguments across the macs:

- ``rounding``: a single :class:`~mptorch.RoundMode` shared by every rounding
  in the mac.
- ``carrier``: ``None`` (use operands' carrier), ``torch.float32``, or
  ``torch.float64``.
- ``accumulate_algorithm``: ``NAIVE`` (default), ``KAHAN``, ``BLOCK``, or
  ``TREE`` (single format per slot only; see :doc:`arithmetic`).
- ``block_size`` and ``outer``: block length and outer-sum format for ``BLOCK``
  and ``TREE`` (``outer`` must match the accumulate format's family, or
  ``None`` for the carrier).
- ``carrier_rounding``: ``RoundMode.RNE`` (default) or ``RoundMode.RO`` to
  eliminate double rounding (not supported on ``BlockMac`` or fixed-point
  macs).
- ``overflow``: ``Overflow.SATURATE`` (default) or ``Overflow.WRAP`` for
  fixed-point macs (which require ``NAIVE``, single formats, and
  ``carrier_rounding=RoundMode.RNE``).
- ``tensor_core``: ``False`` (default) or ``True`` on ``FusedMac(None)`` and
  ``BlockMac(..., acc=None)`` to opt into hardware FP8/MXFP8 Tensor Core MMA on
  CUDA ``sm_89+`` (hardware accumulation order rather than sequential FP32
  FMA; requires Triton and raises on unsupported devices).

qmatmul, qmm and qbmm
---------------------

:func:`~mptorch.quant.qmatmul` is a differentiable drop-in replacement for
``torch.matmul``. Its ``formats`` argument accepts formats at increasing levels
of specificity:

- ``None``: plain ``torch.matmul`` (useful as a reference baseline);
- a bare :class:`~mptorch.BinaryK`, :class:`~mptorch.SuperFP`, or
  :class:`~mptorch.FixedPoint` format ``f``: shorthand for ``SplitMac(f, f)``;
- a :class:`~mptorch.quant.SplitMac` or :class:`~mptorch.quant.FusedMac`;
- a :class:`~mptorch.quant.BlockMac` (or bare :class:`~mptorch.BlockFormat`):
  packs both operands and runs the block product (`Block products`_);
- a :class:`~mptorch.quant.GemmFormats` (automatically converted via
  ``.matmul()``) or :class:`~mptorch.quant.QMatmulFormats`: independent
  operand/gradient quantizers and per-pass arithmetic.

``qmatmul`` supports every operand shape ``torch.matmul`` accepts—1D vectors,
2D matrices, batched matrices, and broadcast leading dimensions—and avoids
copies in two common cases:

- **Transposed contiguous views** (such as ``q @ k.mT``) set the kernel's
  transpose flag with no copy.
- **Batched × unbatched** (``[..., M, K] @ [K, N]``) folds leading dimensions
  into ``M`` as one large GEMM.

Both optimizations are bit-identical to the batched form, including under
stochastic rounding (since random streams are keyed on global output indices).

The backward pass computes the standard matrix-product gradients using each
pass's own arithmetic hook (defaulting to the forward hook) and reduces over
any broadcast dimensions:

.. math::

   \frac{\partial L}{\partial A} = G\, B^{\top}, \qquad
   \frac{\partial L}{\partial B} = A^{\top} G, \qquad
   G = \frac{\partial L}{\partial C}.

:func:`~mptorch.quant.qmm` and :func:`~mptorch.quant.qbmm` enforce the stricter
rank and non-broadcasting checks of ``torch.mm`` and ``torch.bmm``.

.. literalinclude:: ../../snippets/gemm_qmatmul.py
   :language: python
   :caption: docs/snippets/gemm_qmatmul.py

.. literalinclude:: ../../snippets/gemm_qmatmul.out
   :language: text
   :caption: output

QMatmulFormats and QMatmul
--------------------------

:class:`~mptorch.quant.QMatmulFormats` configures every quantizer and pass hook
for a matrix multiplication. Every slot is optional (``None`` means plain
PyTorch):

===================  ======================================================================
Slot                 Role
===================  ======================================================================
``a_quant``          Quantizer applied to ``a`` before the product
``b_quant``          Quantizer applied to ``b`` before the product
``agrad_quant``      Quantizer applied to :math:`G` before ``a``'s gradient GEMM
``bgrad_quant``      Quantizer applied to :math:`G` before ``b``'s gradient GEMM
``fwd_math``         Forward product hook: ``(q_a, q_b) -> q_a @ q_b``
``bwd_agrad_math``   ``a``-gradient hook: ``(q_grad, q_b) -> q_grad @ q_b^T``
``bwd_bgrad_math``   ``b``-gradient hook: ``(q_grad, q_a) -> q_a^T @ q_grad``
===================  ======================================================================

There is intentionally no ``output_quant`` slot: apply a
:class:`~mptorch.quant.Quantizer` after the call when you want to round the
result. Three optional flags—``recompute_a``, ``recompute_b``, and
``compact_saved`` (default ``True``)—control whether saved operands are kept as
quantized copies (losslessly narrowed to ``float16``/``bfloat16`` when
possible) or recomputed from the raw operands (:doc:`/layers`, "What a layer
keeps for backward").

:func:`~mptorch.quant.matmul_formats` constructs a ``QMatmulFormats`` with all
three math hooks populated from a ``SplitMac`` or ``FusedMac``; assign operand
and gradient quantizers afterward. :class:`~mptorch.quant.QMatmul` wraps a
``QMatmulFormats`` (or a ``GemmFormats``, converted via ``.matmul()``) as an
``nn.Module`` so stateful quantizers register in the parent model's
``state_dict``—for example, in an attention head:

.. literalinclude:: ../../snippets/qmatmul_module.py
   :language: python
   :caption: docs/snippets/qmatmul_module.py

.. literalinclude:: ../../snippets/qmatmul_module.out
   :language: text
   :caption: output

Palettes: a map per pass, held and reused
-----------------------------------------

Because a palette map ``prec_idx`` is indexed by output element, a
differentiable matmul needs separate maps for its three passes: ``[M, N]``
(``prec_idx``), ``[M, K]`` (``agrad_prec_idx``), and ``[K, N]``
(``bgrad_prec_idx``), passed to :func:`~mptorch.quant.matmul_formats`. If a
backward pass runs without its map, it raises an error naming the missing
argument rather than silently falling back to unquantized math.

For best performance, allocate and reuse your map tensors:

- Pass a contiguous ``int32`` tensor on the operands' device to avoid per-call
  copies or casts.
- On GPUs, bounds-checking ``prec_idx`` requires a host sync; MPTorch memoizes
  the check by tensor identity, so reusing the same tensor checks bounds only
  once.

Block products
--------------

:func:`~mptorch.quant.block_matmul` multiplies two
:class:`~mptorch.quant.BlockPacked` tensors (logically ``[..., M, K]`` and
``[..., K, N]``), each in its own block format (e.g., ``MXFP8`` activations ×
``MXFP4`` weights). An operand packed along its non-reduction dimension is
automatically read transposed—so a ``[N, K]`` weight enters ``x @ w.T`` via
:attr:`~mptorch.quant.BlockPacked.mT` with no copy.

.. literalinclude:: ../../snippets/block_gemm.py
   :language: python
   :caption: docs/snippets/block_gemm.py

.. literalinclude:: ../../snippets/block_gemm.out
   :language: text
   :caption: output

At the differentiable tier, pass a :class:`~mptorch.quant.BlockMac` (or bare
:class:`~mptorch.BlockFormat`) to ``qmatmul`` / ``QMatmul``, or build per-pass
formats with :func:`~mptorch.quant.block_matmul_formats`. Square-tiled operands
are packed once in the forward pass and reused transposed in backward.
``tensor_scale_epilogue=True`` moves tensor-scale multiplication out of the
inner loop (:doc:`block`, "Tensor scales: in the loop or after it").

Convolutions
------------

Under the hood, MPTorch registers dedicated ``custom_conv_*`` operators
(covering float, round-to-odd, fixed-point, and counted mac variants) that
accept convolution geometry in place of transpose flags. Rather than exposing
flat Python wrappers, convolutions are configured via
:func:`~mptorch.quant.conv_formats`, which populates a ``QAffineFormats`` for
``QConv1d``/``2d``/``3d`` (:doc:`/layers`, "Convolutions", and
:doc:`convolutions`).

The schema tier
---------------

Below the value objects sit non-differentiable flat functions—one per
GEMM kernel schema—for scripts that want every kernel argument spelled out
explicitly:

- ``binaryK_matmul``, ``superfp_matmul``, and their ``_fma`` twins;
- ``_mixed`` (palette) variants of those four;
- cross-family split macs: ``binaryK_superfp_matmul`` and
  ``superfp_binaryK_matmul``;
- fixed-point macs: ``fixedpoint_matmul`` and ``fixedpoint_matmul_fma``.

.. literalinclude:: ../../snippets/gemm_raw_ops.py
   :language: python
   :caption: docs/snippets/gemm_raw_ops.py

.. literalinclude:: ../../snippets/gemm_raw_ops.out
   :language: text
   :caption: output

Naming conventions for the float functions:

- ``mul_*`` and ``acc_*`` specify split formats (``acc_*`` widths/sign default
  to ``mul_*``, except ``acc_bias`` uses P3109's default and ``acc_prng_bits``
  defaults to 0; ``accumulate_quant=False`` leaves sums in the carrier). In
  cross-family functions, ``acc_*`` widths are required and
  ``accumulate_quant`` is omitted.
- ``fma_*`` specifies the fused format (``fma_quant=False`` leaves FMAs in the
  carrier).
- ``trans_a`` / ``trans_b`` transpose the trailing two dimensions with no copy.
- ``rounding_mode`` applies to the whole call; ``saturation_mode`` and
  ``subnormals_mode`` (unprefixed) apply to the multiply/fused format, while
  ``acc_*`` and ``outer_*`` configure the accumulate and outer formats.
- ``_mixed`` functions take ``prec_idx`` as the third positional argument and
  accept sequences of widths/biases for palette entries.
- The non-palette float functions also accept ``accumulate_algorithm``,
  ``block_size``, ``outer_*``, ``carrier``, and ``carrier_rounding`` (dispatching
  to the ``*_accumulated``, ``*_odd``, or ``*_accumulated_odd`` kernel twins as
  needed).

The fixed-point functions take ``mul_wl``/``mul_fl`` and
``acc_wl``/``acc_fl`` (or ``fma_wl``/``fma_fl``) with ``*_is_signed``,
``*_symmetric``, ``*_prng_bits``, ``rounding_mode``, ``overflow``, and
``carrier``, returning ``float64`` for wide accumulators (:doc:`arithmetic`,
"Fixed-point macs").

For repeated calls with the same format, prefer ``qmatmul`` or the factories,
which cache format resolution instead of recomputing defaults on every call.

torch.compile and torch.export
------------------------------

Every MPTorch operator provides a ``Meta`` (fake) kernel that runs CPU
validation and allocates the exact output shape, dtype, and layout without
computing values or touching RNG state. As a result, the ``meta`` device,
``FakeTensorMode``, :func:`torch.export.export`, and :func:`torch.compile` all
work out of the box.

Symbolic shapes (batch sizes, matrix extents, channel counts) stay dynamic in
compiled graphs and exported programs—except for two integer-argument extents
that specialize to their traced values: convolution spatial output sizes and
the length of a block format's packed axis.

.. literalinclude:: ../../snippets/compile_export.py
   :language: python
   :caption: docs/snippets/compile_export.py

.. literalinclude:: ../../snippets/compile_export.out
   :language: text
   :caption: output

Practical notes when compiling or exporting:

- **Single-graph compilation:** Flat ops and quantized layers compile cleanly
  with ``fullgraph=True``. All MPTorch operator results match eager execution
  bit for bit (surrounding PyTorch reductions like bias gradients may differ in
  the last bits under Inductor, just like plain ``nn.Linear``).
- **TorchInductor quantizer lowerings:** On CUDA with Triton enabled,
  MPTorch lazily registers custom TorchInductor lowerings
  (``mptorch/quant/ops/_inductor.py``) for deterministic ``binary32``
  elementwise quantizers (``binaryK_quant[_]``, ``ocp_quant[_]``,
  ``superfp_quant[_]``, and ``fixedpoint_quant[_]``), allowing Inductor to fuse
  quantizers directly into adjacent Triton pointwise kernels (e.g. activations,
  residuals, and norms) with bit-identical results via non-contracting PTX
  rounding instructions. Disable with ``MPTORCH_INDUCTOR_LOWERING=0`` or
  ``MPTORCH_TRITON=0``. Simulated GEMM and block operators remain opaque custom
  ops around which Inductor fuses surrounding PyTorch ops.
- **Exported layers are inference-only:** ``torch.export.export`` inlines each
  layer's autograd function, leaving raw forward GEMM operators; run exported
  programs under ``torch.no_grad()``.
- **Recomputed stochastic operands:** Under ``torch.compile``, layers with
  stochastic operand quantizers save the quantized copy rather than replaying
  RNG state in backward, preserving identical values.
- **Warnings and errors during tracing:** ``FormatRangeWarning`` fires once at
  trace time. Format ``ValueError`` exceptions also raise during tracing (under
  ``fullgraph=True`` inside autograd functions, Dynamo wraps the message in its
  own exception). You can safely filter Dynamo's notice about tracing through
  ``functools.lru_cache`` on the pure format checks (as shown in the snippet).
- **Stochastic rounding order:** Operators are tagged
  ``nondeterministic_seeded`` so Inductor never deduplicates distinct random
  draws. However, Inductor may still reorder or dead-code-eliminate independent
  random ops; set ``torch._inductor.config.fallback_random = True`` if you need
  bit-identical draws with eager execution.
- **Runtime-only value checks:** Three checks inspect tensor values or memory
  addresses and therefore run at execution time rather than trace time:
  ``prec_idx`` bounds, CUDA 16-byte alignment for in-place quantizers, and MPS
  unsupported-op refusals.

Performance notes
-----------------

- **Keep format objects alive:** ``SplitMac``, ``FusedMac``, ``BlockMac``, and
  format objects are cached by value inside ``qmatmul``. Reusing a ``QMatmul``
  module or ``QMatmulFormats`` avoids all Python-side dispatch overhead.
- **Prefer batched launches:** A single batched GEMM launches one kernel across
  the batch—1.9–2.6× faster than looping over 2D calls for attention shapes on
  an RTX 4060 (``dev/benchmarks/timing/benchmark_qmatmul.py``).
- **Stochastic rounding cost:** Per-element Philox RNG streams make stochastic
  GEMMs slower than deterministic modes.
- **``binary64`` cost:** On an RTX 4060, ``float64`` GEMMs run ~2.5× slower
  on average (1.7–5.3× depending on policy). On CPU, directed modes are within
  ~12%, stochastic modes are 1.4–1.7× slower (two random words per draw), and
  ``binary32`` ``BinaryK`` ``RNE`` is 11–14× faster due to SIMD vector tiles.
- **Block products & convolutions:** Block decode adds ~1.07–1.30× overhead on
  fused macs (and runs 0.40–0.55× *faster* than dense split macs because it
  skips multiply-format casts). Implicit-GEMM convolutions add only a few
  percent of address-calculation overhead.
- **GPU GEMM fast paths:** Normal-range fast paths accelerate ``BinaryK``
  deterministic modes across CUDA and MPS (**1.39–3.61×** on CUDA;
  **2.27–2.61×** on Apple GPU split ``RU``/``RD``/``RZ``/``RO`` with out-of-line
  cold slow paths). On CUDA, dedicated 2D register-blocked ``binary32`` kernels
  (``8×8`` / ``4×4`` per thread) accelerate carrier-accumulated SGEMMs,
  ``BinaryK`` (``RNE``, directed, and ``SR``), ``SuperFP``, ``FixedPoint``
  (with hardware-directed ``RU``/``RD``/``RZ`` magic-add casts), block-format
  GEMMs, implicit-GEMM ``QConvNd``, and ``M == 1`` GEMVs in strict sequential
  ``k`` order. ``BinaryK`` ``RNE`` uses a 3-op in-range Veltkamp fast path
  (**+10%**), and ``NAIVE`` stochastic GEMMs amortize Philox state across each
  16-step slab (**1.07–1.21×**). On Apple GPUs, dense deterministic ``NAIVE``
  GEMMs use 2D register blocking (``4×2`` / ``2×2`` outputs per thread,
  **1.07–1.44×**), and ``SuperFP`` ``RNE`` runs a subnormal-safe word-compare
  fast path (**1.25–1.34×**). On CUDA with Triton installed, optional Triton
  kernels further accelerate FlashAttention-2/3, softmax/norms, Hadamard
  rotations, opt-in low-VRAM load-quantize GEMMs (``MPTORCH_TRITON_FUSE_GEMM=1``),
  and opt-in ``sm_89+`` FP8/MXFP8 Tensor Core GEMMs (``tensor_core=True``).
- **Simulator expectations:** MPTorch kernels prioritize exactness and
  flexibility over peak throughput and are orders of magnitude slower than
  cuBLAS. Linear layers fold leading batch dimensions into one GEMM, which is
  the fastest shape for the kernels.

CPU SIMD vector tiles
~~~~~~~~~~~~~~~~~~~~~

On x86-64 (AVX-512 / AVX2) and arm64 (NEON), MPTorch accelerates ``binary32``
``BinaryK`` GEMMs, convolutions, and elementwise quantizers—as well as
``FixedPoint`` ``RNE`` quantizers—using SIMD vector code that matches the
scalar loop bit for bit:

- **``RNE`` vector tiles:** Used for single-format (and palette) ``SplitMac`` /
  ``FusedMac`` in ``binary32`` with ``NAIVE`` accumulation, signed formats with
  ``SUBNORMALS``, no ``SAT_PROPAGATE``, precision :math:`2 \le P \le 23`, and
  range well inside ``binary32`` (at most 7 exponent bits). Runs **6–10×**
  faster on 1 AVX-512 thread (**8–14×** on 16 threads; 3.4 → 0.41 ns/step on a
  Ryzen 9 7940HS) and **~4×** faster on an Apple M3 Pro (NEON, 0.65 ns/step).
  Round-to-odd vector tiles (``carrier_rounding=RoundMode.RO``) run at
  1.04–1.2× (AVX-512), 1.1–1.25× (AVX2), or 1.3–1.4× (NEON) of the default
  tile time.
- **Other deterministic modes (``RNA``, ``RU``, ``RD``, ``RZ``, ``RO``):**
  Branchless vector tiles with a 16-element strip normal-or-zero fast path
  accelerate single-format ``BinaryK`` macs with :math:`2 \le P \le 23`
  (default or odd carrier), delivering a further **2.5–4.9×** speedup on
  directed-mode GEMMs (e.g., fused ``BinaryK(16, 11)`` ``RU`` at :math:`256^3`
  drops from 14.8 → 3.1 ms on AVX-512 and 16.8 → 3.9 ms on AVX2; **5.4–13.3×**
  over scalar on Apple M3 Pro NEON).
- **Elementwise ``binaryK_quantize`` and ``fixedpoint_quantize``:**
  ``binaryK_quantize`` is vectorized in every deterministic mode for ``float32``
  tensors (including Clang/NEON strip staging for **1.65–1.90×** faster
  ``RNA``/``RU``/``RZ``/``RO`` on Apple Silicon), and ``fixedpoint_quantize``
  (plus ``ScaledQuant`` and fused pointwise ops) is vectorized under ``RNE``
  while preserving exact NaN payloads (**8.3–28.4×** on 1 AVX-512 thread,
  **9.1×** on 1 Apple M3 Pro NEON thread). SIMD quantizer loops use a tuned
  parallel grain of 8,192 elements (versus 2,048 for scalar/SR loops) to avoid
  thread-pool wake-up overhead on small tensors.
- **Small outputs and override:** Tiles with very few outputs (<4 under ``RNE``
  or <8 under other modes; 4 / 40 on arm64) skip vectorization to avoid lane
  waste. Stochastic rounding, ``SuperFP``, and non-``NAIVE`` algorithms use the
  scalar loop. Set ``MPTORCH_CPU_SIMD=0`` before importing ``mptorch`` to
  disable CPU SIMD entirely.
