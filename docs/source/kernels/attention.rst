Attention
=========

Scaled dot-product attention composes two matrix multiplications, a score
scaling step, and a softmax. :func:`~mptorch.quant.qattention` builds the full
attention operation out of MPTorch's core GEMM routine (:doc:`index`),
pointwise scaling (:doc:`pointwise`), and quantized softmax
(:doc:`reductions`).

``qattention`` matches ``F.scaled_dot_product_attention``'s signature and is
configured by an :class:`~mptorch.quant.AttentionFormats`. See :doc:`/layers`
for :class:`~mptorch.quant.QMultiheadAttention` and :doc:`/instrument` for
instrumenting both SDPA and eager attention blocks in existing models.

The steps
---------

Given queries :math:`q`, keys :math:`k`, and values :math:`v`,
``qattention(q, k, v, formats)`` evaluates four sequential stages:

.. math::

   s = q\,k^\top, \qquad s' = s \cdot \sigma + m, \qquad
   p = \operatorname{softmax}(s'), \qquad o = p\,v,

where :math:`\sigma` is the scale (:math:`1 / \sqrt{E}` by default for head
dimension :math:`E`) and :math:`m` is the attention mask. Each field of
:class:`~mptorch.quant.AttentionFormats` governs one stage:

- ``qk`` (:class:`~mptorch.quant.GemmFormats`): computes :math:`q\,k^\top`.
  ``input_quant`` rounds :math:`q`, ``weight_quant`` rounds :math:`k`,
  ``fwd_mac`` controls the dot products, and ``output_quant`` rounds :math:`s`.
- ``scores`` (:class:`~mptorch.quant.PointwiseFormats`): rounds the scaled
  scores :math:`s \cdot \sigma` in the carrier (supporting
  ``carrier_rounding=RoundMode.RO``).
- ``softmax`` (:class:`~mptorch.quant.SoftmaxFormats`): rounds each step of the
  softmax (:doc:`reductions`).
- ``pv`` (:class:`~mptorch.quant.GemmFormats`): computes :math:`p\,v`.
  ``input_quant`` rounds the attention probabilities (matching FP8 attention
  recipes), ``weight_quant`` rounds :math:`v`, and ``output_quant`` rounds the
  attention output.

Any omitted stage uses standard PyTorch arithmetic, and leaving all stages
``None`` dispatches directly to ``F.scaled_dot_product_attention``. Each stage
stores its intermediate result in the operands' dtype (matching eager
attention).

:meth:`AttentionFormats.uniform <mptorch.quant.AttentionFormats.uniform>` is a
convenient constructor that assigns ``GemmFormats.uniform(mac, quant)`` to both
products and ``SoftmaxFormats.uniform(mac, quant)`` to softmax (for a
``BlockMac``, both products use block GEMMs while softmax stays in PyTorch).

.. literalinclude:: ../../snippets/attention_qattention.py
   :language: python
   :caption: docs/snippets/attention_qattention.py

.. literalinclude:: ../../snippets/attention_qattention.out
   :language: text
   :caption: output

Where the steps differ from PyTorch's kernels
---------------------------------------------

``qattention`` follows the exact step order of Hugging Face ``transformers``'
``eager_attention_forward`` rather than PyTorch's fused SDPA kernels, so an
SDPA model and its eager counterpart agree bit for bit under the same recipe:

- **Scale placement:** Multiplies scores *after* the product,
  :math:`(q\,k^\top) \cdot \sigma`. (By contrast, PyTorch's math SDPA scales
  both :math:`q` and :math:`k` by :math:`\sqrt{\sigma}` beforehand, and
  ``nn.MultiheadAttention(need_weights=True)`` scales :math:`q` by
  :math:`\sigma`.)
- **Half-precision softmax:** For ``float16`` and ``bfloat16`` inputs, softmax
  computes in ``float32`` and casts back to the input dtype (matching Llama's
  eager attention).
- **Masks:** Boolean masks (``True`` attends) and causal masks (``is_causal``,
  top-left lower triangle) convert to ``0`` and ``-inf`` in the scores' dtype;
  float masks are added directly in that dtype.
- **Fully masked queries:** A query row with no unmasked keys produces zero
  probabilities, zero output, and zero gradients (matching PyTorch's SDPA
  kernels, whereas ``nn.MultiheadAttention(need_weights=True)`` produces NaN).
  Scores are sanitized both before and after softmax so ``-inf`` rows cannot
  inject NaNs into ``q`` or ``k`` gradients.
- **Dropout:** Applied via PyTorch after softmax and before ``pv.input_quant``
  whenever ``dropout_p > 0``.

Grouped-query attention
-----------------------

When ``enable_gqa=True``, keys and values have fewer heads :math:`H_{kv}` than
queries :math:`H` (with :math:`H_{kv}` dividing :math:`H`), and query head
:math:`h` attends to key/value head :math:`\lfloor h / (H / H_{kv}) \rfloor`.
MPTorch repeats key and value heads across groups via ``repeat_interleave``
(identical to ``transformers``' ``repeat_kv``), summing gradients across copies
in backward. Models passing ``enable_gqa=True``, models calling ``repeat_kv``
explicitly, and eager models all produce bit-identical results.

The gradients
-------------

Backward passes compose each stage's own backward: ``qk`` and ``pv`` use their
configured ``igrad_mac`` / ``wgrad_mac`` and gradient quantizers; ``softmax``
uses its closed-form or PyTorch backward (:doc:`reductions`); and scaling and
masking use PyTorch autograd. Stochastic rounding draws occur in the exact
order of an eager attention implementation.

What attention costs
--------------------

Timing causal attention on ``[batch, heads, L, 64]`` against PyTorch's math
SDPA kernel (``SplitMac(BinaryK(8, 4), BinaryK(14, 8))``, ``Binary8p4``
operands/probabilities/softmax, ``RNE``; RTX 4060 laptop GPU and Ryzen 9 7940HS
at 4.7 GHz, ``dev/benchmarks/timing/attention_ops.py``, 2026-11-24):

=================  ======  ===============  ===============
batch × heads × L  CUDA    1 CPU thread     16 CPU threads
=================  ======  ===============  ===============
8 × 8 × 256        7.7×    —                —
4 × 8 × 256        —       7.5×             4.6×
2 × 8 × 1024       —       9.0×             5.3×
4 × 16 × 1024      8.0×    —                —
1 × 16 × 4096      7.5×    —                —
=================  ======  ===============  ===============

Forward and backward together cost 8.6–10× on CUDA, with the two GEMMs taking
about 75% of the runtime and softmax taking 25%. Stochastic rounding costs ~3×
``RNE`` on CUDA (and more on CPU, where vector tiles cover deterministic modes
only).

Flash attention
---------------

Passing ``flash=FlashFormats(block_q, block_kv, ...)`` inside
:class:`~mptorch.quant.AttentionFormats` switches
:func:`~mptorch.quant.qattention` to **FlashAttention-2's online-softmax tile
order** (Algorithms 1 and 2 of `arXiv:2307.08691
<https://arxiv.org/abs/2307.08691>`__).

Instead of materializing the full :math:`L \times L` score matrix before
dividing by :math:`\ell = \sum_j \exp(s_j - m)`, Flash processes keys in tiles
of ``block_kv`` and maintains running per-query statistics :math:`m` (max),
:math:`\ell` (normalizer), and :math:`O` (unnormalized output). For each tile
of scores :math:`S`:

.. math::

   m' = \max(m, \max_j S_j), \qquad
   \tilde P = \exp(S - m'), \qquad
   \alpha = \exp(m - m'),

.. math::

   \ell \leftarrow \alpha\ell + \sum_j \tilde P_j, \qquad
   O \leftarrow \alpha O + \tilde P V.

At the end of the loop, the output divides once (:math:`o = O / \ell`) and
saves the log-sum-exp :math:`L = m + \log \ell` for backward.

Tile-by-tile rounding slots
~~~~~~~~~~~~~~~~~~~~~~~~~~~

All standard ``AttentionFormats`` fields retain their roles per tile, while
:class:`~mptorch.quant.FlashFormats` adds three slots (``rescale``,
``combine``, ``lse``) for Flash-specific steps:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Step
     - Rounded by
   * - Query and key tiles
     - ``qk.input_quant``, ``qk.weight_quant``
   * - :math:`S = q_i k_j^\top`
     - ``qk`` mac, then ``qk.output_quant``
   * - :math:`S \cdot \sigma`
     - ``scores``
   * - Mask and running max
     - Mask added in carrier; maximum is exact
   * - :math:`\tilde P`
     - ``softmax.sub``, ``softmax.exp``
   * - Tile row sums
     - ``softmax.acc``
   * - Rescale factor :math:`\alpha`
     - ``flash.rescale``
   * - Updates to :math:`\ell` and :math:`O`
     - ``flash.combine`` (each computed in carrier and rounded once)
   * - :math:`\tilde P V`
     - ``pv.input_quant`` on :math:`\tilde P`, ``pv.weight_quant`` on :math:`v` tile, ``pv`` mac
   * - Final :math:`O / \ell`
     - ``softmax.div``, then ``pv.output_quant`` once
   * - Saved :math:`L`
     - ``flash.lse``

Tiling, batching, backward, and restrictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Per-tile quantization & carrier:** Operand quantizers run per tile (``q``
  per query tile; ``k`` and ``v`` per key tile), so a
  :class:`~mptorch.quant.ScaledQuant` scales each tile by its own maximum—just
  like FlashAttention-3's per-block FP8 scaling. Elementwise ``Quant`` and MX
  blocks along the head dimension give identical results either way. Internal
  steps compute in ``FlashFormats.carrier`` (``binary32`` by default for
  ``float32``/``float16``/``bfloat16``) and store outputs in the input dtype.
- **Causal tile skipping:** With ``is_causal=True``, key tiles strictly above
  the diagonal are skipped cleanly (bit-identical to masking them, and static
  in shape so ``torch.compile`` builds one graph). Explicit ``attn_mask``
  tensors evaluate all tiles.
- **Optional Triton CUDA FlashAttention-2/3 kernel:** On CUDA when ``triton``
  is installed (disable with ``MPTORCH_TRITON=0``), eligible
  carrier-accumulation ``FlashFormats`` recipes (``float32``/``float16``/``bfloat16``,
  ``head_dim in {16, 32, 64, 128}``, no custom softmax MAC or event counting)
  dispatch automatically to a single-kernel Triton FlashAttention forward and
  backward registered via ``torch.library.triton_op`` for O(1)
  ``torch.compile`` time and O(L) activation memory. The Triton kernel supports
  broadcastable boolean and additive float ``attn_mask`` (forward and backward),
  all deterministic ``binary32`` ``Quant`` slots (``RNE`` and directed modes),
  inline SRAM per-tile / per-row ``ScaledQuant`` (FlashAttention-3 style dynamic
  scaling), inline ``SoftmaxFormats`` / ``scores`` / ``FlashFormats`` pointwise
  slots, and opt-in ``sm_89+`` hardware FP8 Tensor Core ``Q@K^T`` and ``P@V``
  (``tensor_core=True``). Its words are its own: it takes recipes whose
  softmax sums are the carrier's, which it adds with ``tl.sum`` where the tile
  loop adds with ``torch.sum``, and it folds each tile's ``P@V`` into the
  rescaled accumulator. Set ``MPTORCH_TRITON=0`` for the tile loop's words.
- **Automatic batched-tile fast path:** When both GEMMs and softmax sums use
  MPTorch macs (use ``FusedMac(None)`` for carrier-precision GEMMs) and every
  quantizer slot is a deterministic elementwise :class:`~mptorch.quant.Quant`,
  each key tile processes all reachable query rows in a single batched launch—
  matching one-tile-at-a-time results bit for bit. Forward and backward decide
  independently. PyTorch/cuBLAS products, stochastic rounding,
  ``ScaledQuant``, block formats, and custom callables run one query tile at a
  time.
- **FlashAttention-2 backward:** Computes :math:`D = \sum (dO \odot O)` (under
  ``softmax.bwd_mul`` and ``softmax.bwd_acc``), then loops over tiles
  recomputing :math:`P = \exp(S - L)` (unrounded) and accumulating ``dV``,
  ``dP``, ``dS`` (under ``softmax.bwd_sub`` and ``softmax.bwd_out``), ``dQ``,
  and ``dK`` using ``flash.combine`` for tile additions. If score computation
  or scaling is stochastic, forward saves each tile's scores instead of
  recomputing them so backward sees the exact forward values.
- **Rotations:** ``qk.rotation`` rotates ``q`` and ``k`` along the head
  dimension once before the tile loop (rotating gradients back once);
  ``pv.rotation`` rotates along keys inside each tile.
- **Unsupported combinations:** Flash raises for ``dropout_p > 0``, masks with
  ``requires_grad=True``, :meth:`~mptorch.quant.Recipe.attention_parts`, and
  ``QMultiheadAttention(..., need_weights=True)``.

Accuracy and performance
~~~~~~~~~~~~~~~~~~~~~~~~

On pretrained GPT-2 small (WikiText-2 test, first 32,768 tokens; ``fp8+attention``
recipe from ``examples/instrument/gpt2_perplexity.py``: FP8 projections except
``lm_head``, E4M3 attention operands/probabilities, ``Binary14p8`` softmax; RTX
4060, 2026-11-26):

===========================  ==========  ===========  ===================
Attention path               Perplexity  Tokens/s     One tile at a time
===========================  ==========  ===========  ===================
Standard path                28.59       2,965        —
Flash (128 × 128 tiles)      28.19       3,376        2,755
Flash (64 × 64 tiles)        28.25       3,081        1,495
===========================  ==========  ===========  ===================

Unquantized Flash matches ``float32``'s 26.76 perplexity. Under E4M3
probabilities, Flash likely improves perplexity because it quantizes
unnormalized :math:`\tilde P` (peak ``1.0`` per row) rather than normalized
probabilities (typically near :math:`1/1024`, below E4M3's smallest normal
:math:`2^{-6}`).

.. note::

   **Memory & speed profile** (causal ``[1, 8, L, 64]``, E4M3 operands,
   128×128 tiles; ``dev/benchmarks/timing/flash_attention.py``):

   - **CUDA memory:** At :math:`L = 4096`, Flash uses **42 MiB** forward
     (**91 MiB** forward+backward) vs. **1,592 MiB** (**2,080 MiB**) for the
     standard path. Batched tiles use ~1.6× the single-tile peak (still under
     10% of the standard path).
   - **CUDA speed:** Single-tile Flash launches ~20 kernels per tile pair (5–8×
     slower than standard). Batched tiles (with ``FusedMac(None)``) run
     1.7–4.4× faster than single-tile and overtake the standard path from
     :math:`L = 1024` onward (**0.44×** forward and **0.57×** forward+backward
     at :math:`L = 4096`) by skipping causal tiles.
   - **CUDA graphs vs. Inductor:** ``torch.compile(fn, fullgraph=True,
     backend="cudagraphs")`` cuts host launch overhead by another 1.09–1.17×
     while staying bit-identical (including fresh stochastic draws per call).
     Inductor can introduce ~1-ulp differences in elementwise ops and grows in
     compile time with sequence length.
   - **CPU speed:** Flash is **1.2–2.6×** faster on 16 threads (**1.7–3.8×**
     on 1 thread) due to cache-sized tiles and causal skipping; batching adds
     another 1.05–1.85× on 16 threads.

.. literalinclude:: ../../snippets/attention_flash.py
   :language: python
   :caption: docs/snippets/attention_flash.py

.. literalinclude:: ../../snippets/attention_flash.out
   :language: text
   :caption: output
