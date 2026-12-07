Layers
======

MPTorch's layer modules combine **signal quantization** (rounding inputs,
weights, biases, and gradients) with **custom in-kernel arithmetic** (rounding
products and partial sums inside matrix products and convolutions). Each layer
subclasses its ``torch.nn`` counterpart—``QLinear`` subclasses ``nn.Linear``,
``QConv2d`` subclasses ``nn.Conv2d``, and so on—and runs a custom
``torch.autograd.Function`` so models train seamlessly with standard PyTorch
optimizers, schedulers, and losses.

What a quantized layer computes
-------------------------------

For a standard linear layer :math:`y = xW^{\top} + b` with incoming gradient
:math:`G = \partial L / \partial y`, the three backward gradients are:

.. math::

   \frac{\partial L}{\partial x} = G\,W, \qquad
   \frac{\partial L}{\partial W} = G^{\top} x, \qquad
   \frac{\partial L}{\partial b} = \sum_{\text{batch}} G .

:class:`~mptorch.quant.QLinear` computes these same four quantities with an
optional quantizer before each signal and an optional custom arithmetic hook
for each matrix product:

.. math::

   \begin{aligned}
   y &= \big[\, Q_{\text{in}}(x)\; Q_{\text{w}}(W)^{\top} \,\big]_{\text{fwd}} + Q_{\text{b}}(b) \\[4pt]
   \frac{\partial L}{\partial x} &= \big[\, Q_{\text{igrad}}(G)\; Q_{\text{w}}(W) \,\big]_{\text{igrad}} \\[4pt]
   \frac{\partial L}{\partial W} &= \big[\, Q_{\text{wgrad}}(G)^{\top}\; Q_{\text{in}}(x) \,\big]_{\text{wgrad}} \\[4pt]
   \frac{\partial L}{\partial b} &= \sum_{\text{batch}} Q_{\text{bgrad}}(G)
   \end{aligned}

Two details are worth highlighting:

- **Consistent forward/backward operands:** Backward uses the quantized weight
  :math:`Q_{\text{w}}(W)` and input :math:`Q_{\text{in}}(x)`—either saved from
  forward or recomputed bit-identically in backward (`What a layer keeps for
  backward`_).
- **Separate gradient paths:** The incoming gradient :math:`G` is quantized
  independently for ``igrad``, ``wgrad``, and ``bgrad``, since input and weight
  gradients often need different formats.

QAffineFormats
--------------

:class:`~mptorch.quant.QAffineFormats` configures a ``QLinear`` or ``QConv*d``
layer. All nine callable slots default to ``None`` (standard PyTorch behavior):

====================  ==============================================================
Slot                  Role
====================  ==============================================================
``input_quant``       :math:`Q_{\text{in}}`, applied to the layer input
``weight_quant``      :math:`Q_{\text{w}}`, applied to the weight
``bias_quant``        :math:`Q_{\text{b}}`, applied to the bias
``igrad_quant``       :math:`Q_{\text{igrad}}`, applied to :math:`G` on the input-gradient path
``wgrad_quant``       :math:`Q_{\text{wgrad}}`, applied to :math:`G` on the weight-gradient path
``bgrad_quant``       :math:`Q_{\text{bgrad}}`, applied to :math:`G` on the bias-gradient path
``fwd_math``          Forward product hook (default ``F.linear`` / ``F.conv*d``)
``bwd_igrad_math``    Input-gradient hook (default PyTorch matmul / ``conv*d_input``)
``bwd_wgrad_math``    Weight-gradient hook (default PyTorch matmul / ``conv*d_weight``)
====================  ==============================================================

Each quantizer slot accepts any callable ``Tensor -> Tensor``—a
:class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`,
:class:`~mptorch.quant.Quantizer`, or custom QAT observer. Because
``QAffineFormats`` is an ``nn.Module``, stateful module quantizers are
automatically registered in the parent model's ``state_dict``. Three additional
flags—``recompute_input``, ``recompute_weight``, and ``compact_saved``—control
backward memory usage (`What a layer keeps for backward`_).

Always pass ``formats=`` as a keyword argument to ``Q*`` modules (for example,
``QLinear(128, 64, formats=f)``); passing a format object positionally raises a
``TypeError`` rather than silently landing in ``bias`` or another PyTorch
parameter.

**``GemmFormats`` vs. ``QAffineFormats``:** :class:`~mptorch.quant.GemmFormats`
is the frozen, reusable specification used in recipes (:doc:`instrument`), while
``QAffineFormats`` is the per-layer ``nn.Module`` container holding resolved
hooks and stateful quantizers. You can pass a ``GemmFormats`` directly to
``QLinear``, ``QConv*d`` (or their ``from_float`` helpers), ``QMatmul``, or
``QAttentionFormats``—each materializes a fresh layer container automatically
via ``.affine()``, ``.conv()``, or ``.matmul()``.

The snippet below quantizes all forward signals to ``Binary8p4`` and all
gradients to ``Binary8p3``, then verifies all four outputs bit for bit against
manual calculations:

.. literalinclude:: ../snippets/layers_qlinear.py
   :language: python
   :caption: docs/snippets/layers_qlinear.py

.. literalinclude:: ../snippets/layers_qlinear.out
   :language: text
   :caption: output

Custom arithmetic in the matrix products
----------------------------------------

When the ``*_math`` hooks are ``None``, all three matrix products run in
standard PyTorch precision regardless of how narrowly the operands were
quantized. To simulate custom arithmetic *inside* the dot products, use a
factory function to populate the three hooks with MPTorch's GEMM kernels
(:doc:`kernels/index`):

- :func:`~mptorch.quant.binaryK_gemm_formats` /
  :func:`~mptorch.quant.superfp_gemm_formats`: ``SplitMac`` (separate ``mul_*``
  and ``acc_*`` formats; ``accumulate_quant=False`` leaves sums in the
  carrier).
- :func:`~mptorch.quant.binaryK_gemm_formats_fma` /
  :func:`~mptorch.quant.superfp_gemm_formats_fma`: ``FusedMac`` (single
  ``fma_*`` format per step).
- :func:`~mptorch.quant.binaryK_superfp_gemm_formats` /
  :func:`~mptorch.quant.superfp_binaryK_gemm_formats`: cross-family
  ``SplitMac`` pairing ``BinaryK`` and ``SuperFP``.
- :func:`~mptorch.quant.fixedpoint_gemm_formats` /
  :func:`~mptorch.quant.fixedpoint_gemm_formats_fma`: exact-sum fixed-point
  ``SplitMac`` and ``FusedMac`` (:doc:`kernels/arithmetic`, "Fixed-point macs"),
  supporting ``rounding_mode``, ``overflow`` (saturate or wrap), ``carrier``,
  and ``output_quant`` (required when a wide accumulator exceeds the layer
  dtype).

The float factories also accept ``rounding_mode``,
``accumulate_algorithm`` (plus ``block_size`` and ``outer_*``), ``carrier``,
and ``carrier_rounding`` (:doc:`kernels/arithmetic`).

Each factory returns a ``QAffineFormats`` with *only* the three math hooks set,
resolving formats once at creation time and handling transposes and leading
batch dimensions automatically. Assign your operand and gradient quantizers
afterward so operand and in-kernel precision remain orthogonal.

On CUDA when ``triton`` is installed (disable all Triton paths with
``MPTORCH_TRITON=0``; select a single portable tile config without sweeping via
``MPTORCH_TRITON_FAST_AUTOTUNE=1``), setting ``MPTORCH_TRITON_FUSE_GEMM=1``
fuses deterministic ``Quant`` operand casts (``RNE`` and directed modes)
directly into Triton carrier GEMM tile loads on ``FusedMac(None)`` passes in
``QLinear`` and ``QMatmul`` whenever the quantized operand does not need to be
saved materialized (inference / ``torch.no_grad()``, frozen weights, or
recomputed operands), preserving exact bit-for-bit equality while eliminating
intermediate operand buffers (~3× lower extra peak VRAM). By default this
remains off so ``FusedMac(None)`` uses the faster C++ carrier SGEMM kernel. For
hardware FP8/MXFP8 Tensor Core acceleration on CUDA ``sm_89+`` (which uses
hardware MMA accumulation order rather than sequential FP32 FMA), pass
``tensor_core=True`` explicitly to ``FusedMac(None, tensor_core=True)`` (with
``OFP8_E4M3``/``OFP8_E5M2`` ``Quant`` or per-tensor/per-row ``ScaledQuant``
slots) or ``BlockMac(MXFP8_E4M3, acc=None, tensor_core=True)``.

.. literalinclude:: ../snippets/layers_gemm_formats.py
   :language: python
   :caption: docs/snippets/layers_gemm_formats.py

.. literalinclude:: ../snippets/layers_gemm_formats.out
   :language: text
   :caption: output

In the final lines above, the ``SuperFP`` format keeps a full mantissa only in
its top two binades (128 to 512) and uses powers of two below 128; because this
layer's values are much smaller than 128, its cosine similarity drops sharply.

Convolutions
------------

:class:`~mptorch.quant.QConv1d`, :class:`~mptorch.quant.QConv2d`, and
:class:`~mptorch.quant.QConv3d` accept the exact same ``QAffineFormats``
container, applying signal quantizers identically. Their math hooks also
receive convolution geometry as keyword arguments (``stride``, ``padding``,
``dilation``, ``groups``, ``nd``, plus ``input_size`` for ``bwd_igrad_math``
and ``weight_size`` for ``bwd_wgrad_math``). With math hooks unset, standard
PyTorch convolutions run on the quantized operands.

.. literalinclude:: ../snippets/layers_conv.py
   :language: python
   :caption: docs/snippets/layers_conv.py

.. literalinclude:: ../snippets/layers_conv.out
   :language: text
   :caption: output

Custom arithmetic in the convolutions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~mptorch.quant.conv_formats` is the convolution counterpart to
:func:`~mptorch.quant.matmul_formats`. Pass any mac (``SplitMac``,
``FusedMac``, or a single format shorthand for ``SplitMac(fmt, fmt)``) to
populate all three hooks with MPTorch's implicit-GEMM convolution kernels
(:doc:`kernels/convolutions`).

Every pass matches the equivalent ``F.unfold`` GEMM bit for bit while
allocating only its output tensor (saving e.g. the 9× unfold buffer of a 3×3
convolution). All formats, rounding modes, accumulate algorithms, strides,
dilations, ``groups``, and ``"same"`` padding work. For palette macs, supply
one map per pass—``prec_idx`` (forward), ``igrad_prec_idx``, and
``wgrad_prec_idx``—shaped like each pass's spatially flattened output (e.g.,
``[Cout, 1]`` for one format per output channel).

.. literalinclude:: ../snippets/layers_conv_gemm.py
   :language: python
   :caption: docs/snippets/layers_conv_gemm.py

.. literalinclude:: ../snippets/layers_conv_gemm.out
   :language: text
   :caption: output

Block formats
-------------

:func:`~mptorch.quant.block_gemm_formats` configures a ``QLinear`` whose three
matrix products run on MPTorch's block GEMM kernel (:doc:`kernels/block`). Each
pass packs its operands along that pass's reduction dimension :math:`K`, using
separate formats for input, weight, and output gradient (defaulting to the
input's format). Pass ``tensor_scale_epilogue=True`` to match NVIDIA's NVFP4
kernel epilogue scaling (:doc:`kernels/block`, "Tensor scales: in the loop or
after it").

Choose between two weight-packing recipes:

- **1D weight blocks (default):** Leave ``weight_quant`` unset. Forward packs
  the float weight along input features, while ``igrad`` packs it along output
  features—matching standard OCP MX training recipes.
- **Square 2D weight tiles (packed once):** Define a square tile format such as
  ``w16 = dataclasses.replace(NVFP4, block_rows=16)`` and assign
  ``weight_quant = BlockQuant(w16, axis=1).pack``. Forward packs the weight
  once, and ``igrad`` reads that exact packing transposed—keeping forward and
  backward weights identical (including under Four Over Six rules).

  The packing is cached on the parameter's identity, version counter, device,
  and dtype, so it refreshes automatically after each optimizer step or
  ``.to()``/``.half()`` call. Give each layer its own ``BlockQuant`` instance,
  as each caches one weight. Note that passing a 1D or non-square packed weight
  to ``weight_quant`` works for inference but raises during ``igrad``.

.. literalinclude:: ../snippets/block_layers.py
   :language: python
   :caption: docs/snippets/block_layers.py

.. literalinclude:: ../snippets/block_layers.out
   :language: text
   :caption: output

Because training still keeps the full-precision weight parameter beside the
packed copy (0.504 bytes/elem for 16×16 NVFP4 or 1.03 bytes/elem for MXFP8 vs.
4 bytes for ``float32``), cached packing trades a small extra buffer for speed
and forward/backward consistency. To drop the float weight and reclaim memory,
freeze the layer as shown next.

Freezing a layer to its codes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For inference—or for training adapter/surrounding layers around frozen base
weights—:meth:`~mptorch.quant.QLinear.freeze_packed_` replaces a layer's float
weight with its packed ``uint8`` buffers in place. The helper
:func:`~mptorch.quant.freeze_packed_` freezes every block-format ``QLinear`` in
a model and returns the count of frozen layers.

A frozen layer becomes a :class:`~mptorch.quant.QPackedLinear` (still a
``QLinear`` subclass):

- ``layer.weight`` becomes ``None`` (and ``reset_parameters`` raises);
- ``weight_codes`` and ``weight_scales`` are stored as ``uint8`` buffers that
  follow ``.to()`` and remain ``uint8`` under ``.half()``;
- forward outputs match the unfrozen layer bit for bit (freezing uses the
  configured ``weight_quant`` packing if set, or packs in the factory's weight
  format otherwise).

On a 4096 × 4096 weight matrix, storage drops from 64 MiB (``float32``) to
**8.06 MiB** (16×16 NVFP4), **9.00 MiB** (1×16 NVFP4), or **16.5 MiB** (MXFP8).

.. literalinclude:: ../snippets/block_freeze.py
   :language: python
   :caption: docs/snippets/block_freeze.py

.. literalinclude:: ../snippets/block_freeze.out
   :language: text
   :caption: output

Important operational details for frozen layers:

- **Gradients:** Square-tiled frozen weights still compute ``igrad`` so
  upstream layers can train (1D frozen weights raise in ``igrad`` because no
  float weight remains to repack along the other axis). Frozen layers produce
  no weight gradient; biases remain normal float parameters.
- **Reclaiming memory:** Freeze *before* creating an optimizer or parameter
  copies so the float weight has no remaining references. Large models can be
  frozen on CPU and moved to GPU afterward (call ``torch.cuda.empty_cache()``
  to return freed CUDA pages to the driver).
- **Stochastic rounding:** Freezing captures one stochastic draw; subsequent
  forward passes reuse those frozen codes.
- **Checkpoints:** ``state_dict`` stores ``weight_codes``, ``weight_scales``,
  bias, and ``_extra_state`` metadata (format, shape, tensor scale, dtype,
  carrier). To load a frozen checkpoint, construct the model with the same
  formats, call ``freeze_packed_(model, pack=False)`` (creating empty buffers),
  and call ``load_state_dict`` (build on ``meta`` and pass ``assign=True`` to
  avoid ever allocating float weights). Format/shape mismatches and float vs.
  frozen mismatches raise clear errors.
- **Unfreezing:** :meth:`~mptorch.quant.QPackedLinear.unfreeze_packed_`
  restores a ``QLinear`` whose weight is initialized from the *decoded
  quantized codes* (not the original pre-freeze float weight).

Activations between layers
--------------------------

A layer's ``input_quant`` applies a straight-through estimator implicitly,
passing gradients from ``bwd_igrad_math`` directly to the input. To quantize a
tensor *outside* a layer—such as final logits or residual block outputs—insert
a :class:`~mptorch.quant.Quantizer` module, which lets you configure separate
forward and backward formats (as shown at the end of the convolution snippet
above; see :doc:`quantizers`).

What a layer keeps for backward
-------------------------------

To compute ``wgrad`` and ``igrad``, backward needs :math:`Q_{\text{in}}(x)` and
:math:`Q_{\text{w}}(W)` again. For each operand, a layer can either:

1. **Save the quantized copy** from the forward pass, or
2. **Keep the raw operand and recompute quantization** in backward—trading one
   elementwise pass for zero extra saved memory.

Control this with ``recompute_input`` / ``recompute_weight`` on
:class:`~mptorch.quant.QAffineFormats` (or ``recompute_a`` / ``recompute_b`` on
:class:`~mptorch.quant.QMatmulFormats`). ``True`` recomputes, ``False`` keeps
the copy, and ``None`` uses the layer's default:

====================  ======================  ======================
Layer                 Input (``a``)           Weight (``b``)
====================  ======================  ======================
``QConv1d/2d/3d``     Recomputed              Recomputed
``QLinear``           Copy kept               Recomputed
``QMatmul``           Copy kept               Copy kept
====================  ======================  ======================

Gradients are **bit-identical** either way: under stochastic rounding, MPTorch
snapshots the RNG state before forward quantization and replays it identically
in backward without disturbing downstream RNG streams.

**Why the defaults differ:** Recomputing saves memory only when the raw operand
already stays alive in autograd. Weights always stay alive as parameters.
Inputs stay alive after ops that save their *output* (``ReLU``, ``sigmoid``,
``tanh``, ``softmax``, or raw data batches), whereas ops that save their
*input* (``GELU``, ``SiLU``, ``ReLU6``, ``LayerNorm``, ``BatchNorm``, max
pooling) or save nothing (residual addition) do not keep the layer's input
alive—so recomputing after them adds work without saving memory. Accordingly,
convolutions (typically after ReLU/data) default to recomputing inputs, while
``QLinear`` (typically after LayerNorm/GELU/SiLU) keeps the copy. Override
freely: e.g., set ``recompute_input=True`` in a ReLU MLP,
``recompute_input=False`` for a convolution after GELU, or ``recompute_a=True``
for attention's ``softmax @ V``.

**Four cases where a quantized copy is always kept:**

- **Custom/stateful quantizers under ``None``:** Only known stateless
  quantizers (out-of-place ``Quant``, ``ScaledQuant``, fake-quant ``BlockQuant``,
  and ``Quantizer`` wrapping them) auto-recompute so stateful QAT observers are
  never updated twice. Setting the flag to ``True`` explicitly forces
  recomputation on any callable (promising it is stateless).
- **Non-tensor outputs:** Packed weights (``BlockQuant.pack``) are already
  compact and cached.
- **Stochastic quantizers under ``torch.compile``:** Replaying RNG state cannot
  be traced, so compiled graphs save the quantized copy instead.
- **Explicit ``False``:** Also protects against user code modifying the raw
  input in place between forward and backward (which raises an autograd version
  error when kept raw).

**Compact saved copies (``compact_saved``):** When a ``float32`` quantized
operand *is* saved rather than recomputed—such as ``QLinear`` inputs by
default—MPTorch can store that saved tensor in a lossless 16-bit dtype
(``float16`` or ``bfloat16``) and widen it back to ``float32`` in backward.
Controlled by ``compact_saved`` on :class:`~mptorch.quant.QAffineFormats`,
:class:`~mptorch.quant.QMatmulFormats`, and :class:`~mptorch.quant.GemmFormats`
(default ``True``):

- **Lossless and bit-identical:** Compaction activates only for known stateless
  out-of-place :class:`~mptorch.quant.Quant` slots (including ones wrapped in
  ``Quantizer``, rotation, or event counting) whose target format fits
  completely inside ``float16`` or ``bfloat16`` with zero storage findings
  (such as ``BinaryK(8, 4)``, ``E4M3``, ``E5M2``, ``OFP8_E4M3``, or
  ``FixedPoint(8, 4)``; not ``BinaryK(16, 11)``, whose smallest value
  :math:`2^{-25}` is below ``float16``'s). Narrowing and widening therefore
  preserve every gradient word but a NaN's while halving saved activation
  memory: a NaN keeps its place, but PyTorch's conversion to ``float16`` drops
  its payload, and to ``bfloat16`` its sign as well, which the CPU's arithmetic
  then carries into the gradient's NaNs (CUDA's arithmetic makes every NaN its
  canonical one anyway).
- **When it does not apply:** ``ScaledQuant``, ``BlockQuant``, non-``float32``
  tensors, formats that do not fit losslessly in ``float16`` or ``bfloat16``,
  and custom callables keep their original dtype. Pass ``compact_saved=False``
  to disable compaction and save full ``float32`` tensors.

.. note::

   **Measured recomputation cost (RTX 4060):** Within 1% of step time when
   using MPTorch GEMM kernels, and up to 4.5% with PyTorch GEMMs. Peak overhead
   was 13% for 4096-wide linear weights at 256 tokens with PyTorch GEMMs—which
   also delivered the largest memory savings (148 MiB down to 20 MiB across
   three layers).

.. literalinclude:: ../snippets/layers_recompute.py
   :language: python
   :caption: docs/snippets/layers_recompute.py

.. literalinclude:: ../snippets/layers_recompute.out
   :language: text
   :caption: output

float64 models and the carrier
------------------------------

Every quantized layer runs in the carrier implied by its tensor dtype
(``binary32`` for ``float32``/``float16``/``bfloat16``; ``binary64`` for
``float64``) unless its quantizers or factories specify ``carrier=``. Calling
``model.double()`` moves an entire model into ``binary64``—unlocking formats up
to 53 precision bits and 10 exponent bits (or exact references)—and
``model.float()`` moves it back.

To keep ``float32`` (or half-precision) parameters and activations while
computing intermediates in ``binary64``, pass ``carrier=torch.float64`` to both
the factory (including ``conv_formats`` and ``block_gemm_formats``) and each
``Quant``. Outputs remain constrained by what the layer's storage dtype can
represent (:doc:`concepts`, "What a narrower tensor can store"). Conversely, a
``float64`` model cannot narrow its carrier—convert the model to ``float32``
instead to get ``binary32`` GPU speed.

.. literalinclude:: ../snippets/layers_float64.py
   :language: python
   :caption: docs/snippets/layers_float64.py

.. literalinclude:: ../snippets/layers_float64.out
   :language: text
   :caption: output

Activations, embeddings, norms and attention
--------------------------------------------

In addition to ``QLinear``, ``QConv*d``, and ``QMatmul``, MPTorch provides
drop-in ``nn.Module`` subclasses for activations, embeddings, softmax,
normalization, and multi-head attention. Each adds a ``formats`` argument
(leaving ``formats=None`` falls back to standard PyTorch execution, including
``inplace=True`` on activations; when formats are set, activations compute out
of place):

.. list-table:: Drop-in quantized modules
   :header-rows: 1
   :widths: 34 22 26 18

   * - MPTorch module(s)
     - PyTorch base
     - Formats object
     - Arithmetic guide
   * - :class:`~mptorch.quant.QGELU`, :class:`~mptorch.quant.QSiLU`,
       :class:`~mptorch.quant.QSigmoid`, :class:`~mptorch.quant.QTanh`,
       :class:`~mptorch.quant.QHardswish`, :class:`~mptorch.quant.QHardsigmoid`,
       :class:`~mptorch.quant.QReLU`
     - ``nn.GELU``, ``nn.SiLU``, ...
     - :class:`~mptorch.quant.ActivationFormats`
     - :doc:`kernels/pointwise`
   * - :class:`~mptorch.quant.QPWLActivation`
     - Custom ``nn.Module``
     - :class:`~mptorch.quant.PWLTable`
     - :doc:`kernels/pointwise`
   * - :class:`~mptorch.quant.QEmbedding`
     - ``nn.Embedding``
     - :class:`~mptorch.quant.PointwiseFormats`
     - :doc:`kernels/pointwise`
   * - :class:`~mptorch.quant.QSoftmax`
     - ``nn.Softmax``
     - :class:`~mptorch.quant.SoftmaxFormats`
     - :doc:`kernels/reductions`
   * - :class:`~mptorch.quant.QLayerNorm`, :class:`~mptorch.quant.QRMSNorm`,
       :class:`~mptorch.quant.QGroupNorm`, ``QBatchNorm1d``/``2d``/``3d``
     - ``nn.LayerNorm``, ``nn.RMSNorm``, ...
     - :class:`~mptorch.quant.NormFormats`
     - :doc:`kernels/reductions`
   * - :class:`~mptorch.quant.QMultiheadAttention`
     - ``nn.MultiheadAttention``
     - :class:`~mptorch.quant.QAttentionFormats`
     - :doc:`kernels/attention`

:class:`~mptorch.quant.QAttentionFormats` bundles a ``QAffineFormats`` for the
input projections, a ``QAffineFormats`` for the output projection, and an
:class:`~mptorch.quant.AttentionFormats` for the core attention (computed via
:func:`~mptorch.quant.qattention`).

Putting a model together
------------------------

Building a custom mixed-precision model involves five straightforward steps:

1. **Choose the carrier:** Stay in ``float32`` for narrow formats, move to
   ``float64`` for wide formats or exact references, or pass
   ``carrier=torch.float64`` to compute in ``binary64`` while keeping narrower
   tensor storage.
2. **Assign signal quantizers:** Set ``input_quant``, ``weight_quant``,
   ``bias_quant``, and the three gradient slots using ``Quant``,
   ``ScaledQuant``, ``BlockQuant``, or ``Quantizer``.
3. **Choose in-kernel arithmetic:** Populate ``*_math`` hooks with a
   ``*_gemm_formats`` factory, ``conv_formats``, or ``block_gemm_formats``—or
   leave them ``None`` to use PyTorch GEMMs.
4. **Share or specialize containers:** Reuse one ``QAffineFormats`` across
   identical layers, or give sensitive layers (such as the first or last layer)
   their own configuration.
5. **Quantize between layers:** Insert :class:`~mptorch.quant.Quantizer`
   modules or drop-in activation/norm/attention modules wherever non-affine
   rounding is needed.

See :doc:`tutorial` for a step-by-step FP8 training walkthrough applying these
decisions to MNIST.

A model that already exists
---------------------------

You do not need to manually replace layers in an existing PyTorch or Hugging
Face model. Define a :class:`~mptorch.quant.Recipe` instead:
:func:`~mptorch.quant.convert` swaps standard modules for MPTorch equivalents,
:func:`~mptorch.quant.simulate` intercepts both modules and functional calls
without modifying the model, and :func:`~mptorch.quant.profile` counts MACs and
numeric events—all covered in :doc:`instrument`.
