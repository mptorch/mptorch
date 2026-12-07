Instrumenting a model
=====================

When working with an existing model—such as a ``torchvision`` CNN or a Hugging
Face transformer—you do not need to rewrite its modules to run in custom
precision. Instead, describe the target precision once in a **recipe**, then
apply it with three complementary tools:

- :func:`~mptorch.quant.convert` / :func:`~mptorch.quant.convert_` swaps
  supported ``torch.nn`` modules to MPTorch's ``Q*`` subclasses in place (or on
  a copy). Parameters, hooks, optimizers, and ``state_dict`` keys remain
  unchanged, with zero interception overhead.
- :func:`~mptorch.quant.simulate` intercepts calls at runtime via a
  ``TorchFunctionMode`` without altering the model. It reaches operations that
  conversion cannot—such as standalone ``torch.matmul``, ``F.linear``,
  ``F.scaled_dot_product_attention``, residual additions, and Hugging Face's
  ``Conv1D``.
- :func:`~mptorch.quant.profile` runs one pass (real or shape-only fake
  tensors) to count MACs, elementwise ops, and optional cost-weighted totals by
  format, with optional backward estimates and numeric event tracking.

Wherever both apply, ``convert`` and ``simulate`` execute the exact same
autograd functions and produce **bit-identical** outputs, gradients, and
stochastic draws.

Recipes
-------

A :class:`~mptorch.quant.Recipe` assigns formats to operation **kinds**, and
``recipe.override(where, ...)`` specializes those formats for subsets of
modules matched by a name glob (``"encoder.*"``), a module type, or a predicate
function. Rules evaluate in order—the last matching rule wins—and setting a
kind to ``None`` leaves matching modules in standard PyTorch.

- **GEMM kinds (``linear``, ``conv``, ``matmul``; shorthand ``gemm``):** Take a
  :class:`~mptorch.quant.GemmFormats`, which holds operand/gradient quantizers,
  an optional ``output_quant``, an optional ``rotation``
  (:class:`~mptorch.quant.Hadamard`), per-pass macs (``fwd_mac``,
  ``igrad_mac``, ``wgrad_mac``; ``None`` uses PyTorch), and backward-memory
  flags (``recompute_input``, ``recompute_weight``, and ``compact_saved``,
  defaulting to ``True``). Use ``GemmFormats.uniform(mac, quant)`` to populate
  all slots at once. As a frozen specification, a ``GemmFormats`` can be
  converted to a per-layer container with ``.affine()``, ``.conv()``, or
  ``.matmul()``, or passed directly to ``QLinear``, ``QConv*d``, ``QMatmul``,
  and ``qmatmul`` (which materialize a fresh container automatically).
- **Opt-in non-GEMM kinds:** Left completely untouched (and unreported) unless
  explicitly named in the recipe:

  - ``activation``: :class:`~mptorch.quant.ActivationFormats` (supports
    :class:`~mptorch.quant.PWLTable` via ``table=``);
  - ``embedding`` and ``elementwise``: :class:`~mptorch.quant.PointwiseFormats`;
  - ``softmax``: :class:`~mptorch.quant.SoftmaxFormats`;
  - ``norm``: :class:`~mptorch.quant.NormFormats`;
  - ``reduction``: :class:`~mptorch.quant.ReductionFormats`;
  - ``attention``: :class:`~mptorch.quant.AttentionFormats`.

- **Built-in presets (``mptorch.quant.presets``):**

  - ``presets.uniform(fmt, acc=..., rounding=..., kinds=...)``: one format
    across the selected kinds (defaults to ``("linear", "conv")``).
  - ``presets.fp8(fwd=E4M3, bwd=E5M2, acc=None)``: current per-tensor scaled
    FP8 training on ``linear`` and ``conv``.
  - ``presets.mx(fwd=MXFP8_E4M3, bwd=MXFP8_E5M2, acc=None, rotation=...)``:
    OCP MX block GEMMs on ``linear`` layers (pass ``rotation=Hadamard(128)`` to
    rotate operands before packing; see :doc:`kernels/block`).

Call ``recipe.plan(model)`` for a dry-run preview of what conversion will do.
The table below summarizes what each kind reaches under ``convert`` versus
``simulate``:

.. list-table:: Coverage by operation kind
   :header-rows: 1
   :widths: 15 36 49

   * - Kind
     - ``convert`` converts
     - ``simulate`` also intercepts
   * - ``linear``
     - ``nn.Linear``; ``nn.MultiheadAttention`` projections
     - ``F.linear``, plus ``torch.addmm`` / ``torch.matmul`` whose right
       operand is a model ``Parameter`` (e.g., GPT-2's ``Conv1D``)
   * - ``conv``
     - ``nn.Conv1d`` / ``2d`` / ``3d``
     - ``F.conv1d`` / ``2d`` / ``3d``
   * - ``matmul``
     - Custom registered classes
     - Activation × activation matrix products, indexed by site (``matmul#0``, ...)
   * - ``activation``
     - ``nn.GELU``, ``nn.SiLU``, ``nn.Sigmoid``, ``nn.Tanh``,
       ``nn.Hardswish``, ``nn.Hardsigmoid``, ``nn.ReLU``
     - ``F.gelu``, ``F.silu``, ``F.hardswish``, ``F.hardsigmoid``,
       ``F.relu``, ``torch.sigmoid``, ``torch.tanh``
   * - ``embedding``
     - ``nn.Embedding``
     - ``F.embedding``
   * - ``elementwise``
     - *(none)*
     - ``+``, ``-``, ``*``, ``/``, ``sqrt``, ``rsqrt``, ``exp``, scalar ``pow``
   * - ``softmax``
     - ``nn.Softmax``
     - ``F.softmax``, ``torch.softmax``, ``Tensor.softmax``
   * - ``norm``
     - ``nn.LayerNorm``, ``nn.RMSNorm``, ``nn.GroupNorm``,
       ``nn.BatchNorm1d`` / ``2d`` / ``3d``; registered custom norms
     - ``F.layer_norm``, ``F.rms_norm``, ``F.group_norm``, ``F.batch_norm``
   * - ``reduction``
     - *(none)*
     - ``torch.sum``, ``torch.mean``
   * - ``attention``
     - ``nn.MultiheadAttention`` core
     - ``F.scaled_dot_product_attention``

Converting a model
------------------

:func:`~mptorch.quant.convert` returns a converted copy of the model;
:func:`~mptorch.quant.convert_` modifies the model in place. Each matched
module switches its Python class to its MPTorch twin (``nn.Linear`` →
``QLinear``, ``nn.Conv2d`` → ``QConv2d``, ``nn.Softmax`` → ``QSoftmax``,
``nn.MultiheadAttention`` → ``QMultiheadAttention``, and so on). Non-GEMM
modules are converted only when the recipe names their kind.

Because the module object itself is preserved:

- Existing parameters, buffers, hooks, and ``state_dict`` keys stay intact, so
  optimizers created before conversion keep working.
- Checkpoints stay standard float ``state_dict`` files—reapply the recipe to
  recreate the layer formats on reload.
- Exact classes match by default; subclasses (such as parametrized modules) are
  skipped and listed in the report, or rejected if ``strict=True``.
- Use :func:`~mptorch.quant.unconvert_` to restore original PyTorch classes,
  and :func:`~mptorch.quant.register` to register custom module classes.

.. literalinclude:: ../snippets/instrument_convert.py
   :language: python
   :caption: docs/snippets/instrument_convert.py

.. literalinclude:: ../snippets/instrument_convert.out
   :language: text
   :caption: output

Because conversion only touches modules, functional calls in model code (such
as ``torch.matmul`` inside an eager attention block) remain plain PyTorch. Use
``simulate`` to reach them.

Simulating a model
------------------

:func:`~mptorch.quant.simulate` runs an unmodified model under a recipe's
arithmetic by returning a :class:`~mptorch.quant.Simulation` context manager
(``with simulate(recipe, model) as sim:``).
Intercepted calls run through the same autograd functions as converted layers,
producing bit-identical outputs and gradients.

Matrix products are classified automatically:

- **``linear`` and ``conv``:** ``F.linear``, ``F.conv*d``, and
  ``torch.addmm``/``torch.matmul`` multiplying a model ``Parameter`` resolve
  under the module that owns that weight—so ``F.linear(x, self.qkv.weight)``
  receives ``qkv``'s formats even when ``qkv`` is not called directly.
- **``matmul``:** Products of two activations (including views of weights like
  ``W.T``) resolve under the innermost running module at sequential **sites**:
  ``"matmul#0"``, ``"matmul#1"``, etc. Target a specific site with
  ``recipe.override(where, site="matmul#1", matmul=...)``.

Call ``sim.report()`` to inspect every intercepted call, which formats ran it,
and why any call stayed in PyTorch (e.g., assigned ``None``, or unsupported
calls like ``einsum`` or ``F.scaled_dot_product_attention`` without an
``attention`` kind). Passing ``strict=True`` raises on uncovered calls inside
modules matched by the recipe. Layers already converted by ``convert`` keep
their converted behavior.

To use ``torch.compile`` with ``simulate``, compile ``sim.wrap()``, which
enters the simulation inside the compiled graph (note that compiled calls are
not logged to ``sim.report()``; run once eagerly to inspect the report).

.. literalinclude:: ../snippets/instrument_simulate.py
   :language: python
   :caption: docs/snippets/instrument_simulate.py

.. literalinclude:: ../snippets/instrument_simulate.out
   :language: text
   :caption: output

Activations, embeddings and a model's own arithmetic
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Naming ``activation``, ``embedding``, or ``elementwise`` in a recipe enables
interception for those operations (with zero overhead when omitted):

- **``activation``:** Intercepts ``F.gelu``, ``F.silu``, ``F.hardswish``,
  ``F.hardsigmoid``, ``F.relu``, ``torch.sigmoid``, and ``torch.tanh`` under
  the calling module—catching both ``nn.GELU`` and custom wrappers like Hugging
  Face's ``SiLUActivation``. Calls with ``inplace=True`` execute out of place.
- **``embedding``:** Intercepts ``F.embedding`` under the weight-owning module.
- **``elementwise``:** Intercepts ``+``, ``-``, ``*``, ``/``, ``sqrt``,
  ``rsqrt``, ``exp``, and scalar ``pow`` via :doc:`kernels/pointwise`. Because
  this reaches residual sums, RoPE multiplications, and attention masks alike,
  scope it carefully (e.g., ``override("*.layers.*", elementwise=...)``)—for
  instance, quantizing an additive ``-1e9`` mask to 8 bits turns it into
  :math:`-\infty`. Integer tensor arithmetic and in-place ops (``x += y``) are
  left untouched (in-place float ops are noted in the report).

.. literalinclude:: ../snippets/instrument_activations.py
   :language: python
   :caption: docs/snippets/instrument_activations.py

.. literalinclude:: ../snippets/instrument_activations.out
   :language: text
   :caption: output

Softmax, norms and sums
~~~~~~~~~~~~~~~~~~~~~~~

Naming ``softmax``, ``norm``, or ``reduction`` reaches both modules (via
``convert``) and functional calls (via ``simulate``):

- **``softmax``:** ``nn.Softmax`` under conversion, plus ``F.softmax``,
  ``torch.softmax``, and ``Tensor.softmax`` under simulation.
- **``norm``:** ``nn.LayerNorm``, ``nn.RMSNorm``, ``nn.GroupNorm``, and
  ``nn.BatchNorm1d``/``2d``/``3d`` under conversion, plus their ``F.*_norm``
  functions under simulation.
- **``reduction`` (``simulate`` only):** Floating-point ``torch.sum`` and
  ``torch.mean`` via :func:`~mptorch.quant.qsum` and
  :func:`~mptorch.quant.qmean` (integer sums such as mask counts are skipped).

**Custom norms written in Python:** Modules like Hugging Face's
``LlamaRMSNorm`` implement normalization from raw elementwise ops rather than
calling ``F.rms_norm``. Register the class once with
``register(cls, kind="norm", forward=...)`` so both ``convert`` and
``simulate`` replace its forward pass with ``qrmsnorm`` as a single unit
(passing through the module's internal calls cleanly). Without registration,
its steps fall back to individual ``reduction`` and ``elementwise`` ops.

.. literalinclude:: ../snippets/instrument_norms.py
   :language: python
   :caption: docs/snippets/instrument_norms.py

.. literalinclude:: ../snippets/instrument_norms.out
   :language: text
   :caption: output

Attention
~~~~~~~~~

- **``attention`` kind:** Configures ``nn.MultiheadAttention``'s core (under
  both ``convert`` and ``simulate``) and ``F.scaled_dot_product_attention``
  (under ``simulate``) via :func:`~mptorch.quant.qattention`. Without it, both
  are flagged as uncovered.
- **``linear`` kind:** Configures ``nn.MultiheadAttention``'s input projections
  and ``out_proj`` (which converts alongside its parent).
- **Unified SDPA and eager recipes:** Eager attention calls two separate
  ``torch.matmul`` ops and a ``softmax``. Use
  ``recipe.attention_parts(where, attn_formats)`` to assign the same
  :class:`~mptorch.quant.AttentionFormats` to *both* SDPA (via ``attention``)
  and eager attention (mapping ``qk`` to ``matmul#0``, ``softmax`` to
  ``softmax``, and ``pv`` to ``matmul#1``). SDPA and eager implementations then
  produce bit-identical outputs and gradients.

.. literalinclude:: ../snippets/instrument_attention.py
   :language: python
   :caption: docs/snippets/instrument_attention.py

.. literalinclude:: ../snippets/instrument_attention.out
   :language: text
   :caption: output

Palettes: a format per neuron
-----------------------------

Putting a :class:`~mptorch.quant.Palette` in ``GemmFormats.fwd_mac`` lets each
output neuron (``Linear``), output channel (``Conv*d``), or output column
(``matmul``) compute in its own format, with an optional per-entry
``output_quant`` tuple/``Palette`` applied after bias. Backward passes keep a
single mac each.

Because precision maps usually come from calibration or sensitivity analysis
after model creation, maps live on the model (or ``simulate`` instance) rather
than the recipe. Assign them by module name (or ``"module#matmul#n"`` for
simulated matmul sites) using :func:`~mptorch.quant.set_palette_maps_` (taking
integer index vectors or boolean masks where ``True`` selects entry 1) and read
them back with :func:`~mptorch.quant.palette_maps`:

- **Default unset behavior:** Until a map is set, every output runs entry 0's
  single-format kernel with zero allocation.
- **Device & checkpoints:** Maps move with ``.to()`` and stay out of
  ``state_dict`` (save ``palette_maps(model)`` alongside checkpoints and
  restore them after loading).
- **``torch.compile``:** Set maps before compiling; swapping a map of the same
  shape later reuses the compiled graph without recompiling.
- **Profiling:** :func:`~mptorch.quant.profile` splits each palette layer's
  forward MACs across palette entries according to its map (pass
  ``palette_maps=`` when profiling with a recipe).

Palettes are refused inside ``AttentionFormats`` and ``nn.MultiheadAttention``
projections, where no single layer holds a per-neuron map.

.. literalinclude:: ../snippets/instrument_palettes.py
   :language: python
   :caption: docs/snippets/instrument_palettes.py

.. literalinclude:: ../snippets/instrument_palettes.out
   :language: text
   :caption: output

Counting a model's arithmetic
-----------------------------

:func:`~mptorch.quant.profile` runs one forward pass and tallies every
operation by format—either on an already-converted model, or on an unmodified
model with ``recipe=...`` (matching ``simulate``). It returns a
:class:`~mptorch.quant.Profile` containing three lists:

- ``records`` (:class:`~mptorch.quant.ProfileRecord`): every GEMM and
  GEMM-backed sum (linear, conv, matmul, attention ``qk``/``pv``, projections,
  and softmax/norm/reduction sums). Each record is keyed by its mac so a
  ``cost=`` table (e.g., ``{BinaryK(8, 4): 1.0, None: 4.0}``) can price MACs by
  format (``None`` prices PyTorch arithmetic).
- ``elements`` (:class:`~mptorch.quant.ElementRecord`): element counts for
  activations, pointwise ops, embeddings, rotations, and softmax/norm steps
  (not priced by ``cost=``).
- ``uncounted`` (:class:`~mptorch.quant.UncountedRecord`): calls that could not
  be broken into MACs (such as ``einsum`` or whole-module custom forwards).

Two flags extend profiling without extra model code:

- ``backward=True`` estimates backward MACs (``igrad_mac``, ``wgrad_mac``,
  ``bwd_acc``) from forward shapes for all tensors with ``requires_grad=True``
  (automatically excluding frozen weights and non-grad inputs).
- ``run=False`` executes under ``FakeTensorMode``, computing and allocating
  nothing—allowing shape-only profiling of massive ``meta``-device models.

Counts reflect exact kernel work (including stride-class convolution ``igrad``
and repeated GQA heads), and profiling restores batch-norm running statistics
and RNG states afterward.

.. literalinclude:: ../snippets/instrument_profile.py
   :language: python
   :caption: docs/snippets/instrument_profile.py

.. literalinclude:: ../snippets/instrument_profile.out
   :language: text
   :caption: output

Counting numeric events
-----------------------

Pass ``events=True`` to :func:`~mptorch.quant.simulate` (or
:func:`~mptorch.quant.profile`) to record how every format cast behaved across
a run, accessed via :meth:`~mptorch.quant.Simulation.events` (or
``Profile.events``) as an :class:`~mptorch.quant.EventReport`.

Each cast is classified into six counters (defined precisely in
:mod:`mptorch.quant.events`):

.. list-table:: Numeric event definitions
   :header-rows: 1
   :widths: 18 82

   * - Event
     - Meaning
   * - ``casts``
     - Total number of casts (the denominator for rates)
   * - ``overflow``
     - Finite input whose magnitude exceeds the format's largest finite value
       (whether it clamps or becomes :math:`\pm\infty`)
   * - ``underflow``
     - Finite nonzero input that rounds to zero
   * - ``subnormal``
     - Nonzero result below the format's normal range (``BinaryK`` subnormals
       or ``SuperFP`` supernormals)
   * - ``inexact``
     - Non-NaN input whose rounded value differs from the input
   * - ``nan``
     - Cast producing a NaN (newly created or propagated)

How events are collected:

- **GEMM casts:** Simulated products run through counted kernel twins that
  produce bit-identical results (stochastic rounding included) while tracking
  ``mul``, ``acc`` (split sums, fused steps, or all three Kahan steps), and
  ``outer`` (``BLOCK``/``TREE``) roles directly on-device with no host sync
  until a report is formatted.
- **Quantizer slots:** Every out-of-place :class:`~mptorch.quant.Quant` slot
  recounts events from its input and output under the slot name. Operands
  recomputed during backward are counted only once.
- **Opt-in kinds:** Activations, pointwise ops, embeddings, softmax, norms, and
  attention are counted in both ``fwd`` and ``bwd`` (attention splits into
  ``qk``, ``pv``, and ``softmax``; norms record their sums under ``acc`` /
  ``bwd_acc``). While counting, fused pointwise and PWL-table ops temporarily
  run as two passes so pre-rounding values are visible, keeping outputs
  bit-identical.

.. note::

   **Build flag & exclusions:** Counted GEMM kernels require building MPTorch
   with ``MPTORCH_COUNTING=1`` (:doc:`getting_started`, "Build options").
   Without that flag—or for palette, block, cross-family, round-to-odd macs,
   and non-``Quant`` quantizers—uncounted sites are listed with reasons in
   ``EventReport.not_counted``. Event counting is eager-only, so ``sim.wrap()``
   refuses it.

The snippet below runs one MLP training step with unscaled E4M3 operands and
E5M2 gradients, then repeats it with a loss scale of 1024:

.. literalinclude:: ../snippets/instrument_events.py
   :language: python
   :caption: docs/snippets/instrument_events.py

.. literalinclude:: ../snippets/instrument_events.out
   :language: text
   :caption: output

Without loss scaling, nearly a third of E5M2 gradient casts underflow to zero
(cross-entropy divides by batch size, pushing gradients below E5M2's
:math:`2^{-16}` floor); scaling by 1024 brings them cleanly back into range.

Three models
------------

**1. Torchvision ResNet-18 (``convert``):** Converts all convolutions and
earlier layers to 8-bit arithmetic, leaves the final classifier in ``float32``,
and profiles forward and backward MAC costs:

.. literalinclude:: ../snippets/instrument_resnet.py
   :language: python
   :caption: docs/snippets/instrument_resnet.py

.. literalinclude:: ../snippets/instrument_resnet.out
   :language: text
   :caption: output

**2. Torchvision ViT-B/16 (``simulate``):** Applies ``presets.fp8()`` to linear
projections and adds the ``attention`` kind so ``nn.MultiheadAttention`` is
simulated end to end:

.. literalinclude:: ../snippets/instrument_vit.py
   :language: python
   :caption: docs/snippets/instrument_vit.py

.. literalinclude:: ../snippets/instrument_vit.out
   :language: text
   :caption: output

**3. Llama-style transformer (``simulate`` + ``register``):** Registers a
custom elementwise ``RMSNorm`` class, handles GQA SDPA (``enable_gqa=True``)
and gated MLPs, uses 8-bit GEMMs with bfloat16-precision norms/activations/math
in blocks, and keeps the classifier in ``float32``:

.. literalinclude:: ../snippets/instrument_llama.py
   :language: python
   :caption: docs/snippets/instrument_llama.py

.. literalinclude:: ../snippets/instrument_llama.out
   :language: text
   :caption: output

What is and is not covered
--------------------------

- **``convert``** handles registered module classes only; it does not intercept
  functional calls in user ``forward`` methods.
- **``simulate``** intercepts every call in the kinds table executed inside the
  target model's modules. It does not intercept calls outside the model, inside
  already-converted MPTorch layers, or inside custom modules registered with
  ``forward=``.
- **Neither** intercepts ``einsum``, ``tensordot``, ``F.conv_transpose*d``, or
  ``matmul(..., out=...)`` (all flagged in ``sim.report()``), nor direct calls
  to MPTorch's own functions (``qmatmul``, ``qattention``, etc.).
- **``profile``** counts everything ``simulate`` intercepts and lists any
  uncovered products or whole-module custom forwards in ``uncounted``.

Measured on pretrained models
-----------------------------

The scripts under ``examples/instrument/`` benchmark these recipes on
pretrained weights (measured on an RTX 4060 laptop GPU, 2026-11-24; install
Hugging Face dependencies via ``uv sync --group hf`` for GPT-2).

**Vision (``vision.py``):** Top-1 accuracy (over 1,000 ImageNet classes on
1,000 Imagenette validation images; ±1.3% standard error) and throughput
(images/s) for converted ResNet-18 and simulated ViT-B/16 across four recipes:
``float32`` baseline; ``binary8`` (``Binary8p4`` operands/products with
``Binary16p11`` sums); ``presets.fp8()``; and ``presets.mx()`` (linear layers
only—so just ResNet-18's classifier, 0.03% of its MACs; ViT-B/16's attention
uses each recipe's formats too):

==========  ===============  ===============
Recipe      ResNet-18        ViT-B/16
==========  ===============  ===============
float32     77.5%, 681/s     90.9%, 158/s
binary8     75.8%, 61/s      91.7%, 6.6/s
fp8         77.6%, 174/s     91.3%, 21.6/s
mx          79.1%, 867/s     90.7%, 18.5/s
==========  ===============  ===============

**Language (``gpt2_perplexity.py``):** Pretrained Hugging Face GPT-2 small
simulated on the first 32,768 tokens of WikiText-2 test (1,024-token windows,
stride 512), progressively quantizing: (1) ``presets.fp8()`` on all projections
except the tied ``lm_head`` (which accounts for ~1/3 of MACs); (2) adding E4M3
attention products and ``Binary14p8`` softmax; (3) adding ``Binary14p8`` block
residuals, GELU steps, and norms:

==================  ==========  ===========  ==========================
Recipe              Perplexity  Tokens/s     MACs in recipe formats
==================  ==========  ===========  ==========================
float32             26.76       20,076       0%
fp8                 27.65       3,968        59.6%
fp8 + attention     28.59       2,870        72.9%
+ block arithmetic  32.61       2,742        72.9%
==================  ==========  ===========  ==========================

Key findings from the GPT-2 study:

- Under ``attention_parts``, SDPA and ``attn_implementation="eager"`` produce
  bit-identical logits; under the final recipe, zero operations are left
  uncovered.
- Rounding block residuals, GELUs, and norms to bfloat16 precision hurts
  perplexity *more* than putting all matrix products in FP8.
- Switching attention to :class:`~mptorch.quant.FlashFormats` lowers
  ``fp8 + attention`` perplexity from **28.59** to **28.19**
  (:doc:`kernels/attention`, "Flash attention").
- On CUDA (``dev/benchmarks/timing/gpt2_simulated.py``), ``fp8 + attention``
  takes 7.4× ``float32`` time (70% spent in MPTorch GEMMs), and
  ``torch.compile(sim.wrap())`` compiles the whole model into one graph in ~30 s
  for a 1.15× speedup.
