Sums, softmax and norms
=======================

A reduction sum that rounds after every addition is simply a dot product with a
vector of ones—so MPTorch executes rounded sums on its core GEMM routine
(:doc:`index`). Softmax and normalization layers combine these rounded sums
with carrier-rounded pointwise steps (:doc:`pointwise`):

- **Reductions:** :func:`~mptorch.quant.qsum` and :func:`~mptorch.quant.qmean`
  (configured by :class:`~mptorch.quant.ReductionFormats`).
- **Softmax:** :func:`~mptorch.quant.qsoftmax` (configured by
  :class:`~mptorch.quant.SoftmaxFormats`).
- **Normalizations:** :func:`~mptorch.quant.qlayernorm`,
  :func:`~mptorch.quant.qrmsnorm`, :func:`~mptorch.quant.qgroupnorm`, and
  :func:`~mptorch.quant.qbatchnorm` (configured by
  :class:`~mptorch.quant.NormFormats`).

See :doc:`/layers` for the ``nn.Module`` wrappers and :doc:`/instrument` for
applying these formats across an existing model via recipes.

Sums on the core routine
------------------------

``qsum(x, dim, mac)`` computes :math:`\mathbf{1} \cdot x` in row-major order
over the summed dimensions using the specified ``mac``:

- Under ``FusedMac(F)``, each step computes
  :math:`s_k = F(\operatorname{fma}(1, x_k, s_{k-1})) = F(\circ(s_{k-1} + x_k))`
  (carrier addition followed by rounding to :math:`F`).
- Under ``SplitMac(M, A)``, each element :math:`x_k` first rounds to :math:`M`,
  and each running sum rounds to :math:`A`.

Because sums run on the core GEMM routine, they automatically inherit every
GEMM capability: ``KAHAN``/``BLOCK``/``TREE`` accumulation, all nine rounding
modes (with output-indexed stochastic streams), ``carrier_rounding=RoundMode.RO``,
both carriers, all three backends, and ``torch.compile`` / ``torch.export``.

:func:`~mptorch.quant.qmean` computes the sum with ``qsum``, divides once by
the element count in the carrier (avoiding premature rounding of :math:`1/n`),
and rounds the quotient with ``quant`` (a :class:`~mptorch.quant.Quant`, bare
number format, or callable).

.. literalinclude:: ../../snippets/reductions_sum.py
   :language: python
   :caption: docs/snippets/reductions_sum.py

.. literalinclude:: ../../snippets/reductions_sum.out
   :language: text
   :caption: output

Summing over adjacent dimensions reads ``x`` in place with no copy (trailing
dimensions run as ``ones[1, K] @ x[R, K].mT``, utilizing 32-row CPU SIMD tiles;
inner dimensions share one ones matrix across a batch). Non-adjacent dimensions
are permuted together first, which requires a copy.

What a sum costs
~~~~~~~~~~~~~~~~

Because each output reduction runs sequentially in one thread/lane (using 1/16
of a 16×16 GPU tile), standalone rounded sums are slower than PyTorch's
parallel ``torch.sum``. Against ``torch.sum`` over the last dimension under
``RNE`` into ``BinaryK(14, 8)`` (RTX 4060 laptop GPU, Ryzen 9 7940HS at
4.7 GHz, ``dev/benchmarks/timing/reduction_ops.py``, 2026-11-24):

=============  ======  ===============  ===============
Rows × K       CUDA    1 CPU thread     16 CPU threads
=============  ======  ===============  ===============
1024 × 512     5.9×    33×              2.7×
8192 × 256     8.7×    22×              3.4×
8192 × 4096    3.9×    35×              4.8×
65536 × 2048   3.7×    —                —
=============  ======  ===============  ===============

Stochastic rounding and ``KAHAN`` add 3–4× on CUDA (2–17× on 1 CPU thread,
outside SIMD tiles). Reducing an entire tensor to a single scalar runs as one
serial chain (~6.4 ns/step on 1 Ryzen thread under ``RNE`` into ``Binary16p11``,
or 12.6 ns with ``carrier_rounding=RoundMode.RO``). When executed via separate
C++/CUDA passes (e.g. without Triton or on CPU), softmax and norms cost 7–17×
PyTorch's fused CUDA kernels in forward (2–9× forward+backward)—typically only
a few percent of total step time in models whose matrix products are also
simulated. On CUDA when ``triton`` is installed (disable with
``MPTORCH_TRITON=0``), eligible ``binary32`` ``qsoftmax``, ``qlayernorm``,
``qrmsnorm``, and ``qgroupnorm`` calls (forward and closed-form backward)
dispatch automatically to single-kernel Triton implementations supporting
inline deterministic quantizer slots and exact-order sequential register
accumulation for ``FusedMac`` / ``SplitMac`` reductions (matching ``qsum`` bit
for bit), alongside fast parallel ``tl.sum`` when no accumulation MAC is
configured. The forward gives the words of the separate passes on the same
device; with no accumulation MAC, its sums are ``tl.sum``'s where theirs are
``torch.sum``'s, neither in a set order. The closed-form backward recomputes
the unrounded mean, variance and softmax in its own order, so its words can
differ from the separate passes' in the last place.

Softmax
-------

``qsoftmax(x, dim, formats)`` computes the numerically stabilized softmax along
``dim`` (with an exact maximum):

.. math::

   e = \exp(x - \max x), \qquad y = e \,/\, \textstyle\sum e.

:class:`~mptorch.quant.SoftmaxFormats` controls rounding at each forward and
backward stage (``None`` leaves a step in standard PyTorch; ``dtype=`` casts
``x`` first, matching ``F.softmax``):

.. list-table:: ``SoftmaxFormats`` slots
   :header-rows: 1
   :widths: 22 78

   * - Slot
     - Step rounded
   * - ``sub``
     - Shifted logits :math:`x - \max x`
   * - ``exp``
     - Exponentials :math:`e` (PyTorch's ``exp`` in the carrier; see :doc:`pointwise`)
   * - ``acc``
     - Denominator sum :math:`\sum e` (a mac run via ``qsum``)
   * - ``div``
     - Normalized probabilities :math:`e / \sum e`
   * - ``bwd_mul``, ``bwd_acc``, ``bwd_sub``, ``bwd_out``
     - Backward products, dot-product sum, difference, and output gradient (`Gradients`_)

Norms
-----

A normalization op computes :math:`\hat x = (x - \mu) / \sqrt{v + \varepsilon}`
over its reduction axes followed by an optional affine transform
:math:`\hat x\,\gamma + \beta`:

- ``qlayernorm``: normalizes over trailing dimensions.
- ``qrmsnorm``: omits mean subtraction (:math:`v` is the mean of :math:`x^2`).
- ``qgroupnorm``: normalizes over each group's channels and spatial positions,
  with per-channel affine weights.
- ``qbatchnorm``: normalizes over batch and spatial positions per channel in
  training (updating ``running_mean`` and ``running_var`` in place in their own
  dtype from the rounded mean and unbiased variance), and uses running
  statistics in eval mode.

:class:`~mptorch.quant.NormFormats` exposes a slot for every intermediate step:

.. list-table:: ``NormFormats`` slots
   :header-rows: 1
   :widths: 24 76

   * - Slot
     - Step rounded
   * - ``acc``
     - Statistics sums (mean and variance/deviation sums, as a mac)
   * - ``div``
     - Mean :math:`\mu` and variance/deviation :math:`v` after dividing by count
   * - ``sub``
     - Centered input :math:`x - \mu`
   * - ``sq``
     - Squared centered values :math:`(x - \mu)^2` (carrier product rounded once)
   * - ``rsqrt``
     - Inverse scale :math:`1/\sqrt{v + \varepsilon}` (or :math:`1/(d + \varepsilon)` for L1/L∞)
   * - ``norm``
     - Normalized activation :math:`\hat x`
   * - ``mul``, ``add``
     - Affine scale :math:`\hat x\,\gamma` and shift :math:`+ \beta`
   * - ``out``
     - Final output tensor
   * - ``bwd_acc``, ``bwd_mul``, ``bwd_out``
     - Backward reduction sums, intermediate products, and final gradients
   * - ``deviation``, ``inverse``
     - Alternative spread statistics and approximate inverse square root (`Norm variants`_)

When every intermediate slot before the final output is ``None``, the op runs
PyTorch's native function in the carrier and rounds only the result (via
``div`` for softmax or ``out`` for norms). When *all* slots are ``None``, it
dispatches directly to PyTorch.

Gradients
---------

Backward passes differentiate the *unrounded* mathematical function
(straight-through across forward roundings) using one of two paths:

- **With any backward slot set:** Computes closed-form derivatives in the
  carrier using unrounded statistics—for softmax,
  :math:`y \odot (g - \sum g \odot y)`; for layer norm (dropping
  :math:`\operatorname{mean}(\partial\hat y)` for RMS norm),

  .. math::

     \partial x = \tfrac{1}{\sigma}\Big(\partial\hat y - \operatorname{mean}(\partial\hat y)
                  - \hat x \operatorname{mean}(\partial\hat y \odot \hat x)\Big),
     \qquad \partial\hat y = g \odot \gamma.

  Sums run on ``bwd_acc``, products round via ``bwd_mul``, softmax's difference
  via ``bwd_sub``, and final input/parameter gradients via ``bwd_out``.
- **With all backward slots ``None``:** Delegates to PyTorch autograd through
  the native op (producing bit-identical gradients to PyTorch, at the cost of
  running PyTorch's forward once alongside the quantized forward). Note that
  under ``torch.compile``, PyTorch decomposes CUDA batch norm instead of
  calling cuDNN, so compiled batch-norm gradients can differ in the last bits
  even in plain PyTorch.

On MPS, PyTorch's elementwise steps flush ``binary32`` subnormals to zero,
which can cause minor differences from CPU whenever an intermediate falls in
the subnormal range (:ref:`apple-gpu`).

Norm variants
-------------

Two fields on :class:`~mptorch.quant.NormFormats` change the normalization
formula itself (useful for studying hardware-friendly norms):

**1. Alternative spread statistics (``deviation``)** — supported on layer, RMS,
and group norms (refused on batch norm, whose ``running_var`` buffer is defined
as variance). With :math:`c = x - \mu` (or :math:`c = x` for RMS norm):

- ``"std"`` *(default)*: standard deviation :math:`\sqrt{\operatorname{mean}(c^2) + \varepsilon}`.
- ``"l1"``: mean absolute deviation :math:`d = \operatorname{mean}(|c|)`,
  scaled by :math:`\sqrt{2/\pi}` to match standard deviation on Gaussian data
  (as in LoFloat's ``L1BatchNorm``):
  :math:`\hat x = c \cdot \sqrt{2/\pi} / (d + \varepsilon)`. Computed with
  ``acc`` and ``div``.
- ``"linf"``: maximum absolute deviation :math:`d = \max |c|` (exact maximum),
  giving :math:`\hat x = c / (d + \varepsilon) \in [-1, 1]`.

Under ``"l1"`` and ``"linf"``, ``rsqrt`` rounds the reciprocal scale and ``sq``
is unused.

**2. Approximate inverse square root (``inverse``)** — supported on *all* norms
(including batch norm):

- ``None`` *(default)*: carrier's exact ``rsqrt``.
- :class:`~mptorch.quant.FISR` ``(steps=1)``: fast inverse square root using
  magic-constant bit initialization (``0x5F3759DF - (i >> 1)`` in ``binary32``;
  ``0x5FE6EB50C7B537A9`` in ``binary64``) followed by ``steps`` Newton-Raphson
  iterations :math:`y \leftarrow y\,(1.5 - (v/2)\,y^2)` rounded by ``rsqrt``.
  Relative error on :math:`[1, 4)` drops from 3.4% (0 steps) to
  :math:`1.75 \times 10^{-3}` (1 step) and :math:`4.7 \times 10^{-6}` (2 steps).
- :meth:`~mptorch.quant.PWLTable.rsqrt` ``(segments)``: range-reduces
  :math:`v = m \cdot 4^k` with :math:`m \in [1, 4)` exactly via exponent bits,
  evaluates a PWL table :math:`T(m)`, and rescales exactly by :math:`2^{-k}`.
  A 32-segment minimax table achieves :math:`3.8 \times 10^{-4}` relative error.

**Variant gradients:** With no backward slots, ``inverse`` approximations pass
straight through to PyTorch's exact norm gradient, while ``deviation`` variants
differentiate through their PyTorch-op implementation (splitting ``amax`` ties
evenly). When backward slots are set, ``"l1"`` and ``"linf"`` run the closed
form with :math:`y = c\,r` and :math:`r = \kappa / (d + \varepsilon)`:

.. math::

   \frac{\partial L}{\partial c} = r\,g - \frac{r^2}{\kappa}
   \Big(\sum g\,c\Big)\,\frac{\partial d}{\partial c},

where :math:`\partial d / \partial c` is :math:`\operatorname{sign}(c)/n` for
L1 and :math:`\operatorname{sign}(c)/t` over the :math:`t` tied maxima for L∞,
followed by mean-centering for centered norms (with sums on ``bwd_acc``).

.. literalinclude:: ../../snippets/reductions_norm_variants.py
   :language: python
   :caption: docs/snippets/reductions_norm_variants.py

.. literalinclude:: ../../snippets/reductions_norm_variants.out
   :language: text
   :caption: output
