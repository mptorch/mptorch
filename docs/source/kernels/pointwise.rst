Pointwise ops and activations
=============================

Unlike matrix products and reductions, pointwise operations and activations do
not run on the core GEMM routine (:doc:`index`). Instead, each operation
computes in the active IEEE 754 carrier (``binary32`` or ``binary64``) and
rounds its result once with a quantizer.

MPTorch provides differentiable pointwise functions for the operations a model
performs outside its matrix multiplications:

- **Elementary arithmetic:** :func:`~mptorch.quant.qadd`,
  :func:`~mptorch.quant.qsub`, :func:`~mptorch.quant.qmul`,
  :func:`~mptorch.quant.qdiv`, :func:`~mptorch.quant.qsqrt`,
  :func:`~mptorch.quant.qrsqrt`, :func:`~mptorch.quant.qexp`, and
  :func:`~mptorch.quant.qpow` (with a scalar exponent). Binary ops accept two
  tensors of the same floating dtype, or a tensor and a Python number, with
  standard PyTorch broadcasting.
- **Activations:** :func:`~mptorch.quant.qgelu`, :func:`~mptorch.quant.qsilu`,
  :func:`~mptorch.quant.qsigmoid`, :func:`~mptorch.quant.qtanh`,
  :func:`~mptorch.quant.qhardswish`, :func:`~mptorch.quant.qhardsigmoid`, and
  :func:`~mptorch.quant.qrelu`.
- **Embeddings:** :func:`~mptorch.quant.qembedding`, which gathers rows and
  rounds both the gathered output and the weight gradient.

See :doc:`/layers` for the corresponding ``nn.Module`` wrappers and
:doc:`/instrument` for applying them automatically through a ``Recipe``.

Slots
-----

Each rounding point is configured by a **slot**: a :class:`~mptorch.quant.Quant`,
a bare number format (shorthand for ``Quant(fmt)`` under ``RNE``), any callable
``Tensor -> Tensor``, or ``None`` (plain PyTorch).

- **Elementary ops** take ``quant`` (forward output) and ``grad_quant``
  (gradient for each tensor operand):

  .. code-block:: python

      from mptorch import BinaryK
      from mptorch.quant import Quant, qmul

      z = qmul(x, y, Quant(BinaryK(8, 4)), Quant(BinaryK(16, 11)))

  Recipes configure ``elementwise`` and ``embedding`` kinds using
  :class:`~mptorch.quant.PointwiseFormats`, which bundles ``quant``,
  ``grad_quant``, ``carrier``, and ``carrier_rounding``.
- **Activations** take an :class:`~mptorch.quant.ActivationFormats` with three
  quantizer slots: ``inner`` (the gate of gated activations: GELU's
  :math:`\operatorname{erf}(x/\sqrt{2})` or tanh approximation, SiLU's
  :math:`\sigma(x)`, or Hardswish's hardsigmoid), ``out`` (forward result), and
  ``grad`` (backward gradient). When ``inner`` is set, the output is computed
  from the rounded gate (:math:`\tfrac{1}{2}x(1 + g)` or :math:`x g`).
  Optionally, ``table`` replaces the activation with a piecewise-linear lookup
  table (`Lookup-table activations`_).

Any step whose slot is ``None`` runs standard PyTorch arithmetic in the
tensor's dtype. When every slot is ``None``, the op is identical to PyTorch's
function in both passes.

What the carrier rounds
-----------------------

Any step with a slot runs in the active carrier: ``binary32`` for ``float32``,
``float16``, and ``bfloat16`` (narrow tensors widen first), or ``binary64`` for
``float64`` and ``carrier=torch.float64``. The result is rounded by the slot
and stored back in the input dtype with a single rounding (:doc:`/concepts`,
"Carriers"). Python scalar operands convert to the carrier first.

Just like in GEMMs (:doc:`arithmetic`, "What the carrier rounds"), computing in
the carrier rounds to nearest before the format cast runs. Double rounding is
avoided whenever the carrier result stays on the true side of every format
rounding boundary. If those boundaries require :math:`k` significant bits:

.. list-table:: Boundary precision :math:`k` for format precision :math:`P` and :math:`N = \mathrm{prng\_bits}`
   :header-rows: 1

   * - Rounding mode
     - Rounding boundaries
     - :math:`k`
   * - ``RU``, ``RD``, ``RZ``, ``RO``
     - Format values
     - :math:`P`
   * - ``RNE``, ``RNA``
     - Midpoints between format values
     - :math:`P + 1`
   * - ``SR`` (``StochasticA``)
     - :math:`N` random bits below format values
     - :math:`P + N`
   * - ``SR_B``, ``SR_C``
     - One bit finer than ``SR``
     - :math:`P + N + 1`

For operands of precision :math:`p` (24 for ``float32``, 11 for ``float16``, 8
for ``bfloat16``, or narrower if pre-quantized), each op produces the exact
single-rounded result when:

.. list-table:: Exact single-rounding conditions
   :header-rows: 1

   * - Op
     - ``binary32`` (default)
     - ``binary64``
     - ``carrier_rounding=RoundMode.RO``
   * - ``qmul``
     - :math:`2p \le 24` (exact product)
     - Always (exact)
     - Always (exact)
   * - ``qadd``, ``qsub``
     - Exponents differ by :math:`\le 23 - p`
     - Exponents differ by :math:`\le 52 - p`
     - Always
   * - ``qdiv``
     - :math:`k \le 24 - p`
     - :math:`k \le 53 - p` (29 for ``float32``)
     - Always
   * - ``qsqrt``
     - :math:`k \le 11`
     - :math:`k \le 25`
     - Always
   * - ``qrsqrt``, ``qexp``, ``qpow``, activations
     - Not guaranteed
     - Not guaranteed
     - Refused

Transcendental ops (``qrsqrt``, ``qexp``, ``qpow``, and activations) call
PyTorch's library implementations, which are not guaranteed correctly rounded
and can differ by ~1 carrier ulp across CPU, CUDA, and MPS. For ``qsqrt``,
PyTorch's eager CPU square root can also be off by 1 ulp; MPTorch's fused
one-pass op computes correctly rounded roots on both CPU and CUDA, and the
two-pass CPU ``binary32`` fallback computes through ``float64`` so ``binary32``
roots match across every device.

Outside the table's conditions, directed modes, stochastic rounding, and
``RNE`` on unquantized operands can double-round (on pre-quantized operands,
``RNE`` stays exact in ``binary32`` up to :math:`P \le 11` by Figueroa's bound,
:math:`2P + 2 \le 24`). The snippet below illustrates double rounding and both
ways to prevent it:

.. literalinclude:: ../../snippets/pointwise_exact.py
   :language: python
   :caption: docs/snippets/pointwise_exact.py

.. literalinclude:: ../../snippets/pointwise_exact.out
   :language: text
   :caption: output

Rounding to odd
~~~~~~~~~~~~~~~

Passing ``carrier_rounding=RoundMode.RO`` to ``qadd``, ``qsub``, ``qmul``,
``qdiv``, or ``qsqrt`` (or via :class:`~mptorch.quant.PointwiseFormats`) rounds
the carrier's result to odd before the format cast, guaranteeing exact single
rounding for every format within the round-to-odd precision bounds
(:math:`P \le 22` under ``RNE`` in ``binary32``, :math:`P \le 51` in
``binary64``; see :doc:`arithmetic`). Scalar operands are rounded to the
tensor's dtype first. Non-``Quant`` slots (or ``qrsqrt``, ``qexp``, ``qpow``)
raise ``ValueError``.

Each backend computes the odd carrier step in its native fast path:

- **CPU (fused):** Error-free transforms for ``+``/``-``/``*`` and exact FMA
  remainders (``fma(-q, b, a)`` and ``fma(-s, s, x)``) for ``/`` and ``sqrt``,
  in both ``binary32`` and ``binary64``.
- **CUDA (fused):** Hardware directed-rounding pairs (round-down and round-up,
  keeping the odd result) for all five ops in both carriers.
- **MPS (fused):** Subnormal-safe ``binary32`` error-free transforms and exact
  remainder arithmetic for all five ops (matching CPU bit for bit; ``float64``
  tensors are unsupported on MPS).

Gradients
---------

Each pointwise op uses the exact derivative of the *unrounded* PyTorch
operation (straight-through across forward roundings), computed in the carrier
and rounded once by ``grad_quant`` (or ``grad``). Broadcast operand gradients
sum over broadcast axes in the carrier before rounding. With no gradient slot,
backward runs PyTorch's native derivative in the gradient dtype. Note that
``carrier_rounding=RoundMode.RO`` applies to the forward step only.

For :func:`~mptorch.quant.qembedding`, weight gradients accumulate repeated
indices in the carrier via ``embedding_backward`` and round once afterward.

The result in place
-------------------

Fused one-pass ops write directly to the output tensor. In the two-pass path,
``Quant`` rounds the newly allocated carrier result in place when contiguous
(never mutating inputs). Every pointwise op is an autograd ``Function`` hidden
from ``TorchFunctionMode`` interception and compiles cleanly with
``torch.compile(..., fullgraph=True)``.

.. _pointwise-one-pass:

One pass
--------

On CPU, CUDA, and MPS, ``qadd``, ``qsub``, ``qmul``, ``qdiv``, ``qsqrt``, and
``PWLTable`` evaluations (``qpwl``, activation ``table``, norm ``inverse``) run
through dedicated **fused one-pass kernels** whenever the slot is a
:class:`~mptorch.quant.Quant` of ``BinaryK``, ``OCPFloat``, ``SuperFP``, or
``FixedPoint`` (and, for tables, ``tails`` is ``"extend"``, ``"clamp"``, or
``torch.relu``).

The fused kernel reads strided/broadcast operands directly, runs the carrier
step and format cast together, and writes a contiguous result in one memory
pass. Outputs match the two-pass path bit for bit—including stochastic rounding
and RNG generator state (except CPU ``binary64`` ``qsqrt``, which the fused op
computes correctly rounded rather than within 1 ulp). On CPU, eligible
``BinaryK`` formats (every deterministic mode) and ``FixedPoint`` (``RNE``)
run vectorized (AVX-512, AVX2, NEON; disable with ``MPTORCH_CPU_SIMD=0``).
Other slots (``BlockFormat``, ``ScaledQuant``, custom callables) use the
two-pass fallback.

What it costs
-------------

An op with all slots ``None`` runs at native PyTorch speed. On an RTX 4060
laptop GPU, fused one-pass ops match PyTorch's native op time in both
``float32`` and ``bfloat16``—even with stochastic rounding or
``carrier_rounding=RoundMode.RO`` (down from 1.7× before fusion). On a Ryzen
CPU under ``RNE`` vector code, fused ops take 1.1–1.2× PyTorch on 16 threads
and 1.2–1.3× on 1 thread (down from 5.6×); non-vectorized scalar modes such as
``SR`` pay the scalar cast cost (e.g., 15 ms vs. 1.2 ms for ``[2048, 2048]``
``qadd`` on 1 thread; ``dev/benchmarks/timing/pointwise_ops.py``). Two-pass
fallbacks pay the PyTorch op plus one quantizer pass (plus widening/narrowing
for narrower dtypes or ``carrier=torch.float64``).

Lookup-table activations
------------------------

Hardware accelerators frequently approximate nonlinear activations with
piecewise-linear (PWL) lookup tables instead of evaluating exponentials or
error functions. :class:`~mptorch.quant.PWLTable` represents a continuous
piecewise-linear function over ``segments`` uniform intervals on ``[lo, hi]``
(``segments + 1`` knot entries). Attach a table to any activation via
``ActivationFormats(table=...)`` (using built-in helpers
:func:`~mptorch.quant.silu_table` and :func:`~mptorch.quant.gelu_table`), or
evaluate custom tables directly with :func:`~mptorch.quant.qpwl` and
:class:`~mptorch.quant.QPWLActivation`.

**Evaluation:** In the carrier, each input ``x`` is interpolated explicitly
(avoiding ``torch.lerp``, which switches formulas above :math:`f = 1/2`, so
every backend agrees bit for bit):

.. math::

   u = (x - lo) \cdot \frac{n}{hi - lo}, \quad
   i = \operatorname{clamp}(\lfloor u \rfloor, 0, n - 1), \quad
   f = u - i, \quad
   y = e_i + f\,(e_{i+1} - e_i),

followed by the ``out`` quantizer. Outside ``[lo, hi]``, ``tails`` selects
``"extend"`` (linearly extend end segments), ``"clamp"`` (clamp to end
entries), or a callable (``silu_table`` and ``gelu_table`` use ``torch.relu``,
matching LoFloat's ``PWLSiLU``).

**Fitting strategies (:meth:`~mptorch.quant.PWLTable.fit`):**

- ``"chord"``: samples the exact function at each knot.
- ``"balanced"``: LoFloat's midpoint-error shift (``silu_table(fit="balanced")``
  reproduces LoFloat's ``PWLSiLU``).
- ``"minimax"`` *(default)*: computes the proven optimal table minimizing peak
  error (or relative error with ``error="relative"``, used by
  :meth:`~mptorch.quant.PWLTable.rsqrt`) over 64 sample points per segment via
  interval propagation and bisection to relative tolerance :math:`10^{-13}`.

Passing ``entry_quant`` quantizes the fitted table knots (note that rounding
knots afterward breaks exact minimax optimality).

**Gradients & validation:** Backward passes use the derivative of the *smooth
target function* computed in the carrier and rounded by ``grad`` (rather than
the table's discontinuous piecewise-constant slope). For ``qpwl``, gradients
use ``derivative(g, x)`` or autograd through ``table.fn``. Activations reject
mismatched tables (such as passing a SiLU table to ``qgelu``), combining
``table`` with ``inner``, or passing an ``rsqrt`` table (intended for
``NormFormats.inverse``; see :doc:`reductions`).

.. note::

   **Table performance:** With a ``Quant`` slot on CPU/CUDA, table evaluation
   and rounding fuse into a single pass (:ref:`One pass <pointwise-one-pass>`):
   0.57 ms on ``[4096, 4096]`` ``float32`` on an RTX 4060 (vs. 0.60 ms for
   ``F.silu``) and 3.0 ms on 16 CPU threads at ``[2048, 2048]`` (vs. 0.74 ms).
   Without fusion (e.g., ``out=None`` or custom quantizers), eager execution
   makes ~12 PyTorch passes; use ``torch.compile`` to fuse the table lookup to
   near-native speed (ms per call on ``[4096, 4096]`` CUDA / ``[2048, 2048]``
   16-thread CPU vs. ``F.silu`` 0.65 / 0.78 ms):

   ====================================  ==========  =============  =========  ============
   ``qsilu`` with ``silu_table()``       CUDA eager  CUDA compiled  CPU eager  CPU compiled
   ====================================  ==========  =============  =========  ============
   Table only (unfused)                  15.8        0.71           59.1       1.09
   Table + ``out`` rounded (unfused)     14.5        1.28           63.5       2.18
   ====================================  ==========  =============  =========  ============

.. literalinclude:: ../../snippets/pointwise_tables.py
   :language: python
   :caption: docs/snippets/pointwise_tables.py

.. literalinclude:: ../../snippets/pointwise_tables.out
   :language: text
   :caption: output
