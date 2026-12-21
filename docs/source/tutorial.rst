Tutorial: training in 8-bit floating point
==========================================

Modern AI accelerators (NVIDIA Hopper/Ada, AMD Instinct, Intel Gaudi) multiply
matrices in two 8-bit floating-point formats defined by the Open Compute
Project (OCP) FP8 specification: **E4M3** (4 exponent bits, 3 mantissa bits)
and **E5M2** (5 exponent bits, 2 mantissa bits). The standard FP8 training
recipe uses E4M3 for forward activations and weights, E5M2 for gradients,
32-bit accumulation, and per-tensor scaling.

MPTorch lets you run this exact recipe on any CPU, NVIDIA GPU, or Apple GPU—and
tweak any single component (rounding mode, accumulator width, master-weight
precision, scaling) to measure its impact on training.

This tutorial progresses from the raw formats to a full MNIST training run in
five steps. Every script lives under ``docs/snippets/tutorial/`` and is shown
with its captured output (the final training script runs in about a minute on a
laptop GPU).

1. The formats
--------------

With OCP biases, normal E4M3 and E5M2 values follow (:doc:`concepts`):

.. math::

   \text{E4M3:}\quad x = (-1)^s \Big(1 + \frac{m}{8}\Big) 2^{\,e-7}, \qquad
   \text{E5M2:}\quad x = (-1)^s \Big(1 + \frac{m}{4}\Big) 2^{\,e-15}.

- **E4M3** prioritizes precision: 8 values per binade, range from
  :math:`2^{-9}` (smallest subnormal) up to 448.
- **E5M2** prioritizes dynamic range: 4 values per binade, range from
  :math:`2^{-16}` up to 57344 (the same exponent range as ``float16``).

In MPTorch, the closest ``BinaryK`` spellings are ``BinaryK(8, 4, bias=7)``
(also exported as ``mptorch.E4M3``) and ``BinaryK(8, 3, bias=15)``
(``mptorch.E5M2``). Specifying ``bias=`` explicitly is required because
``BinaryK`` otherwise defaults to IEEE P3109's bias (one larger).

How closely do these match PyTorch's native ``torch.float8_e4m3fn`` and
``torch.float8_e5m2`` dtypes? The script below checks **all** :math:`2^{32}`
``float32`` bit patterns exhaustively:

.. literalinclude:: ../snippets/tutorial/fp8_01_formats.py
   :language: python
   :caption: docs/snippets/tutorial/fp8_01_formats.py

.. literalinclude:: ../snippets/tutorial/fp8_01_formats.out
   :language: text
   :caption: output

Up to each dtype's largest finite value, the values agree on every single
input (note that ``BinaryK`` uses P3109's single unsigned zero, returning
``+0.0`` where PyTorch keeps ``-0.0``). Above the largest finite value, the two
formats differ slightly:

- **E4M3:** ``BinaryK(8, 4, bias=7)`` has the exact finite value set of OCP
  E4M3 (up to 448) in its default extended domain. Under ``SAT_FINITE`` with
  ``domain=Domain.EXTENDED``, it matches PyTorch's ``float8_e4m3fn`` overflow
  clamping to :math:`\pm 448` (whereas default ``SAT_NONE`` yields
  :math:`\pm\infty`, and ``Domain.FINITE``—the default domain when setting
  ``SAT_FINITE`` without ``domain=``—reclaims the infinity code points to
  unlock 480).
- **E5M2:** Because ``BinaryK`` uses its top exponent field for finite values
  (where IEEE/OCP E5M2 reserves it for :math:`\pm\infty`/NaN),
  ``BinaryK(8, 3, bias=15)`` adds three extra values per sign above 57344
  (65536, 81920, 98304).

As long as a model's tensors stay within range (or use ``ScaledQuant`` targeting
448 and 57344), neither boundary difference affects training.

.. note::

   **Exact OCP formats:** If you need exact bit-for-bit parity with
   ``torch.float8_e4m3fn`` and ``torch.float8_e5m2`` across *all* :math:`2^{32}`
   ``float32`` inputs—including ``-0.0``, NaN, and E5M2's top-binade special
   codes—use the :class:`~mptorch.OCPFloat` presets ``mptorch.OFP8_E4M3`` and
   ``mptorch.OFP8_E5M2`` (see :doc:`concepts`, "OCPFloat: exact OCP OFP8 and MX
   element formats"). ``OFP8_E4M3`` / ``OFP8_E5M2`` work in ``Quant``,
   ``ScaledQuant``, pointwise/PWL ops, and opt-in ``sm_89+`` Tensor Core GEMMs
   (``FusedMac(None, tensor_core=True)``); use ``BinaryK`` ``E4M3`` / ``E5M2``
   when you also want custom simulated P3109 MACs.

2. What rounding to FP8 costs
-----------------------------

In binade :math:`[2^q, 2^{q+1})`, adjacent values are spaced :math:`2^{q-3}`
apart in E4M3 and :math:`2^{q-2}` apart in E5M2—bounding relative round-to-nearest
error at :math:`2^{-4}` (6.25%) and :math:`2^{-3}` (12.5%). Over a unit
Gaussian tensor, RMS relative error under ``RNE`` is ~2.7% in E4M3 and ~5.3% in
E5M2. Different rounding modes shift bias and variance:

- ``RNE``: unbiased, lowest variance;
- ``RZ`` (truncation): biased toward zero, ~2× higher RMS error;
- ``RU``: biased upward;
- ``SR`` (stochastic): unbiased, higher variance than ``RNE``.

.. literalinclude:: ../snippets/tutorial/fp8_02_rounding.py
   :language: python
   :caption: docs/snippets/tutorial/fp8_02_rounding.py

.. literalinclude:: ../snippets/tutorial/fp8_02_rounding.out
   :language: text
   :caption: output

The second table shows why FP8 training pairs *both* formats across magnitudes
from :math:`10^{-7}` to :math:`10^{5}`:

- **E4M3** holds 2–4% error between roughly :math:`10^{-2}` and :math:`10^{2}`,
  then underflows rapidly to zero below :math:`10^{-3}` (relative error 1.0)
  and overflows above 448.
- **E5M2** has twice the error (~5%) in the middle, but stays accurate all the
  way from :math:`10^{-4}` to :math:`10^{4}`.

Weights and activations live within a couple of orders of magnitude of 1
(favoring E4M3), whereas gradients span a much wider range (favoring E5M2).

3. One matrix product, several arithmetics
------------------------------------------

An FP8 tensor core multiplies two 8-bit inputs *exactly* (two 4-bit
significands yield an 8-bit product) and accumulates into a wider running sum.
While NVIDIA Hopper nominally accumulates in ``float32``, hardware measurements
show ~14 mantissa bits of internal precision for FP8 inputs; other accelerators
accumulate in ``float16`` or ``bfloat16``.

In MPTorch (:doc:`kernels/arithmetic`), this is a ``SplitMac`` whose ``mul``
format holds products cleanly and whose ``acc`` format models the hardware
accumulator:

.. math::

   s_k = Q_{\text{acc}}\big(s_{k-1} + a_{ik} b_{kj}\big), \qquad
   a_{ik}, b_{kj} \in \text{E4M3}.

The script below quantizes a :math:`512 \times 1024` and a :math:`1024 \times 512`
matrix to E4M3 once, then compares eight accumulation arithmetics against a
``float64`` reference:

.. literalinclude:: ../snippets/tutorial/fp8_03_matmul.py
   :language: python
   :caption: docs/snippets/tutorial/fp8_03_matmul.py

.. literalinclude:: ../snippets/tutorial/fp8_03_matmul.out
   :language: text
   :caption: output

*(Note: ``fp16`` and ``bf16`` in this script refer to P3109's ``Binary16p11``
and ``Binary16p8``; because all E4M3 products are multiples of :math:`2^{-18}`
and sums stay well below 65472, range-edge differences from IEEE 754 dtypes do
not affect these numbers.)*

Reading down the table:

- E4M3 operand quantization alone sets an error floor of **3.9%**. Accumulating
  in ``float32``, 14 mantissa bits, or ``Binary16p11`` adds virtually no extra
  error.
- Dropping to ``Binary16p8`` (7 mantissa bits across 1,024 terms) noticeably
  increases error, and stochastic rounding adds variance because terms have
  random signs.
- Rounding *products* to E4M3 costs ~1 extra percentage point; accumulating in
  E4M3 destroys the result completely.

4. One layer, the FP8 recipe
----------------------------

Putting the forward and backward passes together for a linear layer
(:doc:`layers`):

.. math::

   \begin{aligned}
   y &= \big[\, Q_{\text{E4M3}}(x)\; Q_{\text{E4M3}}(W)^{\top} \,\big]_{\text{fp32 acc}} + Q_{\text{E4M3}}(b) \\[4pt]
   \frac{\partial L}{\partial x} &= \big[\, Q_{\text{E5M2}}(G)\; Q_{\text{E4M3}}(W) \,\big]_{\text{fp32 acc}} \\[4pt]
   \frac{\partial L}{\partial W} &= \big[\, Q_{\text{E5M2}}(G)^{\top}\; Q_{\text{E4M3}}(x) \,\big]_{\text{fp32 acc}}
   \end{aligned}

Forward operands use E4M3, gradients use E5M2, products are exact, and
accumulation stays in ``float32``:

.. literalinclude:: ../snippets/tutorial/fp8_04_linear.py
   :language: python
   :caption: docs/snippets/tutorial/fp8_04_linear.py

.. literalinclude:: ../snippets/tutorial/fp8_04_linear.out
   :language: text
   :caption: output

The output demonstrates three points:

1. All three layer outputs (forward, ``igrad``, ``wgrad``) closely track the
   ``float32`` baseline.
2. On small gradients (~:math:`10^{-3}`), two-thirds of values underflow to zero
   in unscaled E4M3, whereas E5M2 preserves almost all of them.
3. Wrapping either format in :class:`~mptorch.quant.ScaledQuant` (targeting
   OCP's 448 or 57344, matching Transformer Engine's current amax scaling)
   brings even tiny gradients cleanly into range—allowing E4M3 to hold them
   without underflow. Finer granularities (``"row"``, 1D ``"block"``, or 2D
   ``block_size=(128, 128)`` tiles as in DeepSeek-V3's FP8 recipe) work the
   same way; see :doc:`quantizers`.

5. Training the network
-----------------------

Finally, we train a 784–128–96–10 MLP on MNIST for five epochs with plain SGD
from identical initial weights and batch shuffles, sweeping nine configurations
across three dimensions:

- **Signals:** ``float32`` vs. E4M3 forward + E5M2 gradients (using a
  :class:`~mptorch.quant.Quantizer` on the logits, since ``QAffineFormats`` has
  no ``output_quant`` slot).
- **Accumulators:** ``float32``, 14 mantissa bits (``BinaryK(23, 15)``),
  ``Binary16p8`` (``RNE`` and ``SR``), and E4M3.
- **Master weights:** ``float32`` vs. weights quantized back to E4M3 after
  every ``opt.step()`` using either ``RNE`` or ``SR``. One run also tests
  1024× loss scaling.

.. literalinclude:: ../snippets/tutorial/fp8_05_mlp_mnist.py
   :language: python
   :caption: docs/snippets/tutorial/fp8_05_mlp_mnist.py

.. literalinclude:: ../snippets/tutorial/fp8_05_mlp_mnist.out
   :language: text
   :caption: output

Three clear lessons emerge (ignoring ~0.2% epoch-to-epoch noise):

- **FP8 signals match ``float32``:** Quantizing activations, weights, and
  gradients to 8 bits with ``float32`` accumulation reaches full baseline
  accuracy. Loss scaling has no effect here because a 3-layer MLP's gradients
  stay inside E5M2's range.
- **Accumulators have a sharp cliff:** 14-bit and ``Binary16p8`` accumulators
  match ``float32`` across 784-term dot products (with ``SR`` neither helping
  nor hurting). An E4M3 accumulator appears to learn for four epochs (~90–95%)
  before collapsing suddenly to random chance (10%).
- **Master weights need wide storage or stochastic rounding:** Weight updates
  :math:`\eta g` are tiny relative to the weights. Rounding E4M3 master weights
  with ``RNE`` drops updates below half a spacing (:math:`2^{-5}` to
  :math:`2^{-4}` of weight magnitude), losing 3–4 accuracy points. Switching
  master-weight rounding to ``SR`` preserves small updates in expectation and
  recovers almost the entire gap—explaining why real FP8 training keeps wide
  master weights or rounds weight updates stochastically.

Where to go from here
---------------------

- **Existing models:** Skip manual layer replacement with
  ``mptorch.quant.presets.fp8()``, :func:`~mptorch.quant.convert`,
  :func:`~mptorch.quant.simulate`, and :func:`~mptorch.quant.profile` (see
  :doc:`instrument`).
- **Attention:** Use :func:`~mptorch.quant.qattention` (including
  ``FlashFormats``) or :class:`~mptorch.quant.QMatmul` for transformer blocks
  (:doc:`kernels/attention`, :doc:`kernels/calling`).
- **Convolutions:** Configure ``QConv1d``/``2d``/``3d`` with
  :func:`~mptorch.quant.conv_formats` (:doc:`layers`, :doc:`kernels/convolutions`).
- **Block formats:** Explore OCP MXFP8/MXFP4 and NVIDIA NVFP4 (with optional
  Hadamard rotations) via :func:`~mptorch.quant.block_gemm_formats` or
  ``presets.mx()`` (:ref:`block-formats`, :doc:`kernels/block`).
- **Per-element precision:** Mix multiple formats in one matrix product with
  :class:`~mptorch.quant.Palette` and ``prec_idx`` maps
  (:doc:`kernels/arithmetic`).
- **Alternative formats & wide carriers:** Try :class:`~mptorch.SuperFP`,
  :class:`~mptorch.FixedPoint`, or narrower P3109 formats like ``BinaryK(6, 3)``
  and ``BinaryK(4, 2)``, and use ``model.double()`` or
  ``carrier=torch.float64`` for wide reference arithmetic (:doc:`layers`).
