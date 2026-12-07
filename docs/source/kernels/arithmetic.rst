Dot-product arithmetic
======================

This page specifies what happens *inside* a dot product in MPTorch's core
matrix-product routine:

- what each multiply-accumulate step (the *mac*) rounds;
- how carrier rounding interacts with format rounding, and how round-to-odd
  eliminates double rounding;
- alternative summation orders (``KAHAN``, ``BLOCK``, ``TREE``);
- ``binary64`` execution and exact (Kulisch-style) accumulation;
- exact-sum fixed-point GEMMs and their vendor integer fast path;
- per-element format palettes.

All of these options work across every GEMM entry point in :doc:`index`. See
:doc:`calling` for the Python APIs that invoke them.

What is simulated
-----------------

For :math:`C = AB` with :math:`A \in \mathbb{R}^{M \times K}` and
:math:`B \in \mathbb{R}^{K \times N}`, each output element is a dot product of
length :math:`K` evaluated in order :math:`k = 1, \dots, K`. MPTorch implements
two step policies:

**SplitMac:** Multiplications and additions are rounded separately, potentially
to different formats:

.. math::

   s_0 = 0, \qquad
   s_k = Q_{\text{acc}}\Big(s_{k-1} + Q_{\text{mul}}(a_{ik}\, b_{kj})\Big), \qquad
   c_{ij} = s_K .

``SplitMac(mul, acc)`` requires ``acc`` explicitly; passing ``acc=None`` leaves
the running sum unrounded in the carrier:
:math:`s_k = s_{k-1} + Q_{\text{mul}}(a_{ik} b_{kj})`. Earlier versions took a
missing ``acc`` to be ``mul``; ``SplitMac(fmt)`` now raises a ``TypeError``, and
``SplitMac(fmt, fmt)`` is that mac.

**FusedMac:** Each step performs a single fused multiply-add rounded once,
modeling a hardware FMA unit:

.. math::

   s_k = Q_{\text{fma}}\big(a_{ik}\, b_{kj} + s_{k-1}\big).

Inside the FMA, the product is exact; only the carrier's rounding precedes
:math:`Q_{\text{fma}}` (`What the carrier rounds`_). Setting ``fma=None``
performs plain carrier FMAs with no format rounding.

A few general rules apply to both policies:

- **Operands are not quantized here.** The kernel reads :math:`a_{ik}` and
  :math:`b_{kj}` as provided. Quantizing operands before the GEMM is handled by
  quantizers (see :doc:`/layers`).
- **One rounding mode per mac.** Both roundings in a ``SplitMac`` share a
  single ``RoundMode`` (a compile-time kernel template parameter). Saturation,
  subnormal handling, and ``prng_bits`` live on each format object and *can*
  differ between ``mul`` and ``acc``.
- **Carrier fallback.** Every operation not rounded by a format runs in the
  active carrier—``binary32`` for ``float32``/``float16``/``bfloat16`` and
  ``binary64`` for ``float64`` (or whenever ``carrier=torch.float64`` is set).
  On CUDA carrier GEMMs (``acc=None``, ``M > 1``), when ``K`` is not a multiple
  of the 16-element tile width, zero-padded tail steps fold an exact ``-0.0``
  sum (e.g., an all-zero dot product whose final term underflows negatively) to
  ``+0.0`` via ``fma(+0.0, +0.0, -0.0)``; quantized accumulators use unsigned
  zero and are unaffected.

The next two snippets verify ``SplitMac`` and ``FusedMac`` bit for bit against
manual step-by-step reference loops:

.. literalinclude:: ../../snippets/gemm_splitmac.py
   :language: python
   :caption: docs/snippets/gemm_splitmac.py

.. literalinclude:: ../../snippets/gemm_splitmac.out
   :language: text
   :caption: output

.. literalinclude:: ../../snippets/gemm_fusedmac.py
   :language: python
   :caption: docs/snippets/gemm_fusedmac.py

.. literalinclude:: ../../snippets/gemm_fusedmac.out
   :language: text
   :caption: output

Over long dot products, accumulator precision matters far more than product
precision because rounding errors compound across thousands of additions:

.. literalinclude:: ../../snippets/gemm_accumulation.py
   :language: python
   :caption: docs/snippets/gemm_accumulation.py

.. literalinclude:: ../../snippets/gemm_accumulation.out
   :language: text
   :caption: output

Three takeaways from this table:

- Rounding products to ``Binary8p4`` introduces a few percent relative error; a
  ``float32`` accumulator (``acc=None``) adds nothing on top.
- Narrowing the accumulator degrades accuracy sharply: ``Binary16p8``
  (bfloat16 precision) visibly increases error, and 8-bit accumulators
  (``Binary8p4``, ``Binary8p3``) fail completely.
- Stochastic rounding makes random-sign dot products *worse* because there is
  no systematic bias to cancel—only extra variance. Stochastic rounding helps
  when small same-sign increments fall below half a ulp (as in weight updates;
  see :doc:`/concepts` and :doc:`/tutorial`).

Cross-family SplitMac
~~~~~~~~~~~~~~~~~~~~~

A ``SplitMac`` can mix :class:`~mptorch.BinaryK` and :class:`~mptorch.SuperFP`
across its two slots—for example, ``BinaryK`` products accumulated in
``SuperFP``, or the reverse. Two constraints apply:

- Both slots must hold a single format (palettes must belong to one family).
- ``acc`` must be set (with ``acc=None``, the mac has only one family).

All accumulation algorithms (with ``outer`` matching ``acc``'s family), both
carriers, and ``carrier_rounding=RoundMode.RO`` work with cross-family macs.

.. literalinclude:: ../../snippets/gemm_cross_family.py
   :language: python
   :caption: docs/snippets/gemm_cross_family.py

.. literalinclude:: ../../snippets/gemm_cross_family.out
   :language: text
   :caption: output

What the carrier rounds
-----------------------

Before a format cast runs on each product, sum, or FMA, the carrier computes
that operation to its own precision (24 bits in ``binary32``, 53 in
``binary64``) using round-to-nearest. Usually the subsequent format cast
absorbs this first rounding. Double rounding occurs only when the exact result
falls within half a carrier ulp of a format rounding boundary—for example,
``1 + 2^-30`` rounded up to 8 bits should yield ``1 + 2^-7``, but in
``binary32`` the carrier first rounds ``1 + 2^-30`` to ``1.0``, which ``RU``
then leaves at ``1.0``:

.. literalinclude:: ../../snippets/gemm_carrier_rounding.py
   :language: python
   :caption: docs/snippets/gemm_carrier_rounding.py

.. literalinclude:: ../../snippets/gemm_carrier_rounding.out
   :language: text
   :caption: output

How often double rounding occurs on random :math:`\mathcal{N}(0, 1)` data
(256×256×256 quantized operands under directed modes, measured by
``dev/benchmarks/timing/carrier_double_rounding.py rates``):

- **FP8 formats:** at most 0.04% of outputs disagree between ``binary32`` and
  ``binary64``.
- **Up to 11-bit precision:** at most 0.06% split, 0.5% fused.
- **Wide formats:** 1.4% for ``Binary16p12`` fused; 4.6% split and 22% fused
  for ``Binary24p16`` (where a 32-bit exact product exceeds ``binary32``'s 24
  bits).

Rounding the carrier step to odd
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``carrier_rounding=RoundMode.RO`` on :class:`~mptorch.quant.SplitMac`,
:class:`~mptorch.quant.FusedMac`, flat ``*_matmul`` functions, or
``*_gemm_formats`` factories to eliminate double rounding.

Instead of rounding to nearest, the carrier rounds each product, sum, or FMA
**to odd**: it truncates toward zero onto the carrier grid and sets the least
significant bit whenever the result was inexact. Because every rounding
boundary of a sufficiently narrow format is an *even* carrier value, the
subsequent format cast always returns the exact, single-rounded result (Boldo
and Melquiond, *"When double rounding is odd"*).

This guarantee holds whenever each format satisfies the precision bound for the
active carrier (calls exceeding the bound raise ``ValueError``, suggesting
``carrier=torch.float64`` when ``binary64`` suffices):

========================= ======================== =========================
Format rounding mode      ``binary32`` (p = 24)    ``binary64`` (p = 53)
========================= ======================== =========================
``RNE``, ``RNA``          ``P <= 22``              ``P <= 51``
``RU``, ``RD``, ``RZ``,   ``P <= 23``              ``P <= 52``
``RO``
``SR`` (``SR_A``)         ``P + prng_bits <= 23``  ``P + prng_bits <= 52``
``SR_B``, ``SR_C``        ``P + prng_bits <= 22``  ``P + prng_bits <= 51``
========================= ======================== =========================

``RNE``/``RNA`` need one extra bit because rounding boundaries fall at
midpoints; ``SR_B``/``SR_C`` need one extra bit beyond ``SR`` to inspect the
bit immediately below ``prng_bits``.

Additional rules for ``carrier_rounding=RoundMode.RO``:

- **Carrier overflow stays finite:** A finite exact sum exceeding the carrier's
  maximum reaches the cast as the carrier's largest finite value rather than
  :math:`\pm\infty`, preserving P3109's ``SAT_PROPAGATE`` behavior.
- **Unrounded steps stay nearest:** With ``acc=None``, only the product rounds
  to odd; the unrounded sum uses standard carrier addition. ``FusedMac(None)``
  refuses ``RoundMode.RO`` because no format cast follows the FMA.
- **Supported ops and build flags:** ``NAIVE`` round-to-odd runs on CPU, CUDA,
  and MPS for single-format, palette, cross-family, and convolution kernels
  (omitted if built with ``MPTORCH_NO_ODD=1``). ``KAHAN``, ``BLOCK``, and
  ``TREE`` also support round-to-odd (rounding every carrier step that feeds a
  format cast, including ``KAHAN``'s compensation and ``outer`` sums), but
  require building with ``MPTORCH_ODD_ACCUMULATED=1``.
- **CPU FTZ caveat:** Do not enable ``torch.set_flush_denormal(True)`` on CPU,
  as flushing subnormals breaks round-to-odd in subnormal ranges.

.. note::

   **Backend implementation & performance overhead:** Each backend implements
   round-to-odd differently:

   - **CUDA** computes each op twice with hardware round-down and round-up and
     selects the odd result.
   - **CPU vector tiles** (``BinaryK`` ``binary32`` ``RNE``, single-format and
     palettes) use AVX-512 embedded directed rounding or AVX2/NEON rounding
     mode switches.
   - **CPU scalar loops** use error-free transforms (``binary64`` exact ops for
     ``binary32``; Dekker/TwoSum splits for ``binary64``).
   - **Apple GPU (MPS)** uses ``binary32`` error-free transforms with
     power-of-two rescaling for subnormal/overflow edge cases so results match
     CPU bit for bit.

   Relative slowdown compared with standard nearest carrier steps (Ryzen 9
   7940HS at :math:`256^3`, RTX 4060 at :math:`1024^3` / :math:`512^3` f64, M3
   Pro via ``carrier_double_rounding.py`` and ``mps_backend.py``):

   ============================== ===================== =====================
   Backend (``NAIVE``)            Fused                 Split
   ============================== ===================== =====================
   CUDA, ``binary32``             1.05–1.14×            1.04–1.15×
   CUDA, ``binary64`` (GeForce)   1.1× (SR)–1.45×       1.1× (SR)–1.5×
   CPU, ``binary32`` vector tile  1.05–1.09×            1.07–1.11×
   CPU, ``binary32`` scalar loop  1.3–2.1×              1.4–2.4×
   CPU, ``binary64``              1.4–2.7×              1.2–2.0×
   Apple GPU, ``binary32``        1.9–3.1×              0.75–2.4×
   ============================== ===================== =====================

   For ``KAHAN``, ``BLOCK``, and ``TREE`` (``Binary8p4`` × ``Binary16p11``,
   block size 16): CUDA overhead is 1.04–1.20× (``binary32``) and 1.3–1.5×
   (``binary64``); CPU overhead is 1.4–2.85×; Apple GPU ``KAHAN`` overhead is
   1.2–2.8×. Palettes, cross-family macs, and convolutions incur the same
   overhead as their underlying step (1.03–1.16× on CUDA).

Summing differently: KAHAN, BLOCK and TREE
------------------------------------------

Sequential accumulation loses accuracy in narrow formats partly because the
running total grows much larger than each incoming term. Setting
``accumulate_algorithm`` on a mac changes the summation order while keeping the
same formats.

Let :math:`p_k = Q_{\text{mul}}(a_k b_k)` be the :math:`k`-th rounded product,
:math:`s` the running sum, :math:`Q_{\text{acc}}` the accumulate rounding, and
:math:`Q_{\text{out}}` an optional third rounding to the mac's ``outer`` format
(each is the identity when ``None``):

:attr:`~mptorch.AccumulateAlgorithm.NAIVE`
   Sequential running sum (default): :math:`s \leftarrow Q_{\text{acc}}(s + p_k)`.
:attr:`~mptorch.AccumulateAlgorithm.KAHAN`
   Kahan compensated summation, keeping compensation :math:`c` in the
   accumulate format: :math:`y = Q_{\text{acc}}(p_k - c)`,
   :math:`t = Q_{\text{acc}}(s + y)`,
   :math:`c \leftarrow Q_{\text{acc}}(Q_{\text{acc}}(t - s) - y)`,
   :math:`s \leftarrow t` (four accumulate roundings per step).
:attr:`~mptorch.AccumulateAlgorithm.BLOCK`
   Two-level blocked summation. Each block of ``block_size`` products sums into
   :math:`s` via ``NAIVE``; after every block (and the final partial block),
   :math:`s` is added to an outer total :math:`T \leftarrow Q_{\text{out}}(T + s)`
   and :math:`s` resets to zero. ``block_size`` has no default and must either
   divide 16 or be a multiple of 16.
:attr:`~mptorch.AccumulateAlgorithm.TREE`
   Pairwise binary-tree summation within each block of
   ``block_size`` :math:`= 2^L` (power of two in ``[2, 256]``, default 16),
   adding terms of comparable magnitude at every tree level before folding each
   block root into :math:`T` as in ``BLOCK``. Incomplete final blocks merge
   their completed subtrees smallest-first. Requires ``SplitMac`` (fused steps
   have no standalone product terms to pair).

In ``KAHAN`` and ``BLOCK``, a ``FusedMac`` substitutes
:math:`Q_{\text{fma}}(s + a_k b_k)` for the split step. Partial final blocks
are never zero-padded, and deterministic results are bit-identical across CPU
and CUDA. All three algorithms work with single-format macs, cross-family macs,
convolutions, and block products across CPU, CUDA, and MPS (palettes support
``NAIVE`` only).

.. literalinclude:: ../../snippets/gemm_kahan_block_tree.py
   :language: python
   :caption: docs/snippets/gemm_kahan_block_tree.py

.. literalinclude:: ../../snippets/gemm_kahan_block_tree.out
   :language: text
   :caption: output

In the tables above, ``KAHAN``, ``BLOCK``, and ``TREE`` completely recover the
accuracy lost by a ``Binary16p8`` accumulator (returning to the products' own
error floor) and bring even an 8-bit ``Binary8p4`` accumulator within ~2× of
that floor.

.. note::

   **Performance:** On an RTX 4060 laptop GPU (:math:`1024^3`, ``Binary8p4``
   into ``Binary16p11``, ``RNE``), runtime relative to ``NAIVE`` is **1.2×**
   for ``BLOCK``, **1.4×** for ``TREE``, and **2.25×** for ``KAHAN``.

float64 and the carrier
-----------------------

Running a GEMM on ``float64`` operands—or passing ``carrier=torch.float64`` on
``float32``, ``float16``, or ``bfloat16`` operands—executes every multiply,
sum, and cast in ``binary64``. This differs from ``binary32`` in three ways:

1. **Single rounding of narrow products:** In ``binary64``, multiplying any two
   operands with at most 26 significant bits (including all ``float32`` values)
   is exact, so only the multiply format rounds the product.
2. **Wider formats:** Unlocks formats with up to 53 bits of precision and 10
   exponent bits (e.g., 30-bit products into a 40-bit accumulator).
3. **Wider stochastic draws:** ``P - 1 + prng_bits`` can reach 52 (drawing two
   32-bit random words per rounding).

With ``carrier=torch.float64`` on narrower operands, MPTorch widens both inputs
to ``float64``, runs the ``binary64`` kernel, and narrows the final output back
to the input dtype in a single rounding (subject to the storage dtype's limits;
see :doc:`/concepts`, "What a narrower tensor can store"). For ``float32``
operands, ``carrier=torch.float64`` therefore improves intermediate products
and unquantized sums, even though the stored output still rounds to 24 bits.
Passing ``carrier=torch.float32`` on ``float64`` operands—or mixing
``float32`` and ``float64`` operands in one call—raises an error.

.. literalinclude:: ../../snippets/gemm_float64.py
   :language: python
   :caption: docs/snippets/gemm_float64.py

.. literalinclude:: ../../snippets/gemm_float64.out
   :language: text
   :caption: output

When both formats are narrow enough that ``binary32`` holds every intermediate
exactly (such as FP8), the two carriers agree to the bit—so ``binary64`` is
only worth its extra GPU cost (:doc:`calling`, "Performance notes") when
simulating wide formats or eliminating intermediate carrier rounding.

Exact accumulation
------------------

Some FP8 accelerators accumulate dot products exactly in a wide fixed-point
register (a Kulisch accumulator) and round only once at the end. For narrow
formats, ``FusedMac(None, carrier=torch.float64)`` simulates exact accumulation
directly: every product and partial sum stays exact in ``binary64`` as long as
the total span fits in 53 bits.

If a format has smallest positive value :math:`2^{-s}` and largest finite value
:math:`M`, a sum of :math:`K` products is guaranteed exact in ``binary64``
(regardless of order) whenever:

.. math::

   K\, M^2\, 2^{2s} \le 2^{53}.

- **E4M3** (:math:`s = 9`, :math:`M = 448`): products span 36 bits, so sums are
  exact for any input up to :math:`K \le 2^{17}` (matching PyTorch's
  ``float64`` matmul).
- **E5M2** (:math:`s = 16`, :math:`M = 57344`): products span 64 bits, so sums
  remain exact only when input magnitudes span at most :math:`53 - \log_2 K`
  bits.
- **Single final rounding:** On ``float32`` inputs, ``carrier=torch.float64``
  narrows to ``float32`` before an external output quantizer runs, which can
  alter a few results in :math:`10^7`. Use ``float64`` operands to keep the
  exact sum until the final output rounding.
- **Device note:** Exact ``binary64`` accumulation requires CPU or CUDA (MPS
  lacks ``float64``). For exact sums of 8-bit *fixed-point* values, see `Exact
  sums on an integer GEMM`_ below.

.. literalinclude:: ../../snippets/exact_accumulation.py
   :language: python
   :caption: docs/snippets/exact_accumulation.py

.. literalinclude:: ../../snippets/exact_accumulation.out
   :language: text
   :caption: output

Fixed-point macs
----------------

A ``SplitMac`` or ``FusedMac`` whose formats are :class:`~mptorch.FixedPoint`
(:ref:`fixed-point`) simulates a hardware fixed-point dot product. Unlike float
macs, **the carrier never rounds the sum**—every addition is exact before
rounding once to the accumulate format:

.. math::

   \text{split:}\quad
   s_k = Q_{\text{acc}}\Big(s_{k-1} + Q_{\text{mul}}\big(\mathrm{RN}_c(a_{ik}\, b_{kj})\big)\Big),
   \qquad
   \text{fused:}\quad
   s_k = Q_{\text{fma}}\big(\mathrm{RN}_c(a_{ik}\, b_{kj}) + s_{k-1}\big),

where :math:`\mathrm{RN}_c` is the carrier's nearest product. To ensure the
product itself is exact, quantize the operands first or set
``carrier=torch.float64``.

How fixed-point GEMMs execute
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By definition, fixed-point accumulation runs in a **64-bit integer
accumulator** (supporting exact intermediate sums up to 62 bits). On Apple GPUs
(MPS), deterministic integer-accumulator GEMMs whose intermediate span fits in
signed 32 bits automatically run in a native **32-bit integer accumulator**
instead of software-emulated 64-bit integers, producing bit-identical results
1.9–3.3× faster. When the formats guarantee that every step fits the
floating-point carrier exactly, MPTorch automatically selects a faster
**carrier path** that produces bit-identical results. That happens when:

- the mac is ``SplitMac`` with ``Overflow.SATURATE``;
- both formats pass the carrier check with zero warnings; and
- the combined span :math:`\max(n - \text{fl}) + 1 + \max(\text{fl})` fits the
  carrier's significand (:math:`\le 24` bits in ``binary32``, :math:`\le 53` in
  ``binary64``).

Overflow modes and wide accumulators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Saturate vs. wrap (``overflow``):** By default, sums exceeding the
  accumulate format's range saturate (``Overflow.SATURATE``). Setting
  ``overflow=Overflow.WRAP`` wraps modulo :math:`2^{\text{wl}} \cdot 2^{-\text{fl}}`
  like a two's complement or unsigned hardware adder (refused for symmetric
  formats). Modular wrap-around recovers the exact final sum whenever the final
  result fits the format—even if intermediate sums overflowed. Wrapping always
  uses the integer accumulator.
- **Wide accumulators:** The accumulate format may have up to 53 magnitude bits,
  wider than ``float32`` (24), ``float16`` (11), or ``bfloat16`` (8). In that
  case:

  - :func:`~mptorch.quant.fixedpoint_matmul` returns ``float64``.
  - A layer's forward pass adds the bias in ``float64``, applies
    ``output_quant``, and stores back to the layer's dtype (raising if
    ``output_quant`` is unset).
  - Gradient passes refuse wide accumulators on narrower dtypes (use
    ``float64`` operands if backward needs a wide accumulator).
  - Under stochastic rounding, the integer accumulator draws random bits
    separately from the format's significand, allowing up to 23 (``binary32``)
    or 52 (``binary64``) random bits regardless of accumulator width.

**Scope & device support:** Fixed-point macs require both formats to be
``FixedPoint`` (with ``acc`` required on ``SplitMac``), ``NAIVE`` order, one
format per slot (no palettes), and ``carrier_rounding=RoundMode.RNE``. They run
on CPU and CUDA in both carriers, and on MPS in ``binary32`` (where sums are
exact, subnormal products below :math:`2^{-126}` flush, and wide ``float64``
results are refused). They work with ``qmatmul``, layers, ``conv_formats``,
recipes, flat functions (``fixedpoint_matmul[_fma]``), and layer factories
(``fixedpoint_gemm_formats[_fma]``).

.. literalinclude:: ../../snippets/gemm_fixedpoint.py
   :language: python
   :caption: docs/snippets/gemm_fixedpoint.py

.. literalinclude:: ../../snippets/gemm_fixedpoint.out
   :language: text
   :caption: output

In the second block above, the exact sum is ``40``: ``WRAP`` recovers ``40``
even though ``100 + 100`` overflows ``int8``, whereas ``SATURATE`` clamps at
``127`` and ends at ``-33``.

.. _exact-integer-gemm:

Exact sums on an integer GEMM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a layer's operands are quantized to fixed-point formats of at most 8 bits
and the mac's multiply and accumulate formats are wide and fine enough that no
step can ever round or saturate, the dot product is simply an exact scaled
integer sum. In that case, MPTorch automatically routes the pass to a fast
vendor GEMM and returns bit-identical outputs:

- **Eligibility:** Triggered automatically in layers built from
  :class:`~mptorch.quant.GemmFormats` (including recipes, ``convert``, and
  ``simulate``; flat functions and ``qmatmul`` do not inspect operand
  quantizers). Requires deterministic ``Quant`` operand formats :math:`\le 8`
  bits, ``Overflow.SATURATE``, ``float32`` or ``float64`` operands, a reduction
  length :math:`K` short enough that neither the accumulate format nor
  ``int32`` can overflow (e.g., up to 1,023 terms for ``FixedPoint(8, 7)`` into
  ``FixedPoint(25, 14)``, or 131,071 into ``FixedPoint(32, 14)``), and enough
  MACs to beat launch overhead (:math:`2^{18}` on CPU with oneDNN,
  :math:`2^{16}` on CPU float matmul, :math:`2^{22}` on MPS, :math:`2^{25}` on
  CUDA).
- **Engine used:** Uses ``torch._int_mm`` (``int8 × int8 -> int32``) on CUDA,
  MPS, and CPUs with oneDNN. On CPUs without oneDNN, it uses PyTorch's exact
  float matmul (``float32`` up to :math:`2^{24}` product steps, ``float64``
  beyond or under lowered TF32/compiled precision).
- **NaNs and memory:** NaNs propagate to the exact same rows/columns as the
  kernel (returning canonical quiet NaN). ``torch._int_mm`` temporarily
  allocates 1-byte operand codes and processes ``int32`` outputs in blocks of
  at most 64 MB; nothing extra is saved for backward.

.. note::

   **Fixed-point GEMM performance:** Measured per MAC step for
   ``FixedPoint(16, 8)`` into ``FixedPoint(16, 4)`` vs. a fast-path ``BinaryK``
   split mac (RTX 4060 at :math:`2048^3`, Ryzen 7940HS at :math:`512^3`;
   ``dev/benchmarks/timing/fixedpoint_gemm.py``, 2026-11-25):

   ==============================  =========  =========  ===========  ===========
   MAC                             CUDA, RNE  CUDA, SR   1 CPU, RNE   1 CPU, SR
   ==============================  =========  =========  ===========  ===========
   BinaryK split                   7.5 ps     20.3 ps    0.41 ns      8.2 ns
   FixedPoint (carrier path)       4.1 ps     23.1 ps    0.56 ns      10.1 ns
   FixedPoint (int acc, split)     13.5 ps    26.4 ps    5.4 ns       9.7 ns
   FixedPoint (int acc, fused)     20.1 ps    23.6 ps    9.8 ns       6.3 ns
   ==============================  =========  =========  ===========  ===========

   - Under ``RNE`` on CUDA, the carrier path is MPTorch's fastest mac (and a
     wide ``FixedPoint(40, 8)`` accumulator takes 8.6 ps/step). Other
     deterministic modes on CUDA take 8.3–12.0 ps/step (21–24 ps in
     ``binary64``). Branchless deterministic rounding and slab-amortized RNG
     further accelerated CUDA deterministic integer-accumulator GEMMs by
     **1.09–1.32×** and ``SR`` split by **1.07×**; on CPU, branchless shift
     alignment accelerated fused integer-accumulator GEMMs by **2.5–3.65×**
     (down to ~3.2 ns/step on 1 Ryzen thread and **2.0–2.3 ns/step** on 1
     Apple M3 Pro thread).
   - On an Apple M3 Pro GPU (:math:`1024^3`), 2D register blocking brings the
     carrier path to **3.3 ps/step** under ``RNE`` (3.57 ms), and the 32-bit
     Metal integer accumulator brings ``int_split`` ``RNE`` to **8.7 ps/step**
     (9.38 ms, **3.3×** faster than 64-bit emulation; **2.0–2.1×** faster on
     other deterministic modes) and ``int_fused`` to ~20 ps/step (**1.9–2.0×**
     faster).
   - When the **exact integer GEMM** route triggers (``FixedPoint(8, 7)`` into
     ``FixedPoint(25, 14)`` at :math:`512^3`), step time drops from 1,000 ps to
     6.7 ps on 1 Ryzen thread (136 ps → 2.9 ps on 16 threads), from 9.8 ps to
     1.8 ps on RTX 4060 (and 8.6 ps → 0.18–0.24 ps at :math:`2048^3` into
     ``FixedPoint(32, 14)``), and from 24 ps to ~2 ps on M3 Pro GPU.

Palettes: a format per output element
-------------------------------------

A **palette** is a list of up to eight formats from the same family. Passing a
:class:`~mptorch.quant.Palette` (or a plain Python list of formats) in any mac
format slot activates the palette kernel, where an integer map ``prec_idx``
(values in ``[0, len(palette))``) chooses which format computes each output
element's dot product.

``prec_idx`` supports three spatial shapes (each with an optional leading batch
dimension of size ``B`` or ``1``):

- ``[M, N]``: one format per output element;
- ``[M, 1]``: one format per output row;
- ``[1, N]``: one format per output column.

Because the kernel tabulates only each entry's bit widths and exponent bias,
all formats in a palette must agree on ``is_signed``, ``prng_bits``,
``saturation``, and (for ``BinaryK``) ``subnormals``; mismatches raise
``ValueError`` naming the offending entry.

.. literalinclude:: ../../snippets/gemm_palette.py
   :language: python
   :caption: docs/snippets/gemm_palette.py

.. literalinclude:: ../../snippets/gemm_palette.out
   :language: text
   :caption: output

See :doc:`/instrument` ("Palettes: a format per neuron") for assigning
per-neuron or per-channel palettes across an entire model via recipes.

.. note::

   **Palette performance:** On CUDA, palette GEMMs run within ~1.1× of their
   single-format counterparts (1.2–1.8× on Apple GPUs). On CPU, ``BinaryK``
   palettes under ``RNE`` use specialized SIMD vector tiles (grouped by palette
   entry), costing 1.0–1.6× on 1 Ryzen thread (1.0–2.4× with
   ``carrier_rounding=RO``; 1.0–1.8× on 16 threads) versus 9–25× in the scalar
   loop (``dev/benchmarks/timing/cpu_palette_gemm.py``):

   ============================  ==========  ==========  ==========  ===========
   Map granularity               one entry   per row     per column  per element
   ============================  ==========  ==========  ==========  ===========
   nearest step                  1.0–1.1×    1.1–1.2×    1.4–1.5×    1.5–1.6×
   ``carrier_rounding=RO``       1.0–1.1×    1.1–1.3×    1.3–1.6×    2.2–2.4×
   ============================  ==========  ==========  ==========  ===========

A format for every element
~~~~~~~~~~~~~~~~~~~~~~~~~~

With a dense ``[M, N]`` (or batched ``[B, M, N]``) map, every output element
independently selects its own format—ideal for sensitivity studies or hardware
precision-assignment searches. When both ``mul`` and ``acc`` hold palettes of
equal length, entry ``i`` pairs ``mul[i]`` with ``acc[i]``; a single format in
one slot pairs with every entry of the other slot's palette.

The snippet below chooses the narrowest of eight ``BinaryK`` formats (3 to 24
bits of precision) that keeps each of 20 output elements within 0.1% of the
exact dot product, runs all 20 in one palette GEMM, and verifies bit-identical
agreement with single-format GEMMs:

.. literalinclude:: ../../snippets/gemm_palette_elements.py
   :language: python
   :caption: docs/snippets/gemm_palette_elements.py

.. literalinclude:: ../../snippets/gemm_palette_elements.out
   :language: text
   :caption: output
