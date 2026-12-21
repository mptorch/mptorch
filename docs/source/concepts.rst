Formats and rounding
====================

This guide covers the foundations used throughout MPTorch:

- how MPTorch simulates narrow arithmetic using IEEE 754 carriers;
- the five number format families—four scalar families and shared-scale block
  formats;
- the nine rounding modes, including IEEE P3109 stochastic rounding;
- carrier bounds, storage dtypes, and Apple GPU (MPS) behavior.

.. list-table:: Format families at a glance
   :header-rows: 1
   :widths: 18 34 48

   * - Family
     - Structure
     - Typical use
   * - :class:`~mptorch.BinaryK`
     - IEEE P3109 binary floats (*K* bits, *P* precision bits)
     - FP8 / FP6 / FP4, P3109 formats, custom-bias floats
   * - :class:`~mptorch.OCPFloat`
     - Exact OCP OFP8 / MXFP6 / MXFP4 formats (``OFP8_E4M3``, ``OFP8_E5M2``, ``OCP_E2M3``, ``OCP_E3M2``, ``OCP_E2M1``)
     - Exact OCP rev 1.0 / MX v1.0 elementwise, pointwise, and scaled quantization
   * - :class:`~mptorch.SuperFP`
     - Mantissa in top binades; powers of two below
     - Ultra-wide dynamic range at narrow bit widths
   * - :class:`~mptorch.FixedPoint`
     - Uniform grid :math:`k \cdot 2^{-\text{fl}}`
     - Integer/fixed-point inference and training
   * - :class:`~mptorch.BlockFormat`
     - Narrow element codes sharing one scale per block or 2D tile
     - OCP MX formats, NVIDIA NVFP4, block floating point

Every code block on this page is a runnable script shown alongside its captured
output.

The simulation model
--------------------

MPTorch never computes natively *in* a narrow format. Instead, every arithmetic
step (a multiplication, addition, or activation) executes in a wider IEEE 754
binary float called the **carrier** (``binary32`` or ``binary64``). Its result
is then **rounded** to the target format :math:`F` using a rounding mode
:math:`\circ`:

.. math::

   \tilde{x} = Q_{F,\circ}(x).

For an elementwise operation—such as quantizing a weight tensor—that single
rounding is the entire operation (see :doc:`quantizers`). Inside a *reduction*
such as a dot product, intermediate values can also be rounded. MPTorch's
kernels let you choose which intermediates are rounded and to which formats
(see :doc:`kernels/index`). For example, one output element of a matrix product
can follow:

.. math::

   c_{ij} = \sum_{k} a_{ik}\, b_{kj}
   \quad\longrightarrow\quad
   s_{k} = Q_{\text{acc}}\big(s_{k-1} + Q_{\text{mul}}(a_{ik} b_{kj})\big).

Because the carrier (see Carriers_) has far greater precision and range than
most simulated formats, an elementwise cast always returns the exact, correctly
rounded value for any format the carrier can hold. Inside a reduction, each
product or sum undergoes two roundings: first to the carrier (to nearest), and
then to :math:`F`. That usually matches native hardware working directly in
:math:`F`. See :doc:`kernels/arithmetic` ("What the carrier rounds") for the
rare cases where double rounding occurs and how ``carrier_rounding=RoundMode.RO``
eliminates it.

BinaryK: the IEEE P3109 formats
-------------------------------

:class:`~mptorch.BinaryK` implements the ``binaryK`` family of binary
floating-point formats from IEEE P3109 draft standard for arithmetic formats 
for machine learning (see for instance `Fitzgibbon, Wintersteiger and Sarnoff
<https://arxiv.org/abs/2606.04028>`__).

P3109 defines each format by four parameters:

- bit width :math:`K`;
- precision :math:`P` (including the implicit leading bit);
- signedness (``is_signed``: signed ``s`` or unsigned ``u``);
- domain (``domain``: extended ``e`` with infinities, or finite ``f`` without
  them).

Formats are named directly from these four parameters. For example,
``Binary8p4se`` is an 8-bit signed float with 4 bits of precision in the
extended domain, and ``Binary8p4sf`` is its finite-domain twin.

Bit layout and values
~~~~~~~~~~~~~~~~~~~~~

Like an IEEE 754 float, a ``BinaryK`` value consists of a sign bit :math:`s`, a
biased exponent :math:`e` of :math:`E` bits, and a stored mantissa :math:`m` of
:math:`P - 1` bits (the :math:`P`-th precision bit is the implicit leading 1):

.. math::

   x = (-1)^s \cdot \Big(1 + \frac{m}{2^{P-1}}\Big) \cdot 2^{\,e - \text{bias}}
   \qquad (1 \le e \le 2^E - 1)

for **normal** numbers, and

.. math::

   x = (-1)^s \cdot \frac{m}{2^{P-1}} \cdot 2^{\,1 - \text{bias}}
   \qquad (e = 0)

for **subnormal** numbers, which fill the gap between zero and the smallest
normal with uniform spacing. You pass :math:`K` and :math:`P`, and the exponent
width follows automatically: :math:`E = K - P` for signed formats, or
:math:`E = K - P + 1` for unsigned formats (which have no sign bit).

Key numerical properties:

- **Binades and spacing.** A *binade* is the power-of-two interval
  :math:`[2^q, 2^{q+1})`. Each binade contains :math:`2^{P-1}` representable
  values spaced :math:`2^{q - P + 1}` apart (the *unit in the last place*, or
  ulp). Neighboring values differ by :math:`2^{-P}` to :math:`2^{1-P}` in
  relative terms—roughly 6–12% for :math:`P = 4` (E4M3's precision) and 12–25%
  for :math:`P = 3` (E5M2's). Rounding to nearest moves a value by at most half
  that spacing.
- **Largest finite value.** In P3109's extended domain (the default), the top
  code of the top binade encodes :math:`\infty`. For a signed format with
  :math:`P \ge 2`, the largest finite value is
  :math:`(2 - 2^{2-P}) \cdot 2^{\,2^E - 1 - \text{bias}}`. In the finite
  domain, that code is a finite number, giving
  :math:`(2 - 2^{1-P}) \cdot 2^{\,2^E - 1 - \text{bias}}`. You can query the
  exact value directly via :attr:`~mptorch.BinaryK.max_finite` (and
  :attr:`~mptorch.SuperFP.max_finite`). See `Relation to IEEE P3109`_ for
  unsigned formats and :math:`P \le 2`.
- **Smallest values.** The smallest normal is :math:`2^{1 - \text{bias}}`, and
  the smallest subnormal is :math:`2^{1 - \text{bias} - (P - 1)}`.
- **Default bias.** When ``bias`` is omitted, ``BinaryK`` uses P3109's
  midpoint bias :math:`2^{E-1}` (:math:`2^{K-P-1}` signed, :math:`2^{K-P}`
  unsigned), which places ``1.0`` at the middle non-negative code point. IEEE
  754 uses :math:`2^{E-1} - 1` (one smaller). Fixing the bias rather than the
  maximum exponent ensures that switching between extended and finite domains
  never shifts finite values. Pass ``bias=`` explicitly for non-P3109 layouts
  such as OCP E4M3 and E5M2.
- **Top exponent field.** Unlike IEEE 754—which reserves the entire top
  exponent field for infinities and NaNs—``BinaryK`` uses it for finite values.
  Consequently, a ``BinaryK`` format with IEEE 754's field widths and bias
  agrees with the IEEE format up to its largest finite value, then extends one
  extra binade further (see `The IEEE 754 dtypes are not P3109 formats`_).

Common format spellings
~~~~~~~~~~~~~~~~~~~~~~~

===========================  ============================================  ======  ======  ======
format                       spelling                                      E       P-1     bias
===========================  ============================================  ======  ======  ======
``Binary8p4se``              ``BinaryK(8, 4)``                             4       3       8
``Binary8p4sf``              ``BinaryK(8, 4, saturation=SAT_FINITE)``      4       3       8
``Binary8p3se``              ``BinaryK(8, 3)``                             5       2       16
``Binary6p3se``              ``BinaryK(6, 3)``                             3       2       4
E4M3's layout (OCP, NVIDIA)  ``BinaryK(8, 4, bias=7)``                     4       3       7
E5M2's layout (OCP, NVIDIA)  ``BinaryK(8, 3, bias=15)``                    5       2       15
float16's layout             ``BinaryK(16, 11, bias=15)``                  5       10      15
bfloat16's layout            ``BinaryK(16, 8, bias=127)``                  8       7       127
float32's layout             ``BinaryK(32, 24, bias=127)``                 8       23      127
===========================  ============================================  ======  ======  ======

The first four rows are exact IEEE P3109 formats. The last five match the bit
widths and biases of their namesakes, but still allocate special codes the
P3109 way:

- ``BinaryK(8, 4, bias=7)`` (also importable as ``mptorch.E4M3``) has the exact
  finite value set of OCP E4M3, differing only in special codes and overflow
  behavior.
- ``BinaryK(8, 3, bias=15)`` (``mptorch.E5M2``) and the three IEEE 754 rows
  extend one binade past their namesakes.

The MX block presets (see `Block formats`_) build on ``E4M3`` and ``E5M2``
while enforcing OCP's exact maximum values and NaN codes. For standalone
elementwise, pointwise, or scaled quantization with exact OCP OFP8 rev 1.0 and
MX v1.0 special codes and signed zeros, see `OCPFloat: exact OCP OFP8 and MX
element formats`_.

The script below checks P3109's 8-bit formats ``Binary8p4`` and ``Binary8p3``
in both extended and finite domains:

.. literalinclude:: ../snippets/formats_binaryK.py
   :language: python
   :caption: docs/snippets/formats_binaryK.py

.. literalinclude:: ../snippets/formats_binaryK.out
   :language: text
   :caption: output

Notice the final two lines: in :math:`[1, 2)`, ``Binary8p4`` has eight evenly
spaced values (:math:`1, 1.125, \dots, 1.875`). Under round-to-nearest-even,
ties go to the even mantissa (:math:`1.0625 \to 1.0`, :math:`1.1875 \to 1.25`,
:math:`1.9375 \to 2.0`).

The IEEE 754 dtypes are not P3109 formats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``float16``, ``bfloat16``, and ``float32`` are not exactly representable as
P3109 formats—or as ``BinaryK`` formats with any bias—because the two standards
assign code points differently:

- **Top exponent field:** IEEE 754 reserves all :math:`2^{P-1}` codes of each
  sign in the top exponent field for :math:`\pm\infty` and NaNs. P3109 reserves
  at most one code per sign for :math:`\pm\infty` (only in the extended
  domain); all remaining codes are finite numbers.
- **Zero and NaN:** IEEE 754 has signed zeros (:math:`+0.0` and :math:`-0.0`).
  P3109 has a single unsigned zero, and uses the ``-0.0`` bit pattern as its
  sole NaN (for signed formats).
- **Default bias:** P3109's default bias (:math:`2^{E-1}`) is one larger than
  IEEE 754's (:math:`2^{E-1} - 1`).

Because of these differences, choosing a bias can align at most one end of the
range with an IEEE 754 dtype, and special values never match. For ``float16``:

.. list-table::
   :header-rows: 1

   * - format
     - largest finite value
     - smallest positive value
     - compared with float16's finite values
   * - float16
     - 65504
     - :math:`2^{-24}`
     - baseline
   * - ``BinaryK(16, 11, bias=15)``
     - 130944
     - :math:`2^{-24}`
     - all of float16, plus 1023 values in :math:`[2^{16}, 130944]`
   * - ``Binary16p11se`` (``BinaryK(16, 11)``)
     - 65472
     - :math:`2^{-25}`
     - all except 65504 (now :math:`+\infty`), plus 1024 values below :math:`2^{-14}`
   * - ``Binary16p11sf``
     - 65504
     - :math:`2^{-25}`
     - all of float16, plus 1024 values below :math:`2^{-14}`; no :math:`\pm\infty`

``bfloat16`` and ``float32`` behave identically:

- With the IEEE bias (127), ``BinaryK`` reaches one binade past the dtype
  (:math:`\approx 6.8 \times 10^{38}` instead of :math:`3.4 \times 10^{38}`),
  adding :math:`2^{P-1} - 1` extra values.
- With P3109's bias (128), ``Binary16p8`` and ``Binary32p24`` sacrifice the
  dtype's largest value to :math:`+\infty` in the extended domain (matching it
  in the finite domain) while adding :math:`2^{P-1}` values at the bottom (down
  to :math:`2^{-134}` and :math:`2^{-150}`).

The two OCP 8-bit formats compare the same way (and :doc:`tutorial` verifies
them exhaustively against PyTorch's float8 dtypes):

- **E5M2** follows IEEE 754's top-exponent convention, so
  ``BinaryK(8, 3, bias=15)`` has every finite value of E5M2 (up to 57344) plus
  one extra binade (65536, 81920, 98304, and 114688 under ``SAT_FINITE``).
- **E4M3** uses its top exponent field for finite numbers just like P3109, so
  ``BinaryK(8, 4, bias=7)`` has E4M3's exact finite values up to 448. Only
  overflow behavior differs: PyTorch's ``torch.float8_e4m3fn`` saturates all
  overflows (including infinities) to :math:`\pm 448`. ``BinaryK(8, 4, bias=7)``
  matches that under ``SAT_FINITE`` in the extended domain
  (``domain=Domain.EXTENDED``; except that zero is always :math:`+0.0`), while
  returning :math:`\pm\infty` under ``SAT_NONE``,
  clamping only finite overflows under ``SAT_PROPAGATE``, and clamping to
  :math:`\pm 480` under ``SAT_FINITE``.

.. note::

   Two practical consequences follow from these layout differences:

   1. Quantizing to a dtype-layout row is not identical to casting to that
      PyTorch dtype: values in the extra top binade remain finite, and
      :math:`-0.0` becomes :math:`+0.0`.
   2. Range checks warn when these extra binades outrun the carrier or storage
      dtype—for example, ``BinaryK(16, 8, bias=127)`` and
      ``BinaryK(32, 24, bias=127)`` outrun ``binary32`` at the top, while
      ``Binary16p8`` and ``Binary32p24`` outrun ``binary32`` at the bottom
      (see `What the carrier can hold`_). ``float64`` tensors hold all four.

Subnormals, saturation and sign
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two enums control behavior at the extremes of a format's range. Both live on
the format object, so different formats in the same operation can use different
policies.

**Bottom of the range (:class:`~mptorch.SubnormalsMode`):**

``SUBNORMALS``
   Gradual underflow (the default, matching IEEE 754 and P3109). Exponent code
   0 encodes subnormal values down to :math:`2^{1 - \text{bias} - (P - 1)}`.
``NORMALS``
   No subnormals (outside P3109). Exponent code 0 encodes only zero, so the
   smallest positive value is the smallest normal, :math:`2^{1 - \text{bias}}`.
``EXTENDED_NORMALS``
   No subnormals (outside P3109). Exponent code 0 encodes one additional binade
   of normal numbers above :math:`2^{-\text{bias}}`. Its mantissa-zero code
   remains zero (and NaN when signed), so the smallest positive value is
   :math:`(1 + 2^{1-P})\, 2^{-\text{bias}}`.

Below the format's smallest positive value :math:`x_{\min}`, all three modes
behave identically: the rounding mode selects between ``0`` and :math:`x_{\min}`
(see `Relation to IEEE P3109`_). A value flushes to zero only when the rounding
mode dictates it—for example, under round-to-nearest when it is closer to zero
than to :math:`x_{\min}`.

**Top of the range (:class:`~mptorch.SaturationMode` and :class:`~mptorch.Domain`):**

P3109 separates two choices at the top of the range, and MPTorch takes them
apart as P3109 does: the **domain** (:class:`~mptorch.Domain`, whether the top
code encodes :math:`\pm\infty` or a finite value, and so what ``max_finite``
is) and the **saturation mode** (:class:`~mptorch.SaturationMode`, what happens
on overflow). A format given no domain takes its mode's default: finite for
``SAT_FINITE``, extended otherwise.

``SAT_FINITE``
   P3109 ``SatFinite``: all overflows—including infinite inputs—clamp to
   ``max_finite``, so outputs never contain infinities; NaNs pass through. In
   the finite domain (its default) the top mantissa code is a finite number;
   in the extended domain the infinity codes stay reserved, so ``max_finite``
   is the one ``SAT_PROPAGATE`` and ``SAT_NONE`` have.
``SAT_PROPAGATE``
   P3109 ``SatPropagate``. Finite inputs that overflow (or round onto the
   reserved infinity code, like ``480`` below) clamp to ``max_finite``, while
   infinite inputs stay infinite. A finite-domain format has no infinity, and
   there P3109's ``SatPropagate`` clamps infinite inputs too, which is
   ``SAT_FINITE`` exactly: such a format is stored as ``SAT_FINITE``.
``SAT_NONE``
   P3109 ``SatNone`` (the default, in the extended domain). A value that rounds
   past ``max_finite`` becomes :math:`\pm\infty` in the extended domain, or the
   carrier's default quiet NaN (carrying the sign of the infinity it replaces) in
   the finite domain, unless it was rounded toward zero: ``RZ``, ``RD`` on a
   positive value and ``RU`` on a negative one give :math:`\pm` ``max_finite``
   instead, as in IEEE 754 (P3109's interim report v4.1, section 4.7.5). P3109
   rounds *before* testing overflow, so under round-to-nearest a value just
   past ``max_finite`` that rounds back onto it stays finite. Infinite inputs
   stay infinite in the extended domain and become quiet NaN of the same sign
   in the finite domain, in every rounding mode.

``BinaryK`` and ``SuperFP`` take the pair as ``saturation=`` and ``domain=``;
``BinaryK(8, 4, saturation=SAT_FINITE, domain=Domain.EXTENDED)`` is
``Binary8p4se`` saturating at 224, and naming a mode's default domain spells
the same format as leaving it out. The flat functions take the same pair, as
``saturation_mode`` and ``domain`` (and ``acc_domain``, ``outer_domain``, ...
beside each GEMM format's saturation mode). The kernels receive the two as one
integer per format.

.. literalinclude:: ../snippets/formats_modes.py
   :language: python
   :caption: docs/snippets/formats_modes.py

.. literalinclude:: ../snippets/formats_modes.out
   :language: text
   :caption: output

**Unsigned formats (``is_signed=False``):**

Removing the sign bit turns negative inputs to zero and gives the freed bit to
the exponent field. In the snippet's last line, unsigned ``BinaryK(8, 4)``
(``Binary8p4ue``) has 5 exponent bits and default bias :math:`2^{K-P} = 16`,
compared with 4 exponent bits and bias 8 for signed ``Binary8p4se``. Its normal
exponents span :math:`[-15, 15]` instead of :math:`[-7, 7]`, raising
``max_finite`` from 224 to :math:`1.625 \cdot 2^{15} = 53248` (an unsigned
format reserves its top two codes for :math:`+\infty` and NaN). The extra bit
expands range without adding precision: around 3000, consecutive values are 256
apart, so ``3000`` rounds to ``3072``.

Relation to IEEE P3109
~~~~~~~~~~~~~~~~~~~~~~

Every parameter and mode in IEEE P3109 maps directly to an MPTorch argument or
enum. A ``BinaryK(K, P)`` with default options is the signed extended-domain
P3109 format ``Binary<K>p<P>se`` for every width the standard defines:

.. list-table::
   :header-rows: 1

   * - IEEE P3109
     - MPTorch
   * - bit width :math:`K`, precision :math:`P`, signedness
     - ``BinaryK(K, P, is_signed=...)``
   * - extended / finite domain
     - ``domain=Domain.EXTENDED`` / ``Domain.FINITE``
   * - exponent bias (:math:`2^{K-P-1}` signed, :math:`2^{K-P}` unsigned)
     - default ``bias``
   * - ``SatNone``, ``SatPropagate``, ``SatFinite``
     - ``SAT_NONE``, ``SAT_PROPAGATE``, ``SAT_FINITE``
   * - ``NearestTiesToEven``, ``NearestTiesToAway``
     - ``RoundMode.RNE``, ``RoundMode.RNA``
   * - ``TowardPositive``, ``TowardNegative``, ``TowardZero``
     - ``RoundMode.RU``, ``RoundMode.RD``, ``RoundMode.RZ``
   * - ``ToOdd``
     - ``RoundMode.RO``
   * - ``StochasticA``, ``StochasticB``, ``StochasticC`` (:math:`N` bits)
     - ``RoundMode.SR`` (``SR_A``), ``SR_B``, ``SR_C`` with ``prng_bits=N``

**Reserved codes at the top.** The top binade contains :math:`2^{P-1}` codes:

- A signed extended format reserves the top code for :math:`+\infty`; a finite
  format reserves none.
- An unsigned format reserves the top code for NaN, and (in the extended
  domain) the code below it for :math:`+\infty`.

``max_finite`` is the highest unreserved code (224 for ``Binary8p4se``, 240 for
``Binary8p4sf``, 53248 for ``Binary8p4ue``). When :math:`P \le 2`, reserved
codes can consume one or two full binades, lowering ``max_finite`` accordingly.

**How MPTorch extends or differs from P3109:**

1. **Extensions beyond the standard.** MPTorch adds three features not in
   P3109: custom ``bias`` values (used for OCP E4M3/E5M2 and IEEE-like
   layouts), the ``NORMALS`` and ``EXTENDED_NORMALS`` subnormal modes, and
   bit widths below P3109's minimum (:math:`K \ge 3`). Like P3109, MPTorch
   rejects :math:`P = K` for signed formats because no exponent bits remain.
2. **Value simulation rather than bit encodings.** Because results live in the
   carrier rather than as packed P3109 bit patterns, NaN inputs retain their
   payloads instead of collapsing to one canonical code. For zero, however,
   MPTorch matches P3109's unsigned zero: every zero returned by a kernel is
   :math:`+0.0` (never :math:`-0.0`), for ``BinaryK``, ``SuperFP``, and
   ``FixedPoint`` alike. (By contrast, :class:`~mptorch.OCPFloat` supports
   ``preserve_neg_zero=True``—enabled on all five OCP presets—to preserve
   :math:`-0.0` per OFP8 rev 1.0 Table 2 and MX v1.0 Tables 4–5.)

**Rounding below :math:`x_{\min}`.** Let :math:`x_{\min}` be the format's
smallest positive value (:math:`2^{1-\text{bias}-(P-1)}` under ``SUBNORMALS``,
:math:`2^{1-\text{bias}}` under ``NORMALS``, or
:math:`(1 + 2^{1-P})\, 2^{-\text{bias}}` under ``EXTENDED_NORMALS``; with
:math:`P = 1`, ``EXTENDED_NORMALS`` has no values in its extra binade). For any
input :math:`0 < |x| < x_{\min}`, the two candidate magnitudes are ``0`` and
:math:`x_{\min}`:

- ``RNE`` and ``RNA`` pick the nearer candidate (on the exact tie
  :math:`|x| = x_{\min}/2`, ``RNE`` picks ``0`` and ``RNA`` picks
  :math:`x_{\min}`).
- ``RU``, ``RD``, and ``RZ`` pick the candidate in their direction.
- ``RO`` picks :math:`x_{\min}`.
- ``SR``, ``SR_B``, and ``SR_C`` pick :math:`x_{\min}` with probability
  :math:`|x| / x_{\min}`, discretized to ``prng_bits`` (see `Stochastic
  rounding`_).

.. note::

   **Verification against P3109:** ``tests/test_binaryk_quantize.py`` checks
   all six deterministic modes against `gfloat
   <https://github.com/graphcore-research/gfloat>`__ below the top of the
   range, and ``tests/test_binaryk_p3109.py`` checks both range boundaries
   directly against the paper's specification across 3- to 8-bit formats and
   wider ``binary64`` formats. You can inspect any format's full value table
   with ``dev/benchmarks/formats/binaryK_values.py --verify`` (and its
   ``superfp_values.py`` / ``fixedpoint_values.py`` siblings).

.. _ocp-float:

OCPFloat: exact OCP OFP8 and MX element formats
-----------------------------------------------

:class:`~mptorch.OCPFloat` models Open Compute Project floating-point formats
exactly—following `OFP8 rev 1.0 <https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1>`__
and the `OCP Microscaling (MX) v1.0 Specification
<https://opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>`__.
Unlike ``BinaryK`` (which follows IEEE P3109's single-NaN, unsigned-zero bit
assignment), ``OCPFloat`` parameterizes the top-binade reserved special codes
and signed-zero behavior directly:

- ``man_bits``, ``exp_bits``, ``bias``: signed binary float fields with IEEE
  subnormals (:math:`e = 0`).
- ``reserved_codes``: how many top-binade codes per sign are reserved for
  special values:

  - ``0``: all bit patterns are finite (``OCP_E2M3``, ``OCP_E3M2``,
    ``OCP_E2M1``).
  - ``1``: the single all-ones pattern per sign (``0x7F``/``0xFF`` for E4M3) is
    NaN, giving ``max_finite = 448.0`` with no infinities (``OFP8_E4M3``).
  - ``2**man_bits`` (e.g. ``4`` for E5M2): the entire top exponent field is
    reserved for :math:`\pm\infty` and NaNs, matching IEEE 754 and giving
    ``max_finite = 57344.0`` (``OFP8_E5M2``).

- ``saturation`` / ``domain``: same :class:`~mptorch.SaturationMode` and
  :class:`~mptorch.Domain` rules as ``BinaryK`` (finite presets default to
  ``SAT_FINITE`` / ``Domain.FINITE``; extended ``OFP8_E5M2`` defaults to
  ``SAT_NONE`` / ``Domain.EXTENDED``).
- ``preserve_neg_zero``: when ``True`` (set on all five presets), negative
  inputs that round to zero preserve :math:`-0.0` (matching OFP8 Table 2, MX
  v1.0 Tables 4–5, and ``torch.float8_e4m3fn`` / ``torch.float8_e5m2``); when
  ``False``, zeros normalize to :math:`+0.0`.

MPTorch exports all five standard presets directly from ``mptorch``:
``OFP8_E4M3``, ``OFP8_E5M2``, ``OCP_E2M3``, ``OCP_E3M2``, and ``OCP_E2M1``.
They work in :func:`~mptorch.quant.ocp_quantize`, :class:`~mptorch.quant.Quant`,
:class:`~mptorch.quant.ScaledQuant`, fused pointwise and PWL ops,
:class:`~mptorch.BlockFormat`, TorchInductor lowerings, and opt-in ``sm_89+``
Tensor Core GEMMs (``FusedMac(None, tensor_core=True)``) across CPU, CUDA, and
MPS. Conformance against `gfloat
<https://github.com/graphcore-research/gfloat>`__ is verified in
``tests/test_ocp_gfloat.py``.

.. literalinclude:: ../snippets/formats_ocp.py
   :language: python
   :caption: docs/snippets/formats_ocp.py

.. literalinclude:: ../snippets/formats_ocp.out
   :language: text
   :caption: output

SuperFP: precision at the top, range below
------------------------------------------

:class:`~mptorch.SuperFP` is a second floating-point family designed for
quantities where dynamic range matters more than mantissa precision at small
magnitudes (introduced by Pun et al., *IEEE Embedded Systems Letters*, 2026).

A ``SuperFP`` format takes ``man_bits``, ``exp_bits``, ``normal_binades``, and
a required ``bias`` (there is no standard default). Only the top
:math:`b = \mathrm{normal\_binades}` binades carry a full mantissa. The
remaining :math:`n = (2^{\mathrm{exp\_bits}} - b)\, 2^{\mathrm{man\_bits}}`
codes—which an ordinary float would spend on mantissas in lower binades—are
repurposed into zero plus :math:`n - 1` consecutive powers of two called
**supernormals**. With :math:`e_{\max} = 2^{\mathrm{exp\_bits}} - 1 - \text{bias}`,
the value regions are:

.. math::

   \begin{aligned}
   \text{normal:}      &\quad [2^{\,e_{\max} - b + 1},\; 2^{\,e_{\max}+1}),
      && \text{full mantissa} \\
   \text{supernormal:} &\quad [2^{\,e_{\max} - b + 2 - n},\; 2^{\,e_{\max} - b + 1}),
      && \text{powers of two only} \\
   \text{underflow:}   &\quad \text{below that}, && \text{zero or smallest supernormal}
   \end{aligned}

There are no subnormals. Zero, :math:`\pm\infty`, and NaN follow the same
P3109 code-point rules as ``BinaryK`` (an unsigned format therefore has a
``max_finite`` one code below its signed counterpart, and formats whose normal
binades leave no room for finite values are rejected).

For example, the 6-bit format E3M2B4 from Pun et al. is
``SuperFP(man_bits=2, exp_bits=3, normal_binades=4, bias=7)``. Its four normal
binades span :math:`2^{-3}` to ``1.5`` (with ``1.75``'s code reserved for
:math:`+\infty`), and its 15 supernormals reach down to :math:`2^{-18}`.

In the supernormal region, values round between adjacent powers of two
:math:`2^e` and :math:`2^{e+1}`. Under ``RNE``, the midpoint is
:math:`1.5 \cdot 2^e` and ties go to the power of two with an even exponent
(:math:`1.5 \to 1`, :math:`3 \to 4`). Below the smallest supernormal, rounding
chooses between zero and that smallest supernormal just as in ``BinaryK``.

.. literalinclude:: ../snippets/formats_superfp.py
   :language: python
   :caption: docs/snippets/formats_superfp.py

.. literalinclude:: ../snippets/formats_superfp.out
   :language: text
   :caption: output

In the same 8 bits as E4M3, this ``SuperFP`` format reaches down to
:math:`2^{-104}` instead of :math:`2^{-9}`, at the cost of keeping a full
mantissa only in its top two binades.

.. _fixed-point:

FixedPoint: one step across the range
-------------------------------------

:class:`~mptorch.FixedPoint` represents uniformly spaced numbers following
`Gupta et al., Deep Learning with Limited Numerical Precision
<https://arxiv.org/abs/1502.02551>`__. A ``wl``-bit integer :math:`k` is scaled
by a fixed step :math:`2^{-\text{fl}}`, giving :math:`x = k \cdot 2^{-\text{fl}}`.
There is no exponent field, so spacing is identical near zero and at the top of
the range. With :math:`n` magnitude bits (``wl - 1`` signed, ``wl`` unsigned),
the representable range is:

.. math::

   \begin{aligned}
   \text{two's complement (default):} &\quad
      [-2^{\,n-\text{fl}},\; 2^{\,n-\text{fl}} - 2^{-\text{fl}}] \\
   \text{symmetric:} &\quad
      [-(2^{\,n-\text{fl}} - 2^{-\text{fl}}),\; 2^{\,n-\text{fl}} - 2^{-\text{fl}}] \\
   \text{unsigned:} &\quad [0,\; 2^{\,n-\text{fl}} - 2^{-\text{fl}}]
   \end{aligned}

``fl`` can be any integer: negative for steps larger than 1, or greater than
``wl`` for purely fractional formats.

Key behaviors:

- **Rounding & ties.** All nine rounding modes apply (`Rounding modes`_). Under
  ``RNE``, ties go to the even integer code. Below one step, rounding picks
  between zero and :math:`2^{-\text{fl}}`. Under stochastic rounding, random
  bits sit directly below the step so probabilities are exact for every
  ``prng_bits`` (with ``prng_bits=0``, ``SR`` reduces to ``RZ``).
- **Saturation & special values.** Because fixed-point words have no infinity
  code, overflows and infinite inputs always saturate to the range endpoints
  (there is no ``saturation`` parameter). NaNs pass through, negative inputs to
  unsigned formats clamp to zero, and zero is always :math:`+0.0`.
- **Matrix products & block floating point.** Fixed-point formats work in
  ``SplitMac`` and ``FusedMac`` with exact summation and optional modular
  wrap-around (:doc:`kernels/arithmetic`, "Fixed-point macs"), and as block
  elements for block floating point (`Block floating point`_).

.. literalinclude:: ../snippets/formats_fixedpoint.py
   :language: python
   :caption: docs/snippets/formats_fixedpoint.py

.. literalinclude:: ../snippets/formats_fixedpoint.out
   :language: text
   :caption: output

Carrier and storage bounds for FixedPoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because fixed-point formats saturate onto their exact endpoints, endpoints the
carrier cannot represent raise ``ValueError`` rather than warning. In
``binary32`` (with ``binary64`` limits in parentheses):

- **Precision:** At most 24 (53) magnitude bits—and for elementwise quantizers,
  ``mag_bits + prng_bits <= 24`` (53). (A fixed-point GEMM's accumulate format
  can be wider; see :doc:`kernels/arithmetic`, "Fixed-point macs".)
- **Range ends:** Both ends must fit the carrier: :math:`n - \text{fl} \le 127`
  (1023) for two's complement, or :math:`n - 1 - \text{fl} \le 127` (1023) for
  symmetric and unsigned formats.
- **Floor:** The largest value must be at least the carrier's smallest normal,
  :math:`2^{-126}` (:math:`2^{-1022}`), or the call raises. A step finer than
  :math:`2^{-125}` (:math:`2^{-1021}`) warns that values near zero may round
  inaccurately.

When storing results into a narrower dtype (``float16``/``bfloat16``, or
``float32`` under ``carrier=torch.float64``):

- For **elementwise quantizers**, an endpoint past the dtype's maximum or a
  maximum not representable in the dtype warns; a maximum below the dtype's
  smallest positive value raises.
- For **matrix products**, an accumulate format wider than the output dtype
  computes into ``float64`` and requires an explicit ``output_quant`` in a
  layer's forward pass. Otherwise, exceeding the dtype's max or finest step
  warns, and a maximum below the dtype's smallest positive value raises.

.. _block-formats:

Block formats
-------------

``BinaryK`` and ``SuperFP`` store an exponent for every single element. A
**block format** amortizes that exponent by sharing one **scale** across a
block of consecutive elements (or a 2D tile) while storing elements as narrow
codes. This lets 4-bit elements span the full dynamic range of a ``float32``
tensor, one block at a time.

:class:`~mptorch.BlockFormat` implements the `OCP Microscaling Formats (MX)
v1.0 Specification
<https://opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>`__
(evaluated by `Rouhani et al. <https://arxiv.org/abs/2310.10537>`__), NVIDIA's
NVFP4 (`Pretraining Large Language Models with NVFP4
<https://arxiv.org/abs/2509.25149>`__), and block floating point.

A ``BlockFormat`` combines three components:

- an **element format** (:class:`~mptorch.BinaryK`, :class:`~mptorch.OCPFloat`,
  :class:`~mptorch.SuperFP`, or signed symmetric :class:`~mptorch.FixedPoint`);
- a **scale format** (:class:`~mptorch.BinaryK`, :class:`~mptorch.SuperFP`, or
  ``None``);
- a **block size** (``block_size`` elements along the *packed* axis, plus
  optional ``block_rows`` for 2D tiles).

Element :math:`i` of block :math:`\kappa` represents:

.. math::

   x_i \;\approx\; e_i\, \sigma_\kappa ,

where :math:`e_i` is the decoded element value and :math:`\sigma_\kappa` is the
block's scale. In the OCP MX formats, the scale format is ``E8M0``—an 8-bit
unsigned power of two :math:`\sigma_\kappa = 2^{X_\kappa}` with
:math:`-127 \le X_\kappa \le 127` (code 255 is NaN)—which covers ``float32``'s
entire exponent range on its own.

The equations below describe ``binary32`` arithmetic (the default for
``float32``, ``float16``, and ``bfloat16`` tensors). On ``float64`` tensors or
with ``carrier=torch.float64``, the same steps run in ``binary64`` (see
Carriers_).

Tensor scales
~~~~~~~~~~~~~

A scale format with a mantissa—such as NVFP4's ``E4M3`` or a ``SuperFP``—tracks
each block's maximum more accurately than a power of two, but spans a narrower
range (``E4M3`` runs from :math:`2^{-9}` to 448). To cover full ``float32``
range, such formats add a second level of scaling: a single carrier-precision
**tensor scale** :math:`S_t` shared across the entire tensor:

.. math::

   \sigma_\kappa = s_\kappa\, S_t ,

where :math:`s_\kappa` is the block's decoded scale code. :math:`S_t` is stored
once on :class:`~mptorch.quant.BlockPacked` (as ``tensor_scale``), adding
negligible storage overhead.

Whether a ``BlockFormat`` has a tensor scale is determined automatically by its
``scale`` format:

- **Power-of-two scale (``scale.P == 1``, e.g., MX presets):** Block scale
  only. Passing ``tensor_scale=`` raises an error.
- **Scale with a mantissa (e.g., NVFP4's E4M3 or SuperFP):** Block scale plus
  tensor scale. Pass ``tensor_scale=1.0`` to disable tensor-level rescaling.
- **No scale (``scale=None``):** Stores raw unscaled element codes.

Tensor-only scaling without block scales is not a ``BlockFormat`` (use
:class:`~mptorch.quant.ScaledQuant` instead).

The presets
~~~~~~~~~~~

MPTorch exports five of the six OCP MX v1.0 formats, NVIDIA's ``NVFP4``, and
the :func:`~mptorch.bfp` helper for block floating point:

==============  ================  ===========  ============  =====  ===============  =============
preset          element           block scale  tensor scale  block  largest element  bytes/element
==============  ================  ===========  ============  =====  ===============  =============
``MXFP8_E4M3``  E4M3              E8M0         none          32     448              1.031
``MXFP8_E5M2``  E5M2              E8M0         none          32     57344            1.031
``MXFP6_E2M3``  E2M3              E8M0         none          32     7.5              0.781
``MXFP6_E3M2``  E3M2              E8M0         none          32     28               0.781
``MXFP4_E2M1``  E2M1              E8M0         none          32     6                0.531
``NVFP4``       E2M1              E4M3         float32       16     6                0.562
``bfp(8)``      FixedPoint(8, 6)  E8M0         none          16     1.984375         1.062
``bfp(8, 32)``  FixedPoint(8, 6)  E8M0         none          32     1.984375         1.031
==============  ================  ===========  ============  =====  ===============  =============

"Largest element" is ``elem_max``. The ``bfp`` rows use symmetric fixed-point
elements (``FixedPoint(8, 6, symmetric=True)``). OCP's sixth format, MXINT8,
uses two's complement integers; ``bfp(8, 32)`` matches every MXINT8 value
except :math:`-2`, so MPTorch does not define a separate MXINT8 preset. All MX
and NVFP4 element presets use OCP's IEEE 754 biases (one below P3109's default)
together with OCP's ``elem_max`` and ``nan_code`` / ``inf_code``.

.. _scale-rounding:

How a block is quantized
~~~~~~~~~~~~~~~~~~~~~~~~

Quantizing a block chooses one scale :math:`s` from the scale format and then
rounds each scaled element :math:`x_i / s` to the element format, producing
decoded values :math:`\hat{x}_i = e_i\, s`. Once :math:`s` is fixed, the
element codes are completely determined—so choosing :math:`s` is the central
design decision.

The scale a block asks for
^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`a = \max_i |x_i|` be the block's largest finite magnitude and
``elem_max`` the largest representable element value (6 for E2M1, 448 for
E4M3). To place the block's largest value right at ``elem_max``, the ideal
scale is:

.. math::

   r = \frac{a}{\mathrm{elem\_max}} .

Usually :math:`r` falls between two adjacent representable scales
:math:`\lfloor r \rfloor` and :math:`\lceil r \rceil` (two adjacent powers of
two for E8M0). Each candidate has a trade-off:

- **Rounding down (:math:`s = \lfloor r \rfloor`):** The largest element lands
  at :math:`\mathrm{elem\_max} \cdot r / \lfloor r \rfloor > \mathrm{elem\_max}`
  and clips to ``elem_max``, decoding too low by the factor
  :math:`\lfloor r \rfloor / r`.
- **Rounding up (:math:`s = \lceil r \rceil`):** No element clips, but the
  quantization grid becomes coarser by :math:`\lceil r \rceil / r`, increasing
  rounding error across all other elements and flushing small values to zero
  sooner.

For example, consider an MXFP4 block whose largest magnitude is ``3.8``. Its
ideal scale is :math:`r = 3.8 / 6 \approx 0.63`, between ``1/2`` and ``1``:

- With scale ``1/2``, ``3.8`` scales to ``7.6``, clips to ``6``, and decodes as
  ``3.0`` (21% low).
- With scale ``1``, ``3.8`` rounds to ``4`` and decodes as ``4.0`` (5% high),
  but the grid is twice as coarse: ``0.3`` decodes as ``0.5`` instead of
  ``0.25``, and anything below ``0.25`` flushes to zero.

The four rules: one dividing line each
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``BlockFormat(..., scale_rounding=)`` selects one of seven rules in
:class:`~mptorch.ScaleRounding`. Four rules pick between
:math:`\lfloor r \rfloor` and :math:`\lceil r \rceil` using the ratio

.. math::

   \rho = \frac{r}{\lfloor r \rfloor} ,

which measures how far past ``elem_max`` the lower candidate would push the
largest element (:math:`\rho = 1` means no clipping; for powers of two,
:math:`1 \le \rho < 2`). Each rule sets a dividing line :math:`\theta`: blocks
with :math:`\rho` below :math:`\theta` keep the finer lower scale, while blocks
above :math:`\theta` switch to the upper scale.

Here is how the four rules classify four MXFP4 blocks whose ideal scales all
lie between ``1/2`` and ``1``:

.. list-table::
   :header-rows: 1
   :widths: 16 12 10 18 9 13 9 13

   * - largest magnitude :math:`a`
     - :math:`r = a / 6`
     - :math:`\rho`
     - scaled max under 1/2
     - ``UP``
     - ``SELECTIVE``
     - ``OCP``
     - ``NEAREST``
   * - 3.1
     - 0.52
     - 1.03
     - 6.2
     - 1
     - 1/2
     - 1/2
     - 1/2
   * - 3.6
     - 0.60
     - 1.20
     - 7.2
     - 1
     - 1
     - 1/2
     - 1/2
   * - 4.2
     - 0.70
     - 1.40
     - 8.4
     - 1
     - 1
     - 1
     - 1/2
   * - 5.0
     - 0.83
     - 1.67
     - 10.0
     - 1
     - 1
     - 1
     - 1

Comparing the four rules (with concrete E2M1 / E8M0 numbers on the right):

.. list-table::
   :header-rows: 1
   :widths: 14 38 12 14 22

   * - rule
     - chooses :math:`\lceil r \rceil` when
     - :math:`\theta` (E2M1)
     - scaled max lands in
     - clipping behavior
   * - ``UP``
     - :math:`r` is not already a scale value
     - 1
     - :math:`(3, 6]`
     - never clips
   * - ``SELECTIVE``
     - ``NEAREST`` does, or lower scale pushes max above :math:`T`
     - 7/6
     - :math:`(3.5, 7]`
     - clips no further than normal rounding
   * - ``OCP``
     - lower scale pushes max past element's top binade
     - 4/3
     - :math:`[4, 8)`
     - clips above 7 (up to 25% low)
   * - ``NEAREST``
     - :math:`r` is closer to :math:`\lceil r \rceil`
     - 3/2
     - :math:`[4.5, 9]`
     - clips above 7 (up to 33% low)

Each rule in detail:

``OCP``
   The conversion from OCP MX v1.0 (Section 6.3), available for power-of-two
   scales only:

   .. math::

      s = 2^{\lfloor \log_2 a \rfloor - e_{\max}}, \qquad
      e_{\max} = \lfloor \log_2(\mathrm{elem\_max}) \rfloor .

   It uses only the exponent of :math:`a` (no division), placing the largest
   element in the element format's top binade :math:`[2^{e_{\max}}, 2^{e_{\max}+1})`.
   Its dividing line is :math:`2^{e_{\max}+1} / \mathrm{elem\_max}` (4/3 for
   E2M1, 8/7 for E4M3).

``NEAREST``
   Rounds :math:`r` to nearest (ties to even) in the scale format—the rule used
   by NVFP4 (`arXiv:2509.25149 <https://arxiv.org/abs/2509.25149>`__, Appendix
   B.2). For E4M3's normal values, adjacent scales differ by at most 1.125×, so
   clipping is negligible. Between powers of two, however, ``NEAREST`` can clip
   the largest element by up to 33%.

``UP``
   Always chooses :math:`\lceil r \rceil` so no element ever clips—used by
   NVIDIA's `MXFP8 pretraining recipe <https://arxiv.org/abs/2506.08027>`__
   (Section 3.3, Algorithm 1) to avoid training instabilities caused by clipped
   outliers. The trade-off is a grid up to 2× coarser for power-of-two scales,
   even when an element between 6 and 7 in E2M1 would have rounded to 6 anyway.

``SELECTIVE``
   MPTorch's hybrid of ``NEAREST`` and ``UP``. Define :math:`T` as ``elem_max``
   plus half the spacing above it (7 for E2M1, where the next hypothetical
   value would be 8). Values landing in :math:`[6, 7]` would round to 6 even
   without saturation, so clipping them loses nothing. ``SELECTIVE`` keeps
   ``NEAREST``'s choice whenever the scaled maximum stays at or below
   :math:`T`, and switches to :math:`\lceil r \rceil` otherwise.

Every rule clamps its result into the scale format's valid codes, and an
all-zero block gets the smallest scale (code 0 for E8M0).

When ``scale_rounding`` is omitted, ``BlockFormat`` picks the natural default
for the scale format: ``OCP`` for power-of-two scales, ``NEAREST`` for
``BinaryK`` scales with a mantissa, and ``SELECTIVE`` for ``SuperFP`` scales
(whose lower range consists of powers of two). The active rule is exposed as
``fmt.scale_rule``, and formats compare by it.

Scales with a mantissa, and the tensor scale
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When the scale format has a mantissa (NVFP4's E4M3 or a ``SuperFP``), the ideal
block scale is measured relative to the tensor scale :math:`S_t`:

.. math::

   r = \frac{a}{\mathrm{elem\_max} \cdot S_t} .

The scale rule chooses :math:`s` from the scale format (clamped between its
smallest positive value :math:`s_{\min}` and ``scale_max``), and the effective
block scale is :math:`s \cdot S_t`.

By default, :math:`S_t` is computed from the tensor's largest finite magnitude:

.. math::

   S_t = \frac{\max|x|}{\mathrm{elem\_max} \cdot \mathrm{scale\_max}} ,

which equals :math:`\max|x| / (6 \cdot 448)` for NVFP4 (matching Appendix B.1
of the NVFP4 paper). Tensors with no nonzero finite elements get
:math:`S_t = 1`. Pass ``tensor_scale=`` to supply a fixed value instead.

Under the default :math:`S_t`, the largest block takes ``scale_max``, and any
block remains individually scaled while its maximum satisfies:

.. math::

   a \;\ge\; \max|x| \cdot \frac{s_{\min}}{\mathrm{scale\_max}} .

For E4M3 (:math:`s_{\min} = 2^{-9}`, ``scale_max`` = 448), blocks can be up to
:math:`448 \times 512 \approx 2.3 \times 10^5` times smaller than the tensor's
peak before bottoming out at :math:`s_{\min}`.

Because E4M3 scales are closely spaced in the normal range (at most 1.0625×
below :math:`r`), ``NEAREST`` and ``SELECTIVE`` agree on NVFP4 there, whereas
finer element formats like E2M3 or E4M3 benefit from ``SELECTIVE``.

Four Over Six
^^^^^^^^^^^^^

The four rules above always target ``elem_max`` using only :math:`a`. `Four
Over Six <https://arxiv.org/abs/2512.02010>`__ (Cook et al.) observes that
E2M1's top values (3, 4, 6) leave a wide gap between 67% and 100% of a block's
peak. Aiming the peak at ``4`` instead of ``6`` sacrifices ``6`` but places
``3`` at 75% of the peak, reducing error on blocks with many near-maximal
elements.

The three Four Over Six rules evaluate two candidate scales for each block:

1. ``NEAREST``'s scale (aiming the largest element at ``elem_max``, e.g., 6 for
   E2M1);
2. the scale nearest to :math:`r \cdot (\mathrm{elem\_max} / 2^{e_{\max}})`
   (1.5× higher for E2M1, aiming at 4; 1.875× for E2M3, aiming at 4 instead of
   7.5).

Each rule quantizes and decodes the block under both scales in the call's
rounding mode, compares their errors :math:`E^{(6)}` and :math:`E^{(4)}`, and
chooses the second scale only if :math:`E^{(4)} < E^{(6)}`:

- ``FOUR_OVER_SIX_MSE``: sum of squared errors
  :math:`\sum_i (\hat{x}^{(k)}_i - x_i)^2` (best for post-training quantization
  in Cook et al., Section 3.1).
- ``FOUR_OVER_SIX_MAE``: sum of absolute errors
  :math:`\sum_i |\hat{x}^{(k)}_i - x_i|` (best for pre-training in Appendix
  A.1).
- ``FOUR_OVER_SIX_ABS_MAX``: largest absolute error
  :math:`\max_i |\hat{x}^{(k)}_i - x_i|`.

For instance, on Cook et al.'s example block :math:`[10, 20, 30, 40]` (with
``tensor_scale=1``), ``NEAREST`` picks scale ``6.5`` and decodes
:math:`[9.75, 19.5, 26, 39]`, whereas Four Over Six picks scale ``10`` and
represents the block with zero error.

Important properties of Four Over Six in MPTorch:

- **Requires a mantissa scale.** Because E8M0 cannot represent scales 1.5×
  apart, Four Over Six raises on power-of-two scales (matching Section 5.2 of
  the paper).
- **Adjusted default tensor scale.** The default :math:`S_t` maps the tensor's
  largest block to ``top_scale`` (256 for E4M3 instead of 448) so that even the
  largest block can form a valid 1.5× candidate (384), following Appendix A.2.
- **Order-independent integer errors.** Element errors are truncated to
  multiples of :math:`2^{\lfloor \log_2 a \rfloor - 22}` and accumulated in
  integers, so CPU and GPU reductions always make identical choices—and square
  2D tiles make the same choice along either axis.
- **Stochastic rounding.** Both candidates share the same random draw per
  element (note: selecting the lower-error candidate reintroduces a slight
  bias, as discussed in Appendix A.3 of the paper).
- **Cost & 2D tiles.** Quantizing twice makes CPU ``block_quantize`` roughly
  2.0–2.2× slower than ``NEAREST``. For 2D tiles, the entire tile is evaluated
  as one block with one pair of candidate scales.

Rounding the elements
^^^^^^^^^^^^^^^^^^^^^

Once the block scale :math:`\sigma` is fixed (:math:`s`, or :math:`s\, S_t`),
each element is divided by :math:`\sigma` (exact for power-of-two scales,
rounded to the carrier for mantissa scales), cast to the element format in the
call's rounding mode under ``SaturationMode.SAT_FINITE``, and clamped to
``elem_max`` (unless ``overflow=True`` is set on the ``BlockFormat``, in which
case values overflowing ``elem_max`` encode to ``inf_code`` when set or
``nan_code`` for non-saturating MX encoding):

.. math::

   e_i = \operatorname{sign}(x_i) \cdot
         \min\!\big( |Q(x_i / \sigma)|,\ \mathrm{elem\_max} \big) .

The element format's own ``saturation`` field is ignored, and the element
rounding mode never affects scale selection. The clamp to ``elem_max`` is what
separates OCP presets from raw P3109 ``SAT_FINITE`` formats (for example,
``MXFP8_E4M3`` clamps to ``elem_max=448.0`` and reserves code ``0x7F`` for
NaN).

Decoding, and the special values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Decoding computes one carrier multiplication, :math:`\hat{x}_i = e_i\, \sigma`,
which is exact for all OCP MX formats. Special values follow three rules:

- **Infinities:** Saturate to ``elem_max``. With an E8M0 scale, the block gets
  scale :math:`2^{127}`. In ``binary32``, :math:`448 \cdot 2^{127}` overflows
  back to infinity (true for any format with ``elem_max >= 2``), whereas in
  ``binary64``—or for ``bfp`` where ``elem_max < 2``—the decoded value stays
  finite.
- **NaNs:** Stored as ``nan_code`` when the element format has one (E4M3,
  E5M2). Otherwise, the block's scale becomes the scale NaN code, causing the
  entire block (or 2D tile, up to 16,384 elements) to decode as NaN. With
  neither a ``nan_code`` nor a scale, NaN clamps to ``elem_max``.
- **Single zero:** MPTorch never writes or returns ``-0.0``; OCP's ``-0``
  element code decodes as ``+0.0``.

Quantizing twice
^^^^^^^^^^^^^^^^

Re-quantizing an already quantized block tensor is not always idempotent
because the second pass chooses new scales from the rounded values:

- With power-of-two scales, ``OCP``, ``UP``, and ``SELECTIVE`` are idempotent;
  ``NEAREST`` can shift a block downward if its largest element rounded down on
  the first pass.
- On ``NVFP4``, all rules are idempotent while block scales stay in E4M3's
  normal range (:math:`\ge 2^{-6}`), assuming the same ``tensor_scale`` is
  reused (recomputing the default ``tensor_scale`` from rounded values can
  shift block scales). Subnormal E4M3 scales or finer element formats (like
  E2M3) can shift values on a second pass.

The run
^^^^^^^

The snippet below demonstrates all seven scale rules—first on two single MXFP4
blocks (peaks 3.8 and 3.3), then over random Gaussian blocks, and finally
comparing Four Over Six on 1D blocks and 16×16 NVFP4 tiles:

.. literalinclude:: ../snippets/block_scale_rounding.py
   :language: python
   :caption: docs/snippets/block_scale_rounding.py

.. literalinclude:: ../snippets/block_scale_rounding.out
   :language: text
   :caption: output

SuperFP elements and scales
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using :class:`~mptorch.SuperFP` inside a ``BlockFormat`` replaces subnormals
with supernormal powers of two:

- **As an element format**, small elements in blocks with wide dynamic range
  survive where E2M1 would flush them to zero.
- **As a scale format**, an 8-bit ``SuperFP`` reaches far below E4M3's
  :math:`2^{-9}` in the same single byte.

``SuperFP`` scales behave as mantissa scales (with a per-tensor scale and
all-ones NaN code) and default to ``ScaleRounding.SELECTIVE``. Below a
``SuperFP`` scale's normal binades, scales are powers of two where ``NEAREST``
can clip by up to 33%—for instance, a ratio of ``0.35`` gets scale ``0.25``
under ``NEAREST`` (clipping an E2M1 peak from 8.4 to 6, 29% low) versus scale
``0.5`` under ``SELECTIVE`` (only 5% low).

.. literalinclude:: ../snippets/block_superfp.py
   :language: python
   :caption: docs/snippets/block_superfp.py

.. literalinclude:: ../snippets/block_superfp.out
   :language: text
   :caption: output

Like all other block operands, ``SuperFP`` elements must be at most 8 bits wide
to run in the block GEMM kernel (see :doc:`kernels/block`).

Block floating point
~~~~~~~~~~~~~~~~~~~~

Pairing a :class:`~mptorch.FixedPoint` element with a block scale produces
**block floating point**: integer elements sharing a block exponent.
:func:`~mptorch.bfp` builds the standard configuration—
``FixedPoint(bits, bits - 2, symmetric=True)`` with an ``E8M0`` scale—giving
uniform spacing :math:`2^{-(\text{bits} - 2)}` up to
:math:`2 - 2^{-(\text{bits} - 2)}` (so :math:`e_{\max} = 0` and ``OCP`` picks
scale :math:`2^{\lfloor \log_2 a \rfloor}`).

- **Signed and symmetric only.** Block element codes are sign-magnitude, so
  two's complement and unsigned ``FixedPoint`` elements raise ``ValueError``.
  Other ``fl`` values and any scale format (including E4M3) are supported.
- **Shared kernel implementation.** Internally, the kernels cast and decode
  fixed-point block elements via their equivalent 1-exponent-bit ``BinaryK``
  layout (bias :math:`2 - n + \text{fl}`), yielding exact agreement with
  :func:`~mptorch.quant.fixedpoint_quantize` in every deterministic and
  stochastic rounding mode.
- **Width & carrier limits.** ``bfp(2)`` through ``bfp(8)`` work in both block
  quantizers and the block GEMM; ``bfp(9)`` through ``bfp(16)`` support
  packing, unpacking, and fake quantization only. Elements follow the
  fixed-point carrier bounds (`FixedPoint: one step across the range`_).

.. literalinclude:: ../snippets/block_bfp.py
   :language: python
   :caption: docs/snippets/block_bfp.py

.. literalinclude:: ../snippets/block_bfp.out
   :language: text
   :caption: output

2D tiles
~~~~~~~~

Setting ``block_rows > 1`` shares one scale across a 2D **tile** of
``block_rows`` consecutive rows by ``block_size`` elements (rows run along the
axis immediately preceding the packed axis, never across batch dimensions).
Element storage layout is unchanged; only ``BlockPacked.scales`` shrinks to one
entry per tile row. Examples include NVIDIA's NVFP4 weight format
(``dataclasses.replace(NVFP4, block_rows=16)`` for 16×16 tiles) and
128×128 weight tiles with narrow quantized scales. (For DeepSeek-V3-style
128×128 tiles with unquantized ``float32`` scales, use
``ScaledQuant(OFP8_E4M3, granularity="block", block_size=(128, 128))``;
see :doc:`quantizers`.)

A **square** tile (``block_rows == block_size``) covers the exact same set of
elements along either matrix axis, so quantizing a weight matrix along rows or
columns produces identical values in every deterministic mode and under every
scale rule (including Four Over Six). One packed weight can therefore be reused
transposed in both the forward pass and the input-gradient backward pass (see
:doc:`kernels/block`, "Why the blocks run along K").

.. literalinclude:: ../snippets/block_tiles.py
   :language: python
   :caption: docs/snippets/block_tiles.py

.. literalinclude:: ../snippets/block_tiles.out
   :language: text
   :caption: output

Using block formats
~~~~~~~~~~~~~~~~~~~

Two companion guides cover block formats in practice:

- :doc:`quantizers` ("Block quantization and packed storage") documents
  ``block_quantize``, ``block_pack``, ``block_unpack``, and ``BlockQuant``.
- :doc:`kernels/block` documents ``block_matmul``, ``BlockMac``, Hadamard
  rotations, and IEEE P3109 block operations.

Rounding modes
--------------

Every quantizer and GEMM accepts a :class:`~mptorch.RoundMode`. Let
:math:`\lfloor x \rfloor_F` and :math:`\lceil x \rceil_F` denote the closest
representable values below and above :math:`x`
(:math:`\lfloor x \rfloor_F \le x \le \lceil x \rceil_F`):

========  ===================================  ==========================================================
mode      name                                 :math:`Q(x)`
========  ===================================  ==========================================================
``RNE``   round to nearest, ties to even       nearer of the two; ties go to even mantissa
``RNA``   round to nearest, ties away          nearer of the two; ties go away from zero
``RU``    round up (toward :math:`+\infty`)    :math:`\lceil x \rceil_F`
``RD``    round down (toward :math:`-\infty`)  :math:`\lfloor x \rfloor_F`
``RZ``    round toward zero (truncate)         :math:`\lfloor x \rfloor_F` if :math:`x > 0`, else :math:`\lceil x \rceil_F`
``RO``    round to odd                         :math:`x` if representable; else neighbor with odd mantissa
``SR``    stochastic rounding (StochasticA)    :math:`\lceil x \rceil_F` with prob. :math:`\Pr(\text{up})`, else :math:`\lfloor x \rfloor_F`
``SR_B``  stochastic rounding (StochasticB)    same, with midpoint-rounded probability (below)
``SR_C``  stochastic rounding (StochasticC)    same, with ties-to-even probability (below)
========  ===================================  ==========================================================

``RNE`` is the IEEE 754 default and unbiased on average. ``RZ`` truncates
cheaply in hardware but biases values toward zero. ``RO`` is designed for
two-step rounding: rounding to odd in the carrier before rounding to the final
format prevents *double rounding* (used by ``carrier_rounding=RoundMode.RO``;
see :doc:`kernels/arithmetic`, "What the carrier rounds").

.. literalinclude:: ../snippets/rounding_modes.py
   :language: python
   :caption: docs/snippets/rounding_modes.py

.. literalinclude:: ../snippets/rounding_modes.out
   :language: text
   :caption: output

Stochastic rounding
~~~~~~~~~~~~~~~~~~~

Stochastic rounding chooses the rounding direction randomly based on where
:math:`x` falls between its two neighbors. Letting
:math:`f = (x - \lfloor x \rfloor_F) / (\lceil x \rceil_F - \lfloor x \rfloor_F) \in [0, 1)`,
the ideal rule :math:`\Pr(\text{up}) = f` is unbiased:
:math:`\mathbb{E}[Q(x)] = x`.

IEEE P3109 defines three finite-randomness variants using :math:`N = \mathrm{prng\_bits}`
random bits. Let :math:`\eta` be the fractional position of :math:`|x|` between
its neighbors, :math:`R \in [0, 2^N)` a uniform integer, and
:math:`X = \eta 2^N`. The magnitude rounds away from zero when:

.. list-table::
   :header-rows: 1

   * - mode
     - P3109 name
     - rounds away iff
     - :math:`\Pr(\text{away})`
   * - ``SR`` (``SR_A``)
     - ``StochasticA``
     - :math:`\lfloor X \rfloor + R \ge 2^N`
     - :math:`\lfloor X \rfloor / 2^N`
   * - ``SR_B``
     - ``StochasticB``
     - :math:`\lfloor 2X \rfloor + 2R + 1 \ge 2^{N+1}`
     - :math:`\lfloor X + 1/2 \rfloor / 2^N`
   * - ``SR_C``
     - ``StochasticC``
     - :math:`\mathrm{RNITE}(X) + R \ge 2^N`
     - :math:`\mathrm{RNITE}(X) / 2^N`

Here ``RNITE`` rounds to the nearest integer, ties to even. ``StochasticA``
truncates the ideal probability to multiples of :math:`2^{-N}` (introducing a
slight bias toward zero), while ``StochasticB`` and ``StochasticC`` round the
probability to nearest and differ only on exact halves. All three converge to
:math:`\eta` as :math:`N` grows.

Key rules for ``prng_bits`` (set on the format, e.g.
``BinaryK(8, 4, prng_bits=8)``, or overridden via ``prng_bits=...`` on
:class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`, or
:class:`~mptorch.quant.BlockQuant`, and ignored by deterministic modes):

- **``prng_bits=0`` is deterministic and warns:** ``SR`` becomes ``RZ``,
  ``SR_B`` becomes ``RNA``, and ``SR_C`` rounds to nearest with ties toward
  zero. Pairing any stochastic mode with ``prng_bits=0`` emits a
  ``UserWarning`` on ``Quant``, ``ScaledQuant``, ``BlockQuant``, and MAC
  constructors so default presets are not accidentally used deterministically.
- **Carrier bit budget:** Mantissa bits plus ``prng_bits`` must fit the
  carrier's mantissa: at most 23 bits in ``binary32`` and 52 in ``binary64``
  (for ``FixedPoint``, magnitude bits plus ``prng_bits`` must be at most 24 or
  53). At the limit, no bits remain below the random draw, so ``SR_B`` and
  ``SR_C`` equal ``SR``.
- **Exact across all regions:** Integer bit-level casts enforce the exact
  probabilities across normal binades, subnormals, ``NORMALS`` /
  ``EXTENDED_NORMALS`` floors, ``SuperFP`` supernormals, and ``FixedPoint``.
- **Reproducibility:** Random bits come from PyTorch's default generator (the
  CPU generator on MPS; see `On an Apple GPU`_), so ``torch.manual_seed`` makes
  runs reproducible. In GEMMs, each output element draws from a Philox stream
  keyed on its output index, independent of tiling or thread count. Each
  ``binary64`` stochastic rounding draws two 32-bit random words.

.. note::

   **Edge-case exception for out-of-range floors:** For formats that already
   trigger a carrier floor warning—specifically a ``SuperFP`` with
   :math:`x_{\min} \le 2^{-126}` (:math:`2^{-1022}` in ``binary64``), or a
   :math:`P = 1` ``BinaryK`` under ``NORMALS``/``EXTENDED_NORMALS`` at that
   floor whose random bits fill the carrier—a carrier subnormal below
   :math:`x_{\min}` always rounds away to :math:`x_{\min}` instead of rounding
   probabilistically. Handling that case exactly slowed all CUDA stochastic
   GEMMs by 6–8%, so it is intentionally omitted.

.. literalinclude:: ../snippets/rounding_stochastic.py
   :language: python
   :caption: docs/snippets/rounding_stochastic.py

.. literalinclude:: ../snippets/rounding_stochastic.out
   :language: text
   :caption: output

The output illustrates both convergence (as ``prng_bits`` grows, ``SR_B`` and
``SR_C`` track the true 0.6 probability sooner than ``SR``) and why stochastic
rounding matters for training. Adding ``0.001`` to ``1.0`` two thousand times
in ``Binary16p8`` (exact sum: 3.0) stalls at ``1.0`` under ``RNE`` because each
increment is smaller than half a ulp. Under ``SR``, the mean across 1,000
accumulators reaches 2.95—the same phenomenon that makes stochastic rounding
valuable for narrow master weights (see :doc:`tutorial`).

Carriers
--------

Every MPTorch operation runs in one of two IEEE 754 **carriers**: ``binary32``
or ``binary64``. By default, the input tensor's dtype chooses the carrier:

- **``float32``, ``float16``, and ``bfloat16``** compute in **``binary32``**.
  ``float16`` and ``bfloat16`` results are converted back to their storage
  dtype on store (see `What a narrower tensor can store`_).
- **``float64``** computes in **``binary64``** throughout, allowing formats up
  to 53 bits of precision and 10 exponent bits, and rounding values directly on
  their 64-bit representation.

The two carriers give identical results whenever every intermediate value is
exact in both—for example, elementwise rounding of ``float32`` values to an
8-bit format, or multiplying operands already quantized to FP8.

Passing ``carrier=torch.float64`` lets a ``float32``, ``float16``, or
``bfloat16`` tensor compute in ``binary64`` while keeping its original storage
dtype: operands widen to ``float64``, the ``binary64`` kernel runs, and the
result narrows back with a single rounding. A carrier can never be narrower
than the input tensor, so ``carrier=torch.float32`` raises on ``float64``
tensors.

The ``carrier`` keyword is accepted by elementwise quantizers
(``*_quantize``, ``Quant``, ``ScaledQuant``), block ops (``block_quantize``,
``block_pack``, ``block_unpack``, ``block_matmul``, ``BlockQuant``,
``BlockMac``), matrix products (``SplitMac``, ``FusedMac``, flat ``*_matmul``),
pointwise/norm/attention format objects, and layer factories. ``qmatmul`` and
``conv_formats`` inherit the carrier of their mac.

.. list-table:: Carrier capabilities and limits
   :header-rows: 1

   * - property
     - ``binary32``
     - ``binary64``
   * - ``carrier=`` spelling
     - ``torch.float32``
     - ``torch.float64``
   * - default for dtypes
     - ``float32``, ``float16``, ``bfloat16``
     - ``float64``
   * - accepted input dtypes
     - ``float32``, ``float16``, ``bfloat16``
     - all floating-point dtypes
   * - max precision :math:`P` (``man_bits + 1``)
     - :math:`\le 24`
     - :math:`\le 53`
   * - stochastic budget (``man_bits + prng_bits``)
     - :math:`\le 23`
     - :math:`\le 52`
   * - 32-bit random words per SR cast
     - 1
     - 2
   * - largest finite value
     - :math:`< 2^{128}`
     - :math:`< 2^{1024}`
   * - finest representable step
     - :math:`2^{-149}`
     - :math:`2^{-1074}`
   * - smallest value (``SUBNORMALS`` / ``SuperFP``)
     - :math:`\ge 2^{-125}`
     - :math:`\ge 2^{-1021}`
   * - smallest value (``NORMALS`` / ``EXTENDED_NORMALS``) (\*)
     - :math:`\ge 2^{-126}`
     - :math:`\ge 2^{-1022}`
   * - max exponent bits at P3109 bias
     - :math:`\le 7`
     - :math:`\le 10`
   * - consumer GPU GEMM speed
     - baseline (fastest)
     - ~2.5× slower

(\*) For ``NORMALS`` and ``EXTENDED_NORMALS``, the floor rises by one binade
(:math:`2^{-125}` / :math:`2^{-1021}`) when :math:`P = 1`, or for
``EXTENDED_NORMALS`` at full carrier precision (:math:`P = 24` / :math:`53`).

On consumer GPUs, ``binary64`` matrix products are significantly slower than
``binary32`` (and using ``carrier=torch.float64`` on narrower tensors adds
widening and narrowing copies). On CPUs, the two carriers are within a few
percent except where ``binary32`` uses SIMD vector tiles.

What the carrier can hold
~~~~~~~~~~~~~~~~~~~~~~~~~

Every format is checked against the active carrier on each call (constructing a
format object only rejects parameters that *neither* carrier can simulate).
Three bounds govern whether a carrier can simulate a format completely (with
``binary64`` values in parentheses):

1. **Precision:** :math:`P \le 24` (53) for ``BinaryK``, ``man_bits <= 23``
   (52) for ``SuperFP``, and at most 24 (53) magnitude bits for ``FixedPoint``.
2. **Top of the range:** The format's largest finite value must fit in the
   carrier: :math:`\text{bias} \ge 2^E - 128` (:math:`2^E - 1024`). Beyond
   that, upper format codes are unreachable.
3. **Bottom of the range:** Because all carrier subnormals share exponent field
   0, any cast that reads the exponent field cannot distinguish values below
   :math:`2^{-126}` (:math:`2^{-1022}`):

   - ``BinaryK`` ``SUBNORMALS`` and ``SuperFP`` supernormals require
     :math:`x_{\min} \ge 2^{-125}` (:math:`2^{-1021}`), i.e.,
     :math:`\text{bias} + P \le 127` (1023) for ``BinaryK`` and
     :math:`e_{\max} - b + 2 - n \ge -125` (:math:`-1021`) for ``SuperFP``.
   - ``NORMALS`` and ``EXTENDED_NORMALS`` compare magnitudes directly and remain
     exact down to :math:`x_{\min} \ge 2^{-126}` (:math:`2^{-1022}`), except in
     two cases where the carrier cannot represent the rounding midpoint
     :math:`x_{\min}/2` accurately (raising the floor to :math:`2^{-125}` /
     :math:`2^{-1021}`): :math:`P = 1` formats (where :math:`2^{-127}` falls in
     the carrier's subnormal field), and full-precision ``EXTENDED_NORMALS``
     (:math:`P = 24` or 53, where :math:`x_{\min}/2` requires spacing
     :math:`2^{-150}` or :math:`2^{-1075}`).

Together, these limits mean **a format can have at most 7 exponent bits in
``binary32`` and 10 in ``binary64``** (at P3109's default bias: :math:`K - P \le 7`
signed or :math:`\le 6` unsigned in ``binary32``). Formats with 8 exponent bits
(``Binary16p8``, ``Binary32p24``, and the bfloat16/float32 layouts) exceed
``binary32`` at one or both ends, whereas ``binary64`` holds all four.

**Warnings vs. errors:**

- **:class:`~mptorch.FormatRangeWarning`** is issued when a format exceeds the
  carrier's *range* (top too high, step finer than :math:`2^{-149}` /
  :math:`2^{-1074}`, or :math:`x_{\min}` below the floor). The format still
  quantizes accurately across the range the carrier holds; silence the warning
  with :func:`warnings.simplefilter` when using a wide format purely for its
  mantissa precision.
- **:exc:`ValueError`** is raised when the format *cannot function*: precision
  or stochastic bits exceeding the carrier, invalid field widths, exponent
  widths over 30 bits or biases pushing exponents outside :math:`\pm 2^{30}`
  (32-bit integer arithmetic in the kernels), invalid ``SuperFP``
  ``normal_binades``, ``FixedPoint`` endpoints past the carrier's max, or a
  ``max_finite`` below the carrier's smallest normal.

.. literalinclude:: ../snippets/formats_carriers.py
   :language: python
   :caption: docs/snippets/formats_carriers.py

.. literalinclude:: ../snippets/formats_carriers.out
   :language: text
   :caption: output

.. note::

   You can inspect or audit any format's exact carrier and storage boundaries
   with ``dev/benchmarks/formats/format_limits.py`` (pass ``--carrier binary64``,
   ``--dtype float16``, or ``--audit`` to test against the compiled kernels).

What a narrower tensor can store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the output tensor's dtype is narrower than the carrier—``float16`` or
``bfloat16`` under ``binary32``, or ``float32``/``float16``/``bfloat16`` under
``carrier=torch.float64``—storing the result performs one final nearest
rounding onto the dtype's grid. For ``float64`` to ``float16``/``bfloat16``,
MPTorch rounds directly in a single step rather than using PyTorch's ``.to()``,
which double-rounds through ``float32`` on x86-64 CPUs and CUDA.

Note that any value exceeding the output dtype's maximum stores as
:math:`\pm\infty` regardless of the format's saturation mode. MPTorch checks
the result format against the storage dtype on every call using rules tailored
to the operation:

**1. GEMM outputs (accumulate / fused format):** Every value of the format can
appear as a dot-product sum, so the entire format must fit the storage dtype
(for ``BinaryK``; ``SuperFP`` obeys the equivalent bounds):

===========  ======================================  =======================================  =======================================  ========
bound        float16                                 bfloat16                                 float32 (under binary64)                 severity
===========  ======================================  =======================================  =======================================  ========
precision    :math:`P \le 11`                        :math:`P \le 8`                          :math:`P \le 24`                         raises
top          largest value below :math:`2^{16}`      largest value below :math:`2^{128}`      largest value below :math:`2^{128}`      warns
finest step  :math:`\text{bias} + P \le 26`          :math:`\text{bias} + P \le 135`          :math:`\text{bias} + P \le 151`          warns
             (``EXTENDED_NORMALS``: :math:`\le 25`)  (``EXTENDED_NORMALS``: :math:`\le 134`)  (``EXTENDED_NORMALS``: :math:`\le 150`)
===========  ======================================  =======================================  =======================================  ========

A ``SplitMac``'s multiply format is never checked against the storage dtype
because products stay in the carrier. An unrounded sum (``acc=None``) is not
checked either.

**2. Elementwise quantizers:** Inputs are already values of the storage dtype,
so finer precision or smaller steps cause no issue—only range edges can land
off the dtype's grid. A call warns if the format's top exceeds the dtype's
maximum (when that maximum isn't on the format's grid), if a saturating format
clamps to a ``max_finite`` not representable in the dtype, or if an
``EXTENDED_NORMALS`` hole (:math:`2^{-\text{bias}}`) forces a dtype value onto
a non-dtype neighbor. Both GEMMs and quantizers raise if the format's largest
value is below the dtype's smallest positive value.

**3. Block formats:** Both the element format and any mantissa scale format
must fit the active carrier completely, and power-of-two scales must stay
within the carrier's exponent range (:math:`2^{\pm 127}` in ``binary32``,
:math:`2^{\pm 1023}` in ``binary64``). A ``BlockPacked`` records the carrier it
was packed in and must be unpacked or multiplied in that carrier or a wider
one. Storing decoded block values into a narrower dtype triggers
:class:`~mptorch.FormatRangeWarning` whenever values undergo a second rounding
(always true for tensor-scaled formats like ``NVFP4``, and true for ``E8M0``
formats whose ``elem_max`` exceeds the dtype's precision).

.. code-block:: python

   x = torch.ones(4, 4, dtype=torch.float16)
   binaryK_quantize(x, 8, 4)                                   # ok
   binaryK_quantize(x, 8, 3, bias=15)                          # FormatRangeWarning: rounds up past 65504
   binaryK_quantize(x, 16, 12, bias=8)                         # ok: float16 values stay exact
   binaryK_matmul_fma(x, x, fma_K=16, fma_P=12, fma_bias=8)    # ValueError: P=12 exceeds float16
   qmatmul(x, x, SplitMac(BinaryK(8, 4), BinaryK(16, 11)))     # FormatRangeWarning: finest step 2**-25

.. _apple-gpu:

On an Apple GPU
~~~~~~~~~~~~~~~

On macOS, every MPTorch op runs on ``"mps"`` tensors via Metal kernels compiled
from the same C++ casts, GEMM policies, accumulation algorithms, convolution
gathers, and block decoders used on CPU and CUDA. Because Metal has no
``float64``, the carrier on MPS is always ``binary32``; ``float64`` tensors and
``carrier=torch.float64`` raise an error.

MPS results match the CPU **bit for bit**, including stochastic rounding. An
MPS call draws its seed from the CPU generator so ``torch.manual_seed``
reproduces identical results across CPU and MPS (whereas CUDA uses its own
generator).

Apple GPU floating-point hardware differs from the CPU in two ways—both
affecting arithmetic *between* roundings inside a GEMM, never the casts
themselves:

- **Subnormal flush-to-zero (FTZ):** Metal flushes ``binary32`` subnormal
  operands and results (magnitudes below :math:`2^{-126}`) to zero. Inside a
  GEMM, a product, running sum, FMA, or ``KAHAN``/``BLOCK``/``TREE``
  intermediate that lands in the ``binary32`` subnormal range becomes zero
  before the format rounds it. Under ``RZ``—and under ``RNE``/``RNA`` for any
  format with :math:`x_{\min} \ge 2^{-125}`—this matches the CPU; under ``RU``,
  ``RD``, ``RO``, ``SR``, or unrounded accumulation, it can differ.

  Three operations are unaffected by Metal FTZ:

  1. **Quantizers, fused ``ScaledQuant`` scales, and block pack/decode:**
     Elementwise casts, ``_compute_scale``, and block pack/decode operate on
     raw bits and handle subnormals (such as E8M0's :math:`2^{-127}` scale)
     identically to the CPU.
  2. **Round-to-odd carrier steps (``carrier_rounding=RoundMode.RO``):** Metal
     kernels emulate exact subnormal-safe carrier arithmetic on integer bits,
     matching the CPU bit for bit in every rounding mode.
  3. **Fixed-point GEMM sums:** Integer accumulation is exact on MPS (using a
     native 32-bit integer accumulator automatically when the format span fits
     in signed 32 bits, though subnormal products before rounding still flush,
     and wide ``float64`` results are refused).

- **NaN payloads:** Metal's float unit canonicalizes NaN payloads inside
  products and sums, whereas elementwise casts preserve incoming payloads.

The first call for a given format, rounding mode, and dtype compiles its Metal
kernel at runtime (typically 20 ms to a few hundred ms); subsequent calls reuse
the cached pipeline. Convolution geometry and block tensor shapes do not
trigger recompilation.

Where rounding is applied
-------------------------

MPTorch deliberately separates **tensor quantization** from **in-kernel
arithmetic** so they compose cleanly:

- :doc:`quantizers` covers elementwise quantizers (``binaryK_quantize``,
  ``ocp_quantize``, ``superfp_quantize``, ``fixedpoint_quantize``, ``Quant``,
  ``ScaledQuant``, ``Quantizer``) and block quantizers (``block_quantize``,
  ``block_pack``, ``block_unpack``, ``BlockQuant``).
- :doc:`kernels/index` covers in-kernel dot-product arithmetic (``SplitMac``,
  ``FusedMac``, ``BlockMac``, ``qmatmul``, ``block_matmul``, implicit-GEMM
  convolutions), pointwise ops, reductions/norms, and attention.
- :doc:`layers` and :doc:`instrument` combine both levels into trainable
  ``torch.nn`` modules and whole-model recipes.
