Quantizers
==========

A **quantizer** rounds every element of a tensor to a simulated number format.
It is the foundational building block of MPTorch: quantized layers apply
quantizers to weights, activations, and gradients; straight-through estimators
wrap them for training; and quantization-aware training (QAT) observers sit in
front of them.

An elementwise quantizer rounds each element independently:

.. math::

   \tilde{x}_i = Q_{F,\circ}(x_i) \qquad \text{for every element } i,

where :math:`F` is the format and :math:`\circ` is the rounding mode. A block
quantizer first picks a shared scale for each block of elements and then rounds
each element relative to that scale (`Block quantization and packed storage`_).

MPTorch offers three interfaces for elementwise quantization, from lowest level
to highest level:

.. list-table:: Choosing a quantizer interface
   :header-rows: 1
   :widths: 26 24 50

   * - Interface
     - Differentiable?
     - Best used when
   * - Flat functions (``*_quantize``)
     - No
     - Scripting one-off calls with explicit integer parameters
   * - :class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`,
       :class:`~mptorch.quant.BlockQuant`
     - No
     - Passing reusable callables into layer format slots (``*_quant``)
   * - :class:`~mptorch.quant.Quantizer`
     - Yes (STE)
     - Rounding tensors directly inside ``nn.Module`` forward graphs with
       separate forward and backward formats

The functions
-------------

:func:`~mptorch.quant.binaryK_quantize`, :func:`~mptorch.quant.ocp_quantize`,
and :func:`~mptorch.quant.superfp_quantize` accept a tensor and the format's
parameters directly, returning a new tensor with the same shape and dtype.

.. literalinclude:: ../snippets/quantizers_functions.py
   :language: python
   :caption: docs/snippets/quantizers_functions.py

.. literalinclude:: ../snippets/quantizers_functions.out
   :language: text
   :caption: output

Key rules shared by these functions:

- **Bias defaults:** ``bias`` is optional in ``binaryK_quantize`` (defaulting
  to IEEE P3109's midpoint bias: :math:`2^{K-P-1}` signed, :math:`2^{K-P}`
  unsigned), and required in ``superfp_quantize`` because ``SuperFP`` has no
  standard bias formula (:doc:`concepts`, "SuperFP: precision at the top, range
  below").
- **Supported dtypes and carriers:** All training floating-point dtypes work:
  ``float32``, ``float64``, ``float16``, and ``bfloat16``. ``float64`` inputs
  round in ``binary64``; narrower dtypes round in ``binary32`` unless you pass
  ``carrier=torch.float64`` (`float64 and the carrier`_).
- **Format validation:** Every call validates parameters up front and raises
  ``ValueError`` if the format is ill-formed (negative widths, invalid
  ``BinaryK`` ``P`` or ``SuperFP`` ``normal_binades``, or biases pushing
  exponents outside :math:`\pm 2^{30}`) or cannot run in the active carrier.
- **Storage warnings:** Outputs keep the input tensor's dtype. When storing a
  ``float16`` or ``bfloat16`` result (or ``float32`` under ``binary64``), a
  format whose range edge does not land on the dtype's grid emits
  :class:`~mptorch.FormatRangeWarning` — as shown above where E5M2's layout meets
  ``float16`` (see :doc:`concepts`, "What a narrower tensor can store").
- **Out-of-place by default:** Inputs are never modified (see `In place`_ for
  ``*_quantize_``).
- **Special values:** NaN inputs pass through with their payload. Infinities
  pass through except under ``SaturationMode.SAT_FINITE``, in either domain,
  which clamps them to ``max_finite``.
- **Stochastic bits:** ``prng_bits`` applies only to ``RoundMode.SR``,
  ``SR_B``, and ``SR_C``. Because random bits sit below the format's mantissa
  in the carrier, ``man_bits + prng_bits`` must be at most 23 in ``binary32``
  and 52 in ``binary64``.
- **Backend consistency:** CPU and CUDA return bit-identical results in all
  deterministic modes. Under stochastic rounding, CUDA draws from its own
  default generator (seeded via ``torch.manual_seed``). Apple GPUs (``"mps"``)
  draw from the CPU generator and match the CPU bit for bit in *every* mode,
  stochastic rounding included (MPS does not support ``float64``; see
  :ref:`apple-gpu`).

Fixed-point quantization
~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~mptorch.quant.fixedpoint_quantize` rounds to a
:class:`~mptorch.FixedPoint` format (:ref:`fixed-point`). It takes ``wl``,
``fl``, ``is_signed``, and ``symmetric``, and omits ``saturation_mode`` because
fixed-point outputs always saturate. The same dtype, carrier, storage-check,
and backend rules apply, with ``mag_bits + prng_bits`` bounded by 24 in
``binary32`` and 53 in ``binary64``. Under stochastic rounding, random bits sit
directly below the fixed-point step, giving exact probabilities.

.. literalinclude:: ../snippets/quantizers_fixedpoint.py
   :language: python
   :caption: docs/snippets/quantizers_fixedpoint.py

.. literalinclude:: ../snippets/quantizers_fixedpoint.out
   :language: text
   :caption: output

In the final lines above, ``FixedPoint(16, 14)`` warns on ``float16`` because
its maximum needs 15 bits (so saturated values round up to ``2.0`` on store),
whereas ``FixedPoint(8, 6)`` fits ``bfloat16`` cleanly without warning. On
machines with a CUDA GPU, the snippet also verifies bit-identical CPU and CUDA
outputs.

OCP floating-point quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~mptorch.quant.ocp_quantize` (and in-place
:func:`~mptorch.quant.ocp_quantize_`) rounds to an :class:`~mptorch.OCPFloat`
format (:ref:`ocp-float`) across CPU, CUDA, and MPS, taking ``man_bits``,
``exp_bits``, ``bias``, ``reserved_codes``, ``prng_bits``, ``rounding_mode``,
``saturation_mode``, ``preserve_neg_zero``, ``carrier``, and ``domain``. Most
callers use the presets ``OFP8_E4M3``, ``OFP8_E5M2``, ``OCP_E2M3``,
``OCP_E3M2``, and ``OCP_E2M1`` through :class:`~mptorch.quant.Quant` or
:class:`~mptorch.quant.ScaledQuant`.

.. literalinclude:: ../snippets/quantizers_ocp.py
   :language: python
   :caption: docs/snippets/quantizers_ocp.py

.. literalinclude:: ../snippets/quantizers_ocp.out
   :language: text
   :caption: output

float64 and the carrier
-----------------------

By default, ``float64`` tensors round in ``binary64`` while ``float32``,
``float16``, and ``bfloat16`` tensors round in ``binary32`` (:doc:`concepts`,
"Carriers"). Rounding a ``float64`` tensor in ``binary64`` brings three
advantages:

- **Wider formats:** Supports up to 53 bits of precision and 10 exponent bits
  (formats that raise ``ValueError`` in ``binary32``).
- **Single rounding:** Values that ``float32`` cannot represent are rounded
  directly from their 64-bit bits. For instance, ``1.0625 + 2**-30`` sits above
  the ``Binary8p4`` midpoint between ``1.0`` and ``1.125`` and rounds up in
  ``binary64``, whereas narrowing to ``float32`` first collapses it onto the
  tie and rounds down to ``1.0``.
- **Wider random draws:** ``P - 1 + prng_bits`` can reach 52 instead of 23
  (each stochastic rounding draws two 32-bit random words).

Passing ``carrier=torch.float64`` widens a ``float32``, ``float16``, or
``bfloat16`` tensor to ``float64``, rounds under ``binary64`` rules, and
narrows back to the input's dtype in a single rounding. This unlocks wider
formats and wider ``prng_bits``, while results remain subject to the storage
dtype's limits (:doc:`concepts`, "What a narrower tensor can store"). Passing
``carrier=torch.float32`` on a ``float64`` tensor raises because the carrier is
never narrower than the tensor. :class:`~mptorch.quant.Quant` accepts the same
``carrier`` keyword.

.. literalinclude:: ../snippets/quantizers_float64.py
   :language: python
   :caption: docs/snippets/quantizers_float64.py

.. literalinclude:: ../snippets/quantizers_float64.out
   :language: text
   :caption: output

Quant: a format and a rounding mode, as a function
--------------------------------------------------

:class:`~mptorch.quant.Quant` binds a format object and a rounding mode into a
reusable callable ``Tensor -> Tensor``—the standard object to place in a
layer's ``*_quant`` slots. It accepts :class:`~mptorch.BinaryK`,
:class:`~mptorch.OCPFloat`, :class:`~mptorch.SuperFP`,
:class:`~mptorch.FixedPoint`, and :class:`~mptorch.BlockFormat` (quantizing
along the last axis), along with optional ``carrier``, ``inplace``, and
``prng_bits`` keywords. Passing ``prng_bits`` overrides the format's
``prng_bits`` cleanly (for example,
``Quant(Binary8p4, RoundMode.SR, prng_bits=16)``); pairing a stochastic
rounding mode (``SR``, ``SR_B``, ``SR_C``) with ``prng_bits=0`` emits a
``UserWarning`` because 0-bit stochastic rounding is deterministic per IEEE
P3109 (``SR`` → ``RZ``, ``SR_B`` → ``RNA``, ``SR_C`` → nearest with ties toward
zero).

.. literalinclude:: ../snippets/quantizers_quant.py
   :language: python
   :caption: docs/snippets/quantizers_quant.py

.. literalinclude:: ../snippets/quantizers_quant.out
   :language: text
   :caption: output

Both format objects and ``Quant`` instances are frozen, hashable dataclasses.
Constructing a ``Quant`` pre-resolves its kernel arguments and carrier/storage
checks once so repeated calls avoid per-call overhead. Build ``Quant`` objects
once and reuse them rather than recreating them inside a training loop.

In place
--------

:func:`~mptorch.quant.binaryK_quantize_`,
:func:`~mptorch.quant.ocp_quantize_`,
:func:`~mptorch.quant.superfp_quantize_`, and
:func:`~mptorch.quant.fixedpoint_quantize_` (or
``Quant(fmt, rounding, inplace=True)``) overwrite the input tensor in place and
return it. They invoke the same kernels with the output pointer set to the
input pointer, producing bit-identical results—including under stochastic
rounding with the same seed—without allocating a new tensor. (On ``"mps"``,
they run the out-of-place Metal kernel targeting the input buffer.)

Use in-place quantization only on tensors you exclusively own—such as weights
quantized once at load time. Never place an in-place ``Quant`` in a layer's
``*_quant`` slot: a layer's input may still be saved by autograd, and in-place
writes bump the tensor's version counter (triggering autograd's in-place
modification error). Like their out-of-place twins, in-place quantizers refuse
tensors with ``requires_grad=True`` when gradient mode is enabled.

Because an in-place op cannot silently copy its input, it rejects three cases
that the out-of-place functions accept:

- non-contiguous tensors;
- on CUDA, contiguous views not aligned to a 16-byte boundary (such as
  ``x[1:]``), because CUDA kernels issue 16-byte vectorized loads/stores;
- ``carrier=torch.float64`` on ``float32``, ``float16``, or ``bfloat16``
  tensors (a ``float64`` tensor *can* quantize in place in ``binary64``).

.. literalinclude:: ../snippets/quantizers_inplace.py
   :language: python
   :caption: docs/snippets/quantizers_inplace.py

.. literalinclude:: ../snippets/quantizers_inplace.out
   :language: text
   :caption: output

.. note::

   **Performance:** In-place quantization primarily saves memory, as both
   variants read and write the same bytes. On CUDA, runtime is identical at all
   measured sizes. On CPU, in-place calls were 2–15% faster on 16 MiB
   ``float32`` tensors (whose buffers are recycled by the allocator), and nearly
   3× faster on single-threaded 32 MiB ``float64`` tensors where fresh OS page
   faults dominated allocation cost
   (``dev/benchmarks/timing/cpu_quantize_elementwise.py``).

ScaledQuant: scaling into the format's range
--------------------------------------------

Narrow 8-bit formats span only a few dozen binades, so small tensors such as
gradients quickly underflow to zero. FP8 training recipes avoid this with
**current scaling**: multiply the tensor so its largest magnitude lands on a
target value near the top of the format's range, round to the format, and
divide the scale back out.

:class:`~mptorch.quant.ScaledQuant` wraps that sequence as a stateless
quantizer usable in any ``*_quant`` slot. Its main options are:

- ``target``: where ``max(|x|)`` is mapped. Defaults to the format's
  ``max_finite`` (or ``max_value`` for ``FixedPoint``). Use ``OFP8_E4M3`` /
  ``OFP8_E5M2`` directly (whose ``max_finite`` is already ``448.0`` /
  ``57344.0``), or pass ``target=448.0`` / ``57344.0`` when simulating OCP
  layouts with ``BinaryK`` under ``Domain.FINITE``.
- ``margin``: number of binades of headroom below ``target`` (scales to
  ``target / 2**margin``).
- ``pow2``: if ``True``, rounds the scale down to a power of two so scaling and
  unscaling are exact and only the format cast rounds.
- ``granularity``: ``"tensor"`` (one scale for the whole tensor), ``"row"``
  (one scale per slice along ``axis``), or ``"block"`` (one scale per 1D block
  of ``block_size`` elements along ``axis``, or per 2D tile of
  ``block_size=(rows, cols)`` along ``axis=(a0, a1)``, defaulting to
  ``(-2, -1)``). For example, DeepSeek-V3's FP32-scaled FP8 scheme pairs
  ``ScaledQuant(OFP8_E4M3, granularity="block", block_size=128)`` on
  activations with ``ScaledQuant(OFP8_E4M3, granularity="block",
  block_size=(128, 128))`` on weights.
- ``prng_bits``: optional override for the format's ``prng_bits`` when using a
  stochastic rounding mode.

.. note::

   Under ``SaturationMode.SAT_NONE`` with ``margin=0`` and
   ``target >= max_finite``, away-from-zero rounding modes (``RU``, ``RD``,
   ``RO``, ``SR``, ``SR_B``, ``SR_C``) can push the peak element slightly above
   ``max_finite`` and overflow it to ``±inf`` (or ``NaN`` under
   ``Domain.FINITE``). ``ScaledQuant`` emits a ``UserWarning`` for this
   combination; use ``SaturationMode.SAT_FINITE``, ``margin >= 1``, or
   ``pow2=True`` to avoid peak overflow.

.. literalinclude:: ../snippets/quantizers_scaled.py
   :language: python
   :caption: docs/snippets/quantizers_scaled.py

.. literalinclude:: ../snippets/quantizers_scaled.out
   :language: text
   :caption: output

**Numerical behavior and tips:**

- **Carrier execution:** Scaling, rounding, and unscaling all run in the active
  carrier. Narrow inputs (``float16`` / ``bfloat16``) widen to ``float32``
  first so large scale factors never overflow ``float16`` and scaled values are
  not double-rounded before the format cast.
- **Zero, Inf, and NaN slices:** Any tensor, row, or block whose maximum
  magnitude is zero, infinite, or NaN uses a scale of ``1``. Because scales are
  computed entirely on-device with no host synchronization, ``ScaledQuant``
  works cleanly under ``torch.compile``.
- **Pair with a saturating format:** Use ``SaturationMode.SAT_FINITE`` (in
  either domain) so the peak value clamps cleanly to ``target`` under
  every rounding mode; under ``SAT_NONE``, a rounding away from zero (``RU`` on
  a positive peak, ``RD`` on a negative one, or stochastic rounding) can push
  the peak to :math:`\pm\infty`.
- **Stateless:** Like ``Quant``, ``ScaledQuant`` holds no running state, so
  layers can safely recompute it in the backward pass instead of saving
  quantized copies (:doc:`layers`, "What a layer keeps for backward").

.. note::

   **Fused path and performance:** On CPU, CUDA, and MPS, ``ScaledQuant`` uses
   a fused scale kernel (``_compute_scale``) to compute scale factors in one
   on-device pass (replacing ~18 eager PyTorch ops without host sync or
   subnormal flushing on MPS), followed by a fused scaled-quantize kernel
   (``binaryK_quant_scaled`` and its ``ocp`` / ``superfp`` / ``fixedpoint``
   siblings) whenever ``granularity="tensor"`` or ``axis`` is the last
   dimension—multiplying, rounding, dividing, and storing in one pass. On CUDA,
   last-axis ``granularity="row"`` (including wide rows) and 1D
   ``granularity="block"`` further fuse amax reduction and quantize into a
   single **1-pass** kernel (``*_quant_scaled_1pass``). Other axes and 2D
   ``block_size=(rows, cols)`` tiles fall back to separate PyTorch passes
   (reusing ``_compute_scale``) with bit-identical outputs (except on MPS, where
   both fused kernels preserve ``binary32`` subnormals that PyTorch's separate
   MPS ops flush). On CPU, the fused scaled-quantize kernel also dispatches
   eligible ``BinaryK`` (all deterministic modes) and ``FixedPoint`` (``RNE``)
   formats to SIMD vector loops.

   Measured speedups:

   - **CUDA (RTX 4060):** Fusing scale calculation speeds up eager
     ``ScaledQuant`` by **4.0–4.6×** (and an 8-layer FP8 ``QLinear`` forward +
     backward pass by **3.1×**); the fused scaled-quantize kernel itself is
     1.9–2.2× faster than separate passes in ``float32`` and 2.0–3.1× in
     ``bfloat16`` on :math:`2^{24}` elements.
   - **Apple GPU (M3 Pro):** The native 1-pass Metal scale kernel speeds up
     scale computation by **7.6–17.4×** (cutting total ``4096²`` ``bfloat16``
     block-32 ``pow2=True`` ``ScaledQuant`` time from 1.79 ms to 1.37 ms,
     **1.31×** end-to-end).
   - **CPU (Ryzen, 16 threads):** 1.09–1.24× faster in ``float32`` and
     1.24–2.4× faster in ``bfloat16`` on :math:`2^{24}` elements (and
     1.45–1.84× faster in ``bfloat16`` on 1 thread).

Block quantization and packed storage
-------------------------------------

A block format (:ref:`block-formats`) packs narrow element codes alongside one
shared scale per block along a chosen ``axis``. Each block picks its scale
according to the format's ``scale_rounding`` rule, divides each element by that
scale, and rounds to the element format in the call's rounding mode.

Four functions provide block quantization and storage:

- :func:`~mptorch.quant.block_pack`: quantizes a tensor along ``axis`` and
  returns a compact :class:`~mptorch.quant.BlockPacked` holding ``uint8`` codes
  and scales.
- :func:`~mptorch.quant.block_unpack`: decodes a ``BlockPacked`` tensor back to
  floating point (:math:`e_i \cdot \sigma_\kappa`).
- :func:`~mptorch.quant.block_quantize`: quantizes and decodes in a single
  fused step with no packed intermediate—the *fake quantizer* used in layer
  ``*_quant`` slots.
- :func:`~mptorch.quant.block_quantize_`: in-place version of
  ``block_quantize``.

:class:`~mptorch.quant.BlockQuant` wraps ``block_quantize`` as a callable (and
exposes ``.pack(...)`` for cached packing), accepting optional ``axis``,
``tensor_scale``, ``carrier``, and ``prng_bits`` keywords (overriding
``fmt.elem.prng_bits`` for stochastic rounding, and emitting the same
``UserWarning`` as ``Quant`` if paired with ``prng_bits=0``).
``Quant(block_fmt)`` is shorthand for ``block_quantize`` along the last axis.

**Packed byte layout:** A :class:`~mptorch.quant.BlockPacked` stores ``data``
(element codes) and ``scales`` (scale codes) as ``uint8`` tensors, with the
packed axis moved last. Each block's :math:`w`-bit element codes form a
little-endian bit stream: element :math:`i` occupies bits
:math:`[i\,w, (i+1)\,w)`. Two 4-bit codes therefore share a byte with the first
in the low nibble (matching ``torch.float4_e2m1fn_x2`` and CUTLASS), and four
6-bit codes occupy three bytes.

For mantissa-scaled formats such as ``NVFP4``, ``BlockPacked`` also stores a
per-tensor scale ``tensor_scale``. By default it is computed from the tensor as
:math:`\max|x| / (\mathrm{elem\_max} \cdot \mathrm{top\_scale})` (where
``top_scale`` equals ``scale_max`` unless using a Four Over Six rule; see
:doc:`concepts`, "Four Over Six"). Pass ``tensor_scale=`` explicitly to use a
static scale.

.. literalinclude:: ../snippets/block_formats.py
   :language: python
   :caption: docs/snippets/block_formats.py

.. literalinclude:: ../snippets/block_formats.out
   :language: text
   :caption: output

**Strides, carriers, and in-place rules:**

- **Zero-copy strided packing:** Strided inputs (such as a weight packed along
  axis 0) are read directly through their strides with no copy; only rank-4+
  tensors whose leading dimensions cannot be merged as a view require a copy.
  Under stochastic rounding, random bits are keyed on each element's index in
  the packed orientation, so ``block_quantize`` and ``block_pack`` match bit
  for bit regardless of thread count.
- **Carriers:** Block kernels run in ``binary64`` for ``float64`` tensors (or
  under ``carrier=torch.float64``) and ``binary32`` otherwise. A
  ``BlockPacked`` remembers its packing carrier, and ``block_unpack`` requires
  that carrier or a wider one. Formats that only ``binary64`` can hold (such as
  9-bit exponent elements) raise in ``binary32``; narrower output dtypes follow
  :doc:`concepts`, "What a narrower tensor can store".
- **``block_quantize_`` rules:** More permissive than elementwise in-place
  quantizers—transposed or permuted contiguous tensors are allowed—while
  gapped/overlapping slices (``x[:, ::2]``), unmergeable rank-4+ views, and
  ``carrier=torch.float64`` on narrower dtypes are refused.

See :doc:`kernels/block` for multiplying packed block tensors directly.

.. literalinclude:: ../snippets/block_float64.py
   :language: python
   :caption: docs/snippets/block_float64.py

.. literalinclude:: ../snippets/block_float64.out
   :language: text
   :caption: output

Quantizer: a straight-through estimator
---------------------------------------

Because rounding is a step function, its true derivative is zero almost
everywhere and undefined at rounding boundaries. Standard quantization-aware
training resolves this with the **straight-through estimator (STE)**: pass
gradients straight through the quantizer as if it were the identity function.

:class:`~mptorch.quant.Quantizer` is an ``nn.Module`` implementing the STE with
independent forward and backward formats:

.. math::

   \text{forward:}\quad y = Q_{F_{\text{fwd}}}(x), \qquad
   \text{backward:}\quad \frac{\partial L}{\partial x} := Q_{F_{\text{bwd}}}\Big(\frac{\partial L}{\partial y}\Big).

Each direction accepts:

- ``None`` (pass through unchanged);
- a format object (automatically wrapped in ``Quant(fmt, RoundMode.RNE)``);
- any callable ``Tensor -> Tensor`` (such as ``Quant``, ``ScaledQuant``, or
  ``BlockQuant``).

Separating the two directions lets you use a narrow forward format alongside a
wider gradient format. Because ``Quantizer`` is an ``nn.Module``, it plugs
directly into ``nn.Sequential`` or a layer's ``*_quant`` slots and registers
any stateful child modules in the parent's ``state_dict``.

.. literalinclude:: ../snippets/quantizers_quantizer.py
   :language: python
   :caption: docs/snippets/quantizers_quantizer.py

.. literalinclude:: ../snippets/quantizers_quantizer.out
   :language: text
   :caption: output

The rule for gradients
~~~~~~~~~~~~~~~~~~~~~~

As the snippet above shows, calling a raw MPTorch operator on a tensor with
``requires_grad=True`` while gradient tracking is enabled raises an error. None
of the low-level operators has an autograd derivative—allowing them to run
would silently detach the tensor and leave ``.grad`` as ``None``. Instead, each
raw operator raises and points to its differentiable wrapper:

- :class:`~mptorch.quant.Quantizer` for elementwise and block quantizers;
- :func:`~mptorch.quant.qmatmul` or :class:`~mptorch.quant.QMatmul` for matrix
  products (including ``BlockMac``);
- :class:`~mptorch.quant.QConv1d` / ``2d`` / ``3d`` with
  :func:`~mptorch.quant.conv_formats` for convolutions.

Because ``torch.autograd.Function.forward`` executes with gradient mode
disabled, quantized layers freely call raw operators inside their custom
autograd functions. Likewise, raw operators run normally inside
``torch.no_grad()`` or on detached tensors.
