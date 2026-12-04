"""Flat functions for binaryK: elementwise quantizers and one wrapper per GEMM op.

Each GEMM wrapper resolves its formats with a spec builder
(``_binaryK_spec`` and its variants). :mod:`mptorch.quant.mac` and
:mod:`mptorch.quant.factories` call the same builders, so a format object, a
layer factory, and a flat call all resolve to the same ``_GemmSpec``. Builders
for the ``*_accumulated`` and round-to-odd variants follow at the end.
"""

from collections.abc import Sequence
from typing import Any

import torch

from mptorch import AccumulateAlgorithm, Domain, RoundMode, SaturationMode, SubnormalsMode
from mptorch.number.base import _resolve_domain
from mptorch.number.binaryk import (
    _binaryK_findings,
    _binaryK_storage_findings,
    _check_binaryK_storage,
    check_binaryK_carrier,
)
from mptorch.number.modes import _saturation_code, _saturation_from_code

from ._accumulate import _accumulated, _binaryK_accumulation
from ._checks import (
    _BELOW_BINARY64,
    _CARRIER,
    _NARROW_STORAGE,
    _call_carrier,
    _checked_carrier,
    _Format,
    _format_findings,
    _narrowed,
    _palette_formats,
    _quantizer_operand,
    _refuse_widening_in_place,
    _role_saturation,
    _Stored,
)
from ._odd import (
    _RNE,
    _checked_carrier_rounding_call,
    _checked_fma_quant,
    _checked_naive,
    _odd,
    _odd_accumulated,
    _palette_slots,
)
from ._operands import _gemm_mixed_nd, _gemm_nd
from ._spec import (
    _binaryK_bias,
    _binaryK_palette_bias,
    _GemmSpec,
    _palette_list_or,
    _palette_pair,
    _quant_spec,
    _QuantSpec,
)

# --- elementwise quantizers --------------------------------------------------


def binaryK_quantize(
    x: torch.Tensor,
    K: int,
    P: int,
    bias: int | None = None,
    prng_bits: int = 0,
    is_signed: bool = True,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a binaryK floating-point format.

    binaryK is the parameterized family of IEEE P3109, the draft Standard for
    Arithmetic Formats for Machine Learning (see :class:`mptorch.BinaryK`). A
    format has ``K`` bits in total: ``P`` bits of precision (``P - 1`` stored
    mantissa bits plus the implicit leading bit) and ``K - P`` exponent bits
    (``K - P + 1`` when unsigned). Pass ``bias`` explicitly for formats outside
    P3109, such as OCP E4M3 (``K=8, P=4, bias=7``) and E5M2
    (``K=8, P=3, bias=15``).

    Rounding runs in a *carrier*, the binary floating-point type used by the
    arithmetic. The carrier is binary64 for float64 inputs, and binary32 for
    float32, float16, and bfloat16 inputs. Every call checks the format against
    its carrier: at most 24 precision bits and 7 exponent bits in binary32, or
    53 and 10 in binary64 (see :doc:`/concepts`). Stochastic rounding draws its
    random bits in the carrier too, limiting ``P - 1 + prng_bits`` to 23 bits
    in binary32 or 52 in binary64.

    When ``x`` is narrower than its carrier (float16 or bfloat16, or float32
    under binary64), storing the result in ``x``'s *storage dtype* rounds it a
    second time. The format is therefore also checked against the storage
    dtype. Because inputs are already representable in the storage dtype, only
    a value at an edge of the format's range can fail to fit, which emits a
    warning.

    NaN inputs pass through unchanged. Infinities pass through as well, except
    under ``SaturationMode.SAT_FINITE`` (P3109's ``SatFinite``, in either
    domain), which clamps them to the largest finite value, and under
    ``SaturationMode.SAT_NONE`` with ``Domain.FINITE`` (which has no
    infinities), which makes them NaN.

    This function is not differentiable because rounding to a coarse grid has
    zero derivative almost everywhere. On a tensor requiring grad under grad
    mode, it raises and points to :class:`mptorch.quant.Quantizer` for a
    straight-through estimator. :class:`mptorch.quant.Quant` makes the same
    call from a format object.

    Args:
        x: Tensor to round; float32, float64, float16, or bfloat16.
        K: Format width in bits.
        P: Format precision (``P - 1`` stored mantissa bits plus the implicit
            leading bit).
        bias: Exponent bias. Default: ``None`` (P3109 bias: ``2**(K - P - 1)``
            if signed, ``2**(K - P)`` if unsigned, one more than the IEEE 754
            bias for the same exponent width).
        prng_bits: Number of random bits drawn below the format's last mantissa
            bit by stochastic rounding modes (``RoundMode.SR``, ``SR_B``,
            ``SR_C``); ignored by other modes. Default: ``0``.
        is_signed: Whether the format has a sign bit. Default: ``True``.
        rounding_mode: How a value between two representable values is rounded.
            Default: ``RoundMode.RNE``.
        saturation_mode: Behavior for values beyond the largest finite value.
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Handling of values below the smallest normal number.
            Default: ``SubnormalsMode.SUBNORMALS``.
        carrier: Carrier dtype for rounding. ``torch.float64`` widens narrower
            inputs to binary64 and narrows the result back with a single
            rounding. ``torch.float32`` names binary32 and is refused for
            float64 inputs. Default: ``None`` (uses ``x``'s own carrier).

    Returns:
        A new tensor of ``x``'s shape and dtype holding the rounded values.

    Raises:
        ValueError: If the carrier cannot hold the format (excess precision,
            ``P - 1 + prng_bits`` past the carrier mantissa, exponent width
            over 30 bits, out-of-range bias, or no finite normal values). Also
            raised if the storage dtype holds no nonzero format values, or if
            ``carrier`` is invalid or narrower than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode.

    Warns:
        FormatRangeWarning: If the format's range exceeds the carrier's, or if
            a result at an edge of the range is not representable in a narrower
            storage dtype. The format still quantizes accurately over the
            subrange that fits.

    Example::

        >>> x = torch.tensor([1.0, 1.1, 0.5])
        >>> binaryK_quantize(x, K=8, P=4)
        tensor([1.0000, 1.1250, 0.5000])
        >>> binaryK_quantize(x.half(), K=8, P=4, carrier=torch.float64)
        tensor([1.0000, 1.1250, 0.5000], dtype=torch.float16)
    """
    if bias is None:
        bias = _binaryK_bias(K, P, is_signed)
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_quantize")
    check_binaryK_carrier(
        K,
        P,
        bias,
        is_signed,
        saturation_mode,
        subnormals_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_binaryK_storage(
            K,
            P,
            bias,
            is_signed,
            saturation_mode,
            domain,
            subnormals_mode,
            storage=dtype,
            elementwise=True,
        )

    out = torch.ops.mptorch.binaryK_quant.default(
        _quantizer_operand(x, widen),
        K,
        P,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        subnormals_mode.value,
    )
    return _narrowed(out, dtype) if widen else out


def binaryK_quantize_(
    x: torch.Tensor,
    K: int,
    P: int,
    bias: int | None = None,
    prng_bits: int = 0,
    is_signed: bool = True,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a binaryK format, in place.

    This is the in-place version of :func:`binaryK_quantize`. It takes the same
    arguments, runs the same per-call format checks, and writes bit-identical
    results over ``x``. That includes stochastic rounding with the same seed,
    because each element's random bits depend only on its index. No output
    tensor is allocated, halving peak memory while taking the same time. Use it
    when the caller owns ``x``, such as weights quantized once at load time or
    unshared activations.

    Inputs that :func:`binaryK_quantize` handles by copying are refused here,
    because writing a copy would leave ``x`` unchanged:

    * Non-contiguous tensors.
    * On CUDA, views that do not start on a 16-byte boundary (such as
      ``x[1:]``), which vector loads cannot address.
    * ``carrier=torch.float64`` on float32, float16, or bfloat16 tensors, which
      would require rounding a float64 copy. A float64 tensor rounds in place
      in binary64, its own carrier.

    Args:
        x: Contiguous tensor to round and overwrite; float32, float64, float16,
            or bfloat16.
        K: Format width in bits (see :func:`binaryK_quantize`).
        P: Format precision in bits (see :func:`binaryK_quantize`).
        bias: Exponent bias (see :func:`binaryK_quantize`). Default: ``None``.
        prng_bits: Random bits for stochastic rounding (see
            :func:`binaryK_quantize`). Default: ``0``.
        is_signed: Whether the format has a sign bit (see
            :func:`binaryK_quantize`). Default: ``True``.
        rounding_mode: Rounding mode (see :func:`binaryK_quantize`).
            Default: ``RoundMode.RNE``.
        saturation_mode: Overflow behavior (see :func:`binaryK_quantize`).
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Subnormal handling (see :func:`binaryK_quantize`).
            Default: ``SubnormalsMode.SUBNORMALS``.
        carrier: ``None`` or the carrier ``x`` already uses (``torch.float32``
            for float32, float16, and bfloat16; ``torch.float64`` for float64).
            Default: ``None``.

    Returns:
        ``x`` itself, overwritten with the rounded values.

    Raises:
        ValueError: As for :func:`binaryK_quantize`, and if ``carrier`` is
            wider than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode, is not
            contiguous, or is a CUDA view off a 16-byte boundary.

    Warns:
        FormatRangeWarning: As for :func:`binaryK_quantize`.

    Example::

        >>> x = torch.tensor([1.0, 1.1, 0.5])
        >>> binaryK_quantize_(x, K=8, P=4) is x
        True
        >>> x
        tensor([1.0000, 1.1250, 0.5000])
    """
    if bias is None:
        bias = _binaryK_bias(K, P, is_signed)
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_quantize")
    check_binaryK_carrier(
        K,
        P,
        bias,
        is_signed,
        saturation_mode,
        subnormals_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_binaryK_storage(
            K,
            P,
            bias,
            is_signed,
            saturation_mode,
            domain,
            subnormals_mode,
            storage=dtype,
            elementwise=True,
        )
    if widen:
        _refuse_widening_in_place("binaryK_quantize", dtype)

    torch.ops.mptorch.binaryK_quant_.default(
        x,
        K,
        P,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        subnormals_mode.value,
    )
    return x


def _binaryK_quant_spec(
    K: int,
    P: int,
    bias: int,
    prng_bits: int,
    is_signed: bool,
    rounding_mode: RoundMode,
    saturation_mode: SaturationMode,
    subnormals_mode: SubnormalsMode,
    *,
    carrier: torch.dtype | None,
    in_place: bool,
    domain: Domain,
) -> _QuantSpec:
    """Resolve a :func:`binaryK_quantize` call (or a :func:`binaryK_quantize_`
    one) once, for :class:`mptorch.quant.Quant`. ``bias`` and the saturation
    mode and ``domain`` are resolved, as a format stores them."""
    ops = (torch.ops.mptorch.binaryK_quant.default, torch.ops.mptorch.binaryK_quant_.default)
    args = (
        K,
        P,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        subnormals_mode.value,
    )
    fields = (K, P, bias, is_signed, saturation_mode, domain, subnormals_mode)
    return _quant_spec(
        ops,
        args,
        "binaryK_quantize",
        in_place,
        carrier,
        lambda c: _binaryK_findings(*fields, prng_bits, c),
        lambda dtype, elementwise: _binaryK_storage_findings(*fields, dtype, elementwise),
    )


# --- single-format GEMMs -----------------------------------------------------


def _binaryK_spec(
    *,
    mul_K: int,
    mul_P: int,
    mul_bias: int | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_K: int | None = None,
    acc_P: int | None = None,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`binaryK_matmul`'s formats into a ``_GemmSpec``.

    That function documents the arguments. This one fills in the ``acc_*``
    fallbacks to the multiply format, the default biases, and the zeroed
    accumulate format of ``accumulate_quant=False``, and raises binary64's
    errors.
    """
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_matmul")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "binaryK_matmul's accumulate format",
    )
    if acc_subnormals_mode is None:
        acc_subnormals_mode = subnormals_mode
    if accumulate_quant:
        acc_K = mul_K if acc_K is None else acc_K
        acc_P = mul_P if acc_P is None else acc_P
    else:
        acc_K = acc_K or 0
        acc_P = acc_P or 0

    if mul_bias is None:
        mul_bias = _binaryK_bias(mul_K, mul_P, mul_is_signed)
    if accumulate_quant and acc_bias is None:
        acc_bias = _binaryK_bias(acc_K, acc_P, acc_is_signed)
    elif acc_bias is None:
        acc_bias = 0

    mul = (mul_K, mul_P, mul_bias, mul_is_signed, saturation_mode, domain, subnormals_mode)
    rounded: list[_Format] = [(_binaryK_findings, (*mul, mul_prng_bits))]
    # The result holds values of the accumulate format (of no format with
    # accumulate_quant=False); the products are never stored.
    stored: tuple[_Stored, ...] = ()
    if accumulate_quant:
        acc = (
            acc_K,
            acc_P,
            acc_bias,
            acc_is_signed,
            acc_saturation_mode,
            acc_domain,
            acc_subnormals_mode,
        )
        rounded.append((_binaryK_findings, (*acc, acc_prng_bits)))
        stored = ((_check_binaryK_storage, acc),)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_binaryK.default,
        (
            mul_K,
            mul_P,
            mul_bias,
            mul_is_signed,
            accumulate_quant,
            acc_K,
            acc_P,
            acc_bias,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            subnormals_mode.value,
            _saturation_code(acc_saturation_mode, acc_domain),
            acc_subnormals_mode.value,
            mul_prng_bits,
            acc_prng_bits,
        ),
        stored,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def binaryK_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    mul_K: int,
    mul_P: int,
    mul_bias: int | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_K: int | None = None,
    acc_P: int | None = None,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode | None = None,
    block_size: int | None = None,
    outer_K: int | None = None,
    outer_P: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    outer_subnormals_mode: SubnormalsMode | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM with a split multiply-accumulate in binaryK formats.

    Computes ``op(a) @ op(b)``, where ``op(x) = x.T`` when the corresponding
    ``trans_*`` flag is set and ``op(x) = x`` otherwise. Unlike quantizing
    ``a`` and ``b`` before calling ``torch.matmul``, this quantizes the
    *arithmetic* of each dot product. Every partial product rounds to
    ``mul_K``/``mul_P``. When ``accumulate_quant`` is true, the running sum
    rounds to ``acc_K``/``acc_P`` after every step; otherwise, the sum stays at
    carrier precision.

    Products and sums prior to format rounding—and the format roundings
    themselves—run in a *carrier*. Unless ``carrier`` is specified, it is
    binary64 for float64 operands and binary32 for float32, float16, and
    bfloat16 operands. Every call checks both formats against the carrier. When
    the operands' *storage dtype* is narrower than the carrier, the accumulate
    format is checked against it too; unlike :func:`binaryK_quantize`, every
    value of the accumulate format must fit the storage dtype, since a sum can
    produce any value.

    Operands follow ``torch.matmul`` broadcasting and promotion rules: 1D
    operands are promoted (and their added dimension removed from the output),
    leading dimensions broadcast, and ``trans_a``/``trans_b`` apply to the last
    two dimensions. Three common cases avoid copying:

    * An operand shared across the batch is read at stride 0 rather than
      expanded.
    * The transpose of a contiguous tensor flips the kernel transpose flag
      rather than copying.
    * ``[..., M, K] @ [K, N]`` folds leading dimensions into ``M`` as a view.

    These cover the shapes used in quantized attention blocks. Under stochastic
    rounding, each output element's random stream is keyed by its index in the
    ``[batch, M, N]`` output, so folded and batched calls are bit-identical.

    This function resolves formats on every call. Callers reusing one format
    across many calls should prefer the layer factories in :mod:`mptorch.quant`
    (such as :func:`~mptorch.quant.binaryK_gemm_formats`), which resolve it
    once per layer. Use :func:`mptorch.quant.qmatmul` for differentiable
    matrix multiplication.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_K: Width in bits of the multiply format.
        mul_P: Precision of the multiply format.
        mul_bias: Exponent bias of the multiply format. Default: ``None``
            (P3109 bias: ``2**(K - P - 1)`` if signed, ``2**(K - P)`` if
            unsigned).
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding, matching ``prng_bits`` in :func:`binaryK_quantize`.
            Default: ``0``.
        accumulate_quant: Whether the running sum rounds to the accumulate
            format after every step. Default: ``True``.
        acc_K: Width of the accumulate format. Default: ``None`` (uses
            ``mul_K``).
        acc_P: Precision of the accumulate format. Default: ``None`` (uses
            ``mul_P``).
        acc_bias: Exponent bias of the accumulate format. Default: ``None``
            (P3109 bias for ``acc_K``/``acc_P``).
        acc_is_signed: Whether the accumulate format has a sign bit.
            Default: ``None`` (uses ``mul_is_signed``).
        acc_prng_bits: Random bits stochastic rounding draws for accumulate
            rounding. Default: ``0``.
        accumulate_algorithm: How products are summed. ``NAIVE`` accumulates in
            order. ``KAHAN`` adds a compensation term rounded to the accumulate
            format. ``BLOCK`` sums blocks of ``block_size`` products and adds
            each block sum to an outer total. ``TREE`` reduces each block
            pairwise before adding to the outer total. See
            :class:`mptorch.AccumulateAlgorithm`. Default:
            ``AccumulateAlgorithm.NAIVE``.
        rounding_mode: Rounding mode shared by all formats in the op.
            Default: ``RoundMode.RNE``.
        saturation_mode: Overflow behavior of the multiply format.
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Subnormal handling of the multiply format.
            Default: ``SubnormalsMode.SUBNORMALS``.
        acc_saturation_mode: Overflow behavior of the accumulate format.
            Default: ``None`` (uses ``saturation_mode``).
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        acc_subnormals_mode: Subnormal handling of the accumulate format.
            Default: ``None`` (uses ``subnormals_mode``).
        block_size: Products per block. ``BLOCK`` requires a divisor or
            multiple of 16. ``TREE`` takes a power of two in ``[2, 256]`` and
            defaults to 16. ``NAIVE`` and ``KAHAN`` accept none. Default:
            ``None``.
        outer_K: Width of the outer format that ``BLOCK`` and ``TREE`` round
            the total to after each block. Leaving ``outer_K`` and ``outer_P``
            as ``None`` keeps the total unrounded in the carrier. When given,
            the outer format governs storage-dtype checks. Default: ``None``.
        outer_P: Precision of the outer format; given together with
            ``outer_K``. Default: ``None``.
        outer_bias: Exponent bias of the outer format. Default: ``None``
            (P3109 bias for ``outer_K``/``outer_P``).
        outer_is_signed: Whether the outer format has a sign bit.
            Default: ``None`` (matches the accumulate format).
        outer_prng_bits: Random bits stochastic rounding draws for outer
            rounding. Default: ``0``.
        outer_saturation_mode: Overflow behavior of the outer format.
            Default: ``None`` (matches the accumulate format).
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        outer_subnormals_mode: Subnormal handling of the outer format.
            Default: ``None`` (matches the accumulate format).
        carrier: Carrier dtype, as for :func:`binaryK_quantize`.
            ``torch.float64`` widens narrower operands to binary64 and narrows
            the result back with a single rounding. ``torch.float32`` refuses
            float64 operands. Default: ``None`` (uses the operands' carrier).
        carrier_rounding: How the carrier rounds each product and sum before
            format rounding. ``RoundMode.RNE`` uses native round-to-nearest
            arithmetic, where double rounding can affect directed modes.
            ``RoundMode.RO`` rounds carrier operations to odd so each format
            rounds the exact value. In binary32, ``RO`` requires ``P <= 22``
            under ``RNE``/``RNA`` and ``P <= 23`` under directed modes and
            ``RO``, plus ``P + prng_bits <= 23`` under ``SR`` and ``<= 22``
            under ``SR_B``/``SR_C`` (51, 52, 52, and 51 in binary64). ``RO``
            dispatches to ``custom_matmul_*_odd`` on CPU, CUDA, and MPS
            (binary32 only on MPS). Under ``KAHAN``, ``BLOCK``, and ``TREE``,
            it uses ``*_accumulated_odd`` (requiring
            ``MPTORCH_ODD_ACCUMULATED=1``) and checks the outer format too.
            With ``accumulate_quant=False``, only the product rounds to odd.
            See :doc:`/kernels/arithmetic`, "What the carrier rounds".
            Default: ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If a carrier cannot hold a format (as in
            :func:`binaryK_quantize`), if the result format has more precision
            than a narrower storage dtype, or if ``carrier`` is invalid or
            narrower than the operands. Also raised if ``block_size`` or the
            outer format conflicts with ``accumulate_algorithm``, if
            ``carrier_rounding`` is invalid or exceeds round-to-odd limits, or
            if leading dimensions do not broadcast.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If inner dimensions do not match, operands differ in
            dtype or device, or an operand requires grad under grad mode (use
            :func:`mptorch.quant.qmatmul`).

    Warns:
        FormatRangeWarning: If a format's range exceeds the carrier's, or if
            the format holding the result (accumulate or outer) has values a
            narrower storage dtype cannot represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> binaryK_matmul(a, a, mul_K=8, mul_P=4)
        tensor([[ 7., 10.],
                [15., 22.]])
        >>> binaryK_matmul(a, a, mul_K=8, mul_P=3)
        tensor([[ 7., 10.],
                [16., 24.]])

    With three stored mantissa bits (``P=4``) every product and sum is exact.
    With two (``P=3``) the sums 15 and 22 are rounded to 16 and 24.
    """
    # A NAIVE call sets none of the accumulation keywords, and resolves
    # through the NAIVE builder with the same keywords as before the other
    # algorithms existed; this test is all it pays for them.
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_K is None
        and outer_P is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _binaryK_spec(
            mul_K=mul_K,
            mul_P=mul_P,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_K=acc_K,
            acc_P=acc_P,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            acc_subnormals_mode=acc_subnormals_mode,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _binaryK_accumulated_spec(
            mul_K=mul_K,
            mul_P=mul_P,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_K=acc_K,
            acc_P=acc_P,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            acc_subnormals_mode=acc_subnormals_mode,
            carrier=carrier,
            block_size=block_size,
            outer_K=outer_K,
            outer_P=outer_P,
            outer_bias=outer_bias,
            outer_is_signed=outer_is_signed,
            outer_prng_bits=outer_prng_bits,
            outer_saturation_mode=outer_saturation_mode,
            outer_domain=outer_domain,
            outer_subnormals_mode=outer_subnormals_mode,
        )
    else:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_K is not None
            or outer_P is not None
            or outer_bias is not None
        ):
            spec = _binaryK_accumulated_odd_spec(
                mul_K=mul_K,
                mul_P=mul_P,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                accumulate_quant=accumulate_quant,
                acc_K=acc_K,
                acc_P=acc_P,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                subnormals_mode=subnormals_mode,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                acc_subnormals_mode=acc_subnormals_mode,
                carrier=carrier,
                block_size=block_size,
                outer_K=outer_K,
                outer_P=outer_P,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                outer_subnormals_mode=outer_subnormals_mode,
            )
        else:
            spec = _binaryK_odd_spec(
                mul_K=mul_K,
                mul_P=mul_P,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                accumulate_quant=accumulate_quant,
                acc_K=acc_K,
                acc_P=acc_P,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                subnormals_mode=subnormals_mode,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                acc_subnormals_mode=acc_subnormals_mode,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


def _binaryK_fma_spec(
    *,
    fma_K: int,
    fma_P: int,
    fma_bias: int | None = None,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`binaryK_matmul_fma`'s format into a ``_GemmSpec``.

    That function documents the arguments. With ``fma_quant=False`` no format
    rounds anything and no format's values are stored, so the carriers have
    nothing to check.
    """
    if fma_bias is None:
        fma_bias = _binaryK_bias(fma_K, fma_P, fma_is_signed)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_matmul_fma")
    rounded: list[_Format] = []
    stored: tuple[_Stored, ...] = ()
    if fma_quant:
        fma = (fma_K, fma_P, fma_bias, fma_is_signed, saturation_mode, domain, subnormals_mode)
        rounded.append((_binaryK_findings, (*fma, fma_prng_bits)))
        stored = ((_check_binaryK_storage, fma),)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_binaryK_fma.default,
        (
            fma_quant,
            fma_K,
            fma_P,
            fma_bias,
            fma_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            subnormals_mode.value,
            fma_prng_bits,
        ),
        stored,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def binaryK_matmul_fma(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fma_K: int,
    fma_P: int,
    fma_bias: int | None = None,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    block_size: int | None = None,
    outer_K: int | None = None,
    outer_P: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    outer_subnormals_mode: SubnormalsMode | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM with a fused multiply-add in a binaryK format.

    This is the fused counterpart of :func:`binaryK_matmul`. Each dot-product
    step computes ``s + a * b`` as a single fused multiply-add and rounds once,
    with no separate product rounding. Because a hardware FMA unit rounds only
    its output, one ``fma_K``/``fma_P`` format replaces the ``mul_*``/``acc_*``
    pair. With ``fma_quant=False``, no format rounding occurs and the GEMM runs
    entirely in the carrier.

    Operands follow ``torch.matmul`` rules. Carrier selection, storage checks,
    and per-call format resolution match :func:`binaryK_matmul`.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        fma_K: Width in bits of the fused step's format.
        fma_P: Precision of the fused step's format.
        fma_bias: Exponent bias of the fused step's format. Default: ``None``
            (P3109 bias: ``2**(K - P - 1)`` if signed, ``2**(K - P)`` if
            unsigned).
        fma_is_signed: Whether the format has a sign bit. Default: ``True``.
        fma_quant: Whether to round the fused step to the format.
            Default: ``True``.
        fma_prng_bits: Random bits stochastic rounding draws for the fused
            rounding, matching ``prng_bits`` in :func:`binaryK_quantize`.
            Default: ``0``.
        accumulate_algorithm: Summation algorithm, as for
            :func:`binaryK_matmul` with the fused step in place of the split
            step. ``TREE`` raises because a fused step has no separate product
            term to sum pairwise. Default: ``AccumulateAlgorithm.NAIVE``.
        rounding_mode: Rounding mode of the fused step. Default:
            ``RoundMode.RNE``.
        saturation_mode: Overflow behavior of the format. Default:
            ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Subnormal handling of the format. Default:
            ``SubnormalsMode.SUBNORMALS``.
        block_size: Products per block, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_K: Width of the outer format, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_P: Precision of the outer format, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_bias: Exponent bias of the outer format, as for
            :func:`binaryK_matmul`. Default: ``None``.
        outer_is_signed: Whether the outer format has a sign bit.
            Default: ``None`` (uses ``fma_is_signed``).
        outer_prng_bits: Random bits for outer rounding, as for
            :func:`binaryK_matmul`. Default: ``0``.
        outer_saturation_mode: Overflow behavior of the outer format.
            Default: ``None`` (uses ``saturation_mode``).
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        outer_subnormals_mode: Subnormal handling of the outer format.
            Default: ``None`` (uses ``subnormals_mode``).
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`;
            ``RoundMode.RO`` requires ``fma_quant=True``. Default:
            ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: In the cases listed for :func:`binaryK_matmul`, and for
            ``accumulate_algorithm=TREE`` or ``carrier_rounding=RO`` with
            ``fma_quant=False``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If inner dimensions do not match, operands differ in
            dtype or device, or an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If the format's range exceeds the carrier's, or if
            the format has values a narrower storage dtype cannot represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> binaryK_matmul_fma(a, a, fma_K=8, fma_P=3)
        tensor([[ 7., 10.],
                [16., 24.]])
    """
    # A NAIVE call sets none of the accumulation keywords, and resolves
    # through the NAIVE builder with the same keywords as before the other
    # algorithms existed; this test is all it pays for them.
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_K is None
        and outer_P is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _binaryK_fma_spec(
            fma_K=fma_K,
            fma_P=fma_P,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _binaryK_fma_accumulated_spec(
            fma_K=fma_K,
            fma_P=fma_P,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            carrier=carrier,
            block_size=block_size,
            outer_K=outer_K,
            outer_P=outer_P,
            outer_bias=outer_bias,
            outer_is_signed=outer_is_signed,
            outer_prng_bits=outer_prng_bits,
            outer_saturation_mode=outer_saturation_mode,
            outer_domain=outer_domain,
            outer_subnormals_mode=outer_subnormals_mode,
        )
    else:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_K is not None
            or outer_P is not None
            or outer_bias is not None
        ):
            spec = _binaryK_fma_accumulated_odd_spec(
                fma_K=fma_K,
                fma_P=fma_P,
                fma_bias=fma_bias,
                fma_is_signed=fma_is_signed,
                fma_quant=fma_quant,
                fma_prng_bits=fma_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                subnormals_mode=subnormals_mode,
                carrier=carrier,
                block_size=block_size,
                outer_K=outer_K,
                outer_P=outer_P,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                outer_subnormals_mode=outer_subnormals_mode,
            )
        else:
            spec = _binaryK_fma_odd_spec(
                fma_K=fma_K,
                fma_P=fma_P,
                fma_bias=fma_bias,
                fma_is_signed=fma_is_signed,
                fma_quant=fma_quant,
                fma_prng_bits=fma_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                subnormals_mode=subnormals_mode,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


# --- palette GEMMs, whose format is chosen per output element ----------------


def _binaryK_mixed_spec(
    *,
    mul_K: Sequence[int],
    mul_P: Sequence[int],
    mul_bias: int | Sequence[int] | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_K: int | Sequence[int] | None = None,
    acc_P: int | Sequence[int] | None = None,
    acc_bias: int | Sequence[int] | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`binaryK_matmul_mixed`'s palette into a ``_GemmSpec``.

    That function documents the arguments. This one turns every palette
    argument into a list of the palette's length, with each entry's defaults
    filled in, and raises binary64's errors.
    """
    mul_K_l, mul_P_l, n = _palette_pair(mul_K, mul_P, "mul_P", "binaryK_matmul_mixed")
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_matmul_mixed")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "binaryK_matmul_mixed's accumulate format",
    )
    if acc_subnormals_mode is None:
        acc_subnormals_mode = subnormals_mode

    mul_bias_l = _binaryK_palette_bias(mul_bias, mul_K_l, mul_P_l, mul_is_signed, "mul_bias")
    if accumulate_quant:
        acc_K_l = _palette_list_or(acc_K, mul_K_l, n, "acc_K")
        acc_P_l = _palette_list_or(acc_P, mul_P_l, n, "acc_P")
        acc_bias_l = _binaryK_palette_bias(acc_bias, acc_K_l, acc_P_l, acc_is_signed, "acc_bias")
    else:
        acc_K_l = [0] * n
        acc_P_l = [0] * n
        acc_bias_l = [0] * n

    rounded = _palette_formats(
        _binaryK_findings,
        zip(mul_K_l, mul_P_l, mul_bias_l, strict=True),
        (mul_is_signed, saturation_mode, domain, subnormals_mode, mul_prng_bits),
    )
    stored: tuple[_Stored, ...] = ()
    if accumulate_quant:
        acc_widths = tuple(zip(acc_K_l, acc_P_l, acc_bias_l, strict=True))
        acc_shared = (acc_is_signed, acc_saturation_mode, acc_domain, acc_subnormals_mode)
        rounded += _palette_formats(_binaryK_findings, acc_widths, (*acc_shared, acc_prng_bits))
        stored = _palette_formats(_check_binaryK_storage, acc_widths, acc_shared)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_binaryK_mixed.default,
        (
            mul_K_l,
            mul_P_l,
            mul_bias_l,
            mul_is_signed,
            accumulate_quant,
            acc_K_l,
            acc_P_l,
            acc_bias_l,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            subnormals_mode.value,
            _saturation_code(acc_saturation_mode, acc_domain),
            acc_subnormals_mode.value,
            mul_prng_bits,
            acc_prng_bits,
        ),
        stored,
        mixed=True,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def binaryK_matmul_mixed(
    a: torch.Tensor,
    b: torch.Tensor,
    prec_idx: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    mul_K: Sequence[int],
    mul_P: Sequence[int],
    mul_bias: int | Sequence[int] | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_K: int | Sequence[int] | None = None,
    acc_P: int | Sequence[int] | None = None,
    acc_bias: int | Sequence[int] | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM whose binaryK format varies per output element.

    This is the palette counterpart of :func:`binaryK_matmul`. It uses the same
    split multiply-accumulate arithmetic, but ``prec_idx`` selects each output
    element's multiply and accumulate formats from a *palette* of up to 8
    entries.

    ``mul_K`` and ``mul_P`` are per-entry sequences whose common length is the
    palette size ``n``. Other palette arguments accept a scalar (broadcast to
    all entries), an ``n``-length sequence, or ``None``. ``None`` applies the
    same defaults as :func:`binaryK_matmul`: ``acc_*`` falls back to the
    entry's ``mul_*`` value, and biases default to P3109. Every format is
    checked against the carrier, and every accumulate format against a narrower
    storage dtype.

    ``prec_idx`` selects a palette entry per output element. Its shape must be
    ``[M, N]`` (dense), ``[M, 1]`` (per row), or ``[1, N]`` (per column), with
    an optional leading batch dimension of ``B`` or 1. The batch is never
    folded into ``M`` because the map is indexed by output element.

    Any integer dtype and layout is accepted. A contiguous ``int32`` map
    already on ``a``'s device is used directly; otherwise it is converted per
    call. On CUDA, bounds checking copies min/max indices to the host and
    stalls the device, so the result is cached by tensor identity and version.
    Reuse one map tensor across calls to avoid repeated checks.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        prec_idx: Palette index of each output element, in ``[0, n)``.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_K: Width in bits of each entry's multiply format.
        mul_P: Precision of each entry's multiply format.
        mul_bias: Exponent bias of each entry's multiply format.
            Default: ``None`` (P3109 bias per entry).
        mul_is_signed: Whether the multiply formats have a sign bit; shared by
            the palette. Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding; shared by the palette. Default: ``0``.
        accumulate_quant: Whether the running sum rounds to the accumulate
            format after every step. Default: ``True``.
        acc_K: Width of each entry's accumulate format. Default: ``None``
            (uses the ``mul_K`` entry).
        acc_P: Precision of each entry's accumulate format. Default: ``None``
            (uses the ``mul_P`` entry).
        acc_bias: Exponent bias of each entry's accumulate format.
            Default: ``None`` (P3109 bias per entry).
        acc_is_signed: Whether the accumulate formats have a sign bit.
            Default: ``None`` (uses ``mul_is_signed``).
        acc_prng_bits: Random bits stochastic rounding draws for accumulate
            rounding. Default: ``0``.
        accumulate_algorithm: Summation algorithm; palette ops support
            ``NAIVE`` only. Default: ``AccumulateAlgorithm.NAIVE``.
        rounding_mode: Rounding mode of every format. Default:
            ``RoundMode.RNE``.
        saturation_mode: Overflow behavior of the multiply formats.
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Subnormal handling of the multiply formats.
            Default: ``SubnormalsMode.SUBNORMALS``.
        acc_saturation_mode: Overflow behavior of the accumulate formats.
            Default: ``None`` (uses ``saturation_mode``).
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        acc_subnormals_mode: Subnormal handling of the accumulate formats.
            Default: ``None`` (uses ``subnormals_mode``).
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to every palette entry. ``RoundMode.RO`` runs the palette
            round-to-odd op and checks each entry's ``P`` (or ``P + prng_bits``
            under stochastic modes) against the limits. Default:
            ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If the palette is empty or has mismatched lengths, if a
            carrier cannot hold an entry, or if an output entry exceeds a
            narrower storage dtype's precision. Also raised if ``carrier`` is
            invalid or narrower than the operands, if ``carrier_rounding`` is
            invalid or an entry exceeds round-to-odd limits, or if leading
            dimensions do not broadcast.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``n > 8``, ``prec_idx`` has the wrong shape or an
            out-of-range index, or ``accumulate_algorithm`` is not ``NAIVE``
            (a ``ValueError`` under ``carrier_rounding=RO``). Also raised if
            inner dimensions mismatch, operands differ in dtype or device, or
            an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If an entry's range exceeds the carrier's, or if an
            accumulate entry has values a narrower storage dtype cannot
            represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> prec_idx = torch.tensor([[0, 0], [0, 1]])
        >>> binaryK_matmul_mixed(a, a, prec_idx, mul_K=[8, 8], mul_P=[4, 3])
        tensor([[ 7., 10.],
                [15., 24.]])

    Three output elements use the ``P=4`` entry and are exact. The last uses
    the ``P=3`` entry, whose two mantissa bits round the sum 22 to 24.
    """
    build = _binaryK_mixed_spec
    if carrier_rounding is not _RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        build = _binaryK_mixed_odd_spec
    return _gemm_mixed_nd(
        build(
            mul_K=mul_K,
            mul_P=mul_P,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_K=acc_K,
            acc_P=acc_P,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            acc_subnormals_mode=acc_subnormals_mode,
            carrier=carrier,
        ),
        a,
        b,
        prec_idx,
        trans_a,
        trans_b,
    )


def _binaryK_fma_mixed_spec(
    *,
    fma_K: Sequence[int],
    fma_P: Sequence[int],
    fma_bias: int | Sequence[int] | None = None,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`binaryK_matmul_fma_mixed`'s palette into a ``_GemmSpec``.

    That function documents the arguments. ``fma_quant=False`` is passed on,
    for the op to reject.
    """
    fma_K_l, fma_P_l, _ = _palette_pair(fma_K, fma_P, "fma_P", "binaryK_matmul_fma_mixed")
    fma_bias_l = _binaryK_palette_bias(fma_bias, fma_K_l, fma_P_l, fma_is_signed, "fma_bias")
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_matmul_fma_mixed")
    rounded: tuple[_Format, ...] = ()
    stored: tuple[_Stored, ...] = ()
    if fma_quant:
        widths = tuple(zip(fma_K_l, fma_P_l, fma_bias_l, strict=True))
        shared = (fma_is_signed, saturation_mode, domain, subnormals_mode)
        rounded = _palette_formats(_binaryK_findings, widths, (*shared, fma_prng_bits))
        stored = _palette_formats(_check_binaryK_storage, widths, shared)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_binaryK_fma_mixed.default,
        (
            fma_quant,
            fma_K_l,
            fma_P_l,
            fma_bias_l,
            fma_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            subnormals_mode.value,
            fma_prng_bits,
        ),
        stored,
        mixed=True,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def binaryK_matmul_fma_mixed(
    a: torch.Tensor,
    b: torch.Tensor,
    prec_idx: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fma_K: Sequence[int],
    fma_P: Sequence[int],
    fma_bias: int | Sequence[int] | None = None,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized fused-multiply-add GEMM whose binaryK format varies per output element.

    This is the palette counterpart of :func:`binaryK_matmul_fma`. Each
    dot-product step is one fused multiply-add, rounded once. ``prec_idx``
    chooses each output element's binaryK format from a palette of up to 8
    entries, following the rules of :func:`binaryK_matmul_mixed`.

    ``fma_K`` and ``fma_P`` are per-entry sequences whose common length is the
    palette size ``n``. ``fma_bias`` may be a scalar, an ``n``-length sequence,
    or ``None`` for P3109 biases per entry.

    ``fma_quant=False`` is rejected because an unrounded fused step has no
    format for ``prec_idx`` to select. Use :func:`binaryK_matmul_fma` for an
    unquantized fused step.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        prec_idx: Palette index of each output element, in ``[0, n)``.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        fma_K: Width in bits of each entry's format.
        fma_P: Precision of each entry's format.
        fma_bias: Exponent bias of each entry's format. Default: ``None``
            (P3109 bias per entry).
        fma_is_signed: Whether the formats have a sign bit; shared by the
            palette. Default: ``True``.
        fma_quant: Must be ``True``. Default: ``True``.
        fma_prng_bits: Random bits stochastic rounding draws for the fused
            rounding; shared by the palette. Default: ``0``.
        accumulate_algorithm: Summation algorithm; palette ops support
            ``NAIVE`` only. Default: ``AccumulateAlgorithm.NAIVE``.
        rounding_mode: Rounding mode of every entry. Default:
            ``RoundMode.RNE``.
        saturation_mode: Overflow behavior of the formats. Default:
            ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Subnormal handling of the formats. Default:
            ``SubnormalsMode.SUBNORMALS``.
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to every palette entry. ``RoundMode.RO`` runs the palette
            round-to-odd op and checks each entry's ``P`` (or ``P + prng_bits``
            under stochastic modes) against the limits. Default:
            ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If the palette is empty or has mismatched lengths, if a
            carrier cannot hold an entry, or if an entry exceeds a narrower
            storage dtype's precision. Also raised if ``carrier`` is invalid or
            narrower than the operands, if ``carrier_rounding`` is invalid or
            an entry exceeds round-to-odd limits, or if leading dimensions do
            not broadcast.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``fma_quant`` is false or ``accumulate_algorithm`` is
            not ``NAIVE`` (each a ``ValueError`` under ``carrier_rounding=RO``),
            or if ``n > 8`` or ``prec_idx`` is invalid. Also raised if inner
            dimensions mismatch, operands differ in dtype or device, or an
            operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If an entry's range exceeds the carrier's, or if an
            entry has values a narrower storage dtype cannot represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> prec_idx = torch.tensor([[0, 0], [0, 1]])
        >>> binaryK_matmul_fma_mixed(a, a, prec_idx, fma_K=[8, 8], fma_P=[4, 3])
        tensor([[ 7., 10.],
                [15., 24.]])
    """
    build = _binaryK_fma_mixed_spec
    if carrier_rounding is not _RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        build = _binaryK_fma_mixed_odd_spec
    return _gemm_mixed_nd(
        build(
            fma_K=fma_K,
            fma_P=fma_P,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            subnormals_mode=subnormals_mode,
            carrier=carrier,
        ),
        a,
        b,
        prec_idx,
        trans_a,
        trans_b,
    )


# --- KAHAN, BLOCK and TREE: the *_accumulated ops (see `_accumulate`) --------


def _binaryK_accumulated_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    block_size: int | None = None,
    outer_K: int | None = None,
    outer_P: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    outer_subnormals_mode: SubnormalsMode | None = None,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_binaryK_spec` for any accumulate algorithm; ``formats`` are its keywords."""
    spec = _binaryK_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    acc_is_signed, acc_saturation, acc_subnormals = spec.args[8], spec.args[13], spec.args[14]
    accumulation = _binaryK_accumulation(
        accumulate_algorithm,
        block_size,
        outer_K,
        outer_P,
        outer_bias,
        acc_is_signed if outer_is_signed is None else outer_is_signed,
        *_role_saturation(
            outer_saturation_mode,
            outer_domain,
            _saturation_from_code(acc_saturation),
            "binaryK_matmul's outer format",
        ),
        SubnormalsMode(acc_subnormals) if outer_subnormals_mode is None else outer_subnormals_mode,
        outer_prng_bits,
        has_product=True,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec, torch.ops.mptorch.custom_matmul_binaryK_accumulated.default, accumulation
    )


def _binaryK_fma_accumulated_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    block_size: int | None = None,
    outer_K: int | None = None,
    outer_P: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    outer_subnormals_mode: SubnormalsMode | None = None,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_binaryK_fma_spec` for any accumulate algorithm; ``formats`` are its keywords."""
    spec = _binaryK_fma_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    fma_is_signed, fma_saturation, fma_subnormals = spec.args[4], spec.args[7], spec.args[8]
    accumulation = _binaryK_accumulation(
        accumulate_algorithm,
        block_size,
        outer_K,
        outer_P,
        outer_bias,
        fma_is_signed if outer_is_signed is None else outer_is_signed,
        *_role_saturation(
            outer_saturation_mode,
            outer_domain,
            _saturation_from_code(fma_saturation),
            "binaryK_matmul_fma's outer format",
        ),
        SubnormalsMode(fma_subnormals) if outer_subnormals_mode is None else outer_subnormals_mode,
        outer_prng_bits,
        has_product=False,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec, torch.ops.mptorch.custom_matmul_binaryK_fma_accumulated.default, accumulation
    )


# --- the carrier step rounded to odd: the *_odd ops (see `_odd`) -------------


def _binaryK_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_binaryK_spec` with the carrier step rounded to odd; ``formats`` are its keywords."""
    _checked_naive(accumulate_algorithm)
    spec = _binaryK_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # mul_P [1], accumulate_quant [4], acc_P [6], round_mode [10], prng [15], [16]
    slots = [("multiply", a[1], a[15])] + ([("accumulate", a[6], a[16])] if a[4] else [])
    return _odd(spec, torch.ops.mptorch.custom_matmul_binaryK_odd.default, slots, RoundMode(a[10]))


def _binaryK_fma_odd_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    fma_quant: bool = True,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_binaryK_fma_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    _checked_fma_quant(fma_quant)
    spec = _binaryK_fma_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # fma_P [2], round_mode [6], fma_prng_bits [9]
    return _odd(
        spec,
        torch.ops.mptorch.custom_matmul_binaryK_fma_odd.default,
        [("fused", a[2], a[9])],
        RoundMode(a[6]),
    )


def _binaryK_mixed_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_binaryK_mixed_spec` with the carrier step rounded to odd, every entry checked."""
    _checked_naive(accumulate_algorithm)
    spec = _binaryK_mixed_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # mul_P [1], accumulate_quant [4], acc_P [6], round_mode [10], prng [15], [16]
    slots = _palette_slots("multiply", a[1], a[15])
    if a[4]:
        slots += _palette_slots("accumulate", a[6], a[16])
    op = torch.ops.mptorch.custom_matmul_binaryK_mixed_odd.default
    return _odd(spec, op, slots, RoundMode(a[10]))


def _binaryK_fma_mixed_odd_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    fma_quant: bool = True,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_binaryK_fma_mixed_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    _checked_fma_quant(fma_quant)
    spec = _binaryK_fma_mixed_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # fma_P [2], round_mode [6], fma_prng_bits [9]
    op = torch.ops.mptorch.custom_matmul_binaryK_fma_mixed_odd.default
    return _odd(spec, op, _palette_slots("fused", a[2], a[9]), RoundMode(a[6]))


def _binaryK_accumulated_odd_spec(**keywords: Any) -> _GemmSpec:
    """:func:`_binaryK_accumulated_spec` with the carrier step rounded to odd."""
    spec = _binaryK_accumulated_spec(**keywords)
    a = spec.args  # as _binaryK_odd_spec's, then the tail from [17]
    slots = [("multiply", a[1], a[15])] + ([("accumulate", a[6], a[16])] if a[4] else [])
    op = torch.ops.mptorch.custom_matmul_binaryK_accumulated_odd.default
    return _odd_accumulated(spec, op, slots, 17, False, a[10])


def _binaryK_fma_accumulated_odd_spec(*, fma_quant: bool = True, **keywords: Any) -> _GemmSpec:
    """:func:`_binaryK_fma_accumulated_spec` with the carrier step rounded to odd."""
    _checked_fma_quant(fma_quant)
    spec = _binaryK_fma_accumulated_spec(fma_quant=fma_quant, **keywords)
    a = spec.args  # as _binaryK_fma_odd_spec's, then the tail from [10]
    op = torch.ops.mptorch.custom_matmul_binaryK_fma_accumulated_odd.default
    return _odd_accumulated(spec, op, [("fused", a[2], a[9])], 10, False, a[6])
