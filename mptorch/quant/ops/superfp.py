"""Flat functions for superfp: elementwise quantizers and one wrapper per GEMM op.

This is the superfp counterpart of ``binaryk``, laid out the same way:
elementwise quantizers, GEMM wrappers following their spec builders, and
builders for the ``*_accumulated`` and round-to-odd variants at the end.
"""

from collections.abc import Sequence
from typing import Any

import torch

from mptorch import AccumulateAlgorithm, Domain, RoundMode, SaturationMode
from mptorch.number.base import _resolve_domain
from mptorch.number.modes import _saturation_code, _saturation_from_code
from mptorch.number.superfp import (
    _check_superfp_storage,
    _superfp_findings,
    _superfp_storage_findings,
    check_superfp_carrier,
)

from ._accumulate import _accumulated, _superfp_accumulation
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
    _GemmSpec,
    _palette_list,
    _palette_list_or,
    _palette_pair,
    _quant_spec,
    _QuantSpec,
)

# --- elementwise quantizers --------------------------------------------------


def superfp_quantize(
    x: torch.Tensor,
    man_bits: int,
    exp_bits: int,
    normal_binades: int,
    bias: int,
    prng_bits: int = 0,
    is_signed: bool = True,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a superfp (supernormal) format.

    The format has ``man_bits`` stored mantissa bits and ``exp_bits`` exponent
    bits, with mantissas only in the top ``normal_binades`` binades. Codes in
    lower binades encode zero and successive powers of two below the normal
    region, the *supernormals*. Values below the smallest supernormal round to
    zero or to that supernormal according to ``rounding_mode``.

    Because superfp has no subnormals, there is no ``subnormals_mode``.
    ``bias`` is required because there is no standard default (see
    :class:`mptorch.SuperFP`). Supported dtypes, carrier selection, storage
    checks, ``prng_bits``, and differentiability follow
    :func:`binaryK_quantize`.

    Args:
        x: Tensor to round; float32, float64, float16, or bfloat16.
        man_bits: Stored mantissa bits of a normal binade.
        exp_bits: Number of exponent bits.
        normal_binades: Number of top binades that have a mantissa; the
            ``2**man_bits`` codes of each lower binade encode supernormal
            powers of two instead.
        bias: Exponent bias.
        prng_bits: Number of random bits stochastic rounding modes draw below
            the format's last mantissa bit; ignored by other modes.
            Default: ``0``.
        is_signed: Whether the format has a sign bit. Default: ``True``.
        rounding_mode: How a value between two representable values is rounded.
            Default: ``RoundMode.RNE``.
        saturation_mode: Behavior for values beyond the largest finite value.
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        carrier: Carrier dtype, as for :func:`binaryK_quantize`. Default:
            ``None`` (uses ``x``'s own carrier).

    Returns:
        A new tensor of ``x``'s shape and dtype holding the rounded values.

    Raises:
        ValueError: If the carrier cannot hold the format (excess precision,
            ``man_bits + prng_bits`` past the carrier mantissa, exponent width
            over 30 bits, out-of-range bias, ``normal_binades`` outside
            ``1 .. 2**exp_bits - 1``, or no finite normal values). Also raised
            if the storage dtype holds no nonzero values, or if ``carrier`` is
            invalid or narrower than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode.

    Warns:
        FormatRangeWarning: If the format's range exceeds the carrier's, or if
            a result at an edge of the range is not representable in a narrower
            storage dtype.

    Example::

        >>> x = torch.tensor([1.1, 3.3, 0.05])
        >>> superfp_quantize(x, man_bits=3, exp_bits=4, normal_binades=8, bias=7)
        tensor([1.0000, 3.2500, 0.0625])

    With ``bias=7`` the eight normal binades start at 2, so 3.3 is rounded on
    a grid of step 0.25. 1.1 and 0.05 fall in the supernormal region and are
    rounded to a power of two.
    """
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_quantize")
    check_superfp_carrier(
        man_bits,
        exp_bits,
        normal_binades,
        bias,
        is_signed,
        saturation_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_superfp_storage(
            man_bits,
            exp_bits,
            normal_binades,
            bias,
            is_signed,
            saturation_mode,
            domain,
            storage=dtype,
            elementwise=True,
        )

    out = torch.ops.mptorch.superfp_quant.default(
        _quantizer_operand(x, widen),
        man_bits,
        exp_bits,
        normal_binades,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
    )
    return _narrowed(out, dtype) if widen else out


def superfp_quantize_(
    x: torch.Tensor,
    man_bits: int,
    exp_bits: int,
    normal_binades: int,
    bias: int,
    prng_bits: int = 0,
    is_signed: bool = True,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a superfp format, in place.

    This is the in-place version of :func:`superfp_quantize`. It accepts the
    same arguments, performs the same format checks, and writes the result over
    ``x`` without allocating an output tensor. Its use cases and refused inputs
    (non-contiguous tensors, CUDA views off a 16-byte boundary, and a
    ``carrier`` wider than ``x``) match :func:`binaryK_quantize_`.

    Args:
        x: Contiguous tensor to round and overwrite; float32, float64, float16,
            or bfloat16.
        man_bits: Stored mantissa bits of a normal binade (see
            :func:`superfp_quantize`).
        exp_bits: Number of exponent bits (see :func:`superfp_quantize`).
        normal_binades: Number of top binades with a mantissa (see
            :func:`superfp_quantize`).
        bias: Exponent bias (see :func:`superfp_quantize`).
        prng_bits: Random bits for stochastic rounding (see
            :func:`superfp_quantize`). Default: ``0``.
        is_signed: Whether the format has a sign bit (see
            :func:`superfp_quantize`). Default: ``True``.
        rounding_mode: Rounding mode (see :func:`superfp_quantize`).
            Default: ``RoundMode.RNE``.
        saturation_mode: Overflow behavior (see :func:`superfp_quantize`).
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        carrier: ``None`` or the carrier ``x`` already uses. Default: ``None``.

    Returns:
        ``x`` itself, overwritten with the rounded values.

    Raises:
        ValueError: As for :func:`superfp_quantize`, and if ``carrier`` is
            wider than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode, is not
            contiguous, or is a CUDA view off a 16-byte boundary.

    Warns:
        FormatRangeWarning: As for :func:`superfp_quantize`.

    Example::

        >>> x = torch.tensor([1.1, 3.3, 0.05])
        >>> superfp_quantize_(x, man_bits=3, exp_bits=4, normal_binades=8, bias=7)
        tensor([1.0000, 3.2500, 0.0625])
        >>> x
        tensor([1.0000, 3.2500, 0.0625])
    """
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_quantize")
    check_superfp_carrier(
        man_bits,
        exp_bits,
        normal_binades,
        bias,
        is_signed,
        saturation_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_superfp_storage(
            man_bits,
            exp_bits,
            normal_binades,
            bias,
            is_signed,
            saturation_mode,
            domain,
            storage=dtype,
            elementwise=True,
        )
    if widen:
        _refuse_widening_in_place("superfp_quantize", dtype)

    torch.ops.mptorch.superfp_quant_.default(
        x,
        man_bits,
        exp_bits,
        normal_binades,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
    )
    return x


def _superfp_quant_spec(
    man_bits: int,
    exp_bits: int,
    normal_binades: int,
    bias: int,
    prng_bits: int,
    is_signed: bool,
    rounding_mode: RoundMode,
    saturation_mode: SaturationMode,
    *,
    carrier: torch.dtype | None,
    in_place: bool,
    domain: Domain,
) -> _QuantSpec:
    """Resolve a :func:`superfp_quantize` call (or a :func:`superfp_quantize_`
    one) once, for :class:`mptorch.quant.Quant`. The saturation mode and
    ``domain`` are resolved, as a format stores them."""
    ops = (torch.ops.mptorch.superfp_quant.default, torch.ops.mptorch.superfp_quant_.default)
    args = (
        man_bits,
        exp_bits,
        normal_binades,
        bias,
        prng_bits,
        is_signed,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
    )
    fields = (man_bits, exp_bits, normal_binades, bias, is_signed, saturation_mode, domain)
    return _quant_spec(
        ops,
        args,
        "superfp_quantize",
        in_place,
        carrier,
        lambda c: _superfp_findings(*fields, prng_bits, c),
        lambda dtype, elementwise: _superfp_storage_findings(*fields, dtype, elementwise),
    )


# --- single-format GEMMs -----------------------------------------------------


def _superfp_spec(
    *,
    mul_man_bits: int,
    mul_exp_bits: int,
    mul_normal_binades: int,
    mul_bias: int,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_man_bits: int | None = None,
    acc_exp_bits: int | None = None,
    acc_normal_binades: int | None = None,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`superfp_matmul`'s formats into a ``_GemmSpec``.

    That function documents the arguments. This one fills in the ``acc_*``
    fallbacks to the multiply format and the zeroed accumulate format of
    ``accumulate_quant=False``, and raises binary64's errors.
    """
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_matmul")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "superfp_matmul's accumulate format",
    )
    if accumulate_quant:
        acc_man_bits = mul_man_bits if acc_man_bits is None else acc_man_bits
        acc_exp_bits = mul_exp_bits if acc_exp_bits is None else acc_exp_bits
        acc_normal_binades = (
            mul_normal_binades if acc_normal_binades is None else acc_normal_binades
        )
        acc_bias = mul_bias if acc_bias is None else acc_bias
    else:
        acc_man_bits = acc_man_bits or 0
        acc_exp_bits = acc_exp_bits or 0
        acc_normal_binades = acc_normal_binades or 0
        acc_bias = acc_bias or 0

    mul = (
        mul_man_bits,
        mul_exp_bits,
        mul_normal_binades,
        mul_bias,
        mul_is_signed,
        saturation_mode,
        domain,
    )
    rounded: list[_Format] = [(_superfp_findings, (*mul, mul_prng_bits))]
    stored: tuple[_Stored, ...] = ()
    if accumulate_quant:
        acc = (
            acc_man_bits,
            acc_exp_bits,
            acc_normal_binades,
            acc_bias,
            acc_is_signed,
            acc_saturation_mode,
            acc_domain,
        )
        rounded.append((_superfp_findings, (*acc, acc_prng_bits)))
        stored = ((_check_superfp_storage, acc),)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_superfp.default,
        (
            mul_man_bits,
            mul_exp_bits,
            mul_normal_binades,
            mul_bias,
            mul_is_signed,
            accumulate_quant,
            acc_man_bits,
            acc_exp_bits,
            acc_normal_binades,
            acc_bias,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            _saturation_code(acc_saturation_mode, acc_domain),
            mul_prng_bits,
            acc_prng_bits,
        ),
        stored,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def superfp_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    mul_man_bits: int,
    mul_exp_bits: int,
    mul_normal_binades: int,
    mul_bias: int,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_man_bits: int | None = None,
    acc_exp_bits: int | None = None,
    acc_normal_binades: int | None = None,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    block_size: int | None = None,
    outer_man_bits: int | None = None,
    outer_exp_bits: int | None = None,
    outer_normal_binades: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM with a split multiply-accumulate in superfp formats.

    This is the superfp counterpart of :func:`binaryK_matmul`. Every partial
    product rounds to the superfp format given by ``mul_man_bits``,
    ``mul_exp_bits``, ``mul_normal_binades``, and ``mul_bias``. When
    ``accumulate_quant`` is true, the running sum rounds to the ``acc_*``
    format after every step.

    Shared behavior (``torch.matmul`` operand rules, transpose flags, carriers,
    storage checks, and per-call resolution) is documented in
    :func:`binaryK_matmul`. See :func:`superfp_quantize` for the superfp
    format.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_man_bits: Stored mantissa bits of the multiply format.
        mul_exp_bits: Exponent bits of the multiply format.
        mul_normal_binades: Number of top binades of the multiply format that
            have a mantissa.
        mul_bias: Exponent bias of the multiply format.
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding. Default: ``0``.
        accumulate_quant: Whether the running sum rounds to the accumulate
            format after every step. Default: ``True``.
        acc_man_bits: Mantissa bits of the accumulate format. Default: ``None``
            (uses ``mul_man_bits``).
        acc_exp_bits: Exponent bits of the accumulate format. Default: ``None``
            (uses ``mul_exp_bits``).
        acc_normal_binades: Normal binades of the accumulate format.
            Default: ``None`` (uses ``mul_normal_binades``).
        acc_bias: Exponent bias of the accumulate format. Default: ``None``
            (uses ``mul_bias``).
        acc_is_signed: Whether the accumulate format has a sign bit.
            Default: ``None`` (uses ``mul_is_signed``).
        acc_prng_bits: Random bits stochastic rounding draws for accumulate
            rounding. Default: ``0``.
        accumulate_algorithm: Summation algorithm, as for
            :func:`binaryK_matmul`. Default: ``AccumulateAlgorithm.NAIVE``.
        rounding_mode: Rounding mode of both formats. Default:
            ``RoundMode.RNE``.
        saturation_mode: Overflow behavior of the multiply format.
            Default: ``SaturationMode.SAT_NONE``.
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        acc_saturation_mode: Overflow behavior of the accumulate format.
            Default: ``None`` (uses ``saturation_mode``).
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        block_size: Products per block, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_man_bits: Mantissa bits of the outer format that ``BLOCK`` and
            ``TREE`` round the total to after each block (analogous to
            ``outer_K`` in :func:`binaryK_matmul`). Give all four outer fields
            (``outer_man_bits``, ``outer_exp_bits``, ``outer_normal_binades``,
            ``outer_bias``) together, or omit all to leave the total in the
            carrier. Default: ``None``.
        outer_exp_bits: Exponent bits of the outer format. Default: ``None``.
        outer_normal_binades: Normal binades of the outer format.
            Default: ``None``.
        outer_bias: Exponent bias of the outer format. Default: ``None``.
        outer_is_signed: Whether the outer format has a sign bit.
            Default: ``None`` (matches the accumulate format).
        outer_prng_bits: Random bits stochastic rounding draws for outer
            rounding. Default: ``0``.
        outer_saturation_mode: Overflow behavior of the outer format.
            Default: ``None`` (matches the accumulate format).
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`.
            Default: ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If a carrier cannot hold a format (as for
            :func:`superfp_quantize`), or in the other cases listed for
            :func:`binaryK_matmul`.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If inner dimensions do not match, operands differ in
            dtype or device, or an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If a format's range exceeds the carrier's, or if
            the format holding the result has values a narrower storage dtype
            cannot represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> superfp_matmul(
        ...     a, a, mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=8, mul_bias=7
        ... )
        tensor([[ 7., 10.],
                [15., 22.]])
    """
    # A NAIVE call sets none of the accumulation keywords, and resolves
    # through the NAIVE builder with the same keywords as before the other
    # algorithms existed; this test is all it pays for them.
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_man_bits is None
        and outer_exp_bits is None
        and outer_normal_binades is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _superfp_spec(
            mul_man_bits=mul_man_bits,
            mul_exp_bits=mul_exp_bits,
            mul_normal_binades=mul_normal_binades,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_man_bits=acc_man_bits,
            acc_exp_bits=acc_exp_bits,
            acc_normal_binades=acc_normal_binades,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _superfp_accumulated_spec(
            mul_man_bits=mul_man_bits,
            mul_exp_bits=mul_exp_bits,
            mul_normal_binades=mul_normal_binades,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_man_bits=acc_man_bits,
            acc_exp_bits=acc_exp_bits,
            acc_normal_binades=acc_normal_binades,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            carrier=carrier,
            block_size=block_size,
            outer_man_bits=outer_man_bits,
            outer_exp_bits=outer_exp_bits,
            outer_normal_binades=outer_normal_binades,
            outer_bias=outer_bias,
            outer_is_signed=outer_is_signed,
            outer_prng_bits=outer_prng_bits,
            outer_saturation_mode=outer_saturation_mode,
            outer_domain=outer_domain,
        )
    else:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_man_bits is not None
            or outer_exp_bits is not None
            or outer_normal_binades is not None
            or outer_bias is not None
        ):
            spec = _superfp_accumulated_odd_spec(
                mul_man_bits=mul_man_bits,
                mul_exp_bits=mul_exp_bits,
                mul_normal_binades=mul_normal_binades,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                accumulate_quant=accumulate_quant,
                acc_man_bits=acc_man_bits,
                acc_exp_bits=acc_exp_bits,
                acc_normal_binades=acc_normal_binades,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                carrier=carrier,
                block_size=block_size,
                outer_man_bits=outer_man_bits,
                outer_exp_bits=outer_exp_bits,
                outer_normal_binades=outer_normal_binades,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
            )
        else:
            spec = _superfp_odd_spec(
                mul_man_bits=mul_man_bits,
                mul_exp_bits=mul_exp_bits,
                mul_normal_binades=mul_normal_binades,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                accumulate_quant=accumulate_quant,
                acc_man_bits=acc_man_bits,
                acc_exp_bits=acc_exp_bits,
                acc_normal_binades=acc_normal_binades,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


def _superfp_fma_spec(
    *,
    fma_man_bits: int,
    fma_exp_bits: int,
    fma_normal_binades: int,
    fma_bias: int,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`superfp_matmul_fma`'s format into a ``_GemmSpec``.

    That function documents the arguments. With ``fma_quant=False`` no format
    rounds anything and no format's values are stored, so the carriers have
    nothing to check.
    """
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_matmul_fma")
    rounded: list[_Format] = []
    stored: tuple[_Stored, ...] = ()
    if fma_quant:
        fma = (
            fma_man_bits,
            fma_exp_bits,
            fma_normal_binades,
            fma_bias,
            fma_is_signed,
            saturation_mode,
            domain,
        )
        rounded.append((_superfp_findings, (*fma, fma_prng_bits)))
        stored = ((_check_superfp_storage, fma),)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_superfp_fma.default,
        (
            fma_quant,
            fma_man_bits,
            fma_exp_bits,
            fma_normal_binades,
            fma_bias,
            fma_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            fma_prng_bits,
        ),
        stored,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def superfp_matmul_fma(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fma_man_bits: int,
    fma_exp_bits: int,
    fma_normal_binades: int,
    fma_bias: int,
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    block_size: int | None = None,
    outer_man_bits: int | None = None,
    outer_exp_bits: int | None = None,
    outer_normal_binades: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM with a fused multiply-add in a superfp format.

    This is the superfp counterpart of :func:`binaryK_matmul_fma`. Each
    dot-product step is one fused multiply-add, rounded once to the format
    given by ``fma_man_bits``, ``fma_exp_bits``, ``fma_normal_binades``, and
    ``fma_bias`` (see :func:`superfp_quantize`). With ``fma_quant=False``, no
    format rounding occurs.

    Operands follow ``torch.matmul`` rules. Carrier selection, storage checks,
    and per-call format resolution match :func:`binaryK_matmul`.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        fma_man_bits: Stored mantissa bits of the fused step's format.
        fma_exp_bits: Exponent bits of the fused step's format.
        fma_normal_binades: Number of top binades of the fused step's format
            that have a mantissa.
        fma_bias: Exponent bias of the fused step's format.
        fma_is_signed: Whether the format has a sign bit. Default: ``True``.
        fma_quant: Whether to round the fused step to the format.
            Default: ``True``.
        fma_prng_bits: Random bits stochastic rounding draws for the fused
            rounding. Default: ``0``.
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
        block_size: Products per block, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_man_bits: Mantissa bits of the outer format that ``BLOCK`` rounds
            the total to after each block (analogous to ``outer_K`` in
            :func:`binaryK_matmul`). Give all four outer fields
            (``outer_man_bits``, ``outer_exp_bits``, ``outer_normal_binades``,
            ``outer_bias``) together, or omit all to leave the total in the
            carrier. Default: ``None``.
        outer_exp_bits: Exponent bits of the outer format. Default: ``None``.
        outer_normal_binades: Normal binades of the outer format.
            Default: ``None``.
        outer_bias: Exponent bias of the outer format. Default: ``None``.
        outer_is_signed: Whether the outer format has a sign bit.
            Default: ``None`` (uses ``fma_is_signed``).
        outer_prng_bits: Random bits stochastic rounding draws for outer
            rounding. Default: ``0``.
        outer_saturation_mode: Overflow behavior of the outer format.
            Default: ``None`` (uses ``saturation_mode``).
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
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
        >>> superfp_matmul_fma(
        ...     a, a, fma_man_bits=2, fma_exp_bits=4, fma_normal_binades=8, fma_bias=7
        ... )
        tensor([[ 7., 10.],
                [16., 24.]])
    """
    # A NAIVE call sets none of the accumulation keywords, and resolves
    # through the NAIVE builder with the same keywords as before the other
    # algorithms existed; this test is all it pays for them.
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_man_bits is None
        and outer_exp_bits is None
        and outer_normal_binades is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _superfp_fma_spec(
            fma_man_bits=fma_man_bits,
            fma_exp_bits=fma_exp_bits,
            fma_normal_binades=fma_normal_binades,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _superfp_fma_accumulated_spec(
            fma_man_bits=fma_man_bits,
            fma_exp_bits=fma_exp_bits,
            fma_normal_binades=fma_normal_binades,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            carrier=carrier,
            block_size=block_size,
            outer_man_bits=outer_man_bits,
            outer_exp_bits=outer_exp_bits,
            outer_normal_binades=outer_normal_binades,
            outer_bias=outer_bias,
            outer_is_signed=outer_is_signed,
            outer_prng_bits=outer_prng_bits,
            outer_saturation_mode=outer_saturation_mode,
            outer_domain=outer_domain,
        )
    else:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_man_bits is not None
            or outer_exp_bits is not None
            or outer_normal_binades is not None
            or outer_bias is not None
        ):
            spec = _superfp_fma_accumulated_odd_spec(
                fma_man_bits=fma_man_bits,
                fma_exp_bits=fma_exp_bits,
                fma_normal_binades=fma_normal_binades,
                fma_bias=fma_bias,
                fma_is_signed=fma_is_signed,
                fma_quant=fma_quant,
                fma_prng_bits=fma_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                carrier=carrier,
                block_size=block_size,
                outer_man_bits=outer_man_bits,
                outer_exp_bits=outer_exp_bits,
                outer_normal_binades=outer_normal_binades,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
            )
        else:
            spec = _superfp_fma_odd_spec(
                fma_man_bits=fma_man_bits,
                fma_exp_bits=fma_exp_bits,
                fma_normal_binades=fma_normal_binades,
                fma_bias=fma_bias,
                fma_is_signed=fma_is_signed,
                fma_quant=fma_quant,
                fma_prng_bits=fma_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


# --- palette GEMMs, whose format is chosen per output element ----------------


def _superfp_mixed_spec(
    *,
    mul_man_bits: Sequence[int],
    mul_exp_bits: Sequence[int],
    mul_normal_binades: int | Sequence[int],
    mul_bias: int | Sequence[int],
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_man_bits: int | Sequence[int] | None = None,
    acc_exp_bits: int | Sequence[int] | None = None,
    acc_normal_binades: int | Sequence[int] | None = None,
    acc_bias: int | Sequence[int] | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`superfp_matmul_mixed`'s palette into a ``_GemmSpec``.

    That function documents the arguments. This one turns every palette
    argument into a list of the palette's length, with each entry's defaults
    filled in, and raises binary64's errors.
    """
    mul_mb_l, mul_eb_l, n = _palette_pair(
        mul_man_bits, mul_exp_bits, "mul_exp_bits", "superfp_matmul_mixed"
    )
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_matmul_mixed")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "superfp_matmul_mixed's accumulate format",
    )

    mul_nb_l = _palette_list(mul_normal_binades, n, "mul_normal_binades")
    mul_bias_l = _palette_list(mul_bias, n, "mul_bias")

    if accumulate_quant:
        acc_mb_l = _palette_list_or(acc_man_bits, mul_mb_l, n, "acc_man_bits")
        acc_eb_l = _palette_list_or(acc_exp_bits, mul_eb_l, n, "acc_exp_bits")
        acc_nb_l = _palette_list_or(acc_normal_binades, mul_nb_l, n, "acc_normal_binades")
        acc_bias_l = _palette_list_or(acc_bias, mul_bias_l, n, "acc_bias")
    else:
        acc_mb_l = [0] * n
        acc_eb_l = [0] * n
        acc_nb_l = [0] * n
        acc_bias_l = [0] * n

    rounded = _palette_formats(
        _superfp_findings,
        zip(mul_mb_l, mul_eb_l, mul_nb_l, mul_bias_l, strict=True),
        (mul_is_signed, saturation_mode, domain, mul_prng_bits),
    )
    stored: tuple[_Stored, ...] = ()
    if accumulate_quant:
        acc_widths = tuple(zip(acc_mb_l, acc_eb_l, acc_nb_l, acc_bias_l, strict=True))
        acc_shared = (acc_is_signed, acc_saturation_mode, acc_domain)
        rounded += _palette_formats(_superfp_findings, acc_widths, (*acc_shared, acc_prng_bits))
        stored = _palette_formats(_check_superfp_storage, acc_widths, acc_shared)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_superfp_mixed.default,
        (
            mul_mb_l,
            mul_eb_l,
            mul_nb_l,
            mul_bias_l,
            mul_is_signed,
            accumulate_quant,
            acc_mb_l,
            acc_eb_l,
            acc_nb_l,
            acc_bias_l,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            _saturation_code(acc_saturation_mode, acc_domain),
            mul_prng_bits,
            acc_prng_bits,
        ),
        stored,
        mixed=True,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def superfp_matmul_mixed(
    a: torch.Tensor,
    b: torch.Tensor,
    prec_idx: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    mul_man_bits: Sequence[int],
    mul_exp_bits: Sequence[int],
    mul_normal_binades: int | Sequence[int],
    mul_bias: int | Sequence[int],
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    accumulate_quant: bool = True,
    acc_man_bits: int | Sequence[int] | None = None,
    acc_exp_bits: int | Sequence[int] | None = None,
    acc_normal_binades: int | Sequence[int] | None = None,
    acc_bias: int | Sequence[int] | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized GEMM whose superfp format varies per output element.

    This is the superfp counterpart of :func:`binaryK_matmul_mixed`, which
    documents palettes, ``prec_idx``, and carriers. ``mul_man_bits`` and
    ``mul_exp_bits`` are per-entry sequences whose common length is the palette
    size ``n``. ``mul_normal_binades``, ``mul_bias``, and every ``acc_*``
    argument accept a scalar or an ``n``-length sequence. Each ``acc_*``
    argument may also be ``None`` to fall back to the corresponding ``mul_*``
    entry.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        prec_idx: Palette index of each output element, in ``[0, n)``.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_man_bits: Stored mantissa bits of each entry's multiply format.
        mul_exp_bits: Exponent bits of each entry's multiply format.
        mul_normal_binades: Number of top binades of each entry's multiply
            format that have a mantissa.
        mul_bias: Exponent bias of each entry's multiply format.
        mul_is_signed: Whether the multiply formats have a sign bit; shared by
            the palette. Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding; shared by the palette. Default: ``0``.
        accumulate_quant: Whether the running sum rounds to the accumulate
            format after every step. Default: ``True``.
        acc_man_bits: Mantissa bits of the accumulate formats. Default:
            ``None`` (uses the ``mul_man_bits`` entry).
        acc_exp_bits: Exponent bits of the accumulate formats. Default:
            ``None`` (uses the ``mul_exp_bits`` entry).
        acc_normal_binades: Normal binades of the accumulate formats.
            Default: ``None`` (uses the ``mul_normal_binades`` entry).
        acc_bias: Exponent bias of the accumulate formats. Default: ``None``
            (uses the ``mul_bias`` entry).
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
        acc_saturation_mode: Overflow behavior of the accumulate formats.
            Default: ``None`` (uses ``saturation_mode``).
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to every palette entry. ``RoundMode.RO`` runs the palette
            round-to-odd op and checks each entry's precision (plus
            ``prng_bits`` under stochastic modes) against the limits.
            Default: ``RoundMode.RNE``.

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
        >>> superfp_matmul_mixed(
        ...     a, a, prec_idx, mul_man_bits=[3, 2], mul_exp_bits=[4, 4],
        ...     mul_normal_binades=8, mul_bias=7,
        ... )
        tensor([[ 7., 10.],
                [15., 24.]])
    """
    build = _superfp_mixed_spec
    if carrier_rounding is not _RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        build = _superfp_mixed_odd_spec
    return _gemm_mixed_nd(
        build(
            mul_man_bits=mul_man_bits,
            mul_exp_bits=mul_exp_bits,
            mul_normal_binades=mul_normal_binades,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            accumulate_quant=accumulate_quant,
            acc_man_bits=acc_man_bits,
            acc_exp_bits=acc_exp_bits,
            acc_normal_binades=acc_normal_binades,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            carrier=carrier,
        ),
        a,
        b,
        prec_idx,
        trans_a,
        trans_b,
    )


def _superfp_fma_mixed_spec(
    *,
    fma_man_bits: Sequence[int],
    fma_exp_bits: Sequence[int],
    fma_normal_binades: int | Sequence[int],
    fma_bias: int | Sequence[int],
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`superfp_matmul_fma_mixed`'s palette into a ``_GemmSpec``.

    That function documents the arguments. ``fma_quant=False`` is passed on,
    for the op to reject.
    """
    fma_mb_l, fma_eb_l, n = _palette_pair(
        fma_man_bits, fma_exp_bits, "fma_exp_bits", "superfp_matmul_fma_mixed"
    )
    fma_nb_l = _palette_list(fma_normal_binades, n, "fma_normal_binades")
    fma_bias_l = _palette_list(fma_bias, n, "fma_bias")
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_matmul_fma_mixed")
    rounded: tuple[_Format, ...] = ()
    stored: tuple[_Stored, ...] = ()
    if fma_quant:
        widths = tuple(zip(fma_mb_l, fma_eb_l, fma_nb_l, fma_bias_l, strict=True))
        shared = (fma_is_signed, saturation_mode, domain)
        rounded = _palette_formats(_superfp_findings, widths, (*shared, fma_prng_bits))
        stored = _palette_formats(_check_superfp_storage, widths, shared)

    return _GemmSpec(
        torch.ops.mptorch.custom_matmul_superfp_fma_mixed.default,
        (
            fma_quant,
            fma_mb_l,
            fma_eb_l,
            fma_nb_l,
            fma_bias_l,
            fma_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            fma_prng_bits,
        ),
        stored,
        mixed=True,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def superfp_matmul_fma_mixed(
    a: torch.Tensor,
    b: torch.Tensor,
    prec_idx: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fma_man_bits: Sequence[int],
    fma_exp_bits: Sequence[int],
    fma_normal_binades: int | Sequence[int],
    fma_bias: int | Sequence[int],
    fma_is_signed: bool = True,
    fma_quant: bool = True,
    fma_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    carrier: torch.dtype | None = None,
    carrier_rounding: RoundMode = RoundMode.RNE,
) -> torch.Tensor:
    """Quantized fused-multiply-add GEMM whose superfp format varies per output element.

    This is the superfp counterpart of :func:`binaryK_matmul_fma_mixed`, which
    documents palettes, ``prec_idx``, and carriers. ``fma_quant=False`` is
    rejected here as well because an unrounded fused step has no format for
    ``prec_idx`` to select. ``fma_man_bits`` and ``fma_exp_bits`` are per-entry
    sequences whose common length is the palette size ``n``;
    ``fma_normal_binades`` and ``fma_bias`` may each be a scalar or an
    ``n``-length sequence.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        prec_idx: Palette index of each output element, in ``[0, n)``.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        fma_man_bits: Stored mantissa bits of each entry's format.
        fma_exp_bits: Exponent bits of each entry's format.
        fma_normal_binades: Number of top binades of each entry's format that
            have a mantissa.
        fma_bias: Exponent bias of each entry's format.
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
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to every palette entry. ``RoundMode.RO`` runs the palette
            round-to-odd op and checks each entry's precision (plus
            ``prng_bits`` under stochastic modes) against the limits.
            Default: ``RoundMode.RNE``.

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
        >>> superfp_matmul_fma_mixed(
        ...     a, a, prec_idx, fma_man_bits=[3, 2], fma_exp_bits=[4, 4],
        ...     fma_normal_binades=8, fma_bias=7,
        ... )
        tensor([[ 7., 10.],
                [15., 24.]])
    """
    build = _superfp_fma_mixed_spec
    if carrier_rounding is not _RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        build = _superfp_fma_mixed_odd_spec
    return _gemm_mixed_nd(
        build(
            fma_man_bits=fma_man_bits,
            fma_exp_bits=fma_exp_bits,
            fma_normal_binades=fma_normal_binades,
            fma_bias=fma_bias,
            fma_is_signed=fma_is_signed,
            fma_quant=fma_quant,
            fma_prng_bits=fma_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            carrier=carrier,
        ),
        a,
        b,
        prec_idx,
        trans_a,
        trans_b,
    )


# --- KAHAN, BLOCK and TREE: the *_accumulated ops (see `_accumulate`) --------


def _superfp_accumulated_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    block_size: int | None = None,
    outer_man_bits: int | None = None,
    outer_exp_bits: int | None = None,
    outer_normal_binades: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_superfp_spec` for any accumulate algorithm; ``formats`` are its keywords."""
    spec = _superfp_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    acc_is_signed, acc_saturation = spec.args[10], spec.args[14]
    accumulation = _superfp_accumulation(
        accumulate_algorithm,
        block_size,
        outer_man_bits,
        outer_exp_bits,
        outer_normal_binades,
        outer_bias,
        acc_is_signed if outer_is_signed is None else outer_is_signed,
        *_role_saturation(
            outer_saturation_mode,
            outer_domain,
            _saturation_from_code(acc_saturation),
            "superfp_matmul's outer format",
        ),
        outer_prng_bits,
        has_product=True,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec, torch.ops.mptorch.custom_matmul_superfp_accumulated.default, accumulation
    )


def _superfp_fma_accumulated_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    block_size: int | None = None,
    outer_man_bits: int | None = None,
    outer_exp_bits: int | None = None,
    outer_normal_binades: int | None = None,
    outer_bias: int | None = None,
    outer_is_signed: bool | None = None,
    outer_prng_bits: int = 0,
    outer_saturation_mode: SaturationMode | None = None,
    outer_domain: Domain | None = None,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_superfp_fma_spec` for any accumulate algorithm; ``formats`` are its keywords."""
    spec = _superfp_fma_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    fma_is_signed, fma_saturation = spec.args[5], spec.args[8]
    accumulation = _superfp_accumulation(
        accumulate_algorithm,
        block_size,
        outer_man_bits,
        outer_exp_bits,
        outer_normal_binades,
        outer_bias,
        fma_is_signed if outer_is_signed is None else outer_is_signed,
        *_role_saturation(
            outer_saturation_mode,
            outer_domain,
            _saturation_from_code(fma_saturation),
            "superfp_matmul_fma's outer format",
        ),
        outer_prng_bits,
        has_product=False,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec, torch.ops.mptorch.custom_matmul_superfp_fma_accumulated.default, accumulation
    )


# --- the carrier step rounded to odd: the *_odd ops (see `_odd`) -------------


def _superfp_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_superfp_spec` with the carrier step rounded to odd; ``formats`` are its keywords."""
    _checked_naive(accumulate_algorithm)
    spec = _superfp_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    # mul_man_bits [0], accumulate_quant [5], acc_man_bits [6], round_mode [12], prng [15], [16]
    a = spec.args
    slots = [("multiply", a[0] + 1, a[15])] + ([("accumulate", a[6] + 1, a[16])] if a[5] else [])
    return _odd(spec, torch.ops.mptorch.custom_matmul_superfp_odd.default, slots, RoundMode(a[12]))


def _superfp_fma_odd_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    fma_quant: bool = True,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_superfp_fma_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    _checked_fma_quant(fma_quant)
    spec = _superfp_fma_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # fma_man_bits [1], round_mode [7], fma_prng_bits [9]
    return _odd(
        spec,
        torch.ops.mptorch.custom_matmul_superfp_fma_odd.default,
        [("fused", a[1] + 1, a[9])],
        RoundMode(a[7]),
    )


def _superfp_mixed_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_superfp_mixed_spec` with the carrier step rounded to odd, every entry checked."""
    _checked_naive(accumulate_algorithm)
    spec = _superfp_mixed_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    # mul_man_bits [0], accumulate_quant [5], acc_man_bits [6], round_mode [12], prng [15], [16]
    a = spec.args
    slots = _palette_slots("multiply", [m + 1 for m in a[0]], a[15])
    if a[5]:
        slots += _palette_slots("accumulate", [m + 1 for m in a[6]], a[16])
    op = torch.ops.mptorch.custom_matmul_superfp_mixed_odd.default
    return _odd(spec, op, slots, RoundMode(a[12]))


def _superfp_fma_mixed_odd_spec(
    *,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    fma_quant: bool = True,
    **formats: Any,
) -> _GemmSpec:
    """:func:`_superfp_fma_mixed_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    _checked_fma_quant(fma_quant)
    spec = _superfp_fma_mixed_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # fma_man_bits [1], round_mode [7], fma_prng_bits [9]
    op = torch.ops.mptorch.custom_matmul_superfp_fma_mixed_odd.default
    return _odd(spec, op, _palette_slots("fused", [m + 1 for m in a[1]], a[9]), RoundMode(a[7]))


def _superfp_accumulated_odd_spec(**keywords: Any) -> _GemmSpec:
    """:func:`_superfp_accumulated_spec` with the carrier step rounded to odd."""
    spec = _superfp_accumulated_spec(**keywords)
    a = spec.args  # as _superfp_odd_spec's, then the tail from [17]
    slots = [("multiply", a[0] + 1, a[15])] + ([("accumulate", a[6] + 1, a[16])] if a[5] else [])
    op = torch.ops.mptorch.custom_matmul_superfp_accumulated_odd.default
    return _odd_accumulated(spec, op, slots, 17, True, a[12])


def _superfp_fma_accumulated_odd_spec(*, fma_quant: bool = True, **keywords: Any) -> _GemmSpec:
    """:func:`_superfp_fma_accumulated_spec` with the carrier step rounded to odd."""
    _checked_fma_quant(fma_quant)
    spec = _superfp_fma_accumulated_spec(fma_quant=fma_quant, **keywords)
    a = spec.args  # as _superfp_fma_odd_spec's, then the tail from [10]
    op = torch.ops.mptorch.custom_matmul_superfp_fma_accumulated_odd.default
    return _odd_accumulated(spec, op, [("fused", a[1] + 1, a[9])], 10, True, a[7])
