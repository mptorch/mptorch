"""Fixed-point flat functions: the elementwise quantizers and the GEMMs.

The GEMMs, :func:`fixedpoint_matmul` (a split mac) and
:func:`fixedpoint_matmul_fma` (a fused mac), each follow the builder for their
``_GemmSpec``. Their arithmetic is defined in ``csrc/common/fixedpoint_gemm.h``.
The rules that choose how a call runs and what it refuses live in
``_fixedpoint_gemm`` in ``mptorch.number.fixedpoint``, matching the C++ host.
"""

import torch

from mptorch import FixedPoint, Overflow, RoundMode
from mptorch.number.fixedpoint import (
    _fixedpoint_findings,
    _fixedpoint_gemm,
    _fixedpoint_gemm_wide,
    _fixedpoint_label,
    _fixedpoint_storage_findings,
    check_fixedpoint_carrier,
    check_fixedpoint_storage,
)

from ._checks import (
    _BELOW_BINARY64,
    _CARRIER,
    _NARROW_STORAGE,
    _call_carrier,
    _checked_carrier,
    _narrowed,
    _quantizer_operand,
    _refuse_widening_in_place,
)
from ._operands import _gemm_nd
from ._spec import _GemmSpec, _quant_spec, _QuantSpec


def fixedpoint_quantize(
    x: torch.Tensor,
    wl: int,
    fl: int,
    prng_bits: int = 0,
    is_signed: bool = True,
    symmetric: bool = False,
    rounding_mode: RoundMode = RoundMode.RNE,
    *,
    carrier: torch.dtype | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a fixed-point format.

    Values are integers representable in a ``wl``-bit word multiplied by the
    step ``2**-fl`` (see :class:`mptorch.FixedPoint`). Signed two's-complement
    formats cover ``[-2**(wl - 1 - fl), 2**(wl - 1 - fl) - 2**-fl]``, dropping
    the bottom step when ``symmetric`` is true. Unsigned formats cover
    ``[0, 2**(wl - fl) - 2**-fl]``.

    Values beyond the range, including infinities, saturate to the nearest
    endpoint because fixed-point words have no code for infinity; hence there
    is no ``saturation_mode``. NaN inputs pass through unchanged.

    Supported dtypes, carrier selection, storage checks, ``prng_bits``, and
    differentiability follow :func:`binaryK_quantize`.

    Args:
        x: Tensor to round; float32, float64, float16, or bfloat16.
        wl: Word length in bits, including the sign bit.
        fl: Fractional length; the step between adjacent values is ``2**-fl``.
        prng_bits: Number of random bits stochastic rounding modes draw below
            the step; ignored by other modes. Default: ``0``.
        is_signed: Whether the format has a sign bit. Default: ``True``.
        symmetric: Drop the most negative code so the range is symmetric about
            zero; signed formats only. Default: ``False``.
        rounding_mode: How a value between two representable values is rounded.
            Default: ``RoundMode.RNE``.
        carrier: Carrier dtype, as for :func:`binaryK_quantize`. Default:
            ``None`` (uses ``x``'s own carrier).

    Returns:
        A new tensor of ``x``'s shape and dtype holding the rounded values.

    Raises:
        ValueError: If the carrier cannot hold the format (more magnitude bits
            than its significand including ``prng_bits``, largest value below
            its smallest normal, or range endpoint past its largest finite
            value). Also raised for an invalid layout (``wl`` too short, a
            symmetric unsigned format, or negative ``prng_bits``), if the
            storage dtype can hold no nonzero values, or if ``carrier`` is
            invalid or narrower than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode.

    Warns:
        FormatRangeWarning: If the format's range exceeds the carrier's, or if
            a result at an edge of the range is not representable in a narrower
            storage dtype.

    Example::

        >>> x = torch.tensor([1.1, 3.3, -9.0, 0.03])
        >>> fixedpoint_quantize(x, wl=8, fl=4)
        tensor([ 1.1250,  3.3125, -8.0000,  0.0000])

    With ``fl=4`` the step is 1/16: 1.1 and 3.3 round to the nearest
    sixteenth, -9.0 saturates to the bottom of the range (-8), and 0.03 is
    nearer to zero than to the step.
    """
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    check_fixedpoint_carrier(wl, fl, is_signed, symmetric, prng_bits, carrier=_CARRIER[wide])
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        check_fixedpoint_storage(
            wl,
            fl,
            is_signed,
            symmetric,
            storage=dtype,
            elementwise=True,
        )

    out = torch.ops.mptorch.fixedpoint_quant.default(
        _quantizer_operand(x, widen),
        wl,
        fl,
        prng_bits,
        is_signed,
        symmetric,
        rounding_mode.value,
    )
    return _narrowed(out, dtype) if widen else out


def fixedpoint_quantize_(
    x: torch.Tensor,
    wl: int,
    fl: int,
    prng_bits: int = 0,
    is_signed: bool = True,
    symmetric: bool = False,
    rounding_mode: RoundMode = RoundMode.RNE,
    *,
    carrier: torch.dtype | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to a fixed-point format, in place.

    This is the in-place version of :func:`fixedpoint_quantize`. It accepts the
    same arguments, performs the same format checks, and writes the result over
    ``x`` without allocating an output tensor. Its use cases and refused inputs
    (non-contiguous tensors, CUDA views off a 16-byte boundary, and a
    ``carrier`` wider than ``x``) match :func:`binaryK_quantize_`.

    Args:
        x: Contiguous tensor to round and overwrite; float32, float64, float16,
            or bfloat16.
        wl: Word length in bits, including the sign bit (see
            :func:`fixedpoint_quantize`).
        fl: Fractional length; step is ``2**-fl`` (see
            :func:`fixedpoint_quantize`).
        prng_bits: Random bits for stochastic rounding (see
            :func:`fixedpoint_quantize`). Default: ``0``.
        is_signed: Whether the format has a sign bit (see
            :func:`fixedpoint_quantize`). Default: ``True``.
        symmetric: Drop the most negative code for signed formats (see
            :func:`fixedpoint_quantize`). Default: ``False``.
        rounding_mode: Rounding mode (see :func:`fixedpoint_quantize`).
            Default: ``RoundMode.RNE``.
        carrier: ``None`` or the carrier ``x`` already uses. Default: ``None``.

    Returns:
        ``x`` itself, overwritten with the rounded values.

    Raises:
        ValueError: As for :func:`fixedpoint_quantize`, and if ``carrier`` is
            wider than ``x``.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If ``x`` requires grad under grad mode, is not
            contiguous, or is a CUDA view off a 16-byte boundary.

    Warns:
        FormatRangeWarning: As for :func:`fixedpoint_quantize`.

    Example::

        >>> x = torch.tensor([1.1, 3.3, -9.0, 0.03])
        >>> fixedpoint_quantize_(x, wl=8, fl=4)
        tensor([ 1.1250,  3.3125, -8.0000,  0.0000])
        >>> x
        tensor([ 1.1250,  3.3125, -8.0000,  0.0000])
    """
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    check_fixedpoint_carrier(wl, fl, is_signed, symmetric, prng_bits, carrier=_CARRIER[wide])
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        check_fixedpoint_storage(
            wl,
            fl,
            is_signed,
            symmetric,
            storage=dtype,
            elementwise=True,
        )
    if widen:
        _refuse_widening_in_place("fixedpoint_quantize", dtype)

    torch.ops.mptorch.fixedpoint_quant_.default(
        x,
        wl,
        fl,
        prng_bits,
        is_signed,
        symmetric,
        rounding_mode.value,
    )
    return x


def _fixedpoint_quant_spec(
    wl: int,
    fl: int,
    prng_bits: int,
    is_signed: bool,
    symmetric: bool,
    rounding_mode: RoundMode,
    *,
    carrier: torch.dtype | None,
    in_place: bool,
) -> _QuantSpec:
    """Resolve a :func:`fixedpoint_quantize` call (or a
    :func:`fixedpoint_quantize_` one) once, for :class:`mptorch.quant.Quant`."""
    ops = (torch.ops.mptorch.fixedpoint_quant.default, torch.ops.mptorch.fixedpoint_quant_.default)
    fields = (wl, fl, is_signed, symmetric)
    return _quant_spec(
        ops,
        (wl, fl, prng_bits, is_signed, symmetric, rounding_mode.value),
        "fixedpoint_quantize",
        in_place,
        carrier,
        lambda c: _fixedpoint_findings(*fields, prng_bits, c),
        lambda dtype, elementwise: _fixedpoint_storage_findings(*fields, dtype, elementwise),
    )


# --- the GEMMs --------------------------------------------------------------------

# The operand dtypes a binary32 call stores its result in, besides float32.
_NARROWER = (torch.float16, torch.bfloat16)


def _checked_overflow(overflow: Overflow) -> bool:
    """``overflow`` as the ops' ``wrap`` flag."""
    if not isinstance(overflow, Overflow):
        raise TypeError(f"overflow must be an Overflow, got {overflow!r}")
    return overflow is Overflow.WRAP


def _check_gemm_stored(
    wl: int, fl: int, is_signed: bool, symmetric: bool, *, storage: torch.dtype
) -> None:
    """Check storing a fixed-point GEMM's result in ``storage``: under the rule
    for a computed result, unless the result is wide there, in which case the
    op computes it into float64 instead and nothing is stored in ``storage``."""
    if not _fixedpoint_gemm_wide(FixedPoint(wl, fl, is_signed=is_signed), storage):
        check_fixedpoint_storage(wl, fl, is_signed, symmetric, storage=storage, elementwise=False)


def _fixedpoint_gemm_spec(
    op, args: tuple, mul: FixedPoint | None, acc: FixedPoint, wrap: bool, carrier
) -> _GemmSpec:
    """The ``_GemmSpec`` of a fixed-point GEMM call, its rules found once.

    Each carrier's finding is the GEMM's rule (`_fixedpoint_gemm`), which
    refuses what neither of the call's paths can compute; binary64's refusal
    is one no carrier escapes, so it raises here. A binary32 call also gets
    the finding on storing a float32 result, when the result is not wide in
    float32; ``stored`` checks the narrower dtypes on each call, and ``wide``
    lists the dtypes whose result is float64.
    """
    fields = (acc.wl, acc.fl, acc.is_signed, acc.symmetric)
    rule64 = _fixedpoint_gemm(mul, acc, wrap, torch.float64).error
    if rule64 is not None:
        raise ValueError(rule64)
    rule32 = _fixedpoint_gemm(mul, acc, wrap, torch.float32).error
    b32: tuple = ((rule32, None),) if rule32 is not None else ()
    if rule32 is None and not _fixedpoint_gemm_wide(acc, torch.float32):
        found = _fixedpoint_storage_findings(*fields, torch.float32, False)
        if found != (None, None):
            b32 = (found,)
    wide = frozenset(d for d in (torch.float32, *_NARROWER) if _fixedpoint_gemm_wide(acc, d))
    label = _fixedpoint_label(*fields)
    return _GemmSpec(
        op,
        args,
        ((_check_gemm_stored, fields),),
        carrier=_checked_carrier(carrier),
        findings=(b32, ()),
        wide=wide,
        wide_label=f"{label} has {acc.mag_bits} magnitude bits",
    )


def _fixedpoint_spec(
    *,
    mul_wl: int,
    mul_fl: int,
    mul_is_signed: bool = True,
    mul_symmetric: bool = False,
    mul_prng_bits: int = 0,
    acc_wl: int,
    acc_fl: int,
    acc_is_signed: bool = True,
    acc_symmetric: bool = False,
    acc_prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    overflow: Overflow = Overflow.SATURATE,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`fixedpoint_matmul`'s formats into a ``_GemmSpec``.

    That function documents the arguments."""
    wrap = _checked_overflow(overflow)
    mul = FixedPoint(
        mul_wl, mul_fl, is_signed=mul_is_signed, symmetric=mul_symmetric, prng_bits=mul_prng_bits
    )
    acc = FixedPoint(
        acc_wl, acc_fl, is_signed=acc_is_signed, symmetric=acc_symmetric, prng_bits=acc_prng_bits
    )
    args = (
        mul_wl,
        mul_fl,
        mul_is_signed,
        mul_symmetric,
        acc_wl,
        acc_fl,
        acc_is_signed,
        acc_symmetric,
        rounding_mode.value,
        mul_prng_bits,
        acc_prng_bits,
        wrap,
    )
    op = torch.ops.mptorch.custom_matmul_fixedpoint.default
    return _fixedpoint_gemm_spec(op, args, mul, acc, wrap, carrier)


def fixedpoint_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    mul_wl: int,
    mul_fl: int,
    mul_is_signed: bool = True,
    mul_symmetric: bool = False,
    mul_prng_bits: int = 0,
    acc_wl: int,
    acc_fl: int,
    acc_is_signed: bool = True,
    acc_symmetric: bool = False,
    acc_prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    overflow: Overflow = Overflow.SATURATE,
    carrier: torch.dtype | None = None,
) -> torch.Tensor:
    """Quantized GEMM in fixed point, with the product and the sum rounded separately.

    Starting from ``s = 0``, each dot-product step computes ``p = Q_M(a * b)``
    and ``s = Q_A(s + p)`` in order. Every sum is exact before rounding, so the
    result depends only on the products and the two format roundings, never on
    a carrier rounding of the sum.

    As in every MPTorch mac, the product is computed in the carrier. It is
    exact whenever the operands' combined significand widths fit in the carrier
    (for example, 8- to 12-bit operands in binary32, or up to 53 bits under
    ``carrier=torch.float64``).

    Sum rounding saturates to the accumulate format's range by default. With
    ``overflow=Overflow.WRAP``, it wraps around modulo ``2**acc_wl``, matching
    integer hardware. Product rounding always saturates.

    Two execution paths produce bit-identical results. The reference path uses
    an int64 accumulator supporting up to 53 magnitude bits. Where the carrier
    computes every step exactly, a faster path runs fixed-point casts directly
    in the carrier. The path is selected automatically from the formats (see
    :doc:`/kernels/arithmetic`, "Fixed-point macs").

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_wl: Multiply format word length, including the sign bit.
        mul_fl: Multiply format fractional length; step is ``2**-mul_fl``.
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``.
        mul_symmetric: Whether the multiply format drops its most negative
            code. Default: ``False``.
        mul_prng_bits: Random bits stochastic rounding draws for the product,
            matching ``prng_bits`` in :func:`fixedpoint_quantize`.
            Default: ``0``.
        acc_wl: Accumulate format word length, including the sign bit.
        acc_fl: Accumulate format fractional length.
        acc_is_signed: Whether the accumulate format has a sign bit.
            Default: ``True``.
        acc_symmetric: Whether the accumulate format drops its most negative
            code. Default: ``False``.
        acc_prng_bits: Random bits drawn for the sum, at most the carrier's
            mantissa width (23 in binary32, 52 in binary64). Default: ``0``.
        rounding_mode: Rounding mode for both roundings, any
            :class:`~mptorch.RoundMode`. Default: ``RoundMode.RNE``.
        overflow: Overflow behavior for sums outside the accumulate format's
            range. Default: ``Overflow.SATURATE``.
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' own carrier).

    Returns:
        The product tensor, with the shape ``torch.matmul`` gives. It uses the
        operands' dtype unless the accumulate format has more significant bits
        than that dtype holds (24 for float32, 11 for float16, 8 for bfloat16),
        in which case it returns float64 to avoid a second rounding on store.

    Raises:
        ValueError: If ``FixedPoint`` rejects a format, the carrier's cast
            cannot round the multiply format correctly, or the accumulate
            format exceeds 53 magnitude bits or float64's range. Also raised
            for too many random bits, wrap-around on a symmetric format, or a
            sum exceeding the integer accumulator's 62 bits.
        TypeError: If ``overflow`` is not an ``Overflow``, or ``carrier`` is
            neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If the inner dimensions do not match, the operands differ
            in dtype or device, or an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If a result stored in the operands' dtype can take
            a value that dtype cannot represent.

    Example::

        >>> a = torch.tensor([[0.5, 1.25], [2.0, -0.75]])
        >>> fixedpoint_matmul(a, a, mul_wl=8, mul_fl=2, acc_wl=12, acc_fl=2)
        tensor([[ 2.7500, -0.5000],
                [-0.5000,  3.0000]])
        >>> fixedpoint_matmul(a, a, mul_wl=16, mul_fl=8, acc_wl=32, acc_fl=8).dtype
        torch.float64

    Products and sums lie on a grid of quarters, where ``a @ a`` is
    ``[[2.75, -0.3125], [-0.5, 3.0625]]``. Here ``0.5 * 1.25 = 0.625`` rounds
    to ``0.5`` (tie to even) and ``-0.9375`` rounds to ``-1``.
    """
    spec = _fixedpoint_spec(
        mul_wl=mul_wl,
        mul_fl=mul_fl,
        mul_is_signed=mul_is_signed,
        mul_symmetric=mul_symmetric,
        mul_prng_bits=mul_prng_bits,
        acc_wl=acc_wl,
        acc_fl=acc_fl,
        acc_is_signed=acc_is_signed,
        acc_symmetric=acc_symmetric,
        acc_prng_bits=acc_prng_bits,
        rounding_mode=rounding_mode,
        overflow=overflow,
        carrier=carrier,
    )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


def _fixedpoint_fma_spec(
    *,
    fma_wl: int,
    fma_fl: int,
    fma_is_signed: bool = True,
    fma_symmetric: bool = False,
    fma_prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    overflow: Overflow = Overflow.SATURATE,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`fixedpoint_matmul_fma`'s format into a ``_GemmSpec``.

    That function documents the arguments."""
    wrap = _checked_overflow(overflow)
    fma = FixedPoint(
        fma_wl, fma_fl, is_signed=fma_is_signed, symmetric=fma_symmetric, prng_bits=fma_prng_bits
    )
    args = (
        fma_wl,
        fma_fl,
        fma_is_signed,
        fma_symmetric,
        rounding_mode.value,
        fma_prng_bits,
        wrap,
    )
    op = torch.ops.mptorch.custom_matmul_fixedpoint_fma.default
    return _fixedpoint_gemm_spec(op, args, None, fma, wrap, carrier)


def fixedpoint_matmul_fma(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fma_wl: int,
    fma_fl: int,
    fma_is_signed: bool = True,
    fma_symmetric: bool = False,
    fma_prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    overflow: Overflow = Overflow.SATURATE,
    carrier: torch.dtype | None = None,
) -> torch.Tensor:
    """Quantized GEMM in fixed point with a fused multiply-add: one rounding per step.

    This is the fused counterpart of :func:`fixedpoint_matmul`. Each step
    computes ``s = Q_F(a * b + s)``, rounding the exact sum of the carrier's
    product and the running sum once to the format. It always runs the int64
    accumulator, aligning the carrier's product exactly to the format's grid.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        fma_wl: Format word length, including the sign bit.
        fma_fl: Format fractional length.
        fma_is_signed: Whether the format has a sign bit. Default: ``True``.
        fma_symmetric: Whether the format drops its most negative code.
            Default: ``False``.
        fma_prng_bits: Random bits drawn for each step, at most the carrier's
            mantissa width (23 in binary32, 52 in binary64). Default: ``0``.
        rounding_mode: Step rounding mode. Default: ``RoundMode.RNE``.
        overflow: Overflow behavior for sums past the format's range.
            Default: ``Overflow.SATURATE``.
        carrier: Carrier dtype, as for :func:`binaryK_matmul`. Default:
            ``None`` (uses the operands' own carrier).

    Returns:
        The product tensor in the operands' dtype, or in float64 when the
        format is wider than that dtype, as for :func:`fixedpoint_matmul`.

    Raises:
        ValueError: As for :func:`fixedpoint_matmul`, applied to the single
            format.
        TypeError: As for :func:`fixedpoint_matmul`.
        RuntimeError: As for :func:`fixedpoint_matmul`.

    Warns:
        FormatRangeWarning: As for :func:`fixedpoint_matmul`.

    Example::

        >>> a = torch.tensor([[0.5, 1.25], [2.0, -0.75]])
        >>> fixedpoint_matmul_fma(a, a, fma_wl=12, fma_fl=2)
        tensor([[ 2.7500, -0.5000],
                [-0.5000,  3.0000]])
    """
    spec = _fixedpoint_fma_spec(
        fma_wl=fma_wl,
        fma_fl=fma_fl,
        fma_is_signed=fma_is_signed,
        fma_symmetric=fma_symmetric,
        fma_prng_bits=fma_prng_bits,
        rounding_mode=rounding_mode,
        overflow=overflow,
        carrier=carrier,
    )
    return _gemm_nd(spec, a, b, trans_a, trans_b)
