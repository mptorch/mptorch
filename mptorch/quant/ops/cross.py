"""GEMMs whose multiply and accumulate formats belong to different families.

A binaryK multiply with a superfp accumulate, or the reverse
(``csrc/common/gemm_cross.h``), runs in two NAIVE ops and their
``*_accumulated`` counterparts. They are laid out like the single-family split
ops so that a NAIVE cross-family call has the same dispatch cost.

Their arguments mirror the single-family split ops, with the accumulate format
specified in its own family and no ``accumulate_quant`` flag. Leaving a sum in
the carrier involves only one family and uses that family's op with
``accumulate_quant=False``. Consequently, the accumulate format does not fall
back to the multiply format's width or bias fields. Sign and saturation still
default to the multiply format's values, and a binaryK accumulate format under
a superfp multiply defaults to ``SUBNORMALS``.
"""

from collections.abc import Callable
from typing import Any

import torch

from mptorch import AccumulateAlgorithm, Domain, RoundMode, SaturationMode, SubnormalsMode
from mptorch.number.base import _resolve_domain
from mptorch.number.binaryk import _binaryK_findings, _check_binaryK_storage
from mptorch.number.modes import _saturation_code, _saturation_from_code
from mptorch.number.superfp import _check_superfp_storage, _superfp_findings

from ._accumulate import _accumulated, _binaryK_accumulation, _superfp_accumulation
from ._checks import _checked_carrier, _Format, _format_findings, _role_saturation, _Stored
from ._odd import _RNE, _checked_carrier_rounding_call, _checked_naive, _odd, _odd_accumulated
from ._operands import _gemm_nd
from ._spec import _binaryK_bias, _GemmSpec


def _cross_spec(
    op: Callable[..., torch.Tensor],
    args: tuple[Any, ...],
    rounded: tuple[_Format, _Format],
    stored: tuple[_Stored, ...],
    carrier: torch.dtype | None,
) -> _GemmSpec:
    """Build a cross-family op's spec, collecting the findings on its two formats."""
    return _GemmSpec(
        op,
        args,
        stored,
        carrier=_checked_carrier(carrier),
        findings=_format_findings(rounded),
    )


def _binaryK_superfp_spec(
    *,
    mul_K: int,
    mul_P: int,
    mul_bias: int | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    acc_man_bits: int,
    acc_exp_bits: int,
    acc_normal_binades: int,
    acc_bias: int,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`binaryK_superfp_matmul`'s NAIVE formats into a ``_GemmSpec``."""
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "binaryK_superfp_matmul")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "binaryK_superfp_matmul's accumulate format",
    )
    if mul_bias is None:
        mul_bias = _binaryK_bias(mul_K, mul_P, mul_is_signed)
    mul = (mul_K, mul_P, mul_bias, mul_is_signed, saturation_mode, domain, subnormals_mode)
    acc = (
        acc_man_bits,
        acc_exp_bits,
        acc_normal_binades,
        acc_bias,
        acc_is_signed,
        acc_saturation_mode,
        acc_domain,
    )
    return _cross_spec(
        torch.ops.mptorch.custom_matmul_binaryK_superfp.default,
        (
            mul_K,
            mul_P,
            mul_bias,
            mul_is_signed,
            acc_man_bits,
            acc_exp_bits,
            acc_normal_binades,
            acc_bias,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            subnormals_mode.value,
            _saturation_code(acc_saturation_mode, acc_domain),
            mul_prng_bits,
            acc_prng_bits,
        ),
        ((_binaryK_findings, (*mul, mul_prng_bits)), (_superfp_findings, (*acc, acc_prng_bits))),
        ((_check_superfp_storage, acc),),
        carrier,
    )


def _superfp_binaryK_spec(
    *,
    mul_man_bits: int,
    mul_exp_bits: int,
    mul_normal_binades: int,
    mul_bias: int,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
    acc_K: int,
    acc_P: int,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
    carrier: torch.dtype | None = None,
) -> _GemmSpec:
    """Resolve :func:`superfp_binaryK_matmul`'s NAIVE formats into a ``_GemmSpec``."""
    if acc_is_signed is None:
        acc_is_signed = mul_is_signed
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "superfp_binaryK_matmul")
    acc_saturation_mode, acc_domain = _role_saturation(
        acc_saturation_mode,
        acc_domain,
        (saturation_mode, domain),
        "superfp_binaryK_matmul's accumulate format",
    )
    if acc_bias is None:
        acc_bias = _binaryK_bias(acc_K, acc_P, acc_is_signed)
    mul = (
        mul_man_bits,
        mul_exp_bits,
        mul_normal_binades,
        mul_bias,
        mul_is_signed,
        saturation_mode,
        domain,
    )
    acc = (
        acc_K,
        acc_P,
        acc_bias,
        acc_is_signed,
        acc_saturation_mode,
        acc_domain,
        acc_subnormals_mode,
    )
    return _cross_spec(
        torch.ops.mptorch.custom_matmul_superfp_binaryK.default,
        (
            mul_man_bits,
            mul_exp_bits,
            mul_normal_binades,
            mul_bias,
            mul_is_signed,
            acc_K,
            acc_P,
            acc_bias,
            acc_is_signed,
            accumulate_algorithm.value,
            rounding_mode.value,
            _saturation_code(saturation_mode, domain),
            _saturation_code(acc_saturation_mode, acc_domain),
            acc_subnormals_mode.value,
            mul_prng_bits,
            acc_prng_bits,
        ),
        ((_superfp_findings, (*mul, mul_prng_bits)), (_binaryK_findings, (*acc, acc_prng_bits))),
        ((_check_binaryK_storage, acc),),
        carrier,
    )


def _binaryK_superfp_accumulated_spec(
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
    """:func:`_binaryK_superfp_spec` for any accumulate algorithm; the outer
    format is a superfp, the accumulate format's family."""
    spec = _binaryK_superfp_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    acc_is_signed, acc_saturation = spec.args[8], spec.args[13]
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
            "binaryK_superfp_matmul's outer format",
        ),
        outer_prng_bits,
        has_product=True,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec,
        torch.ops.mptorch.custom_matmul_binaryK_superfp_accumulated.default,
        accumulation,
    )


def _superfp_binaryK_accumulated_spec(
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
    """:func:`_superfp_binaryK_spec` for any accumulate algorithm; the outer
    format is a binaryK, the accumulate format's family."""
    spec = _superfp_binaryK_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    acc_is_signed, acc_saturation, acc_subnormals = spec.args[8], spec.args[12], spec.args[13]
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
            "superfp_binaryK_matmul's outer format",
        ),
        SubnormalsMode(acc_subnormals) if outer_subnormals_mode is None else outer_subnormals_mode,
        outer_prng_bits,
        has_product=True,
    )
    if accumulation is None:
        return spec
    return _accumulated(
        spec,
        torch.ops.mptorch.custom_matmul_superfp_binaryK_accumulated.default,
        accumulation,
    )


def binaryK_superfp_matmul(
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
    acc_man_bits: int,
    acc_exp_bits: int,
    acc_normal_binades: int,
    acc_bias: int,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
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
    """Quantized GEMM whose products are binaryK and whose sums are superfp.

    This op performs a split multiply-accumulate across the two families. Each
    step computes ``s = round_acc(s + round_mul(a * b))`` in the carrier, as in
    :func:`binaryK_matmul`. Products round to the binaryK format
    ``mul_K``/``mul_P``, and running sums round to the superfp format given by
    the four ``acc_*`` fields.

    The accumulate format is required; leaving the sum in the carrier is
    handled by :func:`binaryK_matmul` with ``accumulate_quant=False``. Shared
    behavior (``torch.matmul`` operand rules, transpose flags, carriers,
    storage checks, and per-call resolution) is documented in
    :func:`binaryK_matmul`. See :func:`superfp_quantize` for the accumulate
    format.

    The result holds values of the accumulate format. Under ``BLOCK`` or
    ``TREE`` with an outer format, it holds values of the outer format instead,
    which is also a superfp format. :class:`mptorch.quant.SplitMac` with a
    :class:`mptorch.BinaryK` multiply and a :class:`mptorch.SuperFP` accumulate
    resolves to this op.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_K: Width in bits of the binaryK multiply format.
        mul_P: Precision of the multiply format.
        mul_bias: Exponent bias of the multiply format. Default: ``None``
            (P3109 bias: ``2**(K - P - 1)`` if signed, ``2**(K - P)`` if
            unsigned).
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding. Default: ``0``.
        acc_man_bits: Stored mantissa bits of the superfp accumulate format.
        acc_exp_bits: Exponent bits of the accumulate format.
        acc_normal_binades: Number of top binades of the accumulate format that
            have a mantissa.
        acc_bias: Exponent bias of the accumulate format.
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
        subnormals_mode: Subnormal handling of the multiply format.
            Default: ``SubnormalsMode.SUBNORMALS``.
        acc_saturation_mode: Overflow behavior of the accumulate format.
            Default: ``None`` (uses ``saturation_mode``).
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        block_size: Products per block, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_man_bits: Mantissa bits of the superfp outer format, as for
            :func:`superfp_matmul`. All four outer fields must be given
            together or omitted together. Default: ``None``.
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
        carrier: Carrier dtype, as for :func:`binaryK_quantize`.
            ``torch.float64`` widens narrower operands to binary64 and narrows
            the result back with a single rounding. ``torch.float32`` refuses
            float64 operands. Default: ``None`` (uses the operands' carrier).
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to both formats. ``RoundMode.RO`` runs the round-to-odd
            cross-family op (or ``*_accumulated_odd`` under ``KAHAN``,
            ``BLOCK``, and ``TREE``), checking multiply, accumulate, and outer
            formats against the round-to-odd limits. Default:
            ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If a carrier cannot hold a format, or in the other cases
            listed for :func:`binaryK_matmul`.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If the inner dimensions do not match, the operands differ
            in dtype or device, or an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If a format's range exceeds the carrier's, or if
            the accumulate format has values a narrower storage dtype cannot
            represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> binaryK_superfp_matmul(
        ...     a, a, mul_K=8, mul_P=4,
        ...     acc_man_bits=2, acc_exp_bits=4, acc_normal_binades=8, acc_bias=7,
        ... )
        tensor([[ 7., 10.],
                [16., 24.]])

    Every product is exact in Binary8p4. The sums 15 and 22 fall halfway
    between values of the superfp accumulate format, whose two mantissa bits
    space them 2 apart in [8, 16) and 4 apart in [16, 32), and round to the
    even mantissa: 16 and 24.
    """
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_man_bits is None
        and outer_exp_bits is None
        and outer_normal_binades is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _binaryK_superfp_spec(
            mul_K=mul_K,
            mul_P=mul_P,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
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
            subnormals_mode=subnormals_mode,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _binaryK_superfp_accumulated_spec(
            mul_K=mul_K,
            mul_P=mul_P,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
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
            subnormals_mode=subnormals_mode,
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
            spec = _binaryK_superfp_accumulated_odd_spec(
                mul_K=mul_K,
                mul_P=mul_P,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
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
                subnormals_mode=subnormals_mode,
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
            spec = _binaryK_superfp_odd_spec(
                mul_K=mul_K,
                mul_P=mul_P,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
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
                subnormals_mode=subnormals_mode,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


def superfp_binaryK_matmul(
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
    acc_K: int,
    acc_P: int,
    acc_bias: int | None = None,
    acc_is_signed: bool | None = None,
    acc_prng_bits: int = 0,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_NONE,
    domain: Domain | None = None,
    acc_saturation_mode: SaturationMode | None = None,
    acc_domain: Domain | None = None,
    acc_subnormals_mode: SubnormalsMode = SubnormalsMode.SUBNORMALS,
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
    """Quantized GEMM whose products are superfp and whose sums are binaryK.

    This is :func:`binaryK_superfp_matmul` with the families swapped. Each
    product rounds to the superfp format given by the four ``mul_*`` fields,
    and the running sum rounds to the binaryK format ``acc_K``/``acc_P``. The
    accumulate format is required; leaving the sum in the carrier is handled by
    :func:`superfp_matmul` with ``accumulate_quant=False``.

    Under ``BLOCK`` or ``TREE``, the outer format is a binaryK format, as for
    :func:`binaryK_matmul`. :class:`mptorch.quant.SplitMac` with a
    :class:`mptorch.SuperFP` multiply and a :class:`mptorch.BinaryK` accumulate
    resolves to this op.

    Args:
        a: Left operand; float32, float64, float16, or bfloat16.
        b: Right operand, matching ``a``'s dtype and device.
        trans_a: Read ``a`` transposed in its last two dimensions.
            Default: ``False``.
        trans_b: Read ``b`` transposed in its last two dimensions.
            Default: ``False``.
        mul_man_bits: Stored mantissa bits of the superfp multiply format.
        mul_exp_bits: Exponent bits of the multiply format.
        mul_normal_binades: Number of top binades of the multiply format that
            have a mantissa.
        mul_bias: Exponent bias of the multiply format.
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``.
        mul_prng_bits: Random bits stochastic rounding draws for multiply
            rounding. Default: ``0``.
        acc_K: Width in bits of the binaryK accumulate format.
        acc_P: Precision of the accumulate format.
        acc_bias: Exponent bias of the accumulate format. Default: ``None``
            (P3109 bias for ``acc_K``/``acc_P``).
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
        acc_subnormals_mode: Subnormal handling of the accumulate format. Does
            not default to the multiply format because superfp has no
            subnormals mode. Default: ``SubnormalsMode.SUBNORMALS``.
        block_size: Products per block, as for :func:`binaryK_matmul`.
            Default: ``None``.
        outer_K: Width of the binaryK outer format, matching ``outer_K`` in
            :func:`binaryK_matmul`. Default: ``None``.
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
        carrier_rounding: Carrier rounding mode, as for :func:`binaryK_matmul`,
            applied to both formats. ``RoundMode.RO`` runs the round-to-odd
            cross-family op (or ``*_accumulated_odd`` under ``KAHAN``,
            ``BLOCK``, and ``TREE``), checking multiply, accumulate, and outer
            formats against the round-to-odd limits. Default:
            ``RoundMode.RNE``.

    Returns:
        The product tensor in the operands' dtype, with the shape
        ``torch.matmul`` gives.

    Raises:
        ValueError: If a carrier cannot hold a format, or in the other cases
            listed for :func:`binaryK_matmul`.
        TypeError: If ``carrier`` is neither a ``torch.dtype`` nor ``None``.
        RuntimeError: If the inner dimensions do not match, the operands differ
            in dtype or device, or an operand requires grad under grad mode.

    Warns:
        FormatRangeWarning: If a format's range exceeds the carrier's, or if
            the accumulate format has values a narrower storage dtype cannot
            represent.

    Example::

        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> superfp_binaryK_matmul(
        ...     a, a, mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=8, mul_bias=7,
        ...     acc_K=8, acc_P=3,
        ... )
        tensor([[ 7., 10.],
                [16., 24.]])
    """
    if (
        accumulate_algorithm is AccumulateAlgorithm.NAIVE
        and block_size is None
        and outer_K is None
        and outer_P is None
        and outer_bias is None
        and carrier_rounding is _RNE
    ):
        spec = _superfp_binaryK_spec(
            mul_man_bits=mul_man_bits,
            mul_exp_bits=mul_exp_bits,
            mul_normal_binades=mul_normal_binades,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            acc_K=acc_K,
            acc_P=acc_P,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
            acc_saturation_mode=acc_saturation_mode,
            acc_domain=acc_domain,
            acc_subnormals_mode=acc_subnormals_mode,
            carrier=carrier,
        )
    elif carrier_rounding is _RNE:
        spec = _superfp_binaryK_accumulated_spec(
            mul_man_bits=mul_man_bits,
            mul_exp_bits=mul_exp_bits,
            mul_normal_binades=mul_normal_binades,
            mul_bias=mul_bias,
            mul_is_signed=mul_is_signed,
            mul_prng_bits=mul_prng_bits,
            acc_K=acc_K,
            acc_P=acc_P,
            acc_bias=acc_bias,
            acc_is_signed=acc_is_signed,
            acc_prng_bits=acc_prng_bits,
            accumulate_algorithm=accumulate_algorithm,
            rounding_mode=rounding_mode,
            saturation_mode=saturation_mode,
            domain=domain,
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
            spec = _superfp_binaryK_accumulated_odd_spec(
                mul_man_bits=mul_man_bits,
                mul_exp_bits=mul_exp_bits,
                mul_normal_binades=mul_normal_binades,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                acc_K=acc_K,
                acc_P=acc_P,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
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
            spec = _superfp_binaryK_odd_spec(
                mul_man_bits=mul_man_bits,
                mul_exp_bits=mul_exp_bits,
                mul_normal_binades=mul_normal_binades,
                mul_bias=mul_bias,
                mul_is_signed=mul_is_signed,
                mul_prng_bits=mul_prng_bits,
                acc_K=acc_K,
                acc_P=acc_P,
                acc_bias=acc_bias,
                acc_is_signed=acc_is_signed,
                acc_prng_bits=acc_prng_bits,
                accumulate_algorithm=accumulate_algorithm,
                rounding_mode=rounding_mode,
                saturation_mode=saturation_mode,
                domain=domain,
                acc_saturation_mode=acc_saturation_mode,
                acc_domain=acc_domain,
                acc_subnormals_mode=acc_subnormals_mode,
                carrier=carrier,
            )
    return _gemm_nd(spec, a, b, trans_a, trans_b)


# --- the carrier step rounded to odd: the *_odd ops (see `_odd`) -------------


def _binaryK_superfp_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_binaryK_superfp_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    spec = _binaryK_superfp_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # mul_P [1], acc_man_bits [4], round_mode [10], prng [14], [15]
    slots = [("multiply", a[1], a[14]), ("accumulate", a[4] + 1, a[15])]
    op = torch.ops.mptorch.custom_matmul_binaryK_superfp_odd.default
    return _odd(spec, op, slots, RoundMode(a[10]))


def _superfp_binaryK_odd_spec(
    *, accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE, **formats: Any
) -> _GemmSpec:
    """:func:`_superfp_binaryK_spec` with the carrier step rounded to odd."""
    _checked_naive(accumulate_algorithm)
    spec = _superfp_binaryK_spec(accumulate_algorithm=accumulate_algorithm, **formats)
    a = spec.args  # mul_man_bits [0], acc_P [6], round_mode [10], prng [14], [15]
    slots = [("multiply", a[0] + 1, a[14]), ("accumulate", a[6], a[15])]
    op = torch.ops.mptorch.custom_matmul_superfp_binaryK_odd.default
    return _odd(spec, op, slots, RoundMode(a[10]))


def _binaryK_superfp_accumulated_odd_spec(**keywords: Any) -> _GemmSpec:
    """:func:`_binaryK_superfp_accumulated_spec` with the carrier step rounded to odd."""
    spec = _binaryK_superfp_accumulated_spec(**keywords)
    a = spec.args  # as _binaryK_superfp_odd_spec's, then the tail from [16]
    slots = [("multiply", a[1], a[14]), ("accumulate", a[4] + 1, a[15])]
    op = torch.ops.mptorch.custom_matmul_binaryK_superfp_accumulated_odd.default
    return _odd_accumulated(spec, op, slots, 16, True, a[10])


def _superfp_binaryK_accumulated_odd_spec(**keywords: Any) -> _GemmSpec:
    """:func:`_superfp_binaryK_accumulated_spec` with the carrier step rounded to odd."""
    spec = _superfp_binaryK_accumulated_spec(**keywords)
    a = spec.args  # as _superfp_binaryK_odd_spec's, then the tail from [16]
    slots = [("multiply", a[0] + 1, a[14]), ("accumulate", a[6], a[15])]
    op = torch.ops.mptorch.custom_matmul_superfp_binaryK_accumulated_odd.default
    return _odd_accumulated(spec, op, slots, 16, False, a[10])
