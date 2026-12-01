"""Factories that run ``QLinear`` matrix products in quantized GEMMs.

Each factory returns a :class:`~mptorch.quant.QAffineFormats` whose three math
hooks call a quantized GEMM op (``factories/_hooks.py`` defines how
``CustomArithLinear`` invokes them):

* The eight simulated-format factories: :func:`binaryK_gemm_formats`, its
  ``_fma`` and superfp counterparts, the two cross-family factories, and the
  two fixed-point factories. They share ``_gemm_formats`` and differ only in
  the arguments they resolve and the op their hooks invoke.
* :func:`block_gemm_formats`, which configures ``QLinear`` to multiply
  block-format operands.

Each factory resolves its formats once at construction time into a
``_GemmSpec``. A layer's formats stay fixed for its lifetime, so resolving
``acc_*`` fallbacks, default exponent biases, and carrier checks up front avoids
2.3 to 6.4 microseconds of Python overhead per forward pass and backward pass
(measured by ``dev/benchmarks/timing/python_call_overhead.py``).

The factories set only the math hooks. The caller attaches elementwise operand
quantizers (``weight_quant``, ``input_quant``, and the other ``*_quant`` slots)
to the returned container, keeping operand rounding and dot-product arithmetic
independent.
"""

from dataclasses import replace
from functools import partial

import torch
import torch.nn.functional as F

from mptorch.number import (
    AccumulateAlgorithm,
    BinaryK,
    BlockFormat,
    Domain,
    Overflow,
    RoundMode,
    SaturationMode,
    SubnormalsMode,
)

from ..mac import BlockQuant, _as_block_quant, _as_quant
from ..modules.format import QAffineFormats
from ..ops._odd import _checked_carrier_rounding_call
from ..ops._spec import _GemmSpec, _run_gemm
from ..ops.binaryk import (
    _binaryK_accumulated_odd_spec,
    _binaryK_accumulated_spec,
    _binaryK_fma_accumulated_odd_spec,
    _binaryK_fma_accumulated_spec,
    _binaryK_fma_odd_spec,
    _binaryK_odd_spec,
)
from ..ops.block import _block_gemm_spec
from ..ops.cross import (
    _binaryK_superfp_accumulated_odd_spec,
    _binaryK_superfp_accumulated_spec,
    _binaryK_superfp_odd_spec,
    _superfp_binaryK_accumulated_odd_spec,
    _superfp_binaryK_accumulated_spec,
    _superfp_binaryK_odd_spec,
)
from ..ops.fixedpoint import _fixedpoint_fma_spec, _fixedpoint_spec
from ..ops.superfp import (
    _superfp_accumulated_odd_spec,
    _superfp_accumulated_spec,
    _superfp_fma_accumulated_odd_spec,
    _superfp_fma_accumulated_spec,
    _superfp_fma_odd_spec,
    _superfp_odd_spec,
)
from ._hooks import (
    _block_linear_fwd,
    _block_linear_igrad,
    _block_linear_wgrad,
    _gemm_formats,
    _linear_fwd,
    _spec_matmul,
    _with_output,
)

__all__ = [
    "binaryK_gemm_formats",
    "superfp_gemm_formats",
    "binaryK_gemm_formats_fma",
    "superfp_gemm_formats_fma",
    "binaryK_superfp_gemm_formats",
    "superfp_binaryK_gemm_formats",
    "fixedpoint_gemm_formats",
    "fixedpoint_gemm_formats_fma",
    "block_gemm_formats",
]


def binaryK_gemm_formats(
    mul_K: int,
    mul_P: int,
    *,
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
) -> QAffineFormats:
    """Build a ``QAffineFormats`` whose matrix products run in a binaryK GEMM.

    The returned container sets ``fwd_math``, ``bwd_igrad_math``, and
    ``bwd_wgrad_math``. A ``QLinear`` layer's forward pass product and both
    backward pass gradient products run through
    :func:`~mptorch.quant.binaryK_matmul`, which accepts these same arguments.
    Every product is rounded to the multiply format (the ``mul_*`` arguments).
    When ``accumulate_quant`` is set, every partial sum is rounded to the
    accumulate format (the ``acc_*`` arguments).

    Formats are resolved once at construction time, so each pass pays only the
    op cost. Each pass checks its formats against the tensor carrier (binary64
    for float64 layers and binary32 otherwise, unless ``carrier`` overrides it)
    and emits :class:`mptorch.FormatRangeWarning` for any range the carrier
    cannot represent.

    Args:
        mul_K: Total width in bits of the multiply format.
        mul_P: Precision of the multiply format (significand bits, including
            the implicit leading bit).
        mul_bias: Exponent bias of the multiply format. ``None`` uses the IEEE
            P3109 default: ``2**(K - P - 1)`` if signed and ``2**(K - P)`` if
            unsigned. Default: ``None``
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``
        mul_prng_bits: Random bits drawn to round a product stochastically;
            used only under stochastic rounding (``RoundMode.SR``, ``SR_B``, or
            ``SR_C``). Default: ``0``
        accumulate_quant: Whether partial sums are rounded to the accumulate
            format after every step. ``False`` keeps the running sum in the
            carrier and ignores the ``acc_*`` widths. Default: ``True``
        acc_K: Total width of the accumulate format. ``None`` uses ``mul_K``.
            Default: ``None``
        acc_P: Precision of the accumulate format. ``None`` uses ``mul_P``.
            Default: ``None``
        acc_bias: Exponent bias of the accumulate format. ``None`` uses the
            IEEE P3109 default for ``acc_K`` and ``acc_P``. Default: ``None``
        acc_is_signed: Whether the accumulate format has a sign bit. ``None``
            uses ``mul_is_signed``. Default: ``None``
        acc_prng_bits: Random bits drawn to round a partial sum stochastically.
            Default: ``0``
        accumulate_algorithm: Summation algorithm: ``NAIVE``, ``KAHAN``,
            ``BLOCK``, or ``TREE``, as for
            :func:`mptorch.quant.binaryK_matmul`.
            Default: ``AccumulateAlgorithm.NAIVE``
        rounding_mode: Rounding mode shared by every format the GEMM rounds to.
            A single mode applies because kernels take it as a compile-time
            template parameter. Default: ``RoundMode.RNE``
        saturation_mode: Overflow behavior of the multiply format.
            Default: ``SaturationMode.SAT_NONE``
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Behavior of the multiply format below its smallest
            normal number. Default: ``SubnormalsMode.SUBNORMALS``
        acc_saturation_mode: Overflow behavior of the accumulate format.
            ``None`` uses ``saturation_mode``. Default: ``None``
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        acc_subnormals_mode: Subnormal behavior of the accumulate format.
            ``None`` uses ``subnormals_mode``. Default: ``None``
        block_size: Block size for ``BLOCK`` and ``TREE`` summation, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_K: Total width of the outer format that ``BLOCK`` and ``TREE``
            round block sums to. ``None`` leaves block sums unrounded.
            Default: ``None``
        outer_P: Precision of the outer format, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_bias: Exponent bias of the outer format. ``None`` uses the IEEE
            P3109 default for ``outer_K`` and ``outer_P``. Default: ``None``
        outer_is_signed: Whether the outer format has a sign bit. ``None``
            falls back to the accumulate format's sign. Default: ``None``
        outer_prng_bits: Random bits drawn to round an outer sum
            stochastically. Default: ``0``
        outer_saturation_mode: Overflow behavior of the outer format. ``None``
            falls back to the accumulate format's saturation mode.
            Default: ``None``
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        outer_subnormals_mode: Subnormal behavior of the outer format. ``None``
            falls back to the accumulate format's subnormals mode.
            Default: ``None``
        carrier: Float arithmetic the GEMM rounds in. ``None`` follows the
            layer dtype (binary64 for float64, binary32 otherwise).
            ``torch.float64`` runs narrower layers in binary64 and narrows
            results back. ``torch.float32`` on a float64 layer raises when
            called. Default: ``None``
        carrier_rounding: ``RoundMode.RO`` rounds each carrier operation to odd
            instead of nearest in every pass, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``RoundMode.RNE``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set and every ``*_quant`` slot left ``None``.

    Raises:
        ValueError: If a format cannot fit in any carrier (precision > 53 bits,
            exponent field > 30 bits, ``1 - bias`` or
            ``2**exp_bits - 1 - bias`` outside ``[-2**30, 2**30]``, or too many
            stochastic-rounding bits for the significand). Also raised if
            ``carrier`` is not ``torch.float32``, ``torch.float64``, or
            ``None``, or if ``carrier_rounding`` is not ``RNE`` or ``RO``.
        TypeError: If ``carrier`` is not a ``torch.dtype`` or ``None``.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QLinear, Quant, binaryK_gemm_formats
        >>> formats = binaryK_gemm_formats(mul_K=8, mul_P=4, acc_K=16, acc_P=11)
        >>> formats.input_quant = Quant(BinaryK(8, 4))
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_K is not None
            or outer_P is not None
            or outer_bias is not None
        ):
            odd_spec = _binaryK_accumulated_odd_spec(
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
                block_size=block_size,
                outer_K=outer_K,
                outer_P=outer_P,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                outer_subnormals_mode=outer_subnormals_mode,
                carrier=carrier,
            )
        else:
            odd_spec = _binaryK_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_K=outer_K,
        outer_P=outer_P,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        outer_subnormals_mode=outer_subnormals_mode,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def binaryK_gemm_formats_fma(
    fma_K: int,
    fma_P: int,
    *,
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
) -> QAffineFormats:
    """Fused multiply-add version of :func:`binaryK_gemm_formats`.

    Each dot-product step runs one fused multiply-add, ``round_fma(s + a * b)``,
    rounded once to the fused format (via
    :func:`~mptorch.quant.binaryK_matmul_fma`), replacing a separate product and
    sum rounding. Formats are resolved once at construction time, and each pass
    checks them against its carrier and warns as in
    :func:`binaryK_gemm_formats`.

    Args:
        fma_K: Total width in bits of the fused format.
        fma_P: Precision of the fused format, including the implicit leading
            bit.
        fma_bias: Exponent bias of the fused format. ``None`` uses the IEEE
            P3109 default. Default: ``None``
        fma_is_signed: Whether the fused format has a sign bit.
            Default: ``True``
        fma_quant: Whether each fused step is rounded to the fused format.
            ``False`` leaves the running sum in the carrier. Default: ``True``
        fma_prng_bits: Random bits drawn to round a step stochastically; used
            only under stochastic rounding (``RoundMode.SR``, ``SR_B``, or
            ``SR_C``). Default: ``0``
        accumulate_algorithm: Summation algorithm: ``NAIVE``, ``KAHAN``, or
            ``BLOCK``, as for :func:`mptorch.quant.binaryK_matmul`. ``TREE``
            raises because a fused multiply-add has no separate product.
            Default: ``AccumulateAlgorithm.NAIVE``
        rounding_mode: Rounding mode of each fused step and the outer format.
            Default: ``RoundMode.RNE``
        saturation_mode: Overflow behavior of the fused format.
            Default: ``SaturationMode.SAT_NONE``
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        subnormals_mode: Behavior of the fused format below its smallest normal
            number. Default: ``SubnormalsMode.SUBNORMALS``
        block_size: Block size for ``BLOCK`` summation, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_K: Total width of the outer format that ``BLOCK`` rounds block
            sums to. ``None`` leaves block sums unrounded. Default: ``None``
        outer_P: Precision of the outer format, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_bias: Exponent bias of the outer format. ``None`` uses the IEEE
            P3109 default for ``outer_K`` and ``outer_P``. Default: ``None``
        outer_is_signed: Whether the outer format has a sign bit. ``None``
            falls back to ``fma_is_signed``. Default: ``None``
        outer_prng_bits: Random bits drawn to round an outer sum
            stochastically. Default: ``0``
        outer_saturation_mode: Overflow behavior of the outer format. ``None``
            falls back to ``saturation_mode``. Default: ``None``
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        outer_subnormals_mode: Subnormal behavior of the outer format. ``None``
            falls back to ``subnormals_mode``. Default: ``None``
        carrier: Float carrier, as for :func:`binaryK_gemm_formats`.
            Default: ``None``
        carrier_rounding: ``RoundMode.RO`` rounds each carrier operation to odd
            in every pass, as for :func:`mptorch.quant.binaryK_matmul_fma`.
            Default: ``RoundMode.RNE``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set.

    Raises:
        ValueError: As for :func:`binaryK_gemm_formats`, plus for ``TREE``.
        TypeError: As for :func:`binaryK_gemm_formats`.

    Example::

        >>> import torch
        >>> from mptorch.quant import QLinear, binaryK_gemm_formats_fma
        >>> layer = QLinear(256, 64, formats=binaryK_gemm_formats_fma(8, 4))
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_K is not None
            or outer_P is not None
            or outer_bias is not None
        ):
            odd_spec = _binaryK_fma_accumulated_odd_spec(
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
                block_size=block_size,
                outer_K=outer_K,
                outer_P=outer_P,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                outer_subnormals_mode=outer_subnormals_mode,
                carrier=carrier,
            )
        else:
            odd_spec = _binaryK_fma_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_K=outer_K,
        outer_P=outer_P,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        outer_subnormals_mode=outer_subnormals_mode,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def superfp_gemm_formats(
    mul_man_bits: int,
    mul_exp_bits: int,
    mul_normal_binades: int,
    mul_bias: int,
    *,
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
) -> QAffineFormats:
    """SuperFP version of :func:`binaryK_gemm_formats`.

    Matrix products run through :func:`~mptorch.quant.superfp_matmul`. Products
    are rounded to the SuperFP multiply format (the ``mul_*`` arguments). When
    ``accumulate_quant`` is set, partial sums are rounded to the SuperFP
    accumulate format (the ``acc_*`` arguments).

    A SuperFP format keeps a full mantissa only in its top ``normal_binades``
    binades and uses the remaining codes for *supernormals* (powers of two with
    no mantissa) to extend its range downward. Because it has no subnormals,
    there is no ``subnormals_mode``. See :func:`superfp_gemm_formats_fma` for
    the fused multiply-add version.

    Args:
        mul_man_bits: Mantissa bits of the multiply format.
        mul_exp_bits: Exponent bits of the multiply format.
        mul_normal_binades: Number of binades with a full mantissa in the
            multiply format.
        mul_bias: Exponent bias of the multiply format. Required because
            SuperFP has no standard default.
        mul_is_signed: Whether the multiply format has a sign bit.
            Default: ``True``
        mul_prng_bits: Random bits drawn to round a product stochastically.
            Default: ``0``
        accumulate_quant: Whether partial sums are rounded to the accumulate
            format. Default: ``True``
        acc_man_bits: Mantissa bits of the accumulate format. ``None`` uses
            ``mul_man_bits``. Default: ``None``
        acc_exp_bits: Exponent bits of the accumulate format. ``None`` uses
            ``mul_exp_bits``. Default: ``None``
        acc_normal_binades: Binades with a full mantissa in the accumulate
            format. ``None`` uses ``mul_normal_binades``. Default: ``None``
        acc_bias: Exponent bias of the accumulate format. ``None`` uses
            ``mul_bias``. Default: ``None``
        acc_is_signed: Whether the accumulate format has a sign bit. ``None``
            uses ``mul_is_signed``. Default: ``None``
        acc_prng_bits: Random bits drawn to round a partial sum stochastically.
            Default: ``0``
        accumulate_algorithm: Summation algorithm: ``NAIVE``, ``KAHAN``,
            ``BLOCK``, or ``TREE``, as for
            :func:`mptorch.quant.binaryK_matmul`.
            Default: ``AccumulateAlgorithm.NAIVE``
        rounding_mode: Rounding mode shared by every format the GEMM rounds to.
            Default: ``RoundMode.RNE``
        saturation_mode: Overflow behavior of the multiply format.
            Default: ``SaturationMode.SAT_NONE``
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        acc_saturation_mode: Overflow behavior of the accumulate format.
            ``None`` uses ``saturation_mode``. Default: ``None``
        acc_domain: Domain of the accumulate format. ``None`` uses ``domain`` when
            ``acc_saturation_mode`` is ``None`` too, and that mode's default
            otherwise. Default: ``None``.
        block_size: Block size for ``BLOCK`` and ``TREE`` summation, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_man_bits: Mantissa bits of the outer format that ``BLOCK`` and
            ``TREE`` round block sums to. ``None`` leaves block sums unrounded.
            Default: ``None``
        outer_exp_bits: Exponent bits of the outer format, as for
            :func:`mptorch.quant.superfp_matmul`. Default: ``None``
        outer_normal_binades: Binades with a full mantissa in the outer format.
            Default: ``None``
        outer_bias: Exponent bias of the outer format. Default: ``None``
        outer_is_signed: Whether the outer format has a sign bit. ``None``
            falls back to the accumulate format's sign. Default: ``None``
        outer_prng_bits: Random bits drawn to round an outer sum
            stochastically. Default: ``0``
        outer_saturation_mode: Overflow behavior of the outer format. ``None``
            falls back to the accumulate format's saturation mode.
            Default: ``None``
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        carrier: Float carrier, as for :func:`binaryK_gemm_formats`.
            Default: ``None``
        carrier_rounding: ``RoundMode.RO`` rounds each carrier operation to odd
            in every pass, as for :func:`mptorch.quant.superfp_matmul`.
            Default: ``RoundMode.RNE``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set.

    Raises:
        ValueError: As for :func:`binaryK_gemm_formats`, or if
            ``normal_binades`` leaves no codes for supernormals.
        TypeError: As for :func:`binaryK_gemm_formats`.

    Example::

        >>> import torch
        >>> from mptorch.quant import QLinear, superfp_gemm_formats
        >>> formats = superfp_gemm_formats(3, 4, 8, 7, accumulate_quant=False)
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_man_bits is not None
            or outer_exp_bits is not None
            or outer_normal_binades is not None
            or outer_bias is not None
        ):
            odd_spec = _superfp_accumulated_odd_spec(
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
                block_size=block_size,
                outer_man_bits=outer_man_bits,
                outer_exp_bits=outer_exp_bits,
                outer_normal_binades=outer_normal_binades,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                carrier=carrier,
            )
        else:
            odd_spec = _superfp_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_man_bits=outer_man_bits,
        outer_exp_bits=outer_exp_bits,
        outer_normal_binades=outer_normal_binades,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def superfp_gemm_formats_fma(
    fma_man_bits: int,
    fma_exp_bits: int,
    fma_normal_binades: int,
    fma_bias: int,
    *,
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
) -> QAffineFormats:
    """SuperFP version of :func:`binaryK_gemm_formats_fma`.

    Each dot-product step runs one fused multiply-add, rounded once to the
    SuperFP fused format (via :func:`~mptorch.quant.superfp_matmul_fma`).
    Arguments match the multiply-format arguments of
    :func:`superfp_gemm_formats` with an ``fma_`` prefix, plus ``fma_quant``,
    mirroring :func:`binaryK_gemm_formats_fma`.

    Args:
        fma_man_bits: Mantissa bits of the fused format.
        fma_exp_bits: Exponent bits of the fused format.
        fma_normal_binades: Number of binades with a full mantissa in the fused
            format.
        fma_bias: Exponent bias of the fused format (required).
        fma_is_signed: Whether the fused format has a sign bit.
            Default: ``True``
        fma_quant: Whether each fused step is rounded to the fused format.
            ``False`` leaves the running sum in the carrier. Default: ``True``
        fma_prng_bits: Random bits drawn to round a step stochastically.
            Default: ``0``
        accumulate_algorithm: Summation algorithm: ``NAIVE``, ``KAHAN``, or
            ``BLOCK``, as for :func:`mptorch.quant.binaryK_matmul`. ``TREE``
            raises because a fused multiply-add has no separate product.
            Default: ``AccumulateAlgorithm.NAIVE``
        rounding_mode: Rounding mode of each fused step and the outer format.
            Default: ``RoundMode.RNE``
        saturation_mode: Overflow behavior of the fused format.
            Default: ``SaturationMode.SAT_NONE``
        domain: Domain of the same format (:class:`~mptorch.Domain`). ``None`` is the
            mode's default: finite for ``SAT_FINITE``, extended otherwise. Default:
            ``None``.
        block_size: Block size for ``BLOCK`` summation, as for
            :func:`mptorch.quant.binaryK_matmul`. Default: ``None``
        outer_man_bits: Mantissa bits of the outer format that ``BLOCK`` rounds
            block sums to. ``None`` leaves block sums unrounded.
            Default: ``None``
        outer_exp_bits: Exponent bits of the outer format, as for
            :func:`mptorch.quant.superfp_matmul`. Default: ``None``
        outer_normal_binades: Binades with a full mantissa in the outer format.
            Default: ``None``
        outer_bias: Exponent bias of the outer format. Default: ``None``
        outer_is_signed: Whether the outer format has a sign bit. ``None``
            falls back to ``fma_is_signed``. Default: ``None``
        outer_prng_bits: Random bits drawn to round an outer sum
            stochastically. Default: ``0``
        outer_saturation_mode: Overflow behavior of the outer format. ``None``
            falls back to ``saturation_mode``. Default: ``None``
        outer_domain: Domain of the outer format. ``None`` uses the domain of the format
            whose saturation mode ``outer_saturation_mode`` falls back to when it
            is ``None`` too, and that mode's default otherwise. Default: ``None``.
        carrier: Float carrier, as for :func:`binaryK_gemm_formats`.
            Default: ``None``
        carrier_rounding: ``RoundMode.RO`` rounds each carrier operation to odd
            in every pass, as for :func:`mptorch.quant.superfp_matmul_fma`.
            Default: ``RoundMode.RNE``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set.

    Raises:
        ValueError: As for :func:`superfp_gemm_formats`, plus for ``TREE``.
        TypeError: As for :func:`binaryK_gemm_formats`.

    Example::

        >>> import torch
        >>> from mptorch.quant import QLinear, superfp_gemm_formats_fma
        >>> formats = superfp_gemm_formats_fma(3, 4, 8, 7)
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_man_bits is not None
            or outer_exp_bits is not None
            or outer_normal_binades is not None
            or outer_bias is not None
        ):
            odd_spec = _superfp_fma_accumulated_odd_spec(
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
                block_size=block_size,
                outer_man_bits=outer_man_bits,
                outer_exp_bits=outer_exp_bits,
                outer_normal_binades=outer_normal_binades,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                carrier=carrier,
            )
        else:
            odd_spec = _superfp_fma_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_man_bits=outer_man_bits,
        outer_exp_bits=outer_exp_bits,
        outer_normal_binades=outer_normal_binades,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def binaryK_superfp_gemm_formats(
    mul_K: int,
    mul_P: int,
    acc_man_bits: int,
    acc_exp_bits: int,
    acc_normal_binades: int,
    acc_bias: int,
    *,
    mul_bias: int | None = None,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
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
) -> QAffineFormats:
    """Build ``QAffineFormats`` with binaryK products and SuperFP sums.

    Matrix products run through :func:`~mptorch.quant.binaryK_superfp_matmul`,
    which documents every argument. Products round to the binaryK multiply
    format (``mul_*``), and partial sums round to the SuperFP accumulate format
    (``acc_*``). The accumulate format is required; for an unrounded sum, use
    :func:`binaryK_gemm_formats` with ``accumulate_quant=False``. Under
    ``BLOCK`` or ``TREE``, the outer format is also SuperFP. Setting
    ``carrier_rounding=RoundMode.RO`` rounds each carrier operation to odd in
    every pass.

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set.

    Raises:
        ValueError: As for :func:`superfp_gemm_formats`.
        TypeError: As for :func:`binaryK_gemm_formats`.

    Example::

        >>> import torch
        >>> from mptorch.quant import QLinear, binaryK_superfp_gemm_formats
        >>> formats = binaryK_superfp_gemm_formats(8, 4, 3, 4, 8, 7)
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_man_bits is not None
            or outer_exp_bits is not None
            or outer_normal_binades is not None
            or outer_bias is not None
        ):
            odd_spec = _binaryK_superfp_accumulated_odd_spec(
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
                block_size=block_size,
                outer_man_bits=outer_man_bits,
                outer_exp_bits=outer_exp_bits,
                outer_normal_binades=outer_normal_binades,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                carrier=carrier,
            )
        else:
            odd_spec = _binaryK_superfp_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_man_bits=outer_man_bits,
        outer_exp_bits=outer_exp_bits,
        outer_normal_binades=outer_normal_binades,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def superfp_binaryK_gemm_formats(
    mul_man_bits: int,
    mul_exp_bits: int,
    mul_normal_binades: int,
    mul_bias: int,
    acc_K: int,
    acc_P: int,
    *,
    mul_is_signed: bool = True,
    mul_prng_bits: int = 0,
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
) -> QAffineFormats:
    """Build ``QAffineFormats`` with SuperFP products and binaryK sums.

    Matrix products run through :func:`~mptorch.quant.superfp_binaryK_matmul`,
    which documents every argument. Products round to the SuperFP multiply
    format (``mul_*``), and partial sums round to the binaryK accumulate format
    (``acc_*``). The accumulate format is required; for an unrounded sum, use
    :func:`superfp_gemm_formats` with ``accumulate_quant=False``. Under
    ``BLOCK`` or ``TREE``, the outer format is also binaryK. Setting
    ``carrier_rounding=RoundMode.RO`` rounds each carrier operation to odd in
    every pass.

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three ``*_math``
        hooks set.

    Raises:
        ValueError: As for :func:`superfp_gemm_formats`.
        TypeError: As for :func:`binaryK_gemm_formats`.

    Example::

        >>> import torch
        >>> from mptorch.quant import QLinear, superfp_binaryK_gemm_formats
        >>> formats = superfp_binaryK_gemm_formats(3, 4, 8, 7, 16, 11)
        >>> layer = QLinear(256, 64, formats=formats)
        >>> layer(torch.randn(32, 256)).shape
        torch.Size([32, 64])
    """
    if carrier_rounding is not RoundMode.RNE:
        _checked_carrier_rounding_call(carrier_rounding)
        if (
            accumulate_algorithm is not AccumulateAlgorithm.NAIVE
            or block_size is not None
            or outer_K is not None
            or outer_P is not None
            or outer_bias is not None
        ):
            odd_spec = _superfp_binaryK_accumulated_odd_spec(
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
                block_size=block_size,
                outer_K=outer_K,
                outer_P=outer_P,
                outer_bias=outer_bias,
                outer_is_signed=outer_is_signed,
                outer_prng_bits=outer_prng_bits,
                outer_saturation_mode=outer_saturation_mode,
                outer_domain=outer_domain,
                outer_subnormals_mode=outer_subnormals_mode,
                carrier=carrier,
            )
        else:
            odd_spec = _superfp_binaryK_odd_spec(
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
        return _gemm_formats(partial(_run_gemm, odd_spec))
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
        block_size=block_size,
        outer_K=outer_K,
        outer_P=outer_P,
        outer_bias=outer_bias,
        outer_is_signed=outer_is_signed,
        outer_prng_bits=outer_prng_bits,
        outer_saturation_mode=outer_saturation_mode,
        outer_domain=outer_domain,
        outer_subnormals_mode=outer_subnormals_mode,
        carrier=carrier,
    )
    return _gemm_formats(partial(_run_gemm, spec))


def _fixedpoint_formats(spec: _GemmSpec, output_quant: object) -> QAffineFormats:
    """A Linear layer's three hooks over a fixed-point spec, with the forward's
    output rounding when one is given (which a wide result needs)."""
    grad = _spec_matmul(spec, _run_gemm, "gradient")
    formats = _gemm_formats(_spec_matmul(spec, _run_gemm, "forward"), grad, grad)
    if spec.wide:
        formats._wide_fwd = _linear_fwd(partial(_run_gemm, spec))
    if output_quant is not None:
        _with_output(formats, _as_quant(output_quant, "output_quant"), F.linear)
    return formats


def fixedpoint_gemm_formats(
    mul_wl: int,
    mul_fl: int,
    *,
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
    output_quant: object = None,
) -> QAffineFormats:
    """Build ``QAffineFormats`` whose three passes run :func:`mptorch.quant.fixedpoint_matmul`.

    Every pass rounds each product to the multiply format and each exact sum to
    the accumulate format. When the accumulate format exceeds the magnitude bits
    of the layer dtype (24 for float32), the product runs in float64. The
    forward pass then rounds the result once with ``output_quant`` after adding
    the bias before storing it in the layer dtype. Without ``output_quant``, a
    wide forward pass raises. Gradient passes also raise for a wide accumulator
    because gradients are stored in the layer dtype; use float64 layers instead.

    Args:
        mul_wl: Word length of the multiply format.
        mul_fl: Fractional length of the multiply format.
        mul_is_signed: Whether the multiply format is signed, as for
            :func:`mptorch.quant.fixedpoint_matmul`. Default: ``True``
        mul_symmetric: Whether the multiply format uses a symmetric range, as
            for :func:`mptorch.quant.fixedpoint_matmul`. Default: ``False``
        mul_prng_bits: Stochastic rounding bits for products, as for
            :func:`mptorch.quant.fixedpoint_matmul`. Default: ``0``
        acc_wl: Word length of the accumulate format.
        acc_fl: Fractional length of the accumulate format.
        acc_is_signed: Whether the accumulate format is signed, as for
            :func:`mptorch.quant.fixedpoint_matmul`. Default: ``True``
        acc_symmetric: Whether the accumulate format uses a symmetric range, as
            for :func:`mptorch.quant.fixedpoint_matmul`. Default: ``False``
        acc_prng_bits: Stochastic rounding bits for partial sums, as for
            :func:`mptorch.quant.fixedpoint_matmul`. Default: ``0``
        rounding_mode: Rounding mode shared by both formats in every pass.
            Default: ``RoundMode.RNE``
        overflow: Overflow behavior past the accumulate format range.
            Default: ``Overflow.SATURATE``
        carrier: Float carrier, as for :func:`mptorch.quant.fixedpoint_matmul`.
            Default: ``None``
        output_quant: Output rounding applied after the bias in the forward
            pass. Accepts a :class:`~mptorch.quant.Quant`, a
            :class:`~mptorch.Number` (wrapped as ``Quant(fmt)``), a callable,
            or ``None``. Default: ``None``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with ``fwd_math``,
        ``bwd_igrad_math``, and ``bwd_wgrad_math`` set and every ``*_quant``
        slot left ``None``.

    Raises:
        ValueError: For invalid format configurations listed in
            :func:`mptorch.quant.fixedpoint_matmul`, or at call time for a wide
            result without ``output_quant`` or during a gradient pass.

    Example::

        >>> import torch
        >>> from mptorch import FixedPoint
        >>> from mptorch.quant import QLinear, Quant, fixedpoint_gemm_formats
        >>> formats = fixedpoint_gemm_formats(16, 8, acc_wl=32, acc_fl=8,
        ...                                   output_quant=FixedPoint(16, 6))
        >>> formats.input_quant = formats.weight_quant = Quant(FixedPoint(8, 4))
        >>> layer = QLinear(16, 4, bias=False, formats=formats)
        >>> layer(torch.randn(2, 16)).dtype
        torch.float32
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
    return _fixedpoint_formats(spec, output_quant)


def fixedpoint_gemm_formats_fma(
    fma_wl: int,
    fma_fl: int,
    *,
    fma_is_signed: bool = True,
    fma_symmetric: bool = False,
    fma_prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    overflow: Overflow = Overflow.SATURATE,
    carrier: torch.dtype | None = None,
    output_quant: object = None,
) -> QAffineFormats:
    """Fused counterpart of :func:`fixedpoint_gemm_formats`.

    Every pass runs :func:`mptorch.quant.fixedpoint_matmul_fma`, performing one
    rounding per multiply-add step.

    Args:
        fma_wl: Word length of the fused format.
        fma_fl: Fractional length of the fused format.
        fma_is_signed: Whether the fused format is signed, as for
            :func:`mptorch.quant.fixedpoint_matmul_fma`. Default: ``True``
        fma_symmetric: Whether the fused format uses a symmetric range, as for
            :func:`mptorch.quant.fixedpoint_matmul_fma`. Default: ``False``
        fma_prng_bits: Stochastic rounding bits per step, as for
            :func:`mptorch.quant.fixedpoint_matmul_fma`. Default: ``0``
        rounding_mode: Rounding mode of each step in every pass.
            Default: ``RoundMode.RNE``
        overflow: Overflow behavior past the format range.
            Default: ``Overflow.SATURATE``
        carrier: Float carrier, as for
            :func:`mptorch.quant.fixedpoint_matmul_fma`. Default: ``None``
        output_quant: Output rounding applied after the bias in the forward
            pass. Accepts a :class:`~mptorch.quant.Quant`, a
            :class:`~mptorch.Number`, a callable, or ``None``, as for
            :func:`fixedpoint_gemm_formats`. Default: ``None``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats`, as for
        :func:`fixedpoint_gemm_formats`.

    Raises:
        ValueError: As for :func:`fixedpoint_gemm_formats`.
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
    return _fixedpoint_formats(spec, output_quant)


def block_gemm_formats(
    input: BlockFormat | BlockQuant,
    weight: BlockFormat | BlockQuant,
    grad: BlockFormat | BlockQuant | None = None,
    *,
    acc: BinaryK | None = None,
    fused: bool = False,
    rounding: RoundMode = RoundMode.RNE,
    accumulate_algorithm: AccumulateAlgorithm = AccumulateAlgorithm.NAIVE,
    block_size: int | None = None,
    outer: BinaryK | None = None,
    carrier: torch.dtype | None = None,
    tensor_scale_epilogue: bool = False,
) -> QAffineFormats:
    """Build a ``QAffineFormats`` whose three linear products run as block GEMMs.

    Each hook packs the tensors it multiplies along its reduction dimension,
    using the format for each operand's role:

    - The forward pass product ``x @ w^T`` packs the input along its features
      using ``input`` and the weight along its input features using ``weight``.
    - The input gradient ``g @ w`` packs the output gradient along its features
      using ``grad`` (defaulting to ``input``) and the weight along its output
      features.
    - The weight gradient ``g^T @ x`` packs both tensors along the batch
      dimension.

    All three passes share the dot-product arithmetic (``acc``, ``fused``,
    ``rounding``, and ``accumulate_algorithm``) of
    :func:`mptorch.quant.block_matmul`. Each pass computes its result in the
    carrier (float32 for binary32, float64 for binary64) and stores it in the
    layer dtype.

    A weight arriving already packed from
    ``weight_quant = BlockQuant(fmt, axis=1).pack`` is used directly. The
    ``pack`` method caches its result until the weight changes, so the weight
    is packed once per optimizer step during training and only once during
    inference.

    With square tiles (``dataclasses.replace(fmt, block_rows=fmt.block_size)``,
    such as NVFP4 with 16 x 16 weight tiles), the input gradient reads that
    packing transposed so the forward pass and backward pass see identical
    quantized weights. A 1D or non-square packed weight quantizes differently
    along the other axis and raises during the input gradient; leave
    ``weight_quant`` unset when training with such formats.

    For inference, :meth:`mptorch.quant.QLinear.freeze_packed_` replaces the
    float weight with its packed codes in place, turning the layer into a
    :class:`mptorch.quant.QPackedLinear`.

    Args:
        input: Input operand format; a ``BlockQuant`` also configures rounding
            and tensor scale.
        weight: Weight operand format.
        grad: Output gradient operand format. Default: ``None``, which reuses
            ``input``.
        acc: Accumulate format. Default: ``None``, leaving partial sums in the
            carrier.
        fused: Whether each step is a fused multiply-add rounded to ``acc``.
            Default: ``False``
        rounding: Rounding mode of the sum. Default: ``RoundMode.RNE``
        accumulate_algorithm: Summation algorithm, as for
            :class:`mptorch.quant.SplitMac`.
            Default: ``AccumulateAlgorithm.NAIVE``
        block_size: Block size for ``BLOCK`` and ``TREE`` summation.
            Default: ``None``
        outer: Outer format for ``BLOCK`` and ``TREE`` summation.
            Default: ``None``
        carrier: Float carrier. ``torch.float64`` packs and multiplies in
            binary64 regardless of layer dtype, as for
            :class:`mptorch.quant.BlockMac` (a ``BlockQuant`` with its own
            carrier keeps it). ``None`` follows the layer dtype (binary64 for
            float64, binary32 otherwise). Default: ``None``
        tensor_scale_epilogue: Whether to apply per-tensor scales to each GEMM
            result rather than during element decoding, matching NVIDIA NVFP4
            GEMMs (:func:`mptorch.quant.block_matmul`). Default: ``False``

    Returns:
        A :class:`~mptorch.quant.QAffineFormats` with the three math hooks set
        and every ``*_quant`` slot left ``None``.

    Example::

        >>> import dataclasses, torch
        >>> from mptorch import BinaryK, NVFP4
        >>> from mptorch.quant import BlockQuant, QLinear, block_gemm_formats
        >>> w16 = dataclasses.replace(NVFP4, block_rows=16)
        >>> formats = block_gemm_formats(NVFP4, w16, acc=BinaryK(16, 11))
        >>> formats.weight_quant = BlockQuant(w16, axis=1).pack
        >>> layer = QLinear(64, 32, formats=formats)
        >>> layer(torch.randn(8, 64)).sum().backward()
    """

    def operand(slot: BlockFormat | BlockQuant, name: str) -> BlockQuant:
        q = _as_block_quant(slot, name)
        # the factory's carrier also applies to packing, unless the operand names its own
        if carrier is torch.float64 and q.carrier is None:
            q = replace(q, carrier=torch.float64)
        return q

    qi = operand(input, "input")
    qw = operand(weight, "weight")
    qg = qi if grad is None else operand(grad, "grad")
    spec = _block_gemm_spec(
        acc,
        fused,
        rounding,
        accumulate_algorithm,
        block_size,
        outer,
        carrier,
        tensor_scale_epilogue,
    )

    formats = QAffineFormats(
        fwd_math=_block_linear_fwd(spec, qi, qw),
        bwd_igrad_math=_block_linear_igrad(spec, qg, qw),
        bwd_wgrad_math=_block_linear_wgrad(spec, qg, qi),
    )
    # the weight's quantizer, which QLinear.freeze_packed_ uses to pack a frozen weight
    formats._block_weight = qw
    return formats
