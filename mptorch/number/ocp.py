"""OCP floating-point formats (OFP8 rev 1.0 and MX v1.0 FP6/FP4) and checks.

:class:`OCPFloat` defines an exact OCP floating-point format, parameterized by
its mantissa width, exponent width, exponent bias, count of reserved top-binade
codes, saturation mode, domain, and signed-zero rule. Unlike :class:`BinaryK`
(which follows IEEE P3109's reserved-code and unsigned-zero rules),
:class:`OCPFloat` reproduces OFP8 section 5.2.1 (preserving ``-0.0`` and NaN
sign bits, E4M3's single NaN code at ``0x7F`` with no infinities, and E5M2's
IEEE-754 top binade of ``Inf`` + 3 ``NaN``s) and MX v1.0 section 5.3 (FP6 E2M3,
FP6 E3M2, and FP4 E2M1 with all-finite codes).
"""

import warnings
from dataclasses import KW_ONLY, dataclass
from functools import lru_cache

import torch

from ._carrier import (
    _BINARY64,
    _bottom_by_field,
    _Carrier,
    _exponent_error,
    _Extent,
    _largest_finite,
    _pointing_wider,
    _range_findings,
    _top_of_range,
    _width_error,
)
from ._storage import _storage_findings
from .base import FloatFormat, FormatRangeWarning, _report_per_call, _resolve_domain
from .modes import Domain, SaturationMode


@dataclass(frozen=True)
class OCPFloat(FloatFormat):
    """An exact OCP floating-point format (OFP8 E4M3/E5M2 or MX FP6/FP4).

    Models the conversion rules of the Open Compute Project 8-bit Floating
    Point Specification (OFP8 rev 1.0, section 5.2.1) and the OCP Microscaling
    Formats Specification (MX v1.0, section 5.3):

    * ``reserved_codes`` magnitude codes at the top of the exponent range are
      reserved for non-finite values: ``1`` for OFP8 E4M3 (``0x7F`` is NaN,
      largest finite value 448), ``4`` for OFP8 E5M2 (``0x7C`` is Inf and
      ``0x7D``–``0x7F`` are NaN, largest finite value 57344), and ``0`` for
      MX FP6/FP4 (all-finite: E2M3 max 7.5, E3M2 max 28, E2M1 max 6).
    * Overflow is decided after rounding the significand (round first, compare
      magnitude against ``max_finite`` second). Under
      ``SaturationMode.SAT_FINITE``, overflows and infinities clamp to
      ``±max_finite``; under ``SaturationMode.SAT_NONE``, they map to NaN in
      ``Domain.FINITE`` (OFP8 E4M3 non-saturating) or ``±Inf`` in
      ``Domain.EXTENDED`` (OFP8 E5M2 non-saturating).
    * When ``preserve_neg_zero=True`` (OFP8 section 5.2.1), the sign bit of
      the source value is preserved on zeros (including underflow to zero) and
      NaNs. When ``False`` (MX FP6/FP4), zero is unsigned (``+0.0``).

    ``OCPFloat`` is an operand/elementwise format: it works with
    :class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`,
    :class:`~mptorch.BlockFormat`, and fused pointwise/PWL ops. Dot-product
    MAC accumulators (:class:`~mptorch.quant.SplitMac` and
    :class:`~mptorch.quant.FusedMac`) use :class:`BinaryK`, :class:`SuperFP`,
    or :class:`FixedPoint`.

    Args:
        man_bits: Stored mantissa bits (excluding the implicit leading bit),
            with ``man_bits >= 0``.
        exp_bits: Exponent field width in bits, with ``exp_bits >= 1``.
        bias: Exponent bias.
        reserved_codes: Number of top-binade magnitude codes reserved for
            non-finite values (``1`` for OFP8 E4M3, ``4`` for OFP8 E5M2, ``0``
            for MX FP6/FP4). Defaults to ``0``.
        prng_bits: Random bits drawn by stochastic rounding modes
            (:attr:`RoundMode.SR`, ``SR_B``, ``SR_C``). Defaults to ``0``.
        saturation: Overflow behavior. Defaults to
            ``SaturationMode.SAT_FINITE``.
        domain: Whether the format has infinities (``Domain.EXTENDED``) or not
            (``Domain.FINITE``). Defaults to ``None`` (inferred from
            ``saturation``: finite for ``SAT_FINITE``, extended otherwise).
        preserve_neg_zero: Whether to preserve the input sign bit on zeros and
            NaNs (``True`` for OFP8 E4M3/E5M2, ``False`` for MX FP6/FP4).
            Defaults to ``False``.

    Example::

        >>> from mptorch import OFP8_E4M3, OFP8_E5M2, OCP_E2M1
        >>> OFP8_E4M3.max_finite, OFP8_E5M2.max_finite, OCP_E2M1.max_finite
        (448.0, 57344.0, 6.0)
    """

    man_bits: int
    exp_bits: int
    bias: int
    reserved_codes: int = 0
    _: KW_ONLY
    prng_bits: int = 0
    saturation: SaturationMode = SaturationMode.SAT_FINITE
    domain: Domain | None = None
    preserve_neg_zero: bool = False

    def __post_init__(self) -> None:
        if self.exp_bits < 1:
            raise ValueError(f"OCPFloat needs exp_bits >= 1, got {self.exp_bits}")
        if self.man_bits < 0:
            raise ValueError(f"OCPFloat needs man_bits >= 0, got {self.man_bits}")
        if self.reserved_codes < 0:
            raise ValueError(f"OCPFloat needs reserved_codes >= 0, got {self.reserved_codes}")
        saturation, domain = _resolve_domain(self.saturation, self.domain, "OCPFloat")
        object.__setattr__(self, "saturation", saturation)
        object.__setattr__(self, "domain", domain)
        if self.prng_bits < 0:
            raise ValueError(f"OCPFloat prng_bits must be non-negative, got {self.prng_bits}")
        check_ocp(
            self.man_bits,
            self.exp_bits,
            self.bias,
            self.reserved_codes,
            self.saturation,
            self.prng_bits,
            carrier=torch.float64,
            warn=False,
            domain=self.domain,
        )

    @property
    def is_signed(self) -> bool:
        """All OCP floating-point formats are signed."""
        return True

    @property
    def K(self) -> int:
        """Total bit width, ``1 + exp_bits + man_bits``."""
        return 1 + self.exp_bits + self.man_bits

    @property
    def P(self) -> int:
        """Precision in bits including the implicit leading bit, ``man_bits + 1``."""
        return self.man_bits + 1

    @property
    def max_finite(self) -> float:
        """The largest finite value, excluding the ``reserved_codes`` top codes."""
        return _largest_finite(self.exp_bits, self.man_bits, self.bias, self.reserved_codes)

    @property
    def min_normal(self) -> float:
        """The smallest positive normal value, ``2**(1 - bias)``."""
        return float(2.0 ** (1 - self.bias))

    @property
    def min_subnormal(self) -> float:
        """The smallest positive subnormal value, ``2**(1 - bias - man_bits)``."""
        return float(2.0 ** (1 - self.bias - self.man_bits))


def check_ocp(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int = 0,
    saturation: SaturationMode = SaturationMode.SAT_FINITE,
    prng_bits: int = 0,
    *,
    carrier: torch.dtype = torch.float32,
    warn: bool = True,
    stacklevel: int = 3,
    domain: Domain | None = None,
) -> None:
    """Check whether a carrier can hold an :class:`OCPFloat` format."""
    saturation, resolved = _resolve_domain(saturation, domain, "check_ocp")
    error, warning = _ocp_findings(
        man_bits, exp_bits, bias, reserved_codes, saturation, resolved, prng_bits, carrier
    )
    if error is not None:
        raise ValueError(error)
    if warn and warning is not None:
        warnings.warn(warning, FormatRangeWarning, stacklevel=stacklevel)


def check_ocp_carrier(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int = 0,
    saturation: SaturationMode = SaturationMode.SAT_FINITE,
    prng_bits: int = 0,
    *,
    carrier: torch.dtype,
    domain: Domain | None = None,
) -> None:
    """:func:`check_ocp` variant called inside quantizers and fused ops."""
    saturation, resolved = _resolve_domain(saturation, domain, "check_ocp_carrier")
    _report_per_call(
        *_ocp_findings(
            man_bits, exp_bits, bias, reserved_codes, saturation, resolved, prng_bits, carrier
        )
    )


def check_ocp_storage(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int = 0,
    saturation: SaturationMode = SaturationMode.SAT_FINITE,
    *,
    storage: torch.dtype,
    elementwise: bool = True,
    domain: Domain | None = None,
) -> None:
    """Check whether a narrower storage dtype can hold an :class:`OCPFloat`'s results."""
    saturation, resolved = _resolve_domain(saturation, domain, "check_ocp_storage")
    _check_ocp_storage(
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        saturation,
        resolved,
        storage=storage,
        elementwise=elementwise,
    )


def _check_ocp_storage(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    saturation: SaturationMode,
    domain: Domain,
    *,
    storage: torch.dtype,
    elementwise: bool = True,
) -> None:
    _report_per_call(
        *_ocp_storage_findings(
            man_bits, exp_bits, bias, reserved_codes, saturation, domain, storage, elementwise
        )
    )


def _ocp_label(man_bits: int, exp_bits: int, bias: int, reserved_codes: int) -> str:
    res = f", reserved_codes={reserved_codes}" if reserved_codes else ""
    return f"OCPFloat(man_bits={man_bits}, exp_bits={exp_bits}, bias={bias}{res})"


def _ocp_extent(
    label: str,
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    carrier: _Carrier,
) -> _Extent:
    top_field, top_exp, top_code = _top_of_range(exp_bits, man_bits, bias, reserved_codes, carrier)
    min_exp = 1 - bias
    bottom_exp = step_exp = min_exp - man_bits
    return _Extent(
        label,
        exp_bits,
        man_bits,
        top_field,
        top_exp,
        top_code,
        bottom_exp,
        step_exp,
        carrier.min_simulable_exp,
        _bottom_by_field(carrier),
        min_exp,
        "SUBNORMALS",
    )


@lru_cache(maxsize=512)
def _ocp_findings(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    saturation: SaturationMode,
    domain: Domain,
    prng_bits: int,
    carrier: torch.dtype,
) -> tuple[str | None, str | None]:
    label = _ocp_label(man_bits, exp_bits, bias, reserved_codes)

    def find(c: _Carrier) -> tuple[str | None, str | None]:
        if exp_bits < 1:
            return f"{label} needs exp_bits >= 1, got {exp_bits}", None
        if reserved_codes < 0:
            return f"{label} needs reserved_codes >= 0, got {reserved_codes}", None
        error = _width_error(label, exp_bits, man_bits, prng_bits, c) or _exponent_error(
            label, exp_bits, bias
        )
        if error is not None:
            return error, None
        max_codes = 1 << (exp_bits + man_bits)
        if reserved_codes >= max_codes:
            return (
                f"{label} reserves {reserved_codes} codes, leaving no finite normal value",
                None,
            )
        ext = _ocp_extent(label, man_bits, exp_bits, bias, reserved_codes, c)
        return _range_findings(ext, c)

    return _pointing_wider(find, carrier)


@lru_cache(maxsize=256)
def _ocp_storage_findings(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    saturation: SaturationMode,
    domain: Domain,
    storage: torch.dtype,
    elementwise: bool,
) -> tuple[str | None, str | None]:
    label = _ocp_label(man_bits, exp_bits, bias, reserved_codes)
    if exp_bits < 1 or reserved_codes < 0:
        return None, None
    if _width_error(label, exp_bits, man_bits, 0, _BINARY64) is not None:
        return None, None
    ext = _ocp_extent(label, man_bits, exp_bits, bias, reserved_codes, _BINARY64)
    if ext.top_field < 1 or ext.top_exp < _BINARY64.min_normal_exp:
        return None, None
    return _storage_findings(ext, storage, elementwise, saturation)
