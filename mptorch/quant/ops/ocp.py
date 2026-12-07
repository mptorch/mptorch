"""Flat elementwise quantizer wrappers for exact OCP floating-point formats."""

import torch

from mptorch import Domain, RoundMode, SaturationMode
from mptorch.number.base import _resolve_domain
from mptorch.number.modes import _saturation_code
from mptorch.number.ocp import (
    _check_ocp_storage,
    _ocp_findings,
    _ocp_storage_findings,
    check_ocp_carrier,
)

from ._checks import (
    _BELOW_BINARY64,
    _CARRIER,
    _NARROW_STORAGE,
    _call_carrier,
    _narrowed,
    _quantizer_operand,
    _refuse_widening_in_place,
)
from ._spec import _quant_spec, _QuantSpec


def ocp_quantize(
    x: torch.Tensor,
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int = 0,
    prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_FINITE,
    preserve_neg_zero: bool = False,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to an exact OCP floating-point format.

    Implements the OFP8 rev 1.0 (section 5.2.1) and MX v1.0 (section 5.3)
    conversion rules directly on CPU, CUDA, and MPS. See
    :class:`mptorch.OCPFloat` for the parameter meanings and presets
    (``OFP8_E4M3``, ``OFP8_E5M2``, ``OCP_E2M3``, ``OCP_E3M2``, ``OCP_E2M1``).
    """
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "ocp_quantize")
    check_ocp_carrier(
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        saturation_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_ocp_storage(
            man_bits,
            exp_bits,
            bias,
            reserved_codes,
            saturation_mode,
            domain,
            storage=dtype,
            elementwise=True,
        )

    out = torch.ops.mptorch.ocp_quant.default(
        _quantizer_operand(x, widen),
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        prng_bits,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        preserve_neg_zero,
    )
    return _narrowed(out, dtype) if widen else out


def ocp_quantize_(
    x: torch.Tensor,
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int = 0,
    prng_bits: int = 0,
    rounding_mode: RoundMode = RoundMode.RNE,
    saturation_mode: SaturationMode = SaturationMode.SAT_FINITE,
    preserve_neg_zero: bool = False,
    *,
    carrier: torch.dtype | None = None,
    domain: Domain | None = None,
) -> torch.Tensor:
    """Round every element of ``x`` to an exact OCP floating-point format, in place."""
    dtype = x.dtype
    wide, widen = _call_carrier(carrier, dtype)
    saturation_mode, domain = _resolve_domain(saturation_mode, domain, "ocp_quantize")
    check_ocp_carrier(
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        saturation_mode,
        prng_bits,
        carrier=_CARRIER[wide],
        domain=domain,
    )
    if dtype in (_BELOW_BINARY64 if wide else _NARROW_STORAGE):
        _check_ocp_storage(
            man_bits,
            exp_bits,
            bias,
            reserved_codes,
            saturation_mode,
            domain,
            storage=dtype,
            elementwise=True,
        )
    if widen:
        _refuse_widening_in_place("ocp_quantize", dtype)

    torch.ops.mptorch.ocp_quant_.default(
        x,
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        prng_bits,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        preserve_neg_zero,
    )
    return x


def _ocp_quant_spec(
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    prng_bits: int,
    rounding_mode: RoundMode,
    saturation_mode: SaturationMode,
    preserve_neg_zero: bool,
    *,
    carrier: torch.dtype | None,
    in_place: bool,
    domain: Domain,
) -> _QuantSpec:
    """Resolve an :func:`ocp_quantize` call once, for :class:`mptorch.quant.Quant`."""
    ops = (torch.ops.mptorch.ocp_quant.default, torch.ops.mptorch.ocp_quant_.default)
    args = (
        man_bits,
        exp_bits,
        bias,
        reserved_codes,
        prng_bits,
        rounding_mode.value,
        _saturation_code(saturation_mode, domain),
        preserve_neg_zero,
    )
    fields = (man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain)
    return _quant_spec(
        ops,
        args,
        "ocp_quantize",
        in_place,
        carrier,
        lambda c: _ocp_findings(*fields, prng_bits, c),
        lambda dtype, elementwise: _ocp_storage_findings(*fields, dtype, elementwise),
    )
