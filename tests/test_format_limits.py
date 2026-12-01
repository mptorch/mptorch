"""What each carrier can hold, and what a narrower tensor can store.

This module guards the format checks of ``mptorch.number`` as ``mptorch.quant``
reports them.

A cast rounds a value of its carrier onto the format's grid and returns a value
of that carrier (binary64 for a float64 tensor or under
``carrier=torch.float64``, binary32 for float32, float16 and bfloat16). A format
with more range or precision than its carrier is therefore quantized
partially: the output is a tensor of plausible numbers in which some of the
format's values never appear. The checks guarded here make that visible, in
two strengths. A format that cannot work at all raises ``ValueError``, and one
that quantizes correctly over the part that fits warns with
``FormatRangeWarning``.

The carrier rule, for binary32: at most 24 significand bits, a largest finite
value no bigger than binary32's, at most seven exponent bits, and a smallest
value no lower than the floor the cast can place. That floor is 2**-125 where
the grid is derived from the input's exponent field, which every binary32
subnormal shares (binaryK's subnormals, superfp's supernormals), and 2**-126
where the bottom is a magnitude compare (``NORMALS``, ``EXTENDED_NORMALS``).
binary64 is the same derivation one carrier wider: 53 bits, 2**1023, floors
2**-1021 and 2**-1022, ten exponent bits.

Only the call knows its carrier, so the checks run per call, against the
carrier the call rounds in. Building a ``BinaryK`` or a ``SuperFP`` raises only
for what neither carrier can do, and warns about nothing.

The storage rule: a result narrower than its carrier (float16 or bfloat16 in
binary32, and float32 too in binary64) is rounded again when it is stored, so
the format the result holds is also checked against that dtype, per call. A
GEMM's sums reach the format's whole value set, so precision above the dtype's
raises and a top or a finest step past the dtype warns. An elementwise
quantizer's inputs are already the dtype's values, so only three edges of the
range can land off the dtype's grid, and those warn.

The pinned boundaries are not derived from the checks under test. They are the
ones ``dev/benchmarks/formats/format_limits.py`` measured against the kernels, with an
oracle built from the format's value set rather than from a second cast:
``sweep --audit`` for binary32, ``sweep --carrier binary64 --audit`` for
binary64, and ``sweep --dtype float16 --audit`` (and ``--dtype bfloat16``) for
storage. A change that moves a bound should move a measurement first.

Fixed point's boundaries are measured with ``format_limits.py fixedpoint ...
--audit`` in both carriers (its value set is a ``mag_bits``-bit integer times
``2**-fl``, so its precision, its ends and its step), with SR's by the
``fixed`` and ``fixed-beyond`` modes of the two cast sweeps, and its storage
rule is held against storing every float16 and bfloat16 value
(``test_the_fixedpoint_storage_rule_is_what_storing_does``). Its ends have no
warning: it always saturates, onto the end on the input's side, so an end the
carrier cannot hold raises -- in two's complement the bottom, ``-2**(mag_bits
- fl)``, a binade past the top.
"""

import itertools
import re
import warnings
from typing import Any

import pytest
import torch

from mptorch import (
    AccumulateAlgorithm,
    BinaryK,
    Domain,
    FixedPoint,
    RoundMode,
    SaturationMode,
    SubnormalsMode,
    SuperFP,
)
from mptorch.number import FormatRangeWarning, check_fixedpoint_storage
from mptorch.number.binaryk import _binaryK_findings
from mptorch.number.fixedpoint import _fixedpoint_storage_findings
from mptorch.number.superfp import _superfp_findings
from mptorch.quant import (
    FusedMac,
    QLinear,
    Quant,
    SplitMac,
    binaryK_matmul,
    binaryK_matmul_fma,
    binaryK_matmul_mixed,
    binaryK_quantize,
    fixedpoint_quantize,
    qmatmul,
    superfp_matmul_fma,
    superfp_quantize,
)
from mptorch.quant.factories.linear import binaryK_gemm_formats
from mptorch.quant.mac import spec_for_mac
from mptorch.quant.ops.binaryk import (
    _binaryK_fma_mixed_spec,
    _binaryK_fma_spec,
    _binaryK_mixed_spec,
    _binaryK_spec,
)
from mptorch.quant.ops.superfp import (
    _superfp_fma_mixed_spec,
    _superfp_fma_spec,
    _superfp_mixed_spec,
    _superfp_spec,
)

F32, F64 = torch.float32, torch.float64
# The two domains, each with a saturation mode it is the default of: the
# domain, not the mode, moves the top of a format's range.
_DOMAINS = ((SaturationMode.SAT_NONE, Domain.EXTENDED), (SaturationMode.SAT_FINITE, Domain.FINITE))


def _silent(call):
    """Run ``call`` with ``FormatRangeWarning`` promoted to an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FormatRangeWarning)
        return call()


def _in(dtype, build):
    """Return a thunk that builds a format and rounds a ``dtype`` tensor to it.

    Running the thunk is the call that checks the format against that dtype's
    carrier. ``build`` is a zero-argument callable, so construction errors
    surface inside the thunk too.
    """
    return lambda: Quant(build())(torch.ones(4, dtype=dtype))


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize(
    "build",
    [
        lambda: BinaryK(8, 4),  # Binary8p4se
        lambda: BinaryK(8, 4, bias=7),  # OCP E4M3
        lambda: BinaryK(8, 3, bias=15),  # OCP E5M2
        lambda: BinaryK(8, 1),  # the one-bit-of-precision end
        lambda: BinaryK(6, 3),
        lambda: BinaryK(11, 4),  # the widest exponent that fits, at the default bias
        lambda: BinaryK(16, 11),
        lambda: BinaryK(8, 4, is_signed=False),
        lambda: BinaryK(8, 4, saturation=SaturationMode.SAT_FINITE),
        lambda: BinaryK(8, 4, subnormals=SubnormalsMode.NORMALS),
        lambda: BinaryK(8, 4, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        # smallest value exactly on the magnitude-compare floor, 2**-126
        lambda: BinaryK(8, 4, bias=127, subnormals=SubnormalsMode.NORMALS),
        lambda: BinaryK(8, 4, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        # the exceptions to that floor, a binade higher at 2**-125 (P = 1 in
        # both modes, EXTENDED_NORMALS at P = 24)
        lambda: BinaryK(8, 1, bias=126, subnormals=SubnormalsMode.NORMALS),
        lambda: BinaryK(8, 1, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        lambda: BinaryK(31, 24, bias=125, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        lambda: BinaryK(8, 4, prng_bits=20),  # man_bits 3 + 20 == binary32's 23
        lambda: SuperFP(3, 4, 1, 7),
        lambda: SuperFP(3, 4, 2, 7),
        lambda: SuperFP(3, 4, 8, 7),
        lambda: SuperFP(2, 4, 8, 7),
        lambda: SuperFP(3, 4, 15, 7),  # one supernormal binade left
        lambda: SuperFP(3, 4, 2, 7, prng_bits=8),
        lambda: FixedPoint(8, 4),
        lambda: FixedPoint(8, 4, symmetric=True),
        lambda: FixedPoint(12, 4, is_signed=False),
        lambda: FixedPoint(25, 0),  # 24 magnitude bits, all of binary32's precision
        lambda: FixedPoint(24, 0, is_signed=False),  # the same, unsigned
        lambda: FixedPoint(16, 4, prng_bits=9),  # 15 + 9 == binary32's 24
        lambda: FixedPoint(8, -120),  # the two's complement bottom is -2**127
        lambda: FixedPoint(8, -121, symmetric=True),  # the largest value in 2**127
        lambda: FixedPoint(8, 125),  # a step of 2**-125, the floor
    ],
)
def test_formats_in_range_are_silent(build, dtype):
    """Formats the library, docs and tests use, plus formats exactly on a bound.

    All are inside binary32's bound, hence inside binary64's, which is wider at
    every edge. A warning here means a check rejects a format the kernels hold.
    """
    _silent(_in(dtype, build))


@pytest.mark.parametrize(
    ("build", "match", "stored"),
    [
        # Precision: binary32 has 24 significand bits and cannot hold a finer
        # grid, so no part of such a format quantizes correctly.
        (lambda: BinaryK(29, 25, bias=8), "bits of precision", True),
        # No finite normal value binary32 can hold: the largest finite value
        # is zero, so every nonzero result overflows and only 0 and the
        # infinities come back. In binary64 every value of these two formats is
        # below float32's smallest, hence `stored` is False.
        (lambda: BinaryK(8, 4, bias=200), "no finite normal value", False),
        (lambda: SuperFP(3, 4, 1, 200), "no finite normal value", False),
        # The random bits share binary32's 23-bit significand field with the
        # mantissa, and 3 + 21 does not fit.
        (lambda: BinaryK(8, 4, prng_bits=21), "stochastic-rounding bits", True),
        (lambda: SuperFP(3, 4, 2, 7, prng_bits=21), "stochastic-rounding bits", True),
        # Fixed point holds every magnitude bit, and the random bits below
        # them, in binary32's 24 bits of precision; and a largest value below
        # binary32's normals leaves nothing to place.
        # (its largest value needs 25 bits, so a float32 result rounds it again)
        (lambda: FixedPoint(26, 0), "25 bits of precision.*binary32, which has 24", "warns"),
        (lambda: FixedPoint(17, 4, prng_bits=9), "stochastic-rounding bits", True),
        (lambda: FixedPoint(8, 133), "below binary32's smallest normal", True),
    ],
)
def test_formats_that_cannot_function_in_binary32_raise_at_the_call(build, match, stored):
    """A format of which binary32 quantizes nothing raises at the float32 call.

    Each is whole in binary64, so building it and a float64 call are silent,
    and the float32 error points at ``carrier=torch.float64``. Naming that
    carrier on float32 operands works when float32 can store the result
    (``stored``), warns when it stores most of it (``"warns"``), and raises the
    storage error otherwise.
    """
    fmt = _silent(build)
    with pytest.raises(ValueError, match=match) as raised:
        Quant(fmt)(torch.ones(4))
    assert "binary64 can hold this format" in str(raised.value)
    assert "carrier=torch.float64" in str(raised.value)
    _silent(lambda: Quant(fmt)(torch.ones(4, dtype=F64)))
    if stored == "warns":
        with pytest.warns(FormatRangeWarning, match="not a float32 value"):
            Quant(fmt, carrier=F64)(torch.ones(4))
    elif stored:
        _silent(lambda: Quant(fmt, carrier=F64)(torch.ones(4)))
    else:
        with pytest.raises(ValueError, match="a float32 result stores none"):
            Quant(fmt, carrier=F64)(torch.ones(4))


def test_a_superfp_past_binary32s_precision_raises_there_and_warns_in_binary64():
    """The binary32 error offers binary64 only when binary64 holds the format.

    With a 24-bit mantissa superfp's supernormal codes are 2**24 binades
    apart, which outruns binary64's bottom as well, so the float32 error
    carries no hint and the float64 call warns.
    """
    fmt = _silent(lambda: SuperFP(24, 4, 1, 7))
    with pytest.raises(ValueError, match="bits of precision") as raised:
        Quant(fmt)(torch.ones(4))
    assert "binary64" not in str(raised.value)
    with pytest.warns(
        FormatRangeWarning, match="finer than binary64's smallest subnormal, 2\\^-1074"
    ):
        Quant(fmt)(torch.ones(4, dtype=F64))


@pytest.mark.parametrize(
    ("build", "match"),
    [
        # precision: binary64 has 53 significand bits
        (lambda: BinaryK(60, 54), "54 bits of precision.*binary64, which has 53"),
        (lambda: SuperFP(53, 4, 1, 7), "54 bits of precision"),
        # no finite normal value binary64 holds
        (lambda: BinaryK(8, 4, bias=2000), "no finite normal value in binary64"),
        # 39 exponent bits: the kernels compute `1 << exp_bits` in a 32-bit int
        (lambda: BinaryK(40, 1), "exponent bits"),
        # normal_binades == 2**exp_bits leaves superfp no supernormal codes:
        # its regions would be misordered and the lowest normal binade lost
        (lambda: SuperFP(3, 4, 16, 7), "no supernormal codes"),
        # the random bits share binary64's 52-bit significand field with the
        # mantissa, and 3 + 50 does not fit
        (lambda: BinaryK(8, 4, prng_bits=50), "stochastic-rounding bits.*52 bits"),
        (lambda: BinaryK(8, 4, prng_bits=-1), "non-negative"),
        # fixed point's ends past binary64's (the two's complement bottom and
        # a symmetric top), and its largest value below binary64's normals
        (lambda: FixedPoint(8, -1017), "most negative value, -2\\^1024"),
        (lambda: FixedPoint(8, -1018, symmetric=True), "largest value, in the 2\\^1024 binade"),
        (lambda: FixedPoint(8, 1030), "below binary64's smallest normal"),
    ],
)
def test_what_no_carrier_can_do_raises_when_the_format_is_built(build, match):
    """Construction raises exactly what binary64, the wider carrier, cannot do."""
    with pytest.raises(ValueError, match=match):
        build()


def test_building_a_format_never_warns():
    """Construction is silent for a range that outruns one carrier or both.

    The carrier is not known until the format is used, so a warning at build
    time would be wrong for one of the two. Resolving a mac or a layer format
    is construction too.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FormatRangeWarning)
        BinaryK(16, 8)  # below binary32's floor
        BinaryK(24, 8)  # above binary64's top as well
        SuperFP(4, 4, 2, 7)  # finer than binary32 at the bottom
        FixedPoint(40, 4)  # past binary32's precision
        FixedPoint(8, -122)  # past binary32's range
        FixedPoint(8, 126)  # below binary32's floor
        spec_for_mac(SplitMac(BinaryK(16, 8), BinaryK(24, 8)))
        binaryK_gemm_formats(16, 8)
    assert caught == []


@pytest.mark.parametrize(
    ("build", "match"),
    [
        # The top: codes above binary32's largest finite value are unreachable,
        # but everything below still quantizes. A wide binaryK used as a
        # precision-only target is exactly this case.
        (lambda: BinaryK(8, 4, bias=-113), "above binary32"),
        (lambda: BinaryK(16, 5), "above binary32"),
        (lambda: BinaryK(16, 8, is_signed=False), "above binary32"),
        (lambda: BinaryK(24, 8), "above binary32"),  # other test modules use it
        (lambda: SuperFP(2, 3, 1, -121), "above binary32"),
        # The bottom: values spaced finer than 2**-149, binary32's smallest
        # subnormal, are not binary32 values at all.
        (lambda: BinaryK(11, 4, bias=200), "apart at the bottom"),
        (lambda: SuperFP(4, 4, 2, 7), "apart at the bottom"),
    ],
)
def test_formats_whose_range_outruns_binary32_warn(build, match):
    """A range past binary32's warns: the part binary32 holds still quantizes."""
    with pytest.warns(FormatRangeWarning, match=match):
        _in(F32, build)()


@pytest.mark.parametrize(
    ("build", "smallest"),
    [
        (lambda: BinaryK(16, 8), "2^-134"),  # P3109's own Binary16p8se
        (lambda: BinaryK(12, 4), "2^-130"),
        (lambda: BinaryK(8, 4, bias=124), "2^-126"),
        (lambda: BinaryK(8, 4, bias=128, subnormals=SubnormalsMode.NORMALS), "2^-127"),
        (lambda: BinaryK(8, 4, bias=127, subnormals=SubnormalsMode.EXTENDED_NORMALS), "2^-127"),
        (lambda: SuperFP(3, 4, 1, 22), "2^-126"),
        (lambda: FixedPoint(8, 126), "2^-126"),  # its step
    ],
)
def test_formats_below_binary32_normals_warn(build, smallest):
    """A smallest value binary32 holds but the cast cannot place warns, by name.

    Every cast classifies its input by the exponent field of the binary32
    word, and all binary32 subnormals share field 0. A format reaching below
    2**-126 is therefore rounded on a grid one binade too coarse (binaryK) or
    onto powers of two the cast cannot name (superfp). The warning names the
    format's smallest value. binary64 places all of these, so a float64 tensor
    is silent.
    """
    with pytest.warns(FormatRangeWarning, match=re.escape(smallest)):
        _in(F32, build)()
    _silent(_in(F64, build))


@pytest.mark.parametrize(
    ("ok", "bad"),
    [
        # SUBNORMALS: the smallest value is 2**(2 - bias - P), and the floor
        # of 2**-125 makes that bias + P <= 127
        (lambda: BinaryK(8, 4, bias=123), lambda: BinaryK(8, 4, bias=124)),
        # NORMALS and EXTENDED_NORMALS decide their bottom by comparing
        # magnitudes rather than by reading an exponent field, so they are
        # exact one binade lower, down to a floor of 2**-126: bias <= 127
        # under NORMALS (floor 2**(1 - bias)) and 126 under EXTENDED_NORMALS
        # (floor just above 2**-bias)
        (
            lambda: BinaryK(8, 4, bias=127, subnormals=SubnormalsMode.NORMALS),
            lambda: BinaryK(8, 4, bias=128, subnormals=SubnormalsMode.NORMALS),
        ),
        (
            lambda: BinaryK(8, 4, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
            lambda: BinaryK(8, 4, bias=127, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        ),
        # The exceptions are where half that floor is out of binary32's
        # reach, which stops these formats a binade short. At P = 1 the round
        # reads the exponent field, sees 2**-127 as a tie between two binades
        # and carries it to the floor ...
        (
            lambda: BinaryK(8, 1, bias=126, subnormals=SubnormalsMode.NORMALS),
            lambda: BinaryK(8, 1, bias=127, subnormals=SubnormalsMode.NORMALS),
        ),
        (
            lambda: BinaryK(8, 1, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
            lambda: BinaryK(8, 1, bias=127, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        ),
        # ... and at P = 24 EXTENDED_NORMALS' half-floor, (1 + 2**-23) * 2**-127,
        # needs a 2**-150 step, below binary32's 2**-149
        (
            lambda: BinaryK(31, 24, bias=125, subnormals=SubnormalsMode.EXTENDED_NORMALS),
            lambda: BinaryK(31, 24, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
        ),
        # which NORMALS' power-of-two floor never needs
        (
            lambda: BinaryK(31, 24, bias=127, subnormals=SubnormalsMode.NORMALS),
            lambda: BinaryK(31, 24, bias=128, subnormals=SubnormalsMode.NORMALS),
        ),
        # superfp's supernormals are placed by the exponent field too: 2**-125
        (lambda: SuperFP(3, 4, 1, 21), lambda: SuperFP(3, 4, 1, 22)),
        # and so is fixed point's step (derived, not swept): 2**-125
        (lambda: FixedPoint(8, 125), lambda: FixedPoint(8, 126)),
    ],
)
def test_bottom_boundary_is_where_it_was_measured(ok, bad):
    """Each pair straddles binary32's bottom bound by one step of the bias.

    ``format_limits.py sweep --audit`` found no wrong answer for ``ok`` and
    wrong answers for ``bad``. A check that drifts from the kernels fails one
    side of a pair.
    """
    _silent(_in(F32, ok))
    with pytest.warns(FormatRangeWarning):
        _in(F32, bad)()


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: BinaryK(8, 1, bias=127, subnormals=SubnormalsMode.NORMALS), "tie between two"),
        (
            lambda: BinaryK(8, 1, bias=127, subnormals=SubnormalsMode.EXTENDED_NORMALS),
            "tie between two",
        ),
        (
            lambda: BinaryK(31, 24, bias=126, subnormals=SubnormalsMode.EXTENDED_NORMALS),
            "round-to-nearest-away",
        ),
        # below 2**-126 the floor itself is out of reach, and the warning says
        # that rather than naming the half-floor
        (lambda: BinaryK(8, 1, bias=128, subnormals=SubnormalsMode.NORMALS), "exponent field"),
    ],
)
def test_bottom_warning_names_the_reason(build, match):
    """The warning text tells the two half-floor limits from the field one.

    A P = 1 tie and a P = 24 half-floor are different defects from a floor in
    the subnormal exponent field, and a user fixes each differently.
    """
    with pytest.warns(FormatRangeWarning, match=match):
        _in(F32, build)()


@pytest.mark.parametrize(
    ("ok", "bad"),
    [
        (lambda: BinaryK(8, 4, bias=-112), lambda: BinaryK(8, 4, bias=-113)),
        (lambda: SuperFP(2, 3, 1, -120), lambda: SuperFP(2, 3, 1, -121)),
    ],
)
def test_top_boundary_is_where_it_was_measured(ok, bad):
    """Each pair straddles binary32's largest finite value by one bias step."""
    _silent(_in(F32, ok))
    with pytest.warns(FormatRangeWarning, match="above binary32"):
        _in(F32, bad)()


@pytest.mark.parametrize(
    ("dtype", "ok", "bad", "match"),
    [
        (
            F32,
            lambda: FixedPoint(8, -120),
            lambda: FixedPoint(8, -121),
            "most negative value, -2\\^128",
        ),
        (
            F32,
            lambda: FixedPoint(8, -121, symmetric=True),
            lambda: FixedPoint(8, -122, symmetric=True),
            "largest value, in the 2\\^128 binade",
        ),
        (
            F32,
            lambda: FixedPoint(7, -121, is_signed=False),
            lambda: FixedPoint(7, -122, is_signed=False),
            "largest value, in the 2\\^128 binade",
        ),
        (
            F64,
            lambda: FixedPoint(8, -1016),
            lambda: FixedPoint(8, -1017),
            "most negative value, -2\\^1024",
        ),
        (
            F64,
            lambda: FixedPoint(8, -1017, symmetric=True),
            lambda: FixedPoint(8, -1018, symmetric=True),
            "largest value, in the 2\\^1024 binade",
        ),
    ],
)
def test_a_fixedpoint_end_past_the_carrier_raises(dtype, ok, bad, match):
    """Fixed point's ends raise where the float formats' top warns: it always
    saturates, onto the end on the input's side, so that end must be a carrier
    value. In two's complement the end farther out is the bottom, -2**(mag_bits
    - fl), a binade past the top; a symmetric or unsigned format goes a binade
    higher. Measured (``format_limits.py fixedpoint ... --audit``): each ``ok``
    exact in every mode, each ``bad`` wrong at its end. binary64's cases raise
    when built."""
    _silent(_in(dtype, ok))
    with pytest.raises(ValueError, match=match):
        _in(dtype, bad)()


# --- binary64's edges -----------------------------------------------------------
#
# The same derivation one carrier wider (53 bits, 2**1023, floors 2**-1021 and
# 2**-1022, ten exponent bits), rounded in by a float64 tensor. Measured by
# `dev/benchmarks/formats/format_limits.py sweep --carrier binary64 --audit`: every
# `ok` below is a format whose audit found no wrong answer and no lost value,
# and every `bad` one whose audit found both, one parameter step away.

EXT64 = SubnormalsMode.EXTENDED_NORMALS
NRM64 = SubnormalsMode.NORMALS


@pytest.mark.parametrize(
    ("ok", "bad"),
    [
        # SUBNORMALS: smallest value 2**(2 - bias - P) >= 2**-1021, so
        # bias + P <= 1023
        (lambda: BinaryK(14, 4, bias=1019), lambda: BinaryK(14, 4, bias=1020)),
        # the magnitude compares, floor 2**-1022: bias <= 1023 under NORMALS
        # and 1022 under EXTENDED_NORMALS
        (
            lambda: BinaryK(14, 4, bias=1023, subnormals=NRM64),
            lambda: BinaryK(14, 4, bias=1024, subnormals=NRM64),
        ),
        (
            lambda: BinaryK(14, 4, bias=1022, subnormals=EXT64),
            lambda: BinaryK(14, 4, bias=1023, subnormals=EXT64),
        ),
        # the half-floor exceptions, a binade short: P = 1 in both modes ...
        (
            lambda: BinaryK(11, 1, bias=1022, subnormals=NRM64),
            lambda: BinaryK(11, 1, bias=1023, subnormals=NRM64),
        ),
        (
            lambda: BinaryK(11, 1, bias=1022, subnormals=EXT64),
            lambda: BinaryK(11, 1, bias=1023, subnormals=EXT64),
        ),
        # ... and EXTENDED_NORMALS at binary64's full precision, whose half-floor
        # needs a 2**-1075 step, below binary64's 2**-1074
        (
            lambda: BinaryK(63, 53, bias=1021, subnormals=EXT64),
            lambda: BinaryK(63, 53, bias=1022, subnormals=EXT64),
        ),
        # which one bit less precision, and NORMALS' power-of-two floor, never need
        (
            lambda: BinaryK(62, 52, bias=1022, subnormals=EXT64),
            lambda: BinaryK(62, 52, bias=1023, subnormals=EXT64),
        ),
        (
            lambda: BinaryK(63, 53, bias=1023, subnormals=NRM64),
            lambda: BinaryK(63, 53, bias=1024, subnormals=NRM64),
        ),
        # superfp's supernormal floor, 2**-1021
        (lambda: SuperFP(3, 4, 1, 917), lambda: SuperFP(3, 4, 1, 918)),
        # fixed point's step (derived, not swept), 2**-1021
        (lambda: FixedPoint(8, 1021), lambda: FixedPoint(8, 1022)),
        # ten exponent bits at P3109's default bias, not eleven
        (lambda: BinaryK(14, 4), lambda: BinaryK(15, 4)),
    ],
)
def test_binary64_bottom_boundary_is_where_it_was_measured(ok, bad):
    """Each pair straddles binary64's bottom bound by one parameter step."""
    _silent(_in(F64, ok))
    with pytest.warns(FormatRangeWarning, match="binary64"):
        _in(F64, bad)()


@pytest.mark.parametrize(
    ("ok", "bad"),
    [
        (lambda: BinaryK(14, 4, bias=0), lambda: BinaryK(14, 4, bias=-1)),
        (lambda: SuperFP(2, 4, 1, -1008), lambda: SuperFP(2, 4, 1, -1009)),
    ],
)
def test_binary64_top_boundary_is_where_it_was_measured(ok, bad):
    """Each pair straddles binary64's largest finite value by one bias step."""
    _silent(_in(F64, ok))
    with pytest.warns(FormatRangeWarning, match="above binary64"):
        _in(F64, bad)()


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: BinaryK(11, 1, bias=1023, subnormals=NRM64), "tie between two"),
        (lambda: BinaryK(11, 1, bias=1023, subnormals=EXT64), "tie between two"),
        (lambda: BinaryK(63, 53, bias=1022, subnormals=EXT64), "round-to-nearest-away"),
        (lambda: BinaryK(11, 1, bias=1024, subnormals=NRM64), "binary64 exponent field"),
        (lambda: BinaryK(14, 4, bias=1020), "binary64 exponent field"),
    ],
)
def test_binary64_bottom_warning_names_the_reason(build, match):
    """binary64's bottom warnings tell the same three reasons apart."""
    with pytest.warns(FormatRangeWarning, match=match):
        _in(F64, build)()


def test_binary64_precision_and_stochastic_bits_are_where_they_were_measured():
    """``P = 53`` and ``man_bits + prng_bits = 52`` are the last binary64 rounds.

    One past either raises when the format is built, since no carrier is wider.
    """
    x = torch.ones(4, dtype=F64)
    _silent(lambda: Quant(BinaryK(63, 53, bias=512))(x))
    _silent(lambda: Quant(BinaryK(14, 4, bias=512, prng_bits=49), RoundMode.SR)(x))
    with pytest.raises(ValueError, match="54 bits of precision"):
        BinaryK(64, 54, bias=512)
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        BinaryK(14, 4, bias=512, prng_bits=50)
    # fixed point: mag_bits = 53 and mag_bits + prng_bits = 53, binary64's precision
    _silent(lambda: Quant(FixedPoint(54, 0))(x))
    _silent(lambda: Quant(FixedPoint(8, 4, prng_bits=46), RoundMode.SR)(x))
    with pytest.raises(ValueError, match="54 bits of precision.*binary64, which has 53"):
        FixedPoint(55, 0)
    # The random bits are the elementwise cast's, checked at the call: a
    # fixed-point GEMM's integer accumulator reads them apart from the format,
    # so the format itself takes up to the 52 a binary64 draw holds.
    fp = FixedPoint(8, 4, prng_bits=47)
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        Quant(fp, RoundMode.SR)(x)
    with pytest.raises(ValueError, match="at most 52 random bits"):
        FixedPoint(8, 4, prng_bits=53)


def test_warning_can_be_filtered():
    """The warning has its own category, so a caller who means it can filter it.

    The filtered call still quantizes.
    """
    fmt = BinaryK(16, 8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", FormatRangeWarning)
        out = Quant(fmt)(torch.ones(4))
    assert caught == []
    assert torch.equal(out, torch.ones(4))


@pytest.mark.parametrize("dtype", [F32, torch.float16, torch.bfloat16])
def test_precision_is_bounded_by_the_carrier_not_by_storage(dtype):
    """Precision is checked against the carrier, not the dtype the tensor stores.

    A float64 operand rounds in binary64, and every other dtype in binary32
    unless the call names binary64. The 41-bit format below holds ``1 + 2**-30``
    exactly and binary32 does not, so the float64 call must return it and the
    narrower calls must raise rather than round it away.
    """
    x = torch.tensor([1.0 + 2.0**-30], dtype=F64)
    assert _silent(lambda: binaryK_quantize(x, 50, 41, bias=256)).item() == 1.0 + 2.0**-30
    with pytest.raises(ValueError, match="bits of precision"):
        binaryK_quantize(x.to(dtype), 50, 41, bias=256)
    with pytest.raises(ValueError, match="bits of precision"):
        superfp_quantize(x.to(dtype), 30, 4, 1, 7)
    # 24 bits of precision is the most binary32 can express, and it is allowed
    # whatever the dtype stores
    assert binaryK_quantize(x.to(dtype), 30, 24, bias=8).dtype == dtype
    # Naming binary64 applies its bounds to the narrower tensor too. The
    # inputs are the dtype's own values, which a finer format hands back
    # unchanged, so the storage check has nothing to report.
    y = x.to(dtype)
    assert torch.equal(_silent(lambda: binaryK_quantize(y, 50, 41, bias=256, carrier=F64)), y)
    # and a carrier narrower than the tensor is refused, not used
    with pytest.raises(ValueError, match="narrower than float64"):
        binaryK_quantize(x, 30, 24, bias=8, carrier=F32)


def test_the_carrier_a_call_rounds_in_is_the_one_it_checks():
    """One format gets each carrier's verdict, picked by dtype and ``carrier=``.

    ``BinaryK(16, 8)`` reaches 2**-134, below binary32's floor and inside
    binary64's.
    """
    mac = SplitMac(BinaryK(16, 8), BinaryK(16, 8))
    mac64 = SplitMac(BinaryK(16, 8), BinaryK(16, 8), carrier=F64)
    a = torch.ones(2, 3, dtype=F64)
    _silent(lambda: qmatmul(a, a.mT, mac))
    with pytest.warns(FormatRangeWarning, match="2\\^-134"):
        qmatmul(a.float(), a.float().mT, mac)
    with pytest.warns(FormatRangeWarning, match="2\\^-134"):
        Quant(BinaryK(16, 8))(a.float())
    # binary64 holds all of it, and a float32 result stores all of it: the
    # finest step, 2**-134, is on float32's subnormal grid (step 2**-149)
    _silent(lambda: qmatmul(a.float(), a.float().mT, mac64))
    _silent(lambda: Quant(BinaryK(16, 8), carrier=F64)(a.float()))


def test_binary64_holds_every_format_binary32_holds():
    """No format is clean in binary32 and flagged in binary64.

    The spec builders ask binary64 only about formats binary32 found something
    in (``_format_findings``), which is sound only if binary64 is wider at
    every edge. Swept over widths, biases either side of both carriers' edges
    and every mode that moves an edge.
    """
    b32 = b64 = 0
    for K, P in itertools.product(range(1, 36), range(1, 28)):
        if P > K:
            continue
        for bias, signed, (sat, domain), sub in itertools.product(
            (-130, -1, 0, 1, 7, 100, 124, 126, 127, 128, 200, 1000, 1022, 1024),
            (True, False),
            _DOMAINS,
            list(SubnormalsMode),
        ):
            for prng_bits in (0, 20):
                args = (K, P, bias, signed, sat, domain, sub, prng_bits)
                if _binaryK_findings(*args, F32) == (None, None):
                    b32 += 1
                    b64 += _binaryK_findings(*args, F64) == (None, None)
    for man_bits, exp_bits, nb, bias in itertools.product(
        range(0, 24), range(1, 11), (1, 2, 7, 30, 255), (-130, 0, 7, 22, 127, 500)
    ):
        for signed, (sat, domain), prng_bits in itertools.product((True, False), _DOMAINS, (0, 12)):
            args = (man_bits, exp_bits, nb, bias, signed, sat, domain, prng_bits)
            if _superfp_findings(*args, F32) == (None, None):
                b32 += 1
                b64 += _superfp_findings(*args, F64) == (None, None)
    assert b32 > 1000
    assert b64 == b32


# --- the plain-integer wrappers reach the same rule ---------------------------
#
# The wrappers in `mptorch.quant.ops` take a format as loose integers and never
# build a `BinaryK`/`SuperFP`, so without their own checks they would quantize
# onto a grid they cannot reach and say nothing. `BinaryK(16, 8)` and
# `SuperFP(3, 4, 1, 22)` are the two formats used below: the first reaches
# 2**-134, the second 2**-126, both inside binary32 at the top and inside
# binary64 everywhere.


@pytest.mark.parametrize(
    "build",
    [
        # the multiply slot, the accumulate slot, and the fused one
        lambda: _binaryK_spec(mul_K=16, mul_P=8),
        lambda: _binaryK_spec(mul_K=8, mul_P=4, acc_K=16, acc_P=8),
        lambda: _binaryK_fma_spec(fma_K=16, fma_P=8),
        # per palette entry, not just the first
        lambda: _binaryK_mixed_spec(mul_K=[8, 16], mul_P=[4, 8]),
        lambda: _binaryK_mixed_spec(mul_K=[8, 8], mul_P=[4, 4], acc_K=[8, 16], acc_P=[4, 8]),
        lambda: _binaryK_fma_mixed_spec(fma_K=[8, 16], fma_P=[4, 8]),
        lambda: _superfp_spec(mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=1, mul_bias=22),
        lambda: _superfp_spec(
            mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=1, mul_bias=7, acc_bias=22
        ),
        lambda: _superfp_fma_spec(
            fma_man_bits=3, fma_exp_bits=4, fma_normal_binades=1, fma_bias=22
        ),
        lambda: _superfp_mixed_spec(
            mul_man_bits=[3, 3],
            mul_exp_bits=[4, 4],
            mul_normal_binades=[1, 1],
            mul_bias=[7, 22],
        ),
        lambda: _superfp_fma_mixed_spec(
            fma_man_bits=[3, 3],
            fma_exp_bits=[4, 4],
            fma_normal_binades=[1, 1],
            fma_bias=[7, 22],
        ),
    ],
)
def test_every_spec_builder_finds_every_slot(build):
    """Each builder checks every format slot against both carriers, silently.

    Each case hides one out-of-range format in a different slot (multiply,
    accumulate, fused, a later palette entry). ``findings`` is a (binary32,
    binary64) pair, each a deduplicated tuple of ``(error, warning)`` entries,
    reported only when a call picks a carrier.
    """
    spec = _silent(build)
    (b32, b64) = spec.findings
    assert len(b32) == 1 and b32[0][0] is None and "smallest value" in str(b32[0][1])
    assert b64 == ()


def test_a_spec_builder_raises_what_no_carrier_can_do():
    """A builder raises what ``BinaryK(60, 54)`` raises when built.

    It takes plain integers and never constructs the format object. A
    ``carrier`` that is not ``torch.float32`` or ``torch.float64`` raises too.
    """
    with pytest.raises(ValueError, match="54 bits of precision"):
        _binaryK_spec(mul_K=8, mul_P=4, acc_K=60, acc_P=54)
    with pytest.raises(ValueError, match="54 bits of precision"):
        binaryK_gemm_formats(60, 54)
    with pytest.raises(TypeError, match="carrier must be a torch.dtype"):
        _binaryK_spec(mul_K=8, mul_P=4, carrier="binary64")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="carrier must be torch.float32"):
        _binaryK_spec(mul_K=8, mul_P=4, carrier=torch.float16)


def test_quantize_wrappers_check_their_format():
    """The elementwise wrappers warn and raise per call, from plain integers,
    fixed point's included for the layouts its constructor refuses."""
    x = torch.zeros(4)
    with pytest.warns(FormatRangeWarning, match=re.escape("2^-134")):
        binaryK_quantize(x, 16, 8)
    with pytest.warns(FormatRangeWarning, match=re.escape("2^-126")):
        superfp_quantize(x, 3, 4, 1, 22)
    with pytest.warns(FormatRangeWarning, match=re.escape("2^-126")):
        fixedpoint_quantize(x, 8, 126)
    with pytest.raises(ValueError, match="no finite normal value"):
        binaryK_quantize(x, 8, 4, bias=200)
    with pytest.raises(ValueError, match="wl must be >= 2"):
        fixedpoint_quantize(x, 1, 0)
    with pytest.raises(ValueError, match="cannot be symmetric"):
        fixedpoint_quantize(x, 8, 4, is_signed=False, symmetric=True)
    with pytest.raises(ValueError, match="prng_bits must be >= 0"):
        fixedpoint_quantize(x, 8, 4, prng_bits=-1)


def test_matmul_wrapper_checks_its_format():
    """A flat GEMM wrapper reports the verdict of the carrier its operands pick."""
    a, b = torch.randn(2, 3), torch.randn(3, 2)
    with pytest.warns(FormatRangeWarning, match=re.escape("2^-134")):
        binaryK_matmul(a, b, mul_K=16, mul_P=8)
    with pytest.raises(ValueError, match="bits of precision"):
        binaryK_matmul(a, b, mul_K=40, mul_P=30, mul_bias=512)
    _silent(lambda: binaryK_matmul(a.double(), b.double(), mul_K=40, mul_P=30, mul_bias=512))


def test_a_format_object_is_checked_once_per_call_at_the_callers_line():
    """A format object is reported once, at the call, naming the caller's line.

    Neither building it nor resolving its mac knows the carrier. The warning
    is raised deep inside mptorch, and ``skip_file_prefixes`` attributes it to
    the first frame outside mptorch and torch.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FormatRangeWarning)
        fmt = BinaryK(16, 8)
        spec_for_mac(SplitMac(fmt, fmt))
        assert caught == []
        qmatmul(torch.ones(2, 3), torch.ones(3, 2), SplitMac(fmt, fmt))
    # both halves round in the one format, and it is reported once
    assert len(caught) == 1
    assert caught[0].filename == __file__


# --- what a tensor narrower than its carrier can store --------------------------
#
# A half-width tensor rounds in binary32, its carrier, and the result is
# rounded again when it is written. Under binary64 a float32 one is too. Only
# the call knows the dtype, so the check runs per call, against the format
# whose values the result holds, and by one of two rules, because the two ops
# reach different parts of that format. float16's bounds are 11 bits of
# precision, a top of 65504 and a finest step of 2**-24, and bfloat16's
# precision is 8 bits. `dev/benchmarks/formats/format_limits.py sweep --dtype float16
# --audit` measured every boundary below through both ops: a fused GEMM over
# operands of the dtype, and the elementwise quantizer over every value of it.

F16, BF16 = torch.float16, torch.bfloat16


def _fma(dtype, **fmt):
    """Return a thunk running a fused GEMM over all-ones ``dtype`` operands.

    The result holds ``fmt``'s values. superfp keywords (``fma_man_bits``)
    select ``superfp_matmul_fma``, anything else ``binaryK_matmul_fma``.
    """
    a, b = torch.ones(2, 3, dtype=dtype), torch.ones(3, 2, dtype=dtype)
    if "fma_man_bits" in fmt:
        return lambda: superfp_matmul_fma(a, b, **fmt)
    return lambda: binaryK_matmul_fma(a, b, **fmt)


def _quant(dtype, *fmt, **kw):
    """Return a thunk quantizing a ``dtype`` tensor elementwise.

    Four positional format arguments select ``superfp_quantize``, two select
    ``binaryK_quantize``.
    """
    x = torch.ones(4, dtype=dtype)
    if len(fmt) == 4:
        return lambda: superfp_quantize(x, *fmt, **kw)
    return lambda: binaryK_quantize(x, *fmt, **kw)


def _fxp_quant(dtype, wl, fl, **kw):
    """Return a thunk quantizing a ``dtype`` tensor to a fixed-point format."""
    x = torch.ones(4, dtype=dtype)
    return lambda: fixedpoint_quantize(x, wl, fl, **kw)


EXT: dict[str, Any] = dict(subnormals_mode=SubnormalsMode.EXTENDED_NORMALS)
NRM: dict[str, Any] = dict(subnormals_mode=SubnormalsMode.NORMALS)
SATF: dict[str, Any] = dict(saturation_mode=SaturationMode.SAT_FINITE)


@pytest.mark.parametrize(
    ("ok", "bad", "match"),
    [
        # the top: a result above 65504 is stored as infinity, and this 5-bit
        # exponent field stays under it only for bias >= 16
        (
            _fma(F16, fma_K=8, fma_P=3, fma_bias=16),
            _fma(F16, fma_K=8, fma_P=3, fma_bias=15),
            "above float16",
        ),
        # the finest step float16 stores, 2**-24, in each subnormals mode and
        # for superfp, followed by superfp's top
        (
            _fma(F16, fma_K=8, fma_P=4, fma_bias=22),
            _fma(F16, fma_K=8, fma_P=4, fma_bias=23),
            "apart at the bottom",
        ),
        (
            _fma(F16, fma_K=8, fma_P=4, fma_bias=22, **NRM),
            _fma(F16, fma_K=8, fma_P=4, fma_bias=23, **NRM),
            "apart at the bottom",
        ),
        (
            _fma(F16, fma_K=8, fma_P=4, fma_bias=21, **EXT),
            _fma(F16, fma_K=8, fma_P=4, fma_bias=22, **EXT),
            "apart at the bottom",
        ),
        (
            _fma(F16, fma_man_bits=2, fma_exp_bits=3, fma_normal_binades=4, fma_bias=13),
            _fma(F16, fma_man_bits=2, fma_exp_bits=3, fma_normal_binades=4, fma_bias=14),
            "apart at the bottom",
        ),
        (
            _fma(F16, fma_man_bits=2, fma_exp_bits=3, fma_normal_binades=4, fma_bias=-8),
            _fma(F16, fma_man_bits=2, fma_exp_bits=3, fma_normal_binades=4, fma_bias=-9),
            "above float16",
        ),
    ],
)
def test_gemm_storage_range_boundaries_warn(ok, bad, match):
    """A GEMM whose last format tops or undercuts the dtype's range warns.

    Its sums land anywhere on that format's grid, so every value of the format
    is a possible result, stored or not.
    """
    _silent(ok)
    with pytest.warns(FormatRangeWarning, match=match):
        bad()


@pytest.mark.parametrize(
    ("ok", "bad", "match"),
    [
        (
            _fma(F16, fma_K=15, fma_P=11, fma_bias=8),
            _fma(F16, fma_K=16, fma_P=12, fma_bias=8),
            "a float16 result holds 11",
        ),
        (
            _fma(BF16, fma_K=12, fma_P=8, fma_bias=8),
            _fma(BF16, fma_K=13, fma_P=9, fma_bias=8),
            "a bfloat16 result holds 8",
        ),
        # nothing of the format is stored: its largest value is under 2**-24,
        # float16's smallest
        (
            _fma(F16, fma_K=8, fma_P=4, fma_bias=22),
            _fma(F16, fma_K=8, fma_P=4, fma_bias=60),
            "none of the format.s nonzero",
        ),
    ],
)
def test_gemm_storage_precision_boundaries_raise(ok, bad, match):
    """One bit past the dtype's precision (float16 11, bfloat16 8) raises.

    Storing would round every sum a second time, so the format does not
    survive. A format the dtype stores no nonzero value of raises as well.
    """
    _silent(ok)
    with pytest.raises(ValueError, match=match):
        bad()


@pytest.mark.parametrize(
    ("ok", "bad", "match"),
    [
        # Edge 1, the top: 65504 is off the grid of a format that reaches past
        # it, and rounds up out of float16's range.
        (_quant(F16, 8, 3, bias=16), _quant(F16, 8, 3, bias=15), "round up out of float16"),
        (_quant(F16, 2, 3, 4, -8), _quant(F16, 2, 3, 4, -9), "round up out of float16"),
        # Edge 2, EXTENDED_NORMALS' hole: 2**-bias is an input float16 has and
        # the format does not, and the value above it, (1 + 2**-3) * 2**-bias,
        # is float16's only while its 2**(-bias - 3) step is, which is up to
        # bias 21. From bias 25 float16 no longer has the hole either.
        (
            _quant(F16, 8, 4, bias=21, **EXT),
            _quant(F16, 8, 4, bias=22, **EXT),
            "no value at 2\\^-22",
        ),
        (
            _quant(F16, 8, 4, bias=25, **EXT),
            _quant(F16, 8, 4, bias=24, **EXT),
            "no value at 2\\^-24",
        ),
        # Edge 3: a largest value finer than float16's grid, which an input
        # reaches only by saturating onto it.
        (_quant(F16, 16, 12, bias=8), _quant(F16, 16, 12, bias=8, **SATF), "saturates to it"),
        (
            _quant(F16, 15, 11, bias=8, **SATF),
            _quant(F16, 16, 12, bias=8, **SATF),
            "saturates to it",
        ),
        # Fixed point has edges 1 and 3 (it always saturates, and has no hole).
        # Edge 1: a range past float16's. It always saturates, so an infinite
        # input lands on the end of its range, which float16 stores as
        # infinity: the symmetric wl=12, fl=-5 ends at 65504, float16's
        # largest value, the asymmetric one at -65536, and wl=13 at 131040.
        (
            _fxp_quant(F16, 12, -5, symmetric=True),
            _fxp_quant(F16, 12, -5),
            "an infinite input",
        ),
        (
            _fxp_quant(F16, 12, -5, symmetric=True),
            _fxp_quant(F16, 13, -5, symmetric=True),
            "an infinite input",
        ),
        # And where 65504 (2047 * 2**5) is off the format's grid, a finite
        # input near it rounds past it too: the asymmetric wl=11, fl=-6 ends
        # at -65536, a step of 64 from its neighbour, while its top, 65472,
        # is inside float16's range.
        (
            _fxp_quant(F16, 11, -6, symmetric=True),
            _fxp_quant(F16, 11, -6),
            "can round up out of float16",
        ),
        # Edge 3: 2047 fits float16's 11 bits, 4095 does not; bfloat16 has 8.
        (_fxp_quant(F16, 12, 0), _fxp_quant(F16, 13, 0), "not a float16 value"),
        (_fxp_quant(BF16, 9, 0), _fxp_quant(BF16, 10, 0), "not a bfloat16 value"),
    ],
)
def test_quantizer_storage_edges_warn(ok, bad, match):
    """The three range edges where a quantizer leaves the dtype's grid warn.

    An elementwise quantizer's inputs are the dtype's values already, and a
    format at least as fine hands them back unchanged, so an off-grid result
    can only come from an edge of the format's range. The audit measured each
    ``ok`` clean and each ``bad`` wrong.
    """
    _silent(ok)
    with pytest.warns(FormatRangeWarning, match=match):
        bad()


@pytest.mark.parametrize(
    ("quantize", "gemm"),
    [
        # more precision than float16: the quantizer hands its input back
        (_quant(F16, 16, 12, bias=8), _fma(F16, fma_K=16, fma_P=12, fma_bias=8)),
        (_quant(BF16, 13, 9, bias=8), _fma(BF16, fma_K=13, fma_P=9, fma_bias=8)),
        # a bottom finer than float16's, which no float16 input rounds into
        (_quant(F16, 8, 4, bias=23), _fma(F16, fma_K=8, fma_P=4, fma_bias=23)),
        (_quant(F16, 16, 11), _fma(F16, fma_K=16, fma_P=11)),
        (
            _quant(F16, 3, 4, 8, 7),
            _fma(F16, fma_man_bits=3, fma_exp_bits=4, fma_normal_binades=8, fma_bias=7),
        ),
        # a top past 65504 whose grid holds 65504 itself
        (_quant(F16, 16, 11, bias=15), _fma(F16, fma_K=16, fma_P=11, fma_bias=15)),
    ],
)
def test_what_a_gemm_reaches_a_quantizer_does_not(quantize, gemm):
    """Formats a quantizer accepts silently and a GEMM warns or raises about.

    The two rules differ exactly where the audit found the two ops differ. One
    rule shared by both ops fails one half of every pair.
    """
    _silent(quantize)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FormatRangeWarning)
        try:
            gemm()
        except ValueError:
            return
    assert caught, "the same format as a GEMM's last rounding should not be silent"


def test_the_storage_rule_is_what_the_kernel_does():
    """One kernel run per rule, so a warning's text is not the only evidence."""
    # BinaryK(8, 3, bias=15) is E5M2's layout, but P3109 reserves only the top
    # code rather than the top binade, so it reaches 98304. 60000 rounds up to
    # 65536 on its grid, and float16 stores that as infinity even though the
    # format saturates.
    x = torch.tensor([60000.0], dtype=F16)
    with pytest.warns(FormatRangeWarning):
        y = binaryK_quantize(x, 8, 3, bias=15, rounding_mode=RoundMode.RU, **SATF)
    assert torch.isinf(y).all()
    assert binaryK_quantize(x.float(), 8, 3, bias=15, rounding_mode=RoundMode.RU, **SATF) == 65536.0
    # the quantizer returns float16's own values for a format finer than it...
    x = torch.tensor([1.0 + 2.0**-10, 3.0 * 2.0**-12, 255.875], dtype=F16)
    assert torch.equal(_silent(lambda: binaryK_quantize(x, 16, 12, bias=8)), x)
    # ...and a GEMM, whose products are not float16's, does not
    a = torch.tensor([[1.0 + 2.0**-10]], dtype=F16)
    with pytest.raises(ValueError, match="bits of precision"):
        binaryK_matmul_fma(a, a, fma_K=16, fma_P=12, fma_bias=8)


def test_a_fixedpoint_result_with_nothing_to_store_raises():
    """A largest value below float16's 2**-24 leaves nothing but zero to store."""
    _silent(_fxp_quant(F16, 2, 24))  # {-2**-23, -2**-24, 0, 2**-24}
    with pytest.raises(ValueError, match="below float16's smallest"):
        _fxp_quant(F16, 2, 25)()


def test_a_computed_fixedpoint_result_needs_every_value_stored():
    """``elementwise=False`` is the rule for a computed result (a pointwise
    op's): more significant bits than the dtype raise, a range or a step past
    it warns, and a format whose every value the dtype holds says nothing."""
    check_fixedpoint_storage(8, 4, storage=F16)
    with pytest.raises(ValueError, match="12 significant bits"):
        check_fixedpoint_storage(13, 4, storage=F16)
    check_fixedpoint_storage(13, 4, storage=torch.float32)
    with pytest.warns(FormatRangeWarning, match="beyond float16's largest"):
        check_fixedpoint_storage(8, -12, storage=F16)
    with pytest.warns(FormatRangeWarning, match="finer than float16's smallest subnormal"):
        check_fixedpoint_storage(4, 26, storage=F16)


def test_a_fixedpoint_range_past_float16_warns_and_says_why():
    """Past float16's range a fixed-point format always warns, since an
    infinite input saturates onto the end of its range, which float16 stores
    as infinity. Where 65504 (2047 * 2**5) is also off the format's grid, a
    finite input near it rounds past it as well, and the warning says that
    instead: a step of 32 holds 65504, and a step of 64 does not."""
    with pytest.warns(FormatRangeWarning, match="an infinite input"):
        _fxp_quant(F16, 16, -5)()
    with pytest.warns(FormatRangeWarning, match="can round up out of float16"):
        _fxp_quant(F16, 16, -6)()


def _dtype_values(dtype):
    """Every value of a 16-bit dtype but NaN, the infinities included, exactly,
    as float64."""
    words = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    values = words.view(dtype).to(F64)
    return values[~torch.isnan(values)]


def _any_restored(values, wl, fl, is_signed, symmetric, dtype):
    """Whether storing in ``dtype`` changes any result of quantizing ``values``.

    Each value is rounded onto the grid in float64, where every value involved
    is exact, down, up and to nearest even (the directions a rounding takes),
    saturating at the ends, and the result is stored in the dtype and read back.
    """
    mag_bits = wl - (1 if is_signed else 0)
    max_code = 2**mag_bits - 1
    min_code = -max_code if symmetric else -(2**mag_bits) if is_signed else 0
    scaled = torch.ldexp(values, torch.tensor(float(fl), dtype=F64))
    for rounding in (torch.floor, torch.ceil, torch.round):
        codes = rounding(scaled).clamp(min_code, max_code)
        results = torch.ldexp(codes, torch.tensor(float(-fl), dtype=F64))
        if not torch.equal(results.to(dtype).to(F64), results):
            return True
    return False


@pytest.mark.parametrize("dtype", [F16, BF16])
@pytest.mark.parametrize("is_signed,symmetric", [(True, False), (True, True), (False, False)])
def test_the_fixedpoint_storage_rule_is_what_storing_does(dtype, is_signed, symmetric):
    """The fixed-point storage rule warns exactly for the formats whose results
    storing changes, in place of a measured sweep.

    Every value of the dtype but NaN is quantized, exactly, to each format over
    a grid of widths and steps, and stored: the rule must warn where some result
    comes back changed and stay silent where none does. The infinities are
    inputs too, since the format saturates them onto the ends of its range.
    Formats with nothing to store are the error's, and left out.
    """
    values = _dtype_values(dtype)
    wrong = []
    for wl, fl in itertools.product(range(2, 20), range(-20, 30)):
        error, warning = _fixedpoint_storage_findings(wl, fl, is_signed, symmetric, dtype, True)
        if error is not None:
            continue
        restored = _any_restored(values, wl, fl, is_signed, symmetric, dtype)
        if restored != (warning is not None):
            wrong.append((wl, fl, restored, warning))
    assert wrong == []


def test_only_the_last_rounding_of_a_gemm_is_stored():
    """Only the format a GEMM rounds last is checked against the dtype.

    The multiply format's products are intermediates in the carrier, and the
    accumulate (or fused) rounding is what the result holds.
    """
    a, b = torch.ones(2, 3, dtype=F16), torch.ones(3, 2, dtype=F16)
    # a multiply format float16 could not store, under an accumulate it can
    _silent(lambda: binaryK_matmul(a, b, mul_K=20, mul_P=16, mul_bias=8, acc_K=8, acc_P=4))
    with pytest.raises(ValueError, match="float16 result holds 11"):
        binaryK_matmul(a, b, mul_K=8, mul_P=4, acc_K=16, acc_P=12, acc_bias=8)
    # with the last rounding off, no format's values are stored and there is
    # nothing to check against the dtype
    _silent(lambda: binaryK_matmul(a, b, mul_K=16, mul_P=12, mul_bias=8, accumulate_quant=False))
    _silent(lambda: binaryK_matmul_fma(a, b, fma_K=16, fma_P=12, fma_bias=8, fma_quant=False))


def test_an_outer_format_is_the_last_rounding():
    """Under BLOCK and TREE the total is what the result holds.

    The outer format rounds it, so the outer format is the one held against
    the dtype, in place of the accumulate format; with no outer format the
    total is a carrier sum and nothing is. KAHAN's result is its sum, the
    accumulate format's, as under NAIVE.
    """
    a, b = torch.ones(2, 3, dtype=F16), torch.ones(3, 2, dtype=F16)
    narrow: dict[str, Any] = dict(mul_K=8, mul_P=4)
    # a 12-bit format, one bit past float16's 11
    wide_acc: dict[str, Any] = dict(acc_K=16, acc_P=12, acc_bias=8)
    wide_outer: dict[str, Any] = dict(outer_K=16, outer_P=12, outer_bias=8)
    for algorithm in (AccumulateAlgorithm.BLOCK, AccumulateAlgorithm.TREE):
        blocked: dict[str, Any] = dict(accumulate_algorithm=algorithm, block_size=4)
        with pytest.raises(ValueError, match="float16 result holds 11"):
            binaryK_matmul(a, b, **narrow, **wide_outer, **blocked)
        # the accumulate format is an intermediate now, whatever its width
        _silent(lambda kw=blocked: binaryK_matmul(a, b, **narrow, **wide_acc, **kw))
        _silent(
            lambda kw=blocked: binaryK_matmul(
                a, b, **narrow, **wide_acc, outer_K=8, outer_P=4, **kw
            )
        )
    with pytest.raises(ValueError, match="float16 result holds 11"):
        binaryK_matmul(a, b, **narrow, **wide_acc, accumulate_algorithm=AccumulateAlgorithm.KAHAN)
    # the carrier's findings cover the outer format like any other it rounds with
    with pytest.raises(ValueError, match="binary32"):
        binaryK_matmul(
            a.float(),
            b.float(),
            **narrow,
            outer_K=40,
            outer_P=30,
            outer_bias=512,
            accumulate_algorithm=AccumulateAlgorithm.BLOCK,
            block_size=4,
        )


def test_every_palette_entry_is_held_against_the_dtype():
    """A mixed GEMM checks each palette entry, not just the first, for storage."""
    a, b = torch.ones(2, 3, dtype=F16), torch.ones(3, 2, dtype=F16)
    prec_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    _silent(lambda: binaryK_matmul_mixed(a, b, prec_idx, mul_K=[8, 8], mul_P=[4, 3]))
    with pytest.raises(ValueError, match="float16 result holds 11"):
        binaryK_matmul_mixed(a, b, prec_idx, mul_K=[8, 16], mul_P=[4, 12], mul_bias=[8, 8])


def test_float32_and_float64_results_are_not_held_against_a_dtype():
    """A result as wide as its carrier stores every value, so nothing is checked."""
    for dtype in (torch.float32, torch.float64):
        _silent(_quant(dtype, 16, 12, bias=8, **SATF))
        _silent(_quant(dtype, 8, 3, bias=15))
    _silent(_fma(torch.float32, fma_K=16, fma_P=12, fma_bias=8))
    _silent(_fma(torch.float64, fma_K=16, fma_P=12, fma_bias=8, carrier=F64))


# The same two rules apply to a float32 result under binary64, at float32's
# bounds: 24 bits of precision, 2**128 and a 2**-149 step for a GEMM, and the
# edges of the range for the quantizer. binary64 carries every format below.
C64: dict[str, Any] = dict(carrier=F64)


@pytest.mark.parametrize(
    ("ok", "bad", "match", "error"),
    [
        (
            _fma(F32, fma_K=31, fma_P=24, fma_bias=8, **C64),
            _fma(F32, fma_K=32, fma_P=25, fma_bias=8, **C64),
            "a float32 result holds 24",
            True,
        ),
        (
            _fma(F32, fma_K=16, fma_P=8, fma_bias=128, **C64),
            _fma(F32, fma_K=16, fma_P=8, fma_bias=127, **C64),
            "above float32",
            False,
        ),
        (
            _fma(F32, fma_K=12, fma_P=4, fma_bias=147, **C64),
            _fma(F32, fma_K=12, fma_P=4, fma_bias=148, **C64),
            "apart at the bottom",
            False,
        ),
        (
            _quant(F32, 12, 4, bias=128, **C64),
            _quant(F32, 12, 4, bias=127, **C64),
            "round up out of float32",
            False,
        ),
        (
            _quant(F32, 40, 30, bias=897, **C64),
            _quant(F32, 40, 30, bias=897, **C64, **SATF),
            "saturates to it",
            False,
        ),
        # float16's bounds hold for a float16 result whichever carrier made it
        (
            _fma(F16, fma_K=15, fma_P=11, fma_bias=8, **C64),
            _fma(F16, fma_K=16, fma_P=12, fma_bias=8, **C64),
            "a float16 result holds 11",
            True,
        ),
        (
            _quant(F16, 8, 3, bias=16, **C64),
            _quant(F16, 8, 3, bias=15, **C64),
            "round up out of float16",
            False,
        ),
        # fixed point's largest value, saturated onto: float32 holds 24 bits
        (
            _fxp_quant(F32, 25, 0, **C64),
            _fxp_quant(F32, 26, 0, **C64),
            "not a float32 value",
            False,
        ),
    ],
)
def test_a_binary64_result_is_held_against_the_narrower_dtype(ok, bad, match, error):
    """The storage rule reads the result's dtype, not the carrier that rounded it."""
    _silent(ok)
    if error:
        with pytest.raises(ValueError, match=match):
            bad()
    else:
        with pytest.warns(FormatRangeWarning, match=match):
            bad()


def test_the_binary64_storage_rule_is_what_the_call_does():
    """The kernel run behind the float32 top-edge warning.

    float32's largest value is off a 4-bit grid that reaches past it, so
    rounding it up in binary64 lands on 2**128, which float32 stores as
    infinity.
    """
    x = torch.tensor([3.4028234663852886e38], dtype=F32)
    with pytest.warns(FormatRangeWarning, match="round up out of float32"):
        y = binaryK_quantize(x, 12, 4, bias=127, rounding_mode=RoundMode.RU, carrier=F64)
    assert y.dtype is F32 and torch.isinf(y).all()
    assert binaryK_quantize(x.double(), 12, 4, bias=127, rounding_mode=RoundMode.RU) == 2.0**128


def test_a_format_object_is_held_against_the_dtype_at_the_call():
    """The mac tier applies the storage rule per call as well.

    A ``BinaryK`` does not know the dtype its values will be stored in.
    """
    mac = SplitMac(BinaryK(8, 4), BinaryK(8, 3, bias=15))
    a = torch.ones(2, 3, dtype=F16)
    _silent(lambda: qmatmul(a.float(), a.float().mT, mac))
    with pytest.warns(FormatRangeWarning, match="above float16"):
        qmatmul(a, a.mT, mac)
    with pytest.raises(ValueError, match="float16 result holds 11"):
        qmatmul(a, a.mT, FusedMac(BinaryK(16, 12, bias=8)))


def test_stochastic_bits_are_bounded_by_the_carrier_not_the_dtype():
    """``man_bits + prng_bits`` is bounded by the carrier's significand field.

    The random bits are drawn against the carrier value the kernel rounds, not
    against the dtype the tensor stores.
    """
    x = torch.rand(64, dtype=BF16)
    sr: dict[str, Any] = dict(rounding_mode=RoundMode.SR)
    # man_bits 3 + 20 == binary32's 23, far past bfloat16's 7
    _silent(lambda: binaryK_quantize(x, 8, 4, prng_bits=20, **sr))
    _silent(
        lambda: binaryK_matmul_fma(
            x[:8].reshape(2, 4), x[:8].reshape(4, 2), fma_K=8, fma_P=4, fma_prng_bits=20, **sr
        )
    )
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        binaryK_quantize(x, 8, 4, prng_bits=21, **sr)
    with pytest.raises(ValueError, match="cannot be negative"):
        binaryK_quantize(x, 8, 4, prng_bits=-1, **sr)
    # binary64 has 52 bits to share, on a float64 tensor or a narrower one
    # that names it
    x64 = x.double()
    _silent(lambda: binaryK_quantize(x64, 8, 4, prng_bits=49, **sr))
    _silent(lambda: binaryK_quantize(x, 8, 4, prng_bits=49, carrier=F64, **sr))
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        binaryK_quantize(x64, 8, 4, prng_bits=50, **sr)
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        binaryK_quantize(x, 8, 4, prng_bits=50, carrier=F64, **sr)
    with pytest.raises(ValueError, match="stochastic-rounding bits"):
        binaryK_matmul_fma(
            x64[:8].reshape(2, 4), x64[:8].reshape(4, 2), fma_K=8, fma_P=4, fma_prng_bits=50, **sr
        )


def test_a_storage_warning_names_the_callers_line():
    """A storage warning names the caller's line at whatever depth it is raised.

    A wrapper, a layer hook and a backward pass reach the check at different
    stack depths, so a fixed ``stacklevel`` would point into mptorch or torch.
    ``skip_file_prefixes`` names the first frame outside both trees.
    """
    lin = QLinear(
        3, 3, formats=binaryK_gemm_formats(mul_K=8, mul_P=4, acc_K=8, acc_P=3, acc_bias=15)
    )
    lin = lin.to(F16)
    x = torch.ones(2, 3, dtype=F16, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FormatRangeWarning)
        binaryK_quantize(x.detach(), 8, 3, bias=15)
        y = lin(x)
        y.sum().backward()
    assert len(caught) >= 4  # the quantizer, the forward, and both gradients
    assert {c.filename for c in caught} == {__file__}


# --- block formats ---------------------------------------------------------------
#
# A block format's element and cast scale are held against binary32 when the
# BlockFormat is built (the block kernels have no other carrier yet), and its
# decoded values against a float16 or bfloat16 result per call: with a
# power-of-two scale the scale follows the block's largest input, so a decoded
# value is a value of the input's dtype except where a block saturates onto an
# elem_max whose significand the dtype lacks; with a mantissa scale (NVFP4) it
# is a binary32 product the dtype does not hold in general.


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_block_storage_findings(dtype):
    import dataclasses

    from mptorch import E8M0, MXFP4_E2M1, MXFP8_E4M3, MXFP8_E5M2, NVFP4, BlockFormat
    from mptorch.quant import block_pack, block_quantize, block_unpack

    x = torch.randn(4, 64, dtype=dtype)
    for fmt in (MXFP8_E4M3, MXFP8_E5M2, MXFP4_E2M1, dataclasses.replace(MXFP8_E4M3, block_rows=32)):
        _silent(lambda fmt=fmt: block_quantize(x, fmt))
        _silent(lambda fmt=fmt: block_unpack(block_pack(x, fmt)))
    with pytest.warns(FormatRangeWarning, match="tensor scale"):
        block_quantize(x, NVFP4)
    wide = BlockFormat(BinaryK(12, 10, bias=3), E8M0, 32)  # a 10-bit largest value
    if dtype is torch.bfloat16:
        with pytest.warns(FormatRangeWarning, match="significant bits"):
            block_quantize(x, wide)
    else:
        _silent(lambda: block_quantize(x, wide))


def test_block_element_must_fit_the_carrier():
    """A block format's element must be one the call's carrier holds entirely:
    binary64's bounds are checked when the format is built, binary32's by a
    call that rounds in binary32."""
    from mptorch import E8M0, BlockFormat
    from mptorch.quant import block_quantize

    with pytest.raises(ValueError, match="fits entirely in binary64"):
        BlockFormat(BinaryK(16, 3), E8M0, 32)  # 13 exponent bits: no carrier
    x = torch.randn(4, 32)
    for elem in (
        BinaryK(12, 3, bias=1),  # a smallest value of 2^-2, top 2^510
        BinaryK(8, 4, bias=130),  # a floor below 2^-125
    ):
        fmt = BlockFormat(elem, E8M0, 32)
        with pytest.raises(
            ValueError, match="fits entirely in binary32.*binary64 can hold this format"
        ):
            block_quantize(x, fmt)
        assert block_quantize(x.double(), fmt).dtype is torch.float64
    # a fixed-point element is held to the fixed-point rule: 15 magnitude bits
    # and 9 stochastic-rounding bits are binary32's 24, and one more is not
    from mptorch import FixedPoint

    block_quantize(x, BlockFormat(FixedPoint(16, 14, symmetric=True, prng_bits=9), E8M0, 16))
    wide = BlockFormat(FixedPoint(16, 14, symmetric=True, prng_bits=10), E8M0, 16)
    with pytest.raises(ValueError, match="fits entirely in binary32.*stochastic-rounding bits"):
        block_quantize(x, wide)
    assert block_quantize(x.double(), wide).dtype is torch.float64


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda x: binaryK_quantize(x, 5, 0), r"has P=0: the precision counts the implicit"),
        (lambda x: binaryK_quantize(x, 5, -3), r"has P=-3: the precision counts the implicit"),
        (
            lambda x: binaryK_quantize(x, 2, 3, 0),
            r"has P=3, more than its K=2 bits hold: they must hold the sign bit and the P - 1 "
            r"stored mantissa bits, so P is at most 2",
        ),
        (
            lambda x: binaryK_quantize(x, 4, 6, 0, is_signed=False),
            r"has P=6, more than its K=4 bits hold: they must hold the P - 1 stored mantissa "
            r"bits, so P is at most 5",
        ),
        (
            lambda x: binaryK_matmul(x.view(2, 4), x.view(4, 2), mul_K=5, mul_P=0),
            r"has P=0: the precision counts the implicit",
        ),
        (
            lambda x: superfp_quantize(x, -1, 4, 2, 7),
            r"has -1 stored mantissa bits: a field cannot have a negative width",
        ),
        (
            lambda x: superfp_quantize(x, 3, -1, 1, 7),
            r"has -1 exponent bits: a field cannot have a negative width",
        ),
    ],
)
def test_a_negative_width_is_refused_in_words(call, message):
    """A format whose widths come out negative is refused with a message that
    says so, not with the "negative shift count" of a shift by its exponent
    width. The flat wrappers take plain integers, so they reach these checks
    without `BinaryK`'s or `SuperFP`'s own bounds."""
    x = torch.randn(8)
    with pytest.raises(ValueError, match=message):
        call(x)


def test_an_unsigned_binaryK_may_have_no_exponent_field_beyond_its_precision():
    """An unsigned format's K bits hold no sign bit, so P = K + 1 leaves an
    exponent field of 0 bits, which the kernels take: it gets the range
    checks' finding, not the shape check's."""
    with pytest.raises(ValueError, match="has no finite normal value"):
        binaryK_quantize(torch.randn(8), 4, 5, 0, is_signed=False)
