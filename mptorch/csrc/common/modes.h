#pragma once

/*
SubnormalsMode: what the exponent-zero codes of a binaryK format hold, and so
where the bottom of the format's range lies.

SUBNORMALS:
The exponent-zero codes hold subnormal values, as in IEEE 754. This is IEEE
P3109's behaviour: every P3109 format with more than one bit of precision has
subnormals.

NORMALS:
Only normal values are representable. The exponent-zero codes hold only the
zero and, with the sign bit set, the NaN. Not a P3109 format.

EXTENDED_NORMALS:
The exponent-zero codes hold one more binade (the values that share one
exponent) of normal values instead of subnormals, which extends the range
down by a factor of two. Not a P3109 format. As in every binaryK format, the
code with a zero mantissa in that binade is still the format's zero, and with
the sign bit set its NaN, so the extra binade's values start one step above
the power of two that code would otherwise hold. With man_bits == 0 that step
is the whole binade, and the mode behaves as NORMALS.

Below its smallest value every mode rounds the same way. A magnitude |x|
there has two candidates, zero and the smallest value x_min, and the rounding
mode chooses between them: round to nearest takes the nearer one, and on a
tie RNE takes zero and RNA takes x_min; the directed modes take the candidate
in their direction; round to odd takes x_min, the nonzero one; and stochastic
rounding takes x_min with probability |x| / x_min. bit_helper.h's
UnderflowMode implements this rule.
*/

enum class SubnormalsMode
{
    SUBNORMALS,
    NORMALS,
    EXTENDED_NORMALS
};

/*
SaturationMode: what becomes of a value beyond the format's largest finite
value, IEEE P3109's three saturation modes. Which value is the largest finite
one is decided by the format's domain (Domain, below), which P3109 specifies
separately; make_normal_range_params in bit_helper.h reserves the codes. In an
unsigned format every mode returns 0 for a negative number.

SAT_FINITE:
P3109 SatFinite. Every result is clamped to the representable finite range,
an infinite input included. A NaN input passes through unchanged.

SAT_PROPAGATE:
P3109 SatPropagate. A finite value that overflows is clamped to the largest
finite value, while an infinite input stays infinite. A format in the finite
domain has no infinity, and there P3109 clamps an infinite input too, which
is SatFinite exactly (the interim report v4.1's omega-Saturate table), so the
entry points decode it as SAT_FINITE.

SAT_NONE:
P3109 SatNone, as its interim report v4.1 states it (section 4.7.5). Rounding
comes before saturation, so a value overflows when its rounding is past the
largest finite value. In the extended domain it becomes an infinity of its
sign, unless it was rounded toward zero: RZ, RD on a positive value and RU on
a negative one give the largest finite value of its sign instead, as in IEEE
754. An infinite input stays infinite in every rounding mode. In the finite
domain, which has no infinities, both an overflow (other than toward zero) and
an infinite input become the carrier's quiet NaN with the sign of the infinity
they replace.
 */

enum class SaturationMode
{
    SAT_FINITE,
    SAT_PROPAGATE,
    SAT_NONE
};

/*
Domain: IEEE P3109's domain of a format. In the extended domain the top code
of each sign is an infinity; in the finite domain those codes hold finite
values, one more step of range. A format's default domain is finite under
SatFinite and extended otherwise (default_domain), the rule Python's formats
follow when they are given no domain.

The schemas take a format's saturation mode and domain as one integer, its
saturation code: the mode, plus SATURATION_DOMAIN_FLIP when the domain is not
the mode's default (saturation_code). So 0, 1 and 2 are the three modes in
their default domains; 4 is SatFinite in the extended domain; 5 is
SatPropagate in the finite domain, which decodes as SAT_FINITE (see
SAT_PROPAGATE above); 6 is SatNone in the finite domain. mptorch.number.modes'
_saturation_code is the Python twin.
*/

enum class Domain
{
    EXTENDED,
    FINITE
};

#if defined(__CUDACC__)
#define MPTORCH_MODES_FN __host__ __device__ constexpr inline
#else
#define MPTORCH_MODES_FN constexpr inline
#endif

// Metal puts a program-scope variable in the constant address space, and
// bit_helper.h's MPTORCH_CONSTANT is not defined yet here.
#if defined(__METAL_VERSION__)
constexpr constant int SATURATION_DOMAIN_FLIP = 4;
#else
constexpr int SATURATION_DOMAIN_FLIP = 4;
#endif

MPTORCH_MODES_FN Domain default_domain(SaturationMode m)
{
    return m == SaturationMode::SAT_FINITE ? Domain::FINITE : Domain::EXTENDED;
}

// Whether a saturation code names a (mode, domain) pair: 0 to 2 and 4 to 6.
MPTORCH_MODES_FN bool is_saturation_code(int code)
{
    return code >= 0 && code <= 6 && code != 3;
}

MPTORCH_MODES_FN Domain domain_of(int code)
{
    if (!is_saturation_code(code))
        return Domain::EXTENDED;
    const Domain d = default_domain(static_cast<SaturationMode>(code & 3));
    if ((code & SATURATION_DOMAIN_FLIP) == 0)
        return d;
    return d == Domain::FINITE ? Domain::EXTENDED : Domain::FINITE;
}

// The mode a saturation code names. A code that names no pair comes back as
// itself, a value no SaturationMode has, which saturation_code returns
// unchanged: the check that refuses it (format_checks.cpp's check_format)
// then prints the value the caller passed.
MPTORCH_MODES_FN SaturationMode saturation_of(int code)
{
    if (!is_saturation_code(code))
        return static_cast<SaturationMode>(code);
    const SaturationMode m = static_cast<SaturationMode>(code & 3);
    if (m == SaturationMode::SAT_PROPAGATE && domain_of(code) == Domain::FINITE)
        return SaturationMode::SAT_FINITE;
    return m;
}

MPTORCH_MODES_FN int saturation_code(SaturationMode m, Domain d)
{
    const int v = static_cast<int>(m);
    if (v < 0 || v > 2)
        return v;
    return v | (d == default_domain(m) ? 0 : SATURATION_DOMAIN_FLIP);
}

/*
RoundMode: each is one of IEEE P3109's rounding modes, whose P3109 name is in
parentheses.

RNE:
Round to nearest, ties to even (NearestTiesToEven)

RNA:
Round to nearest, ties away from zero (NearestTiesToAway)

RU:
Round up (TowardPositive)

RD:
Round down (TowardNegative)

RZ:
Round toward zero (TowardZero)

RO:
Round to odd (ToOdd)

SR, SR_B, SR_C:
Stochastic rounding with N = prng_bits random bits, read as an integer R in
[0, 2^N) (StochasticA, StochasticB and StochasticC). With eta the fraction of
the way |x| lies from its lower neighbour in the format to its upper one, the
magnitude rounds away from zero if and only if floor(eta * 2^N) + R >= 2^N
(A), floor(eta * 2^(N+1)) + 2R + 1 >= 2^(N+1) (B), or RNITE(eta * 2^N) + R >=
2^N (C, where RNITE rounds to nearest, ties to even), in every region of every
format (common/stochastic.h). Only the entry points see SR_B and SR_C: they
turn them into SR and record the variant next to N in the format's prng_bits,
so that each kernel has a single stochastic instantiation.
*/
enum class RoundMode
{
    RNE,
    RNA,
    RU,
    RD,
    RZ,
    RO,
    SR,
    SR_B,
    SR_C
};

/*
AccumulateAlgorithm: how a GEMM sums its products along K. gemm_accumulate.h
states the three algorithms other than NAIVE step by step, and holds their
policies. Every GEMM and conv computation can use all four (a GEMM past NAIVE
runs through its op's *_accumulated twin), except the palette ops, which run
NAIVE only; the odd ops run the other three only in a build with
MPTORCH_ODD_ACCUMULATED=1.

NAIVE:
The running sum is rounded to the accumulate format after every addition.

KAHAN:
Kahan-compensated summation of the (rounded) products: a compensation term,
itself kept in the accumulate format, carries the error of each addition into
the next one.

BLOCK:
Two-level block summation, in the style of FABsum: the products of each block
of K are summed into a block sum (the inner precision), which is then added,
and rounded, possibly in a different outer format, to the running total.

TREE:
The products of each block are summed pairwise, as a binary tree, before the
block's sum is added to the running total. Split macs only: a fused
multiply-add has no separate product to put in the tree.
*/
enum class AccumulateAlgorithm
{
    NAIVE,
    KAHAN,
    BLOCK,
    TREE
};
