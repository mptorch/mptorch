#pragma once

#include "bit_helper.h"
#include "modes.h"
#include "stochastic.h"

// The superfp format cast, one function per rounding mode, built like
// cast_binaryK.h: each reads a SuperfpParamsT built once instead of deriving
// its constants from man_bits, exp_bits, normal_binades and bias on every
// call, and is a template on the carrier (bit_helper.h's FloatTraits). The
// spelling that takes the format parameters, which the exhaustive sweeps
// check these against, is in dev/benchmarks/sweeps/reference_casts.h, written
// independently on purpose.

// superfp has no subnormals. Its top `normal_binades` binades hold ordinary
// normal values with man_bits mantissa bits. The codes the lower binades
// would have spent on mantissas hold instead the zero and successive powers
// of two below the normal binades: the supernormal region, where every value
// is a power of two (an implicit significand of 1.0 and no mantissa bits),
// so each lower binade's 2^man_bits codes extend the range down by
// 2^man_bits binades. A value below the supernormal region rounds to zero or
// to the smallest supernormal. The two cutoffs below sort a carrier exponent
// (unbiased) into the three regions: normal (>= normal_cutoff), supernormal
// ([supernormal_cutoff, normal_cutoff)), and underflow (< supernormal_cutoff).
// Neither depends on the carrier, so this is not a template.
struct SuperfpCutoffs
{
    int normal_cutoff;
    int supernormal_cutoff;
};

// Computes the two region cutoffs of a superfp format. The supernormal
// region spans (2^exp_bits - normal_binades) * 2^man_bits binades, which
// overflows `int` once exp_bits + man_bits reaches 31 (exp_bits 9 with
// binary32's 23 mantissa bits already does, and with binary64's 52 it always
// would). So the span is computed in 64 bits, and a cutoff below -2^30 is
// clamped to -2^30 or -2^30 + 1, whichever has the cutoff's parity:
//   * every exponent a carrier word can hold is above -1100, so no region
//     test changes, and the underflow region is empty both ways;
//   * the casts' `supernormal_cutoff - 1`, and cast_superfp_odd's
//     `target_exp - supernormal_cutoff + 1` for every such exponent, stay
//     inside int, which a cutoff near INT_MIN would overflow;
//   * cast_superfp_odd reads the parity of a code's index from the cutoff,
//     so the parity has to survive.
// Cutoffs at or above -2^30 are unaffected.
CUDA_HOST_DEVICE_INLINE SuperfpCutoffs superfp_region_cutoffs(int man_bits, int exp_bits,
                                                               int normal_binades, int bias)
{
    SuperfpCutoffs c;
    c.normal_cutoff = ((1 << exp_bits) - 1 - bias) - normal_binades + 1;
    const int64_t span = ((int64_t)1 << exp_bits) - normal_binades;
    const int64_t cutoff = (int64_t)c.normal_cutoff - span * ((int64_t)1 << man_bits) + 1;
    const int64_t floor = -((int64_t)1 << 30);
    c.supernormal_cutoff = (int)((cutoff < floor) ? floor + ((cutoff - floor) & 1) : cutoff);
    return c;
}

// The constants the casts below read: the superfp counterpart of
// BinaryKParamsT in cast_binaryK.h, independent of the rounding mode for the
// same reason, and flat for the same reason (a nested aggregate copied into
// each GEMM instantiation blew up nvcc's compile time): the primary template
// serves every carrier, and the binary32 specialization repeats its fields
// before adding the fast path's.
//
// Each of the seven fast_* floats is derived from the format fields above
// it. Carrying them costs registers, so recomputing them where they are used
// was measured instead: with the palette superfp split-mac GEMM at 60-64
// registers both spellings fit the same occupancy, and recomputing is 1-4%
// slower, so they are carried.
template <class T>
struct SuperfpParamsT
{
    using word_t = typename FloatTraits<T>::word_t;
    int man_bits; // kept as is: the man_bits > 0 test chooses the round formula
    int bias;     // kept as is: cast_superfp_odd's man_bits == 0 branch reads it
    // the region boundaries (superfp_region_cutoffs)
    int normal_cutoff;
    int supernormal_cutoff;
    // make_round_params' constants, shared by the nearest, up, down and odd
    // rounds
    bool round_bypass;
    word_t round_mask;
    word_t round_tie;
    int round_shift;
    // for clip_normal_range_exponent. There is no floor among them: superfp's
    // normal arm cannot underflow (UnderflowMode::NONE in bit_helper.h), so
    // the clip gets the overflow bound and zeros, and the two words a binaryK
    // format carries for its floor stay out of this struct, and so out of the
    // register-bound superfp split-mac kernel.
    SaturationRule saturation_rule;
    word_t max_num;
    // no fast path for this carrier; see BinaryKParamsT's
    static constexpr MPTORCH_CONSTANT bool fast_rne = false;
};

template <>
struct SuperfpParamsT<float>
{
    using word_t = uint32_t;
    // the primary template's fields, in its order
    int man_bits;
    int bias;
    int normal_cutoff;
    int supernormal_cutoff;
    bool round_bypass;
    word_t round_mask;
    word_t round_tie;
    int round_shift;
    SaturationRule saturation_rule;
    word_t max_num;
    // The float-arithmetic RNE fast path, see cast_superfp_rne_fast below.
    // Unlike BinaryKParams::fast_rne there is no second half to the gate:
    // superfp takes no SubnormalsMode, so the flag alone decides.
    bool fast_rne;
    float fast_split_c;    // 2^(23 - man_bits) + 1, the Veltkamp split constant
    float fast_normal_min; // 2^normal_cutoff: at or above this, normal region
    float fast_super_min;  // 2^supernormal_cutoff, the smallest supernormal
    float fast_super_half; // 2^(supernormal_cutoff - 1): midway between zero and the smallest supernormal
    float fast_max_finite; // the largest finite magnitude (max_num as a float)
    float fast_clamp_hi;   // 2 * max_finite: the clamp before the split
    float fast_ovf;        // inf under extended SatNone, qNaN under finite SatNone, else max_finite
};

using SuperfpParams = SuperfpParamsT<float>;

// Builds the constants for a superfp format with man_bits, exp_bits,
// normal_binades and bias, in the carrier T, which defaults to binary32 as in
// make_binaryK_params. is_signed and the domain decide which codes at the
// top of the range are reserved, as they do there.
template <class T = float>
CUDA_HOST_DEVICE_INLINE SuperfpParamsT<T> make_superfp_params(int man_bits, int exp_bits, int normal_binades,
                                                              int bias, bool is_signed,
                                                              SaturationMode saturation_mode, Domain domain)
{
    using F = FloatTraits<T>;
    SuperfpParamsT<T> p;
    p.man_bits = man_bits;
    p.bias = bias;

    SuperfpCutoffs cutoffs = superfp_region_cutoffs(man_bits, exp_bits, normal_binades, bias);
    p.normal_cutoff = cutoffs.normal_cutoff;
    p.supernormal_cutoff = cutoffs.supernormal_cutoff;

    RoundParamsT<T> round_p = make_round_params<T>(man_bits);
    p.round_bypass = round_p.bypass;
    p.round_mask = round_p.mask;
    p.round_tie = round_p.tie;
    p.round_shift = round_p.shift;

    // P3109's reserved codes, as in binaryK: the top binade's last code is
    // +infinity in the extended domain, and in an unsigned format the NaN is
    // above it. A signed format's NaN is the code that would hold -0.0 (the
    // sign bit alone), which costs no magnitude code.
    const int reserved_codes = (domain == Domain::EXTENDED) + (is_signed ? 0 : 1);
    NormalRangeParamsT<T> normal_p =
        make_normal_range_params<T>(exp_bits, man_bits, bias, saturation_mode, domain, reserved_codes);
    p.saturation_rule = normal_p.saturation_rule;
    p.max_num = normal_p.max_num;

    if constexpr (F::HAS_FAST_CAST)
    {
        // ---- The gate and constants of the float-arithmetic RNE fast path
        // (cast_superfp_rne_fast). The normal region rounds exactly as
        // binaryK's does, so most conditions are make_binaryK_params' (the
        // man_bits bound is one wider, for the reason given at it). The rest
        // replace binaryK's subnormal-grid conditions with the ones the
        // supernormal and underflow regions need.
        int e_split = 23 - man_bits;                // split_c's exponent
        int max_exp = (int)(p.max_num >> 23) - 127; // max_num's exponent
        int min_exp = -bias + 1;                    // the normal clip's floor
        p.fast_rne =
            // man_bits == 0 takes round_bitwise_nearest_even's zero-argument
            // overload, which works differently (it breaks ties on the
            // exponent's parity, not the significand's) and which the
            // Veltkamp split does not model. The upper bound is 23 rather
            // than binaryK's 22: binaryK's comes from the magic add's
            // headroom, which superfp does not use, so the only limit left is
            // the split constant's own. At man_bits == 24 its exponent
            // 23 - man_bits goes negative and the identity breaks
            // (dev/benchmarks/sweeps/gemm_cast_superfp_arith.cu finds 23
            // exact and 24 wrong on about 1.7e7 inputs per configuration).
            man_bits >= 1 && man_bits <= 23 &&
            // SAT_PROPAGATE clamps a finite value that overflows but keeps an
            // infinite input infinite, which one saturating compare cannot
            // tell apart once the clamp has run.
            saturation_mode != SaturationMode::SAT_PROPAGATE &&
            // no finite normal value at all (see make_normal_range_params)
            p.max_num != 0 &&
            // 2 * max_finite (the clamp) and fast_split_c * that product must
            // both stay finite.
            max_exp <= 126 && max_exp + e_split + 3 <= 128 &&
            // 2^normal_cutoff is a region boundary the selects compare
            // against, so it must be a normal binary32 value.
            p.normal_cutoff >= -125 && p.normal_cutoff <= 127 &&
            // So must 2^supernormal_cutoff and its midpoint, unless the whole
            // underflow region lies below binary32's range, which is the
            // common case for man_bits >= 8 (the cutoff is normal_cutoff
            // minus a multiple of 2^man_bits, so it drops quickly).
            // supernormal_cutoff <= -127 puts every representable input,
            // binary32 subnormals and zero included, at or above it, so
            // nothing underflows, and the two constants are set to zero below
            // rather than to powers of two binary32 cannot hold. -126 is the
            // one value both arms exclude: there target_exp == -127 is exactly
            // supernormal_cutoff - 1, so the integer path rounds every nonzero
            // binary32 subnormal up to 2^-126, while a compare against the
            // midpoint 2^-127 would round up only half of them.
            ((p.supernormal_cutoff >= -125 && p.supernormal_cutoff <= 127) ||
             p.supernormal_cutoff <= -127) &&
            // The regions must be ordered as the integer path's if/else chain
            // reads them. normal_binades == 1 << exp_bits puts
            // supernormal_cutoff one above normal_cutoff, and then an exponent
            // equal to normal_cutoff passes the underflow test and flushes to
            // zero, while a single `ax >= 2^normal_cutoff` compare would send
            // it to the normal region.
            p.supernormal_cutoff <= p.normal_cutoff &&
            // In the normal region rounding can only raise the exponent, so
            // clip_normal_range_exponent's underflow branch is unreachable and
            // saturation is the compare's only job, as long as the region
            // starts at or above that branch's floor.
            p.normal_cutoff >= min_exp;

        bool no_underflow = p.supernormal_cutoff <= -127;
        p.fast_split_c = F::pow2(e_split) + 1.0f;
        p.fast_normal_min = F::pow2(p.normal_cutoff);
        // With the underflow region out of binary32's reach there is no floor
        // to lift a rounded magnitude to, so fast_super_min is zero and the
        // fmax leaves the rounding alone, which is what "nothing underflows"
        // means.
        //
        // fast_super_half is still a real threshold there, because the
        // rounding has one that binary32 does not: the nearest power of two
        // to a binary32 subnormal below 2^-127 is zero, so the supernormal arm
        // returns a magnitude of zero for those inputs and for nothing else
        // (the word test is ab < 0x00400000, and ab == 0x00400000 ties up to
        // 2^-126). Setting this boundary to the largest binary32 value below
        // 2^-127, rather than to 0, is what keeps a zero out of the fast
        // path's copysign, and with it the sign-clear that would otherwise
        // run on every value.
        p.fast_super_min = no_underflow ? 0.0f : F::pow2(p.supernormal_cutoff);
        const uint32_t below_tie = F::BELOW_TIE;
        p.fast_super_half = no_underflow ? reinterpret_cast<const MPTORCH_THREAD T &>(below_tie) : F::pow2(p.supernormal_cutoff - 1);
        p.fast_max_finite = reinterpret_cast<const MPTORCH_THREAD T &>(p.max_num);
        p.fast_clamp_hi = 2.0f * p.fast_max_finite;
        const uint32_t ovf_bits = (p.saturation_rule == SaturationRule::SAT_NONE_FINITE) ? quiet_nan_bits<uint32_t>() : uint32_t(F::INF_BITS);
        p.fast_ovf = (saturation_mode == SaturationMode::SAT_NONE) ? reinterpret_cast<const MPTORCH_THREAD T &>(ovf_bits) : p.fast_max_finite;
        if (!p.fast_rne)
        {
            // With the gate closed, set the unused constants to harmless
            // finite values, so that entering the path by mistake cannot
            // produce an infinity or a NaN.
            p.fast_split_c = 1.0f;
            p.fast_normal_min = 0.0f;
            p.fast_super_min = 0.0f;
            p.fast_super_half = 0.0f;
            p.fast_max_finite = 0.0f;
            p.fast_clamp_hi = 0.0f;
            p.fast_ovf = 0.0f;
        }
    }
    return p;
}

// A float-arithmetic replacement for cast_superfp_nearest_even's integer
// body, for the formats make_superfp_params' gate admits. It is the superfp
// counterpart of cast_binaryK_rne_fast (see the note there for the Veltkamp
// split and the contraction requirement), and it takes that function's
// normal-region half unchanged: superfp's normal branch is the same code as
// binaryK's, so a Veltkamp split rounds it to man_bits + 1 significand bits
// and one compare saturates it.
//
// What differs is everything below normal_cutoff. binaryK has a subnormal
// grid of fixed spacing, which adding a constant reaches in two float
// operations. superfp instead has the supernormal region, which rounds to
// the nearest power of two with ties going to the even exponent, a rule
// about the exponent field rather than the significand, so no sequence of
// float operations reproduces it (a 1-bit Veltkamp split breaks ties the
// other way: it sends 3.0 to 4.0 where superfp sends it to 2.0). That region
// therefore stays integer arithmetic, but it is the cheap part of the
// integer path: six branchless integer operations, against the 17 or so
// data-dependent branches the fast path replaces overall.
//
//   ax >= 2^normal_cutoff            normal      -> Veltkamp split, saturate
//   2^(supernormal_cutoff - 1) < ax  supernormal -> nearest power of two, at
//                                                   least 2^supernormal_cutoff
//   otherwise                        underflow   -> +0.0
//
// The second line is a strict compare against the midpoint rather than
// against 2^supernormal_cutoff because that is what the integer path's
// underflow branch does: at the topmost underflow exponent any nonzero
// significand rounds up, and the midpoint itself ties to even, which is zero.
//
// A NaN passes through unchanged, and an infinity is handled as the integer
// path's NaN/inf arm handles it (saturate_nonfinite: infinity under
// SAT_NONE, the largest finite value under both SatFinite modes).
//
// The function has two spellings, one for GPUs and one for host CPUs, and
// each shape was chosen by measurement. On the device one float compare puts
// `ax` in a region, and unlike in the binaryK counterpart the two arms stay
// behind a real branch rather than both being computed and one selected:
// the region below 2^normal_cutoff, where ordinary data lies (normal_binades
// is usually 1 or 2), is already only five operations in the integer path,
// so computing the normal arm as well and discarding it costs 7% in the GEMM
// (dev/benchmarks/sweeps/gemm_cast_superfp_arith.cu measures both forms).
// The values of a warp are nearly always in one region for real operand
// distributions, so the branch is nearly free where the extra arm is not.
// The supernormal arm rounds the magnitude, signs it with a copysign and
// selects the floor, the flush or the NaN over it, and neither a NaN nor an
// infinity needs a branch of its own: `inf >= fast_normal_min` is true, so
// an infinity takes the normal arm, where the clamp and the saturating
// compare produce exactly fast_ovf, and every compare against a NaN is
// false, so a NaN takes the supernormal arm.
//
// On a host this spelling ran at 0.85-0.98x of the integer path on
// supernormal operands in the shipped kernels, and 0.77-0.84x under KAHAN:
// the integer path's supernormal arm is a branch on the exponent field and a
// round of the signed word, and the selects cost a host CPU what they do not
// cost a GPU. So the host's spelling is the integer path's shape with the
// fast path's arithmetic. One unsigned range test on |x|'s word sends
// everything from 1.5 * 2^supernormal_cutoff to 2^normal_cutoff to a round of
// the signed word, five operations with the tie folded into the add; a
// second, bounded by the infinity's word, sends the normal region to the
// device's Veltkamp arm; and what is left (a NaN, the flush, and the binade
// under the floor, where the round alone would fall below it) is a branch
// ordinary data does not take. Against the integer path, in the shipped
// kernels (measured at f9a6aa9): split-mac GEMMs 1.24-1.32x on supernormal
// operands and 1.08-1.10x on normal ones, FMA 1.05-1.12x and 0.97-1.05x,
// elementwise binary32 1.24-1.31x and 0.98-1.73x. The sweep checks each
// spelling over all 2^32 inputs on the backend that compiles it.
//
// binary32 only, like the binaryK counterpart, and behind MPTORCH_FAST_CAST
// for the same reason: the split's `t` must be a separately rounded value.
#if defined(MPTORCH_FAST_CAST)
CUDA_HOST_DEVICE_INLINE float cast_superfp_rne_fast(float origin_float, const MPTORCH_THREAD SuperfpParams &p)
{
    using F = FloatTraits<float>;
    // MPTORCH_SUPERFP_RNE_HOST_SPELLING exists only for the sweeps: it lets
    // a device pass compile the host's spelling, so that the GPU can run its
    // format grids over it (dev/benchmarks/sweeps/gemm_cast_superfp_arith.cu).
    // Nothing the extension builds defines it.
    // Metal also takes the word-compare host spelling (immune to subnormal FTZ).
#if !defined(__CUDA_ARCH__) || defined(MPTORCH_SUPERFP_RNE_HOST_SPELLING)
    // The host's spelling (see the note above). Everything is read from the
    // word: |x|'s for the region tests, and the signed one for the round.
    const uint32_t w = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(origin_float);
    const uint32_t ab = w & 0x7FFFFFFFu;
    const uint32_t normal_bits = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(p.fast_normal_min);
    const uint32_t min_bits = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(p.fast_super_min);
    // Below lo the round would fall under the region's floor: lo is
    // 1.5 * 2^supernormal_cutoff (min_bits has no significand bits), or
    // 2^-127 when there is no underflow region (min_bits is 0), below which
    // the round gives a signed zero. The gate keeps supernormal_cutoff below
    // normal_cutoff, so lo < normal_bits and the range is not empty.
    const uint32_t lo = min_bits | 0x00400000u;
    if (ab - lo < normal_bits - lo)
    {
        // The supernormal region, the common case: the nearest power of two,
        // on the signed word. Below 2^normal_cutoff <= 2^127 the exponent
        // field is at most 0xFD, so the carry stops inside it and the sign
        // bit is untouched. The tie is folded into the add: 0x3FFFFF, plus
        // one when the biased field is even, carries out of the significand
        // when the significand is above half, and at exactly half only from
        // an even field, whose exponent is odd (the bias is odd), so a tie
        // goes to the even exponent: round_bitwise_nearest_even's
        // zero-argument rule.
        const uint32_t q = (w + 0x003FFFFFu + ((~w >> 23) & 1u)) & 0xFF800000u;
        return reinterpret_cast<const MPTORCH_THREAD float &>(q);
    }
    if (ab - normal_bits <= 0x7F800000u - normal_bits)
    {
        // The normal region, infinity included and NaN not: the device's
        // arm, except that |x| comes from the word and the sign is put back
        // on the word. Taking |x| as fabsf(origin_float) and signing with
        // copysignf needs the input in both register files, which g++
        // provided for a bfloat16 input (which starts in an integer register)
        // with a store and two reloads, one of them 16 bytes wide, that the
        // store cannot forward: 0.64x on bfloat16 normal-region data at
        // eight threads.
        const float ax = reinterpret_cast<const MPTORCH_THREAD float &>(ab);
        float xc = F::fmin_nonneg(ax, p.fast_clamp_hi);
        float t = F::rn_mul(p.fast_split_c, xc);
        float nrm = F::rn_sub(t, F::rn_sub(t, xc));
        if (nrm > p.fast_max_finite)
            nrm = p.fast_ovf;
        const uint32_t out = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(nrm) | (w & 0x80000000u);
        return reinterpret_cast<const MPTORCH_THREAD float &>(out);
    }
    // The rare cases, as the integer path's underflow arm handles them: a
    // NaN returns its own bits; a value at or below the flush midpoint, a
    // bare +0.0; one between the midpoint and lo, the region's floor, signed
    // (only the topmost underflow binade and the lower half of the floor's
    // binade get here).
    const uint32_t half_bits = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(p.fast_super_half);
    const uint32_t out = (ab > 0x7F800000u) ? w : (ab > half_bits) ? (min_bits | (w & 0x80000000u)) : 0u;
    return reinterpret_cast<const MPTORCH_THREAD float &>(out);
#else
    float ax = fabsf(origin_float);
    const uint32_t inf_bits = F::INF_BITS;
    const float inf = reinterpret_cast<const MPTORCH_THREAD float &>(inf_bits);

    if (ax >= p.fast_normal_min)
    {
        // The normal region: clamp before rounding, so that the Veltkamp
        // product cannot overflow; anything at or above the clamp is out of
        // range anyway.
        float xc = F::fmin_nonneg(ax, p.fast_clamp_hi);
        float t = F::rn_mul(p.fast_split_c, xc);
        float nrm = F::rn_sub(t, F::rn_sub(t, xc));
        if (nrm > p.fast_max_finite)
            nrm = p.fast_ovf;
        // `<= inf` rather than `< inf`: an infinity is out of range and takes
        // nrm, which the compare above already made fast_ovf (infinity under
        // SAT_NONE, the largest finite value under both SatFinite modes), and
        // only a NaN, which never reaches this arm, would fail the compare.
        // `nrm` is never zero (|x| >= 2^normal_cutoff, and the split keeps
        // its exponent), so this return has nothing to unsign.
        return copysignf((ax <= inf) ? nrm : ax, origin_float);
    }

    // The supernormal region: round |x| to the nearest power of two, ties to
    // the even exponent (round_bitwise_nearest_even's zero-argument
    // overload, written out here on a sign-cleared word).
    uint32_t ab = reinterpret_cast<const MPTORCH_THREAD uint32_t &>(ax);
    uint32_t q = (ab + 0x00400000u) & 0xFF800000u;
    uint32_t is_tie = (ab & 0x007FFFFFu) == 0x00400000u;
    q -= ((is_tie << 23) & ~q);
    float spn = reinterpret_cast<const MPTORCH_THREAD float &>(q);
    // The sign goes on the supernormal magnitude, which fast_super_half
    // guarantees is nonzero, and the flush arm then selects a bare +0.0 over
    // it: P3109's zero is unsigned, and so is superfp's. Signing first costs
    // nothing (it is the same copysign, one select earlier) and is what lets
    // this path return without a sign-clear on every value. The max handles
    // the topmost underflow binade, whose nearest power of two is below the
    // region but which rounds up into it.
    float signed_spn = copysignf(F::fmax_nonneg(spn, p.fast_super_min), origin_float);
    float out = (ax > p.fast_super_half) ? signed_spn : 0.0f;
    // Every compare against a NaN is false, so a NaN falls through to the
    // input itself, with its exact bit pattern, payload included.
    return (ax < inf) ? out : origin_float;
#endif
}
#endif

// Rounds to nearest, ties to even: the NearestTiesToEven projection of
// origin_float onto the superfp format p describes. A negative input to an
// unsigned format returns 0. Every arm returns a word that is already
// P3109's unsigned zero where it is zero, so nothing needs unsigning on the
// way out.
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_nearest_even(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

#if defined(MPTORCH_FAST_CAST_SUPERFP_RNE)
    // The same for every thread of a warp in the single-format kernels and
    // for every thread of a palette slot in the palette ones, so the test
    // costs a predicated compare and the integer body below is jumped over,
    // not fetched (on a host, a branch on a value fixed for the whole call).
    // See cast_binaryK_nearest_even for why the test is outside the
    // `if constexpr`, and MPTORCH_FAST_CAST_SUPERFP_RNE in bit_helper.h for
    // why the Apple GPU does not take this path.
    if (p.fast_rne)
    {
        if constexpr (F::HAS_FAST_CAST)
            return cast_superfp_rne_fast(origin_float, p);
    }
#endif

    word_t target, quantize_bits;
    target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    T quantized{T(0)};

    int target_exp = (int)((target >> F::MAN_BITS) & F::FIELD_MASK) - F::BIAS;

    bool supernormal = (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff);
    bool underflow = target_exp < p.supernormal_cutoff;
    if (target_exp == F::INF_EXP)
    {
        // NaN and infinity inputs: a NaN passes through, and an infinity
        // saturates under both SatFinite modes
        quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (supernormal)
    {
        // unsigned_zero_bits, because a carrier subnormal reaches this arm
        // when the underflow region is out of the carrier's reach
        // (supernormal_cutoff below its smallest exponent), and rounding it
        // to the nearest power of two can clear the magnitude but keep the
        // sign. Two instructions on a word already in a register.
        quantize_bits = unsigned_zero_bits(round_bitwise_nearest_even(target));
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (underflow)
    {
        // Ties to even between 0 and the smallest supernormal magnitude
        // (2^supernormal_cutoff): only the topmost underflow exponent
        // (supernormal_cutoff - 1) can be at or above the midpoint; anything
        // below it flushes to zero, +0.0, since superfp has no -0.0 code any
        // more than P3109 does.
        word_t sign_bit = target & F::SIGN_MASK;
        quantize_bits = 0u;
        if (target_exp == p.supernormal_cutoff - 1 && (target & F::MAN_MASK) != 0)
        {
            // above the midpoint: round up to the smallest supernormal;
            // exactly at it (an all-zero mantissa), the tie goes to zero, the
            // even code
            quantize_bits = ((word_t)(p.supernormal_cutoff + F::BIAS) << F::MAN_BITS) | sign_bit;
        }
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else
    {
        quantize_bits = (p.man_bits > 0)
                            ? round_bitwise_nearest_even(target, p.round_bypass, p.round_mask, p.round_tie, p.round_shift)
                            : round_bitwise_nearest_even(target);
        quantize_bits = clip_normal_range_exponent<UnderflowMode::NONE>(
            target, quantize_bits, p.saturation_rule, word_t(0), word_t(0), p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }

    return quantized; // already unsigned where it is zero, see the arms above
}

// Rounds to nearest, ties away from zero.
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_nearest_away(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

    word_t target, quantize_bits;
    target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    T quantized;

    int target_exp = (int)((target >> F::MAN_BITS) & F::FIELD_MASK) - F::BIAS;

    bool supernormal = (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff);
    bool underflow = target_exp < p.supernormal_cutoff;

    if (target_exp == F::INF_EXP)
    {
        quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (supernormal)
    {
        // see cast_superfp_nearest_even's supernormal arm for the mask
        quantize_bits = unsigned_zero_bits(round_bitwise_nearest_away(target, 0));
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (underflow)
    {
        word_t sign_bit = target & F::SIGN_MASK;
        if (target_exp >= p.supernormal_cutoff - 1)
        {
            quantize_bits = ((word_t)(p.supernormal_cutoff + F::BIAS) << F::MAN_BITS) | sign_bit;
        }
        else
        {
            quantize_bits = 0u; // flushed: the zero is unsigned
        }
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else
    {
        quantize_bits = round_bitwise_nearest_away(target, p.round_bypass, p.round_mask, p.round_tie);
        quantize_bits = clip_normal_range_exponent<UnderflowMode::NONE>(
            target, quantize_bits, p.saturation_rule, word_t(0), word_t(0), p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }

    return quantized; // already unsigned where it is zero, see the arms above
}

// Rounds to odd. In the supernormal region the codes are powers of two, so
// "odd" is the parity of a code's index counted from the bottom of the
// region, and an inexact value moves up one power of two when its index is
// even.
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_odd(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

    word_t target, quantize_bits;
    target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    T quantized;

    int target_exp = (int)((target >> F::MAN_BITS) & F::FIELD_MASK) - F::BIAS;

    bool supernormal = (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff);
    bool underflow = target_exp < p.supernormal_cutoff;

    if (target_exp == F::INF_EXP)
    {
        quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (supernormal)
    {
        // The code's index, counted from 1 at the smallest supernormal. Only
        // its parity is read. superfp_region_cutoffs keeps that parity when
        // it clamps a deep cutoff, and keeps this subtraction inside int.
        int stored_index = target_exp - p.supernormal_cutoff + 1;
        word_t mask = F::MAN_MASK;
        bool sticky = (target & mask) != 0;
        bool already_odd = (stored_index & 1) != 0;
        quantize_bits = target & ~mask;
        if (sticky && !already_odd)
            quantize_bits += (word_t(1) << F::MAN_BITS);
        // see cast_superfp_nearest_even's supernormal arm
        quantize_bits = unsigned_zero_bits(quantize_bits);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (underflow)
    {
        if ((target & F::ABS_MASK) == 0)
        {
            quantized = T(0); // a zero input rounds to the unsigned zero
        }
        else
        {
            word_t sign_bit = target & F::SIGN_MASK;
            quantize_bits = ((word_t)(p.supernormal_cutoff + F::BIAS) << F::MAN_BITS) | sign_bit;
            quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
        }
    }
    else
    {
        if (p.man_bits > 0)
        {
            quantize_bits = round_bitwise_odd(target, p.round_bypass, p.round_mask);
        }
        else
        {
            word_t mask = F::MAN_MASK;
            bool sticky = (target & mask) != 0;
            bool already_odd = ((target_exp + p.bias) & 1) != 0;
            quantize_bits = target & ~mask;
            if (sticky && !already_odd)
                quantize_bits += (word_t(1) << F::MAN_BITS);
        }
        quantize_bits = clip_normal_range_exponent<UnderflowMode::NONE>(
            target, quantize_bits, p.saturation_rule, word_t(0), word_t(0), p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }

    return quantized; // already unsigned where it is zero, see the arms above
}

// Rounds a magnitude up (away from zero), for cast_superfp_up and
// cast_superfp_down; origin_float must be >= 0 (a -0.0 is).
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_absolute_up(T origin_float, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    word_t target, quantize_bits;
    target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    T quantized;

    int target_exp = (int)((target >> F::MAN_BITS) & F::FIELD_MASK) - F::BIAS;

    bool supernormal = (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff);
    bool underflow = target_exp < p.supernormal_cutoff;

    if (target_exp == F::INF_EXP)
    {
        quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (supernormal)
    {
        // the mask is for a -0.0 input, which compares >= 0 and so arrives
        // here as a magnitude with the sign bit set; see the RNE cast's arm
        quantize_bits = unsigned_zero_bits(round_bitwise_up(target, 0));
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (underflow)
    {
        if ((target & F::ABS_MASK) == 0)
        {
            quantized = T(0); // -0.0 included: the zero is unsigned
        }
        else
        {
            quantize_bits = (word_t)(p.supernormal_cutoff + F::BIAS) << F::MAN_BITS;
            quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
        }
    }
    else
    {
        quantize_bits = round_bitwise_up(target, p.round_bypass, p.round_mask);
        // the clip's magnitude form: this helper is handed |x|, so the
        // signed form would only put back a sign bit that is always clear
        // (see clip_normal_range_exponent)
        quantize_bits = clip_normal_range_magnitude<UnderflowMode::NONE>(
            target, quantize_bits, p.saturation_rule, word_t(0), word_t(0), p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }

    return quantized;
}

// Rounds a magnitude down (toward zero); the counterpart of
// cast_superfp_absolute_up.
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_absolute_down(T origin_float, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    word_t target, quantize_bits;
    target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    T quantized;

    int target_exp = (int)((target >> F::MAN_BITS) & F::FIELD_MASK) - F::BIAS;

    bool supernormal = (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff);
    bool underflow = target_exp < p.supernormal_cutoff;

    if (target_exp == F::INF_EXP)
    {
        quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (supernormal)
    {
        // see cast_superfp_absolute_up's arm
        quantize_bits = unsigned_zero_bits(round_bitwise_down(target, 0));
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else if (underflow)
    {
        quantize_bits = 0u; // flushed: the zero is unsigned
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    else
    {
        quantize_bits = round_bitwise_down(target, p.round_bypass, p.round_mask);
        // the clip's toward-zero magnitude form: this helper is handed |x|,
        // and a magnitude rounded toward zero overflows to max_num in every
        // saturation mode (see clip_normal_range_magnitude_toward_zero)
        quantize_bits = clip_normal_range_magnitude_toward_zero<UnderflowMode::NONE>(quantize_bits, word_t(0),
                                                                                    p.max_num);
        quantized = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }

    return quantized;
}

// The three directed modes (toward +inf, toward -inf, toward zero), built
// from the two magnitude helpers above.
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_up(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

    // Every compare against a NaN is false, so a NaN takes the negating arm
    // below. Negating on the word (bit_helper.h's flip_sign and
    // negate_magnitude) carries it through the helper's own NaN/inf arm
    // untouched, where `-x` on the device may canonicalize a NaN's payload
    // and sign. As in cast_binaryK_up, the helper returns a magnitude, so
    // that negation is the only remaining way to a -0.0, and
    // negate_magnitude leaves a zero unsigned.
    if (MPTORCH_IS_NONNEGATIVE(origin_float))
        return cast_superfp_absolute_up(origin_float, p);
    else
        return negate_magnitude(cast_superfp_absolute_down(flip_sign(origin_float), p));
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_down(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

    // see cast_superfp_up
    if (MPTORCH_IS_NONNEGATIVE(origin_float))
        return cast_superfp_absolute_down(origin_float, p);
    else
        return negate_magnitude(cast_superfp_absolute_up(flip_sign(origin_float), p));
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_zero(T origin_float, bool is_signed, const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    if (MPTORCH_IS_NONNEGATIVE(origin_float))
        return cast_superfp_down(origin_float, is_signed, p);
    else
        return cast_superfp_up(origin_float, is_signed, p);
}

// Stochastic rounding: P3109's StochasticA, B or C with N random bits, as
// `st` says (common/stochastic.h; R is the draw's N bits directly below the
// format's significand, as in cast_binaryK_stochastic). Each region rounds
// between its own two neighbours, in integer arithmetic on the word:
//
//   * the normal binades: the word form, then the clip's overflow test;
//   * a supernormal binade, whose two neighbours are its power of two 2^e
//     and the next one: the word form with no mantissa bit kept, so eta is
//     the input's mantissa fraction, and R placed at bit MAN_BITS - N;
//   * below the smallest value 2^c (c = supernormal_cutoff): zero or 2^c, by
//     the bit test on the input's significand.
//
// A carrier subnormal is read with the exponent 1 - BIAS its field encodes;
// one inside a format's supernormal binades (a cutoff below the carrier's
// normals, which only a format that warns about its range has) takes the
// last arm. Laid out as cast_binaryK_stochastic is, for its reasons: the
// supernormal binades and then the normal ones each take one compare against
// StochasticT's bounds, and every other input takes the inline path below.
// The supernormal binades come first because they cover most of a superfp
// format's range: SuperFP(3, 4, 2, 7)'s normal binades start at 2^7, so
// nearly every product of two N(0, 1) values is a supernormal.

// The supernormal binades' word form: the result is 2^e or 2^(e+1), never
// zero. R, which the draw holds at bit `shift`, is added at bit
// MAN_BITS - N, man_bits higher.
template <class T>
CUDA_HOST_DEVICE_INLINE T sr_superfp_supernormal(typename FloatTraits<T>::word_t target,
                                                 typename FloatTraits<T>::word_t rand_prob,
                                                 const MPTORCH_THREAD StochasticT<T> &st, int man_bits)
{
    using word_t = typename FloatTraits<T>::word_t;
    const word_t t = target + ((rand_prob & st.draw) << man_bits) + st.or_sup - ((rand_prob >> st.shift) & st.tie_sup);
    const word_t quantize_bits = t & st.keep_sup;
    return reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
}

// The normal binades' word form, then the overflow test.
template <class T>
CUDA_HOST_DEVICE_INLINE T sr_superfp_normal(T origin_float, typename FloatTraits<T>::word_t target,
                                            typename FloatTraits<T>::word_t rand_prob,
                                            const MPTORCH_THREAD StochasticT<T> &st,
                                            const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    word_t quantize_bits = sr_round_in_place<T>(target, rand_prob, st);
#if defined(MPTORCH_FAST_CAST)
    // The same compare in place of the clip as in cast_binaryK_stochastic's
    // normal arm; see the note there for why one magnitude test reproduces
    // clip_normal_range_exponent. The clip's underflow arm is unreachable
    // here too: this arm is entered only at or above normal_cutoff, the
    // gate's `normal_cutoff >= min_exp` puts that at or above the clip's
    // floor, and `y` is nonzero.
    if (p.fast_rne)
    {
        if constexpr (F::HAS_FAST_CAST)
        {
            T y = reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
            return (fabsf(y) > p.fast_max_finite) ? copysignf(p.fast_ovf, origin_float) : y;
        }
    }
#endif
    quantize_bits = clip_normal_range_exponent<UnderflowMode::NONE>(target, quantize_bits, p.saturation_rule,
                                                                    word_t(0), word_t(0), p.max_num);
    return reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
}

// Every input outside both ranges, handled in the cast's order.
template <class T>
CUDA_HOST_DEVICE_INLINE T sr_superfp_outside(T origin_float, typename FloatTraits<T>::word_t rand_prob,
                                             const MPTORCH_THREAD StochasticT<T> &st, bool is_signed,
                                             const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    if (MPTORCH_NEGATIVE_TO_UNSIGNED(origin_float, is_signed))
        return T(0);

    const word_t target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    const int field = (int)((target >> F::MAN_BITS) & F::FIELD_MASK);
    const int target_exp = field - F::BIAS;

    if (target_exp == F::INF_EXP)
    {
        const word_t quantize_bits = saturate_nonfinite(target, p.saturation_rule, p.max_num);
        return reinterpret_cast<const MPTORCH_THREAD T &>(quantize_bits);
    }
    if (target_exp < p.normal_cutoff && target_exp >= p.supernormal_cutoff && field != 0)
        return sr_superfp_supernormal<T>(target, rand_prob, st, p.man_bits);
    if (target_exp < p.normal_cutoff)
    {
        // zero or 2^c, by the bit test on the input's significand m, which
        // has MAN_BITS + c - e bits below 2^c. 2^c is a carrier normal for a
        // format inside the carrier's range; for one that only warns, its
        // word may be zero (no carrier value), and the result is then zero
        const int e = field == 0 ? 1 - F::BIAS : target_exp;
        const word_t m = (target & F::MAN_MASK) | (field == 0 ? word_t(0) : (word_t(1) << F::MAN_BITS));
        const bool up = sr_away_below_or_above<word_t>(m, F::MAN_BITS + p.supernormal_cutoff - e - st.bits - 1,
                                                       sr_draw<T>(rand_prob, st), st.bits, st.variant, F::WORD_BITS);
        const word_t step = sr_pow2_word<T>(p.supernormal_cutoff);
        const word_t out = step | (target & F::SIGN_MASK);
        return (up && step != 0) ? reinterpret_cast<const MPTORCH_THREAD T &>(out) : T(0);
    }
    return sr_superfp_normal<T>(origin_float, target, rand_prob, st, p);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_stochastic(T origin_float, typename FloatTraits<T>::word_t rand_prob,
                                                  const MPTORCH_THREAD StochasticT<T> &st, bool is_signed,
                                                  const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    const word_t target = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin_float);
    const word_t w = target & st.wmask;
    if (w - st.lo_sup < st.span_sup)
        return sr_superfp_supernormal<T>(target, rand_prob, st, p.man_bits);
    if (w - st.lo < st.span)
        return sr_superfp_normal<T>(origin_float, target, rand_prob, st, p);
    return sr_superfp_outside(origin_float, rand_prob, st, is_signed, p);
}

// A superfp format's stochastic constants: stochastic.h's, plus the word
// bounds of its normal binades (from normal_cutoff's exponent field to the
// infinities') and of its supernormal ones (from supernormal_cutoff's field,
// never field 0, up to normal_cutoff's), built as make_stochastic_binaryK
// builds its bounds.
template <class T>
CUDA_HOST_DEVICE_INLINE StochasticT<T> make_stochastic_superfp(const MPTORCH_THREAD SuperfpParamsT<T> &p,
                                                               bool is_signed, int spec)
{
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    StochasticT<T> st = make_stochastic<T>(p.man_bits, spec);
    st.wmask = is_signed ? F::ABS_MASK : ~word_t(0);
    const word_t inf = (word_t)F::FIELD_MASK << F::MAN_BITS;
    st.lo = sr_field_word<T>(p.normal_cutoff);
    st.span = st.lo < inf ? inf - st.lo : word_t(0);
    st.lo_sup = sr_field_word<T>(p.supernormal_cutoff > 1 - F::BIAS ? p.supernormal_cutoff : 1 - F::BIAS);
    st.span_sup = st.lo > st.lo_sup ? st.lo - st.lo_sup : word_t(0);
    return st;
}

// The same cast, taking the spec a format's prng_bits field carries
// (stochastic.h).
template <class T>
CUDA_HOST_DEVICE_INLINE T cast_superfp_stochastic(T origin_float, typename FloatTraits<T>::word_t rand_prob,
                                                  int spec, bool is_signed,
                                                  const MPTORCH_THREAD SuperfpParamsT<T> &p)
{
    const StochasticT<T> st = make_stochastic_superfp<T>(p, is_signed, spec);
    return cast_superfp_stochastic(origin_float, rand_prob, st, is_signed, p);
}
