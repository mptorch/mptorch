#pragma once

// Exact OCP floating-point casts (OFP8 rev 1.0 E4M3/E5M2 and MX v1.0 FP6/FP4):
// builds a BinaryKParamsT<T> with OCP's reserved top-binade code count
// (1 for E4M3, 4 for E5M2, 0 for E2M3/E3M2/E2M1) via make_normal_range_params,
// reuses binaryK's fast-RNE and bitwise/stochastic casts unchanged, and
// optionally preserves the source sign bit on zeros and NaNs (OFP8 section 5.2.1).

#include "cast_binaryK.h"

template <class T = float>
CUDA_HOST_DEVICE_INLINE BinaryKParamsT<T> make_ocp_params(int man_bits, int exp_bits, int bias,
                                                          int reserved_codes,
                                                          SaturationMode saturation_mode,
                                                          Domain domain)
{
    using F = FloatTraits<T>;
    BinaryKParamsT<T> p;
    p.man_bits = man_bits;
    p.min_exp = -bias + 1;

    RoundParamsT<T> round_p = make_round_params<T>(man_bits);
    p.round_bypass = round_p.bypass;
    p.round_mask = round_p.mask;
    p.round_tie = round_p.tie;
    p.round_shift = round_p.shift;

    NormalRangeParamsT<T> norm_p = make_normal_range_params<T>(
        exp_bits, man_bits, bias, saturation_mode, domain, reserved_codes, false);
    p.saturation_rule = norm_p.saturation_rule;
    p.min_num = norm_p.min_num;
    p.half_num = norm_p.half_num;
    p.max_num = norm_p.max_num;

    SubnormalRangeParams sub_p = make_subnormal_range_params<T>(man_bits, bias);
    p.subnormal_min_exponent_store = sub_p.min_exponent_store;

    if constexpr (F::HAS_FAST_CAST)
    {
        const int e_split = F::MAN_BITS - man_bits;
        const int e_magic = F::MAN_BITS + p.min_exp - man_bits;
        const int max_exp = static_cast<int>(p.max_num >> F::MAN_BITS) - F::BIAS;
        p.fast_rne =
            man_bits >= 1 && man_bits <= 22 &&
            saturation_mode != SaturationMode::SAT_PROPAGATE &&
            p.max_num != 0 &&
            p.min_exp >= -126 && p.min_exp <= 126 &&
            p.min_exp - man_bits >= -125 &&
            e_magic >= -126 && e_magic <= 126 &&
            max_exp <= 126 && max_exp + e_split + 3 <= 128 &&
            p.min_exp <= max_exp;

        p.fast_split_c = F::pow2(e_split) + 1.0f;
        p.fast_magic = 1.5f * F::pow2(e_magic);
        p.fast_min_normal = F::pow2(p.min_exp);
        p.fast_max_finite = reinterpret_cast<const MPTORCH_THREAD T &>(p.max_num);
        p.fast_clamp_hi = 2.0f * p.fast_max_finite;
        const uint32_t ovf_bits =
            (p.saturation_rule == SaturationRule::SAT_NONE_FINITE) ? quiet_nan_bits<uint32_t>() : uint32_t(F::INF_BITS);
        p.fast_ovf = (saturation_mode == SaturationMode::SAT_NONE)
                         ? reinterpret_cast<const MPTORCH_THREAD T &>(ovf_bits)
                         : p.fast_max_finite;
        if (!p.fast_rne)
        {
            p.fast_split_c = 1.0f;
            p.fast_magic = 1.0f;
            p.fast_min_normal = 0.0f;
            p.fast_max_finite = 0.0f;
            p.fast_clamp_hi = 0.0f;
            p.fast_ovf = 0.0f;
        }
    }
    return p;
}

template <class T>
CUDA_HOST_DEVICE_INLINE T ocp_preserve_sign(T y, T origin, bool preserve_neg_zero)
{
    if (!preserve_neg_zero)
        return y;
    using F = FloatTraits<T>;
    using word_t = typename F::word_t;
    const word_t yb = reinterpret_cast<const MPTORCH_THREAD word_t &>(y);
    const word_t xb = reinterpret_cast<const MPTORCH_THREAD word_t &>(origin);
    const word_t out = (yb & F::ABS_MASK) | (xb & F::SIGN_MASK);
    return reinterpret_cast<const MPTORCH_THREAD T &>(out);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_nearest_even(T x, bool preserve_neg_zero,
                                                const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_nearest_even(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_nearest_away(T x, bool preserve_neg_zero,
                                                const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_nearest_away(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_up(T x, bool preserve_neg_zero,
                                      const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_up(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_down(T x, bool preserve_neg_zero,
                                        const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_down(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_zero(T x, bool preserve_neg_zero,
                                        const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_zero(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_odd(T x, bool preserve_neg_zero,
                                       const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(cast_binaryK_odd(x, true, SubnormalsMode::SUBNORMALS, p),
                             x, preserve_neg_zero);
}

template <class T>
CUDA_HOST_DEVICE_INLINE T cast_ocp_stochastic(T x, typename FloatTraits<T>::word_t rand_val,
                                              int prng_bits, bool preserve_neg_zero,
                                              const MPTORCH_THREAD BinaryKParamsT<T> &p)
{
    return ocp_preserve_sign(
        cast_binaryK_stochastic(x, rand_val, prng_bits, true, SubnormalsMode::SUBNORMALS, p),
        x, preserve_neg_zero);
}
