#pragma once

// Elementwise scale computation for ScaledQuant: turns a tensor of slice
// maximum magnitudes (`amax`) into the scaling factor `s` used before/after
// quantization, in one pass. Matches ScaledQuant._scale bit for bit on every
// finite, subnormal, zero, infinite, and NaN input in binary32 and binary64.

#include "bit_helper.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mptorch
{

  // Largest power of two <= s for a positive finite IEEE binary float s.
  // For normals, clearing the mantissa bits yields 2^e <= s < 2^(e+1).
  // For subnormals, keeping only the highest set bit yields the exact power
  // of two without floating-point transcendentals.
  template <class T>
  CUDA_HOST_DEVICE_INLINE T floor_pow2_positive_finite(T s)
  {
    using F = FloatTraits<T>;
    using W = typename F::word_t;
    const W bits = reinterpret_cast<const W &>(s);
    W out;
    if ((bits & F::INF_BITS) != 0)
    {
      out = bits & ~F::MAN_MASK;
    }
    else if constexpr (sizeof(W) == 4)
    {
#if defined(__CUDA_ARCH__)
      const int lead = __clz(static_cast<unsigned int>(bits));
#else
      const int lead = __builtin_clz(static_cast<unsigned int>(bits));
#endif
      out = W(1) << (31 - lead);
    }
    else
    {
#if defined(__CUDA_ARCH__)
      const int lead = __clzll(static_cast<unsigned long long>(bits));
#else
      const int lead = __builtin_clzll(static_cast<unsigned long long>(bits));
#endif
      out = W(1) << (63 - lead);
    }
    return reinterpret_cast<const T &>(out);
  }

  // Host helper: computes 2^margin as a carrier value matching Python's
  // `float(2.0**margin)` narrowed to carrier T (overflowing to +inf or
  // underflowing to 0.0 when margin exceeds T's exponent range).
  template <class T>
  inline T margin_power_of_two(int64_t margin)
  {
    if (margin > 1024)
      return std::numeric_limits<T>::infinity();
    if (margin < -1075)
      return T(0);
    return static_cast<T>(std::ldexp(1.0, static_cast<int>(margin)));
  }

  template <class T>
  CUDA_HOST_DEVICE_INLINE T compute_scale_elem(T amax, T target, bool has_margin, T margin_denom,
                                               T eps, bool pow2)
  {
    // Matches PyTorch's `target / amax.clamp_min(eps)` bit for bit on both CPU
    // and CUDA: PyTorch implements `scalar / tensor` as `(1 / tensor) * scalar`.
    const T clamped = (amax < eps) ? eps : amax;
#if defined(__CUDA_ARCH__)
    T s;
    if constexpr (std::is_same_v<T, float>)
    {
      s = __fmul_rn(__fdiv_rn(1.0f, clamped), target);
      if (has_margin)
        s = __fdiv_rn(s, margin_denom);
    }
    else
    {
      s = __dmul_rn(__ddiv_rn(1.0, clamped), target);
      if (has_margin)
        s = __ddiv_rn(s, margin_denom);
    }
#else
    const T inv = T(1) / clamped;
    T s = inv * target;
    if (has_margin)
      s = s / margin_denom;
#endif
    const bool ok = std::isfinite(amax) && (amax > T(0)) && std::isfinite(s) && (s > T(0));
    if (!ok)
      return T(1);
    if (pow2)
      s = floor_pow2_positive_finite(s);
    return s;
  }

} // namespace mptorch
