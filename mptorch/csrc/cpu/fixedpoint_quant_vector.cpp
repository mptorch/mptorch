// The vector loops of the elementwise fixed-point RNE quantizer
// (cpu/fixedpoint_quant_vector.h).
//
// Each lane runs the magic-add RNE cast (common/fixedpoint_gemm.h's
// FixedPointFast) and preserves exact NaN bit patterns, matching
// cast_fixedpoint_nearest_even word-for-word across every binary32 input.
// Uses no-trapping-math (as cpu/binaryK_quant_vector.cpp does) and per-ISA
// target attributes on x86-64, NEON on arm64.

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

#include "fixedpoint_quant_vector.h"

#include <cstdlib>
#include <cstring>

namespace mptorch_cpu
{
  namespace
  {
#if defined(MPTORCH_FAST_CAST)
    // No __restrict__: the in-place op passes a == o, which the loop allows.
    [[gnu::always_inline]] inline void body_rne(const float *a, float *o, int64_t n,
                                                const mptorch::gemm::FixedPointFast &fast)
    {
      using F = FloatTraits<float>;
      const float magic = fast.magic;
      const float lo = fast.lo;
      const float hi = fast.hi;
#pragma omp simd
      for (int64_t i = 0; i < n; ++i)
      {
        const float x = a[i];
        float q = F::rn_sub(F::rn_add(x, magic), magic);
        if (q > hi)
          q = hi;
        if (q < lo)
          q = lo;
        o[i] = (x == x) ? q : x;
      }
    }

#define MPTORCH_FP_VECTOR_QUANT(SUFFIX, TARGET)                                                    \
  TARGET void rne_##SUFFIX(const float *a, float *o, int64_t n,                                    \
                           const mptorch::gemm::FixedPointFast &f)                                 \
  {                                                                                                \
    body_rne(a, o, n, f);                                                                          \
  }                                                                                                \
  FixedPointVectorQuants table_##SUFFIX()                                                          \
  {                                                                                                \
    FixedPointVectorQuants t;                                                                      \
    t.rne = rne_##SUFFIX;                                                                          \
    t.isa = #SUFFIX;                                                                               \
    return t;                                                                                      \
  }

#if defined(__x86_64__)
    MPTORCH_FP_VECTOR_QUANT(avx512,
                            __attribute__((target("avx512f,avx512vl,avx512dq,avx512bw,fma"))))
    MPTORCH_FP_VECTOR_QUANT(avx2, __attribute__((target("avx2,fma"))))
#elif defined(__aarch64__)
    MPTORCH_FP_VECTOR_QUANT(neon, )
#endif
#undef MPTORCH_FP_VECTOR_QUANT
#endif

    FixedPointVectorQuants choose_fixedpoint_vector_quants()
    {
#if !defined(MPTORCH_FAST_CAST)
      return FixedPointVectorQuants{};
#else
      const char *env = std::getenv("MPTORCH_CPU_SIMD");
      if (env && std::strcmp(env, "0") == 0)
        return FixedPointVectorQuants{};
#if defined(__x86_64__)
      const bool avx2_only = env && std::strcmp(env, "avx2") == 0;
      __builtin_cpu_init();
      if (!avx2_only && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
          __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw"))
        return table_avx512();
      if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return table_avx2();
      return FixedPointVectorQuants{};
#elif defined(__aarch64__)
      return table_neon();
#else
      return FixedPointVectorQuants{};
#endif
#endif
    }
  } // namespace

  const FixedPointVectorQuants fixedpoint_vector_quants = choose_fixedpoint_vector_quants();
} // namespace mptorch_cpu
