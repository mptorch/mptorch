#pragma once

// Vector loops for the elementwise fixed-point RNE quantizer on float32
// tensors (cpu/fixedpoint_kernel.cpp, cpu/scaled_quant_kernel.cpp,
// cpu/pointwise_fixedpoint.cpp). Uses the magic-add RNE cast
// (common/fixedpoint_gemm.h's FixedPointFast) when its gate admits the
// format, preserving NaN payloads so every output word matches
// cast_fixedpoint_nearest_even bit-for-bit.

#include "../common/fixedpoint_gemm.h"
#include <cstdint>

namespace mptorch_cpu
{
  // o[i] = the RNE fixed-point cast of a[i] for i < n. `o` may be `a` itself
  // (the in-place op); the two overlap in no other way.
  using FixedPointVectorFn = void (*)(const float *a, float *o, int64_t n,
                                      const mptorch::gemm::FixedPointFast &f);

  struct FixedPointVectorQuants
  {
    FixedPointVectorFn rne = nullptr;
    const char *isa = "none";
  };

  // AVX-512, or AVX2 with FMA, on x86-64, by what the CPU reports, and NEON
  // on arm64; AVX2 at most under MPTORCH_CPU_SIMD=avx2, and none under
  // MPTORCH_CPU_SIMD=0 (read once, when the extension loads).
  extern const FixedPointVectorQuants fixedpoint_vector_quants;
} // namespace mptorch_cpu
