#pragma once

// Raw-pointer launch interface between cuda/quant_entry.cpp (which handles
// at::Tensor, format/alignment checks, streams, and CUDA RNG state) and the
// six elementwise and scaled quantizer .cu units. Keeping ATen Tensor headers
// out of those .cu files avoids nvcc parsing ATen's host templates per unit.

#include "../common/gemm_dtype.h"
#include "../common/modes.h"
#include <ATen/cuda/PhiloxCudaState.h>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace mptorch::quant_cuda
{

  // The scaled kernels' view of a scale layout (computed in quant_entry.cpp).
  struct ScaleShape
  {
    int64_t cols;
    uint32_t cols32;
    uint32_t block;
    int64_t per_row;
  };

  void launch_binaryK(const void *a, void *o, int64_t size, mptorch::GemmDtype dt, int K, int P,
                      int bias, int prng_bits, bool is_signed, RoundMode round_mode,
                      SaturationMode saturation_mode, Domain domain,
                      SubnormalsMode subnormals_mode, cudaStream_t stream,
                      at::PhiloxCudaState rng_args);

  void launch_binaryK_scaled(const void *a, void *o, int64_t size, mptorch::GemmDtype dt,
                             const void *s, ScaleShape l, bool single, int K, int P, int bias,
                             int prng_bits, bool is_signed, RoundMode round_mode,
                             SaturationMode saturation_mode, Domain domain,
                             SubnormalsMode subnormals_mode, cudaStream_t stream,
                             at::PhiloxCudaState rng_args);

  void launch_superfp(const void *a, void *o, int64_t size, mptorch::GemmDtype dt, int man_bits,
                      int exp_bits, int normal_binades, int bias, int prng_bits, bool is_signed,
                      RoundMode round_mode, SaturationMode saturation_mode, Domain domain,
                      cudaStream_t stream, at::PhiloxCudaState rng_args);

  void launch_superfp_scaled(const void *a, void *o, int64_t size, mptorch::GemmDtype dt,
                             const void *s, ScaleShape l, bool single, int man_bits, int exp_bits,
                             int normal_binades, int bias, int prng_bits, bool is_signed,
                             RoundMode round_mode, SaturationMode saturation_mode, Domain domain,
                             cudaStream_t stream, at::PhiloxCudaState rng_args);

  void launch_fixedpoint(const void *a, void *o, int64_t size, mptorch::GemmDtype dt, int wl,
                         int fl, int prng_bits, bool is_signed, bool symmetric,
                         RoundMode round_mode, cudaStream_t stream, at::PhiloxCudaState rng_args);

  void launch_fixedpoint_scaled(const void *a, void *o, int64_t size, mptorch::GemmDtype dt,
                                const void *s, ScaleShape l, bool single, int wl, int fl,
                                int prng_bits, bool is_signed, bool symmetric, RoundMode round_mode,
                                cudaStream_t stream, at::PhiloxCudaState rng_args);

} // namespace mptorch::quant_cuda
