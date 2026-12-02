#pragma once

// Raw-pointer CUDA launch interface for mptorch::_compute_scale.

#include "../common/gemm_dtype.h"
#include <cstdint>
#include <cuda_runtime_api.h>

namespace mptorch::scale_cuda
{

  void launch(const void *amax, void *out, int64_t n, mptorch::GemmDtype in_dt, bool out_f64,
              double target, int64_t margin, double eps, bool pow2, cudaStream_t stream);

} // namespace mptorch::scale_cuda
