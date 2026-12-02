// Host-side CUDA entry point for mptorch::_compute_scale.

#include "../common/compute_scale_host.h"
#include "../quant_ops.h"
#include "compute_scale_kernel.h"
#include <ATen/cuda/CUDAContext.h>

using at::Tensor;

Tensor compute_scale_cuda(Tensor amax, double target, int64_t margin, double eps, bool pow2,
                          c10::ScalarType out_dtype)
{
  auto [a_c, out] = mptorch::compute_scale_tensors(amax, target, eps, out_dtype);
  const int64_t n = a_c.numel();
  if (n == 0)
    return out;
  const auto st = a_c.scalar_type();
  const mptorch::GemmDtype in_dt = st == at::kDouble    ? mptorch::GemmDtype::Double
                                   : st == at::kHalf    ? mptorch::GemmDtype::Half
                                   : st == at::kBFloat16 ? mptorch::GemmDtype::BFloat16
                                                         : mptorch::GemmDtype::Float;
  mptorch::scale_cuda::launch(a_c.data_ptr(), out.data_ptr(), n, in_dt, out_dtype == at::kDouble,
                              target, margin, eps, pow2, at::cuda::getCurrentCUDAStream());
  return out;
}
