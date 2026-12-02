// CUDA kernel for mptorch::_compute_scale (common/compute_scale.h).
// Keeps ATen Tensor headers out of this .cu unit.

#include "../common/compute_scale.h"
#include "compute_scale_kernel.h"
#include <algorithm>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cuda_runtime.h>
#include <limits>

namespace
{

  template <typename in_t, typename out_t>
  __global__ void compute_scale_kernel(const in_t *__restrict__ a, out_t *__restrict__ o, int64_t n,
                                       out_t target, bool has_margin, out_t margin_denom, out_t eps,
                                       bool pow2)
  {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride)
      o[i] = mptorch::compute_scale_elem<out_t>(static_cast<out_t>(a[i]), target, has_margin,
                                                margin_denom, eps, pow2);
  }

  template <typename in_t, typename out_t>
  void launch_typed(const void *amax, void *out, int64_t n, double target_d, int64_t margin,
                    double eps_d, bool pow2, cudaStream_t stream)
  {
    constexpr int BLOCK = 256;
    constexpr int64_t MAX_GRID = 2147483647;
    const int grid = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((n + BLOCK - 1) / BLOCK, MAX_GRID)));
    const out_t target = static_cast<out_t>(target_d);
    const out_t eps = static_cast<out_t>(eps_d);
    const bool has_margin = margin != 0;
    const out_t margin_denom = has_margin ? mptorch::margin_power_of_two<out_t>(margin) : out_t(1);
    compute_scale_kernel<in_t, out_t><<<grid, BLOCK, 0, stream>>>(
        static_cast<const in_t *>(amax), static_cast<out_t *>(out), n, target, has_margin,
        margin_denom, eps, pow2);
  }

  template <typename out_t>
  void launch_for_out(const void *amax, void *out, int64_t n, mptorch::GemmDtype in_dt,
                      double target, int64_t margin, double eps, bool pow2, cudaStream_t stream)
  {
    switch (in_dt)
    {
    case mptorch::GemmDtype::Double:
      launch_typed<double, out_t>(amax, out, n, target, margin, eps, pow2, stream);
      break;
    case mptorch::GemmDtype::Half:
      launch_typed<c10::Half, out_t>(amax, out, n, target, margin, eps, pow2, stream);
      break;
    case mptorch::GemmDtype::BFloat16:
      launch_typed<c10::BFloat16, out_t>(amax, out, n, target, margin, eps, pow2, stream);
      break;
    default:
      launch_typed<float, out_t>(amax, out, n, target, margin, eps, pow2, stream);
      break;
    }
  }

} // namespace

namespace mptorch::scale_cuda
{

  void launch(const void *amax, void *out, int64_t n, mptorch::GemmDtype in_dt, bool out_f64,
              double target, int64_t margin, double eps, bool pow2, cudaStream_t stream)
  {
    if (out_f64)
      launch_for_out<double>(amax, out, n, in_dt, target, margin, eps, pow2, stream);
    else
      launch_for_out<float>(amax, out, n, in_dt, target, margin, eps, pow2, stream);
  }

} // namespace mptorch::scale_cuda
