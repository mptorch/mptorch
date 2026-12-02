#pragma once

// Shared host validation and output allocation for mptorch::_compute_scale,
// used by the CPU, CUDA, and Meta kernels so error checks and messages match.

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <cmath>
#include <utility>

namespace mptorch
{

  inline void check_compute_scale_args(const at::Tensor &amax, double target, double eps,
                                       c10::ScalarType out_dtype)
  {
    const auto st = amax.scalar_type();
    TORCH_CHECK(st == at::kFloat || st == at::kDouble || st == at::kHalf || st == at::kBFloat16,
                "_compute_scale: amax must be float32, float64, float16 or bfloat16, got ", st);
    TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kDouble,
                "_compute_scale: out_dtype must be float32 or float64, got ", out_dtype);
    TORCH_CHECK(std::isfinite(target) && target > 0.0,
                "_compute_scale: target must be a positive finite value, got ", target);
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0,
                "_compute_scale: eps must be a positive finite value, got ", eps);
  }

  inline std::pair<at::Tensor, at::Tensor> compute_scale_tensors(const at::Tensor &amax,
                                                                 double target, double eps,
                                                                 c10::ScalarType out_dtype)
  {
    check_compute_scale_args(amax, target, eps, out_dtype);
    at::Tensor a_c = amax.contiguous();
    at::Tensor out = at::empty(a_c.sizes(), a_c.options().dtype(out_dtype));
    return {a_c, out};
  }

} // namespace mptorch
