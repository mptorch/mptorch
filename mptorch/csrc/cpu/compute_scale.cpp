// CPU kernel for mptorch::_compute_scale (common/compute_scale.h).

#include "../common/compute_scale.h"
#include "../common/compute_scale_host.h"
#include "../common/dispatch.h"
#include "../quant_ops.h"
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>

using at::Tensor;

namespace
{

  template <typename in_t, typename out_t>
  void compute_scale_cpu_impl(const in_t *__restrict__ a, out_t *__restrict__ o, int64_t n,
                              double target_d, int64_t margin, double eps_d, bool pow2)
  {
    const out_t target = static_cast<out_t>(target_d);
    const out_t eps = static_cast<out_t>(eps_d);
    const bool has_margin = margin != 0;
    const out_t margin_denom = has_margin ? mptorch::margin_power_of_two<out_t>(margin) : out_t(1);
    at::parallel_for(0, n, at::internal::GRAIN_SIZE, [&](int64_t begin, int64_t end)
    {
      for (int64_t i = begin; i < end; ++i)
        o[i] = mptorch::compute_scale_elem<out_t>(static_cast<out_t>(a[i]), target, has_margin,
                                                  margin_denom, eps, pow2);
    });
  }

} // namespace

Tensor compute_scale_cpu(Tensor amax, double target, int64_t margin, double eps, bool pow2,
                         c10::ScalarType out_dtype)
{
  auto [a_c, out] = mptorch::compute_scale_tensors(amax, target, eps, out_dtype);
  const int64_t n = a_c.numel();
  if (n == 0)
    return out;
  MPTORCH_DISPATCH_QUANT_TYPES(a_c.scalar_type(), "compute_scale_cpu", [&]
  {
    if (out_dtype == at::kDouble)
      compute_scale_cpu_impl<scalar_t, double>(a_c.data_ptr<scalar_t>(), out.data_ptr<double>(), n,
                                               target, margin, eps, pow2);
    else
      compute_scale_cpu_impl<scalar_t, float>(a_c.data_ptr<scalar_t>(), out.data_ptr<float>(), n,
                                              target, margin, eps, pow2);
  });
  return out;
}
