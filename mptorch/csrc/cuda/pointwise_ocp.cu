// ocp_pointwise and ocp_pwl on the device (cuda/pointwise_kernel.cuh holds the
// kernels): the step, then ocp_quant's cast of the format.

#include "pointwise_kernel.cuh"

namespace mptorch::pointwise_cuda
{
  void launch_ocp(const Launch &l, const OcpFormat &f)
  {
    dispatch(l, [&](auto tag, auto mode)
             {
      using scalar_t = decltype(tag);
      constexpr RoundMode RM = decltype(mode)::value;
      run<scalar_t, RM>(l, mptorch::pointwise::make_ocp_round<carrier_t<scalar_t>, RM>(
                               f.man_bits, f.exp_bits, f.bias, f.reserved_codes, f.spec,
                               f.saturation, f.domain, f.preserve_neg_zero)); });
  }
} // namespace mptorch::pointwise_cuda
