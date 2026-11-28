// The CUDA entry points of the six counted conv ops (common/gemm_counted.h,
// common/fixedpoint_counted.h): the single-format float and fixed-point conv
// ops, counting their casts' numeric events. Each packs its twin's arguments
// and hands them to run_custom_conv_counted (common/gemm_counted_host.h) or
// run_custom_conv_fixedpoint_counted (common/fixedpoint_counted_host.h), which
// return the pass's result and the counts.

#include "../common/fixedpoint_counted_host.h"
#include "../common/gemm_counted_host.h"
#include "../quant_ops.h"
#include "gemm_backend.h"

using at::Tensor;
using namespace mptorch::gemm;

namespace
{
  using Backend = mptorch::gemm_cuda::CudaBackend;
}

std::tuple<Tensor, Tensor> binaryK_conv_counted_cuda(Tensor a, Tensor b, int64_t conv_pass,
                         c10::IntArrayRef out_size, c10::IntArrayRef stride,
                         c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                         int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                         bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias,
                         bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
                         int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                         int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                         int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size,
                         bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                         bool outer_is_signed, int64_t outer_saturation_mode,
                         int64_t outer_subnormals_mode, int64_t outer_prng_bits)
{
  return run_custom_conv_counted<Backend>(
      "custom_conv_binaryK_counted",
      pack_binaryK_split(mul_K, mul_P, mul_bias, mul_is_signed, accumulate_quant, acc_K, acc_P,
                         acc_bias, acc_is_signed, mul_saturation_mode, mul_subnormals_mode,
                         acc_saturation_mode, acc_subnormals_mode, mul_prng_bits, acc_prng_bits),
      pack_binaryK_outer(block_size, outer_quant, outer_K, outer_P, outer_bias, outer_is_signed,
                         outer_saturation_mode, outer_subnormals_mode, outer_prng_bits),
      a, b, conv_pass, out_size, stride, padding, dilation, groups,
      accumulate_algorithm, round_mode);
}

std::tuple<Tensor, Tensor> binaryK_conv_fma_counted_cuda(Tensor a, Tensor b, int64_t conv_pass,
                             c10::IntArrayRef out_size, c10::IntArrayRef stride,
                             c10::IntArrayRef padding, c10::IntArrayRef dilation,
                             int64_t groups, bool fma_quant, int64_t fma_K, int64_t fma_P,
                             int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm,
                             int64_t round_mode, int64_t fma_saturation_mode,
                             int64_t fma_subnormals_mode, int64_t fma_prng_bits,
                             int64_t block_size, bool outer_quant, int64_t outer_K,
                             int64_t outer_P, int64_t outer_bias, bool outer_is_signed,
                             int64_t outer_saturation_mode, int64_t outer_subnormals_mode,
                             int64_t outer_prng_bits)
{
  return run_custom_conv_counted<Backend>(
      "custom_conv_binaryK_fma_counted",
      pack_binaryK_fused(fma_quant, fma_K, fma_P, fma_bias, fma_is_signed, fma_saturation_mode,
                         fma_subnormals_mode, fma_prng_bits),
      pack_binaryK_outer(block_size, outer_quant, outer_K, outer_P, outer_bias, outer_is_signed,
                         outer_saturation_mode, outer_subnormals_mode, outer_prng_bits),
      a, b, conv_pass, out_size, stride, padding, dilation, groups,
      accumulate_algorithm, round_mode);
}

std::tuple<Tensor, Tensor> superfp_conv_counted_cuda(Tensor a, Tensor b, int64_t conv_pass,
                         c10::IntArrayRef out_size, c10::IntArrayRef stride,
                         c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                         int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades,
                         int64_t mul_bias, bool mul_is_signed, bool accumulate_quant,
                         int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades,
                         int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm,
                         int64_t round_mode, int64_t mul_saturation_mode,
                         int64_t acc_saturation_mode, int64_t mul_prng_bits,
                         int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
                         int64_t outer_man_bits, int64_t outer_exp_bits,
                         int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed,
                         int64_t outer_saturation_mode, int64_t outer_prng_bits)
{
  return run_custom_conv_counted<Backend>(
      "custom_conv_superfp_counted",
      pack_superfp_split(mul_man_bits, mul_exp_bits, mul_normal_binades, mul_bias, mul_is_signed,
                         accumulate_quant, acc_man_bits, acc_exp_bits, acc_normal_binades,
                         acc_bias, acc_is_signed, mul_saturation_mode, acc_saturation_mode,
                         mul_prng_bits, acc_prng_bits),
      pack_superfp_outer(block_size, outer_quant, outer_man_bits, outer_exp_bits,
                         outer_normal_binades, outer_bias, outer_is_signed, outer_saturation_mode,
                         outer_prng_bits),
      a, b, conv_pass, out_size, stride, padding, dilation, groups,
      accumulate_algorithm, round_mode);
}

std::tuple<Tensor, Tensor> superfp_conv_fma_counted_cuda(Tensor a, Tensor b, int64_t conv_pass,
                             c10::IntArrayRef out_size, c10::IntArrayRef stride,
                             c10::IntArrayRef padding, c10::IntArrayRef dilation,
                             int64_t groups, bool fma_quant, int64_t fma_man_bits,
                             int64_t fma_exp_bits, int64_t fma_normal_binades, int64_t fma_bias,
                             bool fma_is_signed, int64_t accumulate_algorithm,
                             int64_t round_mode, int64_t fma_saturation_mode,
                             int64_t fma_prng_bits, int64_t block_size, bool outer_quant,
                             int64_t outer_man_bits, int64_t outer_exp_bits,
                             int64_t outer_normal_binades, int64_t outer_bias,
                             bool outer_is_signed, int64_t outer_saturation_mode,
                             int64_t outer_prng_bits)
{
  return run_custom_conv_counted<Backend>(
      "custom_conv_superfp_fma_counted",
      pack_superfp_fused(fma_quant, fma_man_bits, fma_exp_bits, fma_normal_binades, fma_bias,
                         fma_is_signed, fma_saturation_mode, fma_prng_bits),
      pack_superfp_outer(block_size, outer_quant, outer_man_bits, outer_exp_bits,
                         outer_normal_binades, outer_bias, outer_is_signed, outer_saturation_mode,
                         outer_prng_bits),
      a, b, conv_pass, out_size, stride, padding, dilation, groups,
      accumulate_algorithm, round_mode);
}

// The split mac's pass: p = Q_M(RN_c(a * b)), s = Q_A(s + p), over the
// gathered operands. `integer` runs the integer accumulator where the
// carrier path would give the same bits, a hook for the tests.
std::tuple<Tensor, Tensor> fixedpoint_conv_counted_cuda(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                            c10::IntArrayRef stride, c10::IntArrayRef padding,
                            c10::IntArrayRef dilation, int64_t groups, int64_t mul_wl,
                            int64_t mul_fl, bool mul_is_signed, bool mul_symmetric, int64_t acc_wl,
                            int64_t acc_fl, bool acc_is_signed, bool acc_symmetric,
                            int64_t round_mode, int64_t mul_prng_bits, int64_t acc_prng_bits,
                            bool wrap, bool integer)
{
  return run_custom_conv_fixedpoint_counted<Backend>(
      "custom_conv_fixedpoint_counted",
      pack_fixedpoint_split(mul_wl, mul_fl, mul_is_signed, mul_symmetric, acc_wl, acc_fl,
                            acc_is_signed, acc_symmetric, mul_prng_bits, acc_prng_bits, wrap,
                            integer),
      a, b, conv_pass, out_size, stride, padding, dilation, groups, round_mode);
}

// The fused mac's pass: s = Q_F(RN_c(a * b) + s), one rounding a step.
std::tuple<Tensor, Tensor> fixedpoint_conv_fma_counted_cuda(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                                c10::IntArrayRef stride, c10::IntArrayRef padding,
                                c10::IntArrayRef dilation, int64_t groups, int64_t fma_wl,
                                int64_t fma_fl, bool fma_is_signed, bool fma_symmetric,
                                int64_t round_mode, int64_t fma_prng_bits, bool wrap)
{
  return run_custom_conv_fixedpoint_counted<Backend>(
      "custom_conv_fixedpoint_fma_counted",
      pack_fixedpoint_fused(fma_wl, fma_fl, fma_is_signed, fma_symmetric, fma_prng_bits, wrap), a,
      b, conv_pass, out_size, stride, padding, dilation, groups, round_mode);
}
