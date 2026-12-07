// Host-side CUDA entry points for the six elementwise and scaled quantizer
// kernel units (binaryK, superfp, fixedpoint, and their *_scaled twins).
// Handling at::Tensor, format/alignment checks, streams, and CUDA RNG state
// here keeps ATen's Tensor headers out of the six .cu files.

#include "../common/dispatch.h"
#include "../common/scaled_quant_host.h"
#include "../common/stochastic_host.h"
#include "../quant_ops.h"
#include "quant_kernel.h"
#include "vector_load.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/ops/empty_like.h>
#include <c10/util/Exception.h>
#include <limits>
#include <mutex>

using at::Tensor;

namespace
{

  at::PhiloxCudaState quant_rng_engine_inputs()
  {
    auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
        c10::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
    std::lock_guard<std::mutex> lock(gen->mutex_);
    return gen->philox_cuda_state(1);
  }

  mptorch::GemmDtype quant_dtype_of(at::ScalarType st, const char *op_name)
  {
    switch (st)
    {
    case at::ScalarType::Float:
      return mptorch::GemmDtype::Float;
    case at::ScalarType::Double:
      return mptorch::GemmDtype::Double;
    case at::ScalarType::Half:
      return mptorch::GemmDtype::Half;
    case at::ScalarType::BFloat16:
      return mptorch::GemmDtype::BFloat16;
    default:
      TORCH_CHECK_NOT_IMPLEMENTED(false, "\"", op_name, "\" not implemented for '", st, "'");
    }
  }

  mptorch::quant_cuda::ScaleShape scale_shape(const mptorch::ScaleLayout &l, int64_t size,
                                              bool &single, const char *op)
  {
    single = l.cols == size && l.per_row == 1;
    TORCH_CHECK(single || l.cols <= std::numeric_limits<int32_t>::max(), op,
                ": a row of the tensor has ", l.cols, " elements, and the CUDA kernel takes rows "
                "of at most 2^31 - 1 elements when the row has several scales or the tensor "
                "several rows");
    return mptorch::quant_cuda::ScaleShape{l.cols, static_cast<uint32_t>(single ? 1 : l.cols),
                                           static_cast<uint32_t>(single ? 1 : l.block), l.per_row};
  }

  void binaryK_quantize_into(const Tensor &a, Tensor &o, int64_t K, int64_t P, int64_t bias,
                             int64_t prng_bits, bool is_signed, int64_t round_mode,
                             int64_t saturation_mode, int64_t subnormals_mode)
  {
    {
      int variant;
      round_mode = mptorch::sr_canonical(round_mode, variant);
      if (variant >= 0)
        prng_bits = mptorch::sr_encode(prng_bits, variant, "binaryK_quant");
    }
    const int64_t size = a.numel();
    if (size == 0)
      return;
    const mptorch::GemmDtype dt = quant_dtype_of(a.scalar_type(), "binaryK_quantize_cuda");
    const RoundMode rm = static_cast<RoundMode>(round_mode);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const at::PhiloxCudaState rng_args =
        rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
    mptorch::quant_cuda::launch_binaryK(
        a.data_ptr(), o.data_ptr(), size, dt, static_cast<int>(K), static_cast<int>(P),
        static_cast<int>(bias), static_cast<int>(prng_bits), is_signed, rm,
        saturation_of(static_cast<int>(saturation_mode)),
        domain_of(static_cast<int>(saturation_mode)),
        static_cast<SubnormalsMode>(subnormals_mode), stream, rng_args);
  }

  void superfp_quantize_into(const Tensor &a, Tensor &o, int64_t man_bits, int64_t exp_bits,
                             int64_t normal_binades, int64_t bias, int64_t prng_bits,
                             bool is_signed, int64_t round_mode, int64_t saturation_mode)
  {
    {
      int variant;
      round_mode = mptorch::sr_canonical(round_mode, variant);
      if (variant >= 0)
        prng_bits = mptorch::sr_encode(prng_bits, variant, "superfp_quant");
    }
    const int64_t size = a.numel();
    if (size == 0)
      return;
    const mptorch::GemmDtype dt = quant_dtype_of(a.scalar_type(), "superfp_quantize_cuda");
    const RoundMode rm = static_cast<RoundMode>(round_mode);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const at::PhiloxCudaState rng_args =
        rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
    mptorch::quant_cuda::launch_superfp(
        a.data_ptr(), o.data_ptr(), size, dt, static_cast<int>(man_bits),
        static_cast<int>(exp_bits), static_cast<int>(normal_binades), static_cast<int>(bias),
        static_cast<int>(prng_bits), is_signed, rm,
        saturation_of(static_cast<int>(saturation_mode)),
        domain_of(static_cast<int>(saturation_mode)), stream, rng_args);
  }

  void fixedpoint_quantize_into(const Tensor &a, Tensor &o, int64_t wl, int64_t fl,
                                int64_t prng_bits, bool is_signed, bool symmetric,
                                int64_t round_mode)
  {
    {
      int variant;
      round_mode = mptorch::sr_canonical(round_mode, variant);
      if (variant >= 0)
        prng_bits = mptorch::sr_encode(prng_bits, variant, "fixedpoint_quant");
    }
    const int64_t size = a.numel();
    if (size == 0)
      return;
    const mptorch::GemmDtype dt = quant_dtype_of(a.scalar_type(), "fixedpoint_quantize_cuda");
    const RoundMode rm = static_cast<RoundMode>(round_mode);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const at::PhiloxCudaState rng_args =
        rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
    mptorch::quant_cuda::launch_fixedpoint(
        a.data_ptr(), o.data_ptr(), size, dt, static_cast<int>(wl), static_cast<int>(fl),
        static_cast<int>(prng_bits), is_signed, symmetric, rm, stream, rng_args);
  }

  void ocp_quantize_into(const Tensor &a, Tensor &o, int64_t man_bits, int64_t exp_bits,
                         int64_t bias, int64_t reserved_codes, int64_t prng_bits,
                         int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
  {
    {
      int variant;
      round_mode = mptorch::sr_canonical(round_mode, variant);
      if (variant >= 0)
        prng_bits = mptorch::sr_encode(prng_bits, variant, "ocp_quant");
    }
    const int64_t size = a.numel();
    if (size == 0)
      return;
    const mptorch::GemmDtype dt = quant_dtype_of(a.scalar_type(), "ocp_quantize_cuda");
    const RoundMode rm = static_cast<RoundMode>(round_mode);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const at::PhiloxCudaState rng_args =
        rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
    mptorch::quant_cuda::launch_ocp(
        a.data_ptr(), o.data_ptr(), size, dt, static_cast<int>(man_bits),
        static_cast<int>(exp_bits), static_cast<int>(bias), static_cast<int>(reserved_codes),
        static_cast<int>(prng_bits), rm, saturation_of(static_cast<int>(saturation_mode)),
        domain_of(static_cast<int>(saturation_mode)), preserve_neg_zero, stream, rng_args);
  }

} // namespace

Tensor binaryK_quantize_cuda(
    Tensor a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed,
    int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode)
{
  mptorch::check_quantizer_format(
      mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode,
      "binaryK_quant");
  auto a_c = mptorch::vector_loadable(a);
  auto o = at::empty_like(a_c);
  binaryK_quantize_into(a_c, o, K, P, bias, prng_bits, is_signed, round_mode, saturation_mode,
                        subnormals_mode);
  return o;
}

void binaryK_quantize_cuda_(
    Tensor &a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed,
    int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode)
{
  mptorch::check_vector_loadable_in_place(a, "binaryK_quant_", "binaryK_quant");
  mptorch::check_quantizer_format(
      mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode,
      "binaryK_quant");
  binaryK_quantize_into(a, a, K, P, bias, prng_bits, is_signed, round_mode, saturation_mode,
                        subnormals_mode);
}

Tensor binaryK_quantize_scaled_cuda(
    Tensor a, Tensor scale, int64_t block_size, int64_t K, int64_t P, int64_t bias,
    int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode,
    int64_t subnormals_mode)
{
  const char *op = "binaryK_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = mptorch::vector_loadable(a);
  auto s_c = scale.contiguous();
  auto o = at::empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  bool single = false;
  const mptorch::quant_cuda::ScaleShape shape = scale_shape(l, size, single, op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_binaryK_scaled(
      a_c.data_ptr(), o.data_ptr(), size, dt, s_c.data_ptr(), shape, single, static_cast<int>(K),
      static_cast<int>(P), static_cast<int>(bias), static_cast<int>(prng_bits), is_signed, rm,
      saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), static_cast<SubnormalsMode>(subnormals_mode),
      stream, rng_args);
  return o;
}

Tensor superfp_quantize_cuda(
    Tensor a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias,
    int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
  mptorch::check_quantizer_format(
      mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode,
      "superfp_quant");
  auto a_c = mptorch::vector_loadable(a);
  auto o = at::empty_like(a_c);
  superfp_quantize_into(a_c, o, man_bits, exp_bits, normal_binades, bias, prng_bits, is_signed,
                        round_mode, saturation_mode);
  return o;
}

void superfp_quantize_cuda_(
    Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias,
    int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
  mptorch::check_vector_loadable_in_place(a, "superfp_quant_", "superfp_quant");
  mptorch::check_quantizer_format(
      mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode,
      "superfp_quant");
  superfp_quantize_into(a, a, man_bits, exp_bits, normal_binades, bias, prng_bits, is_signed,
                        round_mode, saturation_mode);
}

Tensor superfp_quantize_scaled_cuda(
    Tensor a, Tensor scale, int64_t block_size, int64_t man_bits, int64_t exp_bits,
    int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
    int64_t saturation_mode)
{
  const char *op = "superfp_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = mptorch::vector_loadable(a);
  auto s_c = scale.contiguous();
  auto o = at::empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  bool single = false;
  const mptorch::quant_cuda::ScaleShape shape = scale_shape(l, size, single, op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_superfp_scaled(
      a_c.data_ptr(), o.data_ptr(), size, dt, s_c.data_ptr(), shape, single,
      static_cast<int>(man_bits), static_cast<int>(exp_bits), static_cast<int>(normal_binades),
      static_cast<int>(bias), static_cast<int>(prng_bits), is_signed, rm,
      saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), stream, rng_args);
  return o;
}

Tensor fixedpoint_quantize_cuda(
    Tensor a, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric,
    int64_t round_mode)
{
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, "fixedpoint_quant");
  auto a_c = mptorch::vector_loadable(a);
  auto o = at::empty_like(a_c);
  fixedpoint_quantize_into(a_c, o, wl, fl, prng_bits, is_signed, symmetric, round_mode);
  return o;
}

void fixedpoint_quantize_cuda_(
    Tensor &a, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric,
    int64_t round_mode)
{
  mptorch::check_vector_loadable_in_place(a, "fixedpoint_quant_", "fixedpoint_quant");
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, "fixedpoint_quant");
  fixedpoint_quantize_into(a, a, wl, fl, prng_bits, is_signed, symmetric, round_mode);
}

Tensor fixedpoint_quantize_scaled_cuda(
    Tensor a, Tensor scale, int64_t block_size, int64_t wl, int64_t fl, int64_t prng_bits,
    bool is_signed, bool symmetric, int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled";
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = mptorch::vector_loadable(a);
  auto s_c = scale.contiguous();
  auto o = at::empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  bool single = false;
  const mptorch::quant_cuda::ScaleShape shape = scale_shape(l, size, single, op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_fixedpoint_scaled(
      a_c.data_ptr(), o.data_ptr(), size, dt, s_c.data_ptr(), shape, single, static_cast<int>(wl),
      static_cast<int>(fl), static_cast<int>(prng_bits), is_signed, symmetric, rm, stream,
      rng_args);
  return o;
}

Tensor ocp_quantize_cuda(
    Tensor a, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes,
    int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
{
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "ocp_quant");
  auto a_c = mptorch::vector_loadable(a);
  auto o = at::empty_like(a_c);
  ocp_quantize_into(a_c, o, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                    saturation_mode, preserve_neg_zero);
  return o;
}

void ocp_quantize_cuda_(
    Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes,
    int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
{
  mptorch::check_vector_loadable_in_place(a, "ocp_quant_", "ocp_quant");
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "ocp_quant");
  ocp_quantize_into(a, a, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                    saturation_mode, preserve_neg_zero);
}

Tensor ocp_quantize_scaled_cuda(
    Tensor a, Tensor scale, int64_t block_size, int64_t man_bits, int64_t exp_bits, int64_t bias,
    int64_t reserved_codes, int64_t prng_bits, int64_t round_mode, int64_t saturation_mode,
    bool preserve_neg_zero)
{
  const char *op = "ocp_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = mptorch::vector_loadable(a);
  auto s_c = scale.contiguous();
  auto o = at::empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  bool single = false;
  const mptorch::quant_cuda::ScaleShape shape = scale_shape(l, size, single, op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_ocp_scaled(
      a_c.data_ptr(), o.data_ptr(), size, dt, s_c.data_ptr(), shape, single,
      static_cast<int>(man_bits), static_cast<int>(exp_bits), static_cast<int>(bias),
      static_cast<int>(reserved_codes), static_cast<int>(prng_bits), rm,
      saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), preserve_neg_zero, stream, rng_args);
  return o;
}

namespace
{
  inline bool can_use_cuda_1pass(int64_t cols, int64_t block_size, bool is_double)
  {
    if (block_size == 0)
      return cols >= 1 && cols <= (is_double ? 16384 : 65536);
    return block_size >= 1 && block_size <= 256;
  }
} // namespace

Tensor binaryK_quantize_scaled_1pass_cuda(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t K,
    int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
    int64_t saturation_mode, int64_t subnormals_mode)
{
  const char *op = "binaryK_quant_scaled_1pass";
  mptorch::check_quantizer_format(
      mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  auto o = at::empty_like(a_c);
  if (a_c.numel() == 0)
    return o;
  const int64_t rows = a_c.size(0);
  const int64_t cols = a_c.size(1);
  if (!can_use_cuda_1pass(cols, block_size, a_c.scalar_type() == at::kDouble))
  {
    auto s = mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2,
                                           compute_scale_cuda);
    return binaryK_quantize_scaled_cuda(a_c, s, block_size, K, P, bias, prng_bits, is_signed,
                                        round_mode, saturation_mode, subnormals_mode);
  }
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_binaryK_scaled_1pass(
      a_c.data_ptr(), o.data_ptr(), rows, cols, block_size, dt, target, margin, eps, pow2,
      static_cast<int>(K), static_cast<int>(P), static_cast<int>(bias), static_cast<int>(prng_bits),
      is_signed, rm, saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), static_cast<SubnormalsMode>(subnormals_mode),
      stream, rng_args);
  return o;
}

Tensor superfp_quantize_scaled_1pass_cuda(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2,
    int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits,
    bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
  const char *op = "superfp_quant_scaled_1pass";
  mptorch::check_quantizer_format(
      mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  auto o = at::empty_like(a_c);
  if (a_c.numel() == 0)
    return o;
  const int64_t rows = a_c.size(0);
  const int64_t cols = a_c.size(1);
  if (!can_use_cuda_1pass(cols, block_size, a_c.scalar_type() == at::kDouble))
  {
    auto s = mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2,
                                           compute_scale_cuda);
    return superfp_quantize_scaled_cuda(a_c, s, block_size, man_bits, exp_bits, normal_binades,
                                        bias, prng_bits, is_signed, round_mode, saturation_mode);
  }
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_superfp_scaled_1pass(
      a_c.data_ptr(), o.data_ptr(), rows, cols, block_size, dt, target, margin, eps, pow2,
      static_cast<int>(man_bits), static_cast<int>(exp_bits), static_cast<int>(normal_binades),
      static_cast<int>(bias), static_cast<int>(prng_bits), is_signed, rm,
      saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), stream, rng_args);
  return o;
}

Tensor fixedpoint_quantize_scaled_1pass_cuda(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t wl,
    int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled_1pass";
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  auto o = at::empty_like(a_c);
  if (a_c.numel() == 0)
    return o;
  const int64_t rows = a_c.size(0);
  const int64_t cols = a_c.size(1);
  if (!can_use_cuda_1pass(cols, block_size, a_c.scalar_type() == at::kDouble))
  {
    auto s = mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2,
                                           compute_scale_cuda);
    return fixedpoint_quantize_scaled_cuda(a_c, s, block_size, wl, fl, prng_bits, is_signed,
                                           symmetric, round_mode);
  }
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_fixedpoint_scaled_1pass(
      a_c.data_ptr(), o.data_ptr(), rows, cols, block_size, dt, target, margin, eps, pow2,
      static_cast<int>(wl), static_cast<int>(fl), static_cast<int>(prng_bits), is_signed, symmetric,
      rm, stream, rng_args);
  return o;
}

Tensor ocp_quantize_scaled_1pass_cuda(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2,
    int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits,
    int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
{
  const char *op = "ocp_quant_scaled_1pass";
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  auto o = at::empty_like(a_c);
  if (a_c.numel() == 0)
    return o;
  const int64_t rows = a_c.size(0);
  const int64_t cols = a_c.size(1);
  if (!can_use_cuda_1pass(cols, block_size, a_c.scalar_type() == at::kDouble))
  {
    auto s = mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2,
                                           compute_scale_cuda);
    return ocp_quantize_scaled_cuda(a_c, s, block_size, man_bits, exp_bits, bias, reserved_codes,
                                    prng_bits, round_mode, saturation_mode, preserve_neg_zero);
  }
  int variant;
  round_mode = mptorch::sr_canonical(round_mode, variant);
  if (variant >= 0)
    prng_bits = mptorch::sr_encode(prng_bits, variant, op);
  const mptorch::GemmDtype dt = quant_dtype_of(a_c.scalar_type(), op);
  const RoundMode rm = static_cast<RoundMode>(round_mode);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::PhiloxCudaState rng_args =
      rm == RoundMode::SR ? quant_rng_engine_inputs() : at::PhiloxCudaState{};
  mptorch::quant_cuda::launch_ocp_scaled_1pass(
      a_c.data_ptr(), o.data_ptr(), rows, cols, block_size, dt, target, margin, eps, pow2,
      static_cast<int>(man_bits), static_cast<int>(exp_bits), static_cast<int>(bias),
      static_cast<int>(reserved_codes), static_cast<int>(prng_bits), rm,
      saturation_of(static_cast<int>(saturation_mode)),
      domain_of(static_cast<int>(saturation_mode)), preserve_neg_zero, stream, rng_args);
  return o;
}
