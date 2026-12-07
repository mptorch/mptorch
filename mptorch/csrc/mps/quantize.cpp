// The MPS kernels behind mptorch::binaryK_quant, mptorch::superfp_quant and
// mptorch::fixedpoint_quant. Each returns a new tensor of the input's shape
// and dtype, with every element rounded by quantize.metal with the same
// cast, the same rounding mode and, under RoundMode::SR, the same random word
// as the CPU kernel gives it (cpu/binaryK_kernel.cpp, cpu/superfp_kernel.cpp,
// cpu/fixedpoint_kernel.cpp), so the result is the CPU's bit for bit.
//
// Each entry point does what its CPU twin does, in the same order: the input
// is made contiguous, the output allocated, the seed drawn under SR (even
// for an empty tensor, which the CPU also draws for, so that the generator's
// later draws stay in step), and only then is the dtype checked.
//
// The scaled quantizers, binaryK_quant_scaled and its two siblings, run
// scaled_quant.metal over the tail the elementwise quantizers write, and
// return the CPU kernel's bits (cpu/scaled_quant_kernel.cpp), in its order:
// the format checked, the scale operands checked, the input made contiguous,
// an empty tensor returned before any seed is drawn.
//
// The in-place ops, binaryK_quant_, superfp_quant_ and fixedpoint_quant_,
// run the same kernel with the tensor bound as both its input and its
// output. That is safe for the values: mpt_quantize reads x[i] before it
// writes y[i] and touches no other element, and neither buffer is declared
// restrict. Like the CPU's in-place ops, they refuse a strided tensor rather
// than copy it as the out-of-place op does, since the kernel would then
// write the copy instead of the caller's tensor.

#include "../common/compute_scale.h"
#include "../common/compute_scale_host.h"
#include "../common/scaled_quant_host.h"
#include "../common/stochastic_host.h"
#include "../cpu/utils.h" // draw_cpu_seed
#include "../quant_ops.h"
#include "launch_params.h"
#include "metal_runtime.h"
#include "quantize_tail.h"
#include <ATen/ops/empty_like.h>
#include <limits>
#include <string>

using at::Tensor;

namespace
{

  // The CPU quantizers round every integer that names no deterministic mode
  // as RO (the `default:` arm of their switch), and SR as SR. This does the
  // same, so that an out-of-range round_mode rounds as it does on the CPU.
  int64_t cpu_round_mode(int64_t round_mode)
  {
    const auto sr = static_cast<int64_t>(RoundMode::SR);
    if (round_mode == sr || (round_mode >= 0 && round_mode <= static_cast<int64_t>(RoundMode::RZ)))
      return round_mode;
    return static_cast<int64_t>(RoundMode::RO);
  }

  // The format, and under SR its random bits, checked before its format
  // lines are built (check_quantizer_format, common/stochastic_host.h), as
  // the CPU entry points check them. `op` is the entry point's name.
  void check_quant_format(const Tensor &a, const mptorch::Format &f, int64_t prng_bits, int64_t round_mode,
                          const char *op)
  {
    mptorch::check_quantizer_format(f, mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                    round_mode, op);
  }

  using mptorch_mps::binaryK_format_lines;
  using mptorch_mps::fixedpoint_format_lines;
  using mptorch_mps::ocp_format_lines;
  using mptorch_mps::quantize_tail;
  using mptorch_mps::superfp_format_lines;

  // Launches quantize.metal over the contiguous `a` into `o`, which is `a`
  // itself for the in-place ops, with the instantiation's family and format
  // lines in `format`. The entry point has checked the format
  // (check_quant_format above).
  void quantize_into(const char *op, const Tensor &a, const Tensor &o, int64_t round_mode,
                     bool is_signed, int64_t prng_bits, const std::string &format)
  {
    // SR_B and SR_C run as SR, with the variant recorded in prng_bits, as on
    // the CPU (sr_canonical and sr_encode).
    int variant;
    round_mode = mptorch::sr_canonical(round_mode, variant);
    if (variant >= 0)
      prng_bits = mptorch::sr_encode(prng_bits, variant, op);
    const int64_t rm = cpu_round_mode(round_mode);
    const bool sr = rm == static_cast<int64_t>(RoundMode::SR);
    const uint64_t seed = sr ? draw_cpu_seed() : 0;
    const char *storage = mptorch_mps::metal_storage_type(a.scalar_type(), op);
    const int64_t n = a.numel();
    if (n == 0)
      return;

    const mptorch_mps::QuantLaunch q{static_cast<uint64_t>(n), seed};
    mptorch_mps::launch(mptorch_mps::KernelSource::Quantize,
                        quantize_tail(storage, rm, is_signed, prng_bits, format),
                        {a, o, mptorch_mps::KernelArg::params(q)},
                        static_cast<uint64_t>((n + 3) / 4));
  }

  // Launches scaled_quant.metal over `a` (2D, rows) with its rows' scales.
  // The entry point has checked the format.
  Tensor quantize_scaled(const char *op, const Tensor &a, const Tensor &scale, int64_t block_size,
                         int64_t round_mode, bool is_signed, int64_t prng_bits, const std::string &format)
  {
    mptorch::check_scaled_operands(a, scale, block_size, op);
    Tensor a_c = a.contiguous();
    Tensor s_c = scale.contiguous();
    Tensor o = at::empty_like(a_c);
    const int64_t n = a_c.numel();
    if (n == 0)
      return o;
    const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
    int variant;
    round_mode = mptorch::sr_canonical(round_mode, variant);
    if (variant >= 0)
      prng_bits = mptorch::sr_encode(prng_bits, variant, op);
    const int64_t rm = cpu_round_mode(round_mode);
    const uint64_t seed = rm == static_cast<int64_t>(RoundMode::SR) ? draw_cpu_seed() : 0;
    const char *storage = mptorch_mps::metal_storage_type(a.scalar_type(), op);
    const mptorch_mps::ScaledQuantLaunch q{static_cast<uint64_t>(n), static_cast<uint64_t>(l.cols),
                                           static_cast<uint64_t>(l.block), static_cast<uint64_t>(l.per_row),
                                           seed};
    // 32-bit indices when the last thread's last index, below n + 3, fits
    // (scaled_quant.metal says why).
    const bool index32 = n <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) - 3;
    mptorch_mps::launch(mptorch_mps::KernelSource::QuantizeScaled,
                        quantize_tail(storage, rm, is_signed, prng_bits, format) +
                            "using mpt_index_t = " + (index32 ? "uint32_t" : "uint64_t") + ";\n",
                        {a_c, s_c, o, mptorch_mps::KernelArg::params(q)},
                        static_cast<uint64_t>((n + 3) / 4));
    return o;
  }

  Tensor quantize(const char *op, const Tensor &a, int64_t round_mode, bool is_signed,
                  int64_t prng_bits, const std::string &format)
  {
    Tensor a_c = a.contiguous();
    Tensor o = at::empty_like(a_c);
    quantize_into(op, a_c, o, round_mode, is_signed, prng_bits, format);
    return o;
  }

} // namespace

Tensor binaryK_quantize_mps(Tensor a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits,
                            bool is_signed, int64_t round_mode, int64_t saturation_mode,
                            int64_t subnormals_mode)
{
  check_quant_format(a, mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
                     prng_bits, round_mode, "binaryK_quantize_mps");
  return quantize("binaryK_quantize_mps", a, round_mode, is_signed, prng_bits,
                  binaryK_format_lines(K, P, bias, is_signed, saturation_mode, subnormals_mode));
}

Tensor superfp_quantize_mps(Tensor a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades,
                            int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
                            int64_t saturation_mode)
{
  check_quant_format(a, mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
                     prng_bits, round_mode, "superfp_quantize_mps");
  return quantize("superfp_quantize_mps", a, round_mode, is_signed, prng_bits,
                  superfp_format_lines(man_bits, exp_bits, normal_binades, bias, is_signed,
                                       saturation_mode));
}

Tensor fixedpoint_quantize_mps(Tensor a, int64_t wl, int64_t fl, int64_t prng_bits,
                               bool is_signed, bool symmetric, int64_t round_mode)
{
  check_quant_format(a, mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl), prng_bits, round_mode,
                     "fixedpoint_quantize_mps");
  return quantize("fixedpoint_quantize_mps", a, round_mode, is_signed, prng_bits,
                  fixedpoint_format_lines(wl, fl, is_signed, symmetric));
}

Tensor ocp_quantize_mps(Tensor a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                        int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                        int64_t saturation_mode, bool preserve_neg_zero)
{
  check_quant_format(a, mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
                     prng_bits, round_mode, "ocp_quant");
  return quantize("ocp_quant", a, round_mode, true, prng_bits,
                  ocp_format_lines(man_bits, exp_bits, bias, reserved_codes, saturation_mode,
                                   preserve_neg_zero));
}

// mptorch::binaryK_quant_, mptorch::superfp_quant_ and
// mptorch::fixedpoint_quant_ on an MPS tensor: the kernel above, run over `a`
// in place, after the CPU's contiguity check, worded as the CPU words it.
void binaryK_quantize_mps_(Tensor &a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits,
                           bool is_signed, int64_t round_mode, int64_t saturation_mode,
                           int64_t subnormals_mode)
{
  TORCH_CHECK(a.is_contiguous(), "binaryK_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use binaryK_quant, which copies a strided input");
  check_quant_format(a, mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
                     prng_bits, round_mode, "binaryK_quantize_mps_");
  quantize_into("binaryK_quantize_mps_", a, a, round_mode, is_signed, prng_bits,
                binaryK_format_lines(K, P, bias, is_signed, saturation_mode, subnormals_mode));
}

void superfp_quantize_mps_(Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades,
                           int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
                           int64_t saturation_mode)
{
  TORCH_CHECK(a.is_contiguous(), "superfp_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use superfp_quant, which copies a strided input");
  check_quant_format(a, mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
                     prng_bits, round_mode, "superfp_quantize_mps_");
  quantize_into("superfp_quantize_mps_", a, a, round_mode, is_signed, prng_bits,
                superfp_format_lines(man_bits, exp_bits, normal_binades, bias, is_signed,
                                     saturation_mode));
}

void fixedpoint_quantize_mps_(Tensor &a, int64_t wl, int64_t fl, int64_t prng_bits,
                              bool is_signed, bool symmetric, int64_t round_mode)
{
  TORCH_CHECK(a.is_contiguous(), "fixedpoint_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use fixedpoint_quant, which copies a strided input");
  check_quant_format(a, mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl), prng_bits, round_mode,
                     "fixedpoint_quantize_mps_");
  quantize_into("fixedpoint_quantize_mps_", a, a, round_mode, is_signed, prng_bits,
                fixedpoint_format_lines(wl, fl, is_signed, symmetric));
}

void ocp_quantize_mps_(Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                       int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                       int64_t saturation_mode, bool preserve_neg_zero)
{
  TORCH_CHECK(a.is_contiguous(), "ocp_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use ocp_quant, which copies a strided input");
  check_quant_format(a, mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
                     prng_bits, round_mode, "ocp_quant");
  quantize_into("ocp_quant", a, a, round_mode, true, prng_bits,
                ocp_format_lines(man_bits, exp_bits, bias, reserved_codes, saturation_mode,
                                 preserve_neg_zero));
}

// mptorch::binaryK_quant_scaled, superfp_quant_scaled and
// fixedpoint_quant_scaled on an MPS tensor: the format checked as the
// elementwise twin checks it, then quantize_scaled above.
Tensor binaryK_quantize_scaled_mps(Tensor a, Tensor scale, int64_t block_size, int64_t K, int64_t P,
                                   int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
                                   int64_t saturation_mode, int64_t subnormals_mode)
{
  const char *op = "binaryK_quant_scaled";
  check_quant_format(a, mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
                     prng_bits, round_mode, op);
  return quantize_scaled(op, a, scale, block_size, round_mode, is_signed, prng_bits,
                         binaryK_format_lines(K, P, bias, is_signed, saturation_mode, subnormals_mode));
}

Tensor superfp_quantize_scaled_mps(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits,
                                   int64_t exp_bits, int64_t normal_binades, int64_t bias,
                                   int64_t prng_bits, bool is_signed, int64_t round_mode,
                                   int64_t saturation_mode)
{
  const char *op = "superfp_quant_scaled";
  check_quant_format(a, mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
                     prng_bits, round_mode, op);
  return quantize_scaled(op, a, scale, block_size, round_mode, is_signed, prng_bits,
                         superfp_format_lines(man_bits, exp_bits, normal_binades, bias, is_signed,
                                              saturation_mode));
}

Tensor fixedpoint_quantize_scaled_mps(Tensor a, Tensor scale, int64_t block_size, int64_t wl, int64_t fl,
                                      int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled";
  check_quant_format(a, mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl), prng_bits, round_mode, op);
  return quantize_scaled(op, a, scale, block_size, round_mode, is_signed, prng_bits,
                         fixedpoint_format_lines(wl, fl, is_signed, symmetric));
}

Tensor ocp_quantize_scaled_mps(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits,
                               int64_t exp_bits, int64_t bias, int64_t reserved_codes,
                               int64_t prng_bits, int64_t round_mode, int64_t saturation_mode,
                               bool preserve_neg_zero)
{
  const char *op = "ocp_quant_scaled";
  check_quant_format(a, mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
                     prng_bits, round_mode, op);
  return quantize_scaled(op, a, scale, block_size, round_mode, true, prng_bits,
                         ocp_format_lines(man_bits, exp_bits, bias, reserved_codes, saturation_mode,
                                          preserve_neg_zero));
}

Tensor compute_scale_mps(Tensor amax, double target, int64_t margin, double eps, bool pow2,
                         c10::ScalarType out_dtype)
{
  TORCH_CHECK(out_dtype != at::kDouble,
              "_compute_scale: MPS does not support float64 output");
  auto [a_c, out] = mptorch::compute_scale_tensors(amax, target, eps, out_dtype);
  const int64_t n = a_c.numel();
  if (n == 0)
    return out;
  TORCH_CHECK(n <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "_compute_scale: tensor exceeds 2^32 - 1 elements on MPS");
  const char *storage = mptorch_mps::metal_storage_type(a_c.scalar_type(), "compute_scale_mps");
  const bool has_margin = margin != 0;
  const float margin_denom = has_margin ? mptorch::margin_power_of_two<float>(margin) : 1.0f;
  const mptorch_mps::ComputeScaleLaunch q{static_cast<uint32_t>(n),
                                          static_cast<float>(target),
                                          static_cast<float>(eps),
                                          margin_denom,
                                          has_margin ? 1u : 0u,
                                          pow2 ? 1u : 0u};
  mptorch_mps::launch(mptorch_mps::KernelSource::ComputeScale,
                      std::string("using mpt_storage_t = ") + storage + ";\n",
                      {a_c, out, mptorch_mps::KernelArg::params(q)},
                      static_cast<uint64_t>(n));
  return out;
}

Tensor binaryK_quantize_scaled_1pass_mps(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t K,
    int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
    int64_t saturation_mode, int64_t subnormals_mode)
{
  const char *op = "binaryK_quant_scaled_1pass";
  check_quant_format(a, mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
                     prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  if (a_c.numel() == 0)
    return at::empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_mps);
  return binaryK_quantize_scaled_mps(a_c, s, block_size, K, P, bias, prng_bits, is_signed,
                                     round_mode, saturation_mode, subnormals_mode);
}

Tensor superfp_quantize_scaled_1pass_mps(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2,
    int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits,
    bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
  const char *op = "superfp_quant_scaled_1pass";
  check_quant_format(a, mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
                     prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  if (a_c.numel() == 0)
    return at::empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_mps);
  return superfp_quantize_scaled_mps(a_c, s, block_size, man_bits, exp_bits, normal_binades, bias,
                                     prng_bits, is_signed, round_mode, saturation_mode);
}

Tensor fixedpoint_quantize_scaled_1pass_mps(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t wl,
    int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled_1pass";
  check_quant_format(a, mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl), prng_bits,
                     round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  if (a_c.numel() == 0)
    return at::empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_mps);
  return fixedpoint_quantize_scaled_mps(a_c, s, block_size, wl, fl, prng_bits, is_signed, symmetric,
                                        round_mode);
}

Tensor ocp_quantize_scaled_1pass_mps(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2,
    int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits,
    int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
{
  const char *op = "ocp_quant_scaled_1pass";
  check_quant_format(a, mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
                     prng_bits, round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  if (a_c.numel() == 0)
    return at::empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_mps);
  return ocp_quantize_scaled_mps(a_c, s, block_size, man_bits, exp_bits, bias, reserved_codes,
                                 prng_bits, round_mode, saturation_mode, preserve_neg_zero);
}
