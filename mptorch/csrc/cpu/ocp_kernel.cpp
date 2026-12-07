#include "../common/cast_ocp.h"
#include "../common/dispatch.h"
#include "../common/modes.h"
#include "../common/stochastic_host.h"
#include "binaryK_quant_vector.h"
#include "utils.h"
#include <ATen/ops/empty_like.h>
#include <algorithm>
#include <cstring>

using namespace at;

namespace
{

  template <typename scalar_t, class Cast>
  void ocp_run(const scalar_t *a, scalar_t *o, int64_t size, bool preserve_neg_zero,
               const BinaryKParamsT<carrier_t<scalar_t>> &p, Cast cast)
  {
    quant_kernel(a, o, size,
                 [=](scalar_t x) -> scalar_t
                 {
                   return static_cast<scalar_t>(
                       cast(static_cast<carrier_t<scalar_t>>(x), preserve_neg_zero, p));
                 });
  }

  inline void copy_signs_f32(const float *src, float *dst, int64_t n)
  {
    for (int64_t k = 0; k < n; ++k)
    {
      uint32_t sb, db;
      std::memcpy(&sb, src + k, sizeof(uint32_t));
      std::memcpy(&db, dst + k, sizeof(uint32_t));
      const uint32_t out = (db & 0x7FFFFFFFu) | (sb & 0x80000000u);
      std::memcpy(dst + k, &out, sizeof(uint32_t));
    }
  }

  template <typename scalar_t>
  void ocp_kernel_impl(const scalar_t *a, scalar_t *o, int64_t size, int man_bits, int exp_bits,
                       int bias, int reserved_codes, RoundMode round_mode,
                       SaturationMode saturation_mode, Domain domain, bool preserve_neg_zero)
  {
    const BinaryKParamsT<carrier_t<scalar_t>> p = make_ocp_params<carrier_t<scalar_t>>(
        man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);

    if constexpr (std::is_same_v<scalar_t, float>)
    {
      const mptorch_cpu::VectorQuantFn f =
          mptorch_cpu::vector_quants.run[static_cast<int>(round_mode)];
      if (f && mptorch_cpu::vector_quant_format(round_mode, SubnormalsMode::SUBNORMALS, p))
      {
        if (!preserve_neg_zero)
        {
          at::parallel_for(0, size, mptorch_cpu::simd_quant_grain_size,
                           [=](int64_t begin, int64_t end)
                           { f(a + begin, o + begin, end - begin, p); });
          return;
        }
        const bool in_place = (a == o);
        at::parallel_for(0, size, mptorch_cpu::simd_quant_grain_size,
                         [=](int64_t begin, int64_t end)
                         {
                           constexpr int64_t B = 1024;
                           alignas(64) float buf[B];
                           for (int64_t i = begin; i < end; i += B)
                           {
                             const int64_t n = std::min(B, end - i);
                             if (in_place)
                             {
                               std::memcpy(buf, a + i, static_cast<size_t>(n) * sizeof(float));
                               f(buf, o + i, n, p);
                               copy_signs_f32(buf, o + i, n);
                             }
                             else
                             {
                               f(a + i, o + i, n, p);
                               copy_signs_f32(a + i, o + i, n);
                             }
                           }
                         });
        return;
      }
    }

    switch (round_mode)
    {
    case RoundMode::RNE:
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_nearest_even(v, pnz, q); });
      break;
    case RoundMode::RNA:
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_nearest_away(v, pnz, q); });
      break;
    case RoundMode::RU:
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_up(v, pnz, q); });
      break;
    case RoundMode::RD:
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_down(v, pnz, q); });
      break;
    case RoundMode::RZ:
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_zero(v, pnz, q); });
      break;
    default: // RO
      ocp_run<scalar_t>(a, o, size, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_odd(v, pnz, q); });
      break;
    }
  }

  template <typename scalar_t>
  void ocp_kernel_sr_impl(const scalar_t *a, scalar_t *o, int64_t size, int man_bits, int exp_bits,
                          int bias, int reserved_codes, int prng_bits, uint64_t seed,
                          SaturationMode saturation_mode, Domain domain, bool preserve_neg_zero)
  {
    using T = carrier_t<scalar_t>;
    const BinaryKParamsT<T> p =
        make_ocp_params<T>(man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);
    const StochasticT<T> st =
        make_stochastic_binaryK<T>(p, SubnormalsMode::SUBNORMALS, true, prng_bits);

    quant_kernel_sr(a, o, size, seed,
                    [=](scalar_t x, typename FloatTraits<T>::word_t rv) -> scalar_t
                    {
                      const T xf = static_cast<T>(x);
                      const T y = cast_binaryK_stochastic(xf, rv, st, true,
                                                          SubnormalsMode::SUBNORMALS, p);
                      return static_cast<scalar_t>(ocp_preserve_sign(y, xf, preserve_neg_zero));
                    });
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
    const RoundMode rm = static_cast<RoundMode>(round_mode);
    const SaturationMode sat = saturation_of(static_cast<int>(saturation_mode));
    const Domain dom = domain_of(static_cast<int>(saturation_mode));

    const int man_ = static_cast<int>(man_bits);
    const int exp_ = static_cast<int>(exp_bits);
    const int bias_ = static_cast<int>(bias);
    const int res_ = static_cast<int>(reserved_codes);
    const int prng_ = static_cast<int>(prng_bits);

    if (rm != RoundMode::SR)
    {
      MPTORCH_DISPATCH_QUANT_TYPES(a.scalar_type(), "ocp_quantize_cpu", [&]
                                   {
        const scalar_t *p_a = a.data_ptr<scalar_t>();
        scalar_t *p_o = o.data_ptr<scalar_t>();
        ocp_kernel_impl<scalar_t>(p_a, p_o, size, man_, exp_, bias_, res_, rm, sat, dom,
                                  preserve_neg_zero); });
    }
    else
    {
      const uint64_t seed = draw_cpu_seed();
      MPTORCH_DISPATCH_QUANT_TYPES(a.scalar_type(), "ocp_quantize_cpu_sr", [&]
                                   {
        const scalar_t *p_a = a.data_ptr<scalar_t>();
        scalar_t *p_o = o.data_ptr<scalar_t>();
        ocp_kernel_sr_impl<scalar_t>(p_a, p_o, size, man_, exp_, bias_, res_, prng_, seed, sat,
                                     dom, preserve_neg_zero); });
    }
  }

} // namespace

Tensor ocp_quantize_cpu(Tensor a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                        int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                        int64_t saturation_mode, bool preserve_neg_zero)
{
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "ocp_quant");
  auto a_c = a.contiguous();
  auto o = empty_like(a_c);
  ocp_quantize_into(a_c, o, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                    saturation_mode, preserve_neg_zero);
  return o;
}

void ocp_quantize_cpu_(Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                       int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                       int64_t saturation_mode, bool preserve_neg_zero)
{
  TORCH_CHECK(a.is_contiguous(), "ocp_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use ocp_quant, which copies a strided input");
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "ocp_quant");
  ocp_quantize_into(a, a, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                    saturation_mode, preserve_neg_zero);
}
