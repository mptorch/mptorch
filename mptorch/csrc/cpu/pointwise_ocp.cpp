// ocp_pointwise and ocp_pwl on the CPU (cpu/pointwise_kernel.h holds the
// loops): the step, then ocp_quant's cast of the format, using the SIMD vector
// loops of cpu/binaryK_quant_vector.h for eligible binary32 formats.

#include "../common/format_host.h"
#include "../quant_ops.h"
#include "binaryK_quant_vector.h"
#include "pointwise_kernel.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

using at::Tensor;

namespace
{
  namespace pw = mptorch_cpu::pointwise;

  void run_vec_blocks(const pw::BlockDriver<float> &driver, mptorch_cpu::VectorQuantFn vfn,
                      const BinaryKParams &p, bool preserve_neg_zero)
  {
    at::parallel_for(0, driver.numel, mptorch_cpu::simd_quant_grain_size,
                     [&](int64_t begin, int64_t end)
                     {
                       const pw::BlockDriver<float> d = driver;
                       alignas(64) float t[pw::POINTWISE_BLOCK];
                       alignas(64) float q[pw::POINTWISE_BLOCK];
                       for (int64_t j0 = begin; j0 < end; j0 += pw::POINTWISE_BLOCK)
                       {
                         const int64_t n = std::min(pw::POINTWISE_BLOCK, end - j0);
                         d.step_fn(d.ctx, j0, n, t);
                         if (preserve_neg_zero)
                         {
                           vfn(t, q, n, p);
                           for (int64_t k = 0; k < n; ++k)
                           {
                             uint32_t tb, qb;
                             std::memcpy(&tb, t + k, sizeof(uint32_t));
                             std::memcpy(&qb, q + k, sizeof(uint32_t));
                             const uint32_t out = (qb & 0x7FFFFFFFu) | (tb & 0x80000000u);
                             std::memcpy(q + k, &out, sizeof(uint32_t));
                           }
                           d.store_fn(d.o, j0, q, n);
                         }
                         else
                         {
                           vfn(t, t, n, p);
                           d.store_fn(d.o, j0, t, n);
                         }
                       }
                     });
  }

  struct Launch
  {
    int man_bits, exp_bits, bias, reserved_codes, spec;
    SaturationMode saturation;
    Domain domain;
    bool preserve_neg_zero;
    RoundMode rm;

    template <class C>
    void operator()(const C &c, uint64_t seed) const
    {
      using scalar_t = typename C::scalar_type;
      using T = carrier_t<scalar_t>;
      if constexpr (std::is_same_v<T, float>)
      {
        if (rm != RoundMode::SR)
        {
          if (const mptorch_cpu::VectorQuantFn vfn =
                  mptorch_cpu::vector_quants.run[static_cast<int>(rm)])
          {
            const BinaryKParams p =
                make_ocp_params<float>(man_bits, exp_bits, bias, reserved_codes, saturation, domain);
            if (mptorch_cpu::vector_quant_format(rm, SubnormalsMode::SUBNORMALS, p))
            {
              run_vec_blocks(pw::make_driver(c), vfn, p, preserve_neg_zero);
              return;
            }
          }
        }
      }
      auto make = [&](auto m)
      {
        return mptorch::pointwise::make_ocp_round<T, decltype(m)::value>(
            man_bits, exp_bits, bias, reserved_codes, spec, saturation, domain, preserve_neg_zero);
      };
      pw::run_mode<true>(c, rm, seed, make);
    }
  };

  Launch checked(const char *name, const Tensor &x, int64_t man_bits, int64_t exp_bits,
                 int64_t bias, int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                 int64_t saturation_mode, bool preserve_neg_zero)
  {
    mptorch::check_quantizer_format(
        mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
        mptorch::carrier_bits(x.scalar_type() == at::kDouble), prng_bits, round_mode, name);
    const RoundMode rm = pw::canonical(round_mode, prng_bits, name);
    return Launch{static_cast<int>(man_bits),
                  static_cast<int>(exp_bits),
                  static_cast<int>(bias),
                  static_cast<int>(reserved_codes),
                  static_cast<int>(prng_bits),
                  saturation_of(static_cast<int>(saturation_mode)),
                  domain_of(static_cast<int>(saturation_mode)),
                  preserve_neg_zero,
                  rm};
  }
} // namespace

Tensor ocp_pointwise_cpu(Tensor a, std::optional<Tensor> b, std::optional<double> scalar,
                         int64_t op, int64_t carrier_rounding, int64_t man_bits, int64_t exp_bits,
                         int64_t bias, int64_t reserved_codes, int64_t prng_bits,
                         int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero)
{
  constexpr const char *name = "ocp_pointwise";
  const Launch l = checked(name, a, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                           saturation_mode, preserve_neg_zero);
  return pw::run_pointwise(name, a, b, scalar, op, carrier_rounding, l.rm, l);
}

Tensor ocp_pwl_cpu(Tensor x, Tensor entries, double lo, double hi, int64_t tails, bool rsqrt,
                   int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes,
                   int64_t prng_bits, int64_t round_mode, int64_t saturation_mode,
                   bool preserve_neg_zero)
{
  constexpr const char *name = "ocp_pwl";
  const Launch l = checked(name, x, man_bits, exp_bits, bias, reserved_codes, prng_bits, round_mode,
                           saturation_mode, preserve_neg_zero);
  return pw::run_pwl(name, x, entries, lo, hi, tails, rsqrt, l.rm, l);
}
