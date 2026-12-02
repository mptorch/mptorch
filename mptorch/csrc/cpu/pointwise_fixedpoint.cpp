// fixedpoint_pointwise and fixedpoint_pwl on the CPU (cpu/pointwise_kernel.h
// holds the loops): the step, then fixedpoint_quant's cast of the format
// (using cpu/fixedpoint_quant_vector.h's SIMD vector loop for eligible
// float32 RNE formats).

#include "../common/format_host.h"
#include "../quant_ops.h"
#include "fixedpoint_quant_vector.h"
#include "pointwise_kernel.h"
#include <algorithm>

using at::Tensor;

namespace
{
  namespace pw = mptorch_cpu::pointwise;

  void run_vec_blocks(const pw::BlockDriver<float> &driver, mptorch_cpu::FixedPointVectorFn vfn,
                      const mptorch::gemm::FixedPointFast &fast)
  {
    at::parallel_for(0, driver.numel, mptorch_cpu::simd_quant_grain_size,
                     [&](int64_t begin, int64_t end)
                     {
      const pw::BlockDriver<float> d = driver;
      alignas(64) float t[pw::POINTWISE_BLOCK];
      for (int64_t j0 = begin; j0 < end; j0 += pw::POINTWISE_BLOCK)
      {
        const int64_t n = std::min(pw::POINTWISE_BLOCK, end - j0);
        d.step_fn(d.ctx, j0, n, t);
        vfn(t, t, n, fast);
        d.store_fn(d.o, j0, t, n);
      } });
  }

  // The format's cast in the call's round mode, around either step.
  struct Launch
  {
    int wl, fl, spec;
    bool is_signed, symmetric;
    RoundMode rm;

    template <class C>
    void operator()(const C &c, uint64_t seed) const
    {
      using T = carrier_t<typename C::scalar_type>;
      if constexpr (std::is_same_v<T, float>)
      {
        if (rm == RoundMode::RNE)
        {
          if (const mptorch_cpu::FixedPointVectorFn vfn = mptorch_cpu::fixedpoint_vector_quants.rne)
          {
            const FixedPointParams p = make_fixedpoint_params<float>(wl, fl, is_signed, symmetric);
            const mptorch::gemm::FixedPointFast fast =
                mptorch::gemm::make_fixedpoint_fast(wl, fl, is_signed, p);
            if (fast.on)
            {
              run_vec_blocks(pw::make_driver(c), vfn, fast);
              return;
            }
          }
        }
      }
      auto make = [&](auto m)
      {
        return mptorch::pointwise::make_fixedpoint_round<T, decltype(m)::value>(
            wl, fl, is_signed, symmetric, spec);
      };
      if (is_signed)
        pw::run_mode<true>(c, rm, seed, make);
      else
        pw::run_mode<false>(c, rm, seed, make);
    }
  };

  // The quantizer's format checks, then the canonical round mode.
  Launch checked(const char *name, const Tensor &x, int64_t wl, int64_t fl, int64_t prng_bits,
                 bool is_signed, bool symmetric, int64_t round_mode)
  {
    mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                    mptorch::carrier_bits(x.scalar_type() == at::kDouble),
                                    prng_bits, round_mode, name);
    const RoundMode rm = pw::canonical(round_mode, prng_bits, name);
    return Launch{static_cast<int>(wl), static_cast<int>(fl), static_cast<int>(prng_bits),
                  is_signed, symmetric, rm};
  }
} // namespace

Tensor fixedpoint_pointwise_cpu(Tensor a, std::optional<Tensor> b, std::optional<double> scalar,
                                int64_t op, int64_t carrier_rounding, int64_t wl, int64_t fl,
                                int64_t prng_bits, bool is_signed, bool symmetric,
                                int64_t round_mode)
{
  constexpr const char *name = "fixedpoint_pointwise";
  const Launch l = checked(name, a, wl, fl, prng_bits, is_signed, symmetric, round_mode);
  return pw::run_pointwise(name, a, b, scalar, op, carrier_rounding, l.rm, l);
}

Tensor fixedpoint_pwl_cpu(Tensor x, Tensor entries, double lo, double hi, int64_t tails,
                          bool rsqrt, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed,
                          bool symmetric, int64_t round_mode)
{
  constexpr const char *name = "fixedpoint_pwl";
  const Launch l = checked(name, x, wl, fl, prng_bits, is_signed, symmetric, round_mode);
  return pw::run_pwl(name, x, entries, lo, hi, tails, rsqrt, l.rm, l);
}
