#include "../common/cast_fixedpoint.h"
#include "../common/stochastic_host.h"
#include "../common/modes.h"
#include "../common/dispatch.h"
#include "fixedpoint_quant_vector.h"
#include "utils.h"
#include <ATen/ops/empty_like.h>

using namespace at;

namespace
{

  // Elementwise fixed-point cast of `size` values in one deterministic round
  // mode, the fixed-point twin of superfp_kernel.cpp's superfp_run: o[i] =
  // cast(a[i]) on ATen's thread pool. `Cast` is a closure type per arm,
  // rather than a function pointer, so that the cast is inlined into the
  // loop body; `IsSigned` is a template parameter so that the early return
  // for an unsigned format disappears on the signed path; and `p` is a
  // FixedPointParams built once per tensor rather than derived per element.
  // The cast runs in the carrier, carrier_t<scalar_t>: binary64 for float64,
  // binary32 otherwise.
  template <typename scalar_t, bool IsSigned, class Cast>
  void fixedpoint_run(const scalar_t *a, scalar_t *o, int64_t size,
                      const FixedPointParamsT<carrier_t<scalar_t>> &p, Cast cast)
  {
    quant_kernel(a, o, size,
                 [=](scalar_t x) -> scalar_t
                 {
                   return static_cast<scalar_t>(
                       cast(static_cast<carrier_t<scalar_t>>(x), IsSigned, p));
                 });
  }

  // Deterministic-mode driver: builds the cast's parameters (the step and the
  // two ends of the range) once per tensor and dispatches the round mode
  // outside the loop, one closure type per arm.
  template <typename scalar_t, bool IsSigned>
  void fixedpoint_kernel_impl(const scalar_t *a, scalar_t *o, int64_t size, int wl,
                              int fl, bool symmetric, RoundMode round_mode)
  {
    const FixedPointParamsT<carrier_t<scalar_t>> p = make_fixedpoint_params<carrier_t<scalar_t>>(
        wl, fl, IsSigned, symmetric);

    if constexpr (std::is_same_v<scalar_t, float>)
    {
      if (round_mode == RoundMode::RNE)
      {
        if (const mptorch_cpu::FixedPointVectorFn vfn = mptorch_cpu::fixedpoint_vector_quants.rne)
        {
          const mptorch::gemm::FixedPointFast fast =
              mptorch::gemm::make_fixedpoint_fast(wl, fl, IsSigned, p);
          if (fast.on)
          {
            at::parallel_for(0, size, mptorch_cpu::simd_quant_grain_size,
                             [=](int64_t begin, int64_t end)
                             { vfn(a + begin, o + begin, end - begin, fast); });
            return;
          }
        }
      }
    }

    switch (round_mode)
    {
    case RoundMode::RNE:
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_nearest_even(v, sg, q); });
      break;

    case RoundMode::RNA:
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_nearest_away(v, sg, q); });
      break;

    case RoundMode::RU:
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_up(v, sg, q); });
      break;

    case RoundMode::RD:
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_down(v, sg, q); });
      break;

    case RoundMode::RZ:
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_zero(v, sg, q); });
      break;

    default: // RO
      fixedpoint_run<scalar_t, IsSigned>(
          a, o, size, p,
          [](auto v, bool sg, const auto &q) { return cast_fixedpoint_odd(v, sg, q); });
      break;
    }
  }

  // Stochastic-rounding driver: the same parameter build, with
  // quant_kernel_sr (cpu/utils.h) giving each element a random word of the
  // carrier's width, keyed on the element's index so that the result does
  // not depend on the thread count. The cast uses prng_bits bits of that
  // word.
  template <typename scalar_t, bool IsSigned>
  void fixedpoint_kernel_sr_impl(const scalar_t *a, scalar_t *o, int64_t size, int wl, int fl,
                                 bool symmetric, int prng_bits, uint64_t seed)
  {
    const FixedPointParamsT<carrier_t<scalar_t>> p = make_fixedpoint_params<carrier_t<scalar_t>>(
        wl, fl, IsSigned, symmetric);

    quant_kernel_sr(a, o, size, seed,
                    [=](scalar_t x, typename FloatTraits<carrier_t<scalar_t>>::word_t rv) -> scalar_t
                    {
                      return static_cast<scalar_t>(cast_fixedpoint_stochastic(
                          static_cast<carrier_t<scalar_t>>(x), rv, prng_bits, IsSigned, p));
                    });
  }

  // The body of both entry points, like binaryK_quantize_into
  // (cpu/binaryK_kernel.cpp): `o` is `a` itself for the in-place op.
  // Dispatches once on the storage dtype and once on the sign, and draws a
  // seed only when the round mode is SR.
  void fixedpoint_quantize_into(const Tensor &a, Tensor &o, int64_t wl, int64_t fl,
                                int64_t prng_bits, bool is_signed, bool symmetric,
                                int64_t round_mode)
  {
    // SR_B and SR_C run as SR, with the variant recorded in prng_bits
    // (common/stochastic_host.h).
    {
        int variant;
        round_mode = mptorch::sr_canonical(round_mode, variant);
        if (variant >= 0)
            prng_bits = mptorch::sr_encode(prng_bits, variant, "fixedpoint_quant");
    }
    const int64_t size = a.numel(); // an int would overflow past 2^31 elements
    RoundMode round_mode_ = static_cast<RoundMode>(round_mode);

    const int wl_ = static_cast<int>(wl);
    const int fl_ = static_cast<int>(fl);
    const int prng_bits_ = static_cast<int>(prng_bits);

    if (round_mode_ != RoundMode::SR)
    {
      MPTORCH_DISPATCH_QUANT_TYPES(a.scalar_type(), "fixedpoint_quantize_cpu", [&]
                                      {
        const scalar_t *p_a = a.data_ptr<scalar_t>();
        scalar_t *p_o = o.data_ptr<scalar_t>();
        if (is_signed)
          fixedpoint_kernel_impl<scalar_t, true>(p_a, p_o, size, wl_, fl_, symmetric, round_mode_);
        else
          fixedpoint_kernel_impl<scalar_t, false>(p_a, p_o, size, wl_, fl_, symmetric, round_mode_); });
    }
    else
    {
      const uint64_t seed = draw_cpu_seed();
      MPTORCH_DISPATCH_QUANT_TYPES(a.scalar_type(), "fixedpoint_quantize_cpu_sr", [&]
                                      {
        const scalar_t *p_a = a.data_ptr<scalar_t>();
        scalar_t *p_o = o.data_ptr<scalar_t>();
        if (is_signed)
          fixedpoint_kernel_sr_impl<scalar_t, true>(p_a, p_o, size, wl_, fl_, symmetric,
                         prng_bits_, seed);
        else
          fixedpoint_kernel_sr_impl<scalar_t, false>(p_a, p_o, size, wl_, fl_, symmetric,
                         prng_bits_, seed); });
    }
  }

} // namespace

// The CPU kernel of mptorch::fixedpoint_quant: a new tensor of a's shape and
// dtype, every element rounded to the fixed-point format (wl, fl, is_signed,
// symmetric) in the given round mode (the int64_t is an enum value of
// common/modes.h). There is no saturation mode: a fixed-point format has no
// infinity, so it always saturates.
Tensor fixedpoint_quantize_cpu(Tensor a, int64_t wl, int64_t fl, int64_t prng_bits,
                               bool is_signed, bool symmetric, int64_t round_mode)
{
  // The format, and under SR its random bits, checked before anything
  // is built from them (common/stochastic_host.h).
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, "fixedpoint_quant");
  // The kernel reads data_ptr() in storage order, so a strided input is
  // copied to a contiguous one first (contiguous() returns a contiguous
  // input as it is).
  auto a_c = a.contiguous();
  auto o = empty_like(a_c);
  fixedpoint_quantize_into(a_c, o, wl, fl, prng_bits, is_signed, symmetric, round_mode);
  return o;
}

// The CPU kernel of mptorch::fixedpoint_quant_: the same rounding written
// over `a`, which must be contiguous, as in binaryK_quantize_cpu_.
void fixedpoint_quantize_cpu_(Tensor &a, int64_t wl, int64_t fl, int64_t prng_bits,
                              bool is_signed, bool symmetric, int64_t round_mode)
{
  TORCH_CHECK(a.is_contiguous(), "fixedpoint_quant_ writes its argument in place and needs a "
              "contiguous tensor, got strides ", a.strides(), " for sizes ", a.sizes(),
              ": use fixedpoint_quant, which copies a strided input");
  // The format, and under SR its random bits, checked before anything
  // is built from them (common/stochastic_host.h).
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, "fixedpoint_quant");
  fixedpoint_quantize_into(a, a, wl, fl, prng_bits, is_signed, symmetric, round_mode);
}
