// The CPU kernels of the three scaled quantizers: binaryK_quant_scaled,
// superfp_quant_scaled and fixedpoint_quant_scaled. Each element is
// multiplied by its scale, rounded to the format and divided by the scale
// again, in one pass (common/scaled_quant_host.h states the operation and the
// layout of the scales).
//
// Each shared-scale run stages chunks of up to SCALED_BLOCK elements into an
// aligned carrier buffer, quantizes in place in carrier T (using SIMD vector
// loops for eligible binaryK and fixed-point RNE float32 formats), divides by
// the scale, and converts back to the storage dtype. This instantiates every
// rounding mode once per carrier (float or double) rather than once per
// storage dtype.

#include "../common/cast_binaryK.h"
#include "../common/cast_fixedpoint.h"
#include "../common/cast_ocp.h"
#include "../common/cast_superfp.h"
#include "../common/dispatch.h"
#include "../common/modes.h"
#include "../common/scaled_quant_host.h"
#include "../common/stochastic_host.h"
#include "../quant_ops.h"
#include "binaryK_quant_vector.h"
#include "fixedpoint_quant_vector.h"
#include "utils.h"
#include <ATen/ops/empty_like.h>
#include <algorithm>
#include <cstring>
#include <type_traits>

using namespace at;

namespace
{

  constexpr int64_t SCALED_BLOCK = 1024;

  mptorch::GemmDtype scaled_dtype_of(at::ScalarType st, const char *op)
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
      TORCH_CHECK_NOT_IMPLEMENTED(false, "\"", op, "\" not implemented for '", st, "'");
    }
  }

  template <typename T>
  inline void load_scaled_block(const void *a, mptorch::GemmDtype dt, int64_t off, int64_t n, T sv,
                                T *__restrict__ buf)
  {
    if constexpr (std::is_same_v<T, double>)
    {
      (void)dt;
      const double *__restrict__ src = static_cast<const double *>(a) + off;
      for (int64_t k = 0; k < n; ++k)
        buf[k] = src[k] * sv;
    }
    else
    {
      switch (dt)
      {
      case mptorch::GemmDtype::Half:
      {
        const at::Half *__restrict__ src = static_cast<const at::Half *>(a) + off;
        for (int64_t k = 0; k < n; ++k)
          buf[k] = static_cast<float>(src[k]) * sv;
        break;
      }
      case mptorch::GemmDtype::BFloat16:
      {
        const at::BFloat16 *__restrict__ src = static_cast<const at::BFloat16 *>(a) + off;
        for (int64_t k = 0; k < n; ++k)
          buf[k] = static_cast<float>(src[k]) * sv;
        break;
      }
      default:
      {
        const float *__restrict__ src = static_cast<const float *>(a) + off;
        for (int64_t k = 0; k < n; ++k)
          buf[k] = src[k] * sv;
        break;
      }
      }
    }
  }

  template <typename T>
  inline void store_unscaled_block(void *o, mptorch::GemmDtype dt, int64_t off, int64_t n, T sv,
                                   const T *__restrict__ buf)
  {
    if constexpr (std::is_same_v<T, double>)
    {
      (void)dt;
      double *__restrict__ dst = static_cast<double *>(o) + off;
      for (int64_t k = 0; k < n; ++k)
        dst[k] = buf[k] / sv;
    }
    else
    {
      switch (dt)
      {
      case mptorch::GemmDtype::Half:
      {
        at::Half *__restrict__ dst = static_cast<at::Half *>(o) + off;
        for (int64_t k = 0; k < n; ++k)
          dst[k] = static_cast<at::Half>(buf[k] / sv);
        break;
      }
      case mptorch::GemmDtype::BFloat16:
      {
        at::BFloat16 *__restrict__ dst = static_cast<at::BFloat16 *>(o) + off;
        for (int64_t k = 0; k < n; ++k)
          dst[k] = static_cast<at::BFloat16>(buf[k] / sv);
        break;
      }
      default:
      {
        float *__restrict__ dst = static_cast<float *>(o) + off;
        for (int64_t k = 0; k < n; ++k)
          dst[k] = buf[k] / sv;
        break;
      }
      }
    }
  }

  // Deterministic scaled loop over carrier T. `quant_block(buf, n)` quantizes
  // n elements of `buf` in place.
  template <typename T, class QuantBlock>
  void scaled_kernel_block(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                           mptorch::ScaleLayout l, QuantBlock quant_block,
                           int64_t grain = mptorch_cpu::quant_grain_size)
  {
    at::parallel_for(0, size, grain, [=](int64_t begin, int64_t end)
                     {
      alignas(64) T buf[SCALED_BLOCK];
      int64_t row = begin / l.cols;
      int64_t col = begin - row * l.cols;
      for (int64_t i = begin; i < end;)
      {
        const int64_t blk = col / l.block;
        const int64_t stop = i + std::min(end - i, std::min((blk + 1) * l.block, l.cols) - col);
        const T sv = s[row * l.per_row + blk];
        for (int64_t pos = i; pos < stop; pos += SCALED_BLOCK)
        {
          const int64_t n = std::min(SCALED_BLOCK, stop - pos);
          load_scaled_block<T>(a, dt, pos, n, sv, buf);
          quant_block(buf, n);
          store_unscaled_block<T>(o, dt, pos, n, sv, buf);
        }
        col += stop - i;
        i = stop;
        if (col == l.cols)
        {
          col = 0;
          ++row;
        }
      } });
  }

  template <typename T, class QuantElem>
  void scaled_kernel(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                     mptorch::ScaleLayout l, QuantElem quant)
  {
    scaled_kernel_block<T>(a, o, dt, size, s, l, [=](T *buf, int64_t n)
                           {
      for (int64_t k = 0; k < n; ++k)
        buf[k] = quant(buf[k]); });
  }

  // RoundMode::SR twin over carrier T, keying each element's Philox word on
  // its linear index `pos + k` exactly as quant_kernel_sr does.
  template <typename T, class QuantSR>
  void scaled_kernel_sr(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                        mptorch::ScaleLayout l, uint64_t seed, QuantSR quant)
  {
    at::parallel_for(0, size, mptorch_cpu::quant_grain_size, [=](int64_t begin, int64_t end)
                     {
      alignas(64) T buf[SCALED_BLOCK];
      PhiloxBlock blk_words;
      int64_t row = begin / l.cols;
      int64_t col = begin - row * l.cols;
      for (int64_t i = begin; i < end;)
      {
        const int64_t blk = col / l.block;
        const int64_t stop = i + std::min(end - i, std::min((blk + 1) * l.block, l.cols) - col);
        const T sv = s[row * l.per_row + blk];
        for (int64_t pos = i; pos < stop; pos += SCALED_BLOCK)
        {
          const int64_t n = std::min(SCALED_BLOCK, stop - pos);
          load_scaled_block<T>(a, dt, pos, n, sv, buf);
          for (int64_t k = 0; k < n; ++k)
          {
            const int64_t idx = pos + k;
            if constexpr (std::is_same_v<T, double>)
            {
              if (idx == begin || (idx & 1) == 0)
                blk_words = philox_block(seed, (uint64_t)(idx >> 1), 0);
              buf[k] = quant(buf[k], blk_words.word64(2 * (int)(idx & 1)));
            }
            else
            {
              if (idx == begin || (idx & 3) == 0)
                blk_words = philox_block(seed, (uint64_t)(idx >> 2), 0);
              buf[k] = quant(buf[k], blk_words.word((int)(idx & 3)));
            }
          }
          store_unscaled_block<T>(o, dt, pos, n, sv, buf);
        }
        col += stop - i;
        i = stop;
        if (col == l.cols)
        {
          col = 0;
          ++row;
        }
      } });
  }

  template <typename T>
  using word_of = typename FloatTraits<T>::word_t;

  // --- binaryK ---------------------------------------------------------------

  template <typename T, bool IsSigned, class Cast>
  void binaryK_scaled_run(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                          mptorch::ScaleLayout l, SubnormalsMode sm, const BinaryKParamsT<T> &p,
                          Cast cast)
  {
    scaled_kernel<T>(a, o, dt, size, s, l, [=](T x) -> T { return cast(x, IsSigned, sm, p); });
  }

  template <typename T, bool IsSigned>
  void binaryK_scaled_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                           mptorch::ScaleLayout l, int K, int P, int bias, RoundMode round_mode,
                           SaturationMode saturation_mode, Domain domain, SubnormalsMode sm)
  {
    const BinaryKParamsT<T> p = make_binaryK_params<T>(
        P - 1, IsSigned ? K - P : K - P + 1, bias, IsSigned, saturation_mode, domain,
        sm == SubnormalsMode::EXTENDED_NORMALS);
    if constexpr (std::is_same_v<T, float> && IsSigned)
    {
      if (const mptorch_cpu::VectorQuantFn vfn =
              mptorch_cpu::vector_quants.run[static_cast<int>(round_mode)])
      {
        if (mptorch_cpu::vector_quant_format(round_mode, sm, p))
        {
          scaled_kernel_block<float>(a, o, dt, size, s, l,
                                     [=](float *buf, int64_t n) { vfn(buf, buf, n, p); },
                                     mptorch_cpu::simd_quant_grain_size);
          return;
        }
      }
    }
    switch (round_mode)
    {
    case RoundMode::RNE:
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_nearest_even(v, sg, m, q); });
      break;
    case RoundMode::RNA:
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_nearest_away(v, sg, m, q); });
      break;
    case RoundMode::RU:
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_up(v, sg, m, q); });
      break;
    case RoundMode::RD:
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_down(v, sg, m, q); });
      break;
    case RoundMode::RZ:
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_zero(v, sg, m, q); });
      break;
    default: // RO
      binaryK_scaled_run<T, IsSigned>(a, o, dt, size, s, l, sm, p,
                                      [](auto v, bool sg, SubnormalsMode m, const auto &q)
                                      { return cast_binaryK_odd(v, sg, m, q); });
      break;
    }
  }

  template <typename T, bool IsSigned>
  void binaryK_scaled_sr_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size,
                              const T *s, mptorch::ScaleLayout l, int K, int P, int bias,
                              int prng_bits, uint64_t seed, SaturationMode saturation_mode,
                              Domain domain, SubnormalsMode sm)
  {
    const BinaryKParamsT<T> p = make_binaryK_params<T>(
        P - 1, IsSigned ? K - P : K - P + 1, bias, IsSigned, saturation_mode, domain,
        sm == SubnormalsMode::EXTENDED_NORMALS);
    const StochasticT<T> st = make_stochastic_binaryK<T>(p, sm, IsSigned, prng_bits);
    scaled_kernel_sr<T>(a, o, dt, size, s, l, seed, [=](T x, word_of<T> rv) -> T
                        { return cast_binaryK_stochastic(x, rv, st, IsSigned, sm, p); });
  }

  // --- superfp ---------------------------------------------------------------

  template <typename T, bool IsSigned, class Cast>
  void superfp_scaled_run(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                          mptorch::ScaleLayout l, const SuperfpParamsT<T> &p, Cast cast)
  {
    scaled_kernel<T>(a, o, dt, size, s, l, [=](T x) -> T { return cast(x, IsSigned, p); });
  }

  template <typename T, bool IsSigned>
  void superfp_scaled_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                           mptorch::ScaleLayout l, int man_bits, int exp_bits, int normal_binades,
                           int bias, RoundMode round_mode, SaturationMode saturation_mode,
                           Domain domain)
  {
    const SuperfpParamsT<T> p =
        make_superfp_params<T>(man_bits, exp_bits, normal_binades, bias, IsSigned, saturation_mode,
                               domain);
    switch (round_mode)
    {
    case RoundMode::RNE:
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_nearest_even(v, sg, q); });
      break;
    case RoundMode::RNA:
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_nearest_away(v, sg, q); });
      break;
    case RoundMode::RU:
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_up(v, sg, q); });
      break;
    case RoundMode::RD:
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_down(v, sg, q); });
      break;
    case RoundMode::RZ:
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_zero(v, sg, q); });
      break;
    default: // RO
      superfp_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                      [](auto v, bool sg, const auto &q)
                                      { return cast_superfp_odd(v, sg, q); });
      break;
    }
  }

  template <typename T, bool IsSigned>
  void superfp_scaled_sr_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size,
                              const T *s, mptorch::ScaleLayout l, int man_bits, int exp_bits,
                              int normal_binades, int bias, int prng_bits, uint64_t seed,
                              SaturationMode saturation_mode, Domain domain)
  {
    const SuperfpParamsT<T> p = make_superfp_params<T>(man_bits, exp_bits, normal_binades, bias,
                                                       IsSigned, saturation_mode, domain);
    const StochasticT<T> st = make_stochastic_superfp<T>(p, IsSigned, prng_bits);
    scaled_kernel_sr<T>(a, o, dt, size, s, l, seed, [=](T x, word_of<T> rv) -> T
                        { return cast_superfp_stochastic(x, rv, st, IsSigned, p); });
  }

  // --- fixed point -----------------------------------------------------------

  template <typename T, bool IsSigned, class Cast>
  void fixedpoint_scaled_run(const void *a, void *o, mptorch::GemmDtype dt, int64_t size,
                             const T *s, mptorch::ScaleLayout l, const FixedPointParamsT<T> &p,
                             Cast cast)
  {
    scaled_kernel<T>(a, o, dt, size, s, l, [=](T x) -> T { return cast(x, IsSigned, p); });
  }

  template <typename T, bool IsSigned>
  void fixedpoint_scaled_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size,
                              const T *s, mptorch::ScaleLayout l, int wl, int fl, bool symmetric,
                              RoundMode round_mode)
  {
    const FixedPointParamsT<T> p = make_fixedpoint_params<T>(wl, fl, IsSigned, symmetric);
    if constexpr (std::is_same_v<T, float>)
    {
      if (round_mode == RoundMode::RNE)
      {
        if (const mptorch_cpu::FixedPointVectorFn vfn = mptorch_cpu::fixedpoint_vector_quants.rne)
        {
          const mptorch::gemm::FixedPointFast fast =
              mptorch::gemm::make_fixedpoint_fast(wl, fl, IsSigned, p);
          if (fast.on)
          {
            scaled_kernel_block<float>(a, o, dt, size, s, l,
                                       [=](float *buf, int64_t n) { vfn(buf, buf, n, fast); },
                                       mptorch_cpu::simd_quant_grain_size);
            return;
          }
        }
      }
    }
    switch (round_mode)
    {
    case RoundMode::RNE:
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_nearest_even(v, sg, q); });
      break;
    case RoundMode::RNA:
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_nearest_away(v, sg, q); });
      break;
    case RoundMode::RU:
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_up(v, sg, q); });
      break;
    case RoundMode::RD:
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_down(v, sg, q); });
      break;
    case RoundMode::RZ:
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_zero(v, sg, q); });
      break;
    default: // RO
      fixedpoint_scaled_run<T, IsSigned>(a, o, dt, size, s, l, p,
                                         [](auto v, bool sg, const auto &q)
                                         { return cast_fixedpoint_odd(v, sg, q); });
      break;
    }
  }

  template <typename T, bool IsSigned>
  void fixedpoint_scaled_sr_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size,
                                 const T *s, mptorch::ScaleLayout l, int wl, int fl, bool symmetric,
                                 int prng_bits, uint64_t seed)
  {
    const FixedPointParamsT<T> p = make_fixedpoint_params<T>(wl, fl, IsSigned, symmetric);
    scaled_kernel_sr<T>(a, o, dt, size, s, l, seed, [=](T x, word_of<T> rv) -> T
                        { return cast_fixedpoint_stochastic(x, rv, prng_bits, IsSigned, p); });
  }

  // --- ocp -------------------------------------------------------------------

  template <typename T, class Cast>
  void ocp_scaled_run(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                      mptorch::ScaleLayout l, bool preserve_neg_zero, const BinaryKParamsT<T> &p,
                      Cast cast)
  {
    scaled_kernel<T>(a, o, dt, size, s, l,
                     [=](T x) -> T { return cast(x, preserve_neg_zero, p); });
  }

  template <typename T>
  void ocp_scaled_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                       mptorch::ScaleLayout l, int man_bits, int exp_bits, int bias,
                       int reserved_codes, RoundMode round_mode, SaturationMode saturation_mode,
                       Domain domain, bool preserve_neg_zero)
  {
    const BinaryKParamsT<T> p =
        make_ocp_params<T>(man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);
    if constexpr (std::is_same_v<T, float>)
    {
      if (const mptorch_cpu::VectorQuantFn vfn =
              mptorch_cpu::vector_quants.run[static_cast<int>(round_mode)])
      {
        if (mptorch_cpu::vector_quant_format(round_mode, SubnormalsMode::SUBNORMALS, p))
        {
          if (!preserve_neg_zero)
          {
            scaled_kernel_block<float>(a, o, dt, size, s, l,
                                       [=](float *buf, int64_t n) { vfn(buf, buf, n, p); },
                                       mptorch_cpu::simd_quant_grain_size);
          }
          else
          {
            scaled_kernel_block<float>(
                a, o, dt, size, s, l,
                [=](float *buf, int64_t n)
                {
                  alignas(64) float q[SCALED_BLOCK];
                  vfn(buf, q, n, p);
                  for (int64_t k = 0; k < n; ++k)
                  {
                    uint32_t sb, qb;
                    std::memcpy(&sb, buf + k, sizeof(uint32_t));
                    std::memcpy(&qb, q + k, sizeof(uint32_t));
                    const uint32_t out = (qb & 0x7FFFFFFFu) | (sb & 0x80000000u);
                    std::memcpy(buf + k, &out, sizeof(uint32_t));
                  }
                },
                mptorch_cpu::simd_quant_grain_size);
          }
          return;
        }
      }
    }
    switch (round_mode)
    {
    case RoundMode::RNE:
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_nearest_even(v, pnz, q); });
      break;
    case RoundMode::RNA:
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_nearest_away(v, pnz, q); });
      break;
    case RoundMode::RU:
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_up(v, pnz, q); });
      break;
    case RoundMode::RD:
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_down(v, pnz, q); });
      break;
    case RoundMode::RZ:
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_zero(v, pnz, q); });
      break;
    default: // RO
      ocp_scaled_run<T>(a, o, dt, size, s, l, preserve_neg_zero, p,
                        [](auto v, bool pnz, const auto &q)
                        { return cast_ocp_odd(v, pnz, q); });
      break;
    }
  }

  template <typename T>
  void ocp_scaled_sr_impl(const void *a, void *o, mptorch::GemmDtype dt, int64_t size, const T *s,
                          mptorch::ScaleLayout l, int man_bits, int exp_bits, int bias,
                          int reserved_codes, int prng_bits, uint64_t seed,
                          SaturationMode saturation_mode, Domain domain, bool preserve_neg_zero)
  {
    const BinaryKParamsT<T> p =
        make_ocp_params<T>(man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);
    const StochasticT<T> st =
        make_stochastic_binaryK<T>(p, SubnormalsMode::SUBNORMALS, true, prng_bits);
    scaled_kernel_sr<T>(a, o, dt, size, s, l, seed, [=](T x, word_of<T> rv) -> T
                        {
                          const T y = cast_binaryK_stochastic(x, rv, st, true,
                                                              SubnormalsMode::SUBNORMALS, p);
                          return ocp_preserve_sign(y, x, preserve_neg_zero);
                        });
  }

  int64_t canonical_round_mode(int64_t round_mode, int64_t &prng_bits, const char *op)
  {
    int variant;
    round_mode = mptorch::sr_canonical(round_mode, variant);
    if (variant >= 0)
      prng_bits = mptorch::sr_encode(prng_bits, variant, op);
    return round_mode;
  }

} // namespace

Tensor binaryK_quantize_scaled_cpu(Tensor a, Tensor scale, int64_t block_size, int64_t K, int64_t P,
                                   int64_t bias, int64_t prng_bits, bool is_signed,
                                   int64_t round_mode, int64_t saturation_mode,
                                   int64_t subnormals_mode)
{
  const char *op = "binaryK_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::binaryK_format(K, P, bias, is_signed, saturation_mode, subnormals_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = a.contiguous();
  auto s_c = scale.contiguous();
  auto o = empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  const mptorch::GemmDtype dt = scaled_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  const RoundMode rm = static_cast<RoundMode>(canonical_round_mode(round_mode, prng_bits, op));
  const SaturationMode sat = saturation_of(static_cast<int>(saturation_mode));
  const Domain dom = domain_of(static_cast<int>(saturation_mode));
  const SubnormalsMode sub = static_cast<SubnormalsMode>(subnormals_mode);
  const int K_ = static_cast<int>(K), P_ = static_cast<int>(P), bias_ = static_cast<int>(bias);
  if (rm != RoundMode::SR)
  {
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        binaryK_scaled_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                          bias_, rm, sat, dom, sub);
      else
        binaryK_scaled_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                           bias_, rm, sat, dom, sub);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        binaryK_scaled_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                         bias_, rm, sat, dom, sub);
      else
        binaryK_scaled_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                          bias_, rm, sat, dom, sub);
    }
  }
  else
  {
    const uint64_t seed = draw_cpu_seed();
    const int prng = static_cast<int>(prng_bits);
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        binaryK_scaled_sr_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                             bias_, prng, seed, sat, dom, sub);
      else
        binaryK_scaled_sr_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                              bias_, prng, seed, sat, dom, sub);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        binaryK_scaled_sr_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                            bias_, prng, seed, sat, dom, sub);
      else
        binaryK_scaled_sr_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, K_, P_,
                                             bias_, prng, seed, sat, dom, sub);
    }
  }
  return o;
}

Tensor superfp_quantize_scaled_cpu(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits,
                                   int64_t exp_bits, int64_t normal_binades, int64_t bias,
                                   int64_t prng_bits, bool is_signed, int64_t round_mode,
                                   int64_t saturation_mode)
{
  const char *op = "superfp_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = a.contiguous();
  auto s_c = scale.contiguous();
  auto o = empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  const mptorch::GemmDtype dt = scaled_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  const RoundMode rm = static_cast<RoundMode>(canonical_round_mode(round_mode, prng_bits, op));
  const SaturationMode sat = saturation_of(static_cast<int>(saturation_mode));
  const Domain dom = domain_of(static_cast<int>(saturation_mode));
  const int m = static_cast<int>(man_bits), e = static_cast<int>(exp_bits);
  const int nb = static_cast<int>(normal_binades), b = static_cast<int>(bias);
  if (rm != RoundMode::SR)
  {
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        superfp_scaled_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e, nb,
                                          b, rm, sat, dom);
      else
        superfp_scaled_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e, nb,
                                           b, rm, sat, dom);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        superfp_scaled_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e, nb, b,
                                         rm, sat, dom);
      else
        superfp_scaled_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e, nb,
                                          b, rm, sat, dom);
    }
  }
  else
  {
    const uint64_t seed = draw_cpu_seed();
    const int prng = static_cast<int>(prng_bits);
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        superfp_scaled_sr_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e,
                                             nb, b, prng, seed, sat, dom);
      else
        superfp_scaled_sr_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e,
                                              nb, b, prng, seed, sat, dom);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        superfp_scaled_sr_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e, nb,
                                            b, prng, seed, sat, dom);
      else
        superfp_scaled_sr_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, m, e,
                                             nb, b, prng, seed, sat, dom);
    }
  }
  return o;
}

Tensor fixedpoint_quantize_scaled_cpu(Tensor a, Tensor scale, int64_t block_size, int64_t wl,
                                      int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric,
                                      int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled";
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = a.contiguous();
  auto s_c = scale.contiguous();
  auto o = empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  const mptorch::GemmDtype dt = scaled_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  const RoundMode rm = static_cast<RoundMode>(canonical_round_mode(round_mode, prng_bits, op));
  const int wl_ = static_cast<int>(wl), fl_ = static_cast<int>(fl);
  if (rm != RoundMode::SR)
  {
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        fixedpoint_scaled_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                             fl_, symmetric, rm);
      else
        fixedpoint_scaled_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                              fl_, symmetric, rm);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        fixedpoint_scaled_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_, fl_,
                                            symmetric, rm);
      else
        fixedpoint_scaled_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                             fl_, symmetric, rm);
    }
  }
  else
  {
    const uint64_t seed = draw_cpu_seed();
    const int prng = static_cast<int>(prng_bits);
    if (dt == mptorch::GemmDtype::Double)
    {
      const double *ps = s_c.data_ptr<double>();
      if (is_signed)
        fixedpoint_scaled_sr_impl<double, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                                fl_, symmetric, prng, seed);
      else
        fixedpoint_scaled_sr_impl<double, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                                 fl_, symmetric, prng, seed);
    }
    else
    {
      const float *ps = s_c.data_ptr<float>();
      if (is_signed)
        fixedpoint_scaled_sr_impl<float, true>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                               fl_, symmetric, prng, seed);
      else
        fixedpoint_scaled_sr_impl<float, false>(a_c.data_ptr(), o.data_ptr(), dt, size, ps, l, wl_,
                                                fl_, symmetric, prng, seed);
    }
  }
  return o;
}

Tensor ocp_quantize_scaled_cpu(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits,
                               int64_t exp_bits, int64_t bias, int64_t reserved_codes,
                               int64_t prng_bits, int64_t round_mode, int64_t saturation_mode,
                               bool preserve_neg_zero)
{
  const char *op = "ocp_quant_scaled";
  mptorch::check_quantizer_format(
      mptorch::ocp_format(man_bits, exp_bits, bias, reserved_codes, saturation_mode),
      mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, op);
  mptorch::check_scaled_operands(a, scale, block_size, op);
  auto a_c = a.contiguous();
  auto s_c = scale.contiguous();
  auto o = empty_like(a_c);
  const int64_t size = a_c.numel();
  if (size == 0)
    return o;
  const mptorch::GemmDtype dt = scaled_dtype_of(a_c.scalar_type(), op);
  const mptorch::ScaleLayout l = mptorch::scale_layout(a_c, block_size);
  const RoundMode rm = static_cast<RoundMode>(canonical_round_mode(round_mode, prng_bits, op));
  const SaturationMode sat = saturation_of(static_cast<int>(saturation_mode));
  const Domain dom = domain_of(static_cast<int>(saturation_mode));
  const int m = static_cast<int>(man_bits), e = static_cast<int>(exp_bits);
  const int b = static_cast<int>(bias), res = static_cast<int>(reserved_codes);
  if (rm != RoundMode::SR)
  {
    if (dt == mptorch::GemmDtype::Double)
      ocp_scaled_impl<double>(a_c.data_ptr(), o.data_ptr(), dt, size, s_c.data_ptr<double>(), l, m,
                              e, b, res, rm, sat, dom, preserve_neg_zero);
    else
      ocp_scaled_impl<float>(a_c.data_ptr(), o.data_ptr(), dt, size, s_c.data_ptr<float>(), l, m, e,
                             b, res, rm, sat, dom, preserve_neg_zero);
  }
  else
  {
    const uint64_t seed = draw_cpu_seed();
    const int prng = static_cast<int>(prng_bits);
    if (dt == mptorch::GemmDtype::Double)
      ocp_scaled_sr_impl<double>(a_c.data_ptr(), o.data_ptr(), dt, size, s_c.data_ptr<double>(), l,
                                 m, e, b, res, prng, seed, sat, dom, preserve_neg_zero);
    else
      ocp_scaled_sr_impl<float>(a_c.data_ptr(), o.data_ptr(), dt, size, s_c.data_ptr<float>(), l, m,
                                e, b, res, prng, seed, sat, dom, preserve_neg_zero);
  }
  return o;
}

Tensor binaryK_quantize_scaled_1pass_cpu(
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
  if (a_c.numel() == 0)
    return empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_cpu);
  return binaryK_quantize_scaled_cpu(a_c, s, block_size, K, P, bias, prng_bits, is_signed,
                                     round_mode, saturation_mode, subnormals_mode);
}

Tensor superfp_quantize_scaled_1pass_cpu(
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
  if (a_c.numel() == 0)
    return empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_cpu);
  return superfp_quantize_scaled_cpu(a_c, s, block_size, man_bits, exp_bits, normal_binades, bias,
                                     prng_bits, is_signed, round_mode, saturation_mode);
}

Tensor fixedpoint_quantize_scaled_1pass_cpu(
    Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t wl,
    int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode)
{
  const char *op = "fixedpoint_quant_scaled_1pass";
  mptorch::check_quantizer_format(mptorch::fixedpoint_format(wl - (is_signed ? 1 : 0), fl),
                                  mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits,
                                  round_mode, op);
  mptorch::check_scaled_1pass_operands(a, block_size, target, eps, op);
  auto a_c = a.contiguous();
  if (a_c.numel() == 0)
    return empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_cpu);
  return fixedpoint_quantize_scaled_cpu(a_c, s, block_size, wl, fl, prng_bits, is_signed, symmetric,
                                        round_mode);
}

Tensor ocp_quantize_scaled_1pass_cpu(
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
  if (a_c.numel() == 0)
    return empty_like(a_c);
  auto s =
      mptorch::fallback_1pass_scale(a_c, block_size, target, margin, eps, pow2, compute_scale_cpu);
  return ocp_quantize_scaled_cpu(a_c, s, block_size, man_bits, exp_bits, bias, reserved_codes,
                                 prng_bits, round_mode, saturation_mode, preserve_neg_zero);
}
