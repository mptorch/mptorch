#pragma once

// Tile-level storage-dtype conversion helpers for the CPU block kernels
// (cpu/block_pack_tiles.h and cpu/block_pack_tiles_fos.h).
//
// Staging each tile into a contiguous carrier buffer (float or double) decouples
// the storage dtype (float32, float16, bfloat16) from the rounding-mode and
// signedness instantiations: the format casts instantiate once per carrier
// instead of once per storage dtype, and each element is converted from its
// strided input once even when the kernel runs two or three passes over the
// tile.

#include "../common/block_kernels.h"
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cstdint>
#include <type_traits>

namespace mptorch::block_cpu
{
  using namespace mptorch::block;

  template <class T, typename scalar_t>
  inline void load_tile_and_amax_typed(const BlockPackJob &j, int64_t b, int64_t r0, int64_t r1, int64_t c0,
                                       int64_t c1, T *vals, typename FloatTraits<T>::word_t &amax, bool &nan)
  {
    using F = FloatTraits<T>;
    const scalar_t *xb = static_cast<const scalar_t *>(j.x) + b * j.xs0;
    const int64_t ncols = c1 - c0;
    typename F::word_t local_amax = 0;
    bool local_nan = false;
    for (int64_t r = r0; r < r1; ++r)
    {
      const scalar_t *xr = xb + r * j.xs1;
      T *dst = vals + (r - r0) * ncols;
      for (int64_t cc = c0; cc < c1; ++cc)
      {
        const T v = static_cast<T>(xr[cc * j.xs2]);
        dst[cc - c0] = v;
        const typename F::word_t w = block_word(v) & F::ABS_MASK;
        if (w > F::INF_BITS)
          local_nan = true;
        else if (w > local_amax)
          local_amax = w;
      }
    }
    amax = local_amax;
    nan = local_nan;
  }

  template <class T>
  inline void load_tile_and_amax(const BlockPackJob &j, int64_t b, int64_t r0, int64_t r1, int64_t c0,
                                 int64_t c1, T *vals, typename FloatTraits<T>::word_t &amax, bool &nan)
  {
    if constexpr (std::is_same_v<T, double>)
    {
      load_tile_and_amax_typed<double, double>(j, b, r0, r1, c0, c1, vals, amax, nan);
    }
    else
    {
      switch (j.dt)
      {
      case mptorch::GemmDtype::Half:
        load_tile_and_amax_typed<float, c10::Half>(j, b, r0, r1, c0, c1, vals, amax, nan);
        return;
      case mptorch::GemmDtype::BFloat16:
        load_tile_and_amax_typed<float, c10::BFloat16>(j, b, r0, r1, c0, c1, vals, amax, nan);
        return;
      default:
        load_tile_and_amax_typed<float, float>(j, b, r0, r1, c0, c1, vals, amax, nan);
        return;
      }
    }
  }

  template <class T, typename scalar_t>
  inline void store_quant_row_typed(const BlockPackJob &j, int64_t b, int64_t r, int64_t c0, int64_t c1,
                                    const T *row_out)
  {
    scalar_t *orow = static_cast<scalar_t *>(j.o) + b * j.os0 + r * j.os1;
    for (int64_t cc = c0; cc < c1; ++cc)
      orow[cc * j.os2] = static_cast<scalar_t>(row_out[cc - c0]);
  }

  template <class T>
  inline void store_quant_row(const BlockPackJob &j, int64_t b, int64_t r, int64_t c0, int64_t c1,
                              const T *row_out)
  {
    if constexpr (std::is_same_v<T, double>)
    {
      store_quant_row_typed<double, double>(j, b, r, c0, c1, row_out);
    }
    else
    {
      switch (j.dt)
      {
      case mptorch::GemmDtype::Half:
        store_quant_row_typed<float, c10::Half>(j, b, r, c0, c1, row_out);
        return;
      case mptorch::GemmDtype::BFloat16:
        store_quant_row_typed<float, c10::BFloat16>(j, b, r, c0, c1, row_out);
        return;
      default:
        store_quant_row_typed<float, float>(j, b, r, c0, c1, row_out);
        return;
      }
    }
  }
} // namespace mptorch::block_cpu
