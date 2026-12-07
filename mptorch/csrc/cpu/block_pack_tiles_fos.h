#pragma once

// The CPU kernel of block_pack, block_quant and block_quant_ under a Four Over
// Six rule, templated only on the carrier T (float or double). Each tile is
// staged into a contiguous carrier buffer via cpu/block_tile_io.h, so
// block_kernel_fos.cpp instantiates the binary32 carrier once across float32,
// float16 and bfloat16, and block_kernel_f64.cpp instantiates binary64 for
// float64. block_kernel_fos.cpp says how it works.

#include "../common/block_kernels.h"
#include "../common/dispatch.h"
#include "../common/philox.h"
#include "block_tile_io.h"
#include "utils.h" // quant_grain_size
#include <ATen/Parallel.h>
#include <algorithm>
#include <cstring>
#include <memory>

namespace
{
  using namespace mptorch::block;

  template <class T, RoundMode RM, bool IsSigned>
  void pack_tiles_fos(const BlockPackJob &j, const BlockFormatParamsT<T> &p,
                      const BlockCastT<T> &c, uint64_t seed)
  {
    using F = FloatTraits<T>;
    const int64_t per_batch = p.row_tiles * p.n_blocks;
    const int64_t tiles = j.batch * per_batch;
    const int64_t tile_elems = int64_t(p.block_rows) * p.block_size;
    const int64_t grain = std::max<int64_t>(1, mptorch_cpu::quant_grain_size / tile_elems);

    at::parallel_for(0, tiles, grain, [&](int64_t t_begin, int64_t t_end)
    {
      uint8_t buf[256]; // one block row's codes: at most 128 codes of 16 bits
      T out_row[128];
      T row_vals[128];
      std::unique_ptr<T[]> tile_vals;
      T *vals = row_vals;
      // A tile's codes under each candidate scale, row major: on the stack
      // for a tile of at most 128 elements, and otherwise (a 2D tile has up
      // to 16,384) in a buffer this task allocates once.
      uint16_t row_codes[2][128];
      std::unique_ptr<uint16_t[]> tile_codes;
      uint16_t *kept[2] = {row_codes[0], row_codes[1]};
      if (tile_elems > 128)
      {
        tile_vals.reset(new T[static_cast<size_t>(tile_elems)]);
        vals = tile_vals.get();
        tile_codes.reset(new uint16_t[static_cast<size_t>(2 * tile_elems)]);
        kept[0] = tile_codes.get();
        kept[1] = tile_codes.get() + tile_elems;
      }
      for (int64_t t = t_begin; t < t_end; ++t)
      {
        const int64_t b = t / per_batch;
        const int64_t rem = t - b * per_batch;
        const int64_t rt = rem / p.n_blocks;
        const int64_t blk = rem - rt * p.n_blocks;
        const int64_t r0 = rt * p.block_rows, r1 = std::min<int64_t>(r0 + p.block_rows, j.rows);
        const int64_t c0 = blk * p.block_size, c1 = std::min<int64_t>(c0 + p.block_size, j.cols);
        const int64_t ncols = c1 - c0;

        // Load the tile into the carrier buffer and find its largest magnitude
        // (compared as words, with NaNs left out but recorded). Every read of
        // the tile completes here, so in-place block_quant_ is sound.
        typename F::word_t amax = 0;
        bool nan = false;
        mptorch::block_cpu::load_tile_and_amax<T>(j, b, r0, r1, c0, c1, vals, amax, nan);
        TileScale<T> s = tile_scale<T>(block_float<T>(amax), nan, p, c);

        // The tile under both candidate scales, and the second candidate if
        // its error is strictly smaller. `chosen` holds the codes the encode
        // pass writes, when this pass produced them.
        const uint16_t *chosen = nullptr;
        const TileScale<T> low = four_over_six_low<T>(block_float<T>(amax), s, p, c);
        if (low.code != s.code)
        {
          const int amax_exp = block_floor_log2(block_float<T>(amax));
          uint64_t err_six = 0, err_low = 0;
          for (int64_t r = r0; r < r1; ++r)
          {
            const int64_t row_idx = (b * j.rows + r) * j.cols;
            const T *row_in = vals + (r - r0) * ncols;
            uint16_t *row_six = kept[0] + (r - r0) * p.block_size;
            uint16_t *row_low = kept[1] + (r - r0) * p.block_size;
            PhiloxBlock draws;
            int64_t drawn = -1;
            for (int64_t cc = c0; cc < c1; ++cc)
            {
              const T v = row_in[cc - c0];
              typename F::word_t rv = 0;
              if constexpr (RM == RoundMode::SR)
              {
                const int64_t i = row_idx + cc;
                if ((i >> block_draw_shift<T>) != drawn)
                {
                  drawn = i >> block_draw_shift<T>;
                  draws = philox_block(seed, static_cast<uint64_t>(drawn), 0);
                }
                if constexpr (std::is_same_v<T, double>)
                  rv = draws.word64(2 * static_cast<int>(i & 1));
                else
                  rv = draws.word(static_cast<int>(i & 3));
              }
              uint32_t code_six, code_low;
              err_six = add_block_error(
                  err_six, candidate_error_units<T, RM>(v, s, amax_exp, IsSigned, rv, p, c, code_six),
                  c.scale_rounding);
              err_low = add_block_error(
                  err_low, candidate_error_units<T, RM>(v, low, amax_exp, IsSigned, rv, p, c, code_low),
                  c.scale_rounding);
              row_six[cc - c0] = static_cast<uint16_t>(code_six);
              row_low[cc - c0] = static_cast<uint16_t>(code_low);
            }
          }
          chosen = kept[err_low < err_six ? 1 : 0];
          if (err_low < err_six)
            s = low;
        }
        if (!j.quant && p.scale_cols != 0)
          j.scales[(b * p.row_tiles + rt) * p.scale_cols + blk] = static_cast<uint8_t>(s.code);

        for (int64_t r = r0; r < r1; ++r)
        {
          if (!j.quant)
            std::memset(buf, 0, static_cast<size_t>(p.block_bytes));
          const int64_t row_idx = (b * j.rows + r) * j.cols;
          const T *row_in = vals + (r - r0) * ncols;
          const uint16_t *row_chosen = chosen != nullptr ? chosen + (r - r0) * p.block_size : nullptr;
          PhiloxBlock draws;
          int64_t drawn = -1;
          for (int64_t cc = c0; cc < c1; ++cc)
          {
            uint32_t code;
            if (row_chosen != nullptr)
              code = row_chosen[cc - c0];
            else
            {
              const T v = row_in[cc - c0];
              typename F::word_t rv = 0;
              if constexpr (RM == RoundMode::SR)
              {
                const int64_t i = row_idx + cc;
                if ((i >> block_draw_shift<T>) != drawn)
                {
                  drawn = i >> block_draw_shift<T>;
                  draws = philox_block(seed, static_cast<uint64_t>(drawn), 0);
                }
                if constexpr (std::is_same_v<T, double>)
                  rv = draws.word64(2 * static_cast<int>(i & 1));
                else
                  rv = draws.word(static_cast<int>(i & 3));
              }
              const T q = block_cast<T, RM>(scaled_elem(v, s, p), IsSigned, rv, c);
              code = encode_elem(v, q, p, c.elem_overflow);
            }
            if (j.quant)
              out_row[cc - c0] = decode_value<T>(code, s.code, p);
            else
              put_code(buf, cc - c0, code, p.elem_bits);
          }
          if (j.quant)
            mptorch::block_cpu::store_quant_row<T>(j, b, r, c0, c1, out_row);
          else
            std::memcpy(j.data + (b * j.rows + r) * p.row_bytes + blk * p.block_bytes, buf,
                        static_cast<size_t>(p.block_bytes));
        }
      }
    });
  }

  template <class T>
  void pack_fos_by_mode(const BlockPackJob &j, const BlockFormatParamsT<T> &p,
                        const BlockCastT<T> &c, uint64_t seed)
  {
    mptorch::dispatch_round_mode(j.rm, [&](auto rm_c)
    {
      constexpr RoundMode RM = decltype(rm_c)::value;
      if (c.elem_signed)
        pack_tiles_fos<T, RM, true>(j, p, c, seed);
      else
        pack_tiles_fos<T, RM, false>(j, p, c, seed);
    });
  }

} // namespace
