#pragma once

// The drivers of the CUDA scaled quantizers (binaryK_scaled_kernel.cu,
// superfp_scaled_kernel.cu, fixedpoint_scaled_kernel.cu): utils.cuh's
// quant_kernel_all and quant_kernel_all_sr, with each element multiplied by
// its scale before the cast and divided by it after, in the same pass
// (common/scaled_quant_host.h states the operation and the layout). They
// load and store exactly as those kernels do, 16 bytes at a time, and under
// stochastic rounding give element i the random word those kernels give it,
// so a scaled call is bit for bit the elementwise quantizer of the scaled
// tensor.
//
// The multiply and the divide are spelled __fmul_rn / __fdiv_rn (__dmul_rn /
// __ddiv_rn in binary64): under nvcc's default --fmad=true a plain `x * s`
// may be contracted with the cast's first addition into an FMA, which would
// round once where torch's elementwise mul and the quantizer's cast round
// twice, and the _rn intrinsics are never contracted.

#include "../common/bit_helper.h"
#include "../common/compute_scale.h"
#include "quant_kernel.h"
#include "utils.cuh"
#include <cstdint>
#include <math.h>
#include <type_traits>

namespace mptorch_cuda_scaled
{

  using mptorch::quant_cuda::ScaleShape;

  __device__ __forceinline__ float mul_rn(float x, float s) { return __fmul_rn(x, s); }
  __device__ __forceinline__ double mul_rn(double x, double s) { return __dmul_rn(x, s); }
  __device__ __forceinline__ float div_rn(float x, float s) { return __fdiv_rn(x, s); }
  __device__ __forceinline__ double div_rn(double x, double s) { return __ddiv_rn(x, s); }

  // The row and column of one element, from which the scales of the
  // elements after it in a vector follow.
  struct ScaleCursor
  {
    int64_t row;
    uint32_t col;

    __device__ __forceinline__ ScaleCursor(int64_t r, uint32_t c) : row(r), col(c) {}

    __device__ __forceinline__ ScaleCursor(int64_t e, const ScaleShape &l)
        : row(e / l.cols), col(static_cast<uint32_t>(e - (e / l.cols) * l.cols)) {}

    // The index of the scale of the element `lane` places after this one.
    __device__ __forceinline__ int64_t index(int lane, const ScaleShape &l) const
    {
      uint32_t c = col + static_cast<uint32_t>(lane);
      int64_t r = row;
      while (c >= l.cols32)
      {
        c -= l.cols32;
        ++r;
      }
      return r * l.per_row + c / l.block;
    }
  };

  // o[i] = quant.scaled(a[i], s) for every element, where s is element i's
  // scale: the tensor's one scale when Single, and otherwise its row's and
  // block's. `quant.scaled(x, s)` takes and returns carrier values.
  template <typename scalar_t, bool Single, class Quant>
  __global__ __launch_bounds__(256, 2) void scaled_quant_kernel_all(
      const scalar_t *a, scalar_t *o, int64_t size, const carrier_t<scalar_t> *s, ScaleShape l,
      Quant quant)
  {
    using T = carrier_t<scalar_t>;
    constexpr int vec_elems = SIMDTraits<scalar_t>::vec_elems;
    const int64_t vec_size = size / vec_elems;
    const int64_t rem_size = size % vec_elems;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const T s0 = s[0];

    for (int64_t i = idx; i < vec_size; i += stride)
    {
      int4 in_i4 = reinterpret_cast<const int4 *>(a)[i];
      float4 in = reinterpret_cast<const float4 &>(in_i4);
      float4 out;
      if constexpr (Single)
      {
        out = SIMDTraits<scalar_t>::process(in, [&](T val, int /*lane*/)
                                            { return quant.scaled(val, s0); });
      }
      else
      {
        const ScaleCursor c(i * vec_elems, l);
        out = SIMDTraits<scalar_t>::process(in, [&](T val, int lane)
                                            { return quant.scaled(val, s[c.index(lane, l)]); });
      }
      reinterpret_cast<int4 *>(o)[i] = reinterpret_cast<const int4 &>(out);
    }

    if (idx < rem_size)
    {
      const int64_t e = vec_size * vec_elems + idx;
      T sv = s0;
      if constexpr (!Single)
        sv = s[ScaleCursor(e, l).index(0, l)];
      o[e] = static_cast<scalar_t>(quant.scaled(static_cast<T>(a[e]), sv));
    }
  }

  // The RoundMode::SR twin, with quant_kernel_all_sr's random words:
  // element j takes word j & 3 of Philox block j >> 2 of the launch's (seed,
  // offset), and a float64 element words 2 * (j & 1) and the next of block
  // j >> 1. `quant.scaled_sr(x, s, word)` rounds stochastically.
  template <typename scalar_t, bool Single, class Quant>
  __global__ __launch_bounds__(256, 2) void scaled_quant_kernel_all_sr(
      const scalar_t *a, scalar_t *o, int64_t size, const carrier_t<scalar_t> *s, ScaleShape l,
      Quant quant, at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    constexpr int vec_elems = SIMDTraits<scalar_t>::vec_elems;
    const int64_t vec_size = size / vec_elems;
    const int64_t rem_size = size % vec_elems;
    auto seeds = at::cuda::philox::unpack(rng_args);
    const uint64_t seed = std::get<0>(seeds);
    const uint64_t offset = std::get<1>(seeds);
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const T s0 = s[0];

    for (int64_t i = idx; i < vec_size; i += stride)
    {
      int4 in_i4 = reinterpret_cast<const int4 *>(a)[i];
      float4 in = reinterpret_cast<const float4 &>(in_i4);
      const int64_t base = i * vec_elems;
      ScaleCursor c(int64_t(0), 0u);
      if constexpr (!Single)
        c = ScaleCursor(base, l);
      auto scale_of = [&](int lane) -> T
      {
        if constexpr (Single)
          return s0;
        else
          return s[c.index(lane, l)];
      };
      float4 out;
      if constexpr (std::is_same_v<scalar_t, double>)
      {
        PhiloxBlock b0 = philox_block(seed, (uint64_t)i, offset);
        out = SIMDTraits<scalar_t>::process(in, [&](double val, int lane)
                                            { return quant.scaled_sr(val, scale_of(lane), b0.word64(2 * lane)); });
      }
      else
      {
        const uint64_t blk = (uint64_t)(base >> 2);
        PhiloxBlock b0 = philox_block(seed, blk, offset);
        PhiloxBlock b1;
        if constexpr (vec_elems > 4)
          b1 = philox_block(seed, blk + 1, offset);
        out = SIMDTraits<scalar_t>::process(in, [&](float val, int lane)
                                            {
          const int w = (int)((base + lane) & 3);
          uint32_t rv;
          if constexpr (vec_elems > 4)
            rv = (lane < 4) ? b0.word(w) : b1.word(w);
          else
            rv = b0.word(w);
          return quant.scaled_sr(val, scale_of(lane), rv); });
      }
      reinterpret_cast<int4 *>(o)[i] = reinterpret_cast<const int4 &>(out);
    }

    if (idx < rem_size)
    {
      const int64_t e = vec_size * vec_elems + idx;
      T sv = s0;
      if constexpr (!Single)
        sv = s[ScaleCursor(e, l).index(0, l)];
      if constexpr (std::is_same_v<scalar_t, double>)
      {
        PhiloxBlock b = philox_block(seed, (uint64_t)(e >> 1), offset);
        o[e] = static_cast<scalar_t>(
            quant.scaled_sr(static_cast<T>(a[e]), sv, b.word64(2 * (int)(e & 1))));
      }
      else
      {
        PhiloxBlock b = philox_block(seed, (uint64_t)(e >> 2), offset);
        o[e] = static_cast<scalar_t>(quant.scaled_sr(static_cast<T>(a[e]), sv, b.word((int)(e & 3))));
      }
    }
  }

  // Launch the deterministic kernel for `quant` over a contiguous, 16-byte
  // aligned `a`, on `stream`.
  template <typename scalar_t, class Quant>
  void launch_scaled(const scalar_t *a, scalar_t *o, int64_t size, const carrier_t<scalar_t> *s,
                     ScaleShape l, bool single, Quant quant, cudaStream_t stream)
  {
    constexpr int BLOCK_SIZE = 256;
    constexpr int64_t vec_elems = SIMDTraits<scalar_t>::vec_elems;
    const int grid = grid_for(std::max(size / vec_elems, size % vec_elems), BLOCK_SIZE);
    if (single)
      scaled_quant_kernel_all<scalar_t, true><<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, s, l, quant);
    else
      scaled_quant_kernel_all<scalar_t, false><<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, s, l, quant);
  }

  // Launch the RoundMode::SR kernel on `stream` with pre-drawn `rng_args`.
  template <typename scalar_t, class Quant>
  void launch_scaled_sr(const scalar_t *a, scalar_t *o, int64_t size, const carrier_t<scalar_t> *s,
                        ScaleShape l, bool single, Quant quant, cudaStream_t stream,
                        at::PhiloxCudaState rng_args)
  {
    constexpr int BLOCK_SIZE = 256;
    constexpr int64_t vec_elems = SIMDTraits<scalar_t>::vec_elems;
    const int grid = grid_for(std::max(size / vec_elems, size % vec_elems), BLOCK_SIZE);
    if (single)
      scaled_quant_kernel_all_sr<scalar_t, true>
          <<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, s, l, quant, rng_args);
    else
      scaled_quant_kernel_all_sr<scalar_t, false>
          <<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, s, l, quant, rng_args);
  }

  // --- 1-pass fused rowwise / blockwise scale + quantize --------------------

  template <typename T>
  struct OnePassScaleParams
  {
    T target;
    T margin_denom;
    T eps;
    bool has_margin;
    bool pow2;
  };

  template <typename T>
  inline OnePassScaleParams<T> make_onepass_params(double target_d, int64_t margin, double eps_d,
                                                   bool pow2)
  {
    const bool has_margin = margin != 0;
    return OnePassScaleParams<T>{static_cast<T>(target_d),
                                 has_margin ? mptorch::margin_power_of_two<T>(margin) : T(1),
                                 static_cast<T>(eps_d), has_margin, pow2};
  }

  __device__ __forceinline__ float abs_c(float x) { return fabsf(x); }
  __device__ __forceinline__ double abs_c(double x) { return fabs(x); }

  template <typename T>
  __device__ __forceinline__ T max_nan(T a, T b)
  {
    if (isnan(a))
      return a;
    if (isnan(b))
      return b;
    return a > b ? a : b;
  }

  template <typename T, int Width>
  __device__ __forceinline__ T subwarp_max_nan(T v, unsigned mask = 0xffffffffu)
  {
#pragma unroll
    for (int offset = Width >> 1; offset >= 1; offset >>= 1)
      v = max_nan(v, __shfl_xor_sync(mask, v, offset, Width));
    return v;
  }

  template <typename scalar_t, bool IsSR, class Quant>
  __device__ __forceinline__ scalar_t apply_onepass(carrier_t<scalar_t> v, carrier_t<scalar_t> s,
                                                    int64_t linear_idx, const Quant &quant,
                                                    uint64_t seed, uint64_t offset)
  {
    if constexpr (!IsSR)
    {
      return static_cast<scalar_t>(quant.scaled(v, s));
    }
    else if constexpr (std::is_same_v<scalar_t, double>)
    {
      PhiloxBlock b = philox_block(seed, static_cast<uint64_t>(linear_idx >> 1), offset);
      return static_cast<scalar_t>(
          quant.scaled_sr(v, s, b.word64(2 * static_cast<int>(linear_idx & 1))));
    }
    else
    {
      PhiloxBlock b = philox_block(seed, static_cast<uint64_t>(linear_idx >> 2), offset);
      return static_cast<scalar_t>(
          quant.scaled_sr(v, s, b.word(static_cast<int>(linear_idx & 3))));
    }
  }

  // Rowwise 1-pass (cols <= 128): 1 warp per row, 8 rows per 256-thread CTA,
  // caching row elements in dynamic shared memory (<= 8 KB) so DRAM is read
  // once without unrolling the cast body.
  template <typename scalar_t, bool IsSR, class Quant>
  __global__ __launch_bounds__(256, 2) void scaled_1pass_row_warp_kernel(
      const scalar_t *__restrict__ a, scalar_t *__restrict__ o, int64_t rows, int64_t cols,
      OnePassScaleParams<carrier_t<scalar_t>> sp, Quant quant, at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    extern __shared__ __align__(8) unsigned char smem_raw[];
    T *row_buf = reinterpret_cast<T *>(smem_raw);
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    if (row >= rows)
      return;

    uint64_t seed = 0, offset = 0;
    if constexpr (IsSR)
    {
      auto seeds = at::cuda::philox::unpack(rng_args);
      seed = std::get<0>(seeds);
      offset = std::get<1>(seeds);
    }

    const int64_t base = row * cols;
    T *my_buf = row_buf + warp_in_cta * cols;
    T amax = T(0);
    for (int64_t col = lane; col < cols; col += 32)
    {
      const T v = static_cast<T>(a[base + col]);
      my_buf[col] = v;
      amax = max_nan(amax, abs_c(v));
    }
    amax = subwarp_max_nan<T, 32>(amax);
    T s = T(1);
    if (lane == 0)
      s = mptorch::compute_scale_elem<T>(amax, sp.target, sp.has_margin, sp.margin_denom, sp.eps,
                                         sp.pow2);
    s = __shfl_sync(0xffffffffu, s, 0);

    for (int64_t col = lane; col < cols; col += 32)
    {
      o[base + col] =
          apply_onepass<scalar_t, IsSR>(my_buf[col], s, base + col, quant, seed, offset);
    }
  }

  // Rowwise 1-pass (128 < cols <= 4096 fp32 / 2048 fp64): 1 CTA of 256 threads
  // per row, caching the row in dynamic shared memory (<= 16 KB).
  template <typename scalar_t, bool IsSR, class Quant>
  __global__ __launch_bounds__(256, 2) void scaled_1pass_row_cta_kernel(
      const scalar_t *__restrict__ a, scalar_t *__restrict__ o, int64_t rows, int64_t cols,
      OnePassScaleParams<carrier_t<scalar_t>> sp, Quant quant, at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    extern __shared__ __align__(8) unsigned char smem_raw[];
    T *row_buf = reinterpret_cast<T *>(smem_raw);
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows)
      return;

    uint64_t seed = 0, offset = 0;
    if constexpr (IsSR)
    {
      auto seeds = at::cuda::philox::unpack(rng_args);
      seed = std::get<0>(seeds);
      offset = std::get<1>(seeds);
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t base = row * cols;

    T amax = T(0);
    for (int64_t col = tid; col < cols; col += 256)
    {
      const T v = static_cast<T>(a[base + col]);
      row_buf[col] = v;
      amax = max_nan(amax, abs_c(v));
    }
    amax = subwarp_max_nan<T, 32>(amax);
    __shared__ T smem[8];
    if (lane == 0)
      smem[warp] = amax;
    __syncthreads();
    if (warp == 0)
    {
      T bmax = (lane < 8) ? smem[lane] : T(0);
      bmax = subwarp_max_nan<T, 8>(bmax);
      if (lane == 0)
        smem[0] = mptorch::compute_scale_elem<T>(bmax, sp.target, sp.has_margin, sp.margin_denom,
                                                 sp.eps, sp.pow2);
    }
    __syncthreads();
    const T s = smem[0];

    for (int64_t col = tid; col < cols; col += 256)
    {
      o[base + col] =
          apply_onepass<scalar_t, IsSR>(row_buf[col], s, base + col, quant, seed, offset);
    }
  }

  // Rowwise single-launch wide kernel (4096 < cols <= 65536 fp32,
  // 2048 < cols <= 16384 fp64): 512 threads per row with zero dynamic shared
  // memory, eliminating the separate amax/scale kernels and scale DRAM buffer
  // while keeping rows L2-resident between sweeps.
  template <typename scalar_t, bool IsSR, class Quant>
  __global__ __launch_bounds__(512, 2) void scaled_1pass_row_wide_kernel(
      const scalar_t *__restrict__ a, scalar_t *__restrict__ o, int64_t rows, int64_t cols,
      OnePassScaleParams<carrier_t<scalar_t>> sp, Quant quant, at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows)
      return;

    uint64_t seed = 0, offset = 0;
    if constexpr (IsSR)
    {
      auto seeds = at::cuda::philox::unpack(rng_args);
      seed = std::get<0>(seeds);
      offset = std::get<1>(seeds);
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t base = row * cols;

    T amax = T(0);
    for (int64_t col = tid; col < cols; col += 512)
      amax = max_nan(amax, abs_c(static_cast<T>(a[base + col])));
    amax = subwarp_max_nan<T, 32>(amax);
    __shared__ T smem[16];
    if (lane == 0)
      smem[warp] = amax;
    __syncthreads();
    if (warp == 0)
    {
      T bmax = (lane < 16) ? smem[lane] : T(0);
      bmax = subwarp_max_nan<T, 16>(bmax);
      if (lane == 0)
        smem[0] = mptorch::compute_scale_elem<T>(bmax, sp.target, sp.has_margin, sp.margin_denom,
                                                 sp.eps, sp.pow2);
    }
    __syncthreads();
    const T s = smem[0];

    for (int64_t col = tid; col < cols; col += 512)
    {
      const T v = static_cast<T>(a[base + col]);
      o[base + col] = apply_onepass<scalar_t, IsSR>(v, s, base + col, quant, seed, offset);
    }
  }

  // Blockwise 1-pass (1 <= block_size <= 256): 1 warp per (row, block), 8 blocks
  // per 256-thread CTA. For block_size <= 32, each lane holds its element in a
  // register with zero shared memory; for 32 < block_size <= 256, dynamic shared
  // memory (<= 16 KB) holds each warp's block so DRAM is read once.
  template <typename scalar_t, bool IsSR, class Quant>
  __global__ __launch_bounds__(256, 2) void scaled_1pass_block_kernel(
      const scalar_t *__restrict__ a, scalar_t *__restrict__ o, int64_t rows, int64_t cols,
      int64_t block_size, int64_t per_row, OnePassScaleParams<carrier_t<scalar_t>> sp, Quant quant,
      at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    extern __shared__ __align__(8) unsigned char smem_raw[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_blocks = rows * per_row;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    if (b_idx >= total_blocks)
      return;

    uint64_t seed = 0, offset = 0;
    if constexpr (IsSR)
    {
      auto seeds = at::cuda::philox::unpack(rng_args);
      seed = std::get<0>(seeds);
      offset = std::get<1>(seeds);
    }

    const int64_t row = b_idx / per_row;
    const int64_t blk = b_idx - row * per_row;
    const int64_t col0 = blk * block_size;
    const int64_t blk_len = (col0 + block_size <= cols) ? block_size : (cols - col0);
    const int64_t base = row * cols + col0;

    if (block_size <= 32)
    {
      T v = T(0);
      T amax = T(0);
      if (lane < blk_len)
      {
        v = static_cast<T>(a[base + lane]);
        amax = abs_c(v);
      }
      amax = subwarp_max_nan<T, 32>(amax);
      T s = T(1);
      if (lane == 0)
        s = mptorch::compute_scale_elem<T>(amax, sp.target, sp.has_margin, sp.margin_denom, sp.eps,
                                           sp.pow2);
      s = __shfl_sync(0xffffffffu, s, 0);
      if (lane < blk_len)
        o[base + lane] = apply_onepass<scalar_t, IsSR>(v, s, base + lane, quant, seed, offset);
      return;
    }

    T *my_buf = reinterpret_cast<T *>(smem_raw) + warp_in_cta * block_size;
    T amax = T(0);
    for (int64_t c = lane; c < blk_len; c += 32)
    {
      const T v = static_cast<T>(a[base + c]);
      my_buf[c] = v;
      amax = max_nan(amax, abs_c(v));
    }
    amax = subwarp_max_nan<T, 32>(amax);
    T s = T(1);
    if (lane == 0)
      s = mptorch::compute_scale_elem<T>(amax, sp.target, sp.has_margin, sp.margin_denom, sp.eps,
                                         sp.pow2);
    s = __shfl_sync(0xffffffffu, s, 0);

    for (int64_t c = lane; c < blk_len; c += 32)
    {
      o[base + c] = apply_onepass<scalar_t, IsSR>(my_buf[c], s, base + c, quant, seed, offset);
    }
  }

  template <typename scalar_t, bool IsSR, class Quant>
  void launch_scaled_1pass_impl(const scalar_t *a, scalar_t *o, int64_t rows, int64_t cols,
                                int64_t block_size, double target, int64_t margin, double eps,
                                bool pow2, Quant quant, cudaStream_t stream,
                                at::PhiloxCudaState rng_args)
  {
    using T = carrier_t<scalar_t>;
    const OnePassScaleParams<T> sp = make_onepass_params<T>(target, margin, eps, pow2);
    if (block_size == 0)
    {
      if (cols <= 128)
      {
        const int grid = static_cast<int>((rows + 7) / 8);
        const size_t smem = static_cast<size_t>(8 * cols) * sizeof(T);
        scaled_1pass_row_warp_kernel<scalar_t, IsSR>
            <<<grid, 256, smem, stream>>>(a, o, rows, cols, sp, quant, rng_args);
      }
      else if (cols <= (std::is_same_v<T, double> ? 2048 : 4096))
      {
        const size_t smem = static_cast<size_t>(cols) * sizeof(T);
        scaled_1pass_row_cta_kernel<scalar_t, IsSR>
            <<<static_cast<int>(rows), 256, smem, stream>>>(a, o, rows, cols, sp, quant, rng_args);
      }
      else
      {
        scaled_1pass_row_wide_kernel<scalar_t, IsSR>
            <<<static_cast<int>(rows), 512, 0, stream>>>(a, o, rows, cols, sp, quant, rng_args);
      }
    }
    else
    {
      const int64_t per_row = (cols + block_size - 1) / block_size;
      const int64_t total_blocks = rows * per_row;
      const int grid = static_cast<int>((total_blocks + 7) / 8);
      const size_t smem =
          (block_size <= 32) ? 0 : static_cast<size_t>(8 * block_size) * sizeof(T);
      scaled_1pass_block_kernel<scalar_t, IsSR><<<grid, 256, smem, stream>>>(
          a, o, rows, cols, block_size, per_row, sp, quant, rng_args);
    }
  }

  template <typename scalar_t, class Quant>
  void launch_scaled_1pass(const scalar_t *a, scalar_t *o, int64_t rows, int64_t cols,
                           int64_t block_size, double target, int64_t margin, double eps,
                           bool pow2, Quant quant, cudaStream_t stream)
  {
    launch_scaled_1pass_impl<scalar_t, false>(a, o, rows, cols, block_size, target, margin, eps,
                                              pow2, quant, stream, at::PhiloxCudaState{});
  }

  template <typename scalar_t, class Quant>
  void launch_scaled_1pass_sr(const scalar_t *a, scalar_t *o, int64_t rows, int64_t cols,
                              int64_t block_size, double target, int64_t margin, double eps,
                              bool pow2, Quant quant, cudaStream_t stream,
                              at::PhiloxCudaState rng_args)
  {
    launch_scaled_1pass_impl<scalar_t, true>(a, o, rows, cols, block_size, target, margin, eps,
                                             pow2, quant, stream, rng_args);
  }

} // namespace mptorch_cuda_scaled
