#pragma once

// The CUDA kernels of the elementwise block ops, as templates on the carrier
// T they round in (float or double): storage dtype conversion (float32,
// float16, bfloat16 for the binary32 carrier) switches on the warp-uniform
// j.dt field in load_as / store_from so each carrier instantiates once rather
// than once per storage dtype. block_kernel.cu instantiates the non-FOS
// binary32 kernels, block_kernel_fos.cu the binary32 Four Over Six kernels,
// and block_kernel_f64.cu the binary64 kernels (left out under
// MPTORCH_NO_FP64).

#include "block_kernel.h"
#include "../common/philox.h"
#include <ATen/cuda/PhiloxUtils.cuh>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace mptorch::block_cuda
{
    using namespace mptorch::block;

    namespace
    {
        constexpr int THREADS = 256;
        constexpr int WARPS = THREADS / 32;
        // A pass of a thread block stages four codes per thread: a group of G
        // lanes holds a block of 4 G codes (a block of 2 is one lane's two).
        constexpr int MAX_CODES = THREADS * 4;
        constexpr int64_t MAX_GRID = int64_t(1) << 20;

        template <class T>
        __device__ __forceinline__ T load_as(const void *x, int64_t i, mptorch::GemmDtype dt)
        {
            if constexpr (std::is_same_v<T, double>)
                return static_cast<const double *>(x)[i];
            else
            {
                switch (dt)
                {
                case mptorch::GemmDtype::Half:
                    return static_cast<float>(static_cast<const c10::Half *>(x)[i]);
                case mptorch::GemmDtype::BFloat16:
                    return static_cast<float>(static_cast<const c10::BFloat16 *>(x)[i]);
                default:
                    return static_cast<const float *>(x)[i];
                }
            }
        }

        template <class T>
        __device__ __forceinline__ void store_from(void *o, int64_t i, T v, mptorch::GemmDtype dt)
        {
            if constexpr (std::is_same_v<T, double>)
                static_cast<double *>(o)[i] = v;
            else
            {
                switch (dt)
                {
                case mptorch::GemmDtype::Half:
                    static_cast<c10::Half *>(o)[i] = static_cast<c10::Half>(v);
                    return;
                case mptorch::GemmDtype::BFloat16:
                    static_cast<c10::BFloat16 *>(o)[i] = static_cast<c10::BFloat16>(v);
                    return;
                default:
                    static_cast<float *>(o)[i] = v;
                    return;
                }
            }
        }

        // What a lane knows of its group: its index in the group, the group's
        // width G, and the number E of elements each lane takes.
        struct Group
        {
            int gl;
            int G;
            int E;
        };

        template <class T>
        __device__ __forceinline__ Group group_of(const BlockFormatParamsT<T> &p)
        {
            Group g;
            g.G = p.block_size >= 4 ? p.block_size / 4 : 1;
            g.E = p.block_size / g.G;
            g.gl = static_cast<int>(threadIdx.x % 32) % g.G;
            return g;
        }

        // Reduces the largest magnitude among the lanes' words, and whether
        // any of them is a NaN, over a group of G lanes (G is a power of two,
        // and the groups are aligned in the warp). Every lane of the warp
        // takes part.
        template <class W>
        __device__ __forceinline__ void reduce_group(W &amax, bool &nan, int G)
        {
            unsigned n = nan ? 1u : 0u;
            for (int off = G / 2; off > 0; off >>= 1)
            {
                const W other = __shfl_xor_sync(0xffffffffu, amax, off);
                amax = other > amax ? other : amax;
                n |= __shfl_xor_sync(0xffffffffu, n, off);
            }
            nan = n != 0;
        }

        // The Four Over Six choice for one row segment (a 1D block), made by
        // its group. `six` is tile_scale's candidate, the same in every lane
        // of the group, as is the second candidate. Each lane adds up its
        // elements' errors under both, in the fixed-point arithmetic of
        // common/block_decode.h, with the random draws encode_segment will
        // give them; the group reduces the sums by shuffles, which every lane
        // of the warp takes part in, and takes the second candidate if its
        // error is strictly smaller. The errors are integers, so the choice is
        // the CPU's whatever the order of the sum.
        template <class T, RoundMode RM>
        __device__ __forceinline__ TileScale<T> four_over_six(const BlockPackJob &j, const BlockFormatParamsT<T> &p,
                                                              const BlockCastT<T> &c, const TileScale<T> &six,
                                                              typename FloatTraits<T>::word_t amax, uint64_t seed,
                                                              uint64_t offset, bool live, int64_t b, int64_t r,
                                                              int64_t blk, const Group &g, const T *v)
        {
            const T a = block_float<T>(amax);
            const TileScale<T> low = four_over_six_low<T>(a, six, p, c);
            uint64_t err_six = 0, err_low = 0;
            if (live && low.code != six.code)
            {
                const int amax_exp = block_floor_log2(a);
                const int64_t row_idx = (b * j.rows + r) * j.cols;
                for (int e = 0; e < g.E; ++e)
                {
                    const int64_t cc = blk * p.block_size + g.gl + e * g.G;
                    if (cc >= j.cols)
                        continue;
                    typename FloatTraits<T>::word_t rv = 0;
                    if constexpr (RM == RoundMode::SR)
                    {
                        const int64_t idx = row_idx + cc;
                        if constexpr (std::is_same_v<T, double>)
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 1), offset).word64(2 * static_cast<int>(idx & 1));
                        else
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 2), offset).word(static_cast<int>(idx & 3));
                    }
                    uint32_t code; // encode_segment casts again under the chosen scale
                    err_six = add_block_error(
                        err_six, candidate_error_units<T, RM>(v[e], six, amax_exp, c.elem_signed, rv, p, c, code),
                        c.scale_rounding);
                    err_low = add_block_error(
                        err_low, candidate_error_units<T, RM>(v[e], low, amax_exp, c.elem_signed, rv, p, c, code),
                        c.scale_rounding);
                }
            }
            for (int off = g.G / 2; off > 0; off >>= 1)
            {
                const uint64_t other_six = __shfl_xor_sync(0xffffffffu, err_six, off);
                const uint64_t other_low = __shfl_xor_sync(0xffffffffu, err_low, off);
                err_six = merge_block_error(err_six, other_six, c.scale_rounding);
                err_low = merge_block_error(err_low, other_low, c.scale_rounding);
            }
            return err_low < err_six ? low : six;
        }

        // The Four Over Six choice for a whole 2D tile, made by its thread
        // block between the amax pass and the encode pass of
        // block_pack_tile_kernel. `six` is tile_scale's candidate, the same in
        // every thread, as is the second candidate. Each thread adds up the
        // errors of the elements it took in the amax pass, under both
        // candidates and with the random draws encode_segment will give them;
        // each warp reduces its sums by shuffles, the warps combine theirs
        // through shared memory, and every thread makes the same choice. The
        // reduction and its barrier run whether or not the two candidates
        // differ, so no thread ever skips a barrier. The errors are integers,
        // so the choice is the CPU's whatever the order of the sum, and for a
        // square tile it does not depend on the axis the tile is packed along.
        // The pass only reads, which keeps the in-place quantizer sound. Its
        // shared-memory slots are declared here, so the kernel of any other
        // rule has none.
        template <class T, RoundMode RM>
        __device__ __forceinline__ TileScale<T> four_over_six_tile(
            const BlockPackJob &j, const BlockFormatParamsT<T> &p, const BlockCastT<T> &c, const TileScale<T> &six,
            typename FloatTraits<T>::word_t amax, uint64_t seed, uint64_t offset, int64_t b, int64_t r0, int64_t c0,
            int64_t nrows, int64_t ncols, int tile_elems, int threads, int warps)
        {
            __shared__ uint64_t warp_err_six[WARPS];
            __shared__ uint64_t warp_err_low[WARPS];
            const T a = block_float<T>(amax);
            const TileScale<T> low = four_over_six_low<T>(a, six, p, c);
            uint64_t err_six = 0, err_low = 0;
            if (low.code != six.code)
            {
                const int amax_exp = block_floor_log2(a);
                for (int i = threadIdx.x; i < tile_elems; i += threads)
                {
                    const int rr = i >> p.log2_block_size;
                    const int cc = i & (p.block_size - 1);
                    if (rr >= nrows || cc >= ncols)
                        continue;
                    const T v =
                        load_as<T>(j.x, b * j.xs0 + (r0 + rr) * j.xs1 + (c0 + cc) * j.xs2, j.dt);
                    typename FloatTraits<T>::word_t rv = 0;
                    if constexpr (RM == RoundMode::SR)
                    {
                        const int64_t idx = (b * j.rows + r0 + rr) * j.cols + c0 + cc;
                        if constexpr (std::is_same_v<T, double>)
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 1), offset).word64(2 * static_cast<int>(idx & 1));
                        else
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 2), offset).word(static_cast<int>(idx & 3));
                    }
                    uint32_t code; // encode_segment casts again under the chosen scale
                    err_six = add_block_error(
                        err_six, candidate_error_units<T, RM>(v, six, amax_exp, c.elem_signed, rv, p, c, code),
                        c.scale_rounding);
                    err_low = add_block_error(
                        err_low, candidate_error_units<T, RM>(v, low, amax_exp, c.elem_signed, rv, p, c, code),
                        c.scale_rounding);
                }
            }
            for (int off = 16; off > 0; off >>= 1)
            {
                const uint64_t other_six = __shfl_xor_sync(0xffffffffu, err_six, off);
                const uint64_t other_low = __shfl_xor_sync(0xffffffffu, err_low, off);
                err_six = merge_block_error(err_six, other_six, c.scale_rounding);
                err_low = merge_block_error(err_low, other_low, c.scale_rounding);
            }
            if (threadIdx.x % 32 == 0)
            {
                warp_err_six[threadIdx.x / 32] = err_six;
                warp_err_low[threadIdx.x / 32] = err_low;
            }
            __syncthreads();
            err_six = 0;
            err_low = 0;
            for (int w = 0; w < warps; ++w)
            {
                err_six = merge_block_error(err_six, warp_err_six[w], c.scale_rounding);
                err_low = merge_block_error(err_low, warp_err_low[w], c.scale_rounding);
            }
            return err_low < err_six ? low : six;
        }

        // Encodes one row segment, by its group: the E elements `v` that a
        // lane loaded (columns past the row's end are not elements), their
        // codes, and then either the decoded values written back (quantize)
        // or the block's bytes (pack). `codes` is the group's staging area in
        // shared memory.
        template <class T, RoundMode RM>
        __device__ __forceinline__ void encode_segment(const BlockPackJob &j, const BlockFormatParamsT<T> &p,
                                                       const BlockCastT<T> &c, const TileScale<T> &s,
                                                       uint64_t seed, uint64_t offset, bool live, int64_t b,
                                                       int64_t r, int64_t blk, const Group &g, const T *v,
                                                       uint16_t *codes)
        {
            const int64_t row_idx = (b * j.rows + r) * j.cols;
            for (int e = 0; e < g.E; ++e)
            {
                const int i = g.gl + e * g.G;
                const int64_t cc = blk * p.block_size + i;
                uint32_t code = 0;
                if (live && cc < j.cols)
                {
                    typename FloatTraits<T>::word_t rv = 0;
                    if constexpr (RM == RoundMode::SR)
                    {
                        const int64_t idx = row_idx + cc;
                        if constexpr (std::is_same_v<T, double>)
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 1), offset).word64(2 * static_cast<int>(idx & 1));
                        else
                            rv = philox_block(seed, static_cast<uint64_t>(idx >> 2), offset).word(static_cast<int>(idx & 3));
                    }
                    const T q = block_cast<T, RM>(scaled_elem(v[e], s, p), c.elem_signed, rv, c);
                    code = encode_elem(v[e], q, p, c.elem_overflow);
                    if (j.quant)
                        store_from<T>(j.o, b * j.os0 + r * j.os1 + cc * j.os2,
                                      decode_value<T>(code, s.code, p), j.dt);
                }
                if (!j.quant)
                    codes[i] = static_cast<uint16_t>(code);
            }
            if (!j.quant)
            {
                __syncwarp();
                if (live)
                {
                    uint8_t *dst = j.data + (b * j.rows + r) * p.row_bytes + blk * p.block_bytes;
                    for (int jb = g.gl; jb < p.block_bytes; jb += g.G)
                        dst[jb] = assemble_byte(codes, jb, p.elem_bits);
                }
                __syncwarp();
            }
        }

        // FOS is true for a Four Over Six rule's launch, the only one that
        // chooses between two scales. It is a template parameter rather than a
        // test of c.scale_rounding, so the kernel that every other rule runs
        // contains none of that code (the lane layout above was tuned to that
        // kernel's register use).
        template <class T, RoundMode RM, bool FOS>
        __global__ __launch_bounds__(THREADS) void block_pack_kernel(BlockPackJob j, BlockFormatParamsT<T> p,
                                                                     BlockCastT<T> c, at::PhiloxCudaState rng)
        {
            __shared__ uint16_t codes_sh[MAX_CODES];
            uint64_t seed = 0, offset = 0;
            if constexpr (RM == RoundMode::SR)
            {
                auto seeds = at::cuda::philox::unpack(rng);
                seed = std::get<0>(seeds);
                offset = std::get<1>(seeds);
            }
            const Group g = group_of(p);
            const int groups_per_warp = 32 / g.G;
            const int my_group = static_cast<int>(threadIdx.x / 32) * groups_per_warp +
                                 static_cast<int>(threadIdx.x % 32) / g.G;
            const int64_t groups_per_cta = int64_t(WARPS) * groups_per_warp;
            uint16_t *codes = codes_sh + my_group * p.block_size;
            const int64_t segs = j.batch * j.rows * p.n_blocks;

            // The loop bound is the same for the whole thread block, so every
            // lane of a warp runs every iteration and every shuffle.
            for (int64_t base = int64_t(blockIdx.x) * groups_per_cta; base < segs;
                 base += int64_t(gridDim.x) * groups_per_cta)
            {
                const int64_t seg = base + my_group;
                const bool live = seg < segs;
                int64_t row_g = 0, blk = 0, b = 0, r = 0;
                if (live && j.fast)
                {
                    int32_t q, rem;
                    j.by_blocks.divmod(static_cast<int32_t>(seg), q, rem);
                    row_g = q;
                    blk = rem;
                    j.by_rows.divmod(q, q, rem);
                    b = q;
                    r = rem;
                }
                else if (live)
                {
                    row_g = seg / p.n_blocks;
                    blk = seg - row_g * p.n_blocks;
                    b = row_g / j.rows;
                    r = row_g - b * j.rows;
                }

                T v[4];
                typename FloatTraits<T>::word_t amax = 0;
                bool nan = false;
                for (int e = 0; e < g.E; ++e)
                {
                    const int64_t cc = blk * p.block_size + g.gl + e * g.G;
                    v[e] = (live && cc < j.cols) ? load_as<T>(j.x, b * j.xs0 + r * j.xs1 + cc * j.xs2, j.dt)
                                                 : T(0);
                    const typename FloatTraits<T>::word_t w = block_word(v[e]) & FloatTraits<T>::ABS_MASK;
                    if (w > FloatTraits<T>::INF_BITS)
                        nan = true;
                    else if (w > amax)
                        amax = w;
                }
                reduce_group(amax, nan, g.G);
                TileScale<T> s = tile_scale<T>(block_float<T>(amax), nan, p, c);
                if constexpr (FOS)
                    s = four_over_six<T, RM>(j, p, c, s, amax, seed, offset, live, b, r, blk, g, v);
                encode_segment<T, RM>(j, p, c, s, seed, offset, live, b, r, blk, g, v, codes);
                if (!j.quant && live && g.gl == 0 && p.scale_cols != 0)
                    j.scales[(b * p.row_tiles + r) * p.scale_cols + blk] = static_cast<uint8_t>(s.code);
            }
        }

        // FOS as in block_pack_kernel: true for a Four Over Six rule's launch.
        template <class T, RoundMode RM, bool FOS>
        __global__ __launch_bounds__(THREADS) void block_pack_tile_kernel(BlockPackJob j, BlockFormatParamsT<T> p,
                                                                          BlockCastT<T> c, at::PhiloxCudaState rng)
        {
            __shared__ uint16_t codes_sh[MAX_CODES];
            __shared__ typename FloatTraits<T>::word_t warp_amax[WARPS];
            __shared__ uint32_t warp_nan[WARPS];
            uint64_t seed = 0, offset = 0;
            if constexpr (RM == RoundMode::SR)
            {
                auto seeds = at::cuda::philox::unpack(rng);
                seed = std::get<0>(seeds);
                offset = std::get<1>(seeds);
            }
            // The thread block is sized to the tile (launch_pack_as): four
            // elements per thread, between one warp and THREADS threads.
            const int threads = static_cast<int>(blockDim.x);
            const int warps = threads / 32;
            const Group g = group_of(p);
            const int groups_per_warp = 32 / g.G;
            const int my_group = static_cast<int>(threadIdx.x / 32) * groups_per_warp +
                                 static_cast<int>(threadIdx.x % 32) / g.G;
            const int groups_per_cta = warps * groups_per_warp;
            uint16_t *codes = codes_sh + my_group * p.block_size;
            const int64_t per_batch = p.row_tiles * p.n_blocks;
            const int tile_elems = p.block_rows * p.block_size;

            for (int64_t t = blockIdx.x; t < j.batch * per_batch; t += gridDim.x)
            {
                const int64_t b = t / per_batch;
                const int64_t rem = t - b * per_batch;
                const int64_t rt = rem / p.n_blocks;
                const int64_t blk = rem - rt * p.n_blocks;
                const int64_t r0 = rt * p.block_rows;
                const int64_t c0 = blk * p.block_size;
                const int64_t nrows = j.rows - r0 < p.block_rows ? j.rows - r0 : p.block_rows;
                const int64_t ncols = j.cols - c0 < p.block_size ? j.cols - c0 : p.block_size;

                // The amax pass over the whole tile.
                typename FloatTraits<T>::word_t amax = 0;
                bool nan = false;
                for (int i = threadIdx.x; i < tile_elems; i += threads)
                {
                    const int rr = i >> p.log2_block_size;
                    const int cc = i & (p.block_size - 1);
                    if (rr < nrows && cc < ncols)
                    {
                        const typename FloatTraits<T>::word_t w =
                            block_word(load_as<T>(j.x, b * j.xs0 + (r0 + rr) * j.xs1 + (c0 + cc) * j.xs2, j.dt)) &
                            FloatTraits<T>::ABS_MASK;
                        if (w > FloatTraits<T>::INF_BITS)
                            nan = true;
                        else if (w > amax)
                            amax = w;
                    }
                }
                reduce_group(amax, nan, 32);
                if (threadIdx.x % 32 == 0)
                {
                    warp_amax[threadIdx.x / 32] = amax;
                    warp_nan[threadIdx.x / 32] = nan ? 1u : 0u;
                }
                __syncthreads();
                for (int w = 0; w < warps; ++w)
                {
                    amax = warp_amax[w] > amax ? warp_amax[w] : amax;
                    nan = nan || warp_nan[w] != 0;
                }
                TileScale<T> s = tile_scale<T>(block_float<T>(amax), nan, p, c);
                if constexpr (FOS)
                    s = four_over_six_tile<T, RM>(j, p, c, s, amax, seed, offset, b, r0, c0, nrows, ncols,
                                                  tile_elems, threads, warps);

                // The encode pass: each of the tile's rows is a row segment,
                // encoded by one group as in the 1D kernel.
                for (int rr0 = 0; rr0 < nrows; rr0 += groups_per_cta)
                {
                    const int rr = rr0 + my_group;
                    const bool live = rr < nrows;
                    T v[4];
                    for (int e = 0; e < g.E; ++e)
                    {
                        const int64_t cc = c0 + g.gl + e * g.G;
                        v[e] = (live && cc < j.cols)
                                   ? load_as<T>(j.x, b * j.xs0 + (r0 + rr) * j.xs1 + cc * j.xs2, j.dt)
                                   : T(0);
                    }
                    encode_segment<T, RM>(j, p, c, s, seed, offset, live, b, r0 + rr, blk, g, v, codes);
                }
                if (!j.quant && threadIdx.x == 0 && p.scale_cols != 0)
                    j.scales[(b * p.row_tiles + rt) * p.scale_cols + blk] = static_cast<uint8_t>(s.code);
                // The next tile reuses the shared amax slots and the rule's.
                __syncthreads();
            }
        }

        template <class T>
        __global__ __launch_bounds__(THREADS) void block_unpack_kernel(BlockUnpackJob j, BlockFormatParamsT<T> p)
        {
            const int64_t n = j.batch * j.rows * j.cols;
            for (int64_t i = int64_t(blockIdx.x) * THREADS + threadIdx.x; i < n; i += int64_t(gridDim.x) * THREADS)
            {
                const int64_t g = i / j.cols;
                const int64_t cc = i - g * j.cols;
                const int64_t b = g / j.rows;
                const int64_t r = g - b * j.rows;
                const int64_t blk = cc >> p.log2_block_size;
                const uint32_t code = extract_code(j.data + g * p.row_bytes + blk * p.block_bytes,
                                                   cc & (p.block_size - 1), p.elem_bits);
                const uint32_t sc =
                    p.scale_cols != 0
                        ? static_cast<uint32_t>(j.scales[(b * p.row_tiles + (r >> p.log2_block_rows)) * p.scale_cols + blk])
                        : 0u;
                store_from<T>(j.o, i, decode_value<T>(code, sc, p), j.dt);
            }
        }

        inline unsigned grid_of(int64_t work)
        {
            if (work < 1)
                work = 1;
            return static_cast<unsigned>(work < MAX_GRID ? work : MAX_GRID);
        }

        template <class T, RoundMode RM, bool FOS>
        void launch_pack_as(const BlockPackJob &j, const BlockFormatParamsT<T> &p, const BlockCastT<T> &c,
                            at::PhiloxCudaState rng, cudaStream_t stream)
        {
            if (p.block_rows == 1)
            {
                const int G = p.block_size >= 4 ? p.block_size / 4 : 1;
                const int64_t groups_per_cta = int64_t(WARPS) * (32 / G);
                const int64_t segs = j.batch * j.rows * p.n_blocks;
                const unsigned grid = grid_of((segs + groups_per_cta - 1) / groups_per_cta);
                block_pack_kernel<T, RM, FOS><<<grid, THREADS, 0, stream>>>(j, p, c, rng);
            }
            else
            {
                // Four elements per thread: a small tile (NVFP4's 16 x 16) in a
                // block of THREADS threads would leave three quarters of them
                // idle through both passes and the barrier between them.
                const int tile_elems = p.block_rows * p.block_size;
                const int threads = tile_elems / 4 < 32 ? 32 : (tile_elems / 4 > THREADS ? THREADS : tile_elems / 4);
                const unsigned grid = grid_of(j.batch * p.row_tiles * p.n_blocks);
                block_pack_tile_kernel<T, RM, FOS><<<grid, threads, 0, stream>>>(j, p, c, rng);
            }
        }

        template <class T, bool FOS>
        void launch_pack_carrier(const BlockPackJob &j, const BlockFormatParamsT<T> &p, const BlockCastT<T> &c,
                                 at::PhiloxCudaState rng, cudaStream_t stream)
        {
            mptorch::dispatch_round_mode(j.rm, [&](auto rm_c)
            {
                constexpr RoundMode RM = decltype(rm_c)::value;
                launch_pack_as<T, RM, FOS>(j, p, c, rng, stream);
            });
        }
    } // namespace
} // namespace mptorch::block_cuda
