#pragma once

// Dedicated 2D register-blocked binary32 GEMM, implicit-GEMM conv, and M==1
// GEMV kernels on CUDA:
//   - Carrier-accumulated paths (IdentityAdder with no per-step format cast):
//     dense FusedMac<IdentityAdder<float>>, block-format GEMM (fused & split),
//     and AccumulateAlgorithm::BLOCK with carrier inner sum.
//   - Simulated-format 2D regblock paths: BinaryK (RNE, directed, and SR),
//     SuperFP, FixedPoint, and block-format BinaryK GEMMs, plus implicit-GEMM
//     QConvNd (regblock_conv_gemm.cu) and M==1 GEMV (regblock_gemv.cu).
//
// Each thread computes an 8x8 (BM=128, BN=128) or 4x4 (BM=64, BN=64) tile of
// outputs in registers over double-buffered, bank-conflict-free shared memory
// tiles of depth BK=16. Every output element executes its reduction in strict
// sequential k = 0..K-1 order, guaranteeing bit-identical results against CPU
// and the 16x16 reference kernel on arbitrary float32/float16/bfloat16 inputs.
//
// Included by cuda/inst/{carrier_sgemm,regblock_conv_gemm,
// regblock_directed_gemm,regblock_gemv}.cu (ATen-free).

#include "../common/fixedpoint_gemm.h"
#include "../common/gemm_accumulate.h"
#include "../common/gemm_args.h"
#include "../common/gemm_block.h"
#include "gemm_backend.h"
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mptorch::gemm_cuda
{

    namespace carrier_detail
    {
        using mptorch::gemm::GemmShape;

        constexpr int64_t MAX_GRID_YZ = 65535;
        constexpr int BK = 16;
        constexpr int SMEM_PAD = 4; // 16-byte aligned stride, eliminates bank conflicts

        __device__ __forceinline__ float load_f32(const void *p, int64_t i, mptorch::GemmDtype dt)
        {
            switch (dt)
            {
            case mptorch::GemmDtype::Half:
                return static_cast<float>(static_cast<const at::Half *>(p)[i]);
            case mptorch::GemmDtype::BFloat16:
                return static_cast<float>(static_cast<const at::BFloat16 *>(p)[i]);
            default:
                return static_cast<const float *>(p)[i];
            }
        }

        __device__ __forceinline__ void store_f32(void *p, int64_t i, mptorch::GemmDtype dt, float v)
        {
            switch (dt)
            {
            case mptorch::GemmDtype::Half:
                static_cast<at::Half *>(p)[i] = static_cast<at::Half>(v);
                break;
            case mptorch::GemmDtype::BFloat16:
                static_cast<at::BFloat16 *>(p)[i] = static_cast<at::BFloat16>(v);
                break;
            default:
                static_cast<float *>(p)[i] = v;
                break;
            }
        }

        __device__ __forceinline__ float load_a_elem(const void *A, mptorch::GemmDtype dt,
                                                     int64_t M, int64_t K, bool trans_a,
                                                     int64_t row, int64_t col, int64_t off)
        {
            return load_f32(A, off + (trans_a ? col * M + row : row * K + col), dt);
        }

        __device__ __forceinline__ float load_b_elem(const void *B, mptorch::GemmDtype dt,
                                                     int64_t K, int64_t N, bool trans_b,
                                                     int64_t row, int64_t col, int64_t off)
        {
            return load_f32(B, off + (trans_b ? col * K + row : row * N + col), dt);
        }

        // Load a [BM, BK] tile of A into transposed shared memory As[BK][BM + SMEM_PAD],
        // and a [BK, BN] tile of B into Bs[BK][BN + SMEM_PAD].
        // 256 threads cooperate: for BM=128, BK=16 that is 2048 floats = 8/thread;
        // for BM=64, BK=16 that is 1024 floats = 4/thread.
        template <int BM, int BN>
        __device__ __forceinline__ void load_dense_tiles(
            float (&As)[BK][BM + SMEM_PAD],
            float (&Bs)[BK][BN + SMEM_PAD],
            const void *__restrict__ A, const void *__restrict__ B,
            mptorch::GemmDtype dt, int64_t M, int64_t K, int64_t N,
            bool trans_a, bool trans_b,
            int64_t rowBase, int64_t colBase, int64_t kBase,
            int64_t aOff, int64_t bOff,
            bool fast_a4, bool fast_b4)
        {
            const int tid = threadIdx.x; // 0..255

            // --- Load A tile [BM, BK] into As[kk][mm] ---
            if (fast_a4 && rowBase + BM <= M && kBase + BK <= K)
            {
                const float *Af = static_cast<const float *>(A) + aOff;
                if (!trans_a)
                {
                    // BK=16 -> 4 float4s per row; 256 threads cover 64 rows per pass.
                    const int r_in_pass = tid >> 2;  // 0..63
                    const int k4 = (tid & 3) << 2;   // 0, 4, 8, 12
                    constexpr int PASSES_A = (BM * BK) / (256 * 4);
#pragma unroll
                    for (int p = 0; p < PASSES_A; ++p)
                    {
                        const int mm = p * 64 + r_in_pass;
                        const float4 v = *reinterpret_cast<const float4 *>(Af + (rowBase + mm) * K + kBase + k4);
                        As[k4 + 0][mm] = v.x;
                        As[k4 + 1][mm] = v.y;
                        As[k4 + 2][mm] = v.z;
                        As[k4 + 3][mm] = v.w;
                    }
                }
                else
                {
                    // trans_a: A stored as [K, M], stride-1 along M.
                    constexpr int THREADS_PER_ROW = BM / 4;
                    constexpr int ROWS_PER_PASS = 256 / THREADS_PER_ROW;
                    const int m4 = (tid & (THREADS_PER_ROW - 1)) << 2;
                    const int k_loc = tid / THREADS_PER_ROW;
#pragma unroll
                    for (int p = 0; p < BK; p += ROWS_PER_PASS)
                    {
                        const int kk = p + k_loc;
                        const float4 v = *reinterpret_cast<const float4 *>(Af + (kBase + kk) * M + rowBase + m4);
                        *reinterpret_cast<float4 *>(&As[kk][m4]) = v;
                    }
                }
            }
            else
            {
                constexpr int ELEMS_A = (BM * BK) / 256;
                if (!trans_a)
                {
                    // Coalesce along K (stride-1): 16 threads per row (16 rows per pass)
                    const int k_loc = tid & 15;
                    const int r_loc = tid >> 4;
#pragma unroll
                    for (int p = 0; p < ELEMS_A; ++p)
                    {
                        const int mm = p * 16 + r_loc;
                        const int64_t r = rowBase + mm;
                        const int64_t k = kBase + k_loc;
                        As[k_loc][mm] = (r < M && k < K) ? load_f32(A, aOff + r * K + k, dt) : 0.0f;
                    }
                }
                else
                {
                    // Coalesce along M (stride-1 under trans_a): BM threads per K row
                    constexpr int ROWS_PER_PASS = 256 / BM;
                    const int mm = tid & (BM - 1);
                    const int k_loc = tid / BM;
                    const int64_t r = rowBase + mm;
#pragma unroll
                    for (int p = 0; p < BK; p += ROWS_PER_PASS)
                    {
                        const int kk = p + k_loc;
                        const int64_t k = kBase + kk;
                        As[kk][mm] = (r < M && k < K) ? load_f32(A, aOff + k * M + r, dt) : 0.0f;
                    }
                }
            }

            // --- Load B tile [BK, BN] into Bs[kk][nn] ---
            if (fast_b4 && kBase + BK <= K && colBase + BN <= N)
            {
                const float *Bf = static_cast<const float *>(B) + bOff;
                if (!trans_b)
                {
                    // BN=128 -> 32 float4s/row (8 rows/pass); BN=64 -> 16 float4s/row (16 rows/pass)
                    constexpr int THREADS_PER_ROW = BN / 4;
                    constexpr int ROWS_PER_PASS = 256 / THREADS_PER_ROW;
                    const int n4 = (tid & (THREADS_PER_ROW - 1)) << 2;
                    const int k_loc = tid / THREADS_PER_ROW;
#pragma unroll
                    for (int p = 0; p < BK; p += ROWS_PER_PASS)
                    {
                        const int kk = p + k_loc;
                        const float4 v = *reinterpret_cast<const float4 *>(Bf + (kBase + kk) * N + colBase + n4);
                        *reinterpret_cast<float4 *>(&Bs[kk][n4]) = v;
                    }
                }
                else
                {
                    // trans_b: B stored as [N, K], stride-1 along K (e.g. Linear forward x @ W^T).
                    const int c_in_pass = tid >> 2;  // 0..63
                    const int k4 = (tid & 3) << 2;   // 0, 4, 8, 12
                    constexpr int PASSES_B = (BN * BK) / (256 * 4);
#pragma unroll
                    for (int p = 0; p < PASSES_B; ++p)
                    {
                        const int nn = p * 64 + c_in_pass;
                        const float4 v = *reinterpret_cast<const float4 *>(Bf + (colBase + nn) * K + kBase + k4);
                        Bs[k4 + 0][nn] = v.x;
                        Bs[k4 + 1][nn] = v.y;
                        Bs[k4 + 2][nn] = v.z;
                        Bs[k4 + 3][nn] = v.w;
                    }
                }
            }
            else
            {
                if (!trans_b)
                {
                    // Coalesce along N (stride-1)
                    constexpr int ROWS_PER_PASS = 256 / BN;
                    const int nn = tid & (BN - 1);
                    const int k_loc = tid / BN;
                    const int64_t c = colBase + nn;
#pragma unroll
                    for (int p = 0; p < BK; p += ROWS_PER_PASS)
                    {
                        const int kk = p + k_loc;
                        const int64_t k = kBase + kk;
                        Bs[kk][nn] = (k < K && c < N) ? load_f32(B, bOff + k * N + c, dt) : 0.0f;
                    }
                }
                else
                {
                    // trans_b: B stored as [N, K], stride-1 along K!
                    // Coalesce 16 threads along K -> 16 cols per pass
                    constexpr int PASSES_B = BN / 16;
                    const int k_loc = tid & 15;
                    const int c_loc = tid >> 4;
                    const int64_t k = kBase + k_loc;
#pragma unroll
                    for (int p = 0; p < PASSES_B; ++p)
                    {
                        const int nn = p * 16 + c_loc;
                        const int64_t c = colBase + nn;
                        Bs[k_loc][nn] = (k < K && c < N) ? load_f32(B, bOff + c * K + k, dt) : 0.0f;
                    }
                }
            }
        }

        // Load [BM, BK] of packed A and [BK, BN] of packed B using block decode tables.
        template <int BM, int BN>
        __device__ __forceinline__ void load_block_tiles(
            float (&As)[BK][BM + SMEM_PAD],
            float (&Bs)[BK][BN + SMEM_PAD],
            const void *__restrict__ A, const void *__restrict__ B,
            const mptorch::gemm::BlockOperandT<float> &ba,
            const mptorch::gemm::BlockOperandT<float> &bb,
            const float *tables,
            int64_t bId, int64_t aOff, int64_t bOff,
            int64_t M, int64_t K, int64_t N,
            int64_t rowBase, int64_t colBase, int64_t kBase)
        {
            const int tid = threadIdx.x;
            constexpr int PASSES_A = BM / 16;
            const int k_loc = tid & 15;
            const int r_loc = tid >> 4;
            const int64_t k = kBase + k_loc;
#pragma unroll
            for (int p = 0; p < PASSES_A; ++p)
            {
                const int mm = p * 16 + r_loc;
                const int64_t r = rowBase + mm;
                As[k_loc][mm] = (r < M && k < K)
                                    ? mptorch::gemm::block_load_table<float>(A, ba, tables, bId, aOff, r, k)
                                    : 0.0f;
            }
            constexpr int PASSES_B = BN / 16;
#pragma unroll
            for (int p = 0; p < PASSES_B; ++p)
            {
                const int nn = p * 16 + r_loc;
                const int64_t c = colBase + nn;
                Bs[k_loc][nn] = (k < K && c < N)
                                    ? mptorch::gemm::block_load_table<float>(
                                          B, bb, tables + 2 * mptorch::gemm::BLOCK_TABLE, bId, bOff, c, k)
                                    : 0.0f;
            }
        }

        // Compute one K-step (kk in 0..BK-1) for an 8x8 thread tile inside 128x128 (HALF=64)
        // or 4x4 thread tile inside 64x64 (HALF=0).
        // Each thread (ty, tx) in 16x16 owns:
        //   TM=8: rows [ty*4..ty*4+3] and [64+ty*4..64+ty*4+3]
        //         cols [tx*4..tx*4+3] and [64+tx*4..64+tx*4+3]
        //   TM=4: rows [ty*4..ty*4+3], cols [tx*4..tx*4+3]
        template <int BM, int BN, int TM, int TN, bool FUSED>
        __device__ __forceinline__ void compute_step(
            const float (&As)[BK][BM + SMEM_PAD],
            const float (&Bs)[BK][BN + SMEM_PAD],
            float (&acc)[TM][TN],
            int ty, int tx, int kk)
        {
            float a_reg[TM];
            float b_reg[TN];

            const float4 a0 = *reinterpret_cast<const float4 *>(&As[kk][ty * 4]);
            a_reg[0] = a0.x;
            a_reg[1] = a0.y;
            a_reg[2] = a0.z;
            a_reg[3] = a0.w;
            if constexpr (TM == 8)
            {
                const float4 a1 = *reinterpret_cast<const float4 *>(&As[kk][64 + ty * 4]);
                a_reg[4] = a1.x;
                a_reg[5] = a1.y;
                a_reg[6] = a1.z;
                a_reg[7] = a1.w;
            }

            const float4 b0 = *reinterpret_cast<const float4 *>(&Bs[kk][tx * 4]);
            b_reg[0] = b0.x;
            b_reg[1] = b0.y;
            b_reg[2] = b0.z;
            b_reg[3] = b0.w;
            if constexpr (TN == 8)
            {
                const float4 b1 = *reinterpret_cast<const float4 *>(&Bs[kk][64 + tx * 4]);
                b_reg[4] = b1.x;
                b_reg[5] = b1.y;
                b_reg[6] = b1.z;
                b_reg[7] = b1.w;
            }

#pragma unroll
            for (int m = 0; m < TM; ++m)
            {
#pragma unroll
                for (int n = 0; n < TN; ++n)
                {
                    if constexpr (FUSED)
                        acc[m][n] = fmaf(a_reg[m], b_reg[n], acc[m][n]);
                    else
                        acc[m][n] = __fadd_rn(acc[m][n], __fmul_rn(a_reg[m], b_reg[n]));
                }
            }
        }

        template <int TM, int TN>
        __device__ __forceinline__ void store_tile(
            void *__restrict__ C, mptorch::GemmDtype dt,
            int64_t bId, int64_t M, int64_t N,
            int64_t rowBase, int64_t colBase,
            int ty, int tx, const float (&acc)[TM][TN],
            bool fast_c4)
        {
            const int64_t cBatchOff = bId * M * N;
            constexpr int M_QUADS = TM / 4;
            constexpr int N_QUADS = TN / 4;

#pragma unroll
            for (int mq = 0; mq < M_QUADS; ++mq)
            {
                const int r_off = mq * 64 + ty * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int64_t r = rowBase + r_off + i;
                    if (r >= M)
                        continue;
#pragma unroll
                    for (int nq = 0; nq < N_QUADS; ++nq)
                    {
                        const int c_off = nq * 64 + tx * 4;
                        const int64_t c0 = colBase + c_off;
                        if (fast_c4 && c0 + 4 <= N)
                        {
                            float4 out4 = make_float4(acc[mq * 4 + i][nq * 4 + 0],
                                                      acc[mq * 4 + i][nq * 4 + 1],
                                                      acc[mq * 4 + i][nq * 4 + 2],
                                                      acc[mq * 4 + i][nq * 4 + 3]);
                            *reinterpret_cast<float4 *>(static_cast<float *>(C) + cBatchOff + r * N + c0) = out4;
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                const int64_t col = c0 + j;
                                if (col < N)
                                    store_f32(C, cBatchOff + r * N + col, dt, acc[mq * 4 + i][nq * 4 + j]);
                            }
                        }
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // Kernel 1: Dense FusedMac<IdentityAdder<float>>
        // -------------------------------------------------------------------
        template <int BM, int BN, int TM, int TN>
        __global__ __launch_bounds__(256, 2) void carrier_sgemm_dense_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            bool fast_a4, bool fast_b4, bool fast_c4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);

            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4; // 0..15
            const int tx = threadIdx.x & 15; // 0..15

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            if (numTiles > 0)
            {
                load_dense_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                         rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < numTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                // Note: keep loads after compute or before barrier; double buffering
                // overlaps global latency with shared-memory barrier.
                if (t + 1 < numTiles)
                {
                    load_dense_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                             rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }

#pragma unroll
                for (int kk = 0; kk < BK; ++kk)
                {
                    compute_step<BM, BN, TM, TN, true>(As[cur], Bs[cur], acc, ty, tx, kk);
                }
            }

            store_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc, fast_c4);
        }

        // -------------------------------------------------------------------
        // Kernel 2: Block-format GEMM with IdentityAdder<float>
        // -------------------------------------------------------------------
        template <int BM, int BN, int TM, int TN, bool FUSED>
        __global__ __launch_bounds__(256, 2) void carrier_sgemm_block_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            mptorch::gemm::BlockOperandT<float> ba, mptorch::gemm::BlockOperandT<float> bb,
            bool fast_c4)
        {
            constexpr int NB = mptorch::gemm::BLOCK_TABLE;
            __shared__ float tables[4 * NB];
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            for (int i = threadIdx.x; i < NB; i += 256)
            {
                mptorch::gemm::fill_block_table<float>(tables, i, ba.p);
                mptorch::gemm::fill_block_table<float>(tables + 2 * NB, i, bb.p);
            }
            __syncthreads();

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);

            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            if (numTiles > 0)
            {
                load_block_tiles<BM, BN>(As[0], Bs[0], A, B, ba, bb, tables,
                                         bId, aOff, bOff, M, K, N, rowBase, colBase, 0);
            }

            for (int64_t t = 0; t < numTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                if (t + 1 < numTiles)
                {
                    load_block_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, ba, bb, tables,
                                             bId, aOff, bOff, M, K, N, rowBase, colBase, (t + 1) * BK);
                }

#pragma unroll
                for (int kk = 0; kk < BK; ++kk)
                {
                    compute_step<BM, BN, TM, TN, FUSED>(As[cur], Bs[cur], acc, ty, tx, kk);
                }
            }

            store_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc, fast_c4);
        }

        // -------------------------------------------------------------------
        // Kernel 3: AccumulateAlgorithm::BLOCK with carrier FusedMac<IdentityAdder<float>>
        // inner sum (block_size >= 16, multiple of 16) and deterministic Outer adder.
        // -------------------------------------------------------------------
        template <int BM, int BN, int TM, int TN, class OuterAdder>
        __global__ __launch_bounds__(256, 2) void carrier_sgemm_block_acc_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            int block_size, bool outer_quant, OuterAdder outer,
            bool fast_a4, bool fast_b4, bool fast_c4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);

            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float blk[TM][TN];
            float tot[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                {
                    blk[m][n] = 0.0f;
                    tot[m][n] = 0.0f;
                }

            PhiloxEngine dummy_rng{};
            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            const int tiles_per_block = block_size / BK;
            int tiles_left_in_block = tiles_per_block;

            if (numTiles > 0)
            {
                load_dense_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                         rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                if (t + 1 < numTiles)
                {
                    load_dense_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                             rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }

#pragma unroll
                for (int kk = 0; kk < BK; ++kk)
                    compute_step<BM, BN, TM, TN, true>(As[cur], Bs[cur], blk, ty, tx, kk);

                if (--tiles_left_in_block == 0 || (t + 1 == numTiles))
                {
                    tiles_left_in_block = tiles_per_block;
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
                            const float x = tot[m][n] + blk[m][n];
                            tot[m][n] = outer_quant ? outer(x, dummy_rng) : x;
                            blk[m][n] = 0.0f;
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                    compute_step<BM, BN, TM, TN, true>(As[cur], Bs[cur], blk, ty, tx, kk);
#pragma unroll
                for (int m = 0; m < TM; ++m)
                {
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                    {
                        const float x = tot[m][n] + blk[m][n];
                        tot[m][n] = outer_quant ? outer(x, dummy_rng) : x;
                        blk[m][n] = 0.0f;
                    }
                }
            }

            store_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, tot, fast_c4);
        }

        // -------------------------------------------------------------------
        // Fast-RNE 2D register-blocked kernels for dense binary32 BinaryK
        // (SplitMac & FusedMac) and FixedPoint (SplitMac).
        //
        // Supports BM in {64}, BN in {32, 64}, BK = 16, 256 threads (16x16).
        // Keeping the integer fallback out of these kernels removes icache
        // bloat and lets each thread compute a 4x2 or 4x4 tile in registers.
        // -------------------------------------------------------------------
        template <int BM, int BN>
        __device__ __forceinline__ void load_rb_tiles(
            float (&As)[BK][BM + SMEM_PAD],
            float (&Bs)[BK][BN + SMEM_PAD],
            const void *__restrict__ A, const void *__restrict__ B,
            mptorch::GemmDtype dt, int64_t M, int64_t K, int64_t N,
            bool trans_a, bool trans_b,
            int64_t rowBase, int64_t colBase, int64_t kBase,
            int64_t aOff, int64_t bOff,
            bool fast_a4, bool fast_b4)
        {
            const int tid = threadIdx.x; // 0..255
            // --- Load A [BM=64, BK=16] into As[kk][mm] ---
            if (fast_a4 && rowBase + BM <= M && kBase + BK <= K)
            {
                const float *Af = static_cast<const float *>(A) + aOff;
                if (!trans_a)
                {
                    const int r_in_pass = tid >> 2; // 0..63
                    const int k4 = (tid & 3) << 2;  // 0, 4, 8, 12
                    const float4 v = *reinterpret_cast<const float4 *>(Af + (rowBase + r_in_pass) * K + kBase + k4);
                    As[k4 + 0][r_in_pass] = v.x;
                    As[k4 + 1][r_in_pass] = v.y;
                    As[k4 + 2][r_in_pass] = v.z;
                    As[k4 + 3][r_in_pass] = v.w;
                }
                else
                {
                    constexpr int THREADS_PER_ROW = BM / 4; // 16
                    const int m4 = (tid & (THREADS_PER_ROW - 1)) << 2;
                    const int kk = tid / THREADS_PER_ROW; // 0..15
                    const float4 v = *reinterpret_cast<const float4 *>(Af + (kBase + kk) * M + rowBase + m4);
                    *reinterpret_cast<float4 *>(&As[kk][m4]) = v;
                }
            }
            else
            {
                if (!trans_a)
                {
                    const int k_loc = tid & 15;
                    const int r_loc = tid >> 4;
                    const int64_t k = kBase + k_loc;
#pragma unroll
                    for (int p = 0; p < BM; p += 16)
                    {
                        const int mm = p + r_loc;
                        const int64_t r = rowBase + mm;
                        As[k_loc][mm] = (r < M && k < K) ? load_f32(A, aOff + r * K + k, dt) : 0.0f;
                    }
                }
                else
                {
                    constexpr int ROWS_PER_PASS = 256 / BM; // 4
                    const int mm = tid & (BM - 1);
                    const int k_loc = tid / BM;
                    const int64_t r = rowBase + mm;
#pragma unroll
                    for (int p = 0; p < BK; p += ROWS_PER_PASS)
                    {
                        const int kk = p + k_loc;
                        const int64_t k = kBase + kk;
                        As[kk][mm] = (r < M && k < K) ? load_f32(A, aOff + k * M + r, dt) : 0.0f;
                    }
                }
            }

            // --- Load B [BK=16, BN] into Bs[kk][nn] ---
            if constexpr (BN == 64)
            {
                if (fast_b4 && kBase + BK <= K && colBase + BN <= N)
                {
                    const float *Bf = static_cast<const float *>(B) + bOff;
                    if (!trans_b)
                    {
                        constexpr int THREADS_PER_ROW = BN / 4; // 16
                        const int n4 = (tid & (THREADS_PER_ROW - 1)) << 2;
                        const int kk = tid / THREADS_PER_ROW; // 0..15
                        const float4 v = *reinterpret_cast<const float4 *>(Bf + (kBase + kk) * N + colBase + n4);
                        *reinterpret_cast<float4 *>(&Bs[kk][n4]) = v;
                    }
                    else
                    {
                        const int c_in_pass = tid >> 2; // 0..63
                        const int k4 = (tid & 3) << 2;  // 0, 4, 8, 12
                        const float4 v = *reinterpret_cast<const float4 *>(Bf + (colBase + c_in_pass) * K + kBase + k4);
                        Bs[k4 + 0][c_in_pass] = v.x;
                        Bs[k4 + 1][c_in_pass] = v.y;
                        Bs[k4 + 2][c_in_pass] = v.z;
                        Bs[k4 + 3][c_in_pass] = v.w;
                    }
                    return;
                }
            }

            if (!trans_b)
            {
                constexpr int ROWS_PER_PASS = 256 / BN; // 4 for BN=64, 8 for BN=32
                const int nn = tid & (BN - 1);
                const int k_loc = tid / BN;
                const int64_t c = colBase + nn;
#pragma unroll
                for (int p = 0; p < BK; p += ROWS_PER_PASS)
                {
                    const int kk = p + k_loc;
                    const int64_t k = kBase + kk;
                    Bs[kk][nn] = (k < K && c < N) ? load_f32(B, bOff + k * N + c, dt) : 0.0f;
                }
            }
            else
            {
                const int k_loc = tid & 15;
                const int c_loc = tid >> 4;
                const int64_t k = kBase + k_loc;
#pragma unroll
                for (int p = 0; p < BN; p += 16)
                {
                    const int nn = p + c_loc;
                    const int64_t c = colBase + nn;
                    Bs[k_loc][nn] = (k < K && c < N) ? load_f32(B, bOff + c * K + k, dt) : 0.0f;
                }
            }
        }

        template <int TM, int TN>
        __device__ __forceinline__ void store_rb_tile(
            void *__restrict__ C, mptorch::GemmDtype dt,
            int64_t bId, int64_t M, int64_t N,
            int64_t rowBase, int64_t colBase,
            int ty, int tx, const float (&acc)[TM][TN])
        {
            const int64_t cBatchOff = bId * M * N;
#pragma unroll
            for (int m = 0; m < TM; ++m)
            {
                const int64_t r = rowBase + m * 16 + ty;
                if (r < M)
                {
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                    {
                        const int64_t c = colBase + n * 16 + tx;
                        if (c < N)
                            store_f32(C, cBatchOff + r * N + c, dt, acc[m][n]);
                    }
                }
            }
        }

        template <int BM, int BN, int TM, int TN, int UNROLL_K, bool HAS_ACC>
        __global__ __launch_bounds__(256) void fast_rne_binaryK_split_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            BinaryKParams pm, BinaryKParams pa, bool fast_a4, bool fast_b4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            if (numTiles > 0)
            {
                load_rb_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                      rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < numTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                if (t + 1 < numTiles)
                {
                    load_rb_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                          rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }

#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            const float prod = cast_binaryK_rne_fast(FloatTraits<float>::rn_mul(ar[m], br[n]), pm);
                            const float sum = FloatTraits<float>::rn_add(acc[m][n], prod);
                            if constexpr (HAS_ACC)
                                acc[m][n] = cast_binaryK_rne_fast(sum, pa);
                            else
                                acc[m][n] = sum;
#else
                            (void)pm;
                            (void)pa;
#endif
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, int UNROLL_K>
        __global__ __launch_bounds__(256) void fast_rne_binaryK_fused_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            BinaryKParams pa, bool fast_a4, bool fast_b4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            if (numTiles > 0)
            {
                load_rb_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                      rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < numTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                if (t + 1 < numTiles)
                {
                    load_rb_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                          rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }

#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            acc[m][n] = cast_binaryK_rne_fast(fmaf(ar[m], br[n], acc[m][n]), pa);
#else
                            (void)pa;
#endif
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <RoundMode RM>
        __device__ __forceinline__ float eval_fixedpoint_fast(
            float x, const mptorch::gemm::FixedPointFast &f)
        {
#if defined(__CUDA_ARCH__)
            if constexpr (RM == RoundMode::RU)
                return mptorch::gemm::cast_fixedpoint_up_fast(x, f);
            else if constexpr (RM == RoundMode::RD)
                return mptorch::gemm::cast_fixedpoint_down_fast(x, f);
            else if constexpr (RM == RoundMode::RZ)
                return mptorch::gemm::cast_fixedpoint_zero_fast(x, f);
            else
                return mptorch::gemm::cast_fixedpoint_rne_fast(x, f);
#else
            (void)f;
            return x;
#endif
        }

        template <int BM, int BN, int TM, int TN, int UNROLL_K, RoundMode RM>
        __global__ __launch_bounds__(256) void fast_fixedpoint_split_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            mptorch::gemm::FixedPointFast fm, mptorch::gemm::FixedPointFast fa,
            bool fast_a4, bool fast_b4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            if (numTiles > 0)
            {
                load_rb_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                      rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;

                if (t + 1 < numTiles)
                {
                    load_rb_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                          rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }

#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
                            const float prod = eval_fixedpoint_fast<RM>(FloatTraits<float>::rn_mul(ar[m], br[n]), fm);
                            acc[m][n] = eval_fixedpoint_fast<RM>(FloatTraits<float>::rn_add(acc[m][n], prod), fa);
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
                            const float prod = eval_fixedpoint_fast<RM>(FloatTraits<float>::rn_mul(ar[m], br[n]), fm);
                            acc[m][n] = eval_fixedpoint_fast<RM>(FloatTraits<float>::rn_add(acc[m][n], prod), fa);
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        // -------------------------------------------------------------------
        // Fast-RNE 2D register-blocked kernels for dense binary32 SuperFP
        // (SplitMac & FusedMac) and BlockMac(..., acc=BinaryK) RNE, plus
        // BlockGemm + AccumulateAlgorithm::BLOCK with carrier inner sum.
        // -------------------------------------------------------------------
        template <int BM, int BN, int TM, int TN, int UNROLL_K, bool HAS_ACC>
        __global__ __launch_bounds__(256) void fast_rne_superfp_split_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            SuperfpParams pm, SuperfpParams pa, bool fast_a4, bool fast_b4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            if (numTiles > 0)
            {
                load_rb_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                      rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_rb_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                          rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }
#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            const float prod = cast_superfp_rne_fast(FloatTraits<float>::rn_mul(ar[m], br[n]), pm);
                            const float sum = FloatTraits<float>::rn_add(acc[m][n], prod);
                            if constexpr (HAS_ACC)
                                acc[m][n] = cast_superfp_rne_fast(sum, pa);
                            else
                                acc[m][n] = sum;
#else
                            (void)pm;
                            (void)pa;
#endif
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            const float prod = cast_superfp_rne_fast(FloatTraits<float>::rn_mul(ar[m], br[n]), pm);
                            const float sum = FloatTraits<float>::rn_add(acc[m][n], prod);
                            if constexpr (HAS_ACC)
                                acc[m][n] = cast_superfp_rne_fast(sum, pa);
                            else
                                acc[m][n] = sum;
#else
                            (void)pm;
                            (void)pa;
#endif
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, int UNROLL_K>
        __global__ __launch_bounds__(256) void fast_rne_superfp_fused_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            SuperfpParams pa, bool fast_a4, bool fast_b4)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = threadIdx.x >> 4;
            const int tx = threadIdx.x & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            if (numTiles > 0)
            {
                load_rb_tiles<BM, BN>(As[0], Bs[0], A, B, dt, M, K, N, trans_a, trans_b,
                                      rowBase, colBase, 0, aOff, bOff, fast_a4, fast_b4);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_rb_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, M, K, N, trans_a, trans_b,
                                          rowBase, colBase, (t + 1) * BK, aOff, bOff, fast_a4, fast_b4);
                }
#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            acc[m][n] = cast_superfp_rne_fast(fmaf(ar[m], br[n], acc[m][n]), pa);
#else
                            (void)pa;
#endif
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            acc[m][n] = cast_superfp_rne_fast(fmaf(ar[m], br[n], acc[m][n]), pa);
#else
                            (void)pa;
#endif
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, int UNROLL_K, bool FUSED>
        __global__ __launch_bounds__(256) void fast_rne_block_binaryK_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            mptorch::gemm::BlockOperandT<float> ba, mptorch::gemm::BlockOperandT<float> bb,
            BinaryKParams pa)
        {
            __shared__ float tables[4 * mptorch::gemm::BLOCK_TABLE];
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int tid = threadIdx.x;
            mptorch::gemm::fill_block_table<float>(tables, tid, ba.p);
            mptorch::gemm::fill_block_table<float>(tables + 2 * mptorch::gemm::BLOCK_TABLE, tid, bb.p);
            __syncthreads();

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = tid >> 4;
            const int tx = tid & 15;

            float acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0.0f;

            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            if (numTiles > 0)
            {
                load_block_tiles<BM, BN>(As[0], Bs[0], A, B, ba, bb, tables,
                                         bId, aOff, bOff, M, K, N, rowBase, colBase, 0);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_block_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, ba, bb, tables,
                                             bId, aOff, bOff, M, K, N, rowBase, colBase, (t + 1) * BK);
                }
#pragma unroll UNROLL_K
                for (int kk = 0; kk < BK; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            const float s = FUSED ? fmaf(ar[m], br[n], acc[m][n])
                                                  : __fadd_rn(acc[m][n], __fmul_rn(ar[m], br[n]));
                            acc[m][n] = cast_binaryK_rne_fast(s, pa);
#else
                            (void)pa;
#endif
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                {
                    float ar[TM], br[TN];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                        ar[m] = As[cur][kk][m * 16 + ty];
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                        br[n] = Bs[cur][kk][n * 16 + tx];
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
#if defined(__CUDA_ARCH__)
                            const float s = FUSED ? fmaf(ar[m], br[n], acc[m][n])
                                                  : __fadd_rn(acc[m][n], __fmul_rn(ar[m], br[n]));
                            acc[m][n] = cast_binaryK_rne_fast(s, pa);
#else
                            (void)pa;
#endif
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, bool FUSED, class OuterAdder>
        __global__ __launch_bounds__(256, 2) void carrier_sgemm_block_acc_block_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            mptorch::gemm::BlockOperandT<float> ba, mptorch::gemm::BlockOperandT<float> bb,
            int block_size, bool outer_quant, OuterAdder outer, bool fast_c4)
        {
            __shared__ float tables[4 * mptorch::gemm::BLOCK_TABLE];
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int tid = threadIdx.x;
            mptorch::gemm::fill_block_table<float>(tables, tid, ba.p);
            mptorch::gemm::fill_block_table<float>(tables + 2 * mptorch::gemm::BLOCK_TABLE, tid, bb.p);
            __syncthreads();

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            const int ty = tid >> 4;
            const int tx = tid & 15;

            float blk[TM][TN];
            float tot[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                {
                    blk[m][n] = 0.0f;
                    tot[m][n] = 0.0f;
                }

            PhiloxEngine dummy_rng{};
            const int64_t numTiles = (K + BK - 1) / BK;
            const int64_t fullTiles = K / BK;
            const int tiles_per_block = block_size / BK;
            int tiles_left_in_block = tiles_per_block;

            if (numTiles > 0)
            {
                load_block_tiles<BM, BN>(As[0], Bs[0], A, B, ba, bb, tables,
                                         bId, aOff, bOff, M, K, N, rowBase, colBase, 0);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_block_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, ba, bb, tables,
                                             bId, aOff, bOff, M, K, N, rowBase, colBase, (t + 1) * BK);
                }

#pragma unroll
                for (int kk = 0; kk < BK; ++kk)
                    compute_step<BM, BN, TM, TN, FUSED>(As[cur], Bs[cur], blk, ty, tx, kk);

                if (--tiles_left_in_block == 0 || (t + 1 == numTiles))
                {
                    tiles_left_in_block = tiles_per_block;
#pragma unroll
                    for (int m = 0; m < TM; ++m)
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
                            const float x = tot[m][n] + blk[m][n];
                            tot[m][n] = outer_quant ? outer(x, dummy_rng) : x;
                            blk[m][n] = 0.0f;
                        }
                    }
                }
            }

            if (fullTiles < numTiles)
            {
                __syncthreads();
                const int cur = static_cast<int>(fullTiles & 1);
                const int tail = static_cast<int>(K - fullTiles * BK);
                for (int kk = 0; kk < tail; ++kk)
                    compute_step<BM, BN, TM, TN, FUSED>(As[cur], Bs[cur], blk, ty, tx, kk);
#pragma unroll
                for (int m = 0; m < TM; ++m)
                {
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                    {
                        const float x = tot[m][n] + blk[m][n];
                        tot[m][n] = outer_quant ? outer(x, dummy_rng) : x;
                        blk[m][n] = 0.0f;
                    }
                }
            }

            store_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, tot, fast_c4);
        }

        inline void check_carrier_launch()
        {
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("carrier_sgemm CUDA launch failed: ") +
                                         cudaGetErrorString(err));
        }

        inline bool is_16b_aligned(const void *p)
        {
            return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
        }

    } // namespace carrier_detail

} // namespace mptorch::gemm_cuda
