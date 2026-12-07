// Dedicated 2D register-blocked implicit-GEMM kernels for NAIVE binary32
// convolutions (QConv1d/2d/3d): carrier FusedMac(None) and fast-path RNE /
// FixedPoint directed convolutions.
//
// Compiled in a separate ATen-free translation unit so ninja builds it in
// parallel with carrier_sgemm.cu.

#include "../../common/gemm_gather.h"
#include "../carrier_sgemm_kernel.cuh"

namespace mptorch::gemm_cuda
{

    using namespace carrier_detail;

    namespace
    {

        // Cooperative 2D implicit-GEMM tile load for ConvGeom (BM=64, BN in {32, 64}, BK=16).
        // Each thread precomputes its B column geometry (bcol) once per CTA before the K-loop.
        template <int BM, int BN>
        __device__ __forceinline__ void load_conv_tiles(
            float (&As)[BK][BM + SMEM_PAD],
            float (&Bs)[BK][BN + SMEM_PAD],
            const void *__restrict__ A, const void *__restrict__ B,
            mptorch::GemmDtype dt,
            const mptorch::gemm::ConvGeom &g, int32_t grp,
            const mptorch::gemm::ConvCol &bcol, bool c_valid,
            int64_t M, int64_t K, int64_t rowBase, int64_t kBase)
        {
            const int tid = threadIdx.x; // 0..255

            // --- Load A [BM=64, BK=16]: 16 threads along K, 16 rows per pass (4 passes) ---
            {
                const int k_loc = tid & 15;
                const int r_loc = tid >> 4;
                const int64_t k = kBase + k_loc;
                const int64_t ak = (k < K) ? mptorch::gemm::conv_a_k(g, static_cast<int32_t>(k)) : 0;
#pragma unroll
                for (int p = 0; p < BM; p += 16)
                {
                    const int mm = p + r_loc;
                    const int64_t r = rowBase + mm;
                    As[k_loc][mm] = (r < M && k < K)
                                        ? load_f32(A, mptorch::gemm::conv_a_row(g, grp, r) + ak, dt)
                                        : 0.0f;
                }
            }

            // --- Load B [BK=16, BN]: BN threads along N, (256/BN) rows per pass ---
            {
                constexpr int ROWS_PER_PASS = 256 / BN; // 4 for BN=64, 8 for BN=32
                const int nn = tid & (BN - 1);
                const int k_sub = tid / BN;
#pragma unroll
                for (int p = 0; p < BK; p += ROWS_PER_PASS)
                {
                    const int kk = p + k_sub;
                    const int64_t k = kBase + kk;
                    float val = 0.0f;
                    if (c_valid && k < K)
                    {
                        const int64_t off = mptorch::gemm::conv_b_offset(
                            g, bcol, mptorch::gemm::conv_b_k(g, static_cast<int32_t>(k)));
                        if (off >= 0)
                            val = load_f32(B, off, dt);
                    }
                    Bs[kk][nn] = val;
                }
            }
        }

        template <int TM, int TN>
        __device__ __forceinline__ void store_conv_tile(
            void *__restrict__ C, mptorch::GemmDtype dt,
            const mptorch::gemm::ConvGeom &g,
            int64_t bId, int64_t M, int64_t N,
            int64_t rowBase, int64_t colBase,
            int ty, int tx, const float (&acc)[TM][TN])
        {
            int64_t res_cols[TN];
#pragma unroll
            for (int n = 0; n < TN; ++n)
            {
                const int64_t c = colBase + n * 16 + tx;
                res_cols[n] = (c < N) ? mptorch::gemm::conv_result_col(g, static_cast<int32_t>(c)) : -1;
            }
#pragma unroll
            for (int m = 0; m < TM; ++m)
            {
                const int64_t r = rowBase + m * 16 + ty;
                if (r < M)
                {
                    const int64_t row_off = (bId * M + r) * g.res_N;
#pragma unroll
                    for (int n = 0; n < TN; ++n)
                    {
                        if (res_cols[n] >= 0)
                            store_f32(C, row_off + res_cols[n], dt, acc[m][n]);
                    }
                }
            }
        }

        // Kernel 1: Carrier FusedMac(None) 64x64 (4x4/thread) implicit-GEMM conv
        template <int BM, int BN, int TM, int TN>
        __global__ __launch_bounds__(256, 2) void carrier_sgemm_conv_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N,
            int64_t batch_base, int64_t row_tile_base,
            mptorch::gemm::ConvGeom g)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;

            int64_t b_sample = 0;
            int32_t grp = 0;
            mptorch::gemm::conv_batch(g, bId, b_sample, grp);

            const int nn = threadIdx.x & (BN - 1);
            const int64_t c_load = colBase + nn;
            const bool c_valid = c_load < N;
            const mptorch::gemm::ConvCol bcol =
                c_valid ? mptorch::gemm::conv_b_col(g, b_sample, grp, static_cast<int32_t>(c_load))
                        : mptorch::gemm::ConvCol{};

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
                load_conv_tiles<BM, BN>(As[0], Bs[0], A, B, dt, g, grp, bcol, c_valid, M, K, rowBase, 0);
            }

            for (int64_t t = 0; t < numTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_conv_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, g, grp, bcol, c_valid, M, K,
                                            rowBase, (t + 1) * BK);
                }

#pragma unroll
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
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                            acc[m][n] = fmaf(ar[m], br[n], acc[m][n]);
                }
            }

            store_conv_tile<TM, TN>(C, dt, g, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        // Generic fast-cast implicit-GEMM conv kernel (BinaryK / SuperFP / FixedPoint)
        template <int BM, int BN, int TM, int TN, class StepOp>
        __global__ __launch_bounds__(256) void fast_conv_step_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N,
            int64_t batch_base, int64_t row_tile_base,
            mptorch::gemm::ConvGeom g, StepOp step)
        {
            __shared__ float As[2][BK][BM + SMEM_PAD];
            __shared__ float Bs[2][BK][BN + SMEM_PAD];

            const int64_t cRow = row_tile_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cCol = static_cast<int64_t>(blockIdx.x);
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.z);
            const int64_t rowBase = cRow * BM;
            const int64_t colBase = cCol * BN;

            int64_t b_sample = 0;
            int32_t grp = 0;
            mptorch::gemm::conv_batch(g, bId, b_sample, grp);

            const int nn = threadIdx.x & (BN - 1);
            const int64_t c_load = colBase + nn;
            const bool c_valid = c_load < N;
            const mptorch::gemm::ConvCol bcol =
                c_valid ? mptorch::gemm::conv_b_col(g, b_sample, grp, static_cast<int32_t>(c_load))
                        : mptorch::gemm::ConvCol{};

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
                load_conv_tiles<BM, BN>(As[0], Bs[0], A, B, dt, g, grp, bcol, c_valid, M, K, rowBase, 0);
            }

            for (int64_t t = 0; t < fullTiles; ++t)
            {
                __syncthreads();
                const int cur = static_cast<int>(t & 1);
                const int nxt = cur ^ 1;
                if (t + 1 < numTiles)
                {
                    load_conv_tiles<BM, BN>(As[nxt], Bs[nxt], A, B, dt, g, grp, bcol, c_valid, M, K,
                                            rowBase, (t + 1) * BK);
                }

#pragma unroll 1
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
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                            acc[m][n] = step(acc[m][n], ar[m], br[n]);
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
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                            acc[m][n] = step(acc[m][n], ar[m], br[n]);
                }
            }

            store_conv_tile<TM, TN>(C, dt, g, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <bool HAS_ACC>
        struct BinaryKRneSplitStep
        {
            BinaryKParams pm, pa;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
#if defined(__CUDA_ARCH__)
                const float prod = cast_binaryK_rne_fast(FloatTraits<float>::rn_mul(a, b), pm);
                const float sum = FloatTraits<float>::rn_add(acc, prod);
                if constexpr (HAS_ACC)
                    return cast_binaryK_rne_fast(sum, pa);
                else
                    return sum;
#else
                return acc;
#endif
            }
        };

        struct BinaryKRneFusedStep
        {
            BinaryKParams pa;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
#if defined(__CUDA_ARCH__)
                return cast_binaryK_rne_fast(fmaf(a, b, acc), pa);
#else
                return acc;
#endif
            }
        };

        template <bool HAS_ACC>
        struct SuperfpRneSplitStep
        {
            SuperfpParams pm, pa;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
#if defined(__CUDA_ARCH__)
                const float prod = cast_superfp_rne_fast(FloatTraits<float>::rn_mul(a, b), pm);
                const float sum = FloatTraits<float>::rn_add(acc, prod);
                if constexpr (HAS_ACC)
                    return cast_superfp_rne_fast(sum, pa);
                else
                    return sum;
#else
                return acc;
#endif
            }
        };

        struct SuperfpRneFusedStep
        {
            SuperfpParams pa;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
#if defined(__CUDA_ARCH__)
                return cast_superfp_rne_fast(fmaf(a, b, acc), pa);
#else
                return acc;
#endif
            }
        };

        template <RoundMode RM>
        struct FixedPointFastSplitStep
        {
            mptorch::gemm::FixedPointFast fm, fa;
            __device__ __forceinline__ float cast_fp(float x, const mptorch::gemm::FixedPointFast &f) const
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
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
                const float prod = cast_fp(FloatTraits<float>::rn_mul(a, b), fm);
                return cast_fp(FloatTraits<float>::rn_add(acc, prod), fa);
            }
        };

        template <int BM, int BN, int TM, int TN, class StepOp>
        void launch_conv_step(const mptorch::gemm::GemmShape &s, const mptorch::gemm::ConvGeom &g,
                              const StepOp &step, cudaStream_t stream)
        {
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_conv_step_kernel<BM, BN, TM, TN><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, b_base, r_base, g, step);
                    check_carrier_launch();
                }
            }
        }

    } // namespace

    bool launch_carrier_sgemm_conv(const mptorch::gemm::GemmShape &s,
                                   const mptorch::gemm::ConvGeom &g,
                                   cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        constexpr int BM = 64, BN = 64;
        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;
        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                carrier_sgemm_conv_kernel<64, 64, 4, 4><<<grid, 256, 0, stream>>>(
                    s.a, s.b, s.c, s.dt, s.M, s.K, s.N, b_base, r_base, g);
                check_carrier_launch();
            }
        }
        return true;
    }

    bool launch_fast_rne_conv_binaryK_split(const mptorch::gemm::GemmShape &s,
                                            const mptorch::gemm::ConvGeom &g,
                                            const mptorch::gemm::BinaryKSplitArgs &args,
                                            cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm != RoundMode::RNE ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!args.mul_c.is_signed || args.mul_c.sub != SubnormalsMode::SUBNORMALS)
            return false;
        const BinaryKParams pm = make_binaryK_params<float>(
            args.mul.man_bits, args.mul.exp_bits, args.mul.bias,
            true, args.mul_c.sat, args.mul_c.domain, false);
        if (!pm.fast_rne)
            return false;
        BinaryKParams pa{};
        if (args.accumulate_quant)
        {
            if (!args.acc_c.is_signed || args.acc_c.sub != SubnormalsMode::SUBNORMALS)
                return false;
            pa = make_binaryK_params<float>(
                args.acc.man_bits, args.acc.exp_bits, args.acc.bias,
                true, args.acc_c.sat, args.acc_c.domain, false);
            if (!pa.fast_rne)
                return false;
            const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 31) / 32) * s.batch;
            if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
                return false;
            launch_conv_step<64, 32, 4, 2>(s, g, BinaryKRneSplitStep<true>{pm, pa}, stream);
            return true;
        }
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;
        launch_conv_step<64, 64, 4, 4>(s, g, BinaryKRneSplitStep<false>{pm, pa}, stream);
        return true;
    }

    bool launch_fast_rne_conv_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                            const mptorch::gemm::ConvGeom &g,
                                            const mptorch::gemm::BinaryKFusedArgs &args,
                                            cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm != RoundMode::RNE || !args.fma_quant ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!args.fma_c.is_signed || args.fma_c.sub != SubnormalsMode::SUBNORMALS)
            return false;
        const BinaryKParams pa = make_binaryK_params<float>(
            args.fma.man_bits, args.fma.exp_bits, args.fma.bias,
            true, args.fma_c.sat, args.fma_c.domain, false);
        if (!pa.fast_rne)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;
        launch_conv_step<64, 64, 4, 4>(s, g, BinaryKRneFusedStep{pa}, stream);
        return true;
    }

    bool launch_fast_rne_conv_superfp_split(const mptorch::gemm::GemmShape &s,
                                            const mptorch::gemm::ConvGeom &g,
                                            const mptorch::gemm::SuperfpSplitArgs &args,
                                            cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm != RoundMode::RNE ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!args.mul_c.is_signed)
            return false;
        const SuperfpParams pm = make_superfp_params<float>(
            args.mul.man_bits, args.mul.exp_bits, args.mul.normal_binades, args.mul.bias,
            true, args.mul_c.sat, args.mul_c.domain);
        if (!pm.fast_rne)
            return false;
        SuperfpParams pa{};
        if (args.accumulate_quant)
        {
            if (!args.acc_c.is_signed)
                return false;
            pa = make_superfp_params<float>(
                args.acc.man_bits, args.acc.exp_bits, args.acc.normal_binades, args.acc.bias,
                true, args.acc_c.sat, args.acc_c.domain);
            if (!pa.fast_rne)
                return false;
            const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 31) / 32) * s.batch;
            if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
                return false;
            launch_conv_step<64, 32, 4, 2>(s, g, SuperfpRneSplitStep<true>{pm, pa}, stream);
            return true;
        }
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;
        launch_conv_step<64, 64, 4, 4>(s, g, SuperfpRneSplitStep<false>{pm, pa}, stream);
        return true;
    }

    bool launch_fast_rne_conv_superfp_fused(const mptorch::gemm::GemmShape &s,
                                            const mptorch::gemm::ConvGeom &g,
                                            const mptorch::gemm::SuperfpFusedArgs &args,
                                            cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm != RoundMode::RNE || !args.fma_quant ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!args.fma_c.is_signed)
            return false;
        const SuperfpParams pa = make_superfp_params<float>(
            args.fma.man_bits, args.fma.exp_bits, args.fma.normal_binades, args.fma.bias,
            true, args.fma_c.sat, args.fma_c.domain);
        if (!pa.fast_rne)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;
        launch_conv_step<64, 64, 4, 4>(s, g, SuperfpRneFusedStep{pa}, stream);
        return true;
    }

    bool launch_fast_conv_fixedpoint_split(const mptorch::gemm::GemmShape &s,
                                           const mptorch::gemm::ConvGeom &g,
                                           const mptorch::gemm::FixedPointSplitArgs &args,
                                           cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (s.rm != RoundMode::RNE && s.rm != RoundMode::RU && s.rm != RoundMode::RD &&
            s.rm != RoundMode::RZ)
            return false;
        const auto mp = make_fixedpoint_params<float>(args.mul.wl, args.mul.fl, args.mul_c.is_signed, args.mul_c.symmetric);
        const auto ap = make_fixedpoint_params<float>(args.acc.wl, args.acc.fl, args.acc_c.is_signed, args.acc_c.symmetric);
        const auto fm = mptorch::gemm::make_fixedpoint_fast(args.mul.wl, args.mul.fl, args.mul_c.is_signed, mp);
        const auto fa = mptorch::gemm::make_fixedpoint_fast(args.acc.wl, args.acc.fl, args.acc_c.is_signed, ap);
        if (!fm.on || !fa.on)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;
        switch (s.rm)
        {
        case RoundMode::RNE:
            launch_conv_step<64, 64, 4, 4>(s, g, FixedPointFastSplitStep<RoundMode::RNE>{fm, fa}, stream);
            return true;
        case RoundMode::RU:
            launch_conv_step<64, 64, 4, 4>(s, g, FixedPointFastSplitStep<RoundMode::RU>{fm, fa}, stream);
            return true;
        case RoundMode::RD:
            launch_conv_step<64, 64, 4, 4>(s, g, FixedPointFastSplitStep<RoundMode::RD>{fm, fa}, stream);
            return true;
        case RoundMode::RZ:
            launch_conv_step<64, 64, 4, 4>(s, g, FixedPointFastSplitStep<RoundMode::RZ>{fm, fa}, stream);
            return true;
        default:
            return false;
        }
    }

} // namespace mptorch::gemm_cuda
