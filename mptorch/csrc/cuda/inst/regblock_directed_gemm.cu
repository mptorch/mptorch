// Dedicated 2D register-blocked binary32 GEMM kernels for deterministic
// directed rounding modes (RNA, RU, RD, RZ, RO) on BinaryK (SplitMac &
// FusedMac) and deterministic FixedPoint integer-accumulated FusedMac.
//
// Compiled in a separate ATen-free translation unit so ninja builds it in
// parallel with carrier_sgemm.cu.

#include "../carrier_sgemm_kernel.cuh"

namespace mptorch::gemm_cuda
{

    using namespace carrier_detail;

    namespace
    {

        template <int BM, int BN, int TM, int TN, RoundMode RM, bool HAS_ACC>
        __global__ __launch_bounds__(256) void regblock_binaryK_split_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            BinaryKMultiplierT<float, RM> mul, BinaryKAdderT<float, RM> add,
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

            PhiloxEngine dummy_rng{};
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
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                        {
                            const float prod = mul(ar[m], br[n], dummy_rng);
                            const float sum = FloatTraits<float>::rn_add(acc[m][n], prod);
                            if constexpr (HAS_ACC)
                                acc[m][n] = add(sum, dummy_rng);
                            else
                                acc[m][n] = sum;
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
                            const float prod = mul(ar[m], br[n], dummy_rng);
                            const float sum = FloatTraits<float>::rn_add(acc[m][n], prod);
                            if constexpr (HAS_ACC)
                                acc[m][n] = add(sum, dummy_rng);
                            else
                                acc[m][n] = sum;
                        }
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, RoundMode RM>
        __global__ __launch_bounds__(256) void regblock_binaryK_fused_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            BinaryKAdderT<float, RM> add, bool fast_a4, bool fast_b4)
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

            PhiloxEngine dummy_rng{};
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
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                            acc[m][n] = add(fmaf(ar[m], br[n], acc[m][n]), dummy_rng);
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
                            acc[m][n] = add(fmaf(ar[m], br[n], acc[m][n]), dummy_rng);
                    }
                }
            }

            store_rb_tile<TM, TN>(C, dt, bId, M, N, rowBase, colBase, ty, tx, acc);
        }

        template <int BM, int BN, int TM, int TN, bool WRAP, RoundMode RM>
        __global__ __launch_bounds__(256) void regblock_fixedpoint_int_fused_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt,
            int64_t M, int64_t K, int64_t N, bool trans_a, bool trans_b,
            int64_t batch_base, int64_t row_tile_base, int64_t stride_a, int64_t stride_b,
            mptorch::gemm::FixedPointIntMac<float, RM, true, WRAP> mac,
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

            int64_t acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] = 0;

            PhiloxEngine dummy_rng{};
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
                    {
#pragma unroll
                        for (int n = 0; n < TN; ++n)
                            acc[m][n] = mac.step(acc[m][n], ar[m], br[n], dummy_rng);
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
                            acc[m][n] = mac.step(acc[m][n], ar[m], br[n], dummy_rng);
                    }
                }
            }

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
                        {
                            const int64_t out = cBatchOff + r * N + c;
                            if (mac.wide)
                                static_cast<double *>(C)[out] = mac.value64(acc[m][n]);
                            else
                                store_f32(C, out, dt, mac.value(acc[m][n]));
                        }
                    }
                }
            }
        }

        template <RoundMode RM>
        void dispatch_directed_binaryK_split(const mptorch::gemm::GemmShape &s,
                                             const mptorch::gemm::BinaryKSplitArgs &args,
                                             bool fast_a4, bool fast_b4, cudaStream_t stream)
        {
            constexpr int BM = 64, BN = 32;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            const auto mul = mptorch::gemm::make_mul<float, RM>(args.mul, args.mul_c);
            const auto add = args.accumulate_quant
                                 ? mptorch::gemm::make_add<float, RM>(args.acc, args.acc_c)
                                 : BinaryKAdderT<float, RM>{};
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    if (args.accumulate_quant)
                        regblock_binaryK_split_kernel<64, 32, 4, 2, RM, true><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                            b_base, r_base, s.stride_a, s.stride_b, mul, add, fast_a4, fast_b4);
                    else
                        regblock_binaryK_split_kernel<64, 32, 4, 2, RM, false><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                            b_base, r_base, s.stride_a, s.stride_b, mul, add, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
        }

        template <RoundMode RM>
        void dispatch_directed_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                             const mptorch::gemm::BinaryKFusedArgs &args,
                                             bool fast_a4, bool fast_b4, cudaStream_t stream)
        {
            constexpr int BM = 64, BN = 32;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            const auto add = mptorch::gemm::make_add<float, RM>(args.fma, args.fma_c);
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    regblock_binaryK_fused_kernel<64, 32, 4, 2, RM><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, add, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
        }

        template <bool WRAP, RoundMode RM>
        void dispatch_fixedpoint_int_fused(const mptorch::gemm::GemmShape &s,
                                           const mptorch::gemm::FixedPointIntFusedArgs<WRAP> &args,
                                           bool fast_a4, bool fast_b4, cudaStream_t stream)
        {
            constexpr int BM = 64, BN = 32;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            const auto mac = args.template make_mac<float, RM>();
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    regblock_fixedpoint_int_fused_kernel<64, 32, 4, 2, WRAP, RM>
                        <<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                            b_base, r_base, s.stride_a, s.stride_b, mac, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
        }

    } // namespace

    bool launch_regblock_directed_binaryK_split(const mptorch::gemm::GemmShape &s,
                                                const mptorch::gemm::BinaryKSplitArgs &args,
                                                cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm == RoundMode::RNE || s.rm == RoundMode::SR ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 31) / 32) * s.batch;
        if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
            return false;
        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        switch (s.rm)
        {
        case RoundMode::RNA:
            dispatch_directed_binaryK_split<RoundMode::RNA>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RU:
            dispatch_directed_binaryK_split<RoundMode::RU>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RD:
            dispatch_directed_binaryK_split<RoundMode::RD>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RZ:
            dispatch_directed_binaryK_split<RoundMode::RZ>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RO:
            dispatch_directed_binaryK_split<RoundMode::RO>(s, args, fast_a4, fast_b4, stream);
            return true;
        default:
            return false;
        }
    }

    bool launch_regblock_directed_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                                const mptorch::gemm::BinaryKFusedArgs &args,
                                                cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || !args.fma_quant ||
            s.rm == RoundMode::RNE || s.rm == RoundMode::SR ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 31) / 32) * s.batch;
        if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
            return false;
        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        switch (s.rm)
        {
        case RoundMode::RNA:
            dispatch_directed_binaryK_fused<RoundMode::RNA>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RU:
            dispatch_directed_binaryK_fused<RoundMode::RU>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RD:
            dispatch_directed_binaryK_fused<RoundMode::RD>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RZ:
            dispatch_directed_binaryK_fused<RoundMode::RZ>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RO:
            dispatch_directed_binaryK_fused<RoundMode::RO>(s, args, fast_a4, fast_b4, stream);
            return true;
        default:
            return false;
        }
    }

    template <bool WRAP>
    static bool launch_regblock_fixedpoint_int_fused_impl(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::FixedPointIntFusedArgs<WRAP> &args,
        cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm == RoundMode::SR ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        const int64_t tiles = ((s.M + 63) / 64) * ((s.N + 31) / 32) * s.batch;
        if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
            return false;
        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        switch (s.rm)
        {
        case RoundMode::RNE:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RNE>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RNA:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RNA>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RU:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RU>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RD:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RD>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RZ:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RZ>(s, args, fast_a4, fast_b4, stream);
            return true;
        case RoundMode::RO:
            dispatch_fixedpoint_int_fused<WRAP, RoundMode::RO>(s, args, fast_a4, fast_b4, stream);
            return true;
        default:
            return false;
        }
    }

    bool launch_regblock_fixedpoint_int_fused_sat(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::FixedPointIntFusedArgs<false> &args,
        cudaStream_t stream)
    {
        return launch_regblock_fixedpoint_int_fused_impl<false>(s, args, stream);
    }

    bool launch_regblock_fixedpoint_int_fused_wrap(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::FixedPointIntFusedArgs<true> &args,
        cudaStream_t stream)
    {
        return launch_regblock_fixedpoint_int_fused_impl<true>(s, args, stream);
    }

} // namespace mptorch::gemm_cuda
