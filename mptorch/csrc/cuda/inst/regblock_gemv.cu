// Dedicated binary32 M == 1 GEMV / 1D-output reduction kernels.
//
// Accelerates both single-token linear projections (M == 1) and qsum/qmean
// reductions (ones[1, K] @ X) without wasting 15/16 of a 16x16 GEMM CTA:
//   - trans_b == true  (B stored [N, K]): each warp cooperatively loads 32x32
//     tiles of B coalesced along K into bank-conflict-free shared memory
//     Bs[32][33], then each lane sequentially reduces its row over k = 0..K-1.
//   - trans_b == false (B stored [K, N]): 256 threads load 256-element chunks
//     of A[0, k] into shared memory and stream B[k, cId] coalesced along N.
//
// Every output executes its reduction in strict sequential k = 0..K-1 order,
// matching CPU and custom_matmul_kernel bit for bit.

#include "../carrier_sgemm_kernel.cuh"

namespace mptorch::gemm_cuda
{

    using namespace carrier_detail;

    namespace
    {

        template <class StepOp>
        __global__ __launch_bounds__(256) void gemv_m1_tb_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt, int64_t K, int64_t N,
            int64_t batch_base, int64_t stride_a, int64_t stride_b, StepOp step)
        {
            // 8 warps per CTA, each warp owns 32 output columns (rows of B^T).
            __shared__ float As[32];
            __shared__ float Bs[8][32][33];

            const int tid = threadIdx.x;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.y);
            const int64_t warpColBase = (static_cast<int64_t>(blockIdx.x) * 8 + warp) * 32;
            const int64_t cId = warpColBase + lane;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            float acc = 0.0f;

            for (int64_t k0 = 0; k0 < K; k0 += 32)
            {
                const int64_t k_rem = K - k0;
                const int k_len = k_rem < 32 ? static_cast<int>(k_rem) : 32;

                if (tid < 32)
                {
                    As[tid] = (tid < k_len) ? load_f32(A, aOff + k0 + tid, dt) : 0.0f;
                }
                __syncthreads();

                // Warp cooperatively loads 32 rows x k_len columns coalesced along K.
                for (int r = 0; r < 32; ++r)
                {
                    const int64_t col = warpColBase + r;
                    Bs[warp][r][lane] = (col < N && lane < k_len)
                                            ? load_f32(B, bOff + col * K + k0 + lane, dt)
                                            : 0.0f;
                }
                __syncwarp();

                if (cId < N)
                {
                    if (k_len == 32)
                    {
#pragma unroll 4
                        for (int kk = 0; kk < 32; ++kk)
                            acc = step(acc, As[kk], Bs[warp][lane][kk]);
                    }
                    else
                    {
                        for (int kk = 0; kk < k_len; ++kk)
                            acc = step(acc, As[kk], Bs[warp][lane][kk]);
                    }
                }
                __syncthreads();
            }

            if (cId < N)
                store_f32(C, bId * N + cId, dt, acc);
        }

        template <class StepOp>
        __global__ __launch_bounds__(256) void gemv_m1_nb_kernel(
            const void *__restrict__ A, const void *__restrict__ B, void *__restrict__ C,
            mptorch::GemmDtype dt, int64_t K, int64_t N,
            int64_t batch_base, int64_t stride_a, int64_t stride_b, StepOp step)
        {
            __shared__ float As[256];

            const int tid = threadIdx.x;
            const int64_t bId = batch_base + static_cast<int64_t>(blockIdx.y);
            const int64_t cId = static_cast<int64_t>(blockIdx.x) * 256 + tid;
            const int64_t aOff = bId * stride_a;
            const int64_t bOff = bId * stride_b;

            float acc = 0.0f;
            for (int64_t k0 = 0; k0 < K; k0 += 256)
            {
                const int64_t k_rem = K - k0;
                const int k_len = k_rem < 256 ? static_cast<int>(k_rem) : 256;
                As[tid] = (tid < k_len) ? load_f32(A, aOff + k0 + tid, dt) : 0.0f;
                __syncthreads();

                if (cId < N)
                {
                    for (int kk = 0; kk < k_len; ++kk)
                    {
                        const float b_val = load_f32(B, bOff + (k0 + kk) * N + cId, dt);
                        acc = step(acc, As[kk], b_val);
                    }
                }
                __syncthreads();
            }

            if (cId < N)
                store_f32(C, bId * N + cId, dt, acc);
        }

        struct CarrierFusedStep
        {
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
                return fmaf(a, b, acc);
            }
        };

        template <bool HAS_ACC>
        struct GemvBinaryKRneSplitStep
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

        struct GemvBinaryKRneFusedStep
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

        template <RoundMode RM, bool HAS_ACC>
        struct GemvBinaryKDirectedSplitStep
        {
            BinaryKMultiplierT<float, RM> mul;
            BinaryKAdderT<float, RM> add;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
                PhiloxEngine rng{};
                const float prod = mul(a, b, rng);
                const float sum = FloatTraits<float>::rn_add(acc, prod);
                if constexpr (HAS_ACC)
                    return add(sum, rng);
                else
                    return sum;
            }
        };

        template <RoundMode RM>
        struct GemvBinaryKDirectedFusedStep
        {
            BinaryKAdderT<float, RM> add;
            __device__ __forceinline__ float operator()(float acc, float a, float b) const
            {
                PhiloxEngine rng{};
                return add(fmaf(a, b, acc), rng);
            }
        };

        template <bool HAS_ACC>
        struct GemvSuperfpRneSplitStep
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

        struct GemvSuperfpRneFusedStep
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
        struct GemvFixedPointFastSplitStep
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

        template <class StepOp>
        void launch_gemv_m1(const mptorch::gemm::GemmShape &s, const StepOp &step, cudaStream_t stream)
        {
            const int64_t grid_x = (s.N + 255) / 256;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int by = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), by);
                if (s.trans_b)
                    gemv_m1_tb_kernel<<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.K, s.N, b_base, s.stride_a, s.stride_b, step);
                else
                    gemv_m1_nb_kernel<<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.K, s.N, b_base, s.stride_a, s.stride_b, step);
                check_carrier_launch();
            }
        }

    } // namespace

    bool launch_gemv_m1_carrier(const mptorch::gemm::GemmShape &s, cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        launch_gemv_m1(s, CarrierFusedStep{}, stream);
        return true;
    }

    bool launch_gemv_m1_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::BinaryKFusedArgs &args,
                                      cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.N <= 0 || s.K <= 0 || s.batch <= 0 ||
            s.rm == RoundMode::SR)
            return false;
        if (!args.fma_quant)
        {
            launch_gemv_m1(s, CarrierFusedStep{}, stream);
            return true;
        }
        if (s.rm == RoundMode::RNE && args.fma_c.is_signed &&
            args.fma_c.sub == SubnormalsMode::SUBNORMALS)
        {
            const BinaryKParams pa = make_binaryK_params<float>(
                args.fma.man_bits, args.fma.exp_bits, args.fma.bias,
                true, args.fma_c.sat, args.fma_c.domain, false);
            if (pa.fast_rne)
            {
                launch_gemv_m1(s, GemvBinaryKRneFusedStep{pa}, stream);
                return true;
            }
        }
        switch (s.rm)
        {
        case RoundMode::RNE:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RNE>{
                                  mptorch::gemm::make_add<float, RoundMode::RNE>(args.fma, args.fma_c)},
                           stream);
            return true;
        case RoundMode::RNA:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RNA>{
                                  mptorch::gemm::make_add<float, RoundMode::RNA>(args.fma, args.fma_c)},
                           stream);
            return true;
        case RoundMode::RU:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RU>{
                                  mptorch::gemm::make_add<float, RoundMode::RU>(args.fma, args.fma_c)},
                           stream);
            return true;
        case RoundMode::RD:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RD>{
                                  mptorch::gemm::make_add<float, RoundMode::RD>(args.fma, args.fma_c)},
                           stream);
            return true;
        case RoundMode::RZ:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RZ>{
                                  mptorch::gemm::make_add<float, RoundMode::RZ>(args.fma, args.fma_c)},
                           stream);
            return true;
        case RoundMode::RO:
            launch_gemv_m1(s, GemvBinaryKDirectedFusedStep<RoundMode::RO>{
                                  mptorch::gemm::make_add<float, RoundMode::RO>(args.fma, args.fma_c)},
                           stream);
            return true;
        default:
            return false;
        }
    }

    bool launch_gemv_m1_binaryK_split(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::BinaryKSplitArgs &args,
                                      cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.N <= 0 || s.K <= 0 || s.batch <= 0 ||
            s.rm == RoundMode::SR)
            return false;
        if (s.rm == RoundMode::RNE && args.mul_c.is_signed &&
            args.mul_c.sub == SubnormalsMode::SUBNORMALS)
        {
            const BinaryKParams pm = make_binaryK_params<float>(
                args.mul.man_bits, args.mul.exp_bits, args.mul.bias,
                true, args.mul_c.sat, args.mul_c.domain, false);
            if (pm.fast_rne)
            {
                if (!args.accumulate_quant)
                {
                    launch_gemv_m1(s, GemvBinaryKRneSplitStep<false>{pm, BinaryKParams{}}, stream);
                    return true;
                }
                if (args.acc_c.is_signed && args.acc_c.sub == SubnormalsMode::SUBNORMALS)
                {
                    const BinaryKParams pa = make_binaryK_params<float>(
                        args.acc.man_bits, args.acc.exp_bits, args.acc.bias,
                        true, args.acc_c.sat, args.acc_c.domain, false);
                    if (pa.fast_rne)
                    {
                        launch_gemv_m1(s, GemvBinaryKRneSplitStep<true>{pm, pa}, stream);
                        return true;
                    }
                }
            }
        }
        auto run_dir = [&](auto rm_tag) -> bool
        {
            constexpr RoundMode RM = decltype(rm_tag)::value;
            const auto mul = mptorch::gemm::make_mul<float, RM>(args.mul, args.mul_c);
            if (args.accumulate_quant)
                launch_gemv_m1(s, GemvBinaryKDirectedSplitStep<RM, true>{
                                      mul, mptorch::gemm::make_add<float, RM>(args.acc, args.acc_c)},
                               stream);
            else
                launch_gemv_m1(s, GemvBinaryKDirectedSplitStep<RM, false>{mul, BinaryKAdderT<float, RM>{}},
                               stream);
            return true;
        };
        switch (s.rm)
        {
        case RoundMode::RNE:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RNE>{});
        case RoundMode::RNA:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RNA>{});
        case RoundMode::RU:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RU>{});
        case RoundMode::RD:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RD>{});
        case RoundMode::RZ:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RZ>{});
        case RoundMode::RO:
            return run_dir(std::integral_constant<RoundMode, RoundMode::RO>{});
        default:
            return false;
        }
    }

    bool launch_gemv_m1_superfp_fused(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::SuperfpFusedArgs &args,
                                      cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!args.fma_quant)
        {
            launch_gemv_m1(s, CarrierFusedStep{}, stream);
            return true;
        }
        if (s.rm != RoundMode::RNE || !args.fma_c.is_signed)
            return false;
        const SuperfpParams pa = make_superfp_params<float>(
            args.fma.man_bits, args.fma.exp_bits, args.fma.normal_binades, args.fma.bias,
            true, args.fma_c.sat, args.fma_c.domain);
        if (!pa.fast_rne)
            return false;
        launch_gemv_m1(s, GemvSuperfpRneFusedStep{pa}, stream);
        return true;
    }

    bool launch_gemv_m1_superfp_split(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::SuperfpSplitArgs &args,
                                      cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.rm != RoundMode::RNE ||
            s.N <= 0 || s.K <= 0 || s.batch <= 0 || !args.mul_c.is_signed)
            return false;
        const SuperfpParams pm = make_superfp_params<float>(
            args.mul.man_bits, args.mul.exp_bits, args.mul.normal_binades, args.mul.bias,
            true, args.mul_c.sat, args.mul_c.domain);
        if (!pm.fast_rne)
            return false;
        if (!args.accumulate_quant)
        {
            launch_gemv_m1(s, GemvSuperfpRneSplitStep<false>{pm, SuperfpParams{}}, stream);
            return true;
        }
        if (!args.acc_c.is_signed)
            return false;
        const SuperfpParams pa = make_superfp_params<float>(
            args.acc.man_bits, args.acc.exp_bits, args.acc.normal_binades, args.acc.bias,
            true, args.acc_c.sat, args.acc_c.domain);
        if (!pa.fast_rne)
            return false;
        launch_gemv_m1(s, GemvSuperfpRneSplitStep<true>{pm, pa}, stream);
        return true;
    }

    bool launch_gemv_m1_fixedpoint_split(const mptorch::gemm::GemmShape &s,
                                         const mptorch::gemm::FixedPointSplitArgs &args,
                                         cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M != 1 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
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
        switch (s.rm)
        {
        case RoundMode::RNE:
            launch_gemv_m1(s, GemvFixedPointFastSplitStep<RoundMode::RNE>{fm, fa}, stream);
            return true;
        case RoundMode::RU:
            launch_gemv_m1(s, GemvFixedPointFastSplitStep<RoundMode::RU>{fm, fa}, stream);
            return true;
        case RoundMode::RD:
            launch_gemv_m1(s, GemvFixedPointFastSplitStep<RoundMode::RD>{fm, fa}, stream);
            return true;
        case RoundMode::RZ:
            launch_gemv_m1(s, GemvFixedPointFastSplitStep<RoundMode::RZ>{fm, fa}, stream);
            return true;
        default:
            return false;
        }
    }

} // namespace mptorch::gemm_cuda
