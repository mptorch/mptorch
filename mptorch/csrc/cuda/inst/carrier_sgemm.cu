// Single instantiation unit for dedicated 2D register-blocked binary32
// carrier SGEMM kernels (FusedMac<IdentityAdder>, BlockMac with IdentityAdder,
// and AccumulateAlgorithm::BLOCK with carrier FusedMac inner sum).

#include "../carrier_sgemm_kernel.cuh"

namespace mptorch::gemm_cuda
{

    using namespace carrier_detail;

    bool launch_carrier_sgemm_dense(const mptorch::gemm::GemmShape &s, cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;

        // Pick 128x128 (8x8/thread) when enough CTAs saturate SMs, else 64x64 (4x4/thread).
        // For very tiny matrices (< 48x48 and batch == 1), let the 16x16 kernel handle it.
        const int64_t tiles128 = ((s.M + 127) / 128) * ((s.N + 127) / 128) * s.batch;
        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        const bool use128 = (tiles128 >= 24) && (s.M >= 64) && (s.N >= 64);
        if (!use128 && tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);
        const bool fast_c4 = is_f32 && (s.N % 4 == 0) && is_16b_aligned(s.c);

        const int BM = use128 ? 128 : 64;
        const int BN = use128 ? 128 : 64;
        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;

        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                if (use128)
                {
                    carrier_sgemm_dense_kernel<128, 128, 8, 8><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, fast_a4, fast_b4, fast_c4);
                }
                else
                {
                    carrier_sgemm_dense_kernel<64, 64, 4, 4><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, fast_a4, fast_b4, fast_c4);
                }
                check_carrier_launch();
            }
        }
        return true;
    }

    bool launch_carrier_sgemm_block(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::BlockOperandT<float> &ba,
                                    const mptorch::gemm::BlockOperandT<float> &bb,
                                    bool fused, cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;

        const int64_t tiles128 = ((s.M + 127) / 128) * ((s.N + 127) / 128) * s.batch;
        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        const bool use128 = (tiles128 >= 24) && (s.M >= 64) && (s.N >= 64);
        if (!use128 && tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_c4 = is_f32 && (s.N % 4 == 0) && is_16b_aligned(s.c);

        const int BM = use128 ? 128 : 64;
        const int BN = use128 ? 128 : 64;
        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;

        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                if (use128)
                {
                    if (fused)
                        carrier_sgemm_block_kernel<128, 128, 8, 8, true><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                            b_base, r_base, s.stride_a, s.stride_b, ba, bb, fast_c4);
                    else
                        carrier_sgemm_block_kernel<128, 128, 8, 8, false><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                            b_base, r_base, s.stride_a, s.stride_b, ba, bb, fast_c4);
                }
                else
                {
                    if (fused)
                        carrier_sgemm_block_kernel<64, 64, 4, 4, true><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                            b_base, r_base, s.stride_a, s.stride_b, ba, bb, fast_c4);
                    else
                        carrier_sgemm_block_kernel<64, 64, 4, 4, false><<<grid, 256, 0, stream>>>(
                            s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                            b_base, r_base, s.stride_a, s.stride_b, ba, bb, fast_c4);
                }
                check_carrier_launch();
            }
        }
        return true;
    }

    template <class OuterAdder>
    static void launch_block_acc_typed(const mptorch::gemm::GemmShape &s, int block_size,
                                       bool outer_quant, const OuterAdder &outer,
                                       bool fast_a4, bool fast_b4, bool fast_c4,
                                       cudaStream_t stream)
    {
        // Use 64x64 (4x4/thread) so blk[4][4] + tot[4][4] = 32 floats fits
        // cleanly at >= 2 CTAs/SM with zero register spills.
        constexpr int BM = 64;
        constexpr int BN = 64;
        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;

        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                carrier_sgemm_block_acc_kernel<64, 64, 4, 4, OuterAdder><<<grid, 256, 0, stream>>>(
                    s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                    b_base, r_base, s.stride_a, s.stride_b,
                    block_size, outer_quant, outer, fast_a4, fast_b4, fast_c4);
                check_carrier_launch();
            }
        }
    }

    bool launch_carrier_sgemm_block_acc_binaryK(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::AccumulateArgs<mptorch::gemm::BinaryKFusedArgs> &args,
        cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (args.base.fma_quant || args.alg != AccumulateAlgorithm::BLOCK)
            return false;
        if (args.block_size < BK || (args.block_size % BK) != 0)
            return false;
        if (args.outer_quant && s.rm == RoundMode::SR)
            return false;

        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);
        const bool fast_c4 = is_f32 && (s.N % 4 == 0) && is_16b_aligned(s.c);

        if (!args.outer_quant)
        {
            IdentityAdder<float> id{};
            launch_block_acc_typed(s, args.block_size, false, id, fast_a4, fast_b4, fast_c4, stream);
            return true;
        }

        switch (s.rm)
        {
        case RoundMode::RNE:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RNE>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RNA:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RNA>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RU:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RU>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RD:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RD>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RZ:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RZ>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RO:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RO>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        default:
            return false;
        }
    }

    bool launch_fast_rne_binaryK_split(const mptorch::gemm::GemmShape &s,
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
        }

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        if (args.accumulate_quant)
        {
            constexpr int BM = 64, BN = 32;
            const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
            if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
                return false;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_rne_binaryK_split_kernel<64, 32, 4, 2, 2, true><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, pm, pa, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
            return true;
        }
        else
        {
            constexpr int BM = 64, BN = 64;
            const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
            if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
                return false;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_rne_binaryK_split_kernel<64, 64, 4, 4, 1, false><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, pm, pa, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
            return true;
        }
    }

    bool launch_fast_rne_binaryK_fused(const mptorch::gemm::GemmShape &s,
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

        constexpr int BM = 64, BN = 64;
        const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;
        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                fast_rne_binaryK_fused_kernel<64, 64, 4, 4, 1><<<grid, 256, 0, stream>>>(
                    s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                    b_base, r_base, s.stride_a, s.stride_b, pa, fast_a4, fast_b4);
                check_carrier_launch();
            }
        }
        return true;
    }

    bool launch_fast_fixedpoint_split(const mptorch::gemm::GemmShape &s,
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

        constexpr int BM = 64, BN = 64;
        const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;
        auto run = [&](auto rm_tag)
        {
            constexpr RoundMode RM = decltype(rm_tag)::value;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_fixedpoint_split_kernel<64, 64, 4, 4, 2, RM><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, fm, fa, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
        };
        switch (s.rm)
        {
        case RoundMode::RNE:
            run(std::integral_constant<RoundMode, RoundMode::RNE>{});
            return true;
        case RoundMode::RU:
            run(std::integral_constant<RoundMode, RoundMode::RU>{});
            return true;
        case RoundMode::RD:
            run(std::integral_constant<RoundMode, RoundMode::RD>{});
            return true;
        case RoundMode::RZ:
            run(std::integral_constant<RoundMode, RoundMode::RZ>{});
            return true;
        default:
            return false;
        }
    }

    bool launch_fast_rne_superfp_split(const mptorch::gemm::GemmShape &s,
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
        }

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        if (args.accumulate_quant)
        {
            constexpr int BM = 64, BN = 32;
            const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
            if (tiles < 12 && (s.M * s.N * s.batch) < 16384)
                return false;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_rne_superfp_split_kernel<64, 32, 4, 2, 1, true><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, pm, pa, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
            return true;
        }
        else
        {
            constexpr int BM = 64, BN = 64;
            const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
            if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
                return false;
            const int64_t grid_x = (s.N + BN - 1) / BN;
            const int64_t total_row_tiles = (s.M + BM - 1) / BM;
            for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
            {
                const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
                for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
                {
                    const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                    const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                    fast_rne_superfp_split_kernel<64, 64, 4, 4, 1, false><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                        b_base, r_base, s.stride_a, s.stride_b, pm, pa, fast_a4, fast_b4);
                    check_carrier_launch();
                }
            }
            return true;
        }
    }

    bool launch_fast_rne_superfp_fused(const mptorch::gemm::GemmShape &s,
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

        constexpr int BM = 64, BN = 64;
        const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);

        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;
        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                fast_rne_superfp_fused_kernel<64, 64, 4, 4, 1><<<grid, 256, 0, stream>>>(
                    s.a, s.b, s.c, s.dt, s.M, s.K, s.N, s.trans_a, s.trans_b,
                    b_base, r_base, s.stride_a, s.stride_b, pa, fast_a4, fast_b4);
                check_carrier_launch();
            }
        }
        return true;
    }

    bool launch_fast_rne_block_binaryK(const mptorch::gemm::GemmShape &s,
                                       const mptorch::gemm::BlockOperandT<float> &ba,
                                       const mptorch::gemm::BlockOperandT<float> &bb,
                                       const mptorch::gemm::BinaryKWidths &acc,
                                       const mptorch::gemm::BinaryKCommon &acc_c,
                                       bool fused, cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.rm != RoundMode::RNE ||
            s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (!acc_c.is_signed || acc_c.sub != SubnormalsMode::SUBNORMALS)
            return false;
        const BinaryKParams pa = make_binaryK_params<float>(
            acc.man_bits, acc.exp_bits, acc.bias, true, acc_c.sat, acc_c.domain, false);
        if (!pa.fast_rne)
            return false;

        constexpr int BM = 64, BN = 64;
        const int64_t tiles = ((s.M + BM - 1) / BM) * ((s.N + BN - 1) / BN) * s.batch;
        if (tiles < 8 && (s.M * s.N * s.batch) < 16384)
            return false;

        const int64_t grid_x = (s.N + BN - 1) / BN;
        const int64_t total_row_tiles = (s.M + BM - 1) / BM;
        for (int64_t b_base = 0; b_base < s.batch; b_base += MAX_GRID_YZ)
        {
            const unsigned int bz = static_cast<unsigned int>(std::min(MAX_GRID_YZ, s.batch - b_base));
            for (int64_t r_base = 0; r_base < total_row_tiles; r_base += MAX_GRID_YZ)
            {
                const unsigned int gy = static_cast<unsigned int>(std::min(MAX_GRID_YZ, total_row_tiles - r_base));
                const dim3 grid(static_cast<unsigned int>(grid_x), gy, bz);
                if (fused)
                    fast_rne_block_binaryK_kernel<64, 64, 4, 4, 1, true><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                        b_base, r_base, s.stride_a, s.stride_b, ba, bb, pa);
                else
                    fast_rne_block_binaryK_kernel<64, 64, 4, 4, 1, false><<<grid, 256, 0, stream>>>(
                        s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                        b_base, r_base, s.stride_a, s.stride_b, ba, bb, pa);
                check_carrier_launch();
            }
        }
        return true;
    }

    bool launch_carrier_sgemm_block_acc_superfp(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::AccumulateArgs<mptorch::gemm::SuperfpFusedArgs> &args,
        cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (args.base.fma_quant || args.alg != AccumulateAlgorithm::BLOCK)
            return false;
        if (args.block_size < BK || (args.block_size % BK) != 0)
            return false;
        if (args.outer_quant && s.rm == RoundMode::SR)
            return false;

        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_a4 = is_f32 && (((s.trans_a ? s.M : s.K) % 4) == 0) && (s.stride_a % 4 == 0) && is_16b_aligned(s.a);
        const bool fast_b4 = is_f32 && (((s.trans_b ? s.K : s.N) % 4) == 0) && (s.stride_b % 4 == 0) && is_16b_aligned(s.b);
        const bool fast_c4 = is_f32 && (s.N % 4 == 0) && is_16b_aligned(s.c);

        if (!args.outer_quant)
        {
            IdentityAdder<float> id{};
            launch_block_acc_typed(s, args.block_size, false, id, fast_a4, fast_b4, fast_c4, stream);
            return true;
        }
        switch (s.rm)
        {
        case RoundMode::RNE:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RNE>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RNA:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RNA>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RU:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RU>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RD:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RD>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RZ:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RZ>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        case RoundMode::RO:
            launch_block_acc_typed(s, args.block_size, true,
                                   mptorch::gemm::make_add<float, RoundMode::RO>(args.outer, args.outer_c),
                                   fast_a4, fast_b4, fast_c4, stream);
            return true;
        default:
            return false;
        }
    }

    template <bool FUSED, class OuterAdder>
    static void launch_block_acc_block_typed(const mptorch::gemm::GemmShape &s,
                                             const mptorch::gemm::BlockOperandT<float> &ba,
                                             const mptorch::gemm::BlockOperandT<float> &bb,
                                             int block_size, bool outer_quant, const OuterAdder &outer,
                                             bool fast_c4, cudaStream_t stream)
    {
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
                carrier_sgemm_block_acc_block_kernel<64, 64, 4, 4, FUSED, OuterAdder>
                    <<<grid, 256, 0, stream>>>(s.a, s.b, s.c, s.dt, s.M, s.K, s.N,
                                               b_base, r_base, s.stride_a, s.stride_b, ba, bb,
                                               block_size, outer_quant, outer, fast_c4);
                check_carrier_launch();
            }
        }
    }

    bool launch_carrier_sgemm_block_acc_block(
        const mptorch::gemm::GemmShape &s,
        const mptorch::gemm::BlockOperandT<float> &ba,
        const mptorch::gemm::BlockOperandT<float> &bb,
        int block_size, bool outer_quant,
        const mptorch::gemm::BinaryKWidths &outer_w,
        const mptorch::gemm::BinaryKCommon &outer_c,
        bool fused, cudaStream_t stream)
    {
        if (s.dt == mptorch::GemmDtype::Double || s.M <= 0 || s.N <= 0 || s.K <= 0 || s.batch <= 0)
            return false;
        if (block_size < BK || (block_size % BK) != 0)
            return false;
        if (outer_quant && s.rm == RoundMode::SR)
            return false;

        const int64_t tiles64 = ((s.M + 63) / 64) * ((s.N + 63) / 64) * s.batch;
        if (tiles64 < 4 && (s.M * s.N * s.batch) < 16384)
            return false;

        const bool is_f32 = (s.dt == mptorch::GemmDtype::Float);
        const bool fast_c4 = is_f32 && (s.N % 4 == 0) && is_16b_aligned(s.c);

        auto dispatch = [&](auto fused_tag) -> bool
        {
            constexpr bool F = decltype(fused_tag)::value;
            if (!outer_quant)
            {
                IdentityAdder<float> id{};
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, false, id, fast_c4, stream);
                return true;
            }
            switch (s.rm)
            {
            case RoundMode::RNE:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RNE>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            case RoundMode::RNA:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RNA>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            case RoundMode::RU:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RU>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            case RoundMode::RD:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RD>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            case RoundMode::RZ:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RZ>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            case RoundMode::RO:
                launch_block_acc_block_typed<F>(s, ba, bb, block_size, true,
                                                mptorch::gemm::make_add<float, RoundMode::RO>(outer_w, outer_c),
                                                fast_c4, stream);
                return true;
            default:
                return false;
            }
        };
        return fused ? dispatch(std::true_type{}) : dispatch(std::false_type{});
    }

} // namespace mptorch::gemm_cuda
