// CUDA elementwise OCP floating-point quantizer kernels, launched from
// quant_entry.cpp over raw pointers (no ATen Tensor headers in this unit).

#include "../common/cast_ocp.h"
#include "quant_kernel.h"
#include "utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace
{

    template <typename scalar_t, RoundMode RM>
    struct OcpQuantizer
    {
        using T = carrier_t<scalar_t>;
        using word_t = typename FloatTraits<T>::word_t;

        BinaryKParamsT<T> p;
        bool preserve_neg_zero;
        int prng_bits;

        __device__ __forceinline__ T eval(T x_f) const
        {
            if (RM == RoundMode::RNE)
                return cast_ocp_nearest_even(x_f, preserve_neg_zero, p);
            if (RM == RoundMode::RNA)
                return cast_ocp_nearest_away(x_f, preserve_neg_zero, p);
            if (RM == RoundMode::RU)
                return cast_ocp_up(x_f, preserve_neg_zero, p);
            if (RM == RoundMode::RD)
                return cast_ocp_down(x_f, preserve_neg_zero, p);
            if (RM == RoundMode::RZ)
                return cast_ocp_zero(x_f, preserve_neg_zero, p);
            if (RM == RoundMode::RO)
                return cast_ocp_odd(x_f, preserve_neg_zero, p);
            return x_f;
        }

        __device__ __forceinline__ T eval_sr(T x_f, word_t rv) const
        {
            return cast_ocp_stochastic(x_f, rv, prng_bits, preserve_neg_zero, p);
        }

        __device__ __forceinline__ scalar_t scalar(scalar_t x) const
        {
            return static_cast<scalar_t>(eval(static_cast<T>(x)));
        }

        __device__ __forceinline__ scalar_t scalar_sr(scalar_t x, word_t rv) const
        {
            return static_cast<scalar_t>(eval_sr(static_cast<T>(x), rv));
        }

        __device__ __forceinline__ float4 vec(float4 x) const
        {
            return SIMDTraits<scalar_t>::process(x, [&](T val, int /*idx*/)
                                                 { return eval(val); });
        }
    };

    template <typename scalar_t>
    void ocp_kernel_impl(const scalar_t *a, scalar_t *o, int64_t size,
                         int man_bits, int exp_bits, int bias, int reserved_codes,
                         RoundMode round_mode, SaturationMode saturation_mode, Domain domain,
                         bool preserve_neg_zero, cudaStream_t stream)
    {
        constexpr int BLOCK_SIZE = 256;
        int64_t elements_per_vec = SIMDTraits<scalar_t>::vec_elems;
        int64_t vec_size = size / elements_per_vec;
        int64_t rem_size = size % elements_per_vec;

        auto launch_kernels = [&](auto quantizer)
        {
            int64_t max_threads = std::max(vec_size, rem_size);
            int grid = grid_for(max_threads, BLOCK_SIZE);
            quant_kernel_all<<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, quantizer);
        };

        const BinaryKParamsT<carrier_t<scalar_t>> p = make_ocp_params<carrier_t<scalar_t>>(
            man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);

        switch (round_mode)
        {
        case RoundMode::RNE:
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RNE>{p, preserve_neg_zero, 0});
            break;
        case RoundMode::RNA:
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RNA>{p, preserve_neg_zero, 0});
            break;
        case RoundMode::RU:
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RU>{p, preserve_neg_zero, 0});
            break;
        case RoundMode::RD:
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RD>{p, preserve_neg_zero, 0});
            break;
        case RoundMode::RZ:
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RZ>{p, preserve_neg_zero, 0});
            break;
        default: // RO
            launch_kernels(OcpQuantizer<scalar_t, RoundMode::RO>{p, preserve_neg_zero, 0});
            break;
        }
    }

    template <typename scalar_t>
    void ocp_kernel_sr_impl(const scalar_t *a, scalar_t *o, int64_t size,
                            int man_bits, int exp_bits, int bias, int reserved_codes,
                            int prng_bits, SaturationMode saturation_mode, Domain domain,
                            bool preserve_neg_zero, cudaStream_t stream,
                            at::PhiloxCudaState rng_args)
    {
        constexpr int BLOCK_SIZE = 256;
        int64_t elements_per_vec = SIMDTraits<scalar_t>::vec_elems;
        int64_t vec_size = size / elements_per_vec;
        int64_t rem_size = size % elements_per_vec;

        const BinaryKParamsT<carrier_t<scalar_t>> p = make_ocp_params<carrier_t<scalar_t>>(
            man_bits, exp_bits, bias, reserved_codes, saturation_mode, domain);
        auto quantizer = OcpQuantizer<scalar_t, RoundMode::SR>{p, preserve_neg_zero, prng_bits};

        int64_t max_threads = std::max(vec_size, rem_size);
        int grid = grid_for(max_threads, BLOCK_SIZE);
        quant_kernel_all_sr<<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, quantizer, rng_args);
    }

    template <typename scalar_t>
    void dispatch_ocp(const void *a, void *o, int64_t size, int man_bits, int exp_bits, int bias,
                      int reserved_codes, int prng_bits, RoundMode round_mode,
                      SaturationMode saturation_mode, Domain domain, bool preserve_neg_zero,
                      cudaStream_t stream, at::PhiloxCudaState rng_args)
    {
        const auto *p_a = static_cast<const scalar_t *>(a);
        auto *p_o = static_cast<scalar_t *>(o);
        if (round_mode != RoundMode::SR)
            ocp_kernel_impl<scalar_t>(p_a, p_o, size, man_bits, exp_bits, bias, reserved_codes,
                                      round_mode, saturation_mode, domain, preserve_neg_zero,
                                      stream);
        else
            ocp_kernel_sr_impl<scalar_t>(p_a, p_o, size, man_bits, exp_bits, bias, reserved_codes,
                                         prng_bits, saturation_mode, domain, preserve_neg_zero,
                                         stream, rng_args);
    }

} // namespace

namespace mptorch::quant_cuda
{

    void launch_ocp(const void *a, void *o, int64_t size, mptorch::GemmDtype dt, int man_bits,
                    int exp_bits, int bias, int reserved_codes, int prng_bits,
                    RoundMode round_mode, SaturationMode saturation_mode, Domain domain,
                    bool preserve_neg_zero, cudaStream_t stream, at::PhiloxCudaState rng_args)
    {
        switch (dt)
        {
        case mptorch::GemmDtype::Double:
            dispatch_ocp<double>(a, o, size, man_bits, exp_bits, bias, reserved_codes, prng_bits,
                                 round_mode, saturation_mode, domain, preserve_neg_zero, stream,
                                 rng_args);
            break;
        case mptorch::GemmDtype::Half:
            dispatch_ocp<c10::Half>(a, o, size, man_bits, exp_bits, bias, reserved_codes,
                                    prng_bits, round_mode, saturation_mode, domain,
                                    preserve_neg_zero, stream, rng_args);
            break;
        case mptorch::GemmDtype::BFloat16:
            dispatch_ocp<c10::BFloat16>(a, o, size, man_bits, exp_bits, bias, reserved_codes,
                                        prng_bits, round_mode, saturation_mode, domain,
                                        preserve_neg_zero, stream, rng_args);
            break;
        default:
            dispatch_ocp<float>(a, o, size, man_bits, exp_bits, bias, reserved_codes, prng_bits,
                                round_mode, saturation_mode, domain, preserve_neg_zero, stream,
                                rng_args);
            break;
        }
    }

} // namespace mptorch::quant_cuda
