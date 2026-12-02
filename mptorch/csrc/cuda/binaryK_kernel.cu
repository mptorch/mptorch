// CUDA elementwise binaryK quantizer kernels, launched from quant_entry.cpp
// over raw pointers (no ATen Tensor headers in this translation unit).

#include "../common/cast_binaryK.h"
#include "quant_kernel.h"
#include "utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace
{

    template <typename scalar_t, RoundMode RM>
    struct BinaryKQuantizer
    {
        using T = carrier_t<scalar_t>;
        using word_t = typename FloatTraits<T>::word_t;

        BinaryKParamsT<T> p;
        bool is_signed;
        SubnormalsMode sub_mode;
        int prng_bits;

        __device__ __forceinline__ T eval(T x_f) const
        {
            if (RM == RoundMode::RNE)
                return cast_binaryK_nearest_even(x_f, is_signed, sub_mode, p);
            if (RM == RoundMode::RNA)
                return cast_binaryK_nearest_away(x_f, is_signed, sub_mode, p);
            if (RM == RoundMode::RU)
                return cast_binaryK_up(x_f, is_signed, sub_mode, p);
            if (RM == RoundMode::RD)
                return cast_binaryK_down(x_f, is_signed, sub_mode, p);
            if (RM == RoundMode::RZ)
                return cast_binaryK_zero(x_f, is_signed, sub_mode, p);
            if (RM == RoundMode::RO)
                return cast_binaryK_odd(x_f, is_signed, sub_mode, p);
            return x_f;
        }

        __device__ __forceinline__ T eval_sr(T x_f, word_t rv) const
        {
            return cast_binaryK_stochastic(x_f, rv, prng_bits, is_signed, sub_mode, p);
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

    template <class T>
    BinaryKParamsT<T> binaryK_params(int K, int P, int bias, bool is_signed,
                                     SaturationMode saturation_mode, Domain domain,
                                     SubnormalsMode subnormals_mode)
    {
        const int man_bits = P - 1;
        const int exp_bits = is_signed ? K - P : K - P + 1;
        return make_binaryK_params<T>(man_bits, exp_bits, bias, is_signed, saturation_mode, domain,
                                      subnormals_mode == SubnormalsMode::EXTENDED_NORMALS);
    }

    template <typename scalar_t>
    void binaryK_kernel_impl(const scalar_t *a, scalar_t *o, int64_t size,
                             int K, int P, int bias, bool is_signed,
                             RoundMode round_mode,
                             SaturationMode saturation_mode, Domain domain,
                             SubnormalsMode subnormals_mode, cudaStream_t stream)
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

        const BinaryKParamsT<carrier_t<scalar_t>> p =
            binaryK_params<carrier_t<scalar_t>>(K, P, bias, is_signed, saturation_mode, domain, subnormals_mode);

        switch (round_mode)
        {
        case RoundMode::RNE:
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RNE>{p, is_signed, subnormals_mode, 0});
            break;
        case RoundMode::RNA:
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RNA>{p, is_signed, subnormals_mode, 0});
            break;
        case RoundMode::RU:
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RU>{p, is_signed, subnormals_mode, 0});
            break;
        case RoundMode::RD:
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RD>{p, is_signed, subnormals_mode, 0});
            break;
        case RoundMode::RZ:
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RZ>{p, is_signed, subnormals_mode, 0});
            break;
        default: // RO
            launch_kernels(BinaryKQuantizer<scalar_t, RoundMode::RO>{p, is_signed, subnormals_mode, 0});
            break;
        }
    }

    template <typename scalar_t>
    void binaryK_kernel_sr_impl(const scalar_t *a,
                                scalar_t *o, int64_t size,
                                int K, int P, int bias, int prng_bits, bool is_signed,
                                SaturationMode saturation_mode, Domain domain,
                                SubnormalsMode subnormals_mode, cudaStream_t stream,
                                at::PhiloxCudaState rng_args)
    {
        constexpr int BLOCK_SIZE = 256;
        int64_t elements_per_vec = SIMDTraits<scalar_t>::vec_elems;
        int64_t vec_size = size / elements_per_vec;
        int64_t rem_size = size % elements_per_vec;

        const BinaryKParamsT<carrier_t<scalar_t>> p =
            binaryK_params<carrier_t<scalar_t>>(K, P, bias, is_signed, saturation_mode, domain, subnormals_mode);
        auto quantizer =
            BinaryKQuantizer<scalar_t, RoundMode::SR>{p, is_signed, subnormals_mode, prng_bits};

        int64_t max_threads = std::max(vec_size, rem_size);
        int grid = grid_for(max_threads, BLOCK_SIZE);
        quant_kernel_all_sr<<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, quantizer, rng_args);
    }

    template <typename scalar_t>
    void dispatch_binaryK(const void *a, void *o, int64_t size, int K, int P, int bias,
                          int prng_bits, bool is_signed, RoundMode round_mode,
                          SaturationMode saturation_mode, Domain domain,
                          SubnormalsMode subnormals_mode, cudaStream_t stream,
                          at::PhiloxCudaState rng_args)
    {
        const auto *p_a = static_cast<const scalar_t *>(a);
        auto *p_o = static_cast<scalar_t *>(o);
        if (round_mode != RoundMode::SR)
            binaryK_kernel_impl<scalar_t>(p_a, p_o, size, K, P, bias, is_signed, round_mode,
                                          saturation_mode, domain, subnormals_mode, stream);
        else
            binaryK_kernel_sr_impl<scalar_t>(p_a, p_o, size, K, P, bias, prng_bits, is_signed,
                                             saturation_mode, domain, subnormals_mode, stream,
                                             rng_args);
    }

} // namespace

namespace mptorch::quant_cuda
{

    void launch_binaryK(const void *a, void *o, int64_t size, mptorch::GemmDtype dt, int K, int P,
                        int bias, int prng_bits, bool is_signed, RoundMode round_mode,
                        SaturationMode saturation_mode, Domain domain,
                        SubnormalsMode subnormals_mode, cudaStream_t stream,
                        at::PhiloxCudaState rng_args)
    {
        switch (dt)
        {
        case mptorch::GemmDtype::Double:
            dispatch_binaryK<double>(a, o, size, K, P, bias, prng_bits, is_signed, round_mode,
                                     saturation_mode, domain, subnormals_mode, stream, rng_args);
            break;
        case mptorch::GemmDtype::Half:
            dispatch_binaryK<c10::Half>(a, o, size, K, P, bias, prng_bits, is_signed, round_mode,
                                        saturation_mode, domain, subnormals_mode, stream, rng_args);
            break;
        case mptorch::GemmDtype::BFloat16:
            dispatch_binaryK<c10::BFloat16>(a, o, size, K, P, bias, prng_bits, is_signed,
                                            round_mode, saturation_mode, domain, subnormals_mode,
                                            stream, rng_args);
            break;
        default:
            dispatch_binaryK<float>(a, o, size, K, P, bias, prng_bits, is_signed, round_mode,
                                    saturation_mode, domain, subnormals_mode, stream, rng_args);
            break;
        }
    }

} // namespace mptorch::quant_cuda
