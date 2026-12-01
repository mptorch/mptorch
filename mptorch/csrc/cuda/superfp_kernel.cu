// CUDA elementwise superfp quantizers (superfp_quantize_cuda and its in-place
// twin superfp_quantize_cuda_): dispatches over storage dtype and rounding
// mode using common/cast_superfp.h, 16-byte vectorized loads (vector_load.h),
// and per-element Philox streams under stochastic rounding.

#include "../common/cast_superfp.h"
#include "../common/stochastic_host.h"
#include "../common/dispatch.h"
#include "../quant_ops.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty_like.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "utils.cuh"
#include "vector_load.h"

using namespace at;

namespace
{

    // The superfp twin of binaryK_kernel.cu's BinaryKQuantizer: the
    // per-thread quantizer of one launch, which the kernel takes by value so
    // that it is placed in the constant bank. `p` is a SuperfpParams built
    // once on the host by make_superfp_params (the region boundaries, the
    // rounding masks and the clipping range), so no element derives those
    // constants again. T is the carrier the cast rounds in, double for a
    // float64 tensor and float for every other dtype, and the rounding mode
    // is a template parameter so that each instantiation holds exactly one
    // cast body.
    template <typename scalar_t, RoundMode RM>
    struct SuperfpQuantizer
    {
        using T = carrier_t<scalar_t>;
        using word_t = typename FloatTraits<T>::word_t;

        SuperfpParamsT<T> p;
        bool is_signed;
        int prng_bits;

        __device__ __forceinline__ T eval(T x_f) const
        {
            if (RM == RoundMode::RNE)
                return cast_superfp_nearest_even(x_f, is_signed, p);
            if (RM == RoundMode::RNA)
                return cast_superfp_nearest_away(x_f, is_signed, p);
            if (RM == RoundMode::RU)
                return cast_superfp_up(x_f, is_signed, p);
            if (RM == RoundMode::RD)
                return cast_superfp_down(x_f, is_signed, p);
            if (RM == RoundMode::RZ)
                return cast_superfp_zero(x_f, is_signed, p);
            if (RM == RoundMode::RO)
                return cast_superfp_odd(x_f, is_signed, p);
            return x_f;
        }

        __device__ __forceinline__ T eval_sr(T x_f, word_t rv) const
        {
            return cast_superfp_stochastic(x_f, rv, prng_bits, is_signed, p);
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

    // The six deterministic modes: build the parameters once, then launch
    // the requested mode's instantiation of quant_kernel_all. The grid covers
    // max(vector count, remainder count) threads because the kernel uses the
    // same thread index for the vector body and for the scalar tail.
    template <typename scalar_t>
    void superfp_kernel_impl(const scalar_t *a, scalar_t *o, int64_t size,
                             int man_bits, int exp_bits, int normal_binades, int bias,
                             bool is_signed, RoundMode round_mode,
                             SaturationMode saturation_mode, Domain domain)
    {
        constexpr int BLOCK_SIZE = 256;
        int64_t elements_per_vec = SIMDTraits<scalar_t>::vec_elems;
        int64_t vec_size = size / elements_per_vec;
        int64_t rem_size = size % elements_per_vec;

        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        auto launch_kernels = [&](auto quantizer)
        {
            int64_t max_threads = std::max(vec_size, rem_size);
            int grid = grid_for(max_threads, BLOCK_SIZE);
            quant_kernel_all<<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, quantizer);
        };

        const SuperfpParamsT<carrier_t<scalar_t>> p = make_superfp_params<carrier_t<scalar_t>>(
            man_bits, exp_bits, normal_binades, bias, is_signed, saturation_mode, domain);

        switch (round_mode)
        {
        case RoundMode::RNE:
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RNE>{p, is_signed, 0});
            break;
        case RoundMode::RNA:
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RNA>{p, is_signed, 0});
            break;
        case RoundMode::RU:
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RU>{p, is_signed, 0});
            break;
        case RoundMode::RD:
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RD>{p, is_signed, 0});
            break;
        case RoundMode::RZ:
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RZ>{p, is_signed, 0});
            break;
        default: // RO
            launch_kernels(SuperfpQuantizer<scalar_t, RoundMode::RO>{p, is_signed, 0});
            break;
        }
    }

    // RoundMode::SR: one launch of quant_kernel_all_sr with a (seed, offset)
    // pair taken from ATen's generator; the kernel derives each element's
    // random word from that pair and the element's own index.
    template <typename scalar_t>
    void superfp_kernel_sr_impl(const scalar_t *a,
                                scalar_t *o, int64_t size,
                                int man_bits, int exp_bits, int normal_binades, int bias, int prng_bits,
                                bool is_signed, SaturationMode saturation_mode, Domain domain)
    {
        constexpr int BLOCK_SIZE = 256;
        int64_t elements_per_vec = SIMDTraits<scalar_t>::vec_elems;
        int64_t vec_size = size / elements_per_vec;
        int64_t rem_size = size % elements_per_vec;

        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        const SuperfpParamsT<carrier_t<scalar_t>> p = make_superfp_params<carrier_t<scalar_t>>(
            man_bits, exp_bits, normal_binades, bias, is_signed, saturation_mode, domain);
        auto quantizer = SuperfpQuantizer<scalar_t, RoundMode::SR>{p, is_signed, prng_bits};

        int64_t max_threads = std::max(vec_size, rem_size);
        int grid = grid_for(max_threads, BLOCK_SIZE);
        at::PhiloxCudaState rng_args = quant_rng_engine_inputs();
        quant_kernel_all_sr<<<grid, BLOCK_SIZE, 0, stream>>>(a, o, size, quantizer, rng_args);
    }

    // The body of both entry points, like binaryK_quantize_into
    // (cuda/binaryK_kernel.cu): `o` is `a` itself for the in-place op.
    void superfp_quantize_into(const Tensor &a, Tensor &o, int64_t man_bits, int64_t exp_bits,
                               int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed,
                               int64_t round_mode, int64_t saturation_mode)
    {
        // SR_B and SR_C run as SR, with the variant recorded in prng_bits
        // (common/stochastic_host.h).
        {
            int variant;
            round_mode = mptorch::sr_canonical(round_mode, variant);
            if (variant >= 0)
                prng_bits = mptorch::sr_encode(prng_bits, variant, "superfp_quant");
        }
        const int64_t size = a.numel(); // an int would overflow past 2^31 elements
        if (size == 0)
            return;
        RoundMode round_mode_ = static_cast<RoundMode>(round_mode);
        const SaturationMode saturation_mode_ = saturation_of(static_cast<int>(saturation_mode));
        const Domain domain_ = domain_of(static_cast<int>(saturation_mode));

        const int man_bits_ = static_cast<int>(man_bits);
        const int exp_bits_ = static_cast<int>(exp_bits);
        const int normal_binades_ = static_cast<int>(normal_binades);
        const int bias_ = static_cast<int>(bias);
        const int prng_bits_ = static_cast<int>(prng_bits);

        MPTORCH_DISPATCH_QUANT_TYPES(a.scalar_type(), "superfp_quantize_cuda", [&]
                                        {
            const scalar_t *p_a = a.data_ptr<scalar_t>();
            scalar_t *p_o = o.data_ptr<scalar_t>();

            if (round_mode_ != RoundMode::SR)
            {
                superfp_kernel_impl<scalar_t>(
                    p_a, p_o, size, man_bits_, exp_bits_, normal_binades_, bias_, is_signed,
                    round_mode_, saturation_mode_, domain_);
            }
            else
            {
                superfp_kernel_sr_impl<scalar_t>(
                    p_a, p_o, size, man_bits_, exp_bits_, normal_binades_, bias_, prng_bits_,
                    is_signed, saturation_mode_, domain_);
            } });
    }

} // namespace

Tensor superfp_quantize_cuda(
    Tensor a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias,
    int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
    // The format, and under SR its random bits, checked before anything
    // is built from them (common/stochastic_host.h).
    mptorch::check_quantizer_format(
        mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
        mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "superfp_quant");
    // The input is made contiguous, and aligned to 16 bytes for the kernel's
    // vector loads, for the reasons binaryK_quantize_cuda gives.
    auto a_c = mptorch::vector_loadable(a);
    auto o = empty_like(a_c);
    superfp_quantize_into(a_c, o, man_bits, exp_bits, normal_binades, bias, prng_bits, is_signed,
                          round_mode, saturation_mode);
    return o;
}

// mptorch::superfp_quant_: the same rounding written over `a`, which is
// checked rather than copied, as in binaryK_quantize_cuda_.
void superfp_quantize_cuda_(
    Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias,
    int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode)
{
    mptorch::check_vector_loadable_in_place(a, "superfp_quant_", "superfp_quant");
    // The format, and under SR its random bits, checked before anything
    // is built from them (common/stochastic_host.h).
    mptorch::check_quantizer_format(
        mptorch::superfp_format(man_bits, exp_bits, normal_binades, bias, saturation_mode),
        mptorch::carrier_bits(a.scalar_type() == at::kDouble), prng_bits, round_mode, "superfp_quant");
    superfp_quantize_into(a, a, man_bits, exp_bits, normal_binades, bias, prng_bits, is_signed,
                          round_mode, saturation_mode);
}
