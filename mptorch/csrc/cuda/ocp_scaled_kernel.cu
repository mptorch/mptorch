// CUDA scaled OCP floating-point quantizer kernels, launched from
// quant_entry.cpp over raw pointers (no ATen Tensor headers in this unit).

#include "../common/cast_ocp.h"
#include "quant_kernel.h"
#include "scaled_quant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using namespace mptorch_cuda_scaled;

namespace
{

    template <typename scalar_t, RoundMode RM>
    struct OcpScaled
    {
        using T = carrier_t<scalar_t>;
        using word_t = typename FloatTraits<T>::word_t;

        BinaryKParamsT<T> p;
        bool preserve_neg_zero;
        int prng_bits;

        __device__ __forceinline__ T eval(T x) const
        {
            if (RM == RoundMode::RNE)
                return cast_ocp_nearest_even(x, preserve_neg_zero, p);
            if (RM == RoundMode::RNA)
                return cast_ocp_nearest_away(x, preserve_neg_zero, p);
            if (RM == RoundMode::RU)
                return cast_ocp_up(x, preserve_neg_zero, p);
            if (RM == RoundMode::RD)
                return cast_ocp_down(x, preserve_neg_zero, p);
            if (RM == RoundMode::RZ)
                return cast_ocp_zero(x, preserve_neg_zero, p);
            return cast_ocp_odd(x, preserve_neg_zero, p);
        }

        __device__ __forceinline__ T scaled(T x, T s) const { return div_rn(eval(mul_rn(x, s)), s); }

        __device__ __forceinline__ T scaled_sr(T x, T s, word_t rv) const
        {
            return div_rn(cast_ocp_stochastic(mul_rn(x, s), rv, prng_bits, preserve_neg_zero, p),
                          s);
        }
    };

    template <typename scalar_t>
    void ocp_scaled_impl(const void *a_raw, void *o_raw, int64_t size, const void *s_raw,
                         ScaleShape l, bool single, int man_bits, int exp_bits, int bias,
                         int reserved_codes, int prng_bits, RoundMode rm, SaturationMode sat,
                         Domain dom, bool preserve_neg_zero, cudaStream_t stream,
                         at::PhiloxCudaState rng_args)
    {
        using T = carrier_t<scalar_t>;
        const auto *a = static_cast<const scalar_t *>(a_raw);
        auto *o = static_cast<scalar_t *>(o_raw);
        const auto *s = static_cast<const T *>(s_raw);
        const BinaryKParamsT<T> p =
            make_ocp_params<T>(man_bits, exp_bits, bias, reserved_codes, sat, dom);
        switch (rm)
        {
        case RoundMode::RNE:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RNE>{p, preserve_neg_zero, 0}, stream);
            break;
        case RoundMode::RNA:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RNA>{p, preserve_neg_zero, 0}, stream);
            break;
        case RoundMode::RU:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RU>{p, preserve_neg_zero, 0}, stream);
            break;
        case RoundMode::RD:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RD>{p, preserve_neg_zero, 0}, stream);
            break;
        case RoundMode::RZ:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RZ>{p, preserve_neg_zero, 0}, stream);
            break;
        case RoundMode::RO:
            launch_scaled(a, o, size, s, l, single,
                          OcpScaled<scalar_t, RoundMode::RO>{p, preserve_neg_zero, 0}, stream);
            break;
        default: // SR
            launch_scaled_sr(a, o, size, s, l, single,
                             OcpScaled<scalar_t, RoundMode::SR>{p, preserve_neg_zero, prng_bits},
                             stream, rng_args);
            break;
        }
    }

    template <typename scalar_t>
    void ocp_scaled_1pass_impl(const void *a_raw, void *o_raw, int64_t rows, int64_t cols,
                               int64_t block_size, double target, int64_t margin, double eps,
                               bool pow2, int man_bits, int exp_bits, int bias, int reserved_codes,
                               int prng_bits, RoundMode rm, SaturationMode sat, Domain dom,
                               bool preserve_neg_zero, cudaStream_t stream,
                               at::PhiloxCudaState rng_args)
    {
        using T = carrier_t<scalar_t>;
        const auto *a = static_cast<const scalar_t *>(a_raw);
        auto *o = static_cast<scalar_t *>(o_raw);
        const BinaryKParamsT<T> p =
            make_ocp_params<T>(man_bits, exp_bits, bias, reserved_codes, sat, dom);
        switch (rm)
        {
        case RoundMode::RNE:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RNE>{p, preserve_neg_zero, 0},
                                stream);
            break;
        case RoundMode::RNA:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RNA>{p, preserve_neg_zero, 0},
                                stream);
            break;
        case RoundMode::RU:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RU>{p, preserve_neg_zero, 0},
                                stream);
            break;
        case RoundMode::RD:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RD>{p, preserve_neg_zero, 0},
                                stream);
            break;
        case RoundMode::RZ:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RZ>{p, preserve_neg_zero, 0},
                                stream);
            break;
        case RoundMode::RO:
            launch_scaled_1pass(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                OcpScaled<scalar_t, RoundMode::RO>{p, preserve_neg_zero, 0},
                                stream);
            break;
        default: // SR
            launch_scaled_1pass_sr(
                a, o, rows, cols, block_size, target, margin, eps, pow2,
                OcpScaled<scalar_t, RoundMode::SR>{p, preserve_neg_zero, prng_bits}, stream,
                rng_args);
            break;
        }
    }

} // namespace

namespace mptorch::quant_cuda
{

    void launch_ocp_scaled(const void *a, void *o, int64_t size, mptorch::GemmDtype dt,
                           const void *s, ScaleShape l, bool single, int man_bits, int exp_bits,
                           int bias, int reserved_codes, int prng_bits, RoundMode round_mode,
                           SaturationMode saturation_mode, Domain domain, bool preserve_neg_zero,
                           cudaStream_t stream, at::PhiloxCudaState rng_args)
    {
        switch (dt)
        {
        case mptorch::GemmDtype::Double:
            ocp_scaled_impl<double>(a, o, size, s, l, single, man_bits, exp_bits, bias,
                                    reserved_codes, prng_bits, round_mode, saturation_mode, domain,
                                    preserve_neg_zero, stream, rng_args);
            break;
        case mptorch::GemmDtype::Half:
            ocp_scaled_impl<c10::Half>(a, o, size, s, l, single, man_bits, exp_bits, bias,
                                       reserved_codes, prng_bits, round_mode, saturation_mode,
                                       domain, preserve_neg_zero, stream, rng_args);
            break;
        case mptorch::GemmDtype::BFloat16:
            ocp_scaled_impl<c10::BFloat16>(a, o, size, s, l, single, man_bits, exp_bits, bias,
                                           reserved_codes, prng_bits, round_mode, saturation_mode,
                                           domain, preserve_neg_zero, stream, rng_args);
            break;
        default:
            ocp_scaled_impl<float>(a, o, size, s, l, single, man_bits, exp_bits, bias,
                                   reserved_codes, prng_bits, round_mode, saturation_mode, domain,
                                   preserve_neg_zero, stream, rng_args);
            break;
        }
    }

    void launch_ocp_scaled_1pass(const void *a, void *o, int64_t rows, int64_t cols,
                                 int64_t block_size, mptorch::GemmDtype dt, double target,
                                 int64_t margin, double eps, bool pow2, int man_bits, int exp_bits,
                                 int bias, int reserved_codes, int prng_bits, RoundMode round_mode,
                                 SaturationMode saturation_mode, Domain domain,
                                 bool preserve_neg_zero, cudaStream_t stream,
                                 at::PhiloxCudaState rng_args)
    {
        switch (dt)
        {
        case mptorch::GemmDtype::Double:
            ocp_scaled_1pass_impl<double>(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                          man_bits, exp_bits, bias, reserved_codes, prng_bits,
                                          round_mode, saturation_mode, domain, preserve_neg_zero,
                                          stream, rng_args);
            break;
        case mptorch::GemmDtype::Half:
            ocp_scaled_1pass_impl<c10::Half>(a, o, rows, cols, block_size, target, margin, eps,
                                             pow2, man_bits, exp_bits, bias, reserved_codes,
                                             prng_bits, round_mode, saturation_mode, domain,
                                             preserve_neg_zero, stream, rng_args);
            break;
        case mptorch::GemmDtype::BFloat16:
            ocp_scaled_1pass_impl<c10::BFloat16>(a, o, rows, cols, block_size, target, margin, eps,
                                                 pow2, man_bits, exp_bits, bias, reserved_codes,
                                                 prng_bits, round_mode, saturation_mode, domain,
                                                 preserve_neg_zero, stream, rng_args);
            break;
        default:
            ocp_scaled_1pass_impl<float>(a, o, rows, cols, block_size, target, margin, eps, pow2,
                                         man_bits, exp_bits, bias, reserved_codes, prng_bits,
                                         round_mode, saturation_mode, domain, preserve_neg_zero,
                                         stream, rng_args);
            break;
        }
    }

} // namespace mptorch::quant_cuda
