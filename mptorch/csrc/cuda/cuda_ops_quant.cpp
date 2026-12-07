// CUDA dispatch-key registrations for elementwise quantizers, scaled quantizers,
// block pack/unpack/quant/project, narrowing, pointwise/PWL, and test-only ops.
#include "../quant_ops.h"
#include "device_guard.h"
#include <torch/library.h>

#define MPT_CUDA_IMPL(name, fn) m.impl(name, TORCH_FN(mptorch::OnOperandDevice<&fn>::call))

TORCH_LIBRARY_IMPL(mptorch, CUDA, m)
{
    MPT_CUDA_IMPL("binaryK_quant", binaryK_quantize_cuda);
    MPT_CUDA_IMPL("fixedpoint_quant", fixedpoint_quantize_cuda);
    MPT_CUDA_IMPL("superfp_quant", superfp_quantize_cuda);
    MPT_CUDA_IMPL("ocp_quant", ocp_quantize_cuda);
    MPT_CUDA_IMPL("binaryK_quant_", binaryK_quantize_cuda_);
    MPT_CUDA_IMPL("fixedpoint_quant_", fixedpoint_quantize_cuda_);
    MPT_CUDA_IMPL("superfp_quant_", superfp_quantize_cuda_);
    MPT_CUDA_IMPL("ocp_quant_", ocp_quantize_cuda_);
    MPT_CUDA_IMPL("binaryK_quant_scaled", binaryK_quantize_scaled_cuda);
    MPT_CUDA_IMPL("superfp_quant_scaled", superfp_quantize_scaled_cuda);
    MPT_CUDA_IMPL("fixedpoint_quant_scaled", fixedpoint_quantize_scaled_cuda);
    MPT_CUDA_IMPL("ocp_quant_scaled", ocp_quantize_scaled_cuda);
    MPT_CUDA_IMPL("binaryK_quant_scaled_1pass", binaryK_quantize_scaled_1pass_cuda);
    MPT_CUDA_IMPL("superfp_quant_scaled_1pass", superfp_quantize_scaled_1pass_cuda);
    MPT_CUDA_IMPL("fixedpoint_quant_scaled_1pass", fixedpoint_quantize_scaled_1pass_cuda);
    MPT_CUDA_IMPL("ocp_quant_scaled_1pass", ocp_quantize_scaled_1pass_cuda);
    MPT_CUDA_IMPL("narrow_float64", narrow_float64_cuda);
    MPT_CUDA_IMPL("_compute_scale", compute_scale_cuda);
    MPT_CUDA_IMPL("block_pack", block_pack_cuda);
    MPT_CUDA_IMPL("block_unpack", block_unpack_cuda);
    MPT_CUDA_IMPL("block_quant", block_quantize_cuda);
    MPT_CUDA_IMPL("block_quant_", block_quantize_cuda_);
    MPT_CUDA_IMPL("block_project", block_project_cuda);
    MPT_CUDA_IMPL("binaryK_pointwise", binaryK_pointwise_cuda);
    MPT_CUDA_IMPL("superfp_pointwise", superfp_pointwise_cuda);
    MPT_CUDA_IMPL("fixedpoint_pointwise", fixedpoint_pointwise_cuda);
    MPT_CUDA_IMPL("ocp_pointwise", ocp_pointwise_cuda);
    MPT_CUDA_IMPL("binaryK_pwl", binaryK_pwl_cuda);
    MPT_CUDA_IMPL("superfp_pwl", superfp_pwl_cuda);
    MPT_CUDA_IMPL("fixedpoint_pwl", fixedpoint_pwl_cuda);
    MPT_CUDA_IMPL("ocp_pwl", ocp_pwl_cuda);
    MPT_CUDA_IMPL("_carrier_odd", carrier_odd_cuda);
    MPT_CUDA_IMPL("_stochastic_cast", stochastic_cast_cuda);
}
