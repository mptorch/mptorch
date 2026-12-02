// CUDA dispatch-key registrations for custom_conv_* ops (single-format,
// palette, cross-family, odd, fixed-point, and counted).
#include "../quant_ops.h"
#include "device_guard.h"
#include <torch/library.h>

#define MPT_CUDA_IMPL(name, fn) m.impl(name, TORCH_FN(mptorch::OnOperandDevice<&fn>::call))

TORCH_LIBRARY_IMPL(mptorch, CUDA, m)
{
    MPT_CUDA_IMPL("custom_conv_binaryK", binaryK_conv_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_mixed", binaryK_conv_mixed_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_fma", binaryK_conv_fma_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_fma_mixed", binaryK_conv_fma_mixed_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp", superfp_conv_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_mixed", superfp_conv_mixed_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_fma", superfp_conv_fma_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_fma_mixed", superfp_conv_fma_mixed_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_superfp", binaryK_superfp_conv_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_binaryK", superfp_binaryK_conv_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_odd", binaryK_conv_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_odd", superfp_conv_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_fma_odd", binaryK_conv_fma_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_fma_odd", superfp_conv_fma_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_mixed_odd", binaryK_conv_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_mixed_odd", superfp_conv_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_fma_mixed_odd", binaryK_conv_fma_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_fma_mixed_odd", superfp_conv_fma_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_superfp_odd", binaryK_superfp_conv_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_binaryK_odd", superfp_binaryK_conv_odd_cuda);
    MPT_CUDA_IMPL("custom_conv_fixedpoint", fixedpoint_conv_cuda);
    MPT_CUDA_IMPL("custom_conv_fixedpoint_fma", fixedpoint_conv_fma_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_counted", binaryK_conv_counted_cuda);
    MPT_CUDA_IMPL("custom_conv_binaryK_fma_counted", binaryK_conv_fma_counted_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_counted", superfp_conv_counted_cuda);
    MPT_CUDA_IMPL("custom_conv_superfp_fma_counted", superfp_conv_fma_counted_cuda);
    MPT_CUDA_IMPL("custom_conv_fixedpoint_counted", fixedpoint_conv_counted_cuda);
    MPT_CUDA_IMPL("custom_conv_fixedpoint_fma_counted", fixedpoint_conv_fma_counted_cuda);
}
