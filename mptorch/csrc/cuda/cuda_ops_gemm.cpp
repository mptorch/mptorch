// CUDA dispatch-key registrations for custom_matmul_* ops (dense, block,
// cross-family, accumulated, odd, fixed-point, and counted).
#include "../quant_ops.h"
#include "device_guard.h"
#include <torch/library.h>

#define MPT_CUDA_IMPL(name, fn) m.impl(name, TORCH_FN(mptorch::OnOperandDevice<&fn>::call))

TORCH_LIBRARY_IMPL(mptorch, CUDA, m)
{
    MPT_CUDA_IMPL("custom_matmul_binaryK", binaryK_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp", superfp_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma", binaryK_matmul_fma_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma", superfp_matmul_fma_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_mixed", binaryK_matmul_mixed_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_mixed", superfp_matmul_mixed_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_mixed", binaryK_matmul_fma_mixed_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_mixed", superfp_matmul_fma_mixed_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_accumulated", binaryK_matmul_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_accumulated", superfp_matmul_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_accumulated", binaryK_matmul_fma_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_accumulated", superfp_matmul_fma_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_block", block_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_superfp", binaryK_superfp_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_binaryK", superfp_binaryK_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_superfp_accumulated", binaryK_superfp_matmul_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_binaryK_accumulated", superfp_binaryK_matmul_accumulated_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_odd", binaryK_matmul_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_odd", superfp_matmul_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_odd", binaryK_matmul_fma_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_odd", superfp_matmul_fma_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_mixed_odd", binaryK_matmul_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_mixed_odd", superfp_matmul_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_mixed_odd", binaryK_matmul_fma_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_mixed_odd", superfp_matmul_fma_mixed_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_superfp_odd", binaryK_superfp_matmul_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_binaryK_odd", superfp_binaryK_matmul_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_accumulated_odd", binaryK_matmul_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_accumulated_odd", superfp_matmul_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_accumulated_odd", binaryK_matmul_fma_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_accumulated_odd", superfp_matmul_fma_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_superfp_accumulated_odd", binaryK_superfp_matmul_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_binaryK_accumulated_odd", superfp_binaryK_matmul_accumulated_odd_cuda);
    MPT_CUDA_IMPL("custom_matmul_fixedpoint", fixedpoint_matmul_cuda);
    MPT_CUDA_IMPL("custom_matmul_fixedpoint_fma", fixedpoint_matmul_fma_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_counted", binaryK_matmul_counted_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_counted", superfp_matmul_counted_cuda);
    MPT_CUDA_IMPL("custom_matmul_binaryK_fma_counted", binaryK_matmul_fma_counted_cuda);
    MPT_CUDA_IMPL("custom_matmul_superfp_fma_counted", superfp_matmul_fma_counted_cuda);
    MPT_CUDA_IMPL("custom_matmul_fixedpoint_counted", fixedpoint_matmul_counted_cuda);
    MPT_CUDA_IMPL("custom_matmul_fixedpoint_fma_counted", fixedpoint_matmul_fma_counted_cuda);
}
