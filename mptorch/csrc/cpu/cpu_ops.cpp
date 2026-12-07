// The CPU dispatch-key registrations: binds each op that quant_ops.cpp
// declares to its CPU implementation (declared in quant_ops.h, defined in the
// files of this directory). Each op's schema is declared once, in
// quant_ops.cpp's TORCH_LIBRARY block, and each backend registers its
// implementations under its own dispatch key in a block like this one, so a
// call to torch.ops.mptorch.<op> reaches the CPU, CUDA or MPS function
// according to the device of its tensors. cuda/cuda_ops_{conv,gemm,quant}.cpp
// and mps/mps_ops.cpp are this file's twins, meta/meta_ops.cpp registers the
// Meta key, and autograd_ops.cpp the Autograd key.

#include "../quant_ops.h"
#include <torch/library.h>

TORCH_LIBRARY_IMPL(mptorch, CPU, m)
{
  m.impl("binaryK_quant", TORCH_FN(binaryK_quantize_cpu));
  m.impl("superfp_quant", TORCH_FN(superfp_quantize_cpu));
  m.impl("binaryK_quant_", TORCH_FN(binaryK_quantize_cpu_));
  m.impl("superfp_quant_", TORCH_FN(superfp_quantize_cpu_));
  m.impl("fixedpoint_quant", TORCH_FN(fixedpoint_quantize_cpu));
  m.impl("fixedpoint_quant_", TORCH_FN(fixedpoint_quantize_cpu_));
  m.impl("ocp_quant", TORCH_FN(ocp_quantize_cpu));
  m.impl("ocp_quant_", TORCH_FN(ocp_quantize_cpu_));
  m.impl("narrow_float64", TORCH_FN(narrow_float64_cpu));
  m.impl("_compute_scale", TORCH_FN(compute_scale_cpu));
  m.impl("custom_matmul_binaryK", TORCH_FN(binaryK_matmul_cpu));
  m.impl("custom_matmul_superfp", TORCH_FN(superfp_matmul_cpu));
  m.impl("custom_matmul_binaryK_fma", TORCH_FN(binaryK_matmul_fma_cpu));
  m.impl("custom_matmul_superfp_fma", TORCH_FN(superfp_matmul_fma_cpu));
  m.impl("custom_matmul_binaryK_mixed", TORCH_FN(binaryK_matmul_mixed_cpu));
  m.impl("custom_matmul_superfp_mixed", TORCH_FN(superfp_matmul_mixed_cpu));
  m.impl("custom_matmul_binaryK_fma_mixed", TORCH_FN(binaryK_matmul_fma_mixed_cpu));
  m.impl("custom_matmul_superfp_fma_mixed", TORCH_FN(superfp_matmul_fma_mixed_cpu));
  m.impl("custom_matmul_binaryK_accumulated", TORCH_FN(binaryK_matmul_accumulated_cpu));
  m.impl("custom_matmul_superfp_accumulated", TORCH_FN(superfp_matmul_accumulated_cpu));
  m.impl("custom_matmul_binaryK_fma_accumulated", TORCH_FN(binaryK_matmul_fma_accumulated_cpu));
  m.impl("custom_matmul_superfp_fma_accumulated", TORCH_FN(superfp_matmul_fma_accumulated_cpu));
  m.impl("custom_conv_binaryK", TORCH_FN(binaryK_conv_cpu));
  m.impl("custom_conv_binaryK_mixed", TORCH_FN(binaryK_conv_mixed_cpu));
  m.impl("custom_conv_binaryK_fma", TORCH_FN(binaryK_conv_fma_cpu));
  m.impl("custom_conv_binaryK_fma_mixed", TORCH_FN(binaryK_conv_fma_mixed_cpu));
  m.impl("custom_conv_superfp", TORCH_FN(superfp_conv_cpu));
  m.impl("custom_conv_superfp_mixed", TORCH_FN(superfp_conv_mixed_cpu));
  m.impl("custom_conv_superfp_fma", TORCH_FN(superfp_conv_fma_cpu));
  m.impl("custom_conv_superfp_fma_mixed", TORCH_FN(superfp_conv_fma_mixed_cpu));
  m.impl("block_pack", TORCH_FN(block_pack_cpu));
  m.impl("block_unpack", TORCH_FN(block_unpack_cpu));
  m.impl("block_quant", TORCH_FN(block_quantize_cpu));
  m.impl("block_quant_", TORCH_FN(block_quantize_cpu_));
  m.impl("custom_matmul_block", TORCH_FN(block_matmul_cpu));
  m.impl("custom_matmul_binaryK_superfp", TORCH_FN(binaryK_superfp_matmul_cpu));
  m.impl("custom_matmul_superfp_binaryK", TORCH_FN(superfp_binaryK_matmul_cpu));
  m.impl("custom_matmul_binaryK_superfp_accumulated", TORCH_FN(binaryK_superfp_matmul_accumulated_cpu));
  m.impl("custom_matmul_superfp_binaryK_accumulated", TORCH_FN(superfp_binaryK_matmul_accumulated_cpu));
  m.impl("custom_conv_binaryK_superfp", TORCH_FN(binaryK_superfp_conv_cpu));
  m.impl("custom_conv_superfp_binaryK", TORCH_FN(superfp_binaryK_conv_cpu));
  m.impl("custom_matmul_binaryK_odd", TORCH_FN(binaryK_matmul_odd_cpu));
  m.impl("custom_matmul_superfp_odd", TORCH_FN(superfp_matmul_odd_cpu));
  m.impl("custom_matmul_binaryK_fma_odd", TORCH_FN(binaryK_matmul_fma_odd_cpu));
  m.impl("custom_matmul_superfp_fma_odd", TORCH_FN(superfp_matmul_fma_odd_cpu));
  m.impl("_carrier_odd", TORCH_FN(carrier_odd_cpu));
  m.impl("_stochastic_cast", TORCH_FN(stochastic_cast_cpu));
  m.impl("custom_matmul_binaryK_mixed_odd", TORCH_FN(binaryK_matmul_mixed_odd_cpu));
  m.impl("custom_matmul_superfp_mixed_odd", TORCH_FN(superfp_matmul_mixed_odd_cpu));
  m.impl("custom_matmul_binaryK_fma_mixed_odd", TORCH_FN(binaryK_matmul_fma_mixed_odd_cpu));
  m.impl("custom_matmul_superfp_fma_mixed_odd", TORCH_FN(superfp_matmul_fma_mixed_odd_cpu));
  m.impl("custom_matmul_binaryK_superfp_odd", TORCH_FN(binaryK_superfp_matmul_odd_cpu));
  m.impl("custom_matmul_superfp_binaryK_odd", TORCH_FN(superfp_binaryK_matmul_odd_cpu));
  m.impl("custom_conv_binaryK_odd", TORCH_FN(binaryK_conv_odd_cpu));
  m.impl("custom_conv_superfp_odd", TORCH_FN(superfp_conv_odd_cpu));
  m.impl("custom_conv_binaryK_fma_odd", TORCH_FN(binaryK_conv_fma_odd_cpu));
  m.impl("custom_conv_superfp_fma_odd", TORCH_FN(superfp_conv_fma_odd_cpu));
  m.impl("custom_conv_binaryK_mixed_odd", TORCH_FN(binaryK_conv_mixed_odd_cpu));
  m.impl("custom_conv_superfp_mixed_odd", TORCH_FN(superfp_conv_mixed_odd_cpu));
  m.impl("custom_conv_binaryK_fma_mixed_odd", TORCH_FN(binaryK_conv_fma_mixed_odd_cpu));
  m.impl("custom_conv_superfp_fma_mixed_odd", TORCH_FN(superfp_conv_fma_mixed_odd_cpu));
  m.impl("custom_conv_binaryK_superfp_odd", TORCH_FN(binaryK_superfp_conv_odd_cpu));
  m.impl("custom_conv_superfp_binaryK_odd", TORCH_FN(superfp_binaryK_conv_odd_cpu));
  m.impl("custom_matmul_binaryK_accumulated_odd", TORCH_FN(binaryK_matmul_accumulated_odd_cpu));
  m.impl("custom_matmul_superfp_accumulated_odd", TORCH_FN(superfp_matmul_accumulated_odd_cpu));
  m.impl("custom_matmul_binaryK_fma_accumulated_odd", TORCH_FN(binaryK_matmul_fma_accumulated_odd_cpu));
  m.impl("custom_matmul_superfp_fma_accumulated_odd", TORCH_FN(superfp_matmul_fma_accumulated_odd_cpu));
  m.impl("custom_matmul_binaryK_superfp_accumulated_odd", TORCH_FN(binaryK_superfp_matmul_accumulated_odd_cpu));
  m.impl("custom_matmul_superfp_binaryK_accumulated_odd", TORCH_FN(superfp_binaryK_matmul_accumulated_odd_cpu));
  m.impl("binaryK_quant_scaled", TORCH_FN(binaryK_quantize_scaled_cpu));
  m.impl("superfp_quant_scaled", TORCH_FN(superfp_quantize_scaled_cpu));
  m.impl("fixedpoint_quant_scaled", TORCH_FN(fixedpoint_quantize_scaled_cpu));
  m.impl("ocp_quant_scaled", TORCH_FN(ocp_quantize_scaled_cpu));
  m.impl("binaryK_quant_scaled_1pass", TORCH_FN(binaryK_quantize_scaled_1pass_cpu));
  m.impl("superfp_quant_scaled_1pass", TORCH_FN(superfp_quantize_scaled_1pass_cpu));
  m.impl("fixedpoint_quant_scaled_1pass", TORCH_FN(fixedpoint_quantize_scaled_1pass_cpu));
  m.impl("ocp_quant_scaled_1pass", TORCH_FN(ocp_quantize_scaled_1pass_cpu));
  m.impl("block_project", TORCH_FN(block_project_cpu));
  m.impl("custom_matmul_fixedpoint", TORCH_FN(fixedpoint_matmul_cpu));
  m.impl("custom_matmul_fixedpoint_fma", TORCH_FN(fixedpoint_matmul_fma_cpu));
  m.impl("custom_conv_fixedpoint", TORCH_FN(fixedpoint_conv_cpu));
  m.impl("custom_conv_fixedpoint_fma", TORCH_FN(fixedpoint_conv_fma_cpu));
  m.impl("binaryK_pointwise", TORCH_FN(binaryK_pointwise_cpu));
  m.impl("superfp_pointwise", TORCH_FN(superfp_pointwise_cpu));
  m.impl("fixedpoint_pointwise", TORCH_FN(fixedpoint_pointwise_cpu));
  m.impl("ocp_pointwise", TORCH_FN(ocp_pointwise_cpu));
  m.impl("binaryK_pwl", TORCH_FN(binaryK_pwl_cpu));
  m.impl("superfp_pwl", TORCH_FN(superfp_pwl_cpu));
  m.impl("fixedpoint_pwl", TORCH_FN(fixedpoint_pwl_cpu));
  m.impl("ocp_pwl", TORCH_FN(ocp_pwl_cpu));
  m.impl("custom_matmul_binaryK_counted", TORCH_FN(binaryK_matmul_counted_cpu));
  m.impl("custom_matmul_superfp_counted", TORCH_FN(superfp_matmul_counted_cpu));
  m.impl("custom_matmul_binaryK_fma_counted", TORCH_FN(binaryK_matmul_fma_counted_cpu));
  m.impl("custom_matmul_superfp_fma_counted", TORCH_FN(superfp_matmul_fma_counted_cpu));
  m.impl("custom_conv_binaryK_counted", TORCH_FN(binaryK_conv_counted_cpu));
  m.impl("custom_conv_binaryK_fma_counted", TORCH_FN(binaryK_conv_fma_counted_cpu));
  m.impl("custom_conv_superfp_counted", TORCH_FN(superfp_conv_counted_cpu));
  m.impl("custom_conv_superfp_fma_counted", TORCH_FN(superfp_conv_fma_counted_cpu));
  m.impl("custom_matmul_fixedpoint_counted", TORCH_FN(fixedpoint_matmul_counted_cpu));
  m.impl("custom_matmul_fixedpoint_fma_counted", TORCH_FN(fixedpoint_matmul_fma_counted_cpu));
  m.impl("custom_conv_fixedpoint_counted", TORCH_FN(fixedpoint_conv_counted_cpu));
  m.impl("custom_conv_fixedpoint_fma_counted", TORCH_FN(fixedpoint_conv_fma_counted_cpu));
}
