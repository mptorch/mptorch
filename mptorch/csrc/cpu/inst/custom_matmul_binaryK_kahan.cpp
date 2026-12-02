// Explicit instantiations of the CPU GEMM kernel for
// custom_matmul_binaryK_accumulated and custom_matmul_binaryK_fma_accumulated.
// They accumulate under AccumulateAlgorithm::KAHAN (compensated summation) in
// the binary32 carrier (float32, float16 and bfloat16 operands). The entry
// points are in ../custom_matmul_accumulated_entry.cpp, and
// ../custom_matmul_kernel.h explains how the instantiations are divided among
// the files in this directory.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::BinaryKSplitArgs;
  using mptorch::gemm::BinaryKFusedArgs;
  using mptorch::gemm::AccumulateArgs;

  template void CpuBackend::launch_accumulated_as<float, AccumulateAlgorithm::KAHAN, BinaryKSplitArgs>(
    const GemmShape &, const AccumulateArgs<BinaryKSplitArgs> &, const CpuBackend::LaunchContext &, const TileSource<float> &);
  template void CpuBackend::launch_accumulated_as<float, AccumulateAlgorithm::KAHAN, BinaryKFusedArgs>(
    const GemmShape &, const AccumulateArgs<BinaryKFusedArgs> &, const CpuBackend::LaunchContext &, const TileSource<float> &);
} // namespace mptorch::gemm_cpu
