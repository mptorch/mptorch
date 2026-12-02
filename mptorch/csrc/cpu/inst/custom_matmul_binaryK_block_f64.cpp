// Explicit instantiations of the CPU GEMM kernel for
// custom_matmul_binaryK_accumulated and custom_matmul_binaryK_fma_accumulated.
// They accumulate under AccumulateAlgorithm::BLOCK (a sum per block of
// products, added to the running total) in the binary64 carrier (float64
// operands). The entry points are in ../custom_matmul_accumulated_entry.cpp,
// and ../custom_matmul_kernel.h explains how the instantiations are divided
// among the files in this directory.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::BinaryKSplitArgs;
  using mptorch::gemm::BinaryKFusedArgs;
  using mptorch::gemm::AccumulateArgs;

  template void CpuBackend::launch_accumulated_as<double, AccumulateAlgorithm::BLOCK, BinaryKSplitArgs>(
    const GemmShape &, const AccumulateArgs<BinaryKSplitArgs> &, const CpuBackend::LaunchContext &, const TileSource<double> &);
  template void CpuBackend::launch_accumulated_as<double, AccumulateAlgorithm::BLOCK, BinaryKFusedArgs>(
    const GemmShape &, const AccumulateArgs<BinaryKFusedArgs> &, const CpuBackend::LaunchContext &, const TileSource<double> &);
} // namespace mptorch::gemm_cpu
