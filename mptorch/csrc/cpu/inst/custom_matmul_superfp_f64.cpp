// Explicit instantiations of the CPU GEMM kernel for custom_matmul_superfp and
// custom_matmul_superfp_mixed. They accumulate under AccumulateAlgorithm::NAIVE
// (one running sum) in the binary64 carrier (float64 operands). The entry
// points are in ../custom_matmul_entry.cpp, and ../custom_matmul_kernel.h
// explains how the instantiations are divided among the files in this
// directory.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::SuperfpSplitArgs;
  using mptorch::gemm::SuperfpSplitMixedArgs;

  template void CpuBackend::launch_as<double, SuperfpSplitArgs>(
      const GemmShape &, const SuperfpSplitArgs &, const CpuBackend::LaunchContext &, const TileSource<double> &);
  template void CpuBackend::launch_as<double, SuperfpSplitMixedArgs>(
      const GemmShape &, const SuperfpSplitMixedArgs &, const CpuBackend::LaunchContext &, const TileSource<double> &);
} // namespace mptorch::gemm_cpu
