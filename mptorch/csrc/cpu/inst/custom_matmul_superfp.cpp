// Explicit instantiations of the CPU GEMM kernel for custom_matmul_superfp and
// custom_matmul_superfp_mixed. They accumulate under AccumulateAlgorithm::NAIVE
// (one running sum) in the binary32 carrier (float32, float16 and bfloat16
// operands). The entry points are in ../custom_matmul_entry.cpp, and
// ../custom_matmul_kernel.h explains how the instantiations are divided among
// the files in this directory.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::SuperfpSplitArgs;
  using mptorch::gemm::SuperfpSplitMixedArgs;

  template void CpuBackend::launch_as<float, SuperfpSplitArgs>(
      const GemmShape &, const SuperfpSplitArgs &, const CpuBackend::LaunchContext &, const TileSource<float> &);
  template void CpuBackend::launch_as<float, SuperfpSplitMixedArgs>(
      const GemmShape &, const SuperfpSplitMixedArgs &, const CpuBackend::LaunchContext &, const TileSource<float> &);
} // namespace mptorch::gemm_cpu
