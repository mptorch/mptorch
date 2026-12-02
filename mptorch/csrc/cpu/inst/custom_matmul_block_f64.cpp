// Explicit instantiation of the CPU GEMM kernel for custom_matmul_block with
// a split mac (BlockSplitArgs) under AccumulateAlgorithm::NAIVE in the
// binary64 carrier. Fused block GEMMs share the dense BinaryKFusedArgs
// instantiations via TileSource. The entry points are in
// ../custom_matmul_block_entry.cpp.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::BlockSplitArgs;

  template void CpuBackend::launch_as<double, BlockSplitArgs>(
      const GemmShape &, const BlockSplitArgs &, const CpuBackend::LaunchContext &,
      const TileSource<double> &);
} // namespace mptorch::gemm_cpu
