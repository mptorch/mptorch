// Explicit instantiation of the CPU GEMM kernel for custom_matmul_block with
// a split mac (BlockSplitArgs) under AccumulateAlgorithm::KAHAN in the
// binary64 carrier. Fused block GEMMs share the dense BinaryKFusedArgs
// instantiations via TileSource. The entry points are in
// ../custom_matmul_block_entry.cpp.

#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::AccumulateArgs;
  using mptorch::gemm::BlockSplitArgs;

  template void CpuBackend::launch_accumulated_as<double, AccumulateAlgorithm::KAHAN, BlockSplitArgs>(
      const GemmShape &, const AccumulateArgs<BlockSplitArgs> &,
      const CpuBackend::LaunchContext &, const TileSource<double> &);
} // namespace mptorch::gemm_cpu
