// Explicit instantiation of the CUDA GEMM kernel for custom_matmul_block's
// split mac under AccumulateAlgorithm::TREE in the binary64 carrier. The entry
// points are in ../custom_matmul_block_entry.cpp.

#include "../custom_matmul_kernel.cuh"

namespace mptorch::gemm_cuda
{
    using mptorch::gemm::AccumulateArgs;
    using mptorch::gemm::BlockSplitArgs;

    template void CudaBackend::launch_accumulated_as<double, AccumulateAlgorithm::TREE, BlockSplitArgs>(
        const GemmShape &, const AccumulateArgs<BlockSplitArgs> &, const CudaBackend::LaunchContext &);
} // namespace mptorch::gemm_cuda
