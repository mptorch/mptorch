// The binary32 Four Over Six CUDA kernels of block_pack, block_quant and
// block_quant_: cuda/block_kernel.cuh's FOS templates instantiated for float,
// compiled in their own translation unit so they build in parallel with the
// non-FOS kernels in cuda/block_kernel.cu.

#include "block_kernel.cuh"

namespace mptorch::block_cuda
{
    void launch_block_pack_fos(const BlockPackJob &j, const BlockFormatParams &p, const BlockCast &c,
                               at::PhiloxCudaState rng, cudaStream_t stream)
    {
        launch_pack_carrier<float, true>(j, p, c, rng, stream);
    }
} // namespace mptorch::block_cuda
