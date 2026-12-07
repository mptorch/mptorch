#pragma once

// The CUDA backend as the shared drivers (common/gemm_host.h and its
// siblings) see it: a launch context, and one `launch` overload per kind of
// Args, which picks the carrier and the accumulate algorithm and calls a
// kernel template. Nothing here needs nvcc, so the entry files that own the
// tensors (cuda/custom_*_entry.cpp, compiled by g++) include it. The kernel
// templates are only declared here: cuda/custom_matmul_kernel.cuh defines
// them and the units in cuda/inst/ instantiate them.
//
// The split exists for build time. Under nvcc a translation unit that
// includes ATen's tensor headers pays about 25 s of fixed front-end cost,
// against about 3 s for one that includes only the policy headers and the
// CUDA fp16 headers. All the GEMM .cu files ever needed from ATen was
// at::Tensor in a signature and getCurrentCUDAStream() in a launch, and both
// are now on the g++ side of this header.

#include "../common/gemm_accumulate.h"
#include "../common/gemm_args.h"
#include "../common/gemm_block.h"
#include "../common/gemm_cross.h"
#include "../common/gemm_gather.h"
#include <ATen/cuda/PhiloxCudaState.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mptorch::gemm
{
  struct FixedPointSplitArgs;
  template <bool FUSED, bool WRAP>
  struct FixedPointIntArgs;
}

namespace mptorch::gemm_cuda
{

  // Runtime tile source selector for unified CUDA GEMM/conv/block launches.
  enum class TileKind : uint8_t
  {
    Dense = 0,
    Conv = 1,
    Block = 2,
  };

  // Host-side non-owning reference carried inside LaunchContext so the
  // explicit instantiation signatures of launch_as and launch_accumulated_as
  // remain unchanged. The launcher copies the active descriptor by value into
  // a trivially-copyable TileSource<T> kernel argument.
  struct TileSourceRef
  {
    TileKind kind = TileKind::Dense;
    const mptorch::gemm::ConvGeom *conv = nullptr;
    const void *block_a = nullptr;
    const void *block_b = nullptr;

    static TileSourceRef dense() { return {}; }
    static TileSourceRef from_conv(const mptorch::gemm::ConvGeom &g)
    {
      TileSourceRef r;
      r.kind = TileKind::Conv;
      r.conv = &g;
      return r;
    }
    static TileSourceRef from_block(const void *a, const void *b)
    {
      TileSourceRef r;
      r.kind = TileKind::Block;
      r.block_a = a;
      r.block_b = b;
      return r;
    }
  };

  // True for CountingArgs<Base, ALG> with ALG != NAIVE (KAHAN, BLOCK, TREE):
  // their algorithm is a template parameter (`counted_alg`), not a runtime
  // `alg` field, and both dense and conv calls share launch_as with
  // RUNTIME_SRC = true.
  template <class Args>
  constexpr bool is_accumulated_counted_args()
  {
    if constexpr (requires { Args::counted_alg; })
      return Args::counted_alg != AccumulateAlgorithm::NAIVE;
    else
      return false;
  }

  // Dedicated 2D register-blocked binary32 SGEMM / conv launchers
  // (defined in cuda/inst/carrier_sgemm.cu, regblock_directed_gemm.cu, and
  // regblock_conv_gemm.cu). Return true if handled, false to fall through to
  // the 16x16 custom_matmul_kernel.
  bool launch_carrier_sgemm_dense(const mptorch::gemm::GemmShape &s, cudaStream_t stream);
  bool launch_carrier_sgemm_block(const mptorch::gemm::GemmShape &s,
                                  const mptorch::gemm::BlockOperandT<float> &ba,
                                  const mptorch::gemm::BlockOperandT<float> &bb,
                                  bool fused, cudaStream_t stream);
  bool launch_carrier_sgemm_block_acc_binaryK(
      const mptorch::gemm::GemmShape &s,
      const mptorch::gemm::AccumulateArgs<mptorch::gemm::BinaryKFusedArgs> &args,
      cudaStream_t stream);
  bool launch_carrier_sgemm_block_acc_superfp(
      const mptorch::gemm::GemmShape &s,
      const mptorch::gemm::AccumulateArgs<mptorch::gemm::SuperfpFusedArgs> &args,
      cudaStream_t stream);
  bool launch_carrier_sgemm_block_acc_block(
      const mptorch::gemm::GemmShape &s,
      const mptorch::gemm::BlockOperandT<float> &ba,
      const mptorch::gemm::BlockOperandT<float> &bb,
      int block_size, bool outer_quant,
      const mptorch::gemm::BinaryKWidths &outer_w,
      const mptorch::gemm::BinaryKCommon &outer_c,
      bool fused, cudaStream_t stream);
  bool launch_fast_rne_binaryK_split(const mptorch::gemm::GemmShape &s,
                                     const mptorch::gemm::BinaryKSplitArgs &args,
                                     cudaStream_t stream);
  bool launch_fast_rne_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                     const mptorch::gemm::BinaryKFusedArgs &args,
                                     cudaStream_t stream);
  bool launch_fast_rne_superfp_split(const mptorch::gemm::GemmShape &s,
                                     const mptorch::gemm::SuperfpSplitArgs &args,
                                     cudaStream_t stream);
  bool launch_fast_rne_superfp_fused(const mptorch::gemm::GemmShape &s,
                                     const mptorch::gemm::SuperfpFusedArgs &args,
                                     cudaStream_t stream);
  bool launch_fast_rne_block_binaryK(const mptorch::gemm::GemmShape &s,
                                     const mptorch::gemm::BlockOperandT<float> &ba,
                                     const mptorch::gemm::BlockOperandT<float> &bb,
                                     const mptorch::gemm::BinaryKWidths &acc,
                                     const mptorch::gemm::BinaryKCommon &acc_c,
                                     bool fused, cudaStream_t stream);
  bool launch_fast_fixedpoint_split(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::FixedPointSplitArgs &args,
                                    cudaStream_t stream);
  bool launch_regblock_directed_binaryK_split(const mptorch::gemm::GemmShape &s,
                                              const mptorch::gemm::BinaryKSplitArgs &args,
                                              cudaStream_t stream);
  bool launch_regblock_directed_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                              const mptorch::gemm::BinaryKFusedArgs &args,
                                              cudaStream_t stream);
  bool launch_regblock_fixedpoint_int_fused_sat(
      const mptorch::gemm::GemmShape &s,
      const mptorch::gemm::FixedPointIntArgs<true, false> &args,
      cudaStream_t stream);
  bool launch_regblock_fixedpoint_int_fused_wrap(
      const mptorch::gemm::GemmShape &s,
      const mptorch::gemm::FixedPointIntArgs<true, true> &args,
      cudaStream_t stream);
  bool launch_carrier_sgemm_conv(const mptorch::gemm::GemmShape &s,
                                 const mptorch::gemm::ConvGeom &g,
                                 cudaStream_t stream);
  bool launch_fast_rne_conv_binaryK_split(const mptorch::gemm::GemmShape &s,
                                          const mptorch::gemm::ConvGeom &g,
                                          const mptorch::gemm::BinaryKSplitArgs &args,
                                          cudaStream_t stream);
  bool launch_fast_rne_conv_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                          const mptorch::gemm::ConvGeom &g,
                                          const mptorch::gemm::BinaryKFusedArgs &args,
                                          cudaStream_t stream);
  bool launch_fast_rne_conv_superfp_split(const mptorch::gemm::GemmShape &s,
                                          const mptorch::gemm::ConvGeom &g,
                                          const mptorch::gemm::SuperfpSplitArgs &args,
                                          cudaStream_t stream);
  bool launch_fast_rne_conv_superfp_fused(const mptorch::gemm::GemmShape &s,
                                          const mptorch::gemm::ConvGeom &g,
                                          const mptorch::gemm::SuperfpFusedArgs &args,
                                          cudaStream_t stream);
  bool launch_fast_conv_fixedpoint_split(const mptorch::gemm::GemmShape &s,
                                         const mptorch::gemm::ConvGeom &g,
                                         const mptorch::gemm::FixedPointSplitArgs &args,
                                         cudaStream_t stream);
  bool launch_gemv_m1_carrier(const mptorch::gemm::GemmShape &s, cudaStream_t stream);
  bool launch_gemv_m1_binaryK_fused(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::BinaryKFusedArgs &args,
                                    cudaStream_t stream);
  bool launch_gemv_m1_binaryK_split(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::BinaryKSplitArgs &args,
                                    cudaStream_t stream);
  bool launch_gemv_m1_superfp_fused(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::SuperfpFusedArgs &args,
                                    cudaStream_t stream);
  bool launch_gemv_m1_superfp_split(const mptorch::gemm::GemmShape &s,
                                    const mptorch::gemm::SuperfpSplitArgs &args,
                                    cudaStream_t stream);
  bool launch_gemv_m1_fixedpoint_split(const mptorch::gemm::GemmShape &s,
                                       const mptorch::gemm::FixedPointSplitArgs &args,
                                       cudaStream_t stream);

  struct CudaBackend
  {
    // What the kernel needs beyond the shape. The Philox state is there even
    // when use_rng is false (as an empty state), so that the launch signature
    // does not depend on it; only RoundMode::SR reads it.
    struct LaunchContext
    {
      at::PhiloxCudaState rng{};
      cudaStream_t stream = nullptr;
      TileSourceRef tile_src{};
    };

    // Defined in cuda/gemm_backend.cpp: takes the current stream and, under
    // SR, reserves draws_per_thread random words per thread from ATen's
    // default CUDA generator.
    static LaunchContext make_context(bool use_rng, uint64_t draws_per_thread);

    // Runs the kernel in carrier T (float or double) for one Args type.
    // Defined in cuda/custom_matmul_kernel.cuh and explicitly instantiated in
    // cuda/inst/, once per Args type and carrier, so every kernel is compiled
    // into exactly one object and the binary64 kernels can be left out of a
    // build.
    template <class T, class Args>
    static void launch_as(const mptorch::gemm::GemmShape &s, const Args &args,
                          const LaunchContext &ctx);

    // Picks the carrier on the host, once per call: a float64 GEMM runs the
    // binary64 kernel, and every other dtype the binary32 one, whose loads
    // convert the operands on the device. Under MPTORCH_NO_FP64 the binary64
    // instantiations do not exist, and gemm_dtype_of has already refused a
    // float64 operand with an error that names the flag.
    template <class Args>
    static void launch(const mptorch::gemm::GemmShape &s, const Args &args,
                       const LaunchContext &ctx)
    {
#if !defined(MPTORCH_NO_FP64)
      if (s.dt == mptorch::GemmDtype::Double)
        return launch_as<double>(s, args, ctx);
#endif
      if constexpr (std::is_same_v<Args, mptorch::gemm::BinaryKFusedArgs>)
      {
        if (ctx.tile_src.kind == TileKind::Dense)
        {
          if (s.M == 1 && launch_gemv_m1_binaryK_fused(s, args, ctx.stream))
            return;
          if (!args.fma_quant && launch_carrier_sgemm_dense(s, ctx.stream))
            return;
          if (args.fma_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_binaryK_fused(s, args, ctx.stream))
            return;
          if (args.fma_quant && s.rm != RoundMode::RNE && s.rm != RoundMode::SR &&
              launch_regblock_directed_binaryK_fused(s, args, ctx.stream))
            return;
        }
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::SuperfpFusedArgs>)
      {
        if (ctx.tile_src.kind == TileKind::Dense)
        {
          if (s.M == 1 && launch_gemv_m1_superfp_fused(s, args, ctx.stream))
            return;
          if (!args.fma_quant && launch_carrier_sgemm_dense(s, ctx.stream))
            return;
          if (args.fma_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_superfp_fused(s, args, ctx.stream))
            return;
        }
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::BinaryKSplitArgs>)
      {
        if (ctx.tile_src.kind == TileKind::Dense)
        {
          if (s.M == 1 && launch_gemv_m1_binaryK_split(s, args, ctx.stream))
            return;
          if (s.rm == RoundMode::RNE && launch_fast_rne_binaryK_split(s, args, ctx.stream))
            return;
          if (s.rm != RoundMode::RNE && s.rm != RoundMode::SR &&
              launch_regblock_directed_binaryK_split(s, args, ctx.stream))
            return;
        }
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::SuperfpSplitArgs>)
      {
        if (ctx.tile_src.kind == TileKind::Dense)
        {
          if (s.M == 1 && launch_gemv_m1_superfp_split(s, args, ctx.stream))
            return;
          if (s.rm == RoundMode::RNE && launch_fast_rne_superfp_split(s, args, ctx.stream))
            return;
        }
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::FixedPointSplitArgs>)
      {
        if (ctx.tile_src.kind == TileKind::Dense)
        {
          if (s.M == 1 && launch_gemv_m1_fixedpoint_split(s, args, ctx.stream))
            return;
          if (launch_fast_fixedpoint_split(s, args, ctx.stream))
            return;
        }
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::FixedPointIntArgs<true, false>>)
      {
        if (ctx.tile_src.kind == TileKind::Dense && s.rm != RoundMode::SR &&
            launch_regblock_fixedpoint_int_fused_sat(s, args, ctx.stream))
          return;
      }
      else if constexpr (std::is_same_v<Args, mptorch::gemm::FixedPointIntArgs<true, true>>)
      {
        if (ctx.tile_src.kind == TileKind::Dense && s.rm != RoundMode::SR &&
            launch_regblock_fixedpoint_int_fused_wrap(s, args, ctx.stream))
          return;
      }
      launch_as<float>(s, args, ctx);
    }

    // KAHAN, BLOCK and TREE (common/gemm_accumulate.h). The algorithm is a
    // template parameter of the launch, as the round mode is of the
    // policies, and for the same reason: each algorithm has its own
    // accumulate step, and a switch between them inside the K-loop would
    // keep the code of all of them in the loop. It is chosen here, on the
    // host, once per call, after the carrier. Defined in the kernel header
    // next to launch_as and instantiated by the
    // cuda/inst/custom_matmul_*_{kahan,block,tree}* units.
    template <class T, AccumulateAlgorithm ALG, class Base>
    static void launch_accumulated_as(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::AccumulateArgs<Base> &args,
                                      const LaunchContext &ctx);

    template <class T, class Base>
    static void launch_accumulated(const mptorch::gemm::GemmShape &s,
                                   const mptorch::gemm::AccumulateArgs<Base> &args,
                                   const LaunchContext &ctx)
    {
      switch (args.alg)
      {
      case AccumulateAlgorithm::KAHAN:
        return launch_accumulated_as<T, AccumulateAlgorithm::KAHAN>(s, args, ctx);
      case AccumulateAlgorithm::BLOCK:
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<Base, mptorch::gemm::BinaryKFusedArgs>)
        {
          if (ctx.tile_src.kind == TileKind::Dense &&
              launch_carrier_sgemm_block_acc_binaryK(s, args, ctx.stream))
            return;
          if (ctx.tile_src.kind == TileKind::Block && !args.base.fma_quant &&
              launch_carrier_sgemm_block_acc_block(
                  s,
                  *static_cast<const mptorch::gemm::BlockOperandT<float> *>(ctx.tile_src.block_a),
                  *static_cast<const mptorch::gemm::BlockOperandT<float> *>(ctx.tile_src.block_b),
                  args.block_size, args.outer_quant, args.outer, args.outer_c, true, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Base, mptorch::gemm::SuperfpFusedArgs>)
        {
          if (ctx.tile_src.kind == TileKind::Dense &&
              launch_carrier_sgemm_block_acc_superfp(s, args, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Base, mptorch::gemm::BlockSplitArgs>)
        {
          if (ctx.tile_src.kind == TileKind::Block && !args.base.accumulate_quant &&
              launch_carrier_sgemm_block_acc_block(
                  s,
                  *static_cast<const mptorch::gemm::BlockOperandT<float> *>(ctx.tile_src.block_a),
                  *static_cast<const mptorch::gemm::BlockOperandT<float> *>(ctx.tile_src.block_b),
                  args.block_size, args.outer_quant, args.outer, args.outer_c, false, ctx.stream))
            return;
        }
        return launch_accumulated_as<T, AccumulateAlgorithm::BLOCK>(s, args, ctx);
      case AccumulateAlgorithm::TREE:
        // TREE sums products, and a fused mac has no separate product to sum:
        // check_accumulate_algorithm has refused it, and no such kernel is
        // instantiated.
        if constexpr (mptorch::gemm::AccumulateArgs<Base>::has_product)
          return launch_accumulated_as<T, AccumulateAlgorithm::TREE>(s, args, ctx);
        return;
      case AccumulateAlgorithm::NAIVE:
        return; // run_custom_matmul_accumulated has refused it: NAIVE is the twin op's
      }
    }

    template <class Base>
    static void launch(const mptorch::gemm::GemmShape &s,
                       const mptorch::gemm::AccumulateArgs<Base> &args, const LaunchContext &ctx)
    {
#if !defined(MPTORCH_NO_FP64)
      if (s.dt == mptorch::GemmDtype::Double)
        return launch_accumulated<double>(s, args, ctx);
#endif
      launch_accumulated<float>(s, args, ctx);
    }

    // The conv ops (common/gemm_gather.h): unified into the dense GEMM
    // instantiations via TileSource for binary64 and for all KAHAN/BLOCK/TREE
    // ops. NAIVE binary32 convs keep dedicated instantiations via
    // launch_conv_as to avoid adding registers to the tightest dense f32 loops.
    template <class T, AccumulateAlgorithm ALG, class Inner>
    static void launch_conv_as(const mptorch::gemm::GemmShape &s,
                               const mptorch::gemm::ConvArgs<Inner> &args, const LaunchContext &ctx);

    template <class T, class Inner>
    static void launch_conv(const mptorch::gemm::GemmShape &s, const mptorch::gemm::ConvArgs<Inner> &args,
                            const LaunchContext &ctx)
    {
      mptorch::gemm::GemmShape cs = s;
      cs.trans_a = false;
      cs.trans_b = false;
      cs.stride_a = 0;
      cs.stride_b = 0;
      LaunchContext cctx = ctx;
      cctx.tile_src = TileSourceRef::from_conv(args.geom);
      if constexpr (requires { args.inner.alg; })
      {
        launch_accumulated<T>(cs, args.inner, cctx);
      }
      else if constexpr (std::is_same_v<T, double> || is_accumulated_counted_args<Inner>())
      {
        launch_as<T>(cs, args.inner, cctx);
      }
      else
      {
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<Inner, mptorch::gemm::BinaryKFusedArgs>)
        {
          if (!args.inner.fma_quant && launch_carrier_sgemm_conv(s, args.geom, ctx.stream))
            return;
          if (args.inner.fma_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_conv_binaryK_fused(s, args.geom, args.inner, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Inner, mptorch::gemm::SuperfpFusedArgs>)
        {
          if (!args.inner.fma_quant && launch_carrier_sgemm_conv(s, args.geom, ctx.stream))
            return;
          if (args.inner.fma_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_conv_superfp_fused(s, args.geom, args.inner, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Inner, mptorch::gemm::BinaryKSplitArgs>)
        {
          if (s.rm == RoundMode::RNE &&
              launch_fast_rne_conv_binaryK_split(s, args.geom, args.inner, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Inner, mptorch::gemm::SuperfpSplitArgs>)
        {
          if (s.rm == RoundMode::RNE &&
              launch_fast_rne_conv_superfp_split(s, args.geom, args.inner, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Inner, mptorch::gemm::FixedPointSplitArgs>)
        {
          if (launch_fast_conv_fixedpoint_split(s, args.geom, args.inner, ctx.stream))
            return;
        }
        launch_conv_as<T, AccumulateAlgorithm::NAIVE>(s, args, ctx);
      }
    }

    template <class Inner>
    static void launch(const mptorch::gemm::GemmShape &s, const mptorch::gemm::ConvArgs<Inner> &args,
                       const LaunchContext &ctx)
    {
#if !defined(MPTORCH_NO_FP64)
      if (s.dt == mptorch::GemmDtype::Double)
        return launch_conv<double>(s, args, ctx);
#endif
      launch_conv<float>(s, args, ctx);
    }

    // The block GEMM (common/gemm_block.h): unified into the dense GEMM
    // instantiations via TileSource for binary64 and for all KAHAN/BLOCK/TREE
    // ops. BinaryKFusedArgs reuses the dense binaryK FMA instantiations;
    // BlockSplitArgs is instantiated in cuda/inst/custom_matmul_block*.cu.
    // NAIVE binary32 block GEMM keeps launch_block_as in custom_matmul_block.cu.
    template <class T, AccumulateAlgorithm ALG, class Inner>
    static void launch_block_as(const mptorch::gemm::GemmShape &s,
                                const mptorch::gemm::BlockGemmArgs<Inner> &args, const LaunchContext &ctx);

    template <class T, class Inner>
    static void launch_block(const mptorch::gemm::GemmShape &s,
                             const mptorch::gemm::BlockGemmArgs<Inner> &args, const LaunchContext &ctx)
    {
      const auto ba = args.template operand_a<T>();
      const auto bb = args.template operand_b<T>();
      LaunchContext bctx = ctx;
      bctx.tile_src = TileSourceRef::from_block(&ba, &bb);
      if constexpr (requires { args.inner.alg; })
      {
        launch_accumulated<T>(s, args.inner, bctx);
      }
      else if constexpr (std::is_same_v<T, double>)
      {
        launch_as<T>(s, args.inner, bctx);
      }
      else
      {
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<Inner, mptorch::gemm::BinaryKFusedArgs>)
        {
          if (!args.inner.fma_quant &&
              launch_carrier_sgemm_block(s, ba, bb, true, ctx.stream))
            return;
          if (args.inner.fma_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_block_binaryK(s, ba, bb, args.inner.fma, args.inner.fma_c,
                                            true, ctx.stream))
            return;
        }
        else if constexpr (std::is_same_v<T, float> &&
                           std::is_same_v<Inner, mptorch::gemm::BlockSplitArgs>)
        {
          if (!args.inner.accumulate_quant &&
              launch_carrier_sgemm_block(s, ba, bb, false, ctx.stream))
            return;
          if (args.inner.accumulate_quant && s.rm == RoundMode::RNE &&
              launch_fast_rne_block_binaryK(s, ba, bb, args.inner.acc, args.inner.acc_c,
                                            false, ctx.stream))
            return;
        }
        launch_block_as<T, AccumulateAlgorithm::NAIVE>(s, args, ctx);
      }
    }

    template <class Inner>
    static void launch(const mptorch::gemm::GemmShape &s, const mptorch::gemm::BlockGemmArgs<Inner> &args,
                       const LaunchContext &ctx)
    {
#if !defined(MPTORCH_NO_FP64)
      if (s.dt == mptorch::GemmDtype::Double)
        return launch_block<double>(s, args, ctx);
#endif
      launch_block<float>(s, args, ctx);
    }
  };

} // namespace mptorch::gemm_cuda
