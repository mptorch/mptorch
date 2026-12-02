#pragma once

// The CPU backend as the shared drivers (common/gemm_host.h and its
// siblings) see it: a launch context, and one `launch` overload per kind of
// Args, which picks the carrier and the accumulate algorithm and calls a
// kernel template. The kernel templates are only declared here:
// cpu/custom_matmul_kernel.h defines them and the units in cpu/inst/
// instantiate them, so each kernel is compiled into exactly one object, and
// the entry files (cpu/custom_*_entry.cpp), which include only this header,
// compile no kernel. cuda/gemm_backend.h has the same shape; there the split
// also keeps at::Tensor out of the .cu files, which is what makes them cheap
// to compile with nvcc.

#include "../common/gemm_accumulate.h"
#include "../common/gemm_args.h"
#include "../common/gemm_block.h"
#include "../common/gemm_cross.h"
#include "../common/gemm_gather.h"
#include "utils.h" // draw_cpu_seed
#include <cstdint>

namespace mptorch::gemm_cpu
{

  // Runtime descriptor for how the CPU GEMM kernel packs operand tiles and
  // stores output tiles. Dense GEMMs, gathered convolutions (common/gemm_gather.h),
  // and block-format GEMMs (common/gemm_block.h) share the same compiled K-loop
  // instantiations; the tile source is checked once per 32 x 32 tile outside the
  // inner reduction loop.
  template <class T>
  struct TileSource
  {
    enum class Kind : uint8_t
    {
      Dense = 0,
      Gathered = 1,
      Blocked = 2,
    };

    Kind kind = Kind::Dense;
    const mptorch::gemm::ConvGeom *geom = nullptr;
    const mptorch::gemm::BlockOperandT<T> *block_a = nullptr;
    const mptorch::gemm::BlockOperandT<T> *block_b = nullptr;

    static TileSource dense() { return {}; }

    static TileSource gathered(const mptorch::gemm::ConvGeom &g)
    {
      TileSource ts;
      ts.kind = Kind::Gathered;
      ts.geom = &g;
      return ts;
    }

    static TileSource blocked(const mptorch::gemm::BlockOperandT<T> &a,
                              const mptorch::gemm::BlockOperandT<T> &b)
    {
      TileSource ts;
      ts.kind = Kind::Blocked;
      ts.block_a = &a;
      ts.block_b = &b;
      return ts;
    }
  };

  struct CpuBackend
  {
    struct LaunchContext
    {
      uint64_t seed = 0;
    };

    // One 64-bit seed from ATen's CPU generator when the round mode is SR,
    // and 0 otherwise. Unlike on CUDA, there is no range of the generator's
    // counter to reserve: NaiveTile::seed_rng keys each output element's
    // Philox stream on this one seed and the element's linear index, so a
    // call takes exactly one draw from the generator however many random
    // values its reductions then need.
    static LaunchContext make_context(bool use_rng, uint64_t /*draws_per_thread*/)
    {
      return LaunchContext{use_rng ? draw_cpu_seed() : 0};
    }

    // Runs the kernel in carrier T (float or double) for one Args type.
    // Defined in cpu/custom_matmul_kernel.h and explicitly instantiated in
    // cpu/inst/, once per Args type and carrier; nothing else instantiates it.
    template <class T, class Args>
    static void launch_as(const mptorch::gemm::GemmShape &s, const Args &args,
                          const LaunchContext &ctx,
                          const TileSource<T> &tile_src = TileSource<T>::dense());

    // Picks the carrier once per call, as the CUDA backend does: a float64
    // GEMM runs the binary64 kernel, and every other dtype the binary32 one,
    // whose tile packing converts the operands as it copies them. Under
    // MPTORCH_NO_FP64 the binary64 instantiations do not exist, and
    // gemm_dtype_of has already refused a float64 operand with an error that
    // names the flag.
    template <class Args>
    static void launch(const mptorch::gemm::GemmShape &s, const Args &args,
                       const LaunchContext &ctx)
    {
#if !defined(MPTORCH_NO_FP64)
      if (s.dt == mptorch::GemmDtype::Double)
        return launch_as<double>(s, args, ctx);
#endif
      launch_as<float>(s, args, ctx);
    }

    // KAHAN, BLOCK and TREE (common/gemm_accumulate.h). The algorithm is a
    // template parameter of the launch, as the round mode is of the
    // policies, and for the same reason: each algorithm has its own
    // accumulate step, and a switch between them inside the K-loop would
    // keep the code of all of them in the loop. It is chosen here, on the
    // host, once per call, after the carrier. Defined in the kernel header
    // next to launch_as and instantiated by the
    // cpu/inst/custom_matmul_*_{kahan,block,tree}* units.
    template <class T, AccumulateAlgorithm ALG, class Base>
    static void launch_accumulated_as(const mptorch::gemm::GemmShape &s,
                                      const mptorch::gemm::AccumulateArgs<Base> &args,
                                      const LaunchContext &ctx,
                                      const TileSource<T> &tile_src = TileSource<T>::dense());

    template <class T, class Base>
    static void launch_accumulated(const mptorch::gemm::GemmShape &s,
                                   const mptorch::gemm::AccumulateArgs<Base> &args,
                                   const LaunchContext &ctx,
                                   const TileSource<T> &tile_src = TileSource<T>::dense())
    {
      switch (args.alg)
      {
      case AccumulateAlgorithm::KAHAN:
        return launch_accumulated_as<T, AccumulateAlgorithm::KAHAN>(s, args, ctx, tile_src);
      case AccumulateAlgorithm::BLOCK:
        return launch_accumulated_as<T, AccumulateAlgorithm::BLOCK>(s, args, ctx, tile_src);
      case AccumulateAlgorithm::TREE:
        // TREE sums products, and a fused mac has no separate product to sum:
        // check_accumulate_algorithm has refused it, and no such kernel is
        // instantiated.
        if constexpr (mptorch::gemm::AccumulateArgs<Base>::has_product)
          return launch_accumulated_as<T, AccumulateAlgorithm::TREE>(s, args, ctx, tile_src);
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

    // The conv ops (common/gemm_gather.h): forwards directly to the dense
    // kernel instantiation for `Inner` with a Gathered TileSource carrying
    // args.geom, so conv ops need no separate CPU kernel instantiations.
    template <class T, class Inner>
    static void launch_conv(const mptorch::gemm::GemmShape &s,
                            const mptorch::gemm::ConvArgs<Inner> &args,
                            const LaunchContext &ctx)
    {
      const TileSource<T> tile_src = TileSource<T>::gathered(args.geom);
      if constexpr (requires { args.inner.alg; })
      {
        launch_accumulated<T>(s, args.inner, ctx, tile_src);
      }
      else
      {
        launch_as<T>(s, args.inner, ctx, tile_src);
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

    // The block GEMM (common/gemm_block.h): forwards to the unified kernel
    // instantiation for `Inner` with a Blocked TileSource carrying the two
    // block-format operands. BinaryKFusedArgs reuses the dense binaryK FMA
    // instantiations; BlockSplitArgs is instantiated in cpu/inst/custom_matmul_block*.cpp.
    template <class T, class Inner>
    static void launch_block(const mptorch::gemm::GemmShape &s,
                             const mptorch::gemm::BlockGemmArgs<Inner> &args,
                             const LaunchContext &ctx)
    {
      const TileSource<T> tile_src =
          TileSource<T>::blocked(args.template operand_a<T>(), args.template operand_b<T>());
      if constexpr (requires { args.inner.alg; })
      {
        launch_accumulated<T>(s, args.inner, ctx, tile_src);
      }
      else
      {
        launch_as<T>(s, args.inner, ctx, tile_src);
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

} // namespace mptorch::gemm_cpu
