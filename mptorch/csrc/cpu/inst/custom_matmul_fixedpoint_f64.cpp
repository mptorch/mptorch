// Explicit instantiations of the CPU GEMM kernel for custom_matmul_fixedpoint
// in the binary64 carrier (float64 operands): the carrier path (SplitMac over
// the fixed-point float policies) and the integer accumulator's split mac,
// saturating and wrapping around (common/fixedpoint_gemm.h). NAIVE only. The
// entry points are in ../custom_matmul_fixedpoint_entry.cpp, and
// ../custom_matmul_kernel.h explains how the instantiations are divided
// among the files in this directory.

#include "../../common/fixedpoint_gemm.h"
#include "../custom_matmul_kernel.h"

namespace mptorch::gemm_cpu
{
  using mptorch::gemm::FixedPointIntSplitArgs;
  using mptorch::gemm::FixedPointSplitArgs;

  template void CpuBackend::launch_as<double, FixedPointSplitArgs>(
      const GemmShape &, const FixedPointSplitArgs &, const CpuBackend::LaunchContext &, const TileSource<double> &);
  template void CpuBackend::launch_as<double, FixedPointIntSplitArgs<false>>(
      const GemmShape &, const FixedPointIntSplitArgs<false> &, const CpuBackend::LaunchContext &, const TileSource<double> &);
  template void CpuBackend::launch_as<double, FixedPointIntSplitArgs<true>>(
      const GemmShape &, const FixedPointIntSplitArgs<true> &, const CpuBackend::LaunchContext &, const TileSource<double> &);
} // namespace mptorch::gemm_cpu
