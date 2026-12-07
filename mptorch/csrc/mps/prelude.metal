// The start of every Metal library the MPS backend compiles: Metal
// spellings of what the shared headers under common/ take from the C++
// standard library, then those headers themselves, then the loads and
// stores every kernel shares. setup.py's embed_metal_sources replaces the
// quoted includes below by the files they name, and stores the result as a
// string in the generated header mps_metal_sources.h. The backend
// (metal_runtime.mm's compile) appends to it odd.metal for the odd kernels,
// then the lines naming one instantiation, then one kernel file: gemm.metal,
// quantize.metal, block.metal or carrier_odd.metal.

#include <metal_stdlib>

// The build's two promises to the fast cast paths, made as setup.py makes
// them to the host compiler (MPTORCH_FAST_CAST in bit_helper.h): no
// contraction of separately written float operations into one, and no fast
// math. Only with both does it define the macro that turns on the paths,
// whose Veltkamp split is exact only under them. The library's compile
// options ask for safe math as well (metal_runtime.mm's compile); these
// pragmas keep the promise in the source, so that a library compiled some
// other way still keeps it.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#define MPTORCH_FAST_CAST 1

// The library is compiled as MSL 3.1 (metal_runtime.mm's compile says why),
// which is C++14. The headers use two C++17 features, `if constexpr` and
// nested namespace definitions, which the compiler accepts in C++14 as
// extensions with their C++17 meaning, warning at every use; those warnings
// would bury a real error in a failed compile's message.
#pragma clang diagnostic ignored "-Wc++17-extensions"

#ifndef INT32_MIN
#define INT32_MIN (-2147483647 - 1)
#endif

namespace std
{
using metal::conditional_t;
using metal::is_same_v;
using metal::make_signed_t;
} // namespace std

// The casts call fabsf and copysignf by name rather than through a trait,
// so Metal needs functions of those names. Both are bit operations on the
// word here, as on every other backend, so a NaN keeps its payload and a
// subnormal is not flushed.
inline float fabsf(float x) { return metal::fabs(x); }
inline float copysignf(float x, float y) { return metal::copysign(x, y); }

// quantize.metal's fixed-point casts: there is no fixed-point GEMM, so no
// GEMM header includes them. An #include line must carry no trailing
// comment, or setup.py's embed_metal_sources would not inline it.
#include "../common/cast_fixedpoint.h"
#include "../common/cast_ocp.h"
#include "../common/gemm_args.h"
#include "../common/gemm_accumulate.h"
#include "../common/gemm_cross.h"
#include "../common/gemm_gather.h"
#include "../common/gemm_block.h"
#include "launch_params.h"

namespace mptorch_mps
{

// Conversions between the storage dtype and the binary32 carrier (the float
// format the kernels compute in), bit for bit what the CPU backend's
// static_casts do, so that a result stored to a narrow tensor is the one the
// CPU stores: to_carrier converts a loaded element, store_carrier writes
// one.
//
// float is the carrier itself. bfloat16 is converted on the word, as c10
// converts it: widening is a shift, and narrowing is round-to-nearest-even
// on the word, with every NaN becoming 0x7FC0 (c10's
// round_to_nearest_even). The GPU's own conversion would flush a binary32
// subnormal before rounding it. And the narrowed word is stored as a
// ushort, never formed as a bfloat value: the GPU flushes a bfloat16
// subnormal (bfloat16 has binary32's exponent range) wherever it forms one,
// as_type and the store included, and the block formats' decode produces
// such values with an E8M0 scale of 2^-127. A loaded bfloat keeps its word
// under as_type, and tests/test_mps.py loads every bfloat16 word.
//
// half follows c10 too, which on arm64 is the CPU's `fcvt` instruction: IEEE
// conversion, round to nearest even, with half's subnormals. The GPU's
// conversion does the same arithmetic, and differs from `fcvt` only on a
// NaN: `fcvt` quiets a signalling NaN and keeps its payload (the payload's
// top bits, when narrowing), whereas the GPU returns a signalling NaN still
// signalling. Both directions therefore convert NaNs on the word, as `fcvt`
// does, and every other value through the GPU's conversion.
// tests/test_mps.py converts every half word both ways.
inline float to_carrier(float x) { return x; }
inline float to_carrier(bfloat x) { return as_type<float>(uint32_t(as_type<ushort>(x)) << 16); }
inline float to_carrier(half x)
{
    const uint32_t h = as_type<ushort>(x);
    if ((h & 0x7FFFu) > 0x7C00u)
        return as_type<float>(((h & 0x8000u) << 16) | 0x7FC00000u | ((h & 0x1FFu) << 13));
    return float(x);
}

template <class S>
inline void store_carrier(device S *p, uint64_t i, float x);

template <>
inline void store_carrier<float>(device float *p, uint64_t i, float x) { p[i] = x; }

template <>
inline void store_carrier<half>(device half *p, uint64_t i, float x)
{
    const uint32_t w = as_type<uint32_t>(x);
    if ((w & 0x7FFFFFFFu) > 0x7F800000u)
        p[i] = as_type<half>(ushort(((w >> 16) & 0x8000u) | 0x7E00u | ((w >> 13) & 0x1FFu)));
    else
        p[i] = half(x);
}

template <>
inline void store_carrier<bfloat>(device bfloat *p, uint64_t i, float x)
{
    const uint32_t w = as_type<uint32_t>(x);
    reinterpret_cast<device ushort *>(p)[i] =
        (w & 0x7FFFFFFFu) > 0x7F800000u ? ushort(0x7FC0) : ushort((w + (((w >> 16) & 1u) + 0x7FFFu)) >> 16);
}

} // namespace mptorch_mps
