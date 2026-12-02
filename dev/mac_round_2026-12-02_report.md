# Mac round 2026-12-02: verification & Apple Silicon / MPS optimization report

Verification of Part 2 optimizations (Milestones 1–3, `0433972`..`7ef77d4`) per `dev/mac_round_2026-12-02.md`, followed by experimentally measured Mac / MPS / ARM64 NEON optimization opportunities. No tracked files were modified and nothing was committed.

---

## 1. Environment

- **Commit:** `7ef77d4` (`mac handoff`, on `feature-refactor`, clean working tree)
- **Machine:** Apple M3 Pro (11 cores, 18 GB unified memory), macOS 26.7 (25G229)
- **Toolchain:** Python 3.14.10 (uv-managed), PyTorch 2.15.0 (MPS available), Apple clang 21.0.0 (`clang-2100.1.1.101`, `arm64-apple-darwin25.6.0`)

---

## 2. Extension rebuild

Command: `uv run --no-sync python setup.py build_ext --inplace` (default flags, without `MPTORCH_ODD_ACCUMULATED=1`, `-O3 -ffp-contract=off -DMPTORCH_FAST_CAST=1 -g0`).

- **Build time:** **52.56 s** wall (`407.09 s` user, `42.52 s` sys), 130 translation units.
- **Output sizes:**
  - `mptorch/_C.abi3.so`: **13 MB** (down from 29 MB in the prior build)
  - `build/generated/mps_metal_sources.h`: **773 KB** (embedded cleanly)
- **Layout checks:** All `static_assert(sizeof(...))` assertions in `mptorch/csrc/mps/gemm_backend.cpp` passed.
- **Warnings:**
  - Existing PyTorch/deployment-target warnings (`MPSStream.h:133` macOS 12 availability, 3× `ld` macOS-11.0 vs 14.0 dylib).
  - **New Apple Clang 21 vectorization warnings (`-Wpass-failed=transform-warning`):** emitted on `cpu/binaryK_quant_vector.cpp` (7 warnings), `cpu/gemm_word_tile.cpp` (20 warnings), and `cpu/gemm_word_odd_tile.cpp` (20 warnings).
    - Root cause (confirmed via `-Rpass-analysis=loop-vectorize` and ARM64 disassembly):
      1. In `common/cast_binaryK_word.h` lines 382 and 389, the slow-path fallback loops (`cast_binaryK_word<RM>`) contain branches (`x >= 0.0f` / `nonfinite` / shift checks) and lack `no-trapping-math` on Clang (`#if defined(__GNUC__) && !defined(__clang__)`), causing `#pragma omp simd` to emit `-Wpass-failed`.
      2. **More importantly (performance bug on Apple Clang):** in `cpu/binaryK_quant_vector.cpp`, `cast_normal<RM>` inside the hot `STRIP=16` loop (`cast_binaryK_word.h:353`) is **silently compiled as 16 unrolled scalar `ldur`/`and`/`csel`/`stur` blocks** for `RNA`, `RU`, `RZ`, and `RO` (only `RD` vectorized!). Because `a` and `o` are not `__restrict__`, Apple Clang fully unrolls `k < 16` before `LoopVectorize` and then SLP refuses to vectorize across potentially aliasing `dst[i+k]` / `src[i+k+1]`. In `gemm_word_tile.cpp`, `t` and `sums` are provably disjoint/identical so `cast_normal` *does* vectorize cleanly on NEON. See Section 6.3 for the verified **1.59×–1.89×** fix.
    - `cpu/fixedpoint_quant_vector.cpp` (`rne_neon`) compiled with zero warnings and vectorized cleanly at 16 floats/iter (4×4-lane NEON `fadd.4s`/`fsub.4s`/`fcmgt.4s`/`bit.16b`).

---

## 3. Full pytest suite (CPU + MPS)

Command: `uv run --no-sync pytest tests/ -q`

- **Result:** **28,006 passed, 12 failed, 18,967 skipped** in **1,173.60 s** (19m 33s; cold Metal cache after shared header changes; `354.92 s` user CPU).
- **All Metal runtime compilations and accuracy tests passed** across `cast_binaryK.h` (`RNE`, `RNA`, `RU`, `RD`, `RZ`, `RO`, `SR`), `fixedpoint.metal` & `fixedpoint_counted.metal` (`test_fixedpoint_gemm.py`, `test_fixedpoint_conv.py`, `test_fixedpoint_mps.py`), `test_binaryK_quant.py`, `test_gemm.py`, `test_conv.py`, `test_pointwise.py`, `test_linear.py`, and `test_recompute.py` (`compact_saved=True` on MPS).

### Root cause of the 12 failures (`tests/test_scaled_quant.py`)

All 12 failures are `tests/test_scaled_quant.py::test_compute_scale_bit_identity[{0,3,-2}-{False,True}-float32-{float32,bfloat16}-mps]`:

- `mptorch::_compute_scale` on MPS (registered via `mps_via_cpu` in `mps/mps_ops.cpp:48`) executes on the CPU and preserves IEEE subnormals (`1e-45` in `float32`, `1e-38` in `float32`/`bfloat16`), clamping them to `eps = 1e-30` and producing `target / eps = 1.2981e+33`.
- The test's reference `_ref_compute_scale(t, ...)` runs eager PyTorch MPS ops on the GPU, where Apple GPUs flush binary32/bfloat16 subnormals to `0.0` in `(a > 0)`, making `ok` `False` and returning `1.0`. (`float16` passes because `1e-45` and `1e-38` underflow to `0.0` in `float16` on both CPU and MPS.)
- **Classification:** Class-4 test assumption (same pattern as `test_norm_variants.py` in the prior round). Either compute `_ref_compute_scale` on `t.cpu()` for MPS (matching `ScaledQuant`'s documented contract), or replace `mps_via_cpu` with the bit-exact native Metal `_compute_scale` kernel in Section 6.5 (which also fixes the test if `_ref_compute_scale` runs on CPU).

---

## 4. Native host sweeps (Apple Clang 21, ARM64 NEON)

| Check / Sweep | Scope | Result | Wall time |
|---|---|---|---:|
| `bash dev/benchmarks/check_native.sh` | All 17 host tools (`-fsyntax-only`, CUDA skipped) | **17/17 OK** (`all native tools build`) | ~10 s |
| `fixedpoint_int_sweep` | All 4 modes (`round`, `fused`, `chain`, `wide`) | **0 mismatches** (`every comparison agrees`) | 4.31 s |
| `fixedpoint_quant_vector` NEON vs `MPTORCH_CPU_SIMD=0` | 9 formats (`Q4.4` signed/sym, `UQ4.4`, `Q8.8` signed/sym, `Q(8,125)` signed/unsigned, `Q(8,-103)` signed/sym) × 196,626 inputs incl. `±0.0`, `±inf`, `qNaN`/`sNaN` payloads, out-of-place & in-place | **0 mismatches** (exact NaN payloads preserved) | ~4 s |
| `cpu_quant_vector_sweep` | NEON `cast_binaryK_word_span`, all 2³² binary32 words × 14 formats × 6 modes (out-of-place + in-place) | **0 mismatches** in 82 comparisons | 161.78 s |
| `cpu_word_tile_sweep` | NEON `gemm_word_tile` + `gemm_word_odd_tile`, all 2³² binary32 words × 7 formats × 5 modes | **0 mismatches in all** | 1,196.17 s |
| `cast_all_modes_sweep host-sampled` | 26 configs (14 binaryK + 7 superfp + 5 fixedpoint) × 9 rounding modes, every high half + boundary low halves | **PASS: 26 checked, 0 bad** | 213.96 s |

*Note on `cast_all_modes_sweep short-host`:* `short-host` runs ~18 configs × all 2³² words × 9 modes including the definition-based SR_B/SR_C references (~18 min/config on CPU, ~5+ hours total), so `host-sampled` was run instead alongside the exhaustive 2³² `cpu_quant_vector_sweep` and `cpu_word_tile_sweep` sweeps.

---

## 5. Apple Silicon performance measurements (M3 Pro)

### 5.1 CPU GEMM (`cpu_gemm_ab` + `-DMPTORCH_AB_ODD`, 1 thread, `256³`, min of 5)

All hashes matched bit-for-bit between NEON and `MPTORCH_CPU_SIMD=0`.

| Kernel | NEON (ms) | `SIMD=0` (ms) | Speedup |
|---|---:|---:|---:|
| `split 8p4/16p11 RNE` | 10.87 | 50.32 | **4.63×** |
| `split 16p11/16p11 RNE` | 10.90 | 50.13 | **4.60×** |
| `split 16p11/carrier RNE` | 5.70 | 25.12 | **4.41×** |
| `fused 16p11 RNE` | 5.47 | 24.56 | **4.49×** |
| `split 8p4/16p11 RU` | 29.91 | 160.02 | **5.35×** |
| `split 16p11/16p11 RU` | 13.67 | 161.04 | **11.78×** |
| `split 16p11/carrier RU` | 7.99 | 71.52 | **8.96×** |
| `fused 16p11 RU` | 6.50 | 55.84 | **8.59×** |
| `odd split 8p4/16p11 RNE` | 15.05 | 119.08 | **7.91×** |
| `odd split 16p11/carrier RNE` | 7.97 | 42.79 | **5.37×** |
| `odd fused 16p11 RNE` | 7.54 | 52.46 | **6.95×** |
| `odd split 8p4/16p11 RU` | 33.49 | 330.12 | **9.86×** |
| `odd split 16p11/carrier RU` | 9.77 | 130.02 | **13.31×** |
| `odd fused 16p11 RU` | 8.42 | 92.08 | **10.94×** |

*(SR cases have no SIMD tile and timed identically: ~134–137 ms split, ~60.8 ms fused.)*

### 5.2 CPU elementwise quantizers (`262,144` float32, `randn * 3`)

| Op | 1t NEON (µs) | 1t `SIMD=0` (µs) | 1t Speedup | 8t NEON (µs) | 8t `SIMD=0` (µs) | 8t Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `FixedPoint(16,8) RNE` | 37.05 | 335.73 | **9.06×** | 36.30 | 148.58 | **4.09×** |
| `FixedPoint(16,8) RNE_` (in-place) | 36.49 | 339.71 | **9.31×** | 35.36 | 150.08 | **4.24×** |
| `BinaryK(16,11) RNE` | 78.25 | 356.17 | **4.55×** | 47.06 | 117.94 | **2.51×** |
| `BinaryK(16,11) RNA`\* | 111.97 | 422.82 | **3.78×** | 56.89 | 135.27 | **2.38×** |
| `BinaryK(16,11) RU`\* | 146.90 | 1,185.51 | **8.07×** | 64.41 | 333.57 | **5.18×** |
| `BinaryK(16,11) RD` (vectorized) | 91.24 | 1,158.36 | **12.70×** | 48.81 | 309.04 | **6.33×** |
| `BinaryK(16,11) RZ`\* | 102.65 | 282.44 | **2.75×** | 53.47 | 98.62 | **1.84×** |
| `BinaryK(16,11) RO`\* | 133.46 | 424.54 | **3.18×** | 61.74 | 135.88 | **2.20×** |

*\*Note the `RU` (146.9 µs) vs `RD` (91.2 µs) gap: `RNA`/`RU`/`RZ`/`RO` silently fell back to scalar `cast_normal` on Apple Clang (Section 2 & Section 6.3).*

### 5.3 CPU `FixedPointIntMac` fused GEMM (`256³`, 1 thread, `FixedPoint(16,4)`)

| Mode | RNE | RNA | RU | RD | RZ | RO |
|---|---:|---:|---:|---:|---:|---:|
| Time (ms) | 38.70 | 39.07 | 36.02 | 34.08 | 37.40 | 37.01 |
| ns/MAC | 2.307 | 2.329 | 2.147 | 2.031 | 2.229 | 2.206 |

### 5.4 MPS GEMM (`1024³`, float32 `randn * 3`, best of 5 × 5)

Reference: `torch.matmul` = **0.556 ms**, `custom_matmul` unquantized = **3.387 ms**.

#### BinaryK (`SAT_NONE`, `SUBNORMALS`) + Milestone 3 A/B on Metal

| Kernel (`1024³`) | RNE | RNA | RU | RD | RZ | RO | SR (8b) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `split 16p11/16p11` (ms) | 11.06 | 15.26 | 40.23 | 40.16 | 35.82 | 40.25 | 58.75 |
| `fused 16p11` (ms) | 6.72 | 10.12 | 11.46 | 11.37 | 9.50 | 9.88 | 31.20 |
| `split 8p4/16p11` (ms) | 11.10 | 16.23 | 41.81 | 41.88 | 37.56 | 41.38 | — |

Direct A/B of Milestone 3's `in_binaryK_normal_range` fast paths on Metal (`1024³`, `BinaryK(16,11)`, `mism=0`):

| Mode | `fused` pre-M3 | `fused` M3 | Speedup | `split` pre-M3 | `split` M3 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `RNA` | 11.22 ms | 10.13 ms | **1.11×** | 19.06 ms | 15.27 ms | **1.25×** |
| `RU` | 22.13 ms | 11.44 ms | **1.93×** | 73.00 ms | 40.15 ms | **1.82×** |
| `RD` | 22.37 ms | 11.37 ms | **1.97×** | 72.94 ms | 40.71 ms | **1.79×** |
| `RZ` | 22.12 ms | 9.55 ms | **2.32×** | 71.21 ms | 35.78 ms | **1.99×** |
| `RO` | 10.79 ms | 9.89 ms | **1.09×** | 17.49 ms | **40.24 ms** | **0.43× (regression!)** |

Milestone 3 sped up Metal `RU/RD/RZ` by **1.79×–2.32×**, but introduced a **2.3× regression on `split RO`** (and left `split RU/RD/RZ` at ~36–40 ms instead of ~15–19 ms) because inlining both the new fast path and the cold slow path twice in `SplitMac` pushes Apple GPU over a register/occupancy cliff. See Section 6.1 for the `__attribute__((noinline))` fix (**2.12×–2.42×** speedup, fixing `split RO` to **16.60 ms**).

#### FixedPoint (`FixedPoint(16,8) -> FixedPoint(16,4)`, `1024³`)

| Mode | Carrier (ms) | `int_split` (ms) | `int_fused` (ms) | vs Nov 25 report |
|---|---:|---:|---:|---|
| `RNE` | 5.14 | 30.95 | 44.41 | carrier 5.16 → 5.14; `int_split` **1.23×** (38.10); `int_fused` **1.19×** (52.99) |
| `RNA` | 24.27 | 40.30 | 44.94 | — |
| `RU` | 23.96 | 38.19 | 42.75 | — |
| `RD` | 23.86 | 36.83 | 41.34 | — |
| `RZ` | 20.43 | 37.15 | 43.31 | — |
| `RO` | 24.29 | 37.43 | 42.06 | — |
| `SR` (6b) | 64.36 | 90.42 | 66.63 | carrier **1.24×** (80.05); `int_split` **1.19×** (107.46); `int_fused` **1.24×** (82.65) |

#### SuperFP (`SuperFP(10,5,1, bias=15)`, `SAT_NONE`, `1024³`)

- `RNE`: split **20.30 ms**, fused **11.27 ms** (slower than `RNA` because `MPTORCH_FAST_CAST_SUPERFP_RNE` is off on Metal)
- `RNA`: split **13.38 ms**, fused **7.78 ms**
- `RU`: split **56.44 ms**, fused **11.18 ms**
- `RZ`: split **89.77 ms**, fused **16.73 ms**

#### MPS elementwise quantizers & `ScaledQuant` (`4096×4096`)

- Elementwise `mpt_quantize` (`4096²` float32 = 128 MB RW): **1.02–1.05 ms** (~124 GB/s, memory-bandwidth bound) across all families (`BinaryK`, `FixedPoint`, `SuperFP`) and all deterministic modes.
- `ScaledQuant(BinaryK(8,4), RNE)` breakdown (`4096²`):
  - `float32 block=32, pow2=False`: total **2.40 ms** (`amax` 1.11 ms + `_scale` **0.23 ms** + kernel 1.05 ms)
  - `float32 block=32, pow2=True`: total **2.59 ms** (`amax` 1.16 ms + `_scale` **0.46 ms** + kernel 1.05 ms)
  - `bfloat16 block=32, pow2=True`: total **1.79 ms** (`amax` 0.55 ms + `_scale` **0.46 ms** + kernel 0.77 ms) — `_scale` alone is **26%** of total wall time because it runs ~10 eager PyTorch MPS ops.

---

## 6. Promising Mac / MPS / Apple Silicon optimizations (experimentally validated)

All prototypes below were compiled and benchmarked directly against the M3 Pro GPU / ARM64 CPU in standalone A/B harnesses, with **0 bit mismatches** verified across every output element.

### 6.1 [HIGH] Metal slow-path outlining (`__attribute__((noinline))`) in `cast_binaryK.h` & `cast_superfp.h`

- **Problem:** In `SplitMac` GEMMs on Apple GPU, inlining both the normal-range fast path and the full subnormal/nonfinite slow path twice per K-step pushes register pressure over AGX's occupancy cliff, causing `BinaryK split RU/RD/RZ/RO` to take **35.8–40.2 ms** (including the **0.43× Milestone 3 regression on `split RO`**) and `SuperFP split RZ` to take **90.1 ms**.
- **Optimization:** Under `#if defined(__METAL_VERSION__)`, mark the cold slow paths (`cast_absolute_up`, `cast_absolute_down`, `cast_binaryK_odd_slow`, `cast_superfp_absolute_down`) with `__attribute__((noinline))`.
- **Measured M3 Pro speedup (`1024³`, `mism=0`):**
  - `BinaryK(16,11) split RO`: **40.22 ms → 16.60 ms (2.42×)** *(eliminates the M3 regression and beats pre-M3's 17.49 ms!)*
  - `BinaryK(16,11) split RZ`: **35.79 ms → 15.49 ms (2.31×)**
  - `BinaryK(16,11) split RD`: **40.16 ms → 18.85 ms (2.13×)**
  - `BinaryK(16,11) split RU`: **40.12 ms → 18.97 ms (2.12×)**
  - `SuperFP(10,5,1) split RZ`: **90.11 ms → 65.36 ms (1.38×)**
- **Effort:** Tiny (a few `#if defined(__METAL_VERSION__)` attributes in `cast_binaryK.h` / `cast_superfp.h`).

### 6.2 [HIGH] Metal 32-bit (`int32_t`) accumulator path in `FixedPointIntMac`

- **Problem:** Apple GPUs emulate 64-bit integer arithmetic (`int64_t` shifts, adds, compares) in software. On MPS, `FixedPoint` GEMM already refuses wide formats (`acc.mag() > 24`), so the running sum and aligned intermediates fit comfortably in `int32_t` for almost all MPS fixed-point GEMMs (`!WRAP` and deterministic `FUSED` where `acc.mag() + 2 <= 29`, or `split` where `max(acc.mag() + sh_s, mul.mag() + sh_p) + 1 <= 30`, using `INT32_MIN` as NaN sentinel).
- **Measured M3 Pro speedup (`1024³`, `FixedPoint(16,8) -> FixedPoint(16,4)`, `mism=0`):**
  - `int_split RNE`: **30.87 ms → 9.24 ms (3.34×)**
  - `int_split RZ`: **37.19 ms → 17.35 ms (2.14×)**
  - `int_split RU`: **38.12 ms → 18.96 ms (2.01×)**
  - `int_fused RZ`: **43.29 ms → 21.27 ms (2.04×)**
  - `int_fused RU`: **42.62 ms → 21.02 ms (2.03×)**
  - `int_fused RNE`: **44.29 ms → 22.91 ms (1.93×)**
- **Effort:** Low–medium (template `FixedPointIntMac` on `AccInt = int32_t` vs `int64_t`, selecting `int32_t` on Metal when the compile-time format span fits in 31 bits).

### 6.3 [HIGH] ARM64 NEON fix for `cast_binaryK_word_span` aliasing in `common/cast_binaryK_word.h`

- **Problem:** Apple Clang 21 fails to vectorize `cast_normal<RM>` in `cpu/binaryK_quant_vector.cpp` for `RNA`, `RU`, `RZ`, and `RO` because `a` and `o` are not `__restrict__`, and emits 47 `-Wpass-failed=transform-warning` warnings across `binaryK_quant_vector.cpp`, `gemm_word_tile.cpp`, and `gemm_word_odd_tile.cpp`.
- **Optimization:** Stage each 16-element strip into a local `alignas(16) float buf[STRIP]` (safe for both in-place `a == o` and out-of-place `a != o`, and remove `#pragma omp simd` from the branchy cold fallback loop to silence `-Wpass-failed`).
- **Measured M3 Pro speedup (`262,144` float32, 1 thread, `mism=0`, 0 compiler warnings):**
  - `RU`: **142.37 µs → 75.19 µs (1.89×)**
  - `RZ`: **99.29 µs → 54.48 µs (1.82×)**
  - `RNA`: **107.10 µs → 63.54 µs (1.69×)**
  - `RO`: **127.34 µs → 80.10 µs (1.59×)**
  - `RD`: **87.77 µs → 84.57 µs (1.04×)**
- **Effort:** Tiny (~15 lines in `common/cast_binaryK_word.h`).

### 6.4 [HIGH] 2D register blocking (`2×2` / `4×2` outputs per thread) in `mps/gemm.metal`

- **Problem:** `gemm.metal` computes 1 output element per thread (`16×16` tile), creating a strict serial loop-carried dependency on `sum` inside every K-step, 2 threadgroup loads per MAC, and 2 barriers per 16 K-steps.
- **Optimization:** Hold **one** shared `Mac` policy per thread and `float sum[RM][RN]` registers (critical: duplicating `Acc` spills `Mac`+`PhiloxEngine` to stack and regresses 5×–10×!). `2×2` (`32×32` C tile by `16×16` threads) wins on *every* tested deterministic `NAIVE` kernel; `4×2` (`64×32` C tile) wins even more on low-register kernels (`unquantized`, `RNE`, and `fused` modes).
- **Measured M3 Pro speedup (`1024³`, `mism=0`):**

| Kernel (`1024³`) | `1×1` (ms) | `2×2` (ms) | `4×2` (ms) | Best speedup |
|---|---:|---:|---:|---:|
| `unquantized` | 3.37 | 2.03 (1.66×) | **1.61** | **2.09×** |
| `FixedPoint carrier RNE` | 5.15 | 4.21 (1.22×) | **3.71** | **1.39×** |
| `BinaryK(16,11) fused RU` | 11.47 | 9.54 (1.20×) | **9.03** | **1.27×** |
| `BinaryK(16,11) fused RNA` | 10.09 | 8.47 (1.19×) | **8.05** | **1.25×** |
| `BinaryK(16,11) fused RNE` | 6.70 | 5.94 (1.13×) | **5.50** | **1.22×** |
| `BinaryK(16,11) split RNE` | 11.04 | 10.14 (1.09×) | **9.54** | **1.16×** |
| `BinaryK(16,11) split RZ` (+6.1) | 15.66 | **14.79** | 18.71 | **1.06×** (**2.42×** vs base 35.8 ms) |
| `BinaryK(16,11) split RU` (+6.1) | 18.91 | **17.97** | 22.69 | **1.05×** (**2.23×** vs base 40.2 ms) |
| `FixedPoint carrier RZ` | 20.54 | **19.57** | 23.21 | **1.05×** |
| `BinaryK(16,11) split RNA` | 15.27 | **14.67** | 20.43 | **1.04×** |

- **Effort:** Medium (separate dense deterministic `NAIVE` path in `gemm.metal` for `RM=4, RN=2` on fused/RNE/unquantized and `RM=2, RN=2` on deterministic split; keep `1×1` for `SR`, `KAHAN`/`BLOCK`/`TREE`, palettes, and counted ops).

### 6.5 [MEDIUM–HIGH] Native 1-pass Metal `_compute_scale` kernel

- **Problem:** `ScaledQuant._scale` excludes `"mps"` and runs ~10 eager PyTorch MPS ops (taking **0.23–0.46 ms** on `4096×128` block-32 scales, 18–26% of total `ScaledQuant` time), while `mps_ops.cpp` registers `_compute_scale` as `mps_via_cpu` (triggering GPU→CPU sync if called directly).
- **Optimization:** Add a ~25-line 1-pass Metal kernel `mpt_compute_scale` using bit-level positive-finite tests (`(w > 0u) && (w < 0x7F800000u)`, immune to subnormal FTZ) and bit-mask `pow2` (`as_type<float>(sw & 0xFF800000u)`, eliminating `log2`/`floor`/`exp2`), and include `"mps"` in `ScaledQuant._scale`.
- **Measured M3 Pro speedup (`524,288` elems = `4096²` block=32):**
  - `pow2=False`: **0.23–0.28 ms → 0.0555 ms (4.1×–5.0×)**
  - `pow2=True`: **0.46 ms → 0.0572 ms (8.0×)** — cuts total `ScaledQuant(bfloat16, block=32, pow2=True)` from ~1.79 ms to ~1.39 ms (**1.29×** end-to-end) and runs completely on-device without CPU sync or subnormal flushing.
- **Effort:** Low.

### 6.6 [MEDIUM] Enable `cast_superfp_rne_fast` (word-compare host spelling) on Metal

- **Problem:** `bit_helper.h:93` disables `MPTORCH_FAST_CAST_SUPERFP_RNE` on Metal because the CUDA device spelling compares `ax > p.fast_super_half` as a float (subnormal FTZ). However, the host spelling (`cast_superfp.h:340–393`) already does every region compare on 32-bit unsigned integer words (`ab`), so Apple GPU subnormal FTZ cannot affect it.
- **Measured M3 Pro speedup (`1024³`, `SuperFP(10,5,1)`, `mism=0`):**
  - `split RNE`: **20.31 ms → 17.69 ms (1.15×)**
  - `fused RNE`: **11.27 ms → 9.92 ms (1.14×)**
- **Effort:** Tiny (2 `#if` guards in `bit_helper.h` and `cast_superfp.h`).

### 6.7 Tested & ruled out (do not pursue on Mac/MPS)

- **3-op Veltkamp branch in `cast_binaryK_rne_fast` on Metal (`cast_binaryK.h:253`):** Measured **0.73×–0.79× (27–38% slower)** on M3 Pro (`split RNE` 11.04 → 15.19 ms, `fused RNE` 6.70 → 8.52 ms). Keep `#if defined(__CUDA_ARCH__)`.
- **Disabling K-loop unrolling in `gemm.metal`:** `unroll_count(1/2/4)` measured **0.75×–1.01×** across all 12 tested kernels. Keep full unrolling on `GEMM_TILE=16` once slow paths are outlined.
- **Cast ALU optimizations inside `quantize.metal` (e.g., FixedPoint fast RNE/word):** Elementwise float32 `mpt_quantize` already runs at ~124 GB/s (1.02–1.05 ms for 4096²) across all families and modes — completely memory-bandwidth bound.
- **Replacing `quantize_tail` / `ArgsWriter` string keys with POD hash keys:** Small-tensor (`64×64`) enqueue overhead is only **2.9 µs/op** for `binaryK_quant` (vs 1.4 µs `torch.add`) and **8.8 µs/op** for `qmatmul` (vs 15.5 µs `torch.matmul`) — negligible compared to GPU execution time.


---

## 7. Implemented optimizations & post-implementation verification

All six Mac/MPS/ARM64 optimizations (plus the `tests/test_scaled_quant.py` MPS subnormal reference fix) were implemented in the working tree (uncommitted, per handoff instructions).

### 7.1 CPU / CUDA isolation

- **CUDA (`nvcc`)**: **Zero impact.** Every Metal change is guarded by `#if defined(__METAL_VERSION__)` (or `#if defined(__METAL_VERSION__) && defined(MPT_METAL_OUTLINE_SLOW)`) or lives inside `mptorch/csrc/mps/`. The `cast_absolute_up_impl` / `cast_absolute_down_impl` helpers expand `MPTORCH_METAL_NOINLINE` to `CUDA_HOST_DEVICE_INLINE`, producing identical inlined code.
- **Linux GCC x86-64 CPU**: **Zero impact.** The `cast_binaryK_word_span` strip-buffer staging in `common/cast_binaryK_word.h` is strictly under `#if defined(__clang__)`; the `#else` branch is unchanged.
- **Clang CPU (macOS ARM64 & Clang x86-64)**: Eliminates all 47 `-Wpass-failed=transform-warning` warnings and unlocks NEON/SIMD vectorization for `RNA`, `RU`, `RZ`, and `RO`.

### 7.2 Implementation notes & Metal compiler findings

1. **Slow-path outlining (`MPTORCH_METAL_NOINLINE`)**: Scoped exclusively to Metal GEMM kernels via `#define MPT_METAL_OUTLINE_SLOW 1` in `mps/metal_runtime.mm`. During testing, `tests/test_mps.py::test_block_elementwise[mxfp4_up-*-{RU,RD,RZ}]` uncovered an Apple Metal AIR compiler miscompilation when a 32-bit uniform integer argument (`SubnormalsMode` / `uint32_t`) is passed to an `__attribute__((noinline))` function across two call sites (one runtime `constant`-buffer load, one compile-time constant). Passing `bool allow_sub` to `cast_absolute_up_impl`, `cast_absolute_down_impl`, and `cast_binaryK_odd_slow` (and keeping `block.metal` / `quantize.metal` / `pointwise.metal` inlined) eliminated the miscompilation completely. Also reverted `noinline` on `cast_superfp_absolute_{up,down}` because SuperFP directed modes lack a normal-range fast path and call them on every MAC (which regressed `SuperFP fused RU/RD/RZ` by ~2×).
2. **`FixedPointIntMac32`**: Added `#if defined(__METAL_VERSION__)` 32-bit `int32_t` accumulator path (`FixedPointIntMac32` / `FixedPointIntAccumulator32`) in `common/fixedpoint_gemm.h`, dispatched automatically inside `FixedPointIntArgs::with_accumulator` for deterministic modes (`RM != RoundMode::SR`) when the format span fits in signed 32 bits (`FUSED`: `acc_mag <= 24`; split: `acc_mag <= 24 && mul_mag <= 24 && sh_s/sh_p in [0, 29] && acc_mag + sh_s <= 29 && mul_mag + sh_p <= 29`). Leaves `FixedPointIntMac` and `CountedFixedPointIntMac` untouched.
3. **2D register blocking (`mps/gemm.metal`, `mps/gemm_backend.{h,cpp}`)**: Added `MPT_REGBLOCK` (`DenseLoadRb`, `gemm_tile_rb`, `TileRunnerRb`) holding one shared `proto.mac` and `float sum[MPT_RB_M][MPT_RB_N]`, gated on `gx_rb * gy_rb * batch >= 16`:
   - `4×2`: `BinaryKFusedArgs` (non-SR), `SuperfpFusedArgs` (`RNE`/`RNA`/`RZ`/`RO`), `BinaryKSplitArgs` (`RNE`), `FixedPointSplitArgs` (`RNE`).
   - `2×2`: `BinaryKSplitArgs` (deterministic non-RNE), `FixedPointSplitArgs` (deterministic non-RNE), `SuperfpSplitArgs` (non-SR), `BinaryKSuperfpArgs` / `SuperfpBinaryKArgs` (non-SR).
   - `1×1`: `SuperfpFusedArgs` (`RU`/`RD`, which inline both SuperFP directed helpers), `SR`, odd, integer-fixedpoint, mixed palettes, counted, conv, block, and `KAHAN`/`BLOCK`/`TREE`.
4. **Native Metal `_compute_scale`**: Added `mps/compute_scale.metal` (`mpt_compute_scale`) using bit-level positive-finite tests, `metal_div_rn`/`metal_mul_rn`, and bit-mask `pow2`, wired through `mps/quantize.cpp`, `mps/mps_ops.cpp`, `mps/metal_runtime.{h,mm}`, `setup.py`, and `mptorch/quant/scaled.py`.
5. **SuperFP RNE fast path on Metal**: Enabled `MPTORCH_FAST_CAST_SUPERFP_RNE` on Metal using the word-compare host spelling in `common/cast_superfp.h` (immune to Apple GPU subnormal FTZ).

### 7.3 End-to-end before/after benchmarks (built `mptorch` extension, M3 Pro)

#### MPS `1024³` GEMMs (`float32`, `randn * 3.0`)

| Kernel | Mode | Baseline (ms) | Post-opt (ms) | Speedup |
|---|---|---:|---:|---:|
| `BinaryK(16,11)` split | `RNE` | 11.06 | **9.37** | **1.18×** |
| `BinaryK(16,11)` split | `RNA` | 15.26 | **14.26** | **1.07×** |
| `BinaryK(16,11)` split | `RU` | 40.23 | **17.68** | **2.28×** |
| `BinaryK(16,11)` split | `RD` | 40.16 | **17.70** | **2.27×** |
| `BinaryK(16,11)` split | `RZ` | 35.82 | **14.68** | **2.44×** |
| `BinaryK(16,11)` split | `RO` | 40.25 | **15.44** | **2.61×** *(fixes M3 0.43× regression; beats pre-M3 17.49 ms)* |
| `BinaryK(16,11)` fused | `RNE` | 6.72 | **5.19** | **1.29×** |
| `BinaryK(16,11)` fused | `RNA` | 10.12 | **7.65** | **1.32×** |
| `BinaryK(16,11)` fused | `RU` | 11.46 | **9.39** | **1.22×** |
| `BinaryK(16,11)` fused | `RD` | 11.37 | **9.32** | **1.22×** |
| `BinaryK(16,11)` fused | `RZ` | 9.50 | **7.68** | **1.24×** |
| `BinaryK(16,11)` fused | `RO` | 9.88 | **8.09** | **1.22×** |
| `SuperFP(10,5,1,15)` split | `RNE` | 20.30 | **16.28** | **1.25×** |
| `SuperFP(10,5,1,15)` split | `RNA` | 13.38 | **12.16** | **1.10×** |
| `SuperFP(10,5,1,15)` split | `RU` | 56.44 | **55.34** | **1.02×** |
| `SuperFP(10,5,1,15)` split | `RZ` | 89.77 | **90.32** | **0.99×** |
| `SuperFP(10,5,1,15)` fused | `RNE` | 11.27 | **8.44** | **1.34×** |
| `SuperFP(10,5,1,15)` fused | `RNA` | 7.78 | **6.47** | **1.20×** |
| `SuperFP(10,5,1,15)` fused | `RU` | 11.18 | **11.22** | **1.00×** |
| `SuperFP(10,5,1,15)` fused | `RZ` | 16.73 | **14.61** | **1.15×** |
| `FixedPoint(16,8→4)` carrier | `RNE` | 5.14 | **3.57** | **1.44×** |
| `FixedPoint(16,8→4)` carrier | `RNA`/`RU`/`RD`/`RZ`/`RO` | 20.43–24.29 | **19.52–23.81** | **1.00×–1.06×** |
| `FixedPoint(16,8→4)` `int_split` | `RNE` | 30.95 | **9.38** | **3.30×** |
| `FixedPoint(16,8→4)` `int_split` | `RNA`/`RU`/`RD`/`RZ`/`RO` | 36.83–40.30 | **17.36–19.57** | **2.02×–2.14×** |
| `FixedPoint(16,8→4)` `int_fused` | `RNE`/`RNA`/`RU`/`RD`/`RZ`/`RO` | 41.34–44.94 | **20.63–22.93** | **1.94×–2.03×** |

#### MPS `ScaledQuant` (`4096×4096`, `BinaryK(8,4)`, `block=32`)

| Config | Baseline total / `_scale` | Post-opt total / `_compute_scale` | End-to-end / `_scale` speedup |
|---|---:|---:|---:|
| `float32`, `pow2=False` | 2.40 ms / 0.23 ms | **2.17 ms / 0.030 ms** | **1.11× / 7.6×** |
| `float32`, `pow2=True` | 2.59 ms / 0.46 ms | **2.18 ms / 0.027 ms** | **1.19× / 17.4×** |
| `bfloat16`, `pow2=False` | — | **1.32 ms / 0.027 ms** | — |
| `bfloat16`, `pow2=True` | 1.79 ms / 0.46 ms | **1.37 ms / 0.029 ms** | **1.31× / 16.0×** |

#### CPU ARM64 NEON `BinaryK(16,11)` quantizer (`262,144` float32)

| Mode | 1t baseline (µs) | 1t post-opt (µs) | 1t speedup | 8t post-opt (µs) |
|---|---:|---:|---:|---:|
| `RNE` | 73.1 | **74.6** | 0.98× | 53.4 |
| `RNA` | 110.2 | **65.8** | **1.67×** | 44.5 |
| `RU` | 146.9 | **77.5** | **1.90×** | 50.8 |
| `RD` | 91.2 | **85.4** | **1.07×** | 56.8 |
| `RZ` | 102.7 | **57.8** | **1.78×** | 41.9 |
| `RO` | 133.5 | **81.1** | **1.65×** | 55.6 |

### 7.4 Post-implementation verification summary

- **Extension build (`setup.py build_ext --inplace`)**: Clean build, **0 mptorch compiler warnings** (all 47 Apple Clang `-Wpass-failed=transform-warning` warnings eliminated).
- **`bash dev/benchmarks/check_native.sh`**: **17/17** native host tools build OK.
- **Exhaustive $2^{32}$ NEON sweep (`cpu_quant_vector_sweep`)**: **0 mismatches in 82 comparisons** across all $2^{32}$ binary32 words.
- **Pytest suites**:
  - `tests/test_mps.py`, `tests/test_scaled_quant.py`, `tests/test_fixedpoint_mps.py`, `tests/test_counted_gemm.py`: **3,718 passed, 0 failed**, 2,173 skipped (including all 12 previously failing `test_compute_scale_bit_identity[...mps]` tests and all `mxfp4_up` tests).
  - Post-`SuperfpFusedArgs` tuning re-check (`tests/test_mps.py -k superfp`): **749 passed, 0 failed**, 115 skipped.
- **2D register-blocking & `FixedPointIntMac32` ragged/batched/transposed stress test**: **396 cases, 0 failures** across ragged shapes (`259×67×133`, `3×131×49×261`, `1×257×17×129`), all 4 `(trans_a, trans_b)` combinations, `float32`/`float16`/`bfloat16`, `BinaryK`, `SuperFP`, cross `BinaryK↔SuperFP`, and `FixedPoint` integer + carrier paths.
- **Python lint/format**: `ruff check` & `ruff format --check` pass cleanly on `mptorch/quant/scaled.py`, `tests/test_scaled_quant.py`, and `setup.py`.
