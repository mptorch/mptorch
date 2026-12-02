# Mac round 2026-12-01: report

The brief is `dev/mac_round_2026-12-01.md`. The commit, as pushed, does not
build on the Mac, and once built, every MPS kernel fails to compile. Two small
fixes, one in `mps/gemm_backend.cpp` and one in `common/modes.h`, make
everything pass: `test_mps.py`, the five format modules, the full suite, both
exhaustive sweeps and their controls. Section 2 has both fixes with their
hunks. `test_mps.py` had no case of the new mode, so section 6 adds them. The
fixes and the tests are one commit, and this report is another.

**For the Linux side:** `common/modes.h` changed (a Metal-only arm, the
host/CUDA line kept verbatim in its `#else`). Please rerun
`dev/benchmarks/gates/binary_identity.py` if the identity of this commit's
objects matters; the arm should move nothing but nvcc's module ID hash.

## 1. The commit and the machine

- **Commit:** `b093079 satnone changes in the finite domain`, level with
  `origin/feature-refactor` after a fetch; `git status --short` showed no
  tracked changes before the run.
- **Machine:** Apple M3 Pro (11 cores: 5 performance, 6 efficiency), 18 GB,
  macOS 26.7 (25G229).
- **Toolchain:** Python 3.14.10 (uv-managed), torch 2.15.0, Apple clang 21.0.0
  (clang-2100.1.1.101), Homebrew's libomp for the standalone CPU sweep.
- **Build flags:** CI's, `MPTORCH_ODD_ACCUMULATED=1 MPTORCH_COUNTING=1`,
  through `setup.py build_ext --inplace`; the tests ran `--no-sync`. No ccache
  is on `PATH`.

## 2. The two fixes

### 2.1 The build: `mps/gemm_backend.cpp`'s Args size asserts

The first build stopped at `mps/gemm_backend.o` (245 of 246 units built):

```
mps/gemm_backend.cpp:130:21: error: static assertion failed due to requirement
'sizeof(mptorch::gemm::BinaryKSplitArgs) == 60': write every BinaryKSplitArgs field
    note: expression evaluates to '68 == 60'
```

and the same for nine more Args. The commit raised the two component asserts
(`BinaryKCommon` 16 -> 20, `SuperfpCommon` 12 -> 16) and `ArgsWriter`'s
`set(Common)` prints `.domain`, but the Args asserts that contain a Common
were left at their old sizes. Every miss is exactly 4 bytes per Common member
(split 2, fused 1, cross 2, block 1, palette split 2, palette fused 1), so no
Args gained a field of its own, and the writer already covers the new one:

| Args | old | new |
|---|---|---|
| `BinaryKSplitArgs`, `SuperfpSplitArgs` | 60 | 68 |
| `BinaryKFusedArgs`, `SuperfpFusedArgs` | 32 | 36 |
| `BinaryKSuperfpArgs`, `SuperfpBinaryKArgs` | 56 | 64 |
| `BlockSplitArgs` | 32 | 36 |
| `BinaryKSplitMixedArgs` | 232 | 240 |
| `SuperfpSplitMixedArgs` | 288 | 296 |
| `BinaryKFusedMixedArgs` | 116 | 120 |
| `SuperfpFusedMixedArgs` | 144 | 148 |

The hunk changes only those ten numbers (`git diff mptorch/csrc/mps/gemm_backend.cpp`).

### 2.2 Metal: `common/modes.h`'s `SATURATION_DOMAIN_FLIP`

With 2.1 the build passed, and `test_mps.py` gave **2029 failed, 7 passed,
56 skipped** (7:00). Every failure is the same Metal compile error; the first:

```
FAILED tests/test_mps.py::test_binaryK_quantize[8-4-None-True-SAT_NONE-SUBNORMALS-None-float32-RNE]
RuntimeError: mptorch: compiling the MPS kernel mpt_quantize failed. ...
    return make_binaryK_params<float>(3, 4, 8, true, SaturationMode(2), Domain(0), false);
and the Metal compiler said:
common/modes.h:106:15: error: program scope variable must reside in constant address space
constexpr int SATURATION_DOMAIN_FLIP = 4;
```

MSL puts a namespace-scope variable in the `constant` address space, and
`modes.h` is included at `bit_helper.h:12`, before `MPTORCH_CONSTANT` is
defined (`bit_helper.h:37`), so the header needs its own Metal arm. A scratch
compile of the flattened prelude through `torch.mps.compile_shader` showed
this is the only Metal error, and that the arm fixes it:

```diff
--- a/mptorch/csrc/common/modes.h
+++ b/mptorch/csrc/common/modes.h
@@ -103,7 +103,13 @@ enum class Domain
 #define MPTORCH_MODES_FN constexpr inline
 #endif
 
+// Metal puts a program-scope variable in the constant address space, and
+// bit_helper.h's MPTORCH_CONSTANT is not defined yet here.
+#if defined(__METAL_VERSION__)
+constexpr constant int SATURATION_DOMAIN_FLIP = 4;
+#else
 constexpr int SATURATION_DOMAIN_FLIP = 4;
+#endif
```

Sections 3 to 5 ran with both fixes.

## 3. Step 2: the tests

| Run | Result | Time |
|---|---|---|
| `tests/test_mps.py` | **2036 passed**, 56 skipped | 3:53, cold Metal cache |
| `test_binaryk_p3109.py test_superfp_quantize.py test_binaryk_quantize.py test_saturation_domain.py test_number_formats.py` | **1733 passed**, 815 skipped | 2:04 (9.5 s warm) |
| `tests/` | **28,893 passed**, 17,625 skipped, 0 failed | 20:20 |

- **The skips.** The five modules' 815: 796 CUDA, 17 MPS float64, 2 "KAHAN
  takes no outer format". The full suite's 17,625: 15,642 CUDA, 1,886 MPS
  float64/binary64, 97 by design (56 "a fused mac has no tree" for TREE, 9
  Inductor CPU codegen on Linux, 8 fused mac tree, 6 fixed point's own counted
  ops, 6 unsigned symmetric, 3 "Built with MPTORCH_COUNTING=1", 2 OCP, 2
  KAHAN). `test_mps.py`'s 56 skips were there as delivered too.
- **Code 6 on MPS.** The five modules hold 86 MPS cases whose id has
  `SAT_NONE-finite`; all 86 passed. `test_saturation_domain.py`'s GEMM tests on
  MPS passed too (`test_each_gemm_role_takes_its_domain[finite-mps]`,
  `[extended-mps]`, `test_a_format_object_carries_its_domain_to_the_gemm[mps]`,
  `test_sat_none_in_the_finite_domain_across_gemm_roles[mps]`).
- **The brief's claim about `test_mps.py` is not right.** `test_mps.py` does
  not import `tests/saturation_pairs.py`, and its `BINARYK` and `SUPERFP`
  tables have no `(SAT_NONE, Domain.FINITE)` row (their domain column holds
  `None` and `Domain.EXTENDED` only). Code 6 reaches MPS through the modules
  above and through the sweep in section 4, not through `test_mps.py`.
  Section 6 adds the rows, and a GEMM test.

## 4. Step 3: `mps_backend.py sweep` and `control`

- **`sweep`:** **261 format/mode cases, 0 mismatches in all** (0 on subnormal
  inputs), 15:40. Its 27 `SAT_NONE finite` cases (binaryK 8p4 signed
  SUBNORMALS, binaryK 8p4 unsigned NORMALS, superfp 3/4/1, each in all nine
  modes) all have 0.
- **`control`:** fails, as it must: explicit FMA in the split **248,512,514**
  mismatches, `math_mode(fast)` **2,261,778,181** (6.5 s).

### 4.1 `metal::copysign` on the quiet NaN

The brief asked whether `metal::copysign` signs the NaN cleanly on Apple
Silicon. It does:

- **The fast path runs on it.** The only saturation condition in
  `make_binaryK_params`' gate excludes SAT_PROPAGATE (the rest is about
  precision and exponents), so binaryK 8p4 signed SUBNORMALS
  under `SAT_NONE`/`FINITE` and RNE takes `cast_binaryK_rne_fast`, whose
  overflow and infinity arm is `copysignf(p.fast_ovf, origin_float)` with
  `fast_ovf = 0x7fc00000`. The sweep's RNE case for that format has 0
  mismatches over all 2^32 words.
- **A direct probe agrees.** I compiled `copysign(x, y)` on the GPU through
  `torch.mps.compile_shader`, for 7 magnitudes (two quiet NaNs, a payload NaN,
  a signalling NaN, inf, a subnormal, 1.0) against 20 sign sources (±inf,
  ±max, ±1, ±0, ±smallest and ±largest subnormal, ±qNaN, ±sNaN, ±payload NaN,
  ±2^31). All 140 pairs are the bit rule
  `(x & 0x7fffffff) | (y & 0x80000000)`: the quiet bit and payload survive, and
  `copysign(0x7fc00000, -inf)` is `0xffc00000`.
- **The library's words.** `binaryK_quantize` of 8p4 under `SAT_NONE`/`FINITE`
  gives the CPU's words on MPS in RNE, RZ, RU and RD for ±inf, ±8192,
  ±max binary32, ±240 and two payload NaNs:

  ```
  RNE 7fc00000 ffc00000 7fc00000 ffc00000 7fc00000 ffc00000 43700000 c3700000 7fc12345 ffc12345
  RZ  7fc00000 ffc00000 43700000 c3700000 43700000 c3700000 43700000 c3700000 7fc12345 ffc12345
  RU  7fc00000 ffc00000 7fc00000 c3700000 7fc00000 c3700000 43700000 c3700000 7fc12345 ffc12345
  RD  7fc00000 ffc00000 43700000 ffc00000 43700000 ffc00000 43700000 c3700000 7fc12345 ffc12345
  ```

  This is the brief's rule: infinities become the quiet NaN of their sign;
  overflow becomes a signed NaN except toward zero, which clamps to ±240; NaN
  payloads pass through.

## 5. Step 4: the CPU word casts under Apple clang

`dev/benchmarks/sweeps/cpu_word_cast_sweep.cpp`, built with the header's
flags for clang
(`clang++ -O3 -std=c++20 -ffp-contract=off -DMPTORCH_FAST_CAST=1
-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include
-L$(brew --prefix libomp)/lib -lomp -I mptorch/csrc`), from the commit's
headers before the `modes.h` arm, which changes no host token:

- **sweep:** `ok: 0 mismatches in all`, 14 formats x 5 modes (RNA, RU, RD,
  RZ, RO) over 2^32 words, including "binary8p4, SAT_NONE, finite domain" and
  "binary16p11, SAT_FINITE, extended domain"; 2:57.
- **control:** `control ok: 0 of the comparisons found no mismatch`: all 70
  comparisons mismatch (from 157,286,400 to 4,278,190,018); 3:07.

## 6. The new MPS tests

Added to `tests/test_mps.py` after sections 3 to 5 ran:

- **Quantizer rows.** `BINARYK` gains SatNone in the finite domain twice:
  signed 8p4 with SUBNORMALS (RNE runs it on the fast path, through
  `copysignf(p.fast_ovf, ...)`) and unsigned 8p4 with NORMALS (off it).
  `SUPERFP` gains it for signed SuperFP(3, 4, 1, 7) and unsigned
  SuperFP(4, 3, 1, 3). Each row runs in float32 under every rounding mode,
  which is 36 cases. `_cases` keeps float16 and bfloat16 for the first and
  widest formats only. The stale comment above `SUPERFP` ("The last has so
  many supernormal binades") now names the row it means.
- **`test_gemm_takes_each_formats_domain`.** It covers the two non-default
  domains (codes 6 and 4) in every Args kind whose size assert changed. That
  is 13 calls:
  - split and fused, binaryK and superfp;
  - the four palettes;
  - both cross-family macs;
  - binaryK and superfp under BLOCK with an 8-bit outer format;
  - the block GEMM's accumulate format.

  Each call runs in every rounding mode, which is 234 cases. Every format is
  8 bits wide, and the operands' rows are scaled from 2^-2 to 2^8 next to
  ±inf and a NaN. So some rows stay in range, some overflow in the sums and
  some in the products. Each case holds MPS to the CPU word for word, NaN
  payloads aside. It also asserts that the CPU's result differs from the
  same call in the mode's default domain, so the case cannot pass vacuously.
- **The test's two controls** are scratch builds, both since reverted:
  - **`ArgsWriter` writes no `.domain`:** all 117 extended-domain cases fail.
    The 117 finite-domain ones pass, because `Domain domain =
    default_domain(sat)` is evaluated while `sat` is still zero (SAT_FINITE),
    so the GPU always sees FINITE.
  - **`ArgsWriter` always writes `Domain::EXTENDED`:** all 117 finite-domain
    cases fail, and the extended ones pass.
- **With the tests:** `test_mps.py` gives **2306 passed**, 56 skipped. That
  is 270 more cases than section 3, which ran before they existed. `ruff
  check`, `ruff format --check` and `ty check` pass on the file.
