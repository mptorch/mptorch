# Mac round 2026-12-07: report

The brief is `dev/mac_round_2026-12-07.md`. Every step passed: no test failed,
the exhaustive sweep found 0 mismatches in 324 cases (the 63 OCP cases
included), and its control bites. No tracked file changed, and nothing was
committed.

| step | result | time |
|---|---|---:|
| 1. build | clean rebuild, 132 units, no new warning | 52.3 s |
| 2. `test_mps.py`, `test_fixedpoint_mps.py` | 1232 passed, 84 skipped, 0 failed | 8.8 s |
| 3. `tests/` | 13,280 passed, 8,890 skipped, 0 failed | 190.7 s |
| 4. `mps_backend.py sweep` | 324 cases, 0 mismatches | 1169.5 s |
| 4. `mps_backend.py control` | 248,512,514 and 2,261,778,181 mismatches (must be nonzero) | 6.8 s |
| 5. Triton probe | `False`; `import mptorch.quant` imports no `triton` | |
| 6. `ocp_cast_sweep.py` | skipped, as the brief says | |
| extra: `tests/` on CI's build flags | 13,940 passed, 8,230 skipped, 0 failed | 363.5 s |

## 1. Commit and machine

- **Commit:** `d341da4`, level with `origin/feature-refactor`. It is `c238f41`
  plus one commit, which changes only Python: a comment in
  `mptorch/quant/functional/pointwise.py`, a test in
  `tests/test_ergonomics_guards.py`, and the brief.
- **Machine:** Apple M3 Pro (11 CPU cores, 18 GB), macOS 26.7 (25G229).
- **Toolchain:** Apple clang 21.0.0 (`clang-2100.1.1.101`), Python 3.14.10,
  torch 2.15.0, MPS available.

## 2. Build (step 1)

`uv run --no-sync python setup.py build_ext --inplace` found nothing to do
(`ninja: no work to do`). The C++ last changed in `3cf7eda`, and this Mac had
built after pulling it (14:07). To get a build time and the full warning list,
I cleaned the object directory (`ninja -t clean` in
`build/temp.macosx-11.0-arm64-d8396614b1`) and rebuilt:

- **Time:** 52.3 s wall (410.7 s user, 41.0 s sys), 132 translation units. On
  2026-12-02 it was 52.6 s for 130 units.
- **Warnings:** four, none of them new and none from mptorch's code:
  - three from `ld`: "building for macOS-11.0, but linking with dylib" for
    `libc10`, `libtorch` and `libtorch_cpu` (built for 14.0);
  - torch's `ATen/mps/MPSStream.h:133`: "'MPSGraphCompilationDescriptor' is
    only available on macOS 12.0 or newer", reached through
    `mps/metal_runtime.mm`.
- **Flags:** all 132 compile lines carry `-ffp-contract=off
  -DMPTORCH_FAST_CAST=1`. The build printed neither `Fast cast paths off` nor
  `OpenMP unavailable`. This Mac has no compiler cache on `PATH`.
- `mptorch/_C.abi3.so` is 13,839,528 bytes.

**The Metal cache was warm**, contrary to the brief's estimate of about
10 minutes. The Metal-visible source text last changed in `8945c21`
(`build/generated/mps_metal_sources.h` dates from that pull, 09:54); `3cf7eda`
changed only a comment in `mps/mps_ops.cpp`, which is host code. This Mac ran
the MPS tests this morning for `3954d39` and `3d473ec`, which compiled the
kernels. The restored cases had all run before the audit, so their kernels
were cached too: the slowest call in step 2 took 0.23 s.

## 3. MPS test files (step 2)

`uv run --no-sync pytest tests/test_mps.py tests/test_fixedpoint_mps.py -q`:
**1232 passed, 84 skipped, 0 failed** in 8.83 s.

The skips:
- 82: "Built without MPTORCH_ODD_ACCUMULATED=1." (`test_mps.py:1534`, `:1550`,
  `:1606`). Section 7 runs them.
- 2: "TREE sums products pairwise; a fused mac has none" (`test_mps.py:989`).

The restored cases all ran and passed on MPS:

| test | cases | of which restored |
|---|---:|---|
| `test_subnormal_inputs_round_exactly` | 54 | 6 per mode for each of the nine modes (RNA, RZ, RO among them) |
| `test_scaled_quant_fused` | 20 | 6: `BinaryK` `RU` and `RO` on `tensor`, `row` and `block` |
| `test_block_elementwise` | 108 | 13 `sfp_fos_mse`: all nine modes in float32, RNE and SR in float16 and bfloat16 |
| `test_block_gemm_of_operands_packed_on_the_cpu` | 4 | 4 |

## 4. Full suite (step 3)

`uv run --no-sync pytest tests/ -q`: **13,280 passed, 8,890 skipped, 0 failed**
in 190.71 s.

The 12 `test_scaled_quant.py::test_compute_scale_bit_identity[...-mps]`
failures of 2026-12-02 are gone. The skips are what this Mac cannot run (no
CUDA device or Triton, no float64 on MPS), combinations that do not exist (a
fused mac has no TREE), and the cases that need CI's build flags (section 7
lists the reasons). The slowest test was
`test_cpu_simd.py::test_the_vector_tiles_return_the_scalar_kernels_words` at
4.5 s, followed by `test_attention.py::test_inductor` at 3.2 s; everything else
took under 1.8 s.

## 5. Exhaustive sweep and control (step 4)

`uv run --no-sync python dev/benchmarks/mps_backend.py sweep`: **324
format/mode cases, 0 mismatches in all**, and 0 on subnormal inputs in every
case. It took 1169.5 s (19:29).

| family | cases | mismatches |
|---|---:|---:|
| binaryK | 135 | 0 |
| superfp | 63 | 0 |
| fixedpoint | 63 | 0 |
| OCP (new) | 63 | 0 |

The OCP cases are each of these seven formats in all nine modes:
- E4M3 under `SAT_FINITE` (the preset) and `SAT_NONE`;
- E5M2 under `SAT_NONE` (the preset) and `SAT_FINITE`;
- E2M3, E3M2 and E2M1.

This is the first exhaustive run of the OCP quantizers on MPS, and every one
agrees with the CPU word for word, SR included.

The sweep prints one expected `FormatRangeWarning` at the start: `SuperFP(9,
3, 1, bias=3)` has values finer than binary32's smallest subnormal. That
format is one of the sweep's deliberate edge cases.

`control`: "explicit FMA in the split: 248512514 mismatches" and
"math_mode(fast): 2261778181 mismatches", both nonzero as required. These are
the same counts as on 2026-12-01. It took 6.8 s.

## 6. Triton (steps 5 and 6)

- `triton_available()` prints `False`.
- After `import mptorch.quant`, `sys.modules` holds no `triton` and no
  `triton.*`, and the only `_triton` module loaded is
  `mptorch.quant._triton` itself.
- Triton is not installed on this Mac, so the check above passes trivially. I
  also put a stub `triton` package (`triton` and `triton.language`, each
  logging its import) on `PYTHONPATH` and repeated it:
  - `import mptorch.quant` imported nothing;
  - `QLinear` forward and backward on the CPU and on MPS imported nothing, both
    with `MPTORCH_TRITON_FUSE_GEMM=0` and with `=1`, because the layers test
    `input.is_cuda` before the probe;
  - `require_fp8_tensor_core(torch.device("mps"))` raised "tensor_core=True
    requires a CUDA device with compute capability >= 8.9, got mps" without
    importing anything;
  - only an explicit `triton_available()` imported the stub, and it returned
    `False`, because the stub has no `triton.language.extra.cuda`.
- Step 6 (`ocp_cast_sweep.py`) is skipped, as the brief says.

## 7. Extra: the suite on CI's build flags

The brief's build command leaves out `MPTORCH_ODD_ACCUMULATED=1` and
`MPTORCH_COUNTING=1`, which CI's `build-macos` job sets. Its runners may skip
MPS (`HAS_MPS`), so only a Mac round runs those MPS cases on a GPU. I built
that configuration in its existing directory
(`build/temp.macosx-11.0-arm64-75257afeb6`, last built on 2026-12-02):

- **Build:** 68.9 s (555.4 s user), 170 units, the same four warnings, fast-cast
  flags on all 170.
- **`tests/`:** **13,940 passed, 8,230 skipped, 0 failed** in 363.5 s. That is
  660 more tests than the default build ran. The extra time is presumably Metal
  compiling the odd-accumulated and counted kernels the default build never
  reaches.
- **Skips by reason:**

| skips | reason |
|---:|---|
| 7513 | No CUDA-capable device found. |
| 593 | MPS has no float64 tensors. |
| 34 | needs two CUDA devices |
| 29 | CUDA + Triton required |
| 9 | Inductor's CPU code generation is exercised on Linux |
| 5 | no CUDA |
| 4 | could not import 'triton' |
| 7 | float64 on MPS by other words: "MPS has no float64" (1), a wide result refused there (4), bfloat16 GEMMs tested on the CPU and CUDA (2) |
| 29 | inherent combinations: no tree on a fused mac (12), fixed point's own counted ops (6), an unsigned symmetric format (6), KAHAN's outer format (2), OCP's scale rule (2), fused fixed point's integer accumulator (1) |
| 7 | tests of the opposite build configuration ("Built with MPTORCH_COUNTING=1.", "the odd kernels are built", ...) |

I then rebuilt without the variables, which was a relink only (`ninja: no work
to do`), so the tree is back on the default build it had before this round.

## 8. Timings against 2026-12-02

Nothing is slower.

- **Build:** 52.3 s against 52.6 s.
- **Suite:** 190.7 s on a warm cache against 1173.6 s on a cold one. The suite
  also has about half as many tests since the audit (`9b8c5d2`), so the two
  totals do not compare.
- **Sweep:** the 2026-12-02 report has no sweep. Against 2026-12-01 (261 cases
  in 940 s), the rate is the same: 3.61 s per case now, 3.60 then.
- **Control:** 6.8 s against 6.5 s on 2026-12-01.

## 9. Files

- **Tracked:** none changed (`git status --porcelain --untracked-files=no` is
  empty).
- **New:** this report.
- **Build products:** the clean rebuild of the default configuration's object
  directory, and the incremental rebuild of the CI configuration's.
- **Scratch:** the logs, the Triton stub and the probe script are in the
  session's scratchpad, outside the repository.
