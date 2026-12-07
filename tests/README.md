# `mptorch` Test Suite

This directory holds the unit, integration, backend-parity, and compiler tests for `mptorch`.

## Running the Tests

```bash
# Full test suite (runs on CPU + CUDA or MPS when available)
pytest tests

# Single file or subset
pytest tests/test_ocp.py tests/test_ocp_gfloat.py

# CPU-only run (disabling CUDA)
CUDA_VISIBLE_DEVICES="" pytest tests

# Triton tests (disable fast autotune to benchmark all kernel configs)
MPTORCH_TRITON_FAST_AUTOTUNE=0 pytest tests/test_triton_fused_gemm.py tests/test_triton_tensorcore.py

# Parallel runs (limit OpenMP threads and isolate Triton caches per worker)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/triton_w1 pytest tests/test_triton_*.py
```

### Environment & Build Flags

| Flag / Env Var | Effect in Tests |
| --- | --- |
| `MPTORCH_TRITON_FAST_AUTOTUNE=1` | Set by default in `tests/conftest.py` (`os.environ.setdefault`) to collapse Triton `@triton.autotune` config lists to one portable tile config during unit tests. Set to `0` to run full autotuning. |
| `MPTORCH_TRITON=0` | Disables Triton backends and forces PyTorch / C++ fallback paths. |
| `MPTORCH_NO_ODD=1` | Build without round-to-odd (`carrier_rounding=RoundMode.RO`) kernels (`@requires_odd` skips). |
| `MPTORCH_ODD_ACCUMULATED=1` | Build including odd-carrier kernels for `KAHAN`, `BLOCK`, and `TREE` (`@requires_odd_accumulated`). |
| `MPTORCH_COUNTING=1` | Build including counted GEMM/conv event-counting kernels (`@requires_counting`). |
| `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` | Recommended to point to writable temp directories when running in restricted environments. |

## Test Tier Conventions

Layer, GEMM, reduction, and activation tests follow a three-tier structure:

- **Tier 1 (Exact / Wiring):** Identity or near-identity formats held against native PyTorch (`nn.Linear`, `nn.Conv*d`, `torch.matmul`, `F.softmax`, etc.) to validate autograd, shapes, dtypes, and dispatch without quantization noise.
- **Tier 2 (Statistical):** Realistic low-bit formats checked for finiteness and high cosine similarity / unbiased stochastic means against full-precision PyTorch.
- **Tier 3 (Bit-Exact Reference):** Independent Python / `Fraction` / `gfloat` / step-by-step references reproducing exact rounding placement, summation order, and overflow/saturation rules word for word.

## Helper & Infrastructure Files (8)

| File | Role |
| --- | --- |
| `__init__.py` | Marks `tests/` as a package for shared helper imports. |
| `conftest.py` | Sets `MPTORCH_TRITON_FAST_AUTOTUNE=1`, registers `tests/markers.py` device handling, and skips unsupported `mps` + `float64` combinations. |
| `markers.py` | Device lists (`available_devices`, `cuda_devices`, `accelerator_devices`, `float64_devices`) and build/device skip markers (`requires_cuda`, `requires_mps`, `requires_odd`, `requires_odd_accumulated`, `requires_counting`). |
| `quant.py` | Float32 bit-pattern helpers (`float_to_bits`, `bits_to_float`) shared by elementwise quantizer tests. |
| `saturation_pairs.py` | Canonical `(SaturationMode, Domain)` combinations (`SATURATIONS`, `SATURATION_PAIRS`). |
| `block_reference.py` | Independent NumPy/Python reference for `BlockFormat` packing, unpacking, scale rules, and Four-Over-Six tiles. |
| `fixedpoint_gemm_reference.py` | Exact `Fraction`-based step-by-step reference for fixed-point GEMM and stochastic rounding. |
| `models.py` | Small Hugging Face–style transformer/vision models (Llama, GPT-2, ViT) used by instrumentation and compile tests. |

## Test File Catalog (78)

### Elementwise Quantizers & Number Formats (15)

| File | What It Tests |
| --- | --- |
| `test_binaryk_quantize.py` | `binaryK_quantize` against `gfloat` (binary32 & binary64), stochastic rounding bounds/unbiasedness, non-finite inputs, and `max_finite`. |
| `test_binaryk_p3109.py` | `binaryK_quantize` against exact IEEE P3109 projection semantics at range boundaries, subnormals, and saturation/domain corners. |
| `test_superfp_quantize.py` | `superfp_quantize` against hand-derived value tables, supernormal binades, rounding modes, and stochastic rounding. |
| `test_fixedpoint_quantize.py` | `fixedpoint_quantize` against hand-derived fixed-point tables (signed, unsigned, symmetric, fractional lengths, SR). |
| `test_ocp.py` | Exact OCP floating-point formats (`OFP8_E4M3`, `OFP8_E5M2`, `OCP_E2M3`, `OCP_E3M2`, `OCP_E2M1`) across CPU, CUDA, and MPS, plus `Quant`/`ScaledQuant` integration. |
| `test_ocp_gfloat.py` | Exhaustive independent conformance oracle comparing `OCPFloat` formats against `gfloat` across all 2^16 float16/bfloat16 values and edge-case float32 sweeps. |
| `test_quantize_dispatch.py` | Binary32 vs. binary64 carrier dispatch, wide formats past binary32, `carrier=torch.float64`, misaligned views, and binary64 SR streams. |
| `test_quantize_inplace.py` | In-place `binaryK_quantize_`, `superfp_quantize_`, `fixedpoint_quantize_`, and `Quant(inplace=True)` parity, version counters, autograd guards, and zero CUDA allocation. |
| `test_quant_resolved.py` | Pre-resolved `Quant` spec parity with flat `*_quantize` functions (results, warnings, errors, line attribution, compile `lru_cache` freedom). |
| `test_scaled_quant.py` | `ScaledQuant` tensor/row/block granularities, power-of-two scales, margin, non-finite handling, fused vs. unfused parity, `_compute_scale`, and `torch.compile`. |
| `test_scaled_1pass.py` | Single-pass CUDA fused rowwise/blockwise `ScaledQuant` bit-for-bit parity against the 2-pass reference across formats, rounding modes, and shapes. |
| `test_saturation_domain.py` | Explicit `(SaturationMode, Domain)` pairs reaching all elementwise and GEMM kernels. |
| `test_subnormals_modes.py` | `SubnormalsMode` (`SUBNORMALS`, `NORMALS`, `EXTENDED_NORMALS`) behavior below the format floor. |
| `test_unsigned_zero.py` | P3109 unsigned-zero invariant (no `-0.0` returned by quantizers, GEMMs, or block ops). |
| `test_format_limits.py` | Carrier range/precision validation, `FormatRangeWarning`, and narrow-storage checks (`check_*_carrier`, `check_*_storage`). |

### Rounding Modes, RNG & Carrier Semantics (6)

| File | What It Tests |
| --- | --- |
| `test_stochastic_rounding.py` | Exact P3109 `SR` (StochasticA), `SR_B` (StochasticB), and `SR_C` (StochasticC) bit semantics via `_stochastic_cast`. |
| `test_sr_rng.py` | Philox RNG properties: seed determinism, element-index keying, thread-count independence, and stream alignment. |
| `test_carrier_rounding.py` | Round-to-odd (`carrier_rounding=RoundMode.RO`) primitives (FMA/ADD/MUL/DIV/SQRT), GEMMs, palettes, cross-family, and conv ops against exact `Fraction` references. |
| `test_float64_carrier.py` | End-to-end `carrier=torch.float64` across layers, recipes, `Quant`, `ScaledQuant`, and `BlockQuant`. |
| `test_cast_fast_paths.py` | CPU vs. CUDA bit-for-bit parity across Veltkamp float fast paths and integer fallback paths in binary32 and binary64. |
| `test_cpu_simd.py` | CPU SIMD (AVX2/NEON) vector loops matching scalar reference loops word for word. |

### GEMM, Accumulators & Fixed-Point Arithmetic (12)

| File | What It Tests |
| --- | --- |
| `test_qmatmul.py` | All eight flat GEMM wrappers (`{binaryK,superfp}_matmul[_fma][_mixed]`) across Tiers 1–3, rounding modes, SR, broadcasting, and validation. |
| `test_qmatmul_batched.py` | `torch.matmul` operand contract: 1D promotion, rank > 3 batching, broadcasting, and backward gradients for `qmatmul`/`qbmm`/`QMatmul`. |
| `test_gemm_dispatch.py` | Binary64 GEMM dispatch, `carrier=torch.float64` widening, mid-storage views, precision-map validation memoization, and invalid enum guards. |
| `test_accumulators.py` | `KAHAN`, `BLOCK`, and `TREE` accumulate algorithms (binary32, binary64, outer formats, SR, odd carrier) against exact step-by-step references. |
| `test_cross_family.py` | Cross-family `SplitMac` (`binaryK_superfp_matmul`, `superfp_binaryK_matmul`) across all algorithms, dtypes, layer factories, and SR. |
| `test_fixedpoint_gemm.py` | Fixed-point split/fused GEMM & conv ops (carrier path vs. integer accumulator, wrap vs. saturate, wide float64 results, CUDA parity) against `fixedpoint_gemm_reference.py`. |
| `test_fixedpoint_exact_route.py` | Fast exact-integer fixed-point GEMM route (`mptorch/quant/factories/_exact.py`) parity and guards. |
| `test_fixedpoint_layers.py` | High-level Python API (`QLinear`, `QConv*d`, `QMatmul`, `Recipe`, `convert`, `simulate`) with `FixedPoint` MACs. |
| `test_cpu_tile_state.py` | CPU GEMM per-output-element tile-state handling across edge shapes and accumulators. |
| `test_gemm_grid_limits.py` | CUDA GEMM launches exceeding hardware `gridDim` limits (large batch / M / N chunking). |
| `test_regblock_extended.py` | CUDA vs. CPU bit-for-bit parity for register-blocked SuperFP, block-format, fixed-point and directed binaryK GEMMs, implicit-GEMM `QConv1d/2d/3d`, and the M == 1 GEMV under `qsum`/`qmean`. |
| `test_regblock_gates.py` | CUDA vs. CPU bit-for-bit parity at shapes past the fast kernels' launch gates (partial tiles, float4 loads, transposed, misaligned, batched broadcast, float16/bfloat16; NaN, infinity and wide-range data), each case checking through `torch.profiler` that the kernel it names ran. |

### Block Formats & Rotations (6)

| File | What It Tests |
| --- | --- |
| `test_block_pack.py` | `block_pack`, `block_unpack`, `block_quantize(_)`, MX/NVFP4/BFP/SuperFP block presets, 2D tiles, Four-Over-Six rules, and `gfloat` MX conformance. |
| `test_block_matmul.py` | `block_matmul` (`custom_matmul_block`) parity with flat GEMM on unpacked blocks, tensor-scale epilogue, KAHAN/BLOCK/TREE, and SR. |
| `test_block_binary64.py` | Binary64 `block_pack`, `block_unpack`, `block_quantize`, and `block_matmul` including wide formats beyond binary32. |
| `test_block_ops.py` | P3109 block operations (`block_project`, `block_map`, `block_exp`, `block_scaled_add`, `convert_to_block_max_abs_finite`, `block_reduce_add`, `block_dot`). |
| `test_freeze_packed.py` | `freeze_packed_` weight-only packed `QLinear` inference, memory savings, serialization, and parity. |
| `test_rotation.py` | `Hadamard` and `hadamard_rotate` orthogonality, padding, inverse, autograd, `GemmFormats.rotation`, and `Recipe` integration. |

### Layers, Pointwise, Activations, Norms & Attention (14)

| File | What It Tests |
| --- | --- |
| `test_qlinear.py` | `QLinear` Tiers 1–3, `binaryK_gemm_formats`, per-pass MACs (`fwd_mac`/`igrad_mac`/`wgrad_mac`), and `output_quant` (including widening, SR, and compile). |
| `test_qconv.py` | Unified `QConv1d`/`QConv2d`/`QConv3d` Tiers 1–3, 3×3 depthwise Winograd & grad-mode dispatch, per-pass conv MACs, and `output_quant` (`batched`, `unbatched`, `channels_last`). |
| `test_qconv_gemm.py` | Direct gathered conv ops (`custom_conv_*`) across 1D/2D/3D geometries, strides, dilations, groups, palettes, accumulators, and zero-inserted strided `igrad`. |
| `test_partial_grad.py` | Layers with subsets of `(input, weight, bias)` requiring gradients (frozen parameters / inputs). |
| `test_recompute.py` | Backward operand recomputation (`recompute_input`/`recompute_weight`), `compact_saved` lossless FP16/BF16 activation storage, version-counter checks, and CUDA memory savings. |
| `test_pointwise.py` | Unfused carrier-rounded pointwise ops (`qadd`, `qsub`, `qmul`, `qdiv`, `qsqrt`) and autograd. |
| `test_pointwise_fused.py` | Fused single-pass pointwise (`*_pointwise`) and PWL table (`*_pwl`) kernels across dtypes, rounding modes, odd carrier, and broadcasting. |
| `test_pwl.py` | `PWLTable` fitting (uniform & minimax), evaluation, `rsqrt` range reduction, `silu_table`/`gelu_table`, and table-backed activations. |
| `test_activations.py` | `qrelu`, `qgelu`, `qsilu`, `qsigmoid`, `qtanh`, `qhardsigmoid`, `qhardswish`, `QEmbedding`, and activation modules/formats. |
| `test_reductions.py` | `qsum`, `qmean`, and `ReductionFormats` across dimensions, `keepdim`, accumulators, odd carrier, SR, and compile. |
| `test_softmax_norm.py` | `qsoftmax`, `qlayernorm`, `qrmsnorm`, `qgroupnorm`, `qbatchnorm`, `SoftmaxFormats`, `NormFormats`, closed-form backward, and `torch.compile`. |
| `test_norm_variants.py` | `NormFormats(deviation=...)` and `NormFormats(inverse=...)` norm computation variants. |
| `test_attention.py` | `qattention`, `QMultiheadAttention`, and `AttentionFormats` against PyTorch attention forward & backward. |
| `test_flash_attention.py` | Tiled online-softmax `FlashFormats` attention (causal, mask, dropout, GQA, backward) against exact reference. |

### High-Level API, Recipes, Instrumentation & Event Counting (10)

| File | What It Tests |
| --- | --- |
| `test_number_formats.py` | Core format vocabulary (`BinaryK`, `SuperFP`, `FixedPoint`, `SplitMac`, `FusedMac`, `Palette`, `Quant`, `Quantizer`), flat-spec equivalence, package exports, `superfp_gemm_formats_fma`, and `BlockQuant` weight packing. |
| `test_ergonomics_guards.py` | Ergonomics guards, helpful error messages, default-`prng_bits` warnings, and auto-conversions. |
| `test_recipe.py` | `GemmFormats`, `Rule`, `Recipe`, preset recipes (FP8, MXFP8, NVFP4, BFP, etc.), and overrides. |
| `test_convert.py` | Model conversion (`convert`, `convert_`, `unconvert_`, `register`, `from_float`) and state-dict compatibility. |
| `test_simulate.py` | Non-destructive `simulate(recipe, model)` context manager parity with `convert`, hooks, and reporting. |
| `test_palette_recipes.py` | Per-neuron/channel/column `Palette` recipes (`set_palette_maps_`, `palette_maps`), `profile` splits, compile stability, and SuperFP 1-entry palette vs. single-format parity. |
| `test_profile.py` | `profile(model, ...)` MAC and element accounting across formats, sites, and `meta` tensors. |
| `test_event_counts.py` | Numeric event classification (`overflow`, `underflow`, `subnormal`, `inexact`, `nan`) in `mptorch.quant.events`. |
| `test_counted_gemm.py` | Counted GEMM and conv twins (`MPTORCH_COUNTING=1`) across algorithms, fixed point, SR, and MPS parity. |
| `test_simulate_events.py` | `simulate(..., events=True)` end-to-end event aggregation by site, pass, and role. |

### `torch.compile`, TorchInductor, Meta Kernels & Dispatch Integrity (7)

| File | What It Tests |
| --- | --- |
| `test_fake_kernels.py` | `Meta` / fake-tensor shape, dtype, and error parity for every registered `torch.ops.mptorch.*` op. |
| `test_devices.py` | Multi-device / device-mismatch guards and output device placement for every op. |
| `test_entry_copies.py` | Structural check that kept C++ GEMM/conv entry-point copies stay synchronized. |
| `test_function_opacity.py` | Custom `autograd.Function` opacity under `TorchFunctionMode` (used by `simulate`). |
| `test_compile_inplace.py` | Functionalization of in-place quantizers under `torch.compile`. |
| `test_compile_instrument.py` | `simulate` and converted models (Llama, GPT-2, ViT) compiling in fullgraph under `torch.compile`. |
| `test_inductor_lowering.py` | Custom TorchInductor lowerings for elementwise quantizers (bit-for-bit parity and horizontal/vertical fusion). |

### Optional Triton CUDA Kernels (6)

| File | What It Tests |
| --- | --- |
| `test_triton_fused_gemm.py` | Fused load-quantize + carrier FP32 GEMM (`FusedMac(None)`): bit-for-bit parity, VRAM savings, `opcheck`, and `torch.compile`. |
| `test_triton_tensorcore.py` | Opt-in FP8 and MXFP8 Tensor Core GEMMs (`tensor_core=True`, `sm_89+`): accuracy, `ScaledQuant` epilogue, `opcheck`, `torch.compile`, and autotune config validation. |
| `test_triton_flash_attention.py` | Triton FlashAttention-2 forward/backward against the tile loop within a tolerance (its row sums are `tl.sum`'s, the loop's `torch.sum`'s), causal, GQA, custom formats, `opcheck`, and `torch.compile`. |
| `test_triton_norm.py` | Single-kernel Triton `qsoftmax`, `qlayernorm`, `qrmsnorm`, and `qgroupnorm`: bit-exact forward (rows with NaN and infinities included), backward within a tolerance (it recomputes the unrounded statistics in its own order), `opcheck`, and `torch.compile`. |
| `test_triton_contraction.py` | The bit-exact Triton modules run again in a child process with Triton's default FP contraction on, which `conftest.py` turns off for the suite. |
| `test_triton_hadamard.py` | Single-kernel Triton Hadamard rotation and fused rotated quantization parity, VRAM savings, `opcheck`, and `torch.compile`. |

### Apple Silicon MPS Backend Parity (2)

| File | What It Tests |
| --- | --- |
| `test_mps.py` | Centralized MPS-vs-CPU word-for-word parity across all Metal kernels: elementwise & in-place quantizers, `ScaledQuant`, GEMMs, accumulators, convs, block pack/unpack/GEMM, odd carrier, pointwise/PWL ops, shared-seed SR, and binary32 subnormal-flush pins. |
| `test_fixedpoint_mps.py` | MPS-vs-CPU parity for fixed-point GEMM and conv kernels (carrier path, integer accumulator, wrap/saturate, SR). |

## Guidelines for Adding New Tests

1. **Factor Cartesian products orthogonally.** Avoid 4–5D `@pytest.mark.parametrize` grids that multiply independent axes (e.g., `formats × rounding_modes × saturations × dtypes × devices`). Cover each axis thoroughly against representative anchors of the other axes, and keep small focused tests for genuine cross-axis interactions (e.g., fast-path vs. integer-path gate boundaries).
2. **Cache slow CPU oracles across devices.** Wrap deterministic `gfloat`, `Fraction`, or `block_reference` reference computations in `@functools.lru_cache` so CPU, CUDA, and MPS runs reuse the reference instead of recomputing it per device.
3. **Bundle independent `torch.compile` / Inductor checks.** Cold TorchInductor compilation takes ~0.5–1 s per graph; group independent ops or formats into a single compiled function when testing lowering parity rather than compiling dozens of tiny single-op graphs.
4. **Centralize MPS-vs-CPU parity.** General tests parametrized over `available_devices` automatically run on MPS. Dedicated MPS-vs-CPU word-parity and Metal subnormal-flush tests belong in `test_mps.py` (or `test_fixedpoint_mps.py` for fixed-point GEMMs), rather than duplicating `test_mps_is_the_cpu` blocks across feature files.
5. **Keep tests warning-free.** Pass explicit `prng_bits > 0` whenever testing stochastic rounding (`RoundMode.SR`, `SR_B`, `SR_C`) unless specifically asserting the zero-`prng_bits` warning with `pytest.warns(...)`.
