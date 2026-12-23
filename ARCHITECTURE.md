# MPTorch architecture

This document explains how MPTorch is built: what happens between a call such as
`QLinear(...)(x)` and the C++, CUDA or Metal kernel that computes it, which PyTorch
mechanisms the library plugs into, and why the pieces are shaped the way they are.

It complements the user documentation under [`docs/source/`](docs/source/index.rst),
which says what the library computes and how to call it. Number formats, rounding
equations and API usage are explained there and only linked from here.

**How to read it.** Part I is an overview for anyone who knows PyTorch as a user.
Part II goes through the PyTorch mechanisms MPTorch relies on, one at a time, each
introduced briefly before it is used. Part III describes the numeric core, and
Part IV how the code is kept correct and how to extend it. Each section ends with
*where to look*, a short list of files.

**Path conventions.** C++ paths are relative to `mptorch/csrc/` (`common/gemm_host.h`),
Python paths are relative to `mptorch/` (`quant/modules/linear.py`), and paths that
start with `tests/`, `docs/` or `dev/` are relative to the repository root.

## Contents

**Part I. Overview**

1. [What MPTorch simulates](#1-what-mptorch-simulates)
2. [The system at a glance](#2-the-system-at-a-glance)
3. [Life of a call](#3-life-of-a-call)
4. [Repository map](#4-repository-map)

**Part II. How MPTorch plugs into PyTorch**

5. [Custom operators and the dispatcher](#5-custom-operators-and-the-dispatcher)
6. [Autograd](#6-autograd)
7. [Compilation, export, and fake tensors](#7-compilation-export-and-fake-tensors)
8. [Function modes and instrumentation](#8-function-modes-and-instrumentation)
9. [Randomness](#9-randomness)
10. [Module state](#10-module-state)

**Part III. The numeric core**

11. [From a format value to kernel constants](#11-from-a-format-value-to-kernel-constants)
12. [One spelling of each cast and three compilers](#12-one-spelling-of-each-cast-and-three-compilers)
13. [The GEMM core](#13-the-gemm-core)
14. [Elementwise kernels and block formats](#14-elementwise-kernels-and-block-formats)
15. [The backends](#15-the-backends)
16. [The build](#16-the-build)

**Part IV. Keeping it correct and extending it**

17. [How correctness is held](#17-how-correctness-is-held)
18. [Design principles](#18-design-principles)
19. [Adding an operator](#19-adding-an-operator)
20. [Glossary](#20-glossary)

---

# Part I. Overview

## 1. What MPTorch simulates

MPTorch simulates arithmetic in number formats that the machine does not have:
8-bit floating point, fixed point of any width, block-scaled formats such as the
OCP Microscaling formats, and so on. It does this for training as well as for
inference, on CPUs, NVIDIA GPUs and Apple GPUs.

The simulation model has three parts, and the whole architecture follows from them.

- **Tensors stay ordinary PyTorch tensors.** A simulated value is stored in a
  `float32`, `float64`, `float16` or `bfloat16` tensor. There is no new tensor type
  and no new dtype, so every PyTorch facility that works on tensors keeps working.
- **Arithmetic runs in a carrier.** An operation is computed in an IEEE 754 format
  wide enough to hold the simulated format's values: binary32, or binary64 for
  `float64` tensors and for calls that ask for it. This format is called the
  *carrier*.
- **A cast rounds the carrier's result into the format.** A *cast* takes a carrier
  value and returns the nearest value of the target format under a rounding mode
  (or a randomly chosen neighbour, under stochastic rounding), again as a carrier
  value. Everything the library simulates is some arrangement of carrier operations
  and casts.

Rounding is applied at two levels:

- **Tensor level.** A *quantizer* casts every element of a tensor: a layer's
  weights, its input, a gradient.
- **Inside an operation.** A matrix product is a long chain of multiply-add steps,
  and hardware that computes in a narrow format rounds at every step. MPTorch's
  kernels do the same: each product and each partial sum is cast before the next
  step. This is why MPTorch has kernels of its own rather than calling a BLAS and
  rounding the result.

The semantics (what a format is, what each rounding mode returns, what the carrier
can and cannot represent) are in [`docs/source/concepts.rst`](docs/source/concepts.rst),
sections "The simulation model", "Rounding modes" and "Carriers".

## 2. The system at a glance

MPTorch is a Python package over one C++ extension module. The Python side
describes formats and wires them into layers and autograd; the C++ side registers
operators with PyTorch and computes them.

```mermaid
flowchart TB
  user["User code (model / training loop)"]
  subgraph py["Python package: mptorch"]
    direction TB
    number["mptorch.number<br/>formats, modes, rules"]
    subgraph quant["mptorch.quant"]
      direction TB
      inst["instrument/<br/>Recipe, convert, simulate, profile"]
      fac["factories/"]
      mod["modules/"]
      fun["functional/"]
      ops["ops/ (typed wrappers)"]
      inst --> fac & mod & fun
      fac --> mod & ops
      mod <--> fun
      mod & fun --> ops
    end
    number --> quant
  end
  disp["PyTorch dispatcher<br/>torch.ops.mptorch.*"]
  subgraph ext["C++ extension: mptorch._C"]
    direction TB
    reg["Schemas & Autograd guards"]
    cpu["CPU"]
    cuda["CUDA"]
    mps["MPS (Metal)"]
    meta["Meta"]
    common["common/ headers<br/>casts, policies, drivers"]
    reg --> cpu & cuda & mps & meta
    cpu & cuda & mps & meta --> common
  end
  user --> inst & mod & fun
  ops --> disp --> reg
```

*Fig. 1. The layers of the system. An arrow reads "uses". User code enters at
three levels: whole-model tools, layers, or functions. Every path ends in an
operator call that goes through PyTorch's dispatcher into the extension.*

| Layer | What it owns |
|---|---|
| `mptorch.number` | The format classes (`BinaryK`, `OCPFloat`, `SuperFP`, `FixedPoint`, `BlockFormat`), the mode enums (`RoundMode`, `SaturationMode`, `Domain`, `SubnormalsMode`, `AccumulateAlgorithm`, `Overflow`, `ScaleRounding`), and the rules for what a carrier can simulate and what a storage dtype can hold. No tensors, no kernels. |
| `mptorch.quant.ops` | One plain Python function per kernel operator, with every schema argument spelled out. No autograd. It also resolves a format into the exact argument list an operator takes (a *spec*). |
| `mptorch.quant.functional` | Differentiable functions over the operators, in the role of `torch.nn.functional`: products, pointwise arithmetic, activations, reductions, norms, PWL tables, rotations, attention. |
| `mptorch.quant.modules` | The layers (`QLinear`, `QConv1d/2d/3d`, `QMatmul`, `QLayerNorm`, `QMultiheadAttention`, ...), their `torch.autograd.Function`s, and the *format containers* (`QAffineFormats`, `QMatmulFormats`) that hold a layer's quantizers and arithmetic. |
| `mptorch.quant.factories` | Functions that fill a format container: given formats, they return the hooks a layer calls for its forward product and its two gradient products. |
| `mptorch.quant.instrument` | Whole-model tools: a `Recipe` assigns formats by kind of operation and module name; `convert` switches a model's layers in place, `simulate` returns a `Simulation` context manager that intercepts calls without modifying the model (with optional `events=True` numeric event counting), and `profile` counts its arithmetic. |
| `mptorch/csrc/` | The extension: operator schemas, one kernel per operator and backend, and the shared headers that hold the numerics. |

`mptorch.quant.ops` is the strict bottom layer (it imports nothing from the other
subpackages). Above it, `functional/` and `modules/` cooperate directly: high-level
functional ops such as `qmatmul` and `qattention` reuse `CustomArithLinear`,
`CustomArithMatmul`, and `QMatmulFormats` from `modules/` (and `matmul_formats` from
`factories/`), while drop-in modules such as `QLayerNorm`, `QGELU`, and
`QMultiheadAttention` wrap the functions in `functional/`. A file is named after
its operation and the directory names the tier: `quant/functional/norm.py` holds
the rounded normalization functions and `quant/modules/norm.py` the layers over
them.

**Where to look:** `__init__.py`, `quant/__init__.py` (the public namespace),
`number/__init__.py`.

## 3. Life of a call

The clearest way into the architecture is to follow one call down. Take a linear
layer whose three matrix products (the forward pass and the two gradients) run in
an 8-bit format, with quantized operands. This is the first half of
`docs/snippets/layers_gemm_formats.py`:

```python
from mptorch import BinaryK
from mptorch.quant import QLinear, Quant, binaryK_gemm_formats

formats = binaryK_gemm_formats(mul_K=8, mul_P=4, accumulate_quant=False)
formats.input_quant = Quant(BinaryK(8, 4))
formats.weight_quant = Quant(BinaryK(8, 4))

layer = QLinear(256, 64, formats=formats)
out = layer(x)          # forward
out.sum().backward()    # backward
```

**Before any call: the formats are resolved once.** `binaryK_gemm_formats`
(`quant/factories/linear.py`) turns its arguments into a `_GemmSpec`
(`quant/ops/_spec.py`): the operator to call
(`torch.ops.mptorch.custom_matmul_binaryK`) and the tuple of arguments that follow
the operands, with every default worked out and every format check made. It then
builds a `QAffineFormats` whose three hooks close over that spec. Nothing about the
format is recomputed per call.

**The forward call** then goes through the following hops.

```mermaid
sequenceDiagram
  participant L as QLinear /<br/>Autograd Fn
  participant H as Hook &<br/>_run_gemm
  participant D as PyTorch<br/>Dispatcher
  participant C as C++ Driver<br/>& Kernel

  L->>L: quantize x, W, b (grad off)
  L->>H: fwd_math(q_x, q_W, q_b)
  H->>H: flatten rows, dtype checks
  H->>D: spec.op(a, b, trans, *args)
  D->>D: Autograd key -> pass through
  D->>C: CPU / CUDA / MPS entry
  C->>C: checks, alloc, seed, K-loop
  C-->>H: result tensor
  H-->>L: unflatten, add bias
```

*Fig. 2. A `QLinear` forward from the module to the kernel and back. Everything
above the dispatcher is Python, everything below it C++. The numbered list that
follows walks the same path.*

1. **The module** (`QLinear.forward`, `quant/modules/linear.py`) is one line: it
   calls `CustomArithLinear.apply(input, weight, bias, formats)`.
2. **The autograd Function** (`CustomArithLinear.forward`) quantizes the three
   operands with the container's `input_quant`, `weight_quant` and `bias_quant`,
   then calls the container's `fwd_math` hook (or `F.linear` if none is set). It
   saves what backward will need. Section 6 explains this layer.
3. **The hook** (`_linear_forward`, `quant/factories/_hooks.py`) owns the Linear
   layer's call contract: it flattens the input's leading dimensions into one row
   dimension, asks for `x @ W^T` by passing a transpose flag rather than
   transposing, restores the leading dimensions and adds the bias.
4. **The runner** (`_run_gemm`, `quant/ops/_spec.py`) does the per-call part of the
   format checks, the part that depends on the operands' dtype, and calls the
   operator: `spec.op(a, b, trans_a, trans_b, *spec.args)`.
5. **The dispatcher** receives the call. Its Autograd-level kernel lets the call
   through, because inside a Function's forward no gradient is expected of it, and
   the call reaches the kernel registered for the operands' device (section 5).
6. **The backend entry** (`binaryK_matmul_cpu` in `cpu/custom_matmul_entry.cpp`, or
   its CUDA and MPS copies) packs the flat schema arguments into a plain struct, an
   *Args* (`BinaryKSplitArgs`, `common/gemm_args.h`), and names its backend.
7. **The driver** (`run_custom_matmul`, `common/gemm_host.h`) is shared by every
   backend. It checks the inputs, derives the output shape, allocates the result,
   tags the operands' dtype, draws random state if the rounding is stochastic, and
   calls the backend's `launch`.
8. **The launch** picks the carrier (binary32 or binary64) and the rounding mode,
   both as template arguments, builds the *policy* objects from the Args, and runs
   the kernel.
9. **The kernel** (`matmul_cpu_kernel_impl` in `cpu/custom_matmul_kernel.h`,
   `custom_matmul_kernel` in `cuda/custom_matmul_kernel.cuh`) computes each output
   element as K multiply-accumulate steps. A step is the policy's
   (`SplitMac::step` in `common/gemm_policy.h`): multiply in the carrier, cast the
   product, add in the carrier, cast the sum.
10. **The cast** (`cast_binaryK_nearest_even` and its siblings in
    `common/cast_binaryK.h`) is the innermost function. The same source is compiled
    for the CPU, for CUDA and for Metal.

**The backward call** enters at `CustomArithLinear.backward`. It quantizes the
incoming gradient once per path (`igrad_quant`, `wgrad_quant`, `bgrad_quant`) and
calls `bwd_igrad_math` and `bwd_wgrad_math`, which are two more products through
the same hops 4 to 10, with other transpose flags. A simulated layer therefore
runs three kernel products per training step, each in the arithmetic its formats
name.

Other entry points shorten or lengthen this path but do not change its shape. A
flat function such as `binaryK_matmul` starts at hop 4 and has no gradient. A
convolution replaces the hook and the driver with their convolution twins and
reuses the kernel. `simulate` (section 8) enters at hop 2 from an intercepted
`F.linear`.

## 4. Repository map

| Path | Contents |
|---|---|
| `mptorch/number/` | Formats, modes, carrier and storage rules. One module per format family. |
| `mptorch/quant/` | `mac.py` (the value vocabulary: `Quant`, `SplitMac`, `FusedMac`, `Palette`, `BlockQuant`, `BlockMac`), `scaled.py`, `events.py`, `presets.py`, `_triton/` (optional CUDA Triton kernels), and the tiers `ops/` (including lazy TorchInductor lowerings in `ops/_inductor.py` and zero-Triton host parameter builders in `ops/_params.py`), `functional/`, `modules/`, `factories/`, `instrument/`. |
| `mptorch/csrc/quant_ops.cpp`, `quant_ops.h` | Every operator's schema, and the declarations of its kernels. |
| `mptorch/csrc/autograd_ops.cpp` | The kernels registered at the autograd level (section 5). |
| `mptorch/csrc/common/` | Header-only numerics shared by every backend: casts, policies, Args structs, the host-side drivers. |
| `mptorch/csrc/cpu/`, `cuda/`, `mps/`, `meta/` | One directory per backend: entry points, kernels, registrations. `cpu/inst/` and `cuda/inst/` hold the kernels' explicit instantiations. |
| `tests/` | The pytest suite and its shared helpers, cataloged in `tests/README.md`. |
| `docs/` | The Sphinx site (`docs/source/`), its recorded snippets (`docs/snippets/`), and tutorial notebooks (`docs/tutorial/`). |
| `dev/benchmarks/` | Tools that check and measure the shipped code outside pytest: exhaustive sweeps, build-to-build gates, timings. Its `README.md` is the index. |
| `examples/` | Scripts that apply recipes to pretrained models (GPT-2 perplexity, vision models). |
| `setup.py`, `pyproject.toml`, `uv.lock` | The build and the environment (section 16). |

---

# Part II. How MPTorch plugs into PyTorch

MPTorch does not fork or patch PyTorch. It uses six extension points, each for one
job:

| PyTorch mechanism | What MPTorch uses it for | Section |
|---|---|---|
| Custom operators and the dispatcher | Exposing each kernel as `torch.ops.mptorch.<op>`, per device | 5 |
| `torch.autograd.Function` | Gradients computed in simulated arithmetic | 6 |
| Meta kernels, schema annotations and tags | `torch.compile`, `torch.export`, `FakeTensorMode` | 7 |
| `TorchFunctionMode` | `simulate` and `profile` | 8 |
| Generators and Philox | Reproducible stochastic rounding | 9 |
| `nn.Module` state | Format containers, palette maps, packed weights | 10 |

## 5. Custom operators and the dispatcher

**The PyTorch concept.** Every tensor operation in PyTorch is an *operator* with a
*schema* (its name, argument types and return types). A call does not go straight
to an implementation. It goes to the *dispatcher*, which looks at the tensors
involved and at thread-local state, and walks down a prioritized list of *dispatch
keys*. Some keys stand for cross-cutting behaviour (autograd, tracking of in-place
writes, Python-level modes), and the last ones stand for backends (CPU, CUDA, MPS,
Meta). An extension can declare new operators and register a kernel for any key.

**What MPTorch registers.** The extension declares its operators in one
`TORCH_LIBRARY(mptorch, m)` block (`quant_ops.cpp`), and per-key registration
files bind kernels for them:

| Dispatch key | File | What is registered |
|---|---|---|
| `Autograd` | `autograd_ops.cpp` | One boxed kernel for all operators, which refuses a call that would silently drop a gradient |
| `ADInplaceOrView` | `autograd_ops.cpp` | One boxed kernel for the in-place operators, which bumps version counters |
| `CPU` | `cpu/cpu_ops.cpp` | The CPU kernel of every operator |
| `CUDA` | `cuda/cuda_ops_{conv,gemm,quant}.cpp` | The CUDA kernel of every operator, each wrapped in a device guard |
| `MPS` | `mps/mps_ops.cpp` | The Metal kernel of every operator (two exceptions, section 15) |
| `Meta` | `meta/meta_ops.cpp` | A kernel that checks arguments and allocates the result without computing it (section 7) |

Loading is implicit: `mptorch/__init__.py` imports the extension module
`mptorch._C`, whose static initializers run the registrations. The module itself is
empty. Python reaches the operators only as `torch.ops.mptorch.<op>`.

```mermaid
flowchart TD
  pycall["torch.ops.mptorch.op(...)"]
  schema["Schema check"]
  ag{"Autograd:<br/>grad needed?"}
  refuse["RuntimeError<br/>(names diff. API)"]
  inpl{"In-place op?"}
  bump["Bump version<br/>counters"]
  pykey{"Python mode?<br/>(e.g. FakeTensor)"}
  fake["Mode handles on<br/>meta tensors"]
  backend{"Backend key"}
  cpu["CPU"]
  cuda["CUDA<br/>(device guard)"]
  mps["MPS"]
  meta["Meta<br/>(shapes only)"]

  pycall --> schema --> ag
  ag -- yes --> refuse
  ag -- no --> inpl
  inpl -- yes --> bump --> pykey
  inpl -- no --> pykey
  pykey -- yes --> fake --> meta
  pykey -- no --> backend
  backend --> cpu & cuda & mps & meta
```

*Fig. 3. One operator call descending the dispatch keys, with what MPTorch
registered at each.*

**Schemas carry integers, not strings.** A schema's mode arguments are `int`s that
hold the values of the enums in `common/modes.h`, which `number/modes.py` mirrors
one to one. A format arrives as its integer parameters. For example:

```
binaryK_quant(Tensor a, int K, int P, int bias, int prng_bits, bool is_signed,
              int round_mode, int saturation_mode, int subnormals_mode) -> Tensor
```

The Python wrappers in `quant/ops/` take the enums and the format classes and pass
`.value` and the fields. A direct `torch.ops` call bypasses those wrappers, so the
C++ side re-checks what Python checks (section 11).

**Variants are operators of their own, not optional arguments.** A matrix product
under a compensated summation takes nine more arguments than the plain one.
Appending them to the plain operator's schema with defaults was measured to slow
every plain call by 1.0 to 1.4 µs in the dispatcher, a tenth of a small call, so
the summation variants are separate operators (`*_accumulated`) and the plain
schemas stayed as they were. The same reasoning produced the other suffixes; section
13 shows how an operator's name is assembled.

**Boxed vs. unboxed kernels.** PyTorch's dispatcher supports two calling
conventions. Regular backend registrations (`TORCH_FN(fn)`) are *unboxed*: the
dispatcher unpacks arguments into the exact typed C++ parameters of `fn`. A
*boxed* kernel (`torch::CppFunction::makeFromBoxedFunction<&fn>()`) instead
receives the operator handle and a generic `torch::jit::Stack` of `IValue`s.
Because a boxed kernel is schema-agnostic, MPTorch needs only a single C++
function for `Autograd` (`raise_on_grad`), a single function for `ADInplaceOrView`
(`bump_written_arguments`), and a single `mps_via_cpu` fallback for
`narrow_float64`, rather than writing a typed wrapper for every operator.

**The Autograd kernel exists to prevent a silent failure.** The operators have no
derivative formulas (section 6 explains where gradients come from). Left alone,
PyTorch would let a call on a tensor that requires grad fall through to the
backend, and the result would carry no gradient: a model that silently does not
train. The boxed kernel `raise_on_grad` raises in exactly that situation, when grad
mode is on *and* an operand requires grad, with a message naming the function that
does carry a gradient (`qmatmul`, a `QConv` layer, `Quantizer`, ...). Otherwise it
redispatches below the autograd keys. Inside a `torch.autograd.Function`'s forward,
grad mode is off, which is why the layers call straight through.

**Operators that write their argument.** The in-place quantizers
(`binaryK_quant_`, `ocp_quant_`, `superfp_quant_`, `fixedpoint_quant_`,
`block_quant_`) follow three rules:

- The schema marks the argument `Tensor(a!)` and **returns nothing**, where
  PyTorch's own in-place operators return their argument. A custom operator that
  returned its argument was treated by the compiler backend as owning a fresh
  buffer, and compiled code returned overwritten values. The Python wrapper returns
  the argument instead.
- The kernels write through raw pointers, which PyTorch cannot see, so the
  `ADInplaceOrView` kernel `bump_written_arguments` increments the version counter
  of each written argument. Autograd uses that counter to detect that a tensor
  saved for backward was modified.
- An in-place operator shares its kernel with the out-of-place one (the same
  `*_quantize_into(a, o, ...)` body with `o = a`), and must itself make the checks
  that the out-of-place operator settles by copying: contiguity and, on CUDA,
  alignment.

**The CUDA device guard.** PyTorch's own operators are generated with a guard that
makes the operands' device current. A custom operator gets none, and MPTorch's
CUDA entry points take the *current* device's stream and random generator. Without
a guard, an operation on `cuda:1` tensors would launch on `cuda:0`. So every CUDA
registration goes through the macro `MPT_CUDA_IMPL`, which wraps the entry point in
`OnOperandDevice` (`cuda/device_guard.h`): it finds the first CUDA tensor among the
arguments, makes its device current for the call, and restores the caller's
afterwards. Registering a new operator the way the others are registered is enough
to guard it.

**Where to look:** `quant_ops.cpp` (schemas, with a long comment on the choices
above), `autograd_ops.cpp`, `cpu/cpu_ops.cpp`, `cuda/cuda_ops_{conv,gemm,quant}.cpp`,
`cuda/device_guard.h`, `mps/mps_ops.cpp`, `meta/meta_ops.cpp`. Tests:
`tests/test_devices.py`, `tests/test_quantize_inplace.py`,
`tests/test_gemm_dispatch.py`, `tests/test_quantize_dispatch.py`.

## 6. Autograd

**The PyTorch concept.** Autograd records, for every operation on tensors that
require grad, a node that knows how to compute the operation's gradient. For
built-in operators the gradient formula is part of PyTorch. For anything else, a
`torch.autograd.Function` subclass supplies a `forward` and a `backward`; PyTorch
runs `forward` with gradient recording switched off and later calls `backward`
with the gradient of the output.

**Why MPTorch's gradients are Functions in Python.** A derivative formula attached
to an operator would compute the gradient in ordinary floating point. But the
gradient of a simulated layer is itself simulated arithmetic: the input gradient
and the weight gradient of a linear layer are two more matrix products, and
hardware that computes the forward pass in 8 bits computes those in some narrow
format too, possibly a different one. So the backward pass must be able to call the
same kernels with its own formats, and to quantize the gradients on the way. A
Function whose `backward` is ordinary Python calling the operators does exactly
that, and the operators themselves stay non-differentiable.

The layer-carrying Functions are
`CustomArithLinear` (`quant/modules/linear.py`), `CustomArithConvNd`
(`quant/modules/conv.py`) and `CustomArithMatmul` (`quant/modules/matmul.py`);
other `torch.autograd.Function` subclasses cover the straight-through estimator,
pointwise arithmetic, activations, embeddings, reductions, norms, tables,
rotations and attention.

**Composing high-level ops in Python.** Higher-level operations—softmax,
layer/RMS/group/batch normalization, Walsh-Hadamard rotations, and attention
(including tiled FlashAttention-2 in `quant/functional/_flash.py`)—do not have
monolithic C++ kernels. Instead, they compose MPTorch's differentiable `qmm`,
pointwise (`qadd`, `qmul`, `qdiv`, `qexp`, `qrsqrt`), and PWL primitives in
Python. This keeps the C++ surface compact while giving every composite operation
full autograd, `torch.compile`, and CPU/CUDA/MPS parity automatically.

```mermaid
flowchart TB
  subgraph fwd["Forward pass"]
    direction LR
    x["input"] --> iq["input_quant"]
    w["weight"] --> wq["weight_quant"]
    b["bias"] --> bq["bias_quant"]
    iq & wq & bq --> g1["fwd_math<br/>x @ W^T + b"] --> y["output"]
  end
  subgraph bwd["Backward pass"]
    direction LR
    gy["grad_output"] --> igq["igrad_quant"] --> g2["bwd_igrad_math<br/>g @ W"] --> gx["grad_input"]
    gy --> wgq["wgrad_quant"] --> g3["bwd_wgrad_math<br/>g^T @ x"] --> gw["grad_weight"]
    gy --> bgq["bgrad_quant"] --> s["bias sum"] --> gb["grad_bias"]
  end
  wq -. "saved / compact / recomputed" .-> g2
  iq -. "saved / compact / recomputed" .-> g3
```

*Fig. 4. The data flow of `CustomArithLinear`. Every box in the middle column is a
slot of the layer's format container; an empty slot means plain PyTorch.*

**The format container.** `QAffineFormats` (`quant/modules/format.py`) is an
`nn.Module` with nine optional slots (and three flags for the next paragraph's
choices): six quantizers (`weight_quant`,
`input_quant`, `bias_quant`, `wgrad_quant`, `igrad_quant`, `bgrad_quant`) and three
*math hooks* (`fwd_math`, `bwd_igrad_math`, `bwd_wgrad_math`). A slot left `None`
is plain PyTorch, so simulation is opt-in per tensor and per product: with every
slot empty a `QLinear` is an `nn.Linear`. The quantizer slots control tensor-level
rounding, and the math hooks replace each product by a kernel with in-product
rounding. The factories of section 2 fill the hooks; quantizers are set directly.

**Saving, compacting, or recomputing.** The backward pass needs the *quantized*
operands: the input gradient multiplies by the quantized weight, the weight
gradient by the quantized input. Keeping both quantized copies alive until backward
doubles a layer's memory. `quant/modules/_saved.py` decides, per operand, among
saving the quantized copy, narrowing that copy losslessly to 16 bits, and saving
the raw operand to quantize it again in backward. It recomputes only when that is
safe (the quantizer is one the library knows to be stateless) and worthwhile (the
raw operand stays alive anyway, as a weight does). Under stochastic rounding,
recomputing must reproduce the same random draws, so the generator state is
captured at forward time and the quantizer is replayed under it in backward. When
a `float32` quantized copy is kept instead of recomputed and `compact_saved` is
enabled (the default), `_compact_dtype` checks `_QuantSpec.result_stored[0]` to
see whether the format's entire value set fits losslessly in `float16` or
`bfloat16`; if so, it saves the 16-bit tensor and widens it back in backward,
halving saved activation memory (such as `QLinear` inputs) with bit-identical
gradients (except NaN payloads, which 16-bit casts canonicalize). An operand
that no requested gradient reads is not saved at all.

**The straight-through estimator.** A quantizer used as a module
(`Quantizer`, `quant/modules/quantizer.py`) rounds in the forward pass and, in
backward, passes the gradient through its own backward quantizer, as if the
rounding were the identity. That is the Function `_StraightThrough`.

**Opacity.** Every Function runs its whole `forward` inside
`torch._C.DisableTorchFunction()` and its whole `backward` inside
`_opaque_backward()` (`quant/_opaque.py`). The effect is that a
`TorchFunctionMode` (section 8) sees the layer's call but none of the torch calls
made inside it, which it would otherwise intercept a second time. A side effect is
that `torch.set_default_device`, which is implemented as such a mode, is hidden
from code inside a Function, so every tensor created there names its device.

**Two smaller points** that the code is careful about:

- Both gradient quantizations run before either gradient product, in a fixed order,
  so a stochastic quantizer draws from the generator in the same order whichever
  gradients were requested.
- A hook never returns a view of its result, because autograd refuses an in-place
  operation (an `nn.ReLU(inplace=True)` after the layer) on a view returned by a
  Function.

**Where to look:** `quant/modules/linear.py` (the most heavily commented Function),
`quant/modules/_saved.py`, `quant/modules/format.py`, `quant/factories/_hooks.py`
(the hooks' contract), `quant/_opaque.py`. Tests: `tests/test_qlinear.py`,
`tests/test_recompute.py`, `tests/test_partial_grad.py`,
`tests/test_function_opacity.py`. User documentation:
[`docs/source/layers.rst`](docs/source/layers.rst), "What a layer keeps for
backward".

## 7. Compilation, export, and fake tensors

**The PyTorch concepts.** `torch.compile` turns a Python function into optimized
code in three stages:

- **Dynamo** traces the Python bytecode into a graph of tensor operations. It
  records *guards*, conditions on the Python state it read, and retraces when a
  guard fails. Python it cannot trace causes a *graph break*.
- **AOTAutograd** runs that graph ahead of time on *fake tensors*, tensors with a
  shape, dtype and device but no data, to trace the forward and the backward pass
  together. It also *functionalizes* the graph, rewriting in-place operations into
  out-of-place ones.
- **Inductor** generates code for the resulting graph.

`torch.export` traces a model into a portable graph with the same fake-tensor
machinery. A fake tensor
cannot run a real kernel, so each operator needs a *Meta kernel*: an implementation
that, given shapes, returns the shape of the result. Under compilation shapes may
also be *symbolic* (`SymInt`: "the batch size, whatever it is").

**What that asks of an extension, and where MPTorch answers.**

```mermaid
flowchart TD
  src["Model with Q-layers<br/>or sim.wrap()"]
  dynamo["Dynamo<br/>trace & guards"]
  aot["AOTAutograd<br/>fake-tensor fwd + bwd"]
  inductor["Inductor<br/>codegen + quant lowerings"]
  run["Run time<br/>eager & Triton kernels"]

  src --> dynamo --> aot --> inductor --> run

  d1(["Traceable Python,<br/>trace-time warnings"]) -.-> dynamo
  a1(["Meta kernels +<br/>SymInt shapes & tags"]) -.-> aot
  i1(["Void in-place ops +<br/>quantizer lowerings"]) -.-> inductor
  r1(["CPU, CUDA, MPS &<br/>optional Triton kernels"]) -.-> run
```

*Fig. 5. The compile pipeline. Rectangles are PyTorch's stages; each rounded box
is what MPTorch provides to the stage it points at.*

**TorchInductor quantizer lowerings and Triton custom ops.** On CUDA when
`triton` is installed, `quant/ops/_inductor.py` lazily installs a one-shot
import hook that registers custom TorchInductor lowerings for deterministic
`binary32` elementwise quantizers (`binaryK_quant[_]`, `ocp_quant[_]`,
`superfp_quant[_]`, and `fixedpoint_quant[_]`), fusing them directly into
adjacent Triton pointwise kernels via non-contracting PTX rounding instructions
(disable with `MPTORCH_INDUCTOR_LOWERING=0` or `MPTORCH_TRITON=0`). Optional
CUDA Triton kernels (`quant/_triton/`: FlashAttention-2/3, softmax/norms,
Hadamard FWHT, fused load-quantize GEMMs, and opt-in FP8/MXFP8 Tensor Core
GEMMs) register via `torch.library.triton_op` so `torch.compile(fullgraph=True)`
captures them cleanly without graph breaks.

**Meta kernels.** Every operator has one (`meta/`). A Meta kernel is the CPU
entry point's body with the driver swapped for a twin from `common/meta_host.h`.
The twin makes the CPU operator's checks, in the same order and with the same
messages, and allocates what the CPU operator allocates, but touches no data, draws
no random number and launches nothing. Because sizes may be symbolic, the twins use
`SymInt` versions of the shape arithmetic (`sym_matmul_output_shape`, `sym_empty`
over `at::empty_symint`). A size check added to a driver needs its twin there. One
detail matters to PyTorch's machinery: a Meta kernel's refusal must be a
`RuntimeError`, never the `NotImplementedError` that PyTorch's dtype-dispatch macro
raises, because `FakeTensorMode` reads the latter as "this operator has no Meta
kernel".

Each GEMM-shaped entry point therefore exists in four hand-kept copies (CPU, CUDA,
MPS, Meta). `tests/test_entry_copies.py` holds them equal token for token and lists
each deliberate difference with its reason.

**Tags.** Every schema carries `pt2_compliant_tag`, the operator's declaration that
it passes PyTorch's compliance checks, and the test suite runs
`torch.library.opcheck` on every operator to hold it to that. Every operator that
takes a rounding mode also carries `nondeterministic_seeded`: without it, the
compiler's common-subexpression elimination merged two identical stochastic calls
into one draw.

**Constraints from the tracer, and where each is handled.** Most of these were
found as a wrong result or a recompilation, and each has a comment at the code
that handles it.

| Constraint | Where it is handled |
|---|---|
| Dynamo cannot read a class attribute of an autograd Function inside its forward | The layers' recompute defaults are module constants (`_LINEAR_RECOMPUTE_DEFAULT` in `quant/modules/linear.py`, and its twins) |
| Tracing a backward that runs inside `DisableTorchFunction` left modes disabled for the rest of the trace | `_opaque_backward` is a null context when `torch.compiler.is_compiling()` (`quant/_opaque.py`) |
| Dynamo cannot trace reading and setting generator state | Under compile, a stochastic operand keeps its quantized copy instead of being replayed (`quant/modules/_saved.py`) |
| Dynamo cannot trace `warnings.warn` with the caller's frame | Format warnings are issued once, at trace time, through a function marked constant for Dynamo (`_warn_per_call`, `number/base.py`) |
| Dynamo guards on what it reads, and a failed guard recompiles | `Simulation` resolves every route at construction and keeps its per-module counters on a stack that is empty between calls (`quant/instrument/simulation.py`) |
| Containers built during a trace gave wrong gradients | `Simulation` refuses to be created or entered inside compiled code; `sim.wrap()` returns the module to compile |
| Functionalization gave an `out=` tensor another tensor's strides | `ScaledQuant` uses a copy and an in-place operation under compile (`quant/scaled.py`) |
| The compiler reused the memory behind a custom operator's returned alias | In-place operators return nothing (section 5); `tests/test_compile_inplace.py` |
| Common-subexpression elimination merged two stochastic calls | The `nondeterministic_seeded` tag; `tests/test_fake_kernels.py` |
| Fake tensors and symbolic shapes | The Meta kernels and `common/meta_host.h` |

**What a user gets.** The layers and the flat operators compile with
`fullgraph=True`, the operators' results under compilation are those of eager mode
bit for bit, and shapes stay dynamic. The exceptions and the practical notes
(two extents that specialize to their traced values, exported programs being
inference-only, the order of independent random draws under Inductor) are in
[`docs/source/kernels/calling.rst`](docs/source/kernels/calling.rst),
"torch.compile and torch.export".

**Where to look:** `meta/meta_ops.cpp`, `meta/custom_matmul_entry.cpp` (a
representative Meta kernel), `common/meta_host.h`, `quant/ops/_inductor.py`,
`quant/_triton/`. Tests: `tests/test_fake_kernels.py` (records every operator's
calls from a public-API workload, runs `opcheck` on each, compares each Meta
result's layout and refusal message with the CPU's, and covers export and
compile), `tests/test_compile_inplace.py`, `tests/test_compile_instrument.py`,
`tests/test_inductor_lowering.py`.

## 8. Function modes and instrumentation

**The PyTorch concept.** A `TorchFunctionMode` is a context manager that intercepts
calls to PyTorch's public functions (`F.linear`, `torch.matmul`, `a @ b`, ...)
before they run. Its `__torch_function__` receives the function and its arguments
and returns whatever it likes. It works at the level of the Python API, above the
dispatcher.

The `instrument` tier offers three ways to apply a *recipe* (formats assigned by
kind of operation and by module name) to an existing model. Two change the model's
classes and one intercepts its calls.

**`convert` switches classes in place.** `convert_` (`quant/instrument/conversion.py`)
walks the model, and for each module of a registered class (`nn.Linear`,
`nn.Conv2d`, ...) builds the format container the recipe asks for, attaches it as
a `formats` submodule, and assigns `module.__class__` to the quantized subclass
(`QLinear`). Nothing is copied or re-created, so parameters keep their identity and
`state_dict` keys are unchanged; an optimizer that already holds the parameters
keeps working. `unconvert_` switches back. `register` adds a class to the table.

**`simulate` intercepts calls via a `Simulation` context manager.** Much model
code does not go through modules: an attention block calls `torch.matmul` or
`F.scaled_dot_product_attention` directly, and a custom layer calls
`F.linear(x, self.weight)`. `convert` cannot reach those. The factory function
`simulate(recipe, model)` (`quant/instrument/simulation.py`) returns a
`Simulation` context manager that owns a `TorchFunctionMode` and routes
intercepted calls into the same autograd Functions a converted layer runs.

**Why `TorchFunctionMode` rather than `TorchDispatchMode`?** PyTorch offers two
interception levels: `TorchFunctionMode` sits at the Python API *above* autograd,
while `TorchDispatchMode` (used by `FakeTensorMode` in section 7) sits inside the
dispatcher *below* autograd. By the time a call reaches `TorchDispatchMode`,
high-level calls like `F.linear`, `F.layer_norm`, and
`F.scaled_dot_product_attention` have already been decomposed into low-level ATen
kernels (`aten::addmm`, `aten::mm`) and autograd has already recorded PyTorch's
float backward pass. Intercepting above autograd with `TorchFunctionMode` preserves
op semantics and lets `Simulation` substitute MPTorch's `torch.autograd.Function`s
so the backward pass runs in simulated arithmetic too.

**Forward hooks for scope tracking and whole-module overrides.** While active,
`Simulation` installs lightweight PyTorch hooks on every submodule of `model`:

- `register_forward_pre_hook` pushes the entering module's name onto an active
  scope stack, and `register_forward_hook(..., always_call=True)` pops it on exit
  even if an exception is raised (so the stack is never left corrupted).
- For custom modules registered with `register(cls, kind=..., forward=...)` (such
  as a Hugging Face `LlamaRMSNorm`), `Simulation` installs a
  `register_forward_hook(..., with_kwargs=True)` that replaces the module's output
  with the registered forward pass while passing internal calls through untouched.

**Opt-in handlers for non-GEMM kinds.** `Simulation` separates always-on GEMM
kinds (`linear`, `conv`, `matmul`) from opt-in kinds (`activation`,
`elementwise`, `embedding`, `softmax`, `norm`, `reduction`, `attention`).
Handlers for the opt-in kinds (`_OPT_IN_HANDLERS`) are added
to the interceptor only when the recipe actually names those kinds, so GEMM-only
recipes pay zero interception overhead on elementwise or normalization ops.

```mermaid
flowchart TD
  callf["PyTorch op call<br/>(F.linear, matmul, ...)"]
  h{"Handler active<br/>inside model?"}
  plain["Run unchanged"]
  kind["Classify op kind<br/>(GEMM or opt-in)"]
  own{"Module converted<br/>or whole-hooked?"}
  owned["Pass through<br/>(OWNED / WHOLE)"]
  route{"Recipe route for<br/>(module, kind, site)?"}
  pl["Pass through<br/>(PLAIN)"]
  sim["MPTorch Function / op<br/>(SIMULATED)"]

  callf --> h
  h -- no --> plain
  h -- yes --> kind --> own
  own -- yes --> owned
  own -- no --> route
  route -- no --> pl
  route -- yes --> sim
```

*Fig. 6. How `Simulation` routes one intercepted call. A GEMM call is `linear` if
it is `F.linear` or a product whose right operand is a Parameter, `conv` if it is
`F.conv1d/2d/3d`, and `matmul` otherwise, at a numbered site (`matmul#0`,
`matmul#1`, ...) within its module. Opt-in kinds are intercepted only when named
by the recipe.*

Three properties of this design are worth stating.

- **Agreement with `convert`.** A routed call runs the very Function a converted
  layer runs, with a container built by the same code. On everything `convert`
  covers, the two are bit-identical, stochastic rounding included.
- **No double interception.** The Function's forward runs with function modes
  disabled (section 6), so the mode sees one call per layer and never the calls
  inside it.
- **Everything is decided at construction.** The mode's handler only looks things
  up: which module is running (via the hook-maintained stack) and which route that
  module has for this kind of call. Resolution against the recipe, and the
  containers (including per-site event tallies when `events=True`), are built when
  the `Simulation` is created. This keeps per-call overhead low and makes the mode
  traceable by Dynamo (section 7).

Products the mode recognizes but does not cover (`einsum`, `tensordot`, transposed
convolutions, ...) pass through and are listed in the report; `strict=True` raises
for them instead.

**`profile` counts on the same mode.** `quant/instrument/profiling.py` subclasses
the interceptor to run a counter after each handler, which records how many
multiply-accumulate steps and element operations ran in which format. With
`run=False` it runs the model under `FakeTensorMode`, so it counts a model's
arithmetic from shapes alone, without computing anything. It forks the random
generators and restores the model's buffers, so profiling leaves no trace.

**Where to look:** in `quant/instrument/`: `recipe.py` (`GemmFormats`, `Rule`,
`Recipe`), `conversion.py`, `simulation.py`, `_handlers.py` (the tables of
intercepted functions and their handlers), `profiling.py`. Tests: `tests/test_recipe.py`,
`tests/test_convert.py`, `tests/test_simulate.py`, `tests/test_profile.py`. User
documentation: [`docs/source/instrument.rst`](docs/source/instrument.rst).

## 9. Randomness

Stochastic rounding picks one of a value's two neighbours in the format at random,
with probabilities that make the result correct on average. It needs random bits
per cast, a great many per matrix product, and it must be reproducible from
`torch.manual_seed`.

**One draw from PyTorch's generator per call.** On the CPU an operator takes one
64-bit seed from PyTorch's default CPU generator (`draw_cpu_seed`, `cpu/utils.h`),
whatever the number of random values it then needs. On CUDA it locks
`at::cuda::detail::getDefaultCUDAGenerator()` and calls
`gen->philox_cuda_state(counter_offset)` (`CudaBackend::make_context`,
`cuda/gemm_backend.cpp`), reserving a contiguous slice of Philox 128-bit blocks
as an `at::PhiloxCudaState`—the same CUDA-graph-safe pattern PyTorch's own
`Dropout` uses. Launches run on `at::cuda::getCurrentCUDAStream()` (or
`at::mps::getCurrentMPSStream()` on macOS). Either way the generator advances by
a fixed amount per call, so a seeded program is reproducible.

**One independent stream per output element.** The kernels use Philox, a
counter-based generator: any block of any stream can be computed directly from a
key and a counter, with no state to carry. Each output element's stream is keyed on
the call's seed and the element's index in the result. `common/philox.h` is a
reimplementation of PyTorch's Philox engine that returns the same words in the same
order; it exists because the original's layout forced a GPU thread to keep the
running sum in memory rather than in registers.

Keying by element index has consequences that the tests rely on:

- A result does not depend on how the work is split among threads, tiles or GPU
  blocks.
- A batched product and the same product written with its batch folded into the
  rows draw the same values (`tests/test_qmatmul_batched.py`).
- A convolution computed as an implicit matrix product draws what the product over
  explicitly unfolded operands draws (`tests/test_qconv_gemm.py`).
- The MPS backend takes its seed from the CPU generator and keys its streams as the
  CPU kernels do, so an Apple GPU returns results bit-identical to the CPU under
  stochastic rounding too (`tests/test_mps.py`).

**One stochastic instantiation.** IEEE P3109 defines three stochastic modes.
Entry points canonicalize all three to one rounding-mode template argument and pass
the variant beside the number of random bits (`common/stochastic_host.h`), so the
kernels are instantiated once for stochastic rounding, not three times.

**Where to look:** `common/philox.h`, `common/stochastic.h`,
`common/stochastic_host.h`, `cpu/utils.h`, `cuda/gemm_backend.cpp`. Tests:
`tests/test_sr_rng.py`, `tests/test_stochastic_rounding.py`. User documentation:
[`docs/source/concepts.rst`](docs/source/concepts.rst), "Stochastic rounding".

## 10. Module state

MPTorch keeps its state where PyTorch users expect to find it.

- **Format containers are modules.** `QAffineFormats`, `QMatmulFormats` and
  `Quantizer` are `nn.Module`s. A stateful quantizer placed in a slot (an observer
  for quantization-aware training, for example) is registered in the model's
  `state_dict` and follows `.to(device)`.
- **Palette maps are non-persistent buffers.** A *palette* gives each output
  neuron or channel its own format, chosen by an integer map. The map is registered
  via `register_buffer("prec_idx", None, persistent=False)`
  (`quant/instrument/palettes.py`), so it moves automatically with `.to(device)`
  while keeping the model's `state_dict` identical to the float checkpoint's.
  Replacing a map of the same shape updates it with an in-place `copy_` so that a
  compiled graph keeps reading the same tensor without recompiling.
- **Frozen packed weights and extra state.** `freeze_packed_()` replaces a layer's
  float weight with the packed codes and scales of a block format as two `uint8`
  buffers and switches the layer's class to `QPackedLinear`. Metadata describing
  the packing (format, shape, tensor scale, rotation, layout version) is serialized
  through PyTorch's `get_extra_state` hook and validated in `set_extra_state`.
  Because `freeze_packed_()` also runs on `meta`-device models, checkpoints can be
  reloaded directly into packed buffers without ever materializing a float weight.
  The layout version is a commitment: once a checkpoint exists in a layout, the
  layout changes only with a new version number.
- **Automatic hook cleanup.** `SimulatedModule` (`sim.wrap()`) registers a
  `weakref.finalize` callback that removes the forward hooks installed on the
  wrapped model when the wrapper is garbage-collected or `.close()` is called.

**Where to look:** `quant/modules/format.py`, `quant/modules/linear.py`
(`QPackedLinear`), `quant/instrument/palettes.py`. Tests:
`tests/test_freeze_packed.py`, `tests/test_palette_recipes.py`.

---

# Part III. The numeric core

## 11. From a format value to kernel constants

A format is named once, in Python, as a small immutable value. By the time a
kernel's inner loop runs, it has become a handful of precomputed integer masks and
bounds. This section follows that transformation, because most of the Python
package's structure exists to make it happen once rather than on every call.

```mermaid
flowchart TD
  subgraph once["1. Python — once per format value"]
    direction LR
    fmt["BinaryK(8, 4)<br/>frozen"] --> mac["SplitMac(...)<br/>frozen"] --> spec["spec_for_mac<br/>(memoized _GemmSpec)"]
  end
  subgraph percall["2. Python — per call"]
    run["_run_gemm<br/>carrier findings & storage dtype"]
  end
  subgraph cpp["3. C++ — per call"]
    direction LR
    entry["Entry<br/>pack Args"] --> chk["Driver<br/>re-check"] --> pol["Launch<br/>build policies"] --> kern["Kernel<br/>read constants"]
  end
  once --> percall --> cpp
```

*Fig. 7. The lifecycle of a format, from the value a user writes to the constants
a cast reads.*

**Formats are frozen dataclasses.** `BinaryK`, `OCPFloat`, `SuperFP`,
`FixedPoint` and `BlockFormat` (`number/`) hold exactly the parameters their
kernels need and hash by value. The modes are enums (`number/modes.py`), mirrored in `common/modes.h`.
Semantics follow the IEEE P3109 draft; `docs/source/concepts.rst`, "Relation to
IEEE P3109", states the correspondence.

**The value vocabulary.** `quant/mac.py` defines what a user composes formats
into: `Quant(fmt, rounding)` for an elementwise rounding, `SplitMac(mul, acc)` and
`FusedMac(fmt)` for the arithmetic of a dot product (a *mac* is a
multiply-accumulate step), `Palette` for a choice of formats per output element,
and `BlockQuant` and `BlockMac` for block formats. These too are frozen.

**Resolution is memoized on the value.** `spec_for_mac` turns a mac into a
`_GemmSpec`: the operator, its argument tuple, and the outcome of every check that
does not depend on the operands. It is an `lru_cache` keyed on the mac, which is
why the vocabulary is frozen. Without the cache, working out the defaults and
rerunning the checks cost 2.3 to 6.4 µs per call, most of a small product's Python
overhead. The factories go one step further and bind the spec into a layer's hooks
when the layer is built.

**Two spellings, one result.** A product can be requested with the value
vocabulary (`qmatmul(a, b, SplitMac(...))`) or with a flat function that spells out
every schema argument (`binaryK_matmul(a, b, mul_K=8, ...)`). Both must resolve to
the same `_GemmSpec`; `tests/test_number_formats.py` asserts the equality, which
keeps the two API tiers from drifting apart.

**Findings: what a format asks of its carrier.** A format may ask for more than a
carrier can simulate (more precision than binary32 has, a range past its largest
value). Whether that is a problem depends on the call, since the carrier follows
the operands' dtype. So a format's constructor raises only for what no carrier can
do, and the rest is evaluated per carrier, once, into *findings* that are stored in
the spec and reported per call: an error if the format cannot work, a
`FormatRangeWarning` if it works over part of its range. The warning names the
user's line, not a line inside MPTorch (`_warn_per_call`, `number/base.py`). A
second set of rules covers storage: a result narrower than its carrier (a
`float16` tensor) is rounded once more when stored, and the checks say when that
last rounding can lose values of the format.

**The operator boundary re-checks.** A direct `torch.ops` call bypasses the Python
layer, and the C++ parameter builders shift by a format's widths and compute
exponents in an `int`; a nonsensical width would be undefined behaviour. So the
drivers check, for every format a call rounds with, what Python checks: widths,
biases, mode values that are members of their enums, random bits that fit the
carrier (`common/format_host.h`, `format_checks.cpp`). These checks are no stricter
than Python's, so a call that came through the Python layer is never refused there.

**Constants are computed once per launch.** A policy object computes its cast's
constants in its constructor (`make_binaryK_params` and its siblings) and the inner
loop reads them from the struct. The independent *reference* spelling of each cast,
which derives everything from the format on every call, lives outside the library
in `dev/benchmarks/sweeps/reference_casts.h`, and the shipped casts are checked
against it (section 17).

**Where to look:** `number/base.py`, `number/_carrier.py` and `number/_storage.py`
(whose docstrings hold the rules), `quant/mac.py`, `quant/ops/_spec.py`,
`common/format_host.h`, `common/modes.h`. Tests: `tests/test_number_formats.py`,
`tests/test_format_limits.py`, `tests/test_quant_resolved.py`.

## 12. One spelling of each cast and three compilers

All of MPTorch's numerics are header-only C++ templates under `common/`:
the casts of each family (`common/cast_binaryK.h`, `common/cast_ocp.h`,
`common/cast_superfp.h`, `common/cast_fixedpoint.h`), the bit-level helpers they share
(`common/bit_helper.h`), stochastic rounding (`common/stochastic.h`), the mac and
accumulator policies (`common/gemm_policy.h`, `common/gemm_accumulate.h`) and the
block-format decode (`common/block_decode.h`). They are
compiled by three compilers, into three kinds of kernel.

```mermaid
flowchart TD
  hdr["common/*.h<br/>casts, policies, Args, decode"]
  subgraph bt["Build time"]
    direction LR
    gcc["g++ / clang<br/>-ffp-contract=off"]
    nvcc["nvcc<br/>device code"]
    embed["embed_metal_sources<br/>flatten .metal + headers"]
  end
  cpuo["CPU .o"]
  cudao["CUDA .o"]
  so["mptorch/_C.abi3.so"]
  subgraph rt["Run time (macOS)"]
    metal["Metal compiler<br/>(cached per tail)"] --> mpso["MPS pipelines"]
  end
  hdr --> gcc & nvcc & embed
  gcc --> cpuo --> so
  nvcc --> cudao --> so
  embed --> so
  embed --> metal
```

*Fig. 8. One set of headers, three toolchains. The Metal kernels are compiled on
the user's machine, from source text embedded in the extension.*

**Why one spelling.** The library's central promise is that a format means the same
thing everywhere: the elementwise quantizer, the product's inner loop, the CPU and
the GPU must agree to the bit. Having one function per cast, included everywhere,
makes disagreement impossible by construction rather than by testing.

**A cast works on the bit pattern.** A cast decides where its input lies from the
input's exponent field, rounds by masking and adding on the word, and clips to the
format's range. Integer arithmetic on the word is exact and identical on every
machine, which floating-point tricks are not in general.

**What three compilers cost.** The headers must be valid in three dialects.

- A macro makes functions callable from both host and device code under nvcc
  (`CUDA_HOST_DEVICE_INLINE`).
- Metal Shading Language is C++14 with address spaces: every reference names the
  address space it points into, and there are no lambdas, no derived classes and no
  `double`. Two macros, empty everywhere else, supply the address-space keywords
  (`MPTORCH_THREAD`, `MPTORCH_CONSTANT`), and host-only or binary64-only parts are
  behind `!defined(__METAL_VERSION__)`. A consequence that is easy to trip over:
  nothing in a shared header may be named after a Metal built-in type or keyword,
  and only a build on a Mac finds out.

**Fast paths, and the flags that make them exact.** The most common cast, binary32
round-to-nearest-even into a narrow float, has a float-arithmetic fast path that
replaces about 125 branchy integer instructions with about 14 branchless float
ones—and on CUDA, a single unsigned range check takes in-range normal inputs
straight through a 3-operation Veltkamp split, skipping subnormal and overflow
handling entirely. It is exact only if every operation it spells out is rounded
separately: a compiler that fuses a multiply and a subtract into one FMA breaks
it. Device code states its rounding with intrinsics that cannot be fused. Host
code depends on a compiler flag, so `setup.py` passes `-ffp-contract=off` and
`-DMPTORCH_FAST_CAST=1` together or not at all, behind a probe. The contract is
documented at the top of `common/bit_helper.h`. On Metal, `cast_superfp_rne_fast`
uses the subnormal-safe word-compare host spelling in `common/cast_superfp.h`,
and `common/cast_binaryK.h` adds normal-range fast paths across the other
deterministic modes (`RNA`, `RU`, `RD`, `RZ`, `RO`), with cold subnormal/overflow
slow paths outlined (`MPTORCH_METAL_NOINLINE`) inside Metal GEMM kernels to stay
below Apple GPU register-pressure cliffs.

**The one zero is unsigned.** P3109 formats have a single zero, so no cast returns
`-0.0`. Each path drops the sign where the zero is made, not on the way out.
`tests/test_unsigned_zero.py` checks sign bits, since `-0.0 == 0.0` is true and
value comparisons cannot see the difference.

**Where to look:** `common/bit_helper.h` (start here; its header comment is the
map), `common/cast_binaryK.h`, `common/stochastic.h`, `mps/prelude.metal`. Tools:
`dev/benchmarks/sweeps/cast_all_modes_sweep.cu`.

## 13. The GEMM core

Matrix products, convolutions, block-format products and rounded sums are all
computed by one kernel per backend. "GEMM" (general matrix multiply) names that
kernel throughout the code. What changes between operations is not the loop but
what the loop is parameterized with.

### Policies

The kernel computes `C[i, j] = sum over k of A[i, k] * B[k, j]` and delegates
every arithmetic decision to *policy* objects, which are template parameters.

```mermaid
flowchart TB
  args["Args struct<br/>with_accumulator(T, RM)"]
  subgraph spine["Composition spine (template policies)"]
    direction TB
    acc["Accumulator<br/>Naive | Kahan | Block | Tree"]
    mac["Mac<br/>SplitMac | FusedMac"]
    mul["Multiplier<br/>rounds product"]
    add["Adder<br/>rounds sum"]
    acc --> mac
    mac --> mul & add
  end
  subgraph wrap["Wrappers & runtime sources"]
    direction TB
    gath["Gathered / TileSource<br/>(convolutions)"]
    blk["Blocked / TileSource<br/>(block decode)"]
    cnt["Counting<br/>(event tallies)"]
  end
  args -. "builds" .-> acc
  wrap -. "wraps / feeds" .-> acc
```

*Fig. 9. How the kernel's policies compose. Boxes on the spine are template
concepts that a parameter must satisfy, not base classes.*

- A **Multiplier** rounds one product to a format; an **Adder** rounds one sum.
  There is one pair per format family (`BinaryKMultiplierT`, `BinaryKAdderT`,
  `SuperfpMultiplierT`, ...) and an `IdentityAdder` for a sum left in the carrier.
- A **Mac** computes one step from the two operands and the running sum.
  `SplitMac` rounds twice per step, `add(acc + mul(a, b))`. `FusedMac` rounds
  once, the result of one fused multiply-add, as a hardware FMA unit does.
- An **Accumulator** holds the state of one output element's sum and drives the
  Mac. `NaiveAccumulator` is the plain sum in order. `KahanAccumulator`,
  `BlockAccumulator` and `TreeAccumulator` (`common/gemm_accumulate.h`) are
  compensated, blocked and pairwise summation; that header states each algorithm
  exactly, rounding by rounding.
- An **Args** struct (`common/gemm_args.h`) holds exactly the parameters of one
  operator's schema plus a factory, `with_accumulator<T, RM>`, that builds the
  policies in carrier `T` under rounding mode `RM`.

### What is decided at compile time, and why

Three choices are template parameters because each was measured:

- **The rounding mode.** A `switch` on the mode inside the K-loop is more code
  than the loop can hold efficiently and prevents unrolling; it cost 1.2 to 1.8
  times the kernel time. With the mode a template parameter
  (`dispatch_round_mode`, `common/gemm_dtype.h`), an `if constexpr` chain leaves
  one cast body in the loop.
- **The carrier.** binary32 and binary64 are separate instantiations, chosen once
  per call on the host.
- **The accumulate algorithm**, for the same reason as the rounding mode.

One thing is deliberately *not* a template parameter: **the storage dtype**. The
kernels take `const void *` operands and a `GemmDtype` tag and convert to the
carrier on load. Instantiating the kernel per dtype would have tripled what is
compiled for the sake of two conversions. The elementwise quantizers make the
opposite choice (section 14), because loading and storing is all they do.

### Adding a capability without touching the kernel

New kinds of product were added by *wrapping* a policy rather than by adding
kernel parameters, so that existing kernels compile to what they compiled to
before.

- **Convolutions** (`common/gemm_gather.h`). A convolution's forward pass and its
  two gradients are matrix products whose operand elements live at computed
  addresses in the convolution's tensors. `Gathered<Acc>` attaches the geometry to
  the accumulator, and the kernel's tile loads compute each address and read the
  element in place, or zero for padding. Nothing is unfolded into a buffer. Each
  pass gives, bit for bit, the product over explicitly unfolded operands.
- **Block formats** (`common/gemm_block.h`). `Blocked<Acc>` attaches the decode of
  packed operands; the tile load turns codes and scales into carrier values.
- **Event counts** (`common/gemm_counted.h`). `Counted<Policy, ROLE>` wraps a
  Multiplier or an Adder, calls it, and classifies the cast (overflow, underflow,
  inexact, ...). The result is its uncounted twin's, bit for bit.
- **Round-to-odd carrier steps** (`common/carrier_odd.h`). A mac step rounds
  twice, once in the carrier and once in the format, which can pick the wrong
  neighbour under a directed mode. `OddArgs<Base>` rebuilds a base Args'
  accumulator over macs whose carrier step rounds to odd, which makes the second
  rounding see the exact value.
- **Palettes** (`FormatPalette`, `common/gemm_policy.h`): up to eight fully built
  Macs, one chosen per output element by an integer map.

The kernel recognizes a wrapper with an `if constexpr` on a trait
(`is_gathered_v`, `is_blocked_v`), with the original statements first and
unchanged, so an instantiation that does not use the wrapper is the same code it
was. Section 18 explains why that matters. To avoid duplicating compiled K-loops
across dense, convolution, and block kernels:

- On **CPU**, dense GEMMs, gathered convolutions, and block-format GEMMs share
  the same compiled K-loop instantiations via a runtime `TileSource<T>`
  (`cpu/gemm_backend.h`) checked once per `32 × 32` tile outside the inner
  reduction loop. Per-tile accumulator states (`NaiveTile`, `FixedPointIntTile`,
  and `StateTile<T, State>` for `KahanState` and `BlockState`) live inline on
  each worker task's stack, while larger `TreeState` buffers allocate once per
  worker task—giving zero heap allocations per tile across all algorithms.
- On **CUDA**, `binary64`, accumulated (`KAHAN`/`BLOCK`/`TREE`), and accumulated
  counted conv/block kernels similarly share compiled K-loops via
  `TileSourceRef` / `TileSource<T>` and dynamic shared memory (`RUNTIME_SRC`),
  keeping zero extra live registers across dense K-loops. The `NAIVE` `binary32`
  convolution and block units keep separate `launch_conv_as` / `launch_block_as`
  instantiations because adding a runtime source test there pushed `binaryK`
  fused `RNE` across `sm_89`'s 40-register occupancy cliff.

**Fixed point** has its own mac (`common/fixedpoint_gemm.h`). Its definition is an
integer accumulator: the running sum is an `int64` code and every step is exact
integer arithmetic followed by one rounding (using branchless shift alignment on
the host and bitwise deterministic rounding across all targets). On Metal,
deterministic formats whose intermediate span fits in signed 32 bits
automatically dispatch to `FixedPointIntMac32` (`int32_t` sums) to avoid Apple
GPU software emulation of 64-bit integers. Where the carrier can compute every
step exactly, the float policies compute the same bits faster, and the host picks
between the two per call from the formats alone.

### Operator families

Each combination that exists is an operator, and its name is assembled from the
axes.

```text
<shape>_<family>[_fma][_mixed | _accumulated][_odd][_counted]
  e.g. custom_matmul_binaryK_fma_accumulated_odd
```

*Fig. 10. How a GEMM-shaped operator's name is assembled. Not every combination
exists.*

| Axis | Values / suffixes | Where it lives |
|---|---|---|
| Shape | `custom_matmul`, `custom_conv` | Drivers `common/gemm_host.h` (matmul), `common/gemm_conv_host.h` (conv) |
| Family | `binaryK`, `superfp`, `fixedpoint`, `binaryK_superfp`, `superfp_binaryK`, `block` | `common/gemm_args.h`, `common/gemm_cross.h` (a multiply in one family, a sum in the other), `common/fixedpoint_gemm.h`, `common/gemm_block.h` |
| Mac | *(none)* split, `_fma` fused | `SplitMac`, `FusedMac` in `common/gemm_policy.h` |
| Variant | *(none)* single format, `_mixed` palette, `_accumulated` (`KAHAN`/`BLOCK`/`TREE`) | `FormatPalette` in `common/gemm_policy.h`; `AccumulateArgs` in `common/gemm_accumulate.h` |
| Carrier step | *(none)* to nearest, `_odd` to odd | `common/carrier_odd.h`, `common/carrier_odd_mixed.h`, `common/carrier_odd_accumulate.h` |
| Event counts | *(none)* uncounted, `_counted` | `common/gemm_counted.h`, `common/fixedpoint_counted.h` |

### Entries, drivers and instantiation units

- An **entry point** is thin: it packs its schema's arguments into an Args and
  calls a driver with its backend. The four copies of each entry (CPU, CUDA, MPS,
  Meta) are the same text.
- A **driver** (`run_custom_matmul` and its siblings) is the one copy of the host
  code: input checks, output shape, allocation, the early return for an empty
  result, the palette map's validation, the dtype tag, the random draw. Because
  every backend runs it, their checks, error messages and order of operations
  cannot drift apart.
- A **backend** (`CpuBackend`, `CudaBackend`, and the MPS one) provides a launch
  context, `make_context` and one `launch` overload per kind of Args.
- The kernel templates are only *declared* where the entries can see them. They are
  defined in the kernel headers and explicitly instantiated in `cpu/inst/` and
  `cuda/inst/`, one translation unit per group of related operators, accumulate
  algorithm and carrier (the binary64 units end in `_f64`).

The last point is about build time and build options. Every policy is
instantiated once per rounding mode, so the kernel is expensive to compile: with
all CPU instantiations in one object that object took about 67 s and was the
build's critical path; split, the largest takes about 31 s and they compile in
parallel. Under nvcc, a translation unit that includes PyTorch's tensor headers
pays about 25 s before compiling anything, against about 3 s without, so the CUDA
GEMM kernels—and the CUDA elementwise and scaled quantizer `.cu` files, fronted
by `cuda/quant_entry.cpp` and `cuda/quant_kernel.h`—see raw pointers and plain
structs, and tensors stay in the entry `.cpp` files that the host compiler
builds. And since `setup.py` selects units by file stem, a whole family
(binary64, round-to-odd, counted) can be left out of a build.

**Where to look:** `common/gemm_policy.h`, `common/gemm_args.h`,
`common/gemm_host.h`, `cpu/custom_matmul_kernel.h`, `cuda/custom_matmul_kernel.cuh`
(each opens with a long comment), `cpu/gemm_backend.h`, `cuda/gemm_backend.h`.
Tests: `tests/test_accumulators.py`, `tests/test_qconv_gemm.py`,
`tests/test_block_matmul.py`, `tests/test_carrier_rounding.py`,
`tests/test_counted_gemm.py`, `tests/test_fixedpoint_gemm.py`. User documentation:
[`docs/source/kernels/arithmetic.rst`](docs/source/kernels/arithmetic.rst).

## 14. Elementwise kernels and block formats

**Quantizers.** An elementwise quantizer applies one cast per element
(`cpu/binaryK_kernel.cpp`, `cuda/binaryK_kernel.cu`, and their `ocp`, `superfp`,
and `fixedpoint` twins, plus MPS Metal kernels in `mps/quantize.metal`). Unlike
the GEMM, the plain elementwise quantizers are
instantiated per storage dtype (`MPTORCH_DISPATCH_QUANT_TYPES`,
`common/dispatch.h`), because converting between the storage dtype and the
carrier is most of what they do. The rounding mode's cast is passed as a
stateless closure so that it is inlined into the loop, and whether the format is
signed is a template parameter so that the test for a negative input to an
unsigned format disappears from the signed path. On the CPU, eligible `float32`
`BinaryK` formats (all deterministic modes, via `cpu/binaryK_quant_vector.cpp`
and the 16-element strip normal-or-zero fast path in
`common/cast_binaryK_word.h`) and `FixedPoint` `RNE` formats
(`cpu/fixedpoint_quant_vector.cpp`, preserving exact NaN payloads) dispatch to
runtime-selected AVX-512, AVX2, or NEON vector loops using a larger parallel
grain (`simd_quant_grain_size = 8192` in `cpu/utils.h` vs. `quant_grain_size =
2048` for scalar/SR loops).

**In-place twins** share the out-of-place body (section 5). This is sound because
the kernel reads element `i` before writing it and touches no other element.

**Fused pointwise, table, and scaled operators.** `qadd`, `qmul`, `qdiv`,
`qsqrt` and the others compute a carrier operation and then round. The fused
operators (`binaryK_pointwise` and its twins, `common/pointwise.h`) do both in
one pass over the data and return exactly what the two passes return, including
the same random word per element under stochastic rounding. The `*_pwl` operators
do the same for piecewise-linear tables, and the `*_quant_scaled` operators for
a quantizer applied at a per-tensor, per-row, or per-block scale, paired with
the single-pass `_compute_scale` operator (`common/compute_scale.h`,
`cpu/compute_scale.cpp`, `cuda/compute_scale_entry.cpp`,
`cuda/compute_scale_kernel.cu`, `mps/compute_scale.metal`)
that computes `ScaledQuant` scales on-device without host sync or subnormal
flushing. On CUDA, last-axis rowwise (including wide rows) and blockwise
`ScaledQuant` calls further fuse the amax reduction and quantizer cast into a
single **1-pass** kernel (`*_quant_scaled_1pass` in `cuda/scaled_quant.cuh`,
`cuda/binaryK_scaled_kernel.cu`, `cuda/ocp_scaled_kernel.cu`,
`cuda/superfp_scaled_kernel.cu`, `cuda/fixedpoint_scaled_kernel.cu`). Two-dimensional
tiles (`block_size=(rows, cols)`) and any other axis run as separate passes over
the same `_compute_scale` (`ScaledQuant._unfused_call`). On the CPU, the
fused pointwise (`cpu/pointwise_kernel.h`) and scaled
quantizer (`cpu/scaled_quant_kernel.cpp`) kernels decouple storage dtypes from
rounding-mode instantiations: they instantiate once per carrier (`float` or
`double`), convert chunks at the boundary via a runtime `GemmDtype` tag, and
reuse the SIMD vector loops for eligible `BinaryK` and `FixedPoint` `RNE`
formats.

**Block formats.** A block format (OCP MX, NVFP4, block floating point) stores
groups of narrow element codes under a shared scale. Its operators are
`block_pack` (floats to codes and scales), `block_unpack`, `block_quant` (the round
trip in one pass), `block_project` (element codes under scales the caller chooses)
and the product `custom_matmul_block`. `common/block_decode.h` holds the single
decode and the single encode that all of them share, so by construction
`block_quant(x)` is `block_unpack(block_pack(x))`, and the product multiplies
exactly those values. The format reaches C++ as an integer descriptor built in one
place (`quant/ops/block.py`) and re-validated on the host. Both the CPU block
packers (`cpu/block_pack_tiles{,_fos}.h` via `cpu/block_tile_io.h`) and CUDA
block pack/FOS kernels (`cuda/block_kernel.cu` and the parallel-compiled
`cuda/block_kernel_fos.cu`) instantiate per carrier with a runtime `GemmDtype`
tag rather than per storage dtype.

**Where to look:** `cpu/binaryK_kernel.cpp` (its comments explain the three
measured signature choices), `cpu/binaryK_quant_vector.cpp`,
`cpu/fixedpoint_quant_vector.cpp`, `cuda/quant_entry.cpp`,
`cuda/binaryK_kernel.cu`, `cuda/ocp_kernel.cu`, `cuda/scaled_quant.cuh`,
`common/cast_ocp.h`, `common/compute_scale.h`, `common/pointwise.h`,
`common/block_decode.h`, `common/block_project.h`. Tests:
`tests/test_binaryk_quantize.py`, `tests/test_ocp.py`, `tests/test_ocp_gfloat.py`,
`tests/test_quantize_inplace.py`, `tests/test_scaled_quant.py`,
`tests/test_scaled_1pass.py`, `tests/test_pointwise_fused.py`,
`tests/test_block_pack.py`, `tests/test_block_ops.py`. User documentation:
[`docs/source/quantizers.rst`](docs/source/quantizers.rst),
[`docs/source/kernels/block.rst`](docs/source/kernels/block.rst).

## 15. The backends

| | CPU | CUDA | MPS | Meta |
|---|---|---|---|---|
| Kernel language | C++20 | CUDA C++ | Metal Shading Language 3.1 | C++20 |
| Compiled | at build time | at build time | at run time, on first use | at build time |
| binary64 carrier | yes | yes | no | n/a |
| Agreement | the reference | bit-identical to the CPU in deterministic modes | bit-identical to the CPU, stochastic rounding included, except where the GPU flushes subnormals | the CPU's checks, messages and output layout |
| Parallelism | PyTorch's thread pool | 2D register-blocked tiles (`8 × 8` / `4 × 4` per thread on eligible `binary32` GEMM/conv/GEMV) or one thread per output (`16 × 16` general tiles) | one thread per output element (`4 × 2` / `2 × 2` on dense deterministic `NAIVE` GEMMs) | none |

**CPU.** The kernel works in 32 x 32 x 32 tiles with per-task reused accumulator
state (inline on the stack for `NaiveTile`, `FixedPointIntTile`, `KahanState`,
and `BlockState`; zero heap allocations per tile across all algorithms). For each tile it converts the
operands into small buffers of the carrier type once (it *packs* the tile, as a
BLAS does), so the inner loop reads with stride 1 whatever the transpose flags say,
and the per-dtype conversion happens once per element rather than once per step.
Tiles are distributed with `at::parallel_for`, PyTorch's own thread pool, so
`torch.set_num_threads` governs MPTorch as it governs PyTorch. For the common cases
(binary32, a signed `BinaryK` format, deterministic rounding, plain summation) a
packed tile's K-block runs in vector code instead of the scalar loop: AVX-512 or
AVX2 on x86-64, NEON on arm64, chosen when the extension loads
(`cpu/gemm_rne_tile.cpp`, `cpu/gemm_word_tile.cpp`, with a 16-element strip
normal-or-zero fast path in `common/cast_binaryK_word.h`, staged through a local
strip buffer under Clang so NEON vectorizes all five directed/away/odd modes).
Elementwise `BinaryK` (all deterministic modes) and `FixedPoint` `RNE`
(`cpu/fixedpoint_quant_vector.cpp`) share the same runtime ISA dispatch with
`simd_quant_grain_size = 8192`. Exhaustive sweeps hold the vector paths
bit-identical to the scalar code, and the environment variable
`MPTORCH_CPU_SIMD=0` turns them off.

**CUDA.** Two complementary kernel families run on CUDA:

- *General policy kernel (`cuda/custom_matmul_kernel.cuh`):* Each thread block
  computes one 16 × 16 tile of the result with 256 threads, one thread per
  output element, staging double-buffered operand tiles in shared memory (and
  dynamic shared memory `TileSource<T>` for unified `f64`, accumulated, and
  accumulated counted conv/block kernels). On unrolled `NAIVE` slabs
  (`BLOCKSIZE = 16`), re-asserting `acc.rng.state = 0` at slab entry lets `nvcc`
  constant-propagate Philox's 4-word refill cadence across all 16 steps.
- *Dedicated 2D register-blocked `binary32` kernels (`cuda/carrier_sgemm_kernel.cuh`,
  `cuda/inst/{carrier_sgemm,regblock_conv_gemm,regblock_directed_gemm,regblock_gemv}.cu`):*
  Each thread computes an `8 × 8` (`BM=128, BN=128`), `4 × 4` (`BM=64, BN=64`),
  or `4 × 2` (`BM=64, BN=32`) output tile in registers in strict sequential
  `k = 0..K-1` order, covering deterministic carrier-accumulated SGEMMs,
  `BinaryK` (`RNE` and directed modes; `SR` stays on the `16 × 16` general
  kernel), `SuperFP`, `FixedPoint` (with hardware-directed `RU`/`RD`/`RZ`
  magic-add casts), block-format GEMMs, implicit-GEMM `QConvNd`, and `M == 1`
  GEMVs.
- *Optional Triton CUDA backend (`quant/_triton/`):* Loaded lazily when `triton`
  is installed and `MPTORCH_TRITON != 0` (completely bypassed on macOS/CPU-only
  hosts via the zero-Triton `quant/ops/_params.py` split). Provides single-kernel
  FlashAttention-2/3 (`flash_attn.py`), single-kernel softmax/norms (`norm.py`),
  single-kernel FWHT / rotated-quantize (`hadamard.py`), opt-in low-VRAM
  load-quantize GEMMs (`fused_gemm.py`, `MPTORCH_TRITON_FUSE_GEMM=1`), and
  opt-in `sm_89+` FP8/MXFP8 Tensor Core GEMMs (`tensorcore_gemm.py`,
  `tensor_core=True`).

The batch dimension rides on the grid's third axis, in chunks under its limit of
65,535. Launches go to PyTorch's current CUDA stream. Per-element state is kept
in named scalars and constant-indexed arrays so that a thread holds it in
registers.

**MPS.** Apple GPUs run Metal, and no offline Metal compiler ships without Xcode,
so each kernel is compiled from source at run time, on first use. The source is
assembled from three parts: a *prelude* (shims plus the shared `common/` headers),
a *tail* that names one instantiation (the storage dtype, the rounding mode, and
the format as literal constants), and a *root* (`mps/gemm.metal`,
`mps/quantize.metal`, `mps/compute_scale.metal`, ...). `setup.py` embeds these
texts in the extension; `mps/metal_runtime.mm`, the backend's only Objective-C++
file, compiles a pipeline per distinct tail, caches it, and encodes launches on
PyTorch's MPS stream. Formats are compiled in as constants, which makes a kernel
faster at the price of one compile per distinct format (20 to 300 ms the first
time; the system caches compiled kernels across runs). Four Metal-specific
optimizations keep Apple GPU performance high:

- **2D register blocking (`MPT_REGBLOCK`):** Dense deterministic `NAIVE` GEMMs
  above a small grid-occupancy threshold compute `4 × 2` outputs per thread
  (`BinaryK`/`SuperFP` fused, `BinaryK`/`FixedPoint` split `RNE`) or `2 × 2`
  outputs per thread (other deterministic split GEMMs), sharing a single `Mac`
  policy per thread across `float sum[RM][RN]`.
- **Cold slow-path outlining (`MPT_METAL_OUTLINE_SLOW`):** GEMM compilations
  mark `BinaryK` subnormal/overflow slow helpers `__attribute__((noinline))` so
  `SplitMac` and register-blocked loops avoid Apple GPU register-occupancy
  cliffs.
- **32-bit fixed-point accumulator (`FixedPointIntMac32`):** Deterministic
  fixed-point integer GEMMs whose intermediate span fits in signed 32 bits use
  `int32_t` arithmetic instead of software-emulated `int64_t`.
- **Subnormal-safe fast paths:** `cast_superfp_rne_fast` uses the word-compare
  host spelling, and `mps/compute_scale.metal` computes `ScaledQuant` scales in
  one native pass with bit-level positive-finite tests and `metal_div_rn` /
  `metal_mul_rn`.

The one numerical caveat of this backend is hardware: Apple GPUs flush
binary32 subnormals to zero in arithmetic. The casts, `_compute_scale`, and
block codecs decide on the bit pattern and are exact on every input, but a
product or sum that falls below the smallest normal between two roundings
becomes zero. [`docs/source/concepts.rst`](docs/source/concepts.rst), "On an
Apple GPU", states what a user can observe. Two operators have no Metal kernel:
`narrow_float64` falls back to the CPU, and a test-only operator raises.

**Meta.** Section 7.

**Where to look:** `cpu/custom_matmul_kernel.h`, `cpu/gemm_rne_tile.h`,
`cuda/custom_matmul_kernel.cuh`, `cuda/carrier_sgemm_kernel.cuh`,
`cuda/gemm_backend.cpp`, `quant/_triton/`, `mps/metal_runtime.h`,
`mps/gemm_backend.h`, `mps/gemm.metal`. Tests: `tests/test_cpu_simd.py`,
`tests/test_regblock_extended.py`, `tests/test_regblock_gates.py`,
`tests/test_triton_*.py`, `tests/test_mps.py`, `tests/test_devices.py`.

## 16. The build

The extension is built by `setup.py` over `torch.utils.cpp_extension`
(`CUDAExtension` when a CUDA toolkit and device are present, `CppExtension`
otherwise), and the environment is managed by uv (`pyproject.toml`, `uv.lock`).
The README's "Installation" section has the commands; this section explains the
structure.

```mermaid
flowchart TD
  env["Env vars<br/>USE_*, MPTORCH_*, DEBUG"]
  glob["get_extensions<br/>glob & filter by stem"]
  probe["compiler_accepts<br/>fast-cast & OpenMP probes"]
  metal["embed_metal_sources<br/>(macOS generated header)"]
  key["build_configuration<br/>per-config build dir"]
  ninja["ninja (+ ccache)<br/>incremental compile"]
  link["link<br/>(counted units last)"]
  so["mptorch/_C.abi3.so"]

  env --> glob --> key --> ninja --> link --> so
  probe --> key
  metal --> ninja
```

*Fig. 11. From environment variables to the extension module.*

- **Sources are globbed.** A new kernel file only has to be in the right directory:
  `csrc/` for schemas and autograd-level registrations, `cpu/` and `cpu/inst/`,
  `meta/`, `cuda/` and `cuda/inst/` (CUDA builds), `mps/` (macOS). Heavy kernel
  families—such as `cuda/block_kernel_fos.cu` for binary32 Four Over Six block
  packing—live in their own translation units so `ninja` compiles them in
  parallel with the rest of the build.
- **Families are opt-in or opt-out by file stem.** `MPTORCH_NO_FP64=1` leaves out
  the `*_f64` units for a faster development build; `MPTORCH_NO_ODD=1` the
  round-to-odd units; `MPTORCH_ODD_ACCUMULATED=1` and `MPTORCH_COUNTING=1` add
  families that are off by default. An operator whose units were left out stays
  registered and raises an error naming the flag, and the tests for it skip.
- **Builds are incremental.** `IncrementalBuildExtension` keeps one build directory
  per configuration, keyed by a hash of what ninja cannot see (compiler, PyTorch
  and Python versions, backends, flags), so ninja recompiles only what changed and
  switching between configurations that were already built is a relink.
- **Two host flags carry numerics**, `-ffp-contract=off` and
  `-DMPTORCH_FAST_CAST=1` (section 12). Flags that would change code generation
  globally, such as architecture flags, are not added to `setup.py`: the vector
  tiles carry per-function target attributes in their own files instead.
- **OpenMP** is what makes `at::parallel_for` parallel inside the extension,
  because that function is a header template instantiated in MPTorch's own
  translation units. The build takes care that the process still holds a single
  OpenMP runtime, the one PyTorch uses.
- **The link order is fixed for one family.** The counted units link last, because
  the linker keeps the first copy of a shared inline function, and a counted unit's
  copy must not replace the one every other kernel calls.
- **Python Limited C API (`abi3`) and CUDA packaging.** On standard (non-free-threaded)
  Python, `setup.py` enables `py_limited_api=True` (targeting `cp39`), producing
  `mptorch/_C.abi3.so` so one built binary works across Python minor versions.
  On Linux, `pyproject.toml` installs `cuda-toolkit[nvcc,crt,nvvm,cccl]` without
  a version pin so `uv` resolves the compiler and headers to the exact CUDA
  release PyTorch pins; when neither `CUDA_HOME` nor `CUDA_PATH` is set,
  `setup.py` (`pinned_cuda_home`) automatically points the build at that
  `nvidia/cu<major>` toolkit, links against its versioned `libcudart`
  (`cudart_link_dir`), and warns (`check_nvcc_version`) if a caller-selected
  toolkit has an older `nvcc` than PyTorch's CUDA. CUDA fatbins are compressed
  by default (`MPTORCH_COMPRESS_FATBIN=0` disables it for faster local links),
  `USE_NINJA=0` falls back to distutils, and `mptorch/__init__.py` pins
  `TORCH_CUDA_ARCH_LIST` to the visible GPUs when unset so subsequent PyTorch
  JIT compilations avoid targeting every architecture.

**Where to look:** `setup.py` (commented throughout), `pyproject.toml`.

---

# Part IV. Keeping it correct and extending it

## 17. How correctness is held

A simulator is only as good as its exactness, and "close" is not a property that
can be tested with a tolerance when the subject is rounding. The verification
strategy is therefore built on exact comparisons against independently written
references.

| Check kind | Casts | Kernels & policies | Entries / Meta | Python ops & specs | Layers & Functions | `convert` / `simulate` / `profile` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Exhaustive 2^32 sweeps (`dev/benchmarks/sweeps`) | ✓ | | | | | |
| Exact `Fraction` / P3109 / `gfloat` references | ✓ | ✓ | | | | |
| Cross-backend identity (`test_mps.py`, `markers.py`) | | ✓ | | | | |
| Structural (`test_entry_copies.py`, `test_fake_kernels.py`) | | | ✓ | | | |
| Spelling agreement (`test_number_formats.py`, `convert`/`simulate`) | | | | ✓ | | ✓ |
| Three-tier layer suites (`test_qlinear.py`, `test_qconv.py`) | | | | | ✓ | |
| Byte identity (`binary_identity.py`) | | ✓ | | | | |

*Fig. 12. Which kind of check guards which layer of the system.*

- **Exhaustive sweeps.** binary32 has 2^32 values, few enough to try all of them.
  `dev/benchmarks/sweeps/cast_all_modes_sweep.cu` runs every cast in every rounding
  mode over every input against `reference_casts.h`, a reference written
  separately, in a different style (it derives its constants per call where the
  shipped casts read a precomputed struct). Similar sweeps hold each vector tile to
  the scalar step. Every sweep has a *negative control*, a deliberately wrong
  comparison that must fail, so a sweep that passes is known to be able to fail.
- **References in exact arithmetic.** For anything with accumulated state (the
  summation algorithms, the round-to-odd steps, the fixed-point product, stochastic
  rounding's probabilities) the tests compare against a Python transcription of the
  definition using `fractions.Fraction` (`tests/fixedpoint_gemm_reference.py`,
  `tests/block_reference.py`, `tests/test_accumulators.py`,
  `tests/test_stochastic_rounding.py`). `tests/test_binaryk_p3109.py` checks `BinaryK` against a transcription of the
P3109 text, and `gfloat` serves as a second oracle (`tests/test_ocp_gfloat.py`
checks exact `OCPFloat` formats against `gfloat`). See `tests/README.md` for
the full catalog of test modules (including `test_regblock_extended.py`,
`test_regblock_gates.py`, `test_scaled_1pass.py`, `test_inductor_lowering.py`,
`test_triton_contraction.py`, and `test_triton_*.py`).
- **Three tiers per layer.** Each layer's test module validates three distinct
  levels:
  1. *Exact*: with identity quantizers, outputs and gradients must match
     `nn.Linear` or `nn.Conv*d` exactly, validating autograd plumbing.
  2. *Statistical*: with real quantizers, outputs stay within a tolerance fit for
     the format.
  3. *Manual baseline*: expected results are recomputed by hand from the
     quantizers, verifying that every hook is wired correctly.
- **Cross-backend identity.** Tests are parametrized over devices through
  `tests/markers.py`, and `tests/test_mps.py` holds every MPS operator
  bit-identical to the CPU operator.
- **Structural tests.** `tests/test_entry_copies.py` compares the four copies of
  each entry point token by token. `tests/test_fake_kernels.py` holds every Meta
  kernel to its CPU operator (section 7).
- **Agreement between spellings.** The flat functions and the value vocabulary
  resolve to equal specs; `convert` and `simulate` produce bit-identical results.
- **Byte identity.** A change that claims not to affect existing kernels is held
  to that literally: `dev/benchmarks/gates/binary_identity.py` compares two builds'
  device functions and host function bodies.

`dev/benchmarks/README.md` lists every tool, what it answers, how long it takes,
and which tools each kind of change needs.

## 18. Design principles

The same few ideas recur across the code. Each is stated here with its reason and
one place where it shows.

1. **Semantics are enums and frozen values, never strings.** A mode is a member
   of an enum mirrored in C++; a format is an immutable value. This is what lets
   resolution be memoized on the value (`spec_for_mac`) and lets an operator
   boundary validate an integer against an enum.
2. **Resolve once, call many times.** Anything that depends only on the formats
   is computed when a layer or a value is created. A call does only what the
   operands' dtype and shape decide (`_run_gemm`).
3. **One spelling of each numeric function.** A cast, a decode or a mac step
   exists once, in a header every backend compiles. Agreement between backends and
   between the quantizers and the products follows by construction.
4. **One copy of each host procedure.** Checks, shapes and allocation live in a
   driver that every backend's entry point calls, so error messages and the order
   of operations cannot differ by device.
5. **Decide outside the loop.** Whatever would be a branch in the innermost loop
   (rounding mode, carrier, algorithm) is a template parameter chosen once per call
   on the host. Whatever is only a conversion at the loop's edge (storage dtype) is
   a run-time tag.
6. **A variant is a new operator, a capability is a wrapper.** Appending optional
   arguments to a schema taxes every call that does not use them; adding a
   parameter to the kernel renames and recompiles every kernel. New operators and
   policy wrappers leave the existing ones as they were.
7. **"No impact on existing kernels" means byte-identical objects.** New code goes
   where the old instantiations do not see it: behind an `if constexpr` on a trait
   with the old statements first and unchanged, in new headers and new translation
   units. This turns "I did not change that path" from a belief into something a
   tool can verify, which matters when every kernel's exactness has been
   established by hours of sweeps.
8. **Report per call, at the caller's line.** Whether a format fits depends on the
   carrier of the call, so findings are evaluated per carrier and reported where
   the user called the library.
9. **Opt in per tensor and per operation.** An empty slot is plain PyTorch.
   Nothing is simulated that was not asked for, which also makes the exact tier of
   the tests possible.
10. **Measured choices are recorded at the code.** Where a layout or a signature
    was chosen by measurement, the comment beside it says what was measured and
    what the alternative cost. Much of this document is a guide to those comments.

## 19. Adding an operator

The touchpoints, in order. Each refers back to the section that explains it.

1. **Schema.** One `m.def` in `quant_ops.cpp`, with `pt2_compliant_tag`, and
   `nondeterministic_seeded` if the operator takes a rounding mode (sections 5, 7).
2. **Signatures.** The CPU, CUDA, MPS and Meta entry points in `quant_ops.h` and
   `meta/meta_ops.h`.
3. **Numerics.** Shared code goes into a header under `common/`, written for all
   three compilers (section 12). A new cast also goes, written independently, into
   `dev/benchmarks/sweeps/reference_casts.h`.
4. **Kernels and entries.** A GEMM-shaped operator is an Args struct, a packer and
   thin entry points over the existing drivers and kernel (section 13), with
   instantiation units of its own in `cpu/inst/` and `cuda/inst/`. An elementwise
   operator follows `cpu/binaryK_kernel.cpp` and `cuda/binaryK_kernel.cu`
   (section 14).
5. **Registrations.** One line per backend: `cpu/cpu_ops.cpp`, `cuda/cuda_ops_{conv,gemm,quant}.cpp`
   (with `MPT_CUDA_IMPL`), `mps/mps_ops.cpp`, `meta/meta_ops.cpp`.
6. **Autograd.** A line in `autograd_ops.cpp` so that a bare call cannot silently
   drop a gradient, and a second one under `ADInplaceOrView` if the operator writes
   its argument (section 5).
7. **Meta kernel.** The CPU entry's body over the driver's twin in
   `common/meta_host.h`; a size check added to a driver needs its twin (section 7).
8. **Boundary checks.** The operator validates its formats and canonicalizes the
   stochastic modes (sections 9, 11).
9. **Python.** A typed wrapper in its family's module under `quant/ops/`, split
   into a spec builder and a runner if it is GEMM-shaped, exported from
   `quant/__init__.py`; the value vocabulary in `quant/mac.py` must resolve to the
   same spec (section 11). A computing entry point takes `carrier`.
10. **Differentiable surface.** If the operator needs gradients, a
    `torch.autograd.Function` with its forward under `DisableTorchFunction` and its
    backward under `_opaque_backward`, plus a thin module (section 6).
11. **Tests.** The operator against an independent reference; device
    parametrization through `tests/markers.py`; its calls recorded in
    `tests/test_fake_kernels.py`; for a layer, the three tiers (section 17).
12. **Documentation.** A docstring, and a worked example as a snippet in the
    matching guide under `docs/source/`.

## 20. Glossary

| Term | Meaning |
|---|---|
| **Accumulator** | The policy that holds one output element's running sum and decides the order of summation (plain, compensated, blocked, pairwise). |
| **Args** | A plain struct holding one operator's schema parameters and the factory that builds its policies. |
| **Carrier** | The IEEE format, binary32 or binary64, in which an operation is computed before its result is rounded into the simulated format. |
| **Cast** | The function that rounds a carrier value to a value of a simulated format under a rounding mode. |
| **Dispatch key** | A slot in PyTorch's dispatcher at which a kernel can be registered: a backend (CPU, CUDA, MPS, Meta) or a cross-cutting behaviour (Autograd, ADInplaceOrView). |
| **Driver** | The host-side procedure shared by all backends for one shape of operator: checks, output shape, allocation, random draw, launch. |
| **Entry point** | The function registered for one operator on one backend; it packs arguments and calls a driver. |
| **Finding** | The outcome of checking a format against a carrier or a storage dtype: an error, a warning, or nothing. Computed once, reported per call. |
| **Format container** | An `nn.Module` (`QAffineFormats`, `QMatmulFormats`) holding a layer's quantizer slots and math hooks. |
| **GEMM** | General matrix multiply; here, the one kernel behind products, convolutions, block products and rounded sums. |
| **Mac** | Multiply-accumulate: one step of a dot product. *Split* rounds the product and the sum separately; *fused* rounds once. |
| **Math hook** | A callable slot of a format container that replaces one of a layer's products (forward, input gradient, weight gradient). |
| **Meta kernel** | An operator's implementation for tensors without data: it checks arguments and returns the result's shape, dtype and layout. |
| **Palette** | A list of up to eight formats and an integer map that picks one per output element. |
| **Policy** | A small object the kernel is a template over: Multiplier, Adder, Mac, Accumulator. |
| **Quantizer** | A callable that casts every element of a tensor. |
| **Recipe** | A set of rules assigning formats to a model's operations by kind and module name. |
| **Spec** | A resolved call: the operator, its argument tuple, and the findings of its formats (`_GemmSpec`, `_QuantSpec`). |
| **Storage dtype** | The PyTorch dtype of the tensor a result is stored in, possibly narrower than the carrier. |
| **Tile** | A block of the output computed together: 32 x 32 on the CPU, 16 x 16 on CUDA (and 64 x 32, 64 x 64, or 128 x 128 on CUDA's register-blocked `binary32` kernels; 16 x 16, 32 x 32, or 64 x 32 on MPS when 2D register blocking is active). |
