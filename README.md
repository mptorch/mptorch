# MPTorch
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

## Overview

**MPTorch** is a PyTorch extension for simulating custom number formats and mixed-precision arithmetic in deep-learning models, for both training and inference. It lets you evaluate narrow and experimental arithmetic—such as IEEE P3109 floats, OCP FP8/MX formats, NVIDIA NVFP4, supernormal floats, and fixed point—on standard CPUs, NVIDIA GPUs (CUDA), and Apple GPUs (MPS).

MPTorch simulates rounding at two complementary levels:

- **Tensor-level quantization:** Quantize inputs, weights, biases, activations, and gradients elementwise or by block using nine rounding modes (including three IEEE P3109 stochastic modes), per-tensor/row/block scaling (`ScaledQuant`), packed block storage (`BlockPacked`), and straight-through estimators (`Quantizer`).
- **In-kernel arithmetic:** Control how each product, partial sum, or fused multiply-add is rounded *inside* matrix multiplications, implicit-GEMM 1D/2D/3D convolutions, block-format GEMMs (with optional Hadamard rotations), reductions, norms, pointwise ops, and standard or FlashAttention-2 attention.

Quantization is opt-in per tensor and per pass: any format left unset falls back to plain PyTorch behavior.

### Supported format families

- **`BinaryK`** — The `binaryK` family of floating-point formats from the upcoming IEEE P3109 draft Standard for Arithmetic Formats for Machine Learning (see, for instance, [Fitzgibbon, Wintersteiger and Sarnoff, arXiv:2606.04028](https://arxiv.org/abs/2606.04028)): any *K*-bit float with *P* bits of precision, signed or unsigned, in extended or finite domains, with optional custom exponent biases and subnormal modes.
- **`OCPFloat`** — Exact Open Compute Project (OCP) floating-point formats following OFP8 rev 1.0 and MX v1.0 (`OFP8_E4M3`, `OFP8_E5M2`, `OCP_E2M3`, `OCP_E3M2`, `OCP_E2M1`), including configurable top-binade reserved codes (`reserved_codes`) and signed-zero preservation (`preserve_neg_zero`).
- **`SuperFP`** — Supernormal floats that keep a full mantissa in their top binades and use the remaining codes for powers of two below them, trading mantissa precision for dynamic range.
- **`FixedPoint`** — Arbitrary word and fractional lengths in two's complement, symmetric, or unsigned form, with both elementwise quantizers and exact-sum fixed-point GEMMs.
- **`BlockFormat`** — Shared-scale block and 2D tile formats with built-in presets for OCP MX (`MXFP8_E4M3`, `MXFP8_E5M2`, `MXFP6_E2M3`, `MXFP6_E3M2`, `MXFP4_E2M1`), NVIDIA `NVFP4`, and block floating point (`bfp`).

You can build models directly from drop-in layers (`QLinear`, `QConv1d/2d/3d`, `QMatmul`, `QLayerNorm`, `QRMSNorm`, `QMultiheadAttention`, etc.) or instrument existing PyTorch and Hugging Face models without rewriting them using `Recipe`, `convert`, `simulate`, and `profile`.

## Basic usage example

The API is designed to feel natural to PyTorch users. The following example trains a small MLP on MNIST with an 8-bit IEEE P3109 format (`Binary8p4se`) applied to weights, activations, biases, and gradients:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from mptorch.number import RoundMode
import mptorch.quant as qpt

"""Hyperparameters"""
batch_size = 64  # batch size
lr_init = 0.05  # initial learning rate
num_epochs = 10  # epochs
momentum = 0.9
weight_decay = 0

"""Prepare the transforms on the dataset"""
device = "cuda" if torch.cuda.is_available() else "cpu"
transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ]
)

"""Download dataset: MNIST"""
train_dataset = datasets.MNIST("./data", train=True, transform=transform, download=True)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = datasets.MNIST("./data", train=False, transform=transform, download=False)
test_loader = DataLoader(test_dataset, batch_size=int(batch_size), shuffle=False)

"""
Specify the quantization function shared by every signal
(weights, activations, biases, and gradients) in the layers below.
`binaryK_quantize` simulates a binaryK format from the IEEE P3109 draft
standard: K bits in total with P bits of precision (including the implicit
leading bit), e.g. K=8, P=4 is P3109's 8-bit Binary8p4se.
"""
K, P = 8, 4
quant_fp = lambda x: qpt.binaryK_quantize(x, K=K, P=P, rounding_mode=RoundMode.RNE)

layer_formats = qpt.QAffineFormats(
    weight_quant=quant_fp,
    input_quant=quant_fp,
    bias_quant=quant_fp,
    wgrad_quant=quant_fp,
    igrad_quant=quant_fp,
    bgrad_quant=quant_fp,
)

"""Construct the model"""


class Reshape(torch.nn.Module):
    def forward(self, x):
        return x.view(-1, 28 * 28)


model = nn.Sequential(
    Reshape(),
    qpt.QLinear(784, 128, formats=layer_formats),
    nn.ReLU(),
    qpt.QLinear(128, 96, formats=layer_formats),
    nn.ReLU(),
    qpt.QLinear(96, 10, formats=layer_formats),
)

"""Prepare and launch the training process"""
model = model.to(device)
optimizer = SGD(
    model.parameters(),
    lr=lr_init,
    momentum=momentum,
    weight_decay=weight_decay,
)

for epoch in range(num_epochs):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(data), target)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            correct += (model(data).argmax(dim=1) == target).sum().item()
    print(f"epoch {epoch}: test accuracy = {correct / len(test_dataset):.4f}")
```

`QAffineFormats` also accepts `fwd_math`, `bwd_igrad_math`, and `bwd_wgrad_math` callables when you want to simulate custom arithmetic *inside* each matrix product or convolution; leaving them unset uses standard PyTorch `F.linear` / `F.conv*d`. To apply a precision recipe to an existing `nn.Module` without manually replacing layers, see `convert`, `simulate`, and `profile` in the documentation.

## Documentation

The full documentation—covering number formats and rounding equations, quantizers, numerical kernels, layers, whole-model instrumentation, and an FP8 training tutorial—lives under `docs/` and builds with Sphinx (installed by `uv sync`):

```bash
uv run sphinx-build -b html docs/source docs/_build/html
```

Every code block in the documentation comes from an executable script under `docs/snippets/` paired with its recorded output. Run `uv run python docs/run_snippets.py` to regenerate all outputs.

For how the library is built—how a layer call reaches a C++, CUDA, or Metal kernel, and how MPTorch plugs into PyTorch's dispatcher, autograd, and `torch.compile`—see [ARCHITECTURE.md](ARCHITECTURE.md).

## Installation

### Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python (3.14+), PyTorch, and all other dependencies
- A C++20 compiler: GCC >= 10 on Linux, or Apple Clang on macOS
- An NVIDIA GPU and compatible driver on Linux (only needed to build and run the CUDA kernels; `uv sync` downloads the matching CUDA runtime and `nvcc` compiler wheels automatically, so no system CUDA toolkit is required)
- On macOS, no extra tools are required: OpenMP comes from the runtime bundled with PyTorch, and Apple GPU (MPS) Metal kernels compile on first use without Xcode

### Setup

From the repository root, run:

```bash
uv sync
```

This downloads Python 3.14 (pinned in `.python-version`), creates `.venv`, installs the locked packages from `uv.lock` (PyTorch plus test, linter, docs, and example tools), compiles the C++/CUDA/MPS extension against that PyTorch build, and installs MPTorch in editable mode.

Run commands inside the environment via `uv run`:

```bash
uv run pytest tests/
uv run python my_script.py
```

Alternatively, activate the environment in your shell with `source .venv/bin/activate`. To install Hugging Face `transformers` and `datasets` (used by the GPT-2 and Llama instrumentation examples), run `uv sync --group hf`.

To update after pulling changes:

```bash
git pull
uv sync
```

`uv run` also syncs before running a command. Both rebuild the extension automatically when `pyproject.toml`, `setup.py`, or any file under `mptorch/csrc/` changes. Compiled objects are cached under `build/`, so incremental rebuilds compile only affected files and finish in seconds when nothing has changed. Delete `build/` for a clean rebuild. If [ccache](https://ccache.dev) (or `sccache`) is installed, PyTorch's extension builder uses it automatically.

On Linux, `torch` and `torchvision` come from PyTorch's CUDA 13.2 wheel index (and from PyPI on macOS). The CUDA compiler comes from pip too: `uv sync` installs NVIDIA's `nvcc` wheels at the exact CUDA release that torch is built against, and the extension is compiled with them, so no system CUDA toolkit is needed (only an NVIDIA driver recent enough for that CUDA release). This matters because an older system `nvcc` can silently miscompile kernels; CUDA 13.0's does. To build with another toolkit, set `CUDA_HOME` to it; the build prints a warning if its `nvcc` is older than torch's CUDA. To use a different CUDA version, update `[[tool.uv.index]]` in `pyproject.toml` to the matching PyTorch index (for example, `https://download.pytorch.org/whl/cu129` for CUDA 12.9); the pinned `nvcc` follows torch. To upgrade PyTorch and rebuild against it, run `uv lock --upgrade-package torch --upgrade-package torchvision && uv sync`.

Because `uv sync` matches `uv.lock` exactly, add extra packages with `uv add --group examples <package>` or pass `uv sync --inexact` to keep manually installed packages. `uv run` never uninstalls packages.

### Build options

By default, CUDA kernels are built on Linux whenever `torch.cuda.is_available()` is true and a CUDA toolkit is available (automatically using the `uv`-installed toolkit matching PyTorch unless `CUDA_HOME` or `CUDA_PATH` is set), and on macOS MPS kernels are built whenever PyTorch includes MPS support. On an `"mps"` tensor, every operation matches the CPU bit for bit—including stochastic rounding—except where the Apple GPU flushes `binary32` subnormals to zero inside a matrix product (see "On an Apple GPU" in the documentation).

Environment variables customize the build:

- `CUDA_HOME` / `CUDA_PATH` — build with a specific CUDA toolkit instead of the `uv`-installed toolkit matching PyTorch
- `USE_CUDA=0` — omit CUDA kernels
- `USE_MPS=0` — omit Apple GPU (MPS) kernels on macOS
- `MPTORCH_NO_ODD=1` — omit round-to-odd carrier kernels (`carrier_rounding=RoundMode.RO`) for a faster build
- `MPTORCH_ODD_ACCUMULATED=1` — include round-to-odd carrier kernels for `KAHAN`, `BLOCK`, and `TREE` accumulation
- `MPTORCH_COUNTING=1` — include counted GEMM kernels for numeric event tracking (`simulate(..., events=True)`)
- `MPTORCH_NO_FP64=1` — omit `binary64` GEMM, convolution, and block kernels for a faster build
- `MPTORCH_COMPRESS_FATBIN=0` — keep `nvcc`'s default device-code compression instead of `--compress-mode=size`
- `USE_NINJA=0` — compile serially with `distutils` instead of `ninja`
- `DEBUG=1` — build with debug symbols and no optimization

`uv sync` and `uv run` rebuild whenever any of these variables change. Export them for the whole shell session rather than setting them on a single command:

```bash
export USE_CUDA=0
uv sync
```

Otherwise, a subsequent plain `uv run` sees `USE_CUDA` unset and rebuilds with CUDA again.

### Runtime environment variables

On Linux/CUDA when `triton` is installed, MPTorch also uses optional Triton kernels for FlashAttention-2/3, single-kernel softmax/norms, Hadamard rotations, TorchInductor elementwise quantizer fusion, opt-in low-VRAM load-quantize GEMM fusion, and opt-in `sm_89+` hardware FP8/MXFP8 Tensor Core GEMMs (`tensor_core=True`). On macOS or CPU-only setups, Triton is skipped automatically.

- `MPTORCH_CPU_SIMD=0` — disable CPU SIMD vectorization (AVX-512/AVX2/NEON)
- `MPTORCH_TRITON=0` — disable all optional Triton CUDA kernels and TorchInductor quantizer lowerings
- `MPTORCH_TRITON_FUSE_GEMM=1` — enable opt-in Triton load-quantize + carrier FP32 GEMM fusion (default off; ~3× lower extra peak VRAM)
- `MPTORCH_TRITON_FAST_AUTOTUNE=1` — select one portable Triton tile config instead of running the full autotune sweep (useful in tests/CI)
- `MPTORCH_INDUCTOR_LOWERING=0` — disable custom TorchInductor lowerings for deterministic elementwise quantizers

### Running the tests

```bash
uv run pytest tests/
```

CUDA and MPS tests are automatically skipped on machines without the corresponding GPU. See [tests/README.md](tests/README.md) for the test catalog, markers, and conventions.

## Acknowledgements

This project builds on ideas from [QPyTorch](https://github.com/Tiiiger/QPyTorch) and [CPD](https://github.com/drcut/CPD).

## Team

- [@sfilip](https://github.com/sfilip)
- [@ubc-guy](https://github.com/ubc-guy)
- [@samiBENALI](https://github.com/samiBENALI)
- [@bob-0727](https://github.com/bob-0727)
- [@carasol0217](https://github.com/carasol0217)
- [@shingwaipun](https://github.com/shingwaipun)
- [@Krafpy](https://github.com/Krafpy)
- [@BobbbbbZ](https://github.com/BobbbbbZ)
- [@nirvik-pande](https://github.com/nirvik-pande)
- [@VictorRavain](https://github.com/VictorRavain)
