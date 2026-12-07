Getting started
===============

Requirements
------------

MPTorch compiles custom C++, CUDA, and Metal kernels against the version of
PyTorch installed in your environment. You will need:

- `uv <https://docs.astral.sh/uv/getting-started/installation/>`_, which
  manages Python, PyTorch, and all other dependencies. MPTorch requires Python
  3.14 or later.
- A C++20 compiler: GCC 10 or later on Linux, or Apple Clang on macOS.
- **CUDA kernels (optional, Linux):** An NVIDIA GPU visible at build time and
  an NVIDIA driver recent enough for PyTorch's CUDA release (CUDA 13.2 by
  default). No system CUDA toolkit is needed: ``uv sync`` automatically
  downloads NVIDIA's matching CUDA runtime and compiler (``nvcc``) wheels.
- **Apple GPU / MPS kernels (macOS):** No extra tools are required. The MPS
  backend compiles alongside the CPU extension and builds its Metal shaders at
  first use, so Xcode is not needed.

Installation
------------

From the repository root, run:

.. code-block:: console

   $ uv sync

This command performs four steps:

1. Downloads the Python version pinned in ``.python-version`` (3.14).
2. Creates a virtual environment in ``.venv``.
3. Installs the locked dependencies from ``uv.lock``—including PyTorch,
   the matching CUDA toolkit/compiler wheels on Linux
   (``cuda-toolkit[nvcc,crt,nvvm,cccl]`` pinned to PyTorch's CUDA release), and
   the test, linting, documentation, and example tools.
4. Compiles the MPTorch extension against that PyTorch build (using the
   ``uv``-installed CUDA toolkit on Linux unless ``CUDA_HOME`` or ``CUDA_PATH``
   is set) and installs the package in editable mode, so Python edits take
   effect immediately.

Run commands inside the environment using ``uv run``:

.. code-block:: console

   $ uv run pytest tests/
   $ uv run python my_script.py

To include Hugging Face ``transformers`` and ``datasets`` (used by the
pretrained GPT-2 and Llama examples in :doc:`instrument`), install the optional
``hf`` dependency group:

.. code-block:: console

   $ uv sync --group hf

To update after pulling new changes, run ``uv sync`` again (``uv run`` also
syncs automatically). Both commands trigger a rebuild whenever
``pyproject.toml``, ``setup.py``, or any file under ``mptorch/csrc/`` changes.

Build times and incremental rebuilds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A clean default build compiles a large set of C++ and (when enabled) CUDA
kernel instantiation units, so expect a clean build to take a few minutes
(CPU-only and macOS/MPS builds are substantially faster than full CUDA builds).

Compiled object files are cached under ``build/``, so incremental rebuilds
recompile only affected files and finish in seconds when nothing has changed.
Delete ``build/`` to force a clean build. If `ccache <https://ccache.dev>`_ (or
``sccache``) is on your ``PATH``, PyTorch's extension builder uses it
automatically, making even clean rebuilds fast.

Build options
~~~~~~~~~~~~~

By default, CUDA kernels are built on Linux whenever
``torch.cuda.is_available()`` is true and a CUDA toolkit is found. When neither
``CUDA_HOME`` nor ``CUDA_PATH`` is set, ``setup.py`` automatically points the
build at the ``uv``-installed CUDA toolkit matching PyTorch's CUDA release
(warning if a manually chosen toolkit has an older ``nvcc``, since older
releases such as CUDA 13.0 can miscompile kernels); otherwise, if no GPU or
toolkit is available, the build skips CUDA. To target a different CUDA release,
update ``[[tool.uv.index]]`` in ``pyproject.toml`` to the matching PyTorch
wheel index (for example, ``https://download.pytorch.org/whl/cu129`` for CUDA
12.9)—the pinned ``nvcc`` wheels follow PyTorch automatically. On macOS, MPS
kernels are built whenever PyTorch includes MPS support.

You can customize the build with environment variables:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Effect
   * - ``CUDA_HOME`` / ``CUDA_PATH``
     - Override the CUDA toolkit directory used for the build instead of the
       ``uv``-installed toolkit matching PyTorch.
   * - ``USE_CUDA=0``
     - Skip the CUDA kernels (build CPU-only).
   * - ``USE_MPS=0``
     - Skip the Apple GPU (MPS) kernels on macOS.
   * - ``MPTORCH_NO_ODD=1``
     - Omit round-to-odd carrier kernels (``carrier_rounding=RoundMode.RO``)
       for a faster build. Calls requesting them raise an error naming this
       variable (see :doc:`kernels/arithmetic`, "What the carrier rounds").
   * - ``MPTORCH_ODD_ACCUMULATED=1``
     - Include round-to-odd carrier kernels for the ``KAHAN``, ``BLOCK``, and
       ``TREE`` accumulation algorithms. Disabled by default to keep clean
       compile times shorter; overridden by ``MPTORCH_NO_ODD=1``.
   * - ``MPTORCH_COUNTING=1``
     - Include the counted GEMM kernels required to record numeric overflow,
       underflow, and inexactness events via ``simulate(..., events=True)`` or
       ``profile(..., events=True)`` (see :doc:`instrument`, "Counting numeric
       events"). Disabled by default.
   * - ``MPTORCH_NO_FP64=1``
     - Omit ``binary64`` kernels for matrix products, convolutions, and block
       formats for a faster build. Those ops then refuse ``float64`` tensors;
       elementwise quantizers still retain their ``binary64`` path.
   * - ``MPTORCH_COMPRESS_FATBIN=0``
     - Use ``nvcc``'s default fatbin compression instead of
       ``--compress-mode=size`` (CUDA 13+ only). Produces a larger shared
       object with slightly less link/pack work.
   * - ``USE_NINJA=0``
     - Fall back to serial ``distutils`` compilation instead of ``ninja``.
   * - ``DEBUG=1``
     - Compile with debug symbols (``-g``) and no optimization (``-O0``).

Because ``uv sync`` and ``uv run`` track these variables in their cache keys,
changing any of them triggers a rebuild. Export a variable for your whole shell
session rather than prefixing a single command, or the next plain ``uv run``
will rebuild again:

.. code-block:: console

   $ export USE_CUDA=0
   $ uv sync

Runtime environment variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Several environment variables control runtime kernel dispatch without
rebuilding:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Effect
   * - ``MPTORCH_CPU_SIMD=0``
     - Disable CPU SIMD vectorization (AVX-512, AVX2, NEON) and fall back to
       the scalar C++ loops. Read at import time.
   * - ``MPTORCH_TRITON=0``
     - Disable all optional Triton CUDA kernels (FlashAttention, single-kernel
       softmax/norms, FWHT Hadamard, fused GEMMs, Tensor Core GEMMs) and
       TorchInductor elementwise quantizer lowerings.
   * - ``MPTORCH_TRITON_FUSE_GEMM=1``
     - Enable opt-in Triton load-quantize + carrier FP32 GEMM fusion on CUDA
       (default off; reduces extra peak VRAM ~3× with bit-identical results).
   * - ``MPTORCH_TRITON_FAST_AUTOTUNE=1``
     - Select a single portable Triton tile configuration instead of running
       the full autotune sweep (useful in tests and CI).
   * - ``MPTORCH_INDUCTOR_LOWERING=0``
     - Disable custom TorchInductor lowerings for deterministic binary32
       elementwise quantizers under ``torch.compile`` on CUDA.

A first example
---------------

Two building blocks drive most of MPTorch:

- A **format** is an immutable value describing a set of representable numbers.
- A **quantizer** turns that format (and a rounding mode) into a callable on
  PyTorch tensors.

A quantized layer accepts one quantizer per tensor signal; anything left unset
runs as plain PyTorch.

.. literalinclude:: ../snippets/getting_started.py
   :language: python
   :caption: docs/snippets/getting_started.py

.. literalinclude:: ../snippets/getting_started.out
   :language: text
   :caption: output

Here ``BinaryK(8, 4)`` constructs ``Binary8p4se`` from IEEE P3109: an 8-bit
signed float with 4 exponent bits and 4 bits of precision (one implicit, three
stored). OCP's E4M3 shares the same field widths with an exponent bias one
smaller. In the interval :math:`[1, 2)`, values are spaced :math:`1/8` apart,
so ``1.541`` rounds to ``1.5``. See :doc:`concepts` for a complete explanation
of formats and rounding.

Instrumenting an existing model
-------------------------------

You do not need to rewrite a PyTorch model to run it in custom precision.
Define a **recipe** specifying formats by operation kind, then use
:func:`~mptorch.quant.convert` to swap standard layers for MPTorch equivalents
and :func:`~mptorch.quant.profile` to count multiply-accumulates (MACs) by
format:

.. literalinclude:: ../snippets/getting_started_model.py
   :language: python
   :caption: docs/snippets/getting_started_model.py

.. literalinclude:: ../snippets/getting_started_model.out
   :language: text
   :caption: output

See :doc:`instrument` to go further—including attention, activations,
normalization layers, functional calls outside ``nn.Module`` layers, backward
MAC profiling, and numeric event counting.

Vocabulary
----------

Several core terms appear throughout the documentation with specific meanings:

format
   An immutable, hashable description of representable numbers—such as
   :class:`~mptorch.BinaryK`, :class:`~mptorch.OCPFloat`,
   :class:`~mptorch.SuperFP`, :class:`~mptorch.FixedPoint`, or
   :class:`~mptorch.BlockFormat`. Format objects compare by value.

rounding mode
   A member of :class:`~mptorch.RoundMode` specifying how non-representable
   values map to representable ones. Rounding mode belongs to the operation,
   not the format.

quantize / quantizer
   Rounding every element of a tensor to a format, or the callable that
   performs it. MPTorch always computes in the carrier first and then rounds
   the result.

carrier
   The IEEE 754 floating-point type in which a simulation computes and rounds:
   ``binary32`` (``torch.float32``) by default for ``float32``, ``float16``,
   and ``bfloat16`` tensors, and ``binary64`` (``torch.float64``) for
   ``float64`` tensors. You can request a wider carrier explicitly with
   ``carrier=torch.float64``, while results always keep the input tensor's
   dtype (see :doc:`concepts`).

signal
   Any tensor entering or leaving a layer: its input, weight, bias, incoming
   output gradient, and produced gradients.

arithmetic
   The rounding rules applied *inside* a matrix product or convolution—which
   format rounds each product and each partial sum. Plain tensor quantizers
   cannot express this; MPTorch's custom kernels simulate it.

MAC
   Multiply-accumulate: a frozen value describing one step of a dot product.
   :class:`~mptorch.quant.SplitMac` rounds the product and sum separately,
   :class:`~mptorch.quant.FusedMac` rounds a single fused multiply-add, and
   :class:`~mptorch.quant.BlockMac` multiplies packed block-format operands. An
   *accumulate algorithm* controls the summation order (see
   :doc:`kernels/arithmetic`).

block format
   A format (:class:`~mptorch.BlockFormat`) storing narrow element codes that
   share one scale per 1D *block* or 2D *tile*—covering OCP MX formats, NVIDIA
   NVFP4, and block floating point (see :ref:`block-formats`). A *packed*
   tensor stores these element and scale codes directly as ``uint8`` bytes.

pass
   One of the three matrix-product computations in a training step: the forward
   pass, the input-gradient backward pass, and the weight-gradient backward
   pass. Each pass can use its own arithmetic hook (see :doc:`kernels/index`).
