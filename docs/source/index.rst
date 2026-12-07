MPTorch
=======

**MPTorch** is a PyTorch extension for simulating custom number formats and
mixed-precision arithmetic during both training and inference. Modern
accelerators compute in narrow formats such as 8-bit floating point or 4-bit
block-scaled formats. MPTorch lets you study these formats on hardware that
does not natively support them—including CPUs, NVIDIA GPUs, and Apple GPUs.

MPTorch simulates rounding at two levels:

- **Tensor-level quantization:** Round a tensor element by element (or block
  by block) to a target format—for example, a layer's inputs, weights, biases,
  or gradients.
- **In-kernel arithmetic:** Round intermediate values *inside* matrix
  multiplications, convolutions, and reductions, controlling how each product
  and partial sum is rounded.

Tensors remain standard PyTorch floating-point dtypes (``float32``,
``float64``, ``float16``, or ``bfloat16``). Each operation executes in a wider
IEEE 754 *carrier* format (``binary32`` or ``binary64``) and then rounds to the
target format. In most cases, this produces the exact result that native
hardware would return (see :doc:`concepts`, "The simulation model").

Key capabilities
----------------

- **Floating-point formats.** :class:`~mptorch.BinaryK` implements the
  ``binaryK`` family of IEEE P3109, the draft standard for machine-learning
  arithmetic: any *K*-bit float with *P* bits of precision, signed or unsigned,
  with or without infinities, plus optional custom exponent biases and
  subnormal modes. :class:`~mptorch.OCPFloat` implements exact OCP OFP8 rev 1.0
  and MX v1.0 element formats (``OFP8_E4M3``, ``OFP8_E5M2``, ``OCP_E2M3``,
  ``OCP_E3M2``, ``OCP_E2M1``) with configurable reserved top-binade codes and
  signed-zero preservation. :class:`~mptorch.SuperFP` provides a third family
  that keeps a full mantissa only in its top binades and spends the remaining
  codes on powers of two below them, trading mantissa precision for a much
  wider dynamic range.
- **Fixed-point formats.** :class:`~mptorch.FixedPoint` supports arbitrary word
  and fractional lengths in two's complement, symmetric, or unsigned form. Both
  its elementwise quantizer and its exact-sum fixed-point GEMM kernels support
  every rounding mode (see :ref:`fixed-point`).
- **Block-scaled formats.** :class:`~mptorch.BlockFormat` groups consecutive
  elements (or 2D tiles) under a shared scale. Built-in presets cover the OCP
  Microscaling (MX) formats, NVIDIA's NVFP4, and block floating point
  (:func:`~mptorch.bfp`). Elements can be ``BinaryK``, ``OCPFloat``,
  ``SuperFP``, or ``FixedPoint``; scales can be ``BinaryK`` or ``SuperFP`` with
  seven configurable scale-selection rules (see :ref:`block-formats`).
- **Quantizers.** Round tensors using nine rounding modes—including three
  IEEE P3109 stochastic modes with configurable random bit widths—along with
  per-tensor/row/block scaling (:class:`~mptorch.quant.ScaledQuant`), packed
  block storage (:class:`~mptorch.quant.BlockPacked`), and straight-through
  estimation (:class:`~mptorch.quant.Quantizer`) (see :doc:`quantizers`).
- **Custom numerical kernels.** A unified batched matrix-product routine runs
  on CPU, CUDA, and Apple GPU (MPS) backends. You configure how each multiply,
  partial sum, or fused multiply-add is rounded, choose the summation order
  (``NAIVE``, ``KAHAN``, ``BLOCK``, or ``TREE``), and optionally assign
  per-element formats via a *palette* of up to eight formats. The same core
  routine powers:

  - dense matrix multiplications (:func:`~mptorch.quant.qmatmul`) and their
    gradients, in float or fixed point;
  - implicit-GEMM 1D/2D/3D convolutions without unfolding inputs;
  - block-format matrix products decoded on the fly, with optional Hadamard
    rotations;
  - rounded reductions (:func:`~mptorch.quant.qsum`,
    :func:`~mptorch.quant.qmean`).

  Dedicated functional ops also cover pointwise math, activations (including
  piecewise-linear lookup tables), softmax, normalization layers, and standard
  or FlashAttention-2/3 scaled dot-product attention (see :doc:`kernels/index`).
  On CUDA when ``triton`` is installed, optional Triton kernels further
  accelerate FlashAttention, softmax/norms, Hadamard rotations, TorchInductor
  elementwise quantizer fusion, opt-in low-VRAM load-quantize GEMMs, and opt-in
  ``sm_89+`` hardware FP8/MXFP8 Tensor Core GEMMs (``tensor_core=True``).
- **Drop-in mixed-precision layers.** :class:`~mptorch.quant.QLinear`,
  ``QConv1d``/``2d``/``3d``, :class:`~mptorch.quant.QMatmul`, and quantized
  activation, embedding, normalization, and multi-head attention modules
  subclass their ``torch.nn`` counterparts and accept a ``formats`` argument
  (see :doc:`layers`).
- **Whole-model instrumentation.** Define a :class:`~mptorch.quant.Recipe` to
  assign formats by operation kind and module pattern. Then swap modules in
  place with :func:`~mptorch.quant.convert`, intercept functional calls without
  modifying the model via :func:`~mptorch.quant.simulate`, count MACs and
  costs with :func:`~mptorch.quant.profile`, and record numeric overflow and
  underflow events (see :doc:`instrument`).
- **Wide formats via binary64.** Running in ``float64``—or passing
  ``carrier=torch.float64`` on narrower tensors—simulates formats with up to 53
  bits of precision and 10 exponent bits while preserving the tensor's storage
  dtype (see :doc:`concepts`).
- **Cross-backend reproducibility.** Setting ``torch.manual_seed`` makes
  stochastic rounding reproducible. Deterministic modes produce bit-identical
  results on CPU and CUDA. Apple GPUs match the CPU bit for bit—including
  stochastic rounding—except where Metal hardware flushes ``binary32``
  subnormals to zero between roundings (see :ref:`apple-gpu`).

Where to start
--------------

- **New to MPTorch?** Install the library and run your first example in
  :doc:`getting_started`, then follow the end-to-end FP8 training walkthrough
  in :doc:`tutorial`.
- **Quantizing an existing PyTorch model?** Jump to :doc:`instrument` to use
  recipes, ``convert``, ``simulate``, and ``profile``.
- **Need exact format or kernel semantics?** Read :doc:`concepts` for number
  formats and rounding rules, :doc:`quantizers` for tensor rounding, and
  :doc:`kernels/index` for dot-product, block, convolution, pointwise, norm,
  and attention arithmetic.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   getting_started
   concepts
   quantizers
   kernels/index
   layers
   instrument
   tutorial
   api

About the examples
------------------

Every code block in this documentation is a standalone script under
``docs/snippets/``. The output displayed immediately below each script is
captured by running ``docs/run_snippets.py``. To regenerate the outputs on your
machine:

.. code-block:: console

   $ uv run python docs/run_snippets.py            # run every snippet
   $ uv run python docs/run_snippets.py rounding   # run snippets matching "rounding"

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
