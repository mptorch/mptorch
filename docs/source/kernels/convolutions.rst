Convolutions
============

A convolution layer performs three passes during training: the forward
convolution, the input gradient, and the weight gradient. Each pass is a
collection of dot products whose products and sums can be rounded using any mac
from :doc:`arithmetic`.

A textbook lowering turns a convolution into a matrix product by unfolding the
input tensor in memory first—which for a 3×3 convolution expands memory by 9×.
:func:`~mptorch.quant.conv_formats` instead runs all three passes on MPTorch's
core routine (:doc:`index`) as an **implicit GEMM**: tiles are gathered
directly from the convolution tensors with no unfolded buffer ever allocated.
See :doc:`/layers` ("Convolutions") for worked layer examples.

The three sums
--------------

Consider a convolution in :math:`n_d \in \{1, 2, 3\}` spatial dimensions:

- input :math:`x` with batch size :math:`B` and :math:`C` channels;
- weight :math:`W` with :math:`C_{\text{out}}` filters and spatial kernel
  extent :math:`k`;
- stride :math:`s`, padding :math:`p`, dilation :math:`d`, and output spatial
  extent :math:`\text{out}` (each a length-:math:`n_d` vector, with elementwise
  products and comparisons).

Let :math:`\text{OUT} = \prod \text{out}` and :math:`\text{IN}` be the total
number of output and input spatial positions. Without groups, the forward
output is:

.. math::

   y[b, c', o] \;=\; \sum_{c=0}^{C-1} \sum_{i \in [0, k)} W[c', c, i]\;
   x[b, c, \, o s - p + i d]
   \;+\; \text{bias}[c'],

with out-of-bounds reads returning zero (padding). Given incoming gradient
:math:`G = \partial L / \partial y`, the two backward passes compute:

.. math::

   \frac{\partial L}{\partial W}[c', c, i] &= \sum_{b} \sum_{o} G[b, c', o]\;
   x[b, c, \, o s - p + i d], \\[4pt]
   \frac{\partial L}{\partial x}[b, c, h] &= \sum_{c'} \sum_{\substack{j \in [0, k)\\
   o = (h + p - j d) / s \,\in\, \mathbb{Z}^{n_d} \cap [0,\, \text{out})}}
   W[c', c, j]\; G[b, c', o].

With ``groups`` :math:`= g`, channels split into :math:`g` independent
convolutions of :math:`C/g` input and :math:`C_{\text{out}}/g` output channels.

Each output element follows the chosen mac recurrence—``SplitMac``,
``FusedMac``, and optionally ``KAHAN``, ``BLOCK``, or ``TREE``
(:doc:`arithmetic`). Because rounded summation depends on term order, each
pass defines a fixed reduction order:

.. list-table:: Reduction order per convolution pass
   :header-rows: 1
   :widths: 18 52 30

   * - Pass
     - Term order (:math:`t = 1 \dots K`)
     - Reduction length :math:`K`
   * - Forward
     - :math:`(c, i)`, :math:`c` outer, kernel positions row-major
       (matching ``F.unfold``)
     - :math:`\tfrac{C}{g} \prod k`
   * - Weight gradient
     - :math:`(b, o)`, :math:`b` outer, output positions row-major
     - :math:`B \cdot \text{OUT}`
   * - Input gradient
     - :math:`(c', j)`, :math:`c'` outer, taps of the position's residue class
       in *descending* order (below)
     - :math:`\tfrac{C_{\text{out}}}{g}\,\lvert T_r \rvert`

Padding reads contribute explicit zero terms (:math:`W \cdot 0`) in the forward
pass and at boundary positions of the input gradient, keeping the same
reduction length :math:`K` across positions in a pass (or class).

Lowering to a matrix product, without the matrices
--------------------------------------------------

Unfolding sample :math:`b` produces a matrix
:math:`\tilde{X}_b[(c, i),\, o] = x[b, c,\, o s - p + i d]`. Flattening the
weights into :math:`W_{\text{flat}}[c', (c, i)]` expresses the forward pass as
a :math:`[C_{\text{out}}, K] \times [K, \text{OUT}]` GEMM per sample, and the
weight gradient as :math:`G_{\text{flat}}\,\tilde{X}^{\top}` summed across the
batch.

Instead of materializing :math:`\tilde{X}`, ``conv_formats`` stages operand
tiles directly (:math:`64 \times 64` 2D register-blocked tiles on CUDA for
eligible ``binary32`` paths, :math:`16 \times 16` general tiles on GPU, and
:math:`32 \times 32` on CPU) by mapping each tile coordinate back into :math:`x`,
:math:`W`, or :math:`G` on the fly. Coordinate division uses precomputed
host-side multiply-high/shift constants, avoiding integer division inside the
kernel.

Because the inner accumulation loop is identical to dense GEMM:

- Every float and fixed-point mac, rounding mode, accumulation algorithm, and
  round-to-odd carrier option applies (``KAHAN``/``BLOCK``/``TREE`` with
  ``carrier_rounding=RoundMode.RO`` require ``MPTORCH_ODD_ACCUMULATED=1``; wide
  fixed-point forward results require ``output_quant`` just as in ``QLinear``).
- Forward and weight-gradient passes are **bit-identical** to explicit-matrix
  GEMMs over ``F.unfold``—including stochastic rounding (verified with
  ``torch.equal`` in ``tests/test_qconv_gemm.py``)—while allocating only the
  output tensor.
- Groups require no extra kernel launches: forward and input-gradient passes
  pack :math:`(b, \gamma)` into a single batch dimension :math:`b g + \gamma`,
  while weight gradient uses group :math:`\gamma` as its batch index.

The input gradient, class by class
----------------------------------

For strided convolutions (:math:`s > 1`), naive lowering inserts :math:`s - 1`
zeros between entries of :math:`G` and runs a transposed convolution—wasting a
fraction :math:`1 - 1 / \prod s` of all multiply-adds on inserted zeros (75% at
stride 2 in 2D).

Tap :math:`j` reaches input coordinate :math:`h` only when
:math:`h + p - j d` is a multiple of :math:`s`, which depends solely on the
residue :math:`r = (h + p) \bmod s`. MPTorch partitions input positions into
:math:`\prod s` residue **classes**:

.. math::

   H_r = \{\, h : (h + p) \bmod s = r \,\} = \{\, h_{0,r} + m s \,\}, \qquad
   T_r = \{\, j \in [0, k) : j d \equiv r \pmod{s} \,\}.

Within each class, every position :math:`h = h_{0,r} + m s` uses the exact same
tap subset :math:`T_r` (nonempty when :math:`\gcd(d, s)` divides :math:`r`,
stepping by :math:`s / \gcd(d, s)`), with output coordinate
:math:`o = m + (h_{0,r} + p - j d) / s` precomputed on the host. Each class
runs one compact GEMM of shape
:math:`[C/g,\; (C_{\text{out}}/g)\,\lvert T_r \rvert] \times
[(C_{\text{out}}/g)\,\lvert T_r \rvert,\; \lvert H_r \rvert]` and scatters its
columns into :math:`\partial L / \partial x`:

- **Work saved:** Total multiply-adds drop to :math:`1 / \prod s` of the
  zero-inserted formulation. For a 3×3 stride-2 2D convolution, the four
  classes use 4, 2, 2, and 1 taps (9 total) instead of 9 per position.
- **Special cases:** Stride 1 has a single class (matching a standard
  transposed convolution); empty classes (such as a 1×1 stride-2 kernel) simply
  write zeros.
- **Tap order:** Taps run in descending :math:`j`, preserving the flipped
  kernel order of a transposed convolution.

How skipping inserted zeros affects numerics:

- **Deterministic ``NAIVE`` (including ``carrier_rounding=RoundMode.RO``):**
  Bit-identical to the zero-inserted sum, because zero products do not change a
  represented running sum. (One clean improvement: an infinite or NaN weight no
  longer produces spurious ``inf * 0 = NaN`` at unreachable positions.)
- **Stochastic rounding, ``KAHAN``, ``BLOCK``, and ``TREE``:** Skipping zeros
  shifts random draws, avoids extra compensation steps on zeros, and packs full
  ``block_size`` real terms into each ``BLOCK``/``TREE`` block. Against
  ``float64`` references, class sums stay within 1.5% under ``SR``/``KAHAN``
  and are 1–4% *more* accurate than like-for-like zero-inserted
  ``BLOCK``/``TREE`` sums (checked in ``tests/test_qconv_gemm.py``).

Stochastic rounding
-------------------

Under stochastic rounding, each GEMM takes one seed from PyTorch's generator
and keys every output element's Philox stream on its ``[batch, M, N]`` index:

- Forward and weight-gradient passes are one GEMM call each.
- Input gradient makes one GEMM call per residue class in row-major order of
  :math:`r`, keyed on each element's index within its class.

Results are independent of tiling, thread count, and launch geometry, and
reproducible via ``torch.manual_seed``.

Formats per element
-------------------

A palette mac (:doc:`arithmetic`, "Palettes: a format per output element")
accepts an integer map per pass matching that pass's spatially flattened output
shape:

- Forward: :math:`[C_{\text{out}}, \text{OUT}]` (optional batch :math:`B` or 1);
- Input gradient: :math:`[C, \text{IN}]` (optional batch :math:`B` or 1);
- Weight gradient: :math:`[C_{\text{out}}, (C/g) \prod k]` (optional batch 1).

Broadcast shapes :math:`[\cdot, 1]` (per channel) and :math:`[1, \cdot]` (per
spatial position) also work. Input-gradient classes index the map at their own
spatial positions, so a map keeps the same meaning regardless of stride.

What it costs
-------------

Each pass performs :math:`B\,C_{\text{out}}\,\text{OUT}\,K` multiply-adds for
forward and weight gradient (where :math:`K = \tfrac{C}{g}\prod k`), and
:math:`1 / \prod s` of the zero-inserted count for input gradient. Execution
runs at the speed of an equivalent dense GEMM plus a few percent for tile
address arithmetic, allocating only the output tensor.

Two shapes run below peak utilization: depthwise convolutions (:math:`M = 1`
fills only one row per tile) and very small stride-residue classes. Kernels run
in ``binary64`` for ``float64`` models or ``carrier=torch.float64`` (on CPU and
CUDA), and in ``binary32`` otherwise (including Apple GPUs, which lack
``float64``).
