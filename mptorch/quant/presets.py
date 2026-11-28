"""Ready-made recipes for uniform precision, FP8 training, and MX block formats.

Each preset returns a :class:`~mptorch.quant.Recipe` that can be refined with
:meth:`~mptorch.quant.Recipe.override` (for example, keeping a classifier head
in ``float32``). None of these presets configures the ``matmul`` kind globally,
because ``matmul`` covers every activation-by-activation product in a model;
target those selectively by module or site, or configure attention directly
with :meth:`~mptorch.quant.Recipe.attention_parts`.

Individual number format constants (``E4M3``, ``MXFP8_E4M3``, etc.) live in
:mod:`mptorch` (via :mod:`mptorch.number.presets`); this module builds full
model recipes from them.
"""

from collections.abc import Sequence
from dataclasses import replace

from mptorch.number import (
    E4M3,
    E5M2,
    MXFP8_E4M3,
    MXFP8_E5M2,
    BinaryK,
    BlockFormat,
    Number,
    RoundMode,
    SaturationMode,
)

from .functional.activation import ActivationFormats
from .functional.attention import AttentionFormats
from .functional.norm import NormFormats, SoftmaxFormats
from .functional.pointwise import PointwiseFormats
from .functional.reduce import ReductionFormats
from .functional.rotation import Hadamard
from .instrument.recipe import _KINDS, GemmFormats, Recipe
from .mac import BlockMac, FusedMac, Quant, SplitMac
from .scaled import ScaledQuant

__all__ = ["uniform", "fp8", "mx"]

# The largest values of OCP's E4M3 and E5M2, keyed by their binaryK layouts
# (K, P, bias). OCP reserves codes at the top that the binaryK layouts count as
# finite, so its largest values are below the layouts' own max_finite.
_OCP_LARGEST = {(8, 4, 7): 448.0, (8, 3, 15): 57344.0}


def uniform(
    fmt: Number,
    *,
    acc: Number | None = None,
    rounding: RoundMode = RoundMode.RNE,
    kinds: Sequence[str] = ("linear", "conv"),
) -> Recipe:
    """Apply one format uniformly across every selected op kind.

    Every GEMM pass multiplies with ``SplitMac(fmt, acc, rounding=rounding)``
    and quantizes operands and output gradients with ``Quant(fmt, rounding)``,
    leaving biases and outputs unrounded. Non-GEMM kinds apply the same
    ``Quant`` to every slot: activations (``ActivationFormats.uniform``),
    pointwise ops and embeddings (``PointwiseFormats.uniform``), softmax,
    norms, and reductions (whose inner sums use the same ``SplitMac``), and
    attention (``AttentionFormats.uniform``).

    Args:
        fmt: Target simulated number format.
        acc: Accumulate format for reductions and GEMMs. Defaults to ``None``
            (accumulate in the carrier).
        rounding: Rounding mode applied everywhere. Defaults to
            ``RoundMode.RNE``.
        kinds: Op kinds to populate in the returned recipe. Any subset of
            ``linear``, ``conv``, ``matmul``, ``activation``, ``elementwise``,
            ``embedding``, ``softmax``, ``norm``, ``reduction``, and
            ``attention``. Defaults to ``("linear", "conv")``.

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import presets
        >>> recipe = presets.uniform(BinaryK(8, 4), acc=BinaryK(16, 11))
    """
    unknown = [k for k in kinds if k not in _KINDS]
    if unknown:
        raise ValueError(f"unknown kinds {unknown}: the kinds are {', '.join(_KINDS)}")
    quant = Quant(fmt, rounding)
    mac = SplitMac(fmt, acc, rounding=rounding)
    gf = GemmFormats.uniform(mac, quant)
    values = {
        "activation": ActivationFormats.uniform(quant),
        "elementwise": PointwiseFormats.uniform(quant),
        "embedding": PointwiseFormats.uniform(quant),
        "softmax": SoftmaxFormats.uniform(mac, quant),
        "norm": NormFormats.uniform(mac, quant),
        "reduction": ReductionFormats.uniform(mac, quant),
        "attention": AttentionFormats.uniform(mac, quant),
    }
    return Recipe(**{kind: values.get(kind, gf) for kind in kinds})


def _scaled_to_largest(fmt: Number) -> ScaledQuant:
    """A scaled quantizer for one of fp8's formats: OCP's layouts saturate and
    are scaled to OCP's largest values, any other format to its own."""
    if isinstance(fmt, BinaryK) and fmt.is_signed:
        largest = _OCP_LARGEST.get((fmt.K, fmt.P, fmt.bias))
        if largest is not None:
            # `domain=None` lets SAT_FINITE choose the finite domain, where
            # `replace` would otherwise keep the format's own
            saturating = replace(fmt, saturation=SaturationMode.SAT_FINITE, domain=None)
            return ScaledQuant(saturating, target=largest)
    return ScaledQuant(fmt)


def fp8(fwd: Number = E4M3, bwd: Number = E5M2, acc: Number | None = None) -> Recipe:
    """FP8 training recipe: E4M3 forward operands and E5M2 backward gradients, scaled per tensor.

    Forward operands are quantized to ``fwd`` and backward output gradients to
    ``bwd`` using per-tensor :class:`~mptorch.quant.ScaledQuant` (current
    scaling, as in Transformer Engine). For OCP's ``E4M3`` and ``E5M2``
    layouts, saturation is set to ``SaturationMode.SAT_FINITE`` and targets
    OCP's maxima (448 and 57344); other formats keep their own ``max_finite``
    and saturation mode.

    Because the product of two 8-bit floats is exact in the carrier, every
    GEMM pass runs ``FusedMac(acc)``—rounding once per step to ``acc``,
    matching FP8 tensor cores. Biases and outputs stay unrounded. Configures
    ``linear`` and ``conv`` kinds.

    Args:
        fwd: Forward operand format. Defaults to ``E4M3``.
        bwd: Backward output-gradient format. Defaults to ``E5M2``.
        acc: Accumulate format. Defaults to ``None`` (accumulate in the
            carrier, matching float32 tensor-core accumulation).

    Example::

        >>> from mptorch.quant import presets
        >>> recipe = presets.fp8().override("head", linear=None)
    """
    gf = GemmFormats.uniform(
        FusedMac(acc),
        _scaled_to_largest(fwd),
        grad_quant=_scaled_to_largest(bwd),
    )
    return Recipe(linear=gf, conv=gf)


def mx(
    fwd: BlockFormat = MXFP8_E4M3,
    bwd: BlockFormat = MXFP8_E5M2,
    acc: BinaryK | None = None,
    *,
    rounding: RoundMode = RoundMode.RNE,
    rotation: Hadamard | None = None,
) -> Recipe:
    """MX block-format training recipe for linear layers.

    The forward pass multiplies input and weight packed in ``fwd``. Both
    backward passes multiply the output gradient (packed in ``bwd``) by the
    weight or input (packed in ``fwd``), packing each operand along the
    contraction axis (see :func:`~mptorch.quant.block_gemm_formats`). Sets
    ``linear`` only, as convolutions have no block-format kernels.

    ``rotation`` applies a Walsh-Hadamard rotation to inputs and weights along
    the input-feature dimension before packing, and rotates gradients back
    (see :class:`~mptorch.quant.GemmFormats` and :doc:`/kernels/block`). On
    GPT-2 small over the first 32,768 WikiText-2 tokens, ``Hadamard(128)``
    reduces perplexity from 27.83 to 27.01 in MXFP8 E4M3 and from 123.2 to
    39.2 in MXFP4 E2M1 (vs. 26.76 in float32). It does not improve NVFP4.

    Args:
        fwd: Block format for inputs and weights. Defaults to ``MXFP8_E4M3``.
        bwd: Block format for output gradients. Defaults to ``MXFP8_E5M2``.
        acc: Accumulate format. Defaults to ``None`` (accumulate in the
            carrier).
        rounding: Rounding mode for the running sum. Defaults to
            ``RoundMode.RNE``.
        rotation: Optional Walsh-Hadamard rotation for forward operands.
            Defaults to ``None``.

    Example::

        >>> from mptorch.quant import Hadamard, presets
        >>> recipe = presets.mx(rotation=Hadamard(128))
    """
    return Recipe(
        linear=GemmFormats(
            fwd_mac=BlockMac(fwd, fwd, acc, rounding=rounding),
            igrad_mac=BlockMac(bwd, fwd, acc, rounding=rounding),
            wgrad_mac=BlockMac(bwd, fwd, acc, rounding=rounding),
            rotation=rotation,
        )
    )
