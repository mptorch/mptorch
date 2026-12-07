"""Format containers that configure quantized layers.

Both containers subclass ``nn.Module`` and hold optional callables. A ``None``
slot means that step uses standard PyTorch execution. A quantizer slot holds a
``Tensor -> Tensor`` callable applied to an operand or gradient before math
runs. A math slot holds a callable replacing one of the layer's GEMMs or
convolutions with custom arithmetic. The autograd ``Function`` reading the
container (``CustomArithLinear``, ``CustomArithConvNd``, or
``CustomArithMatmul``) determines the arguments passed to each math slot.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from torch import nn

from mptorch.number import Number

if TYPE_CHECKING:
    from ..functional.rotation import Hadamard
    from ..instrument.recipe import GemmFormats
    from ..mac import BlockQuant


class QAffineFormats(nn.Module):
    """Quantizers and custom math for an affine layer (Linear, Conv1d/2d/3d).

    Every slot is optional, and ``None`` uses standard PyTorch for that step.
    Quantization is opt-in per tensor and per pass: with an empty
    ``QAffineFormats()``, ``QLinear`` behaves identically to ``nn.Linear``.

    The forward pass quantizes the input, weight, and bias via their
    ``*_quant`` slots, then invokes ``fwd_math`` (or the standard PyTorch op).
    The backward pass quantizes the incoming gradient *separately* for the
    input-gradient GEMM (``igrad_quant``) and weight-gradient GEMM
    (``wgrad_quant``), since each may need a different format. It then invokes
    ``bwd_igrad_math`` and ``bwd_wgrad_math`` (or PyTorch defaults).

    Because this class subclasses ``nn.Module``, any ``nn.Module`` quantizer
    (such as a QAT observer with running statistics) is registered with the
    parent model and included in its ``state_dict``.

    The backward pass needs the quantized input (for the weight gradient) and
    quantized weight (for the input gradient) again. For each operand, the
    layer can either save a quantized copy or keep the raw operand and
    requantize it during the backward pass. Recomputing saves memory whenever
    the raw operand stays alive anyway: the weight always does, and an input
    does when its producer keeps its output (such as ReLU).

    The two ``recompute_*`` flags control this choice. ``None`` uses the layer
    default: recompute both for ``QConv1d/2d/3d``, and recompute only the
    weight for ``QLinear``. Gradients are bit-identical either way because
    stochastic rounding replays the same random generator state. See
    :doc:`/layers` ("What a layer keeps for backward") for when each choice
    saves memory.

    Args:
        weight_quant: Callable applied to the weight in the forward pass.
            Default: ``None``
        input_quant: Callable applied to the input in the forward pass.
            Default: ``None``
        bias_quant: Callable applied to the bias in the forward pass.
            Default: ``None``
        wgrad_quant: Callable applied to the output gradient before the
            weight-gradient GEMM. Default: ``None``
        igrad_quant: Callable applied to the output gradient before the
            input-gradient GEMM. Default: ``None``
        bgrad_quant: Callable applied to the output gradient before the
            bias-gradient sum. Default: ``None``
        fwd_math: Forward pass arithmetic callable. For Linear, called as
            ``fwd_math(q_input, q_weight, q_bias)``; for Conv, ``stride``,
            ``padding``, ``dilation``, ``groups``, and ``nd`` are also passed
            as keywords. Default: ``None``
        bwd_igrad_math: Input-gradient arithmetic callable:
            ``bwd_igrad_math(q_grad_output, q_weight)`` for Linear (Conv adds
            ``input_size`` and the convolution keywords). Default: ``None``
        bwd_wgrad_math: Weight-gradient arithmetic callable:
            ``bwd_wgrad_math(q_grad_output, q_input)`` for Linear (Conv adds
            ``weight_size`` and the convolution keywords). Default: ``None``
        recompute_input: If ``True``, keep the raw input and rerun
            ``input_quant`` during the backward pass instead of saving the
            quantized copy. ``None`` uses the layer default (``True`` for
            convolutions, ``False`` for ``QLinear``). Under ``None``, only
            stateless MPTorch quantizers are recomputed (non-in-place
            :class:`mptorch.quant.Quant`, :class:`mptorch.quant.ScaledQuant`,
            fake-quantizing :class:`mptorch.quant.BlockQuant`, or
            :class:`mptorch.quant.Quantizer` wrapping them); other callables
            keep saved copies so stateful observers are not updated twice.
            Setting ``True`` forces recomputation for any callable. Non-tensor
            results (packed block formats) are always kept saved.
            Default: ``None``
        recompute_weight: Same policy for the weight and ``weight_quant``.
            ``None`` defaults to ``True`` for every layer because the raw
            weight stays alive as the layer parameter. Default: ``None``
        compact_saved: If ``True``, a saved ``float32`` quantized operand whose
            format fits losslessly in ``float16`` or ``bfloat16`` is stored in
            that 16-bit dtype and widened back in backward, halving saved
            activation memory without changing any gradient word but a NaN's
            (whose payload PyTorch's 16-bit conversions drop).
            Default: ``True``

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QAffineFormats, QLinear, Quant, binaryK_gemm_formats
        >>> formats = binaryK_gemm_formats(mul_K=8, mul_P=4, accumulate_quant=False)
        >>> formats.input_quant = Quant(BinaryK(8, 4))
        >>> formats.weight_quant = Quant(BinaryK(8, 4))
        >>> layer = QLinear(256, 64, formats=formats)
        >>> plain = QLinear(256, 64, formats=QAffineFormats())   # as nn.Linear
    """

    #: The :class:`mptorch.quant.BlockQuant` of the weight, set by
    #: :func:`mptorch.quant.block_gemm_formats` so that
    #: :meth:`mptorch.quant.QLinear.freeze_packed_` knows which format to
    #: pack the weight in. It is a class attribute, so that other formats
    #: carry nothing.
    _block_weight: "BlockQuant | None" = None  # noqa: UP037

    #: The :class:`mptorch.quant.GemmFormats` that built this container, which
    #: :func:`mptorch.quant.profile` reports a layer's formats by, or ``None``
    #: for a container built otherwise. A class attribute, as above.
    _source: "GemmFormats | None" = None  # noqa: UP037

    #: The :class:`mptorch.quant.Hadamard` rotation of a ``GemmFormats`` with
    #: a ``rotation``, which wraps this container's operand slots and gradient
    #: hooks, and which :meth:`mptorch.quant.QPackedLinear.unfreeze_packed_`
    #: rotates a decoded weight back with. A class attribute, as above.
    _rotation: "Hadamard | None" = None  # noqa: UP037
    # A forward hook that leaves a wide fixed-point result in float64, which
    # `_hooks._with_output` runs and rounds when the container has an output
    # rounding (`_hooks._spec_matmul`); `None` on every other container.
    _wide_fwd: Callable | None = None

    def __init__(
        self,
        weight_quant: Callable | None = None,
        input_quant: Callable | None = None,
        bias_quant: Callable | None = None,
        wgrad_quant: Callable | None = None,
        igrad_quant: Callable | None = None,
        bgrad_quant: Callable | None = None,
        fwd_math: Callable | None = None,
        bwd_igrad_math: Callable | None = None,
        bwd_wgrad_math: Callable | None = None,
        recompute_input: bool | None = None,
        recompute_weight: bool | None = None,
        compact_saved: bool = True,
    ):
        super().__init__()

        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.bias_quant = bias_quant
        self.wgrad_quant = wgrad_quant
        self.igrad_quant = igrad_quant
        self.bgrad_quant = bgrad_quant

        self.fwd_math = fwd_math
        self.bwd_igrad_math = bwd_igrad_math
        self.bwd_wgrad_math = bwd_wgrad_math

        self.recompute_input = recompute_input
        self.recompute_weight = recompute_weight
        self.compact_saved = compact_saved


class QMatmulFormats(nn.Module):
    """Quantizers and custom math for a quantized matrix multiplication.

    :class:`QMatmul` and :func:`mptorch.quant.qmatmul` read this container.
    Its slots mirror :class:`QAffineFormats`, using ``a`` and ``b`` instead of
    input and weight because both operands play the same role. Separate
    gradient quantizers (``agrad_quant`` and ``bgrad_quant``) allow each
    gradient GEMM to use its own format. Every slot is optional and defaults to
    standard PyTorch; an empty ``QMatmulFormats()`` runs ``torch.matmul`` and
    its ordinary gradients.

    There is deliberately no ``output_quant`` slot. Rounding an op's result is
    an elementwise step that the caller can apply directly.

    Because this class subclasses ``nn.Module``, stateful quantizers (such as
    QAT observers) are registered in the parent model's ``state_dict``.

    The ``recompute_*`` flags work as in :class:`QAffineFormats`, keeping raw
    operands and requantizing them during the backward pass instead of saving
    quantized copies. Both default to saving copies because matmul operands are
    activations whose lifetime depends on the surrounding model.

    Args:
        a_quant: Callable applied to ``a`` in the forward pass.
            Default: ``None``
        b_quant: Callable applied to ``b`` in the forward pass.
            Default: ``None``
        agrad_quant: Callable applied to the output gradient before the
            gradient GEMM for ``a``. Default: ``None``
        bgrad_quant: Callable applied to the output gradient before the
            gradient GEMM for ``b``. Default: ``None``
        fwd_math: Forward pass arithmetic callable, ``fwd_math(q_a, q_b)``,
            computing ``a @ b``. Default: ``None``
        bwd_agrad_math: Arithmetic callable for the gradient of ``a``,
            ``bwd_agrad_math(q_grad, q_b)``, computing ``grad @ b^T``.
            Default: ``None``
        bwd_bgrad_math: Arithmetic callable for the gradient of ``b``,
            ``bwd_bgrad_math(q_grad, q_a)``, computing ``a^T @ grad``.
            Default: ``None``
        recompute_a: If ``True``, keep raw ``a`` and rerun ``a_quant`` during
            the backward pass. ``None`` keeps the quantized copy. Enable this
            when another op already retains ``a`` (such as attention softmax
            retaining probabilities that multiply ``V``). ``True`` forces
            recomputation for any callable, as in :class:`QAffineFormats`.
            Default: ``None``
        recompute_b: Same policy for ``b`` and ``b_quant``. Default: ``None``
        compact_saved: If ``True``, a saved ``float32`` quantized operand whose
            format fits losslessly in ``float16`` or ``bfloat16`` is stored in
            that 16-bit dtype and widened back in backward. Default: ``True``

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import QMatmul, Quant, SplitMac, matmul_formats
        >>> formats = matmul_formats(SplitMac(BinaryK(8, 4), BinaryK(16, 11)))
        >>> formats.a_quant = Quant(BinaryK(8, 4))
        >>> formats.b_quant = Quant(BinaryK(8, 4))
        >>> attn = QMatmul(formats)
    """

    #: The :class:`mptorch.quant.GemmFormats` that built this container, as
    #: for :class:`QAffineFormats`.
    _source: "GemmFormats | None" = None  # noqa: UP037

    #: The rotation of a ``GemmFormats`` with one, as for :class:`QAffineFormats`.
    _rotation: "Hadamard | None" = None  # noqa: UP037
    # A forward hook that leaves a wide fixed-point result in float64, which
    # `_hooks._with_output` runs and rounds when the container has an output
    # rounding (`_hooks._spec_matmul`); `None` on every other container.
    _wide_fwd: Callable | None = None

    def __init__(
        self,
        a_quant: Callable | None = None,
        b_quant: Callable | None = None,
        agrad_quant: Callable | None = None,
        bgrad_quant: Callable | None = None,
        fwd_math: Callable | None = None,
        bwd_agrad_math: Callable | None = None,
        bwd_bgrad_math: Callable | None = None,
        recompute_a: bool | None = None,
        recompute_b: bool | None = None,
        compact_saved: bool = True,
    ):
        super().__init__()

        self.a_quant = a_quant
        self.b_quant = b_quant
        self.agrad_quant = agrad_quant
        self.bgrad_quant = bgrad_quant

        self.fwd_math = fwd_math
        self.bwd_agrad_math = bwd_agrad_math
        self.bwd_bgrad_math = bwd_bgrad_math

        self.recompute_a = recompute_a
        self.recompute_b = recompute_b
        self.compact_saved = compact_saved


def _is_format_object(value: object) -> bool:
    """Whether ``value`` is an MPTorch format, MAC, or ``*Formats`` container."""
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return False
    if isinstance(value, QAffineFormats | QMatmulFormats | Number):
        return True
    cls = type(value)
    if not cls.__module__.startswith("mptorch."):
        return False
    return cls.__name__.endswith("Formats") or cls.__name__ in (
        "SplitMac",
        "FusedMac",
        "BlockMac",
        "Quant",
        "ScaledQuant",
        "BlockQuant",
        "Palette",
    )


def _reject_positional_formats(cls_name: str, values: tuple[tuple[str, object], ...]) -> None:
    """Raise a clear ``TypeError`` if a format object was passed positionally
    into a PyTorch constructor parameter (such as ``bias`` or ``inplace``)."""
    for param_name, val in values:
        if _is_format_object(val):
            raise TypeError(
                f"{cls_name} received {type(val).__name__} positionally for {param_name!r}; "
                "pass formats=... by keyword"
            )


def _reject_positional_formats_args(cls_name: str, args: tuple[object, ...]) -> None:
    """Raise a clear ``TypeError`` if any positional argument forwarded via
    ``*args`` is an MPTorch format object."""
    for i, val in enumerate(args):
        if _is_format_object(val):
            raise TypeError(
                f"{cls_name} received {type(val).__name__} as positional argument {i}; "
                "pass formats=... by keyword"
            )


def _resolve_affine_formats(formats: Any, kind: str) -> QAffineFormats:
    """Resolve ``formats`` for ``QLinear`` (``kind='affine'``) or ``QConv*d``
    (``kind='conv'``): ``None`` gives an empty container, ``QAffineFormats`` is
    kept as-is, and ``GemmFormats`` is converted into a fresh container."""
    if formats is None:
        return QAffineFormats()
    if isinstance(formats, QAffineFormats):
        return formats
    from ..instrument.recipe import GemmFormats

    if isinstance(formats, GemmFormats):
        return formats.affine() if kind == "affine" else formats.conv()
    raise TypeError(
        f"formats must be QAffineFormats, GemmFormats, or None, got {type(formats).__name__}"
    )
