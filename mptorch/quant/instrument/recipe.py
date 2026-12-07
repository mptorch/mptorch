"""Recipes: the formats each part of a model computes in, represented as one value.

A model is converted (:func:`mptorch.quant.convert`) from a recipe rather than layer by layer.
A recipe names the formats for each *kind* of computation, and rules override them for parts of
the model chosen by name, type, or predicate:

* :class:`GemmFormats` configures the three GEMM kinds: ``linear`` (a product with a weight, as
  in ``nn.Linear``), ``conv``, and ``matmul`` (a product of two activations). It holds operand
  and gradient quantizers, output rounding, and one MAC per pass. Calling
  :meth:`GemmFormats.affine`, :meth:`GemmFormats.conv`, or :meth:`GemmFormats.matmul` builds a
  fresh format container for a layer.
* :class:`~mptorch.quant.ActivationFormats` configures ``activation`` (GELU, SiLU, sigmoid,
  tanh, hardswish, hardsigmoid, ReLU). :class:`~mptorch.quant.PointwiseFormats` configures
  ``embedding`` and ``elementwise`` (additions, products, quotients, and other pointwise ops
  with an MPTorch twin, which only :func:`~mptorch.quant.simulate` reaches).
* :class:`~mptorch.quant.SoftmaxFormats` configures ``softmax``, and
  :class:`~mptorch.quant.NormFormats` configures ``norm`` (layer, RMS, group, and batch norms).
  :class:`~mptorch.quant.ReductionFormats` configures ``reduction`` (``torch.sum`` and
  ``torch.mean``, which only :func:`~mptorch.quant.simulate` reaches).
* :class:`~mptorch.quant.AttentionFormats` configures ``attention``
  (``F.scaled_dot_product_attention`` and the core of ``nn.MultiheadAttention``). It combines a
  :class:`GemmFormats` for each of its two products with softmax and pointwise formats.
* :class:`Rule` assigns formats to one or more kinds wherever its ``where`` matcher applies.
* :class:`Recipe` is an ordered sequence of rules where the last matching rule naming a kind
  wins. :meth:`Recipe.resolve` returns the formats a given module computes in.

Any kind omitted from a recipe, or explicitly set to ``None``, stays plain PyTorch.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from mptorch.number import BinaryK, BlockFormat, FixedPoint, Number, OCPFloat, RoundMode, SuperFP

from .._labels import _fmt_label, _mac_label, _quant_label, _slot_label
from ..events import _CountedCall, _CountingQuant, _SiteTally
from ..factories._exact import exact_route, exact_runner, exact_runner_nd
from ..factories._hooks import (
    _block_linear_fwd,
    _block_linear_igrad,
    _block_linear_wgrad,
    _block_matmul_agrad,
    _block_matmul_bgrad,
    _block_matmul_fwd,
    _linear_fwd,
    _linear_igrad,
    _linear_wgrad,
    _matmul_agrad,
    _matmul_bgrad,
    _matmul_fwd,
    _spec_matmul,
    _with_output,
)
from ..factories.conv import _conv_formats, _plain_conv
from ..factories.matmul import block_matmul_formats
from ..functional.activation import ActivationFormats
from ..functional.attention import AttentionFormats
from ..functional.norm import NormFormats, SoftmaxFormats
from ..functional.pointwise import PointwiseFormats
from ..functional.reduce import ReductionFormats
from ..functional.rotation import Hadamard, _RotatedGrad, _RotatedQuant
from ..mac import (
    BlockMac,
    FusedMac,
    Palette,
    Quant,
    SplitMac,
    _as_quant,
    cast_quant,
    spec_for_block_mac,
    spec_for_mac,
)
from ..modules.format import QAffineFormats, QMatmulFormats
from ..modules.linear import CustomArithLinear
from ..modules.matmul import CustomArithMatmul
from ..ops._counted import _counted_parts, _counting_built
from ..ops._spec import _GemmSpec
from .palettes import _Palette, _palette_length, _PaletteAffineFormats, _PaletteMatmulFormats

if TYPE_CHECKING:
    from .conversion import ConvertReport

__all__ = ["GemmFormats", "Rule", "Recipe"]

# The kinds a recipe can give formats to, and the three GEMM kinds among them,
# which `gemm` (a shorthand, not a kind) names at once.
_KINDS = (
    "linear",
    "conv",
    "matmul",
    "elementwise",
    "activation",
    "embedding",
    "softmax",
    "norm",
    "reduction",
    "attention",
)
_GEMM_KINDS = ("linear", "conv", "matmul")

# The default of `GemmFormats.uniform`'s gradient arguments: the forward's.
_SAME: Any = object()

_QUANT_SLOTS = (
    "input_quant",
    "weight_quant",
    "bias_quant",
    "output_quant",
    "igrad_quant",
    "wgrad_quant",
    "bgrad_quant",
)
_MAC_SLOTS = ("fwd_mac", "igrad_mac", "wgrad_mac")

# Each container's gradient hooks and the Function's default for an empty one,
# in the order of its operand slots, which GemmFormats._rotated wraps.
_AFFINE_GRADS = (
    ("bwd_igrad_math", CustomArithLinear._default_bwd_igrad),
    ("bwd_wgrad_math", CustomArithLinear._default_bwd_wgrad),
)
_MATMUL_GRADS = (
    ("bwd_agrad_math", CustomArithMatmul._default_agrad),
    ("bwd_bgrad_math", CustomArithMatmul._default_bgrad),
)


def _as_mac(slot: object, name: str) -> Any:
    """A pass's mac as :class:`GemmFormats` keeps it, resolved once so that an
    error raises when the recipe is built rather than when a layer runs."""
    if slot is None:
        return None
    if isinstance(slot, BlockFormat):
        return BlockMac(slot)
    if isinstance(slot, Number):
        slot = SplitMac(slot, slot)
    if isinstance(slot, SplitMac | FusedMac):
        if name != "fwd_mac" and spec_for_mac(slot).mixed:
            raise ValueError(
                f"{name} holds a palette: a GemmFormats takes a palette in fwd_mac only, whose "
                "map gives each output neuron its entry, and gives each gradient pass one mac. "
                "Give this pass a single format (with GemmFormats.uniform, pass grad_mac=), or "
                "build the layer's formats with matmul_formats or conv_formats, which take a map "
                "per pass"
            )
        return slot
    if isinstance(slot, BlockMac):
        return slot
    raise TypeError(
        f"{name} takes a SplitMac, a FusedMac, a BlockMac or a format, got {type(slot).__name__}"
    )


def _as_output_quant(slot: object, fwd_mac: Any) -> Any:
    """``output_quant`` as :class:`GemmFormats` keeps it: one quantizer, or,
    with a palette ``fwd_mac``, a tuple of one per entry (a ``Palette`` of
    formats meaning ``Quant(fmt)`` each)."""
    if isinstance(slot, Palette):
        slot = tuple(slot)
    if not isinstance(slot, tuple | list):
        return _as_quant(slot, "output_quant")
    n = _palette_length(fwd_mac)
    if len(slot) != n:
        raise ValueError(
            f"output_quant gives {len(slot)} roundings, one per palette entry, and fwd_mac "
            + (f"has a palette of {n}" if n else "has no palette")
            + ": give one rounding per entry of fwd_mac's palette, or a single rounding"
        )
    return tuple(_as_quant(q, f"output_quant[{i}]") for i, q in enumerate(slot))


# A pass's counting (simulate(events=True)): the resolved GEMM of a mac,
# with its op replaced by the counted twin; None for a pass not counted.
_Count = Callable[[Any, "_GemmSpec | None"], "_GemmSpec | None"] | None


def _linear_pass(
    mac: Any,
    hook: Callable,
    block_hook: Callable,
    where: str,
    count: _Count = None,
    operands: tuple[Any, Any] = (None, None),
) -> Callable | None:
    """One Linear pass's hook: none without a mac (PyTorch's own product),
    ``block_hook`` over a ``BlockMac``'s GEMM and its two operands' quantizers,
    and ``hook`` over any other mac's resolved GEMM, which refuses a wide
    fixed-point result as a ``where`` pass (``_hooks._spec_matmul``). ``count``
    makes the GEMM's counting spec. ``operands`` are the quantizers of the
    GEMM's two operands, in its order, from which a fixed-point GEMM whose
    every step is exact takes the integer route (`_exact`); a counted pass
    keeps the kernel, which counts its steps."""
    if mac is None:
        return None
    if isinstance(mac, BlockMac):
        if count is not None:
            count(mac, None)
        return block_hook(spec_for_block_mac(mac), cast_quant(mac.a), cast_quant(mac.b))
    spec = spec_for_mac(mac)
    route = None
    if count is not None:
        spec = count(mac, spec)
    else:
        route = exact_route(mac, *operands)
    assert spec is not None
    return hook(_spec_matmul(spec, exact_runner(route), where))


def _matmul_pass(
    mac: Any,
    hook: Callable,
    block_hook: Callable,
    where: str,
    count: _Count = None,
    operands: tuple[Any, Any] = (None, None),
) -> Callable | None:
    """One matmul pass's hook, as :func:`_linear_pass` builds a Linear one."""
    if mac is None:
        return None
    if isinstance(mac, BlockMac):
        if count is not None:
            count(mac, None)
        return block_hook(mac)
    spec = spec_for_mac(mac)
    route = None
    if count is not None:
        spec = count(mac, spec)
    else:
        route = exact_route(mac, *operands)
    assert spec is not None
    return hook(_spec_matmul(spec, exact_runner_nd(route), where))


def _wide_forward(
    mac: Any,
    hook: Callable,
    runner_for: Callable,
    count: _Count = None,
    operands: tuple[Any, Any] = (None, None),
) -> Callable | None:
    """The forward hook that leaves a wide fixed-point result in float64, for
    the container's ``_wide_fwd``, or ``None`` when ``mac``'s result is never
    wide. ``runner_for`` gives the runner for a route (`_exact`'s
    ``exact_runner`` or ``exact_runner_nd``), as :func:`_linear_pass` uses
    ``operands``."""
    if not isinstance(mac, SplitMac | FusedMac):
        return None
    spec = spec_for_mac(mac)
    if not spec.wide:
        return None
    route = None
    if count is not None:
        spec = count(mac, spec)
    else:
        route = exact_route(mac, *operands)
    return hook(partial(runner_for(route), spec))


# --- counting (simulate(events=True)) ------------------------------------------

_PASSES = ("fwd", "igrad", "wgrad")
# Each quantizer slot's pass in a counting container's report.
_SLOT_PASS = {
    "input_quant": "fwd",
    "weight_quant": "fwd",
    "bias_quant": "fwd",
    "output_quant": "fwd",
    "igrad_quant": "igrad",
    "wgrad_quant": "wgrad",
    "bgrad_quant": "bgrad",
}


def _role_labels(mac: Any) -> tuple[str, str, str]:
    """The format of each of a single-format mac's roles (mul, acc, outer),
    or "" for a role it does not round."""
    if isinstance(mac, SplitMac):
        mul, acc = _slot_label(mac.mul), ("" if mac.acc is None else _slot_label(mac.acc))
    else:
        mul, acc = "", ("" if mac.fma is None else _slot_label(mac.fma))
    return mul, acc, ("" if mac.outer is None else _fmt_label(mac.outer))


def _uncounted_reason(mac: Any) -> str:
    """Why a mac's GEMM has no counted twin."""
    if isinstance(mac, BlockMac):
        return "a block GEMM"
    if _palette_length(mac):
        return "a palette mac"
    if mac.carrier_rounding is RoundMode.RO:
        return "a carrier step rounded to odd"
    return "a cross-family mac"


def _counting(tally: Any, pass_: str) -> _Count:
    """``pass_``'s counting into ``tally``, or ``None`` without a tally."""
    if tally is None:
        return None

    def count(mac: Any, spec: _GemmSpec | None) -> _GemmSpec | None:
        parts = None if spec is None else _counted_parts(spec)
        if parts is None:
            tally.gap(pass_, "mac", _uncounted_reason(mac))
            return spec
        if not _counting_built():
            tally.gap(pass_, "mac", "built without MPTORCH_COUNTING=1")
            return spec
        assert spec is not None  # parts came from it
        (op, tail), conv = parts
        return spec._replace(op=_CountedCall(op, tail, conv, tally, pass_, _role_labels(mac)))

    return count


def _counting_quant(q: Any, tally: Any, slot: str, pass_: str | None = None) -> Any:
    """A quantizer slot's value, counting its casts into ``tally`` (under
    ``pass_``, or the GemmFormats slot's own) when it is a Quant of a family
    the recount reads; the value itself otherwise, and without a tally."""
    if tally is None or q is None:
        return q
    if pass_ is None:
        pass_ = _SLOT_PASS[slot]
    if (
        isinstance(q, Quant)
        and not q.inplace
        and isinstance(q.fmt, BinaryK | SuperFP | FixedPoint | OCPFloat)
    ):
        return _CountingQuant(q, tally, pass_, slot, _fmt_label(q.fmt))
    what = "an in-place Quant" if isinstance(q, Quant) else f"a {type(q).__name__}"
    tally.gap(pass_, slot, f"{what} quantizer")
    return q


@dataclass(frozen=True, kw_only=True)
class GemmFormats:
    """Formats of one GEMM-shaped layer: its quantizers and one MAC per pass.

    A :class:`Recipe` assigns this value to the ``linear``, ``conv``, and ``matmul`` kinds. It
    builds the format container read by :class:`~mptorch.quant.QLinear`, ``QConv1d/2d/3d``, or
    :class:`~mptorch.quant.QMatmul`. Calling :meth:`affine`, :meth:`conv`, or :meth:`matmul`
    returns a fresh container so no two layers share state.

    Each of the three passes (forward pass, input gradient, and weight gradient) runs in its own
    MAC, or in PyTorch arithmetic when its MAC is ``None``. A MAC slot accepts a
    :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
    :class:`~mptorch.quant.BlockMac`, a :class:`~mptorch.Number` (equivalent to
    ``SplitMac(fmt, fmt)``), or a :class:`~mptorch.BlockFormat` (equivalent to
    ``BlockMac(fmt)``). A ``BlockMac`` pairs the pass's two operands in order:
    ``(input, weight)``, ``(gradient, weight)``, and ``(gradient, input)`` for affine layers, or
    ``(a, b)``, ``(grad, b)``, and ``(a, grad)`` for matmul.

    ``fwd_mac`` may hold a :class:`~mptorch.quant.Palette`. Each output neuron, output channel,
    or output column then runs in the palette entry selected by the layer's map.
    ``output_quant`` may also provide one quantizer per entry as a tuple (or a ``Palette`` of
    formats, meaning ``Quant(fmt)`` each). Set maps with :func:`~mptorch.quant.set_palette_maps_`
    after conversion or simulation; until then, every output uses entry 0. Backward pass MACs
    take a single format each.

    The quantizer slots match :class:`~mptorch.quant.QAffineFormats`, plus ``output_quant`` to
    round the forward pass result after bias addition with a straight-through gradient. Each slot
    accepts a :class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`,
    :class:`~mptorch.quant.BlockQuant`, a format (``Quant(fmt)`` or ``BlockQuant(fmt)``), or any
    stateless callable. ``nn.Module`` instances are rejected because matched layers would share
    their state. For matmul, ``input_quant`` and ``weight_quant`` apply to ``a`` and ``b``,
    ``igrad_quant`` and ``wgrad_quant`` apply to their gradients, bias slots are unused, and the
    recompute flags map to ``recompute_a`` and ``recompute_b``.

    ``rotation`` rotates both forward pass operands along ``K`` before quantization and rotates
    each gradient back, preserving exact-arithmetic equivalence. This benefits MX block formats
    rather than NVFP4 (see :doc:`/kernels/block`). Backward passes multiply the rotated operands.
    Convolutions do not support rotation.

    Args:
        input_quant: Forward input (or matmul ``a``) quantizer. Accepts a
            :class:`~mptorch.quant.Quant`, :class:`~mptorch.quant.ScaledQuant`,
            :class:`~mptorch.quant.BlockQuant`, a format (:class:`~mptorch.Number` or
            :class:`~mptorch.BlockFormat`), any stateless callable, or ``None``. Default: ``None``.
        weight_quant: Forward weight (or matmul ``b``) quantizer. Accepts the same types as
            ``input_quant``. Default: ``None``.
        bias_quant: Forward bias quantizer (unused for matmul). Accepts the same types as
            ``input_quant``. Default: ``None``.
        output_quant: Forward output quantizer applied after bias addition. Accepts the same
            types as ``input_quant``, or with a palette ``fwd_mac``, a tuple of one quantizer
            per palette entry (or a :class:`~mptorch.quant.Palette` of formats). Default:
            ``None``.
        fwd_mac: Forward pass MAC arithmetic. Accepts a :class:`~mptorch.quant.SplitMac`,
            :class:`~mptorch.quant.FusedMac`, :class:`~mptorch.quant.BlockMac`, a format
            (:class:`~mptorch.Number` or :class:`~mptorch.BlockFormat`), a palette MAC, or
            ``None`` for PyTorch arithmetic. Default: ``None``.
        igrad_mac: Input-gradient (or matmul ``a``-gradient) pass MAC arithmetic. Accepts the
            same non-palette types as ``fwd_mac``, or ``None`` for PyTorch arithmetic. Default:
            ``None``.
        wgrad_mac: Weight-gradient (or matmul ``b``-gradient) pass MAC arithmetic. Accepts the
            same non-palette types as ``fwd_mac``, or ``None`` for PyTorch arithmetic. Default:
            ``None``.
        igrad_quant: Output-gradient quantizer for the input-gradient (or ``a``-gradient) pass.
            Accepts the same types as ``input_quant``. Default: ``None``.
        wgrad_quant: Output-gradient quantizer for the weight-gradient (or ``b``-gradient) pass.
            Accepts the same types as ``input_quant``. Default: ``None``.
        bgrad_quant: Output-gradient quantizer for the bias-gradient pass (unused for matmul).
            Accepts the same types as ``input_quant``. Default: ``None``.
        recompute_input: Whether to re-quantize the saved input (or ``a``) during the backward
            pass, as in :class:`~mptorch.quant.QAffineFormats`. Default: ``None``.
        recompute_weight: Whether to re-quantize the saved weight (or ``b``) during the backward
            pass, as in :class:`~mptorch.quant.QAffineFormats`. Default: ``None``.
        compact_saved: If ``True``, store saved ``float32`` quantized operands in ``float16`` or
            ``bfloat16`` when their format fits losslessly, widening back in backward.
            Default: ``True``.
        rotation: Hadamard rotation applied to forward pass operands along ``K`` and inverted on
            gradients. Default: ``None``.

    Raises:
        TypeError: If a slot has an unsupported type or a quantizer slot receives an
            ``nn.Module``.
        ValueError: If a gradient pass MAC holds a palette, if ``output_quant`` has a tuple
            length different from the palette size of ``fwd_mac``, or if resolving a MAC fails.

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import GemmFormats, QLinear, Quant, SplitMac
        >>> p8 = BinaryK(8, 4)
        >>> gf = GemmFormats.uniform(SplitMac(p8, BinaryK(16, 11)), Quant(p8))
        >>> layer = QLinear(32, 8, formats=gf.affine())
    """

    input_quant: Any = None
    weight_quant: Any = None
    bias_quant: Any = None
    output_quant: Any = None
    fwd_mac: Any = None
    igrad_mac: Any = None
    wgrad_mac: Any = None
    igrad_quant: Any = None
    wgrad_quant: Any = None
    bgrad_quant: Any = None
    recompute_input: bool | None = None
    recompute_weight: bool | None = None
    compact_saved: bool = True
    rotation: Hadamard | None = None

    def __post_init__(self) -> None:
        for name in _MAC_SLOTS:
            object.__setattr__(self, name, _as_mac(getattr(self, name), name))
        for name in _QUANT_SLOTS:
            value = getattr(self, name)
            if name == "output_quant":
                value = _as_output_quant(value, self.fwd_mac)
            else:
                value = _as_quant(value, name)
            object.__setattr__(self, name, value)
        for name in ("recompute_input", "recompute_weight"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} is True, False or None, got {getattr(self, name)!r}")
        if not isinstance(self.compact_saved, bool):
            raise TypeError(f"compact_saved is True or False, got {self.compact_saved!r}")
        if self.rotation is not None and not isinstance(self.rotation, Hadamard):
            raise TypeError(f"rotation is a Hadamard or None, got {self.rotation!r}")

    @classmethod
    def uniform(
        cls, mac: Any, quant: Any = None, *, grad_mac: Any = _SAME, grad_quant: Any = _SAME
    ) -> GemmFormats:
        """Build a :class:`GemmFormats` using ``mac`` for every pass and ``quant`` for operands.

        Bias, bias gradient, and output are left unrounded.

        Args:
            mac: Forward pass MAC arithmetic (and default for backward passes). Accepts a
                :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
                :class:`~mptorch.quant.BlockMac`, a format, a palette MAC, or ``None``.
            quant: Quantizer for forward operands (and default for output gradients). Accepts
                a quantizer object, a format, a stateless callable, or ``None``. Default:
                ``None``.
            grad_mac: MAC arithmetic for ``igrad_mac`` and ``wgrad_mac``. Accepts any
                non-palette MAC type or ``None``. Defaults to ``mac``.
            grad_quant: Quantizer for ``igrad_quant`` and ``wgrad_quant``. Accepts the same
                types as ``quant``. Defaults to ``quant``.
        """
        grad_mac = mac if grad_mac is _SAME else grad_mac
        grad_quant = quant if grad_quant is _SAME else grad_quant
        return cls(
            input_quant=quant,
            weight_quant=quant,
            fwd_mac=mac,
            igrad_mac=grad_mac,
            wgrad_mac=grad_mac,
            igrad_quant=grad_quant,
            wgrad_quant=grad_quant,
        )

    @property
    def palette(self) -> int:
        """Number of entries in the palette of ``fwd_mac``, or ``0`` if none."""
        return _palette_length(self.fwd_mac)

    @property
    def _has_block_mac(self) -> bool:
        """Whether a pass multiplies block formats, which no convolution does."""
        return any(isinstance(getattr(self, name), BlockMac) for name in _MAC_SLOTS)

    def _affine_slots(
        self, formats: QAffineFormats, tally: _SiteTally | None = None
    ) -> QAffineFormats:
        formats.input_quant = _counting_quant(self.input_quant, tally, "input_quant")
        formats.weight_quant = _counting_quant(self.weight_quant, tally, "weight_quant")
        formats.bias_quant = _counting_quant(self.bias_quant, tally, "bias_quant")
        formats.igrad_quant = _counting_quant(self.igrad_quant, tally, "igrad_quant")
        formats.wgrad_quant = _counting_quant(self.wgrad_quant, tally, "wgrad_quant")
        formats.bgrad_quant = _counting_quant(self.bgrad_quant, tally, "bgrad_quant")
        formats.recompute_input = self.recompute_input
        formats.recompute_weight = self.recompute_weight
        formats.compact_saved = self.compact_saved
        formats._source = self
        return self._rotated(formats, ("input_quant", "weight_quant"), _AFFINE_GRADS)

    def _rotated[FormatsT: (QAffineFormats, QMatmulFormats)](
        self, formats: FormatsT, slots: tuple[str, str], grads: tuple[tuple[str, Callable], ...]
    ) -> FormatsT:
        """``formats`` with its two operand slots rotating along K first, and
        each gradient hook (or the Function's default, for an empty one)
        rotating its result back; ``formats`` as it is without a rotation.
        The second operand is a matmul's ``b`` (dimension -2) when ``grads``
        names ``bwd_bgrad_math``, and a Linear's weight (dimension -1)
        otherwise."""
        if self.rotation is None:
            return formats
        rotation, b_dim = self.rotation, -2 if grads[1][0] == "bwd_bgrad_math" else -1
        for slot, dim in zip(slots, (-1, b_dim), strict=True):
            setattr(formats, slot, _RotatedQuant(rotation, getattr(formats, slot), dim))
        for (hook, default), dim in zip(grads, (-1, b_dim), strict=True):
            setattr(formats, hook, _RotatedGrad(rotation, getattr(formats, hook) or default, dim))
        formats._rotation = rotation
        return formats

    def affine(self, *, _tally: Any = None) -> QAffineFormats:
        """Build a new :class:`~mptorch.quant.QAffineFormats` for a linear layer.

        When ``fwd_mac`` holds a palette, the container stores the layer's map (``None`` until
        :func:`~mptorch.quant.set_palette_maps_` sets it). Its forward pass computes each output
        neuron in its mapped entry and rounds it with that entry's ``output_quant``. Passing
        ``_tally`` (used internally by ``simulate(..., events=True)``) builds a counting
        container.
        """
        fwd_count, igrad_count, wgrad_count = (_counting(_tally, p) for p in _PASSES)
        # each pass's two operands, in its GEMM's order: x @ w^T, g @ w, g^T @ x
        fwd_ops = (self.input_quant, self.weight_quant)
        igrad = _linear_pass(
            self.igrad_mac,
            _linear_igrad,
            _block_linear_igrad,
            "gradient",
            igrad_count,
            (self.igrad_quant, self.weight_quant),
        )
        wgrad = _linear_pass(
            self.wgrad_mac,
            _linear_wgrad,
            _block_linear_wgrad,
            "gradient",
            wgrad_count,
            (self.wgrad_quant, self.input_quant),
        )
        if self.palette:
            if _tally is not None:
                _tally.gap("fwd", "mac", "a palette mac")
            palette = _Palette("linear", self.fwd_mac, self.output_quant)
            hooks = {"bwd_igrad_math": igrad, "bwd_wgrad_math": wgrad}
            return self._affine_slots(_PaletteAffineFormats(palette, **hooks), _tally)
        formats = QAffineFormats(
            fwd_math=_linear_pass(
                self.fwd_mac, _linear_fwd, _block_linear_fwd, "forward", fwd_count, fwd_ops
            ),
            bwd_igrad_math=igrad,
            bwd_wgrad_math=wgrad,
        )
        formats._wide_fwd = _wide_forward(
            self.fwd_mac, _linear_fwd, exact_runner, fwd_count, fwd_ops
        )
        if isinstance(self.fwd_mac, BlockMac):
            # the weight's quantizer, which QLinear.freeze_packed_ packs a frozen weight with
            formats._block_weight = cast_quant(self.fwd_mac.b)
        if self.output_quant is not None:
            output = _counting_quant(self.output_quant, _tally, "output_quant")
            _with_output(formats, output, F.linear)
        return self._affine_slots(formats, _tally)

    def conv(self, *, _tally: Any = None) -> QAffineFormats:
        """Build a new :class:`~mptorch.quant.QAffineFormats` for ``QConv1d/2d/3d``.

        ``_tally`` behaves as in :meth:`affine`.

        Raises:
            TypeError: If any pass uses a ``BlockMac`` or if ``rotation`` is set, since
                convolutions support neither.
        """
        if self._has_block_mac:
            raise TypeError(
                "a convolution has no block-format arithmetic: give BlockMac formats to the "
                "linear and matmul kinds only"
            )
        if self.rotation is not None:
            raise TypeError(
                "a convolution takes no rotation: its reduction axis is its input channels times "
                "its kernel taps, which its kernels gather; give rotation to the linear and "
                "matmul kinds only"
            )
        specs = []
        for m, pass_ in zip((self.fwd_mac, self.igrad_mac, self.wgrad_mac), _PASSES, strict=True):
            count = _counting(_tally, pass_)
            spec = None if m is None else spec_for_mac(m)
            if spec is not None and count is not None and not (pass_ == "fwd" and self.palette):
                spec = count(m, spec)
            specs.append(spec)
        fwd, igrad, wgrad = specs
        if self.palette:
            if _tally is not None:
                _tally.gap("fwd", "mac", "a palette mac")
            grads = _conv_formats(None, igrad, wgrad)
            palette = _Palette("conv", self.fwd_mac, self.output_quant)
            formats = _PaletteAffineFormats(
                palette, bwd_igrad_math=grads.bwd_igrad_math, bwd_wgrad_math=grads.bwd_wgrad_math
            )
            return self._affine_slots(formats, _tally)
        formats = _conv_formats(fwd, igrad, wgrad)
        if self.output_quant is not None:
            output = _counting_quant(self.output_quant, _tally, "output_quant")
            _with_output(formats, output, _plain_conv)
        return self._affine_slots(formats, _tally)

    def matmul(self, *, _tally: Any = None) -> QMatmulFormats:
        """Build a new :class:`~mptorch.quant.QMatmulFormats` for :class:`~mptorch.quant.QMatmul`.

        ``_tally`` behaves as in :meth:`affine`. When all three passes use ``BlockMac``
        instances, this returns the container built by
        :func:`~mptorch.quant.block_matmul_formats`, which packs square-tiled operands once and
        reuses them in the backward pass, with any quantizers set on this object applied on top.
        """
        macs = (self.fwd_mac, self.igrad_mac, self.wgrad_mac)
        fwd_count, igrad_count, wgrad_count = (_counting(_tally, p) for p in _PASSES)
        # each pass's two operands, in its GEMM's order: a @ b, g @ b^T, a^T @ g
        fwd_ops = (self.input_quant, self.weight_quant)
        agrad_ops = (self.igrad_quant, self.weight_quant)
        bgrad_ops = (self.input_quant, self.wgrad_quant)
        if self.palette:
            if _tally is not None:
                _tally.gap("fwd", "mac", "a palette mac")
            formats = _PaletteMatmulFormats(
                _Palette("matmul", self.fwd_mac, self.output_quant),
                bwd_agrad_math=_matmul_pass(
                    macs[1], _matmul_agrad, _block_matmul_agrad, "gradient", igrad_count, agrad_ops
                ),
                bwd_bgrad_math=_matmul_pass(
                    macs[2], _matmul_bgrad, _block_matmul_bgrad, "gradient", wgrad_count, bgrad_ops
                ),
            )
        elif all(isinstance(m, BlockMac) for m in macs):
            if _tally is not None:
                for pass_ in _PASSES:
                    _tally.gap(pass_, "mac", "a block GEMM")
            formats = block_matmul_formats(macs[0], agrad_mac=macs[1], bgrad_mac=macs[2])
        else:
            formats = QMatmulFormats(
                fwd_math=_matmul_pass(
                    macs[0], _matmul_fwd, _block_matmul_fwd, "forward", fwd_count, fwd_ops
                ),
                bwd_agrad_math=_matmul_pass(
                    macs[1], _matmul_agrad, _block_matmul_agrad, "gradient", igrad_count, agrad_ops
                ),
                bwd_bgrad_math=_matmul_pass(
                    macs[2], _matmul_bgrad, _block_matmul_bgrad, "gradient", wgrad_count, bgrad_ops
                ),
            )
            formats._wide_fwd = _wide_forward(
                macs[0], _matmul_fwd, exact_runner_nd, fwd_count, fwd_ops
            )
        for slot, name, value in (
            ("a_quant", "input_quant", self.input_quant),
            ("b_quant", "weight_quant", self.weight_quant),
            ("agrad_quant", "igrad_quant", self.igrad_quant),
            ("bgrad_quant", "wgrad_quant", self.wgrad_quant),
        ):
            if value is not None:
                setattr(formats, slot, _counting_quant(value, _tally, name))
        formats.recompute_a = self.recompute_input
        formats.recompute_b = self.recompute_weight
        formats.compact_saved = self.compact_saved
        if self.output_quant is not None and not self.palette:
            output = _counting_quant(self.output_quant, _tally, "output_quant")
            _with_output(formats, output, torch.matmul)
        formats._source = self
        return self._rotated(formats, ("a_quant", "b_quant"), _MATMUL_GRADS)

    def label(self) -> str:
        """Return a one-line summary of the formats for reports.

        Lists the MAC (per pass if they differ) followed by configured quantizers, collapsing
        matching operand or gradient pairs into shared labels.
        """
        macs = [_mac_label(getattr(self, name)) for name in _MAC_SLOTS]
        if macs[1:] == macs[:1] * 2:
            parts = [f"mac {macs[0]}"]
        else:
            parts = [f"{p} {m}" for p, m in zip(("fwd", "igrad", "wgrad"), macs, strict=True)]
        slots = {name.removesuffix("_quant"): getattr(self, name) for name in _QUANT_SLOTS}
        for group, names in (("operands", ("input", "weight")), ("grads", ("igrad", "wgrad"))):
            first, second = (slots[n] for n in names)
            if first is not None and first == second:
                slots[group] = slots.pop(names[0])
                del slots[names[1]]
        if "operands" in slots and slots["operands"] == slots.get("grads"):
            slots["quant"] = slots.pop("operands")
            del slots["grads"]
        parts += [f"{n} {_quant_label(q)}" for n, q in slots.items() if q is not None]
        if self.rotation is not None:
            parts.append(f"rotation {self.rotation.label()}")
        return ", ".join(parts)


# --- rules and recipes ---------------------------------------------------------

# The formats each kind past the GEMMs takes.
_KIND_VALUES: dict[str, type] = {
    "activation": ActivationFormats,
    "elementwise": PointwiseFormats,
    "embedding": PointwiseFormats,
    "softmax": SoftmaxFormats,
    "norm": NormFormats,
    "reduction": ReductionFormats,
    "attention": AttentionFormats,
}

Where = str | type | tuple[type, ...] | Callable[[str, nn.Module], bool]


def _kinds(kinds: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """A rule's kinds as ``(kind, value)`` pairs, ``gemm`` expanded to the
    three GEMM kinds (a kind named as well keeps its own value)."""
    out: dict[str, Any] = {}
    if "gemm" in kinds:
        gemm = _checked_kind("gemm", kinds["gemm"])
        out.update(dict.fromkeys(_GEMM_KINDS, gemm))
    for kind, value in kinds.items():
        if kind == "gemm":
            continue
        if kind not in _KINDS:
            raise TypeError(
                f"a recipe has no kind {kind!r}: the kinds are {', '.join(_KINDS)}, "
                "and gemm sets the three GEMM kinds at once"
            )
        out[kind] = _checked_kind(kind, value)
    return tuple(out.items())


def _checked_kind(kind: str, value: Any) -> Any:
    expected = _KIND_VALUES.get(kind, GemmFormats)
    if value is not None and not isinstance(value, expected):
        raise TypeError(
            f"the {kind} kind takes {'an' if expected.__name__[0] in 'AEIOU' else 'a'} "
            f"{expected.__name__} or None, got {type(value).__name__}"
        )
    if kind == "embedding" and value is not None and value.carrier_rounding is RoundMode.RO:
        raise ValueError(
            "the embedding kind's carrier_rounding is RoundMode.RO: an embedding gathers its "
            "rows, which leaves no carrier step to round to odd -- use RoundMode.RNE"
        )
    if kind in ("conv", "gemm") and value is not None and value._has_block_mac:
        raise ValueError(
            f"{kind}= would give a BlockMac to convolutions, which have no block-format "
            "arithmetic: give it as linear= (and matmul=) instead"
        )
    return value


@dataclass(frozen=True)
class Rule:
    """Formats for one or more computation kinds wherever ``where`` matches.

    ``where`` selects modules using their qualified name from ``model.named_modules()``
    (``""`` is the root module) in one of three forms:

    * a glob string matched against the full name with :func:`fnmatch.fnmatchcase`, where ``*``
      matches any characters including dots (so ``"encoder.*"`` matches every module under
      ``encoder`` and ``"*"`` matches all modules);
    * a type, or a tuple of types, matched with ``isinstance``;
    * a predicate called as ``where(name, module)``.

    Each kind in ``kinds`` maps to its format object or ``None`` for plain PyTorch. Use
    :class:`GemmFormats` for ``linear``, ``conv``, and ``matmul`` (or ``gemm`` for all three),
    :class:`~mptorch.quant.ActivationFormats` for ``activation``, and
    :class:`~mptorch.quant.PointwiseFormats` for ``elementwise`` and ``embedding``. Use
    :class:`~mptorch.quant.SoftmaxFormats` for ``softmax``,
    :class:`~mptorch.quant.NormFormats` for ``norm``,
    :class:`~mptorch.quant.ReductionFormats` for ``reduction``, and
    :class:`~mptorch.quant.AttentionFormats` for ``attention``.

    Args:
        where: Module matcher as a glob string, a type or tuple of types, or a predicate
            ``(name, module) -> bool``.
        kinds: Mapping or iterable of ``(kind, formats)`` pairs assigning each kind its format
            value or ``None``. Default: ``()``.
        site: Optional call-site string (such as ``"matmul#0"``) restricting the rule to one
            call site inside a matched module, or ``None`` to match every site. Default:
            ``None``.

    Raises:
        TypeError: For an unknown kind, a format value of the wrong type, or an invalid
            ``where`` matcher.
        ValueError: For a ``BlockMac`` assigned to ``conv`` or ``gemm``, or ``RoundMode.RO``
            carrier rounding on ``embedding``.
    """

    where: Where
    kinds: Any = field(default=())
    site: Any = None

    def __post_init__(self) -> None:
        where = self.where
        if not (
            isinstance(where, str | type)
            or (isinstance(where, tuple) and all(isinstance(t, type) for t in where))
            or callable(where)
        ):
            raise TypeError(
                "where is a name glob, a type, a tuple of types or a predicate "
                f"(name, module) -> bool, got {type(where).__name__}"
            )
        pairs = self.kinds.items() if isinstance(self.kinds, Mapping) else self.kinds
        object.__setattr__(self, "kinds", _kinds(dict(pairs)))

    def matches(self, name: str, module: nn.Module, site: Any = None) -> bool:
        """Return whether this rule applies to ``module`` named ``name`` at ``site``.

        ``site`` is an optional call-site string (such as ``"matmul#0"``) or ``None``.
        """
        if self.site is not None and self.site != site:
            return False
        where = self.where
        if isinstance(where, str):
            return fnmatchcase(name, where)
        if isinstance(where, type | tuple):
            return isinstance(module, where)
        return bool(where(name, module))

    def get(self, kind: str) -> tuple[bool, Any]:
        """``(True, value)`` if this rule names ``kind``, else ``(False, None)``."""
        for k, v in self.kinds:
            if k == kind:
                return True, v
        return False, None


class Recipe:
    """Ordered collection of rules defining which formats each part of a model uses.

    ``Recipe(**kinds)`` sets default formats for every module across the named kinds
    (``linear``, ``conv``, ``matmul``, or ``gemm`` for all three, plus ``activation``,
    ``elementwise``, ``embedding``, ``softmax``, ``norm``, ``reduction``, and ``attention``).
    :meth:`override` appends a rule for matching modules. Rules are evaluated in order: the
    last matching rule naming a kind wins, while unnamed kinds keep earlier values. Any kind
    not named, or set to ``None``, remains plain PyTorch.

    A recipe is immutable: :meth:`override` and :meth:`attention_parts` return new recipes.
    The same recipe can convert multiple models because each layer receives a fresh format
    container.

    Args:
        rules: Positional tuple or list of :class:`Rule` objects applied after any keyword
            defaults. Default: ``()``.
        **kinds: Default format values (or ``None``) by kind name, applied to ``"*"``. Accepts
            the format class for each kind (such as :class:`GemmFormats` or
            :class:`~mptorch.quant.NormFormats`) or ``None``.

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import GemmFormats, Quant, Recipe, SplitMac
        >>> p8 = BinaryK(8, 4)
        >>> gf = GemmFormats.uniform(SplitMac(p8, BinaryK(16, 11)), Quant(p8))
        >>> recipe = Recipe(gemm=gf).override("classifier.*", linear=None)
    """

    __slots__ = ("rules",)
    rules: tuple[Rule, ...]

    def __init__(self, rules: tuple[Rule, ...] | list[Rule] = (), /, **kinds: Any):
        rules = tuple(rules)
        for rule in rules:
            if not isinstance(rule, Rule):
                raise TypeError(f"a Recipe's rules are Rule values, got {type(rule).__name__}")
        if kinds:
            rules = (Rule("*", kinds), *rules)
        object.__setattr__(self, "rules", rules)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a Recipe is immutable: override() returns a new one")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Recipe) and self.rules == other.rules

    def __hash__(self) -> int:
        return hash(self.rules)

    def __repr__(self) -> str:
        return f"Recipe({list(self.rules)!r})"

    def override(self, where: Where, *, site: Any = None, **kinds: Any) -> Recipe:
        """Return a new recipe with one additional rule overriding earlier rules.

        Args:
            where: Module matcher accepted by :class:`Rule`.
            site: Optional call-site string (such as ``"matmul#0"``) or ``None``.
            **kinds: Format objects (or ``None``) keyed by computation kind name.
        """
        return Recipe((*self.rules, Rule(where, kinds, site)))

    def attention_parts(self, where: Where, formats: AttentionFormats) -> Recipe:
        """Return a new recipe applying ``formats`` to attention at ``where`` regardless of form.

        Adds four rules covering both fused and eager attention implementations: the
        ``attention`` kind for ``F.scaled_dot_product_attention`` and
        ``nn.MultiheadAttention``, ``formats.qk`` at site ``"matmul#0"``, ``formats.softmax``
        for ``softmax``, and ``formats.pv`` at site ``"matmul#1"``. An SDPA model and its eager
        twin then produce bit-identical results (see :func:`~mptorch.quant.qattention` for
        exceptions).

        Raises:
            TypeError: If ``formats`` is not an :class:`~mptorch.quant.AttentionFormats`.
            ValueError: If ``formats.scores`` is set, because eager attention scales scores via
                a pointwise op that cannot be targeted separately from ``elementwise`` (use
                ``output_quant`` on ``qk`` or set the ``attention`` kind alone). Also raised if
                ``formats.flash`` is set, since separate eager calls cannot run as one flash
                loop.
        """
        if not isinstance(formats, AttentionFormats):
            raise TypeError(
                f"attention_parts takes an AttentionFormats, got {type(formats).__name__}"
            )
        if formats.scores is not None:
            raise ValueError(
                "attention_parts was given formats whose scores are rounded: an eager "
                "attention multiplies its scores by the scale in a pointwise op, which no "
                "rule reaches apart from the module's other pointwise ops -- round the "
                "product with qk's output_quant instead, or give the attention kind alone"
            )
        if formats.flash is not None:
            raise ValueError(
                "attention_parts was given formats with a flash part: an eager attention's two "
                "products and its softmax are three calls, which no rule can run as one flash "
                "loop -- give the attention kind alone, to a model that calls SDPA"
            )
        return Recipe(
            (
                *self.rules,
                Rule(where, {"attention": formats}),
                Rule(where, {"matmul": formats.qk}, "matmul#0"),
                Rule(where, {"softmax": formats.softmax}),
                Rule(where, {"matmul": formats.pv}, "matmul#1"),
            )
        )

    def resolve(self, name: str, module: nn.Module, kind: str, site: Any = None) -> Any:
        """Resolve the format for ``module`` (named ``name``) for ``kind`` at ``site``.

        Returns the value from the last rule that matches and names ``kind``, or ``None`` if
        none matches. ``site`` is an optional call-site string or ``None``. Results are not
        cached because predicate matchers may inspect mutable module state.
        """
        if kind not in _KINDS:
            raise ValueError(f"a recipe has no kind {kind!r}: the kinds are {', '.join(_KINDS)}")
        for rule in reversed(self.rules):
            named, value = rule.get(kind)
            if named and rule.matches(name, module, site):
                return value
        return None

    def plan(self, model: nn.Module, **kwargs: Any) -> "ConvertReport":  # noqa: UP037
        """Return what :func:`mptorch.quant.convert_` would do to ``model`` without modifying it.

        Accepts the same keyword arguments as :func:`mptorch.quant.convert_`.
        """
        from .conversion import _plan  # imported here: conversion imports this module

        return _plan(model, self, **kwargs)
