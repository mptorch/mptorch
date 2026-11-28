"""Converting a model's layers to MPTorch counterparts from a recipe.

:func:`convert_` walks a model, resolves each layer's formats from the recipe, and switches
each matched layer to its MPTorch counterpart *in place*. An ``nn.Linear`` becomes a
:class:`~mptorch.quant.QLinear` and an ``nn.Conv2d`` becomes a :class:`~mptorch.quant.QConv2d`.
Each layer stays the same object with its class changed (as ``torch.nn.utils.parametrize``
does) and a new ``formats`` container attached. Parameters, buffers, hooks, and ``state_dict``
keys are unchanged, so an existing optimizer continues updating the model. :func:`convert`
operates on a deep copy instead, and :func:`unconvert_` restores the PyTorch classes.

Conversion is driven by a registry of exact classes, extensible via :func:`register`. Built-in
entries cover ``nn.Linear``, ``nn.Conv1d/2d/3d``, PyTorch activation modules (``nn.GELU``,
``nn.SiLU``, ``nn.Sigmoid``, ``nn.Tanh``, ``nn.Hardswish``, ``nn.Hardsigmoid``, ``nn.ReLU``),
``nn.Embedding``, ``nn.Softmax``, PyTorch norms (``nn.LayerNorm``, ``nn.RMSNorm``,
``nn.GroupNorm``, ``nn.BatchNorm1d/2d/3d``), and ``nn.MultiheadAttention``. For
``nn.MultiheadAttention``, projections follow the ``linear`` kind and the attention core
follows the ``attention`` kind.

Custom modules, such as a norm written from elementwise ops, can be registered with a simulated
forward pass via ``register(cls, kind=..., forward=...)``. Subclasses of registered classes
(such as modules wrapped by ``torch.nn.utils.parametrize``) are not converted because switching
their class would drop subclass behavior. They are reported as kept, or raise when
``strict=True``.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

from torch import nn
from torch.nn.utils import parametrize

from ..functional.activation import ActivationFormats
from ..functional.attention import AttentionFormats
from ..functional.norm import NormFormats, SoftmaxFormats
from ..functional.pointwise import PointwiseFormats
from ..modules.activation import QGELU, QHardsigmoid, QHardswish, QReLU, QSigmoid, QSiLU, QTanh
from ..modules.attention import MultiheadAttentionFormats, QMultiheadAttention
from ..modules.conv import QConv1d, QConv2d, QConv3d
from ..modules.embedding import QEmbedding
from ..modules.linear import QLinear, QPackedLinear, _switch_class
from ..modules.norm import (
    QBatchNorm1d,
    QBatchNorm2d,
    QBatchNorm3d,
    QGroupNorm,
    QLayerNorm,
    QRMSNorm,
    QSoftmax,
)
from .recipe import _GEMM_KINDS, _KINDS, GemmFormats, Recipe, Rule

__all__ = ["register", "convert_", "convert", "unconvert_", "ConvertReport", "ConvertRow"]


class _Entry(NamedTuple):
    cls: type
    kind: str
    qcls: type
    # the simulated forward of a class registered with one, which `simulate` runs too
    forward: Callable[..., Any] | None = None
    # the children the class computes itself, which a conversion leaves alone
    claims: tuple[str, ...] = ()


_REGISTRY: dict[type, _Entry] = {}

# How each kind's formats build the container its layer reads. An activation's
# and an embedding's formats are frozen values, which the layer reads as they are.
_CONTAINER: dict[str, Callable[[Any], Any]] = {
    "linear": GemmFormats.affine,
    "conv": GemmFormats.conv,
    "matmul": GemmFormats.matmul,
    "activation": lambda formats: formats,
    "embedding": lambda formats: formats,
    "softmax": lambda formats: formats,
    "norm": lambda formats: formats,
    "attention": lambda formats: formats,
}


def register(
    cls: type,
    *,
    kind: str,
    qcls: type | None = None,
    forward: Callable[..., Any] | None = None,
    claims: tuple[str, ...] = (),
) -> None:
    """Register an exact module class so :func:`convert_` converts it to MPTorch.

    Pass exactly one of ``qcls`` or ``forward``:

    * ``qcls`` must subclass ``cls`` and compute using ``self.formats``. For GEMM kinds,
      ``self.formats`` is the container built by :class:`GemmFormats`
      (:meth:`GemmFormats.affine`, :meth:`GemmFormats.conv`, or :meth:`GemmFormats.matmul`).
      For non-GEMM kinds, it is the format object itself:
      :class:`~mptorch.quant.ActivationFormats`, :class:`~mptorch.quant.PointwiseFormats`,
      :class:`~mptorch.quant.SoftmaxFormats`, :class:`~mptorch.quant.NormFormats`, or
      :class:`~mptorch.quant.AttentionFormats`. The built-in ``nn.MultiheadAttention`` entry
      resolves its projections too and receives a :class:`~mptorch.quant.QAttentionFormats`.
    * ``forward(module, formats, *args, **kwargs)`` runs the module's forward pass in MPTorch
      arithmetic using that container or format object. This supports custom classes such as
      Hugging Face's ``LlamaRMSNorm``::

          register(
              LlamaRMSNorm,
              kind="norm",
              forward=lambda m, f, x: qrmsnorm(
                  x, m.weight.shape, m.weight, m.variance_epsilon, f
              ),
          )

      Conversion switches the module to a generated subclass of ``cls`` that invokes ``forward``,
      and :func:`~mptorch.quant.simulate` runs it in place of the module's own forward pass.

    Conversion switches the module class, attaches ``formats``, and skips ``__init__``.
    Re-registering a class replaces its existing entry. Built-in entries cover ``nn.Linear``
    (``linear``), ``nn.Conv1d/2d/3d`` (``conv``), PyTorch activations (``activation``),
    ``nn.Embedding`` (``embedding``), ``nn.Softmax`` (``softmax``), PyTorch norms (``norm``),
    and ``nn.MultiheadAttention`` (``attention``, with ``linear`` projections).

    Args:
        cls: Exact module class to register.
        kind: Computation kind name (such as ``"linear"``, ``"conv"``, or ``"norm"``).
        qcls: Subclass of ``cls`` that computes using ``self.formats``. Mutually exclusive with
            ``forward``. Default: ``None``.
        forward: Callable ``(module, formats, *args, **kwargs)`` implementing the simulated
            forward pass. Mutually exclusive with ``qcls``. Default: ``None``.
        claims: Tuple of child attribute paths computed directly by the converted class (such as
            ``("out_proj",)`` on ``nn.MultiheadAttention``). Claimed children are left untouched
            and omitted from reports. Default: ``()``.

    Raises:
        ValueError: For an unknown kind, for ``elementwise`` or ``reduction`` (which have no
            module to convert and are reached only by :func:`~mptorch.quant.simulate`), or if
            both or neither of ``qcls`` and ``forward`` are provided.
        TypeError: If ``qcls`` does not subclass ``cls``, ``forward`` is not callable, or
            ``claims`` is not a tuple of non-empty strings.
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown kind {kind!r}: the kinds are {', '.join(_KINDS)}")
    if kind not in _CONTAINER:
        raise ValueError(
            f"no module converts to the {kind!r} kind, which only simulate reaches (a model's "
            f"arithmetic is not a module): the kinds a module converts to are "
            f"{', '.join(_CONTAINER)}"
        )
    if (qcls is None) == (forward is None):
        raise ValueError(
            "register takes exactly one of qcls (a class that computes through self.formats) "
            "and forward (the module's forward in mptorch's arithmetic)"
        )
    if forward is not None:
        if not (isinstance(cls, type) and callable(forward)):
            raise TypeError(f"forward must be callable, got {type(forward).__name__}")
        qcls = _forward_class(cls, forward)
    elif not (isinstance(cls, type) and isinstance(qcls, type) and issubclass(qcls, cls)):
        raise TypeError(
            f"qcls must be a subclass of cls, which a conversion switches the module's class "
            f"to: got {qcls!r} for {cls!r}"
        )
    if not (isinstance(claims, tuple) and all(isinstance(c, str) and c for c in claims)):
        raise TypeError(f"claims is a tuple of child names, got {claims!r}")
    assert qcls is not None
    _REGISTRY[cls] = _Entry(cls, kind, qcls, forward, claims)


def _forward_class(cls: type, forward: Callable[..., Any]) -> type:
    """The class a module registered with ``forward`` converts to: ``cls``
    with its forward replaced by ``forward(self, self.formats, ...)``."""

    def converted_forward(self, *args: Any, **kwargs: Any) -> Any:
        return forward(self, self.formats, *args, **kwargs)

    converted_forward.__doc__ = f"{cls.__name__}'s forward in the arithmetic of its formats."
    return type(
        f"Q{cls.__name__}",
        (cls,),
        {
            "forward": converted_forward,
            "_mptorch_owned": True,
            "__module__": cls.__module__,
            "__doc__": f"{cls.__name__}, computed by the forward registered for it.",
        },
    )


register(nn.Linear, kind="linear", qcls=QLinear)
register(nn.Conv1d, kind="conv", qcls=QConv1d)
register(nn.Conv2d, kind="conv", qcls=QConv2d)
register(nn.Conv3d, kind="conv", qcls=QConv3d)
register(nn.GELU, kind="activation", qcls=QGELU)
register(nn.SiLU, kind="activation", qcls=QSiLU)
register(nn.Sigmoid, kind="activation", qcls=QSigmoid)
register(nn.Tanh, kind="activation", qcls=QTanh)
register(nn.Hardswish, kind="activation", qcls=QHardswish)
register(nn.Hardsigmoid, kind="activation", qcls=QHardsigmoid)
register(nn.ReLU, kind="activation", qcls=QReLU)
register(nn.Embedding, kind="embedding", qcls=QEmbedding)
register(nn.Softmax, kind="softmax", qcls=QSoftmax)
register(nn.LayerNorm, kind="norm", qcls=QLayerNorm)
register(nn.RMSNorm, kind="norm", qcls=QRMSNorm)
register(nn.GroupNorm, kind="norm", qcls=QGroupNorm)
register(nn.BatchNorm1d, kind="norm", qcls=QBatchNorm1d)
register(nn.BatchNorm2d, kind="norm", qcls=QBatchNorm2d)
register(nn.BatchNorm3d, kind="norm", qcls=QBatchNorm3d)
register(nn.MultiheadAttention, kind="attention", qcls=QMultiheadAttention, claims=("out_proj",))


class ConvertRow(NamedTuple):
    """One module inspected during conversion: name, class, kind, resolved formats, and action."""

    name: str
    type: str
    kind: str
    formats: (
        GemmFormats
        | ActivationFormats
        | PointwiseFormats
        | SoftmaxFormats
        | NormFormats
        | AttentionFormats
        | MultiheadAttentionFormats
        | None
    )
    action: str


@dataclass(frozen=True)
class ConvertReport:
    """Summary of what :func:`convert_` did, or what :meth:`Recipe.plan` would do.

    Contains one row per module of a registered class (or subclass) in traversal order. Non-GEMM
    modules (activations, embeddings, softmaxes, norms) are omitted when no recipe rule names
    their kind, keeping GEMM-only reports focused. ``str(report)`` formats the report as a
    table.
    """

    rows: tuple[ConvertRow, ...]
    dry_run: bool = False

    @property
    def converted(self) -> tuple[ConvertRow, ...]:
        """Rows for modules that were converted (or scheduled to convert in a dry run)."""
        return tuple(r for r in self.rows if r.action in (_CONVERTED, _TO_CONVERT))

    @property
    def kept(self) -> tuple[ConvertRow, ...]:
        """Rows for modules left unchanged, each with the reason it was kept."""
        return tuple(r for r in self.rows if r.action not in (_CONVERTED, _TO_CONVERT))

    def __str__(self) -> str:
        header = ("module", "type", "kind", "formats", "action")
        body = [
            (
                r.name or "(model)",
                r.type,
                r.kind,
                "plain torch" if r.formats is None else r.formats.label(),
                r.action,
            )
            for r in self.rows
        ]
        # every column padded to its widest cell, except the last
        widths = [max(len(row[i]) for row in (header, *body)) for i in range(4)]
        lines = [
            "  ".join(c.ljust(w) for c, w in zip(row[:4], widths, strict=True)) + "  " + row[4]
            for row in (header, *body)
        ]
        verb = "to convert" if self.dry_run else "converted"
        lines.append(f"{len(self.converted)} {verb}, {len(self.kept)} kept")
        return "\n".join(lines)


_CONVERTED, _TO_CONVERT = "converted", "to convert"


class _Decision(NamedTuple):
    row: ConvertRow
    module: nn.Module
    entry: _Entry | None


def _children(module: nn.Module, path: str) -> list[nn.Module]:
    """The child at ``path`` (``"out_proj"``) and every module below it, or
    none if ``module`` has no such child."""
    try:
        child = module.get_submodule(path)
    except AttributeError:
        return []
    return list(child.modules())


def _registered_base(module: nn.Module) -> _Entry | None:
    """The entry of the nearest registered class ``module`` derives from."""
    for c in type(module).__mro__[1:]:
        entry = _REGISTRY.get(c)
        if entry is not None:
            return entry
    return None


def _skipped(skip: Any, name: str, module: nn.Module) -> bool:
    """Whether ``skip`` names the module: one ``where`` of a :class:`Rule`, or
    a list or tuple of them (a tuple of types is one ``where``)."""
    wheres = skip if isinstance(skip, list | tuple) and not _is_type_tuple(skip) else (skip,)
    return any(Rule(w).matches(name, module) for w in wheres)


def _is_type_tuple(value: Any) -> bool:
    """Whether ``value`` is a non-empty tuple of types, one ``where``."""
    return isinstance(value, tuple) and bool(value) and all(isinstance(v, type) for v in value)


def _decide(
    model: nn.Module, recipe: Recipe, kinds: Any, skip: Any
) -> tuple[list[_Decision], list[str]]:
    """Decide each module's fate, and list what ``strict=True`` refuses."""
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe, got {type(recipe).__name__}")
    if kinds is not None:
        unknown = [k for k in kinds if k not in _KINDS]
        if unknown:
            raise ValueError(f"unknown kinds {unknown}: the kinds are {', '.join(_KINDS)}")
    qclasses = {e.qcls: e for e in _REGISTRY.values()}
    named = {kind for rule in recipe.rules for kind, _ in rule.kinds}
    seen: dict[int, tuple[str, Any]] = {}
    decisions: list[_Decision] = []
    refused: list[str] = []
    claimed: set[int] = set()  # the children a registered parent computes itself
    for name, module in model.named_modules(remove_duplicate=False):
        if id(module) in claimed:
            continue
        entry = _REGISTRY.get(type(module))
        base = None if entry is not None else _registered_base(module)
        kind_entry = entry or base
        if kind_entry is None:
            continue
        for child in kind_entry.claims:
            claimed.update(id(m) for m in _children(module, child))
        # A class whose formats come from several kinds (nn.MultiheadAttention's
        # projections and core) resolves them itself, and is considered whenever
        # one of its kinds is: like a GEMM layer, it always has a row then.
        resolve = getattr(kind_entry.qcls, "_formats_from", None)
        own = getattr(kind_entry.qcls, "_formats_kinds", (kind_entry.kind,))
        if kinds is not None and not any(k in kinds for k in own):
            continue
        if not any(k in _GEMM_KINDS or k in named for k in own):
            continue
        if resolve is not None:
            gf = resolve(recipe, name, module, kinds)
        else:
            gf = recipe.resolve(name, module, kind_entry.kind)
        first = seen.get(id(module))
        if first is not None:
            if first[1] != gf:
                raise ValueError(
                    f"the module at {first[0]!r} is also at {name!r}, and the recipe gives the two "
                    "names different formats: a shared module converts once, so give both "
                    "names the same formats"
                )
            continue
        seen[id(module)] = (name, gf)
        type_name = type(module).__name__
        if entry is not None:
            if gf is None:
                action = "kept: the recipe gives it None"
            elif _skipped(skip, name, module):
                action = "kept: skipped"
            else:
                action = _CONVERTED
        elif type(module) in qclasses or isinstance(module, QPackedLinear):
            action = f"kept: already a {type_name}"
        else:
            why = (
                "parametrized"
                if parametrize.is_parametrized(module)
                else f"a subclass of {kind_entry.cls.__name__}"
            )
            action = f"kept: {why}, and only the exact class converts"
            if gf is not None and not _skipped(skip, name, module):
                refused.append(f"{name or '(model)'} ({type_name}, {why})")
        row = ConvertRow(name, type_name, kind_entry.kind, gf, action)
        decisions.append(_Decision(row, module, entry if action == _CONVERTED else None))
    return decisions, refused


def _plan(
    model: nn.Module, recipe: Recipe, *, kinds: Any = None, skip: Any = (), strict: bool = False
) -> ConvertReport:
    """:meth:`Recipe.plan`: the report of a conversion, with nothing converted."""
    decisions, _ = _decide(model, recipe, kinds, skip)
    rows = tuple(
        d.row._replace(action=_TO_CONVERT) if d.row.action == _CONVERTED else d.row
        for d in decisions
    )
    return ConvertReport(rows, dry_run=True)


def convert_(
    model: nn.Module,
    recipe: Recipe,
    *,
    kinds: Any = None,
    skip: Any = (),
    strict: bool = False,
) -> ConvertReport:
    """Convert a model's layers in place according to ``recipe``.

    Each module of a registered class (``nn.Linear``, ``nn.Conv1d/2d/3d``, PyTorch activations,
    ``nn.Embedding``, ``nn.Softmax``, PyTorch norms, ``nn.MultiheadAttention``, and any class
    added via :func:`register`) that receives formats from ``recipe`` becomes its MPTorch
    counterpart. The module stays the same object with its class switched and a fresh
    ``formats`` container attached. Linear and convolution layers receive containers built by
    :meth:`GemmFormats.affine` or :meth:`GemmFormats.conv`. Activations, embeddings, softmaxes,
    and norms receive the recipe format value directly, while ``nn.MultiheadAttention`` receives
    a :class:`~mptorch.quant.QAttentionFormats` built from its ``linear`` and ``attention``
    formats.

    Parameters, buffers, hooks, and ``state_dict`` keys are unchanged, so an optimizer created
    before conversion continues to work. A shared module reachable under multiple names is
    converted once. Save converted models via ``state_dict`` rather than ``pickle`` because
    format containers hold closures that ``recipe`` rebuilds.

    Args:
        model: Model or single layer to convert in place.
        recipe: Recipe specifying formats for each computation kind.
        kinds: Optional sequence or iterable of kind name strings to convert, or ``None`` to
            convert all kinds. Default: ``None``.
        skip: Modules to leave unchanged, given as any matcher accepted by :class:`Rule` (a
            name glob string, a type or tuple of types, or a predicate ``(name, module) ->
            bool``), or as a list or tuple of such matchers. Default: ``()``.
        strict: If ``True``, raise instead of reporting when ``recipe`` assigns formats to a
            non-convertible subclass (such as a parametrized module). Already-converted MPTorch
            layers are kept either way. Default: ``False``.

    Returns:
        Report listing which modules were converted and which were kept.

    Raises:
        ValueError: Under ``strict=True``, for a module that cannot be converted; for a shared
            module assigned different formats under two names; or for an unknown kind.

    Example::

        >>> from torch import nn
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import convert_, presets
        >>> model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
        >>> report = convert_(model, presets.uniform(BinaryK(8, 4)).override("2", linear=None))
        >>> [type(m).__name__ for m in model]
        ['QLinear', 'ReLU', 'Linear']
    """
    decisions, refused = _decide(model, recipe, kinds, skip)
    if strict and refused:
        raise ValueError(
            "the recipe gives formats to modules that cannot be converted, since only a "
            "registered class converts and these are subclasses: " + "; ".join(refused)
        )
    for d in decisions:
        if d.entry is not None:
            assert d.row.formats is not None  # only modules with formats convert
            if hasattr(d.entry.qcls, "_formats_from"):  # a value of several kinds' formats
                formats = cast(Any, d.row.formats).container()
            else:
                formats = _CONTAINER[d.entry.kind](d.row.formats)
            _switch_class(d.module, d.entry.qcls)
            d.module.formats = formats
    return ConvertReport(tuple(d.row for d in decisions))


def convert(model: nn.Module, recipe: Recipe, **kwargs: Any) -> tuple[nn.Module, ConvertReport]:
    """Run :func:`convert_` on a deep copy of ``model``, leaving the original unchanged.

    Tied weights remain tied because ``copy.deepcopy`` copies each shared tensor once. Accepts
    the same keyword arguments as :func:`convert_`.

    Returns:
        Pair of ``(converted_model, report)``.
    """
    copied = copy.deepcopy(model)
    return copied, convert_(copied, recipe, **kwargs)


def unconvert_(model: nn.Module) -> int:
    """Restore MPTorch layers in ``model`` back to their PyTorch classes in place.

    Every module whose exact class is a registered MPTorch class
    (:class:`~mptorch.quant.QLinear`, ``QConv1d/2d/3d``, activations,
    :class:`~mptorch.quant.QEmbedding`, :class:`~mptorch.quant.QSoftmax`, norms,
    :class:`~mptorch.quant.QMultiheadAttention`, and any class added with :func:`register`)
    reverts to its PyTorch class and has its ``formats`` attribute removed. Parameters and their
    values remain unchanged. Layers constructed directly as MPTorch modules are reverted as well.

    Returns:
        Number of modules restored to their PyTorch classes.

    Raises:
        TypeError: If the model contains a :class:`~mptorch.quant.QPackedLinear`, whose weight
            is stored as packed block codes; call ``unfreeze_packed_()`` first. No modules are
            modified when this raises.
    """
    back = {e.qcls: e.cls for e in _REGISTRY.values()}
    modules = list(model.modules())
    for m in modules:
        if isinstance(m, QPackedLinear):
            raise TypeError(
                "this model holds a frozen QPackedLinear, whose weight is block codes and not a "
                "float tensor: unfreeze_packed_() it before turning the model back"
            )
    count = 0
    for m in modules:
        cls = back.get(type(m))
        if cls is None:
            continue
        del m.formats
        _switch_class(m, cls)
        count += 1
    return count
