"""Simulating a model's arithmetic while it runs, without converting it: :func:`simulate`.

:func:`~mptorch.quant.convert_` gives MPTorch arithmetic to layers of registered classes by
switching their class. Many products in a model are not registered modules: eager attention
multiplies activations with ``torch.matmul``, GPT-2's ``Conv1D`` calls ``torch.addmm``, and
Swin calls ``F.linear`` directly on its ``qkv`` weight. :func:`simulate` (returning a
:class:`Simulation` context manager) reaches those calls too. While active, a torch function
mode intercepts model calls and routes each configured product through the same autograd
``Function`` and formats as a converted layer, producing bit-identical results on everything
both mechanisms cover.

Formats for each call come from the recipe, resolved under the innermost running module
(tracked via forward hooks) and the kind of operation:

* ``linear``: ``F.linear``, plus ``torch.addmm`` or ``torch.matmul`` whose right operand is a
  model parameter. It resolves under the innermost module if that module owns the parameter (as
  for a tied ``lm_head``), and otherwise under the owning module (as for Swin's ``qkv``).
* ``conv``: ``F.conv1d/2d/3d``, resolved in the same way as ``linear``.
* ``F.multi_head_attention_forward`` (used by ``nn.MultiheadAttention``): projections use the
  ``linear`` formats of their weight owners, and the core uses the ``attention`` kind, matching
  a converted :class:`~mptorch.quant.QMultiheadAttention`. Without an ``attention`` rule, the
  core stays in PyTorch and is reported; the mode keeps the module off its fast path (including
  compiled code).
* ``matmul``: a product of two activations (any non-parameter tensor; a view such as ``W.T``
  counts as an activation). It resolves under the innermost module at a *site*: ``"matmul#0"``
  for the first such product in a forward pass, ``"matmul#1"`` for the second, and so on,
  matched by the ``site`` field of :class:`~mptorch.quant.Rule`.

Non-GEMM kinds are intercepted only when a recipe rule names them, so GEMM-only recipes pay no
overhead and report nothing for them:

* ``activation``: ``F.gelu``, ``F.silu``, ``F.hardswish``, ``F.hardsigmoid``, ``F.relu``,
  ``torch.sigmoid``, and ``torch.tanh`` (including ``torch.`` and ``Tensor.`` spellings) under
  the innermost module. Calls with ``inplace=True`` compute out of place because rounded
  results are new tensors, while in-place methods such as ``Tensor.relu_`` pass through.
* ``elementwise``: additions, subtractions, products, and quotients (``+``, ``-``, ``*``,
  ``/``, ``torch.add``, etc.), plus square roots, reciprocal square roots, exponentials, and
  scalar powers under the innermost module. In-place forms and calls without float tensor
  operands (such as index arithmetic) pass through unrecorded.
* ``embedding``: ``F.embedding``, resolved under the weight's owning module like ``linear``.
* ``softmax``: ``F.softmax``, ``torch.softmax``, and ``Tensor.softmax``, preserving ``dtype``,
  under the innermost module.
* ``norm``: ``F.layer_norm``, ``F.rms_norm``, ``F.group_norm``, and ``F.batch_norm``, resolved
  under the weight owner (or innermost module if weightless). Custom norms registered via
  ``register(cls, kind="norm", forward=...)`` run as a whole: their internal calls pass
  through and the registered forward result replaces their output.
* ``reduction``: ``torch.sum`` and ``torch.mean`` (including ``Tensor.`` spellings) over a
  float tensor under the innermost module. Integer reductions pass through unrecorded.
* ``attention``: ``F.scaled_dot_product_attention`` under the innermost module, routed through
  :func:`~mptorch.quant.qattention`. Without an ``attention`` rule it is reported as not
  covered because its two products run inside that single call.

All routes and format containers are resolved and built when :class:`Simulation` is constructed,
so intercepted calls only look up their route. This lets Dynamo trace simulated calls cleanly
without building containers during tracing.
"""

import weakref
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from ..events import EventReport, _SiteTally
from ..events import _report as _event_report
from ._counting import _counting_formats
from ._handlers import _HANDLERS, _NAMES, _OPT_IN_HANDLERS, _OPT_IN_KINDS, SIMULATED, WHOLE
from .conversion import _REGISTRY
from .palettes import _PaletteMap
from .recipe import _GEMM_KINDS, Recipe

__all__ = ["simulate", "Simulation", "SimulateReport", "SimulateRow"]


class SimulateRow(NamedTuple):
    """One distinct call observed by :class:`Simulation`.

    Records the innermost module name (``""`` for the root model), resolved kind and site,
    function name, action taken, and format label.
    """

    scope: str
    kind: str
    site: str | None
    call: str
    action: str
    formats: str


@dataclass(frozen=True)
class SimulateReport:
    """Summary of calls observed by :class:`Simulation`, in order of first occurrence.

    ``str(report)`` renders the report as a table. Only eager calls are recorded because
    recording during Dynamo tracing forces recompilation on subsequent calls; run once without
    ``torch.compile`` to inspect the report.
    """

    rows: tuple[SimulateRow, ...]
    #: Palette layer maps as ``(name, is_set)`` pairs; unset maps compute every output in entry 0.
    palette_maps: tuple[tuple[str, bool], ...] = ()

    @property
    def simulated(self) -> tuple[SimulateRow, ...]:
        """Rows for calls executed in MPTorch arithmetic."""
        return tuple(r for r in self.rows if r.action == SIMULATED)

    @property
    def not_covered(self) -> tuple[SimulateRow, ...]:
        """Rows for calls :class:`Simulation` could not run in MPTorch; they ran in PyTorch."""
        return tuple(r for r in self.rows if r.action.startswith("not covered"))

    def __str__(self) -> str:
        header = ("module", "kind", "site", "call", "formats", "action")
        body = [
            (r.scope or "(model)", r.kind, r.site or "", r.call, r.formats, r.action)
            for r in self.rows
        ]
        widths = [max(len(row[i]) for row in (header, *body)) for i in range(5)]
        lines = [
            "  ".join(c.ljust(w) for c, w in zip(row[:5], widths, strict=True)) + "  " + row[5]
            for row in (header, *body)
        ]
        lines.append(
            f"{len(self.simulated)} simulated, {len(self.not_covered)} not covered, "
            f"{len(self.rows) - len(self.simulated) - len(self.not_covered)} left plain"
        )
        if self.palette_maps:
            maps = ", ".join(
                f"{n} ({'set' if is_set else 'unset: entry 0'})" for n, is_set in self.palette_maps
            )
            lines.append(f"palette maps: {maps}")
        return "\n".join(lines)


class _Route(NamedTuple):
    container: Any  # a GEMM kind's container, or another kind's frozen formats
    label: str


class _State:
    """Everything a call reads, built once from the model and the recipe."""

    def __init__(self, recipe: Recipe, model: nn.Module, strict: bool, events: bool = False):
        self.strict = strict
        # simulate(events=True)'s counts, by (module, kind, site): one counting
        # container per site, which counts into its tally
        self.tallies: dict[tuple[str, str, str | None], _SiteTally] = {}
        self.names: dict[int, str] = {}
        self.owners: dict[int, tuple[str, ...]] = {}
        self.owned: set[str] = set()
        # the modules whose registered forward replaces their own: name -> (forward,
        # its formats, kind, label, the module's class name)
        self.whole: dict[str, tuple[Any, Any, str, str, str]] = {}
        self.routes: dict[tuple[str, str, str | None], _Route | None] = {}
        self.covered: dict[str, set[str]] = {}  # each module's kinds with formats
        self.sites = {r.site for r in recipe.rules if r.site is not None}
        named = {kind for rule in recipe.rules for kind, _ in rule.kinds}
        opt_in = tuple(kind for kind in _OPT_IN_KINDS if kind in named)
        # whether a missing attention route means "plain" (the recipe names the
        # kind) or "not covered" (it does not), for nn.MultiheadAttention's core
        self.attention_named = "attention" in named
        self.handlers = dict(_HANDLERS)
        for kind in opt_in:
            self.handlers.update(_OPT_IN_HANDLERS[kind])
        # one [name, products of two activations so far, whether the frame is
        # inside the own forward of a module simulated whole] per module
        # running: kept on the stack, which is empty between calls, so that
        # Dynamo has no counter to guard on (a dict of counts made every call
        # recompile)
        self.stack: list[list] = []
        self.rows: dict[SimulateRow, None] = {}  # a dict keeps the order rows were seen in

        containers: dict[tuple, nn.Module] = {}
        first: dict[int, tuple[str, tuple]] = {}
        # a module reached under several names: each later name -> its first
        self.aliases: dict[str, str] = {}
        for name, module in model.named_modules(remove_duplicate=False):
            resolved = tuple(
                (kind, site, recipe.resolve(name, module, kind, site))
                for kind in _GEMM_KINDS
                for site in ((None, *self.sites) if kind == "matmul" else (None,))
            ) + tuple((kind, None, recipe.resolve(name, module, kind)) for kind in opt_in)
            seen = first.get(id(module))
            if seen is not None:
                if seen[1] != resolved:
                    raise ValueError(
                        f"the module at {seen[0]!r} is also at {name!r}, and the recipe gives the "
                        "two names different formats: give both names the same formats"
                    )
                self.aliases[name] = seen[0]
                continue
            first[id(module)] = (name, resolved)
            self.names[id(module)] = name
            if getattr(type(module), "_mptorch_owned", False):
                self.owned.add(name)
            for p in module.parameters(recurse=False):
                self.owners[id(p)] = (*self.owners.get(id(p), ()), name)
            for kind, site, gf in resolved:
                if gf is None:
                    continue
                self.covered.setdefault(name, set()).add(kind)
                if kind in _OPT_IN_KINDS:  # frozen formats, read as they are
                    value = gf
                    if events:  # or a counting copy (instrument/_counting.py)
                        tally = self.tallies.setdefault((name, kind, site), _SiteTally())
                        value = _counting_formats(gf, tally)
                    self.routes[(name, kind, site)] = _Route(value, gf.label())
                    continue
                # a palette's container holds its map, and a counting one its
                # site's counts, so each such route has its own
                key = (name, kind, site) if gf.palette or events else (id(gf), kind)
                if key not in containers:
                    build = {"linear": gf.affine, "conv": gf.conv, "matmul": gf.matmul}[kind]
                    if events:
                        tally = self.tallies.setdefault((name, kind, site), _SiteTally())
                        containers[key] = build(_tally=tally)
                    else:
                        containers[key] = build()
                self.routes[(name, kind, site)] = _Route(containers[key], gf.label())
            entry = _REGISTRY.get(type(module))
            if entry is not None and entry.forward is not None:
                route = self.routes.get((name, entry.kind, None))
                if route is not None:
                    cls = type(module).__name__
                    self.whole[name] = (
                        entry.forward,
                        route.container,
                        entry.kind,
                        route.label,
                        cls,
                    )

        for name, module in model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                for scope in (name, f"{name}.out_proj" if name else "out_proj"):
                    route = self.routes.get((scope, "linear", None))
                    if route is not None and isinstance(route.container, _PaletteMap):
                        raise ValueError(
                            f"the recipe gives {scope!r}, a projection of the "
                            "nn.MultiheadAttention at "
                            f"{name or '(the model)'!r}, a palette fwd_mac: its in-projection "
                            "packs the query's, the key's and the value's into one product, "
                            "whose width a map of output neurons does not follow. Give it a "
                            "single format"
                        )

    def record(self, scope: str, kind: str, site: str | None, call: Any, action: str, label=""):
        # Not while Dynamo traces: it guards on what it reads, and a report
        # that grew during the first compiled call made the second recompile.
        if not torch.compiler.is_compiling():
            name = call if isinstance(call, str) else _NAMES[call]
            self.rows[SimulateRow(scope, kind, site, name, action, label)] = None


class _Interceptor(TorchFunctionMode):
    """The mode a :class:`Simulation` enters. Its ``__enter__`` and
    ``__exit__`` are the default ones, which Dynamo traces."""

    def __init__(self, state: _State):
        super().__init__()
        self.state = state

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        handler = self.state.handlers.get(func)
        if handler is None or not self.state.stack:
            return func(*args, **kwargs)
        return handler(self.state, func, args, kwargs)


# --- the context ---------------------------------------------------------------------


class Simulation:
    """Context manager that executes ``model`` in the arithmetic of ``recipe`` while active.

    Usually constructed via :func:`simulate` (``with simulate(recipe, model) as sim:``), which
    leaves ``model`` unmodified and intercepts its calls. Configured products run through the
    same autograd ``Function`` as converted layers (``F.linear`` like
    :class:`~mptorch.quant.QLinear`, ``torch.matmul`` like :class:`~mptorch.quant.QMatmul`),
    while unconfigured ops run in PyTorch. On layers that :func:`~mptorch.quant.convert`
    handles, outputs are bit-identical to the converted model, including gradients and
    stochastic rounding. Functional products such as attention matmuls, GPT-2's ``Conv1D``,
    and Swin's ``F.linear`` calls are intercepted as well.

    When ``recipe`` names ``activation``, ``elementwise``, or ``embedding``, simulation also
    intercepts activations, pointwise arithmetic (residual sums, scalings, ``rsqrt``), and
    embeddings via the functional ops in :mod:`mptorch.quant`. Naming ``softmax``, ``norm``, or
    ``reduction`` intercepts softmaxes, norms, sums, and means as well. See the module
    documentation for how formats resolve by kind, innermost module, and call site.

    Model structure and recipe routes are resolved on construction. Modules added afterwards
    inherit the scope of the module calling them. Calls outside ``model`` and calls inside
    already-converted MPTorch layers pass through untouched. Call :meth:`report` to inspect
    observed calls.

    Under ``torch.compile``, compile the module returned by :meth:`wrap` or enter
    :class:`Simulation` outside the compiled call; entering inside compiled code raises. Each
    model can be simulated by one thread at a time.

    Args:
        recipe: Recipe defining formats for each computation kind.
        model: Model to simulate, or a ``torch.compile`` wrapper around one (resolved using the
            original module names).
        strict: If ``True``, raise instead of reporting when a call cannot be simulated inside a
            module that has formats for that kind (such as ``einsum`` or
            ``scaled_dot_product_attention`` for GEMM kinds, or in-place ops for opt-in kinds).
            Default: ``False``.
        events: If ``True``, count numeric events (:mod:`mptorch.quant.events`) by site, pass,
            and role, reported by :meth:`events`. Each simulated GEMM runs its counted twin and
            each ``Quant`` slot is recounted, including opt-in kinds. Requires a build with
            ``MPTORCH_COUNTING=1``, runs eagerly only, and allocates a container per site.
            Default: ``False``.

    Raises:
        ValueError: If a shared module reachable under two names receives different formats from
            ``recipe``, or if an ``nn.MultiheadAttention`` projection receives a palette MAC.

    Example::

        >>> import torch
        >>> from torch import nn
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import GemmFormats, Recipe, Simulation, SplitMac
        >>> model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
        >>> recipe = Recipe(linear=GemmFormats.uniform(SplitMac(BinaryK(8, 4), BinaryK(16, 11))))
        >>> with Simulation(recipe, model) as sim:
        ...     out = model(torch.randn(4, 8))
        >>> len(sim.report().simulated)
        2
    """

    # what a Simulation builds its state and its mode from; mptorch.quant.profile
    # counts the calls through subclasses of both
    _state_class: type[_State] = _State
    _mode_class: type[_Interceptor] = _Interceptor

    def __init__(
        self, recipe: Recipe, model: nn.Module, *, strict: bool = False, events: bool = False
    ):
        _outside_compile("made")
        if not isinstance(recipe, Recipe):
            raise TypeError(f"recipe must be a Recipe, got {type(recipe).__name__}")
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
        model = getattr(model, "_orig_mod", model)  # a torch.compile'd module's original
        self.model = model
        self._events = events
        self._state = (
            self._state_class(recipe, model, strict, events)
            if events
            else self._state_class(recipe, model, strict)
        )
        self._mode = self._mode_class(self._state)
        self._hooks: list[Any] = []
        self._users = 0

    def _install(self) -> None:
        if self._users == 0:
            state = self._state
            state.stack.clear()

            def post(module, args, output):
                state.stack.pop()  # returns None: a value would replace the output

            for module in self.model.modules():
                name = state.names[id(module)]
                self._hooks.append(module.register_forward_pre_hook(_push(state, name)))
                whole = state.whole.get(name)
                if whole is not None:  # before the pop, so that the module is still running
                    hook = _replace(state, name, whole)
                    self._hooks.append(module.register_forward_hook(hook, with_kwargs=True))
                self._hooks.append(module.register_forward_hook(post, always_call=True))
        self._users += 1

    def _release(self) -> None:
        self._users -= 1
        if self._users == 0:
            for h in self._hooks:
                h.remove()
            self._hooks.clear()

    def __enter__(self) -> Simulation:
        _outside_compile("entered")
        self._install()
        try:
            self._mode.__enter__()
        except BaseException:
            self._release()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            self._mode.__exit__(*exc)
        finally:
            self._release()

    def report(self) -> SimulateReport:
        """Return a :class:`SimulateReport` of calls observed so far."""
        from .palettes import _simulate_slots

        # the maps that are set, and the unset ones of the modules that ran a
        # simulated product of their kind
        used = {(r.scope, r.kind) for r in self._state.rows if r.action == SIMULATED}
        maps = tuple(
            (name, slot[0].prec_idx is not None)
            for name, slot in _simulate_slots(self).items()
            if slot[0].prec_idx is not None or not used.isdisjoint(_route_keys(name))
        )
        return SimulateReport(tuple(self._state.rows), maps)

    def events(self) -> EventReport:
        """Return an :class:`~mptorch.quant.EventReport` of numeric events counted so far.

        Events are grouped by site, pass, and role, alongside any uncounted parts and their
        reasons. Reads event counters back from the device.

        Raises:
            RuntimeError: If this :class:`Simulation` was created without ``events=True``.
        """
        if not self._events:
            raise RuntimeError("this Simulation counts no events: make it with events=True")
        return _event_report(self._state.tallies)

    def wrap(self) -> SimulatedModule:
        """Wrap the model in a :class:`SimulatedModule` for ``torch.compile``.

        Compile the returned wrapper with ``torch.compile(sim.wrap(), fullgraph=True)``. Its
        forward pass enters the simulation mode inside compiled code, and forward hooks stay
        installed until the wrapper is garbage-collected or :meth:`SimulatedModule.close` is
        called. Do not invoke the wrapper inside ``with sim:``, which would enter the mode
        twice.

        Raises:
            RuntimeError: If this :class:`Simulation` was created with ``events=True``, since
                event counting supports eager execution only.
        """
        if self._events:
            raise RuntimeError(
                "a Simulation made with events=True counts in eager calls only, and cannot be "
                "wrapped for torch.compile: run it eagerly, or make one without events"
            )
        return SimulatedModule(self)


def simulate(
    recipe: Recipe,
    model: nn.Module,
    *,
    strict: bool = False,
    events: bool = False,
) -> Simulation:
    """Create a :class:`Simulation` context manager for ``model`` under ``recipe``.

    Returns a :class:`Simulation` that intercepts ``model``'s calls while active without
    modifying its modules. Use it in a ``with`` block (``with simulate(recipe, model) as sim:``)
    or call :meth:`Simulation.wrap` for ``torch.compile``. See :class:`Simulation` for full
    semantics and methods (:meth:`~Simulation.report`, :meth:`~Simulation.events`,
    :meth:`~Simulation.wrap`).

    Args:
        recipe: Recipe defining formats for each computation kind.
        model: Model to simulate, or a ``torch.compile`` wrapper around one.
        strict: If ``True``, raise instead of reporting when a call cannot be simulated inside a
            module that has formats for that kind. Default: ``False``.
        events: If ``True``, count numeric events (:mod:`mptorch.quant.events`) by site, pass,
            and role (requires a build with ``MPTORCH_COUNTING=1`` and eager execution).
            Default: ``False``.

    Returns:
        A :class:`Simulation` handle and context manager.

    Raises:
        TypeError: If ``recipe`` is not a :class:`~mptorch.quant.Recipe` or ``model`` is not an
            :class:`torch.nn.Module`.
        ValueError: If a shared module reachable under two names receives different formats from
            ``recipe``, or if an ``nn.MultiheadAttention`` projection receives a palette MAC.

    Example::

        >>> import torch
        >>> from torch import nn
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import GemmFormats, Recipe, SplitMac, simulate
        >>> model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
        >>> recipe = Recipe(linear=GemmFormats.uniform(SplitMac(BinaryK(8, 4), BinaryK(16, 11))))
        >>> with simulate(recipe, model) as sim:
        ...     out = model(torch.randn(4, 8))
        >>> len(sim.report().simulated)
        2
    """
    return Simulation(recipe, model, strict=strict, events=events)


def _route_keys(name: str) -> tuple[tuple[str, str], ...]:
    """The (scope, kind) pairs a palette map's name can stand for: a module's
    linear or conv layer, or, for ``"module#matmul..."``, its matmuls."""
    scope, sep, _ = name.partition("#")
    return ((scope, "matmul"),) if sep else ((scope, "linear"), (scope, "conv"))


def _outside_compile(what: str) -> None:
    """Refuse to make or enter a ``simulate`` inside compiled code: the
    containers it builds and the hooks it installs there come out wrong
    (wrong gradients, an empty stack) rather than failing."""
    if torch.compiler.is_compiling():
        raise RuntimeError(
            f"simulate was {what} inside compiled code, where its formats and hooks cannot be "
            "set up: make and enter it outside torch.compile, or compile sim.wrap() instead"
        )


def _push(state: _State, name: str):
    whole = name in state.whole

    def pre(module, args):
        # a module's frame is inside a whole module's own forward if it is that
        # module's, or its parent frame is
        inside = whole or (bool(state.stack) and state.stack[-1][2])
        state.stack.append([name, 0, inside])

    return pre


def _replace(state: _State, name: str, whole: tuple):
    """The hook that runs a module's registered forward and returns its result
    in place of the module's own (which ran with its calls passed through)."""
    forward, formats, kind, label, cls = whole
    call = f"{cls}.forward"

    def hook(module, args, kwargs, output):
        stack = state.stack
        if len(stack) > 1 and stack[-2][2]:
            # inside another whole module's own forward, whose result is
            # discarded: keep this one's own output too, rather than run its
            # registered forward for nothing
            state.record(name, kind, None, call, WHOLE)
            return None
        # its own forward is over: the modules the registered forward calls
        # are simulated, as a converted module's are
        stack[-1][2] = False
        state.record(name, kind, None, call, SIMULATED, label)
        return forward(module, formats, *args, **kwargs)

    return hook


class SimulatedModule(nn.Module):
    """Module wrapper returned by :meth:`Simulation.wrap` that simulates every call.

    Holds the wrapped model on ``self.module``.
    """

    def __init__(self, sim: Simulation):
        super().__init__()
        self.module = sim.model
        self._interceptor = sim._mode
        sim._install()
        self._finalizer = weakref.finalize(self, sim._release)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run a simulated forward pass of the wrapped model."""
        with self._interceptor:
            return self.module(*args, **kwargs)

    def close(self) -> None:
        """Remove the forward hooks installed on the wrapped model."""
        self._finalizer()
