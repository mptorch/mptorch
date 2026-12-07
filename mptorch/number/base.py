"""Base classes and per-call warning helpers shared by all format modules.

:class:`Number` and :class:`FloatFormat` are the base classes of the format
hierarchy. :class:`FormatRangeWarning` warns when a format exceeds the range
or precision of its carrier or storage dtype.

Each format family defines a frozen dataclass subclass of :class:`Number`
holding the exact parameters its kernels need. Naming a format once (for
example, ``BinaryK(8, 4)``) avoids repeating kernel arguments across
quantizers, GEMMs, and layers, and lets formats within one operation differ
freely. Because format objects are frozen and hashable, kernel-argument
resolution can cache results keyed on the format.
"""

import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache

from .modes import Domain, SaturationMode, _default_domain


@dataclass(frozen=True)
class Number:
    """Base class for every simulated number format.

    Its direct subclasses are:

    * :class:`FloatFormat` — floating-point formats rounded element by element.
    * :class:`FixedPoint` — integers scaled by a fixed power of two, supported
      by elementwise quantizers, pointwise ops, GEMMs, convolutions, and block
      formats.
    * :class:`BlockFormat` — blocks of narrow elements sharing a scale (such as
      OCP MX, NVFP4, and block floating point).

    Example::

        >>> from mptorch import BinaryK, Number
        >>> isinstance(BinaryK(8, 4), Number)
        True
    """

    def __getstate__(self) -> dict[str, object]:
        # The fields only: a pointwise call keeps the Quant it resolved a bare
        # format to on the format object (``_resolved_quant``), and a Quant
        # holds torch op handles, which do not pickle. Pickle, copy and
        # deepcopy all take this state; the Quant is rebuilt when next needed.
        state = dict(self.__dict__)
        state.pop("_resolved_quant", None)
        return state


@dataclass(frozen=True)
class FloatFormat(Number):
    """Base class for floating-point formats supported by MPTorch kernels.

    Its subclasses are :class:`BinaryK` and :class:`SuperFP`. Any quantizer or
    GEMM factory expecting a ``FloatFormat`` accepts either.

    Example::

        >>> from mptorch import FloatFormat, SuperFP
        >>> isinstance(SuperFP(3, 4, 2, 7), FloatFormat)
        True
    """


def _resolve_domain(
    saturation: SaturationMode, domain: Domain | None, label: str
) -> tuple[SaturationMode, Domain]:
    """Return the saturation mode and the domain that a format object stores.

    Each combination is stored one way only, so that two spellings of the
    same format compare equal (and share a cache entry): a ``None`` domain is
    the mode's default (finite for ``SAT_FINITE``, extended otherwise), and
    ``SAT_PROPAGATE`` in the finite domain, which has no infinity to
    propagate, is stored as ``SAT_FINITE``, which P3109 makes it there.
    Raises ``TypeError`` for an argument of the wrong type.
    """
    if not isinstance(saturation, SaturationMode):
        raise TypeError(f"{label}: saturation must be a SaturationMode, got {saturation!r}")
    if domain is None:
        return saturation, _default_domain(saturation)
    if not isinstance(domain, Domain):
        raise TypeError(f"{label}: domain must be a Domain or None, got {domain!r}")
    if domain is Domain.FINITE and saturation is SaturationMode.SAT_PROPAGATE:
        return SaturationMode.SAT_FINITE, domain
    return saturation, domain


# --- errors and warnings raised from inside a call ---------------------------


class FormatRangeWarning(UserWarning):
    """Warning issued when part of a format's range does not fit its carrier or storage dtype.

    Rounding remains accurate across the portion of the format's range that
    the *carrier* (the binary float used internally) can represent, but values
    outside that range are unreachable. By default, the carrier is binary64
    for ``float64`` tensors and binary32 for ``float32``, ``float16``, and
    ``bfloat16`` tensors (unless ``carrier=torch.float64`` is requested).

    Quantizers and GEMMs in :mod:`mptorch.quant` emit this warning when a
    format has:

    * values above the carrier's largest finite value;
    * adjacent values spaced more finely than the carrier's smallest subnormal
      (:math:`2^{-149}` in binary32, :math:`2^{-1074}` in binary64); or
    * a smallest positive value below the carrier cast's lower limit.

    That lower limit depends on how the cast locates the bottom of the range:

    * :math:`2^{-125}` in binary32 (:math:`2^{-1021}` in binary64) for
      :class:`BinaryK` with ``SubnormalsMode.SUBNORMALS`` and for
      :class:`SuperFP`. Their casts read the input's exponent field to place
      subnormal or supernormal values, and all carrier subnormals share one
      exponent field.
    * :math:`2^{-126}` (:math:`2^{-1022}`), the carrier's smallest normal, for
      :class:`BinaryK` with ``SubnormalsMode.NORMALS`` or
      ``SubnormalsMode.EXTENDED_NORMALS``. Two edge cases still require the
      higher limit above: ``P = 1`` in either mode, and ``EXTENDED_NORMALS`` at
      the carrier's full precision (``P = 24`` in binary32, ``P = 53`` in
      binary64).

    See :doc:`/concepts` ("What the carrier can hold") for the derivation.
    Constructing :class:`BinaryK` or :class:`SuperFP` never warns because the
    carrier is decided per call; construction only raises for formats that
    neither carrier can simulate.

    This warning also fires when storing a result in a dtype narrower than the
    carrier (``float16`` or ``bfloat16`` under binary32, or ``float32`` as
    well under binary64) if the storage dtype cannot represent all results of
    the format. Storing the result then rounds it a second time, and values
    above the storage dtype's maximum become infinity regardless of saturation
    mode.

    This is a warning rather than an error because wide-range formats are
    often useful for studying precision alone. Warnings are attributed to the
    calling user line, so Python's default filter displays each one once per
    call site rather than once per training step.

    Example::

        >>> import warnings
        >>> import torch
        >>> from mptorch import BinaryK, FormatRangeWarning
        >>> from mptorch.quant import Quant
        >>> q = Quant(BinaryK(16, 8, bias=255))  # smallest value 2**-261
        >>> warnings.simplefilter("ignore", FormatRangeWarning)
        >>> y = q(torch.ones(2))  # rounded in binary32, with the warning silenced
    """


@lru_cache(maxsize=1)
def _library_frames() -> tuple[str, ...]:
    """Return the directories of the mptorch and torch packages, for
    ``warnings.warn``'s ``skip_file_prefixes``.

    Each path ends in a separator. A per-call check runs inside an op, and
    the op can be reached from a wrapper function, a layer's math hook or an
    autograd backward pass, at varying stack depths and sometimes through
    torch's own frames (``Module.__call__``, ``Function.apply``). No fixed
    ``stacklevel`` can point at the user's code from there. Skipping every
    frame inside these two directories does: the warning is attributed to the
    first frame outside them, which is the line that made the call. Python's
    default filter then shows the warning once for that line, so a training
    loop reports it only once.
    """
    # mptorch's package directory, two levels up from this file (mptorch/number/base.py)
    roots = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    torch_module = sys.modules.get("torch")
    if torch_module is not None and torch_module.__file__:
        roots.append(os.path.dirname(os.path.abspath(torch_module.__file__)))
    return tuple(os.path.join(root, "") for root in roots)


def _warn_per_call(message: str) -> None:
    """Issue ``message`` as a ``FormatRangeWarning`` attributed to the caller's line.

    Dynamo (``torch.compile``) cannot trace this function: it does not trace
    ``warnings.warn``, a builtin, nor the ``os.path`` calls in
    ``_library_frames``, so tracing it would break the graph wherever a
    format warns (and make a ``fullgraph`` compile fail). The function is
    therefore marked so that Dynamo calls it once, at trace time, and treats
    its result as a constant. The attribute set below is the mark that
    ``torch.compiler.assume_constant_result`` sets. It is set directly
    because importing that function imports ``torch._dynamo``, which would
    add 0.76 s to ``import mptorch``. The mark is valid here because the
    function returns ``None`` and its one argument is a string that Dynamo
    knows as a constant. Marking the ``check_*`` functions instead would
    fail, because Dynamo may treat their integer arguments as symbolic.
    """
    warnings.warn(message, FormatRangeWarning, skip_file_prefixes=_library_frames())


_warn_per_call._dynamo_marked_constant = True  # ty: ignore[missing-attribute]


def _report_per_call(error: str | None, warning: str | None) -> None:
    """Raise ``ValueError(error)`` if there is an error; otherwise issue the warning, if any.

    The warning is attributed to the caller's line, as `_warn_per_call` does.
    """
    if error is not None:
        raise ValueError(error)
    if warning is not None:
        _warn_per_call(warning)
