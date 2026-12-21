"""Scaled quantization: multiply a tensor into a format's range, round, and divide back out.

An 8-bit format covers a few dozen binades, and a gradient of size ``1e-3``
falls mostly below E4M3's smallest value, so most of it rounds to zero. The
remedy FP8 training recipes use is a scale: multiply the tensor so that its
largest magnitude lands on the format's largest value, round, and divide the
scale back out. :class:`ScaledQuant` is that step as a quantizer, usable in
any ``*_quant`` slot.
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field

import torch

from mptorch.number import (
    BinaryK,
    BlockFormat,
    FixedPoint,
    Number,
    OCPFloat,
    RoundMode,
    SaturationMode,
    SuperFP,
)
from mptorch.number.base import _library_frames, _report_per_call

from .mac import Quant, _apply_prng_bits
from .ops._checks import _call_carrier, _checked_carrier, _narrowed
from .ops._spec import _QuantSpec
from .ops.block import _amax

__all__ = ["ScaledQuant"]

_GRANULARITIES = ("tensor", "row", "block")


def _maxabs(t: torch.Tensor) -> torch.Tensor:
    """``max |t|`` along the last dimension, kept as a dimension of size 1,
    without an ``|t|``-sized temporary (as :func:`_amax` does for a whole tensor)."""
    lo, hi = torch.aminmax(t, dim=-1, keepdim=True)
    return torch.maximum(-lo, hi)


def _maxabs_2d(t: torch.Tensor) -> torch.Tensor:
    """``max |t|`` over the last two dimensions, kept as size-1 dimensions,
    without an ``|t|``-sized temporary."""
    lo, hi = torch.aminmax(t, dim=-1, keepdim=True)
    lo = lo.amin(dim=-2, keepdim=True)
    hi = hi.amax(dim=-2, keepdim=True)
    return torch.maximum(-lo, hi)


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class ScaledQuant:
    """Round a tensor to a format after scaling its largest magnitude onto ``target``.

    A call computes ``s = target / max|x|`` and returns ``q(x * s) / s``,
    where ``q`` rounds to ``fmt`` with ``rounding``. The tensor's largest
    magnitude therefore lands on ``target``, by default the format's largest
    finite value, and the whole of the format's range is used. The result
    has ``x``'s shape and dtype. Like :class:`Quant` it is stateless (the
    scale is computed from each tensor, as a *current* scaling recipe does),
    so a layer may run it again in backward instead of keeping its result.

    Every step runs in the *carrier* (binary32 for ``float32``, ``float16``,
    and ``bfloat16`` inputs; binary64 for ``float64`` inputs or when
    ``carrier=torch.float64``). Computing the scale, multiplying, rounding to
    ``fmt``, and dividing back out all happen in the carrier before converting
    once back to ``x.dtype``. This prevents intermediate overflow in narrower
    dtypes like ``float16`` (for example, scaling a ``1e-3`` gradient up to
    E5M2's 57344) and avoids double rounding. ``x`` is never modified in
    place.

    On CPU, CUDA, and MPS, scale calculation runs in a single fused kernel
    (``mptorch::_compute_scale``—including a native Metal kernel on MPS that
    checks positive-finiteness on the bits, immune to subnormal flush-to-zero),
    and tensor-wide scaling or last-axis row/block scaling runs in a fused
    scaled-quantize kernel (scale, round, unscale, and store in one pass). On
    CUDA, last-axis ``"row"`` (including wide rows) and ``"block"`` scaling
    further fuse amax reduction and quantize into a single 1-pass kernel
    (``*_quant_scaled_1pass``). Other axes run unfused passes producing
    identical results, except on MPS where PyTorch's unfused ops flush
    binary32 subnormals while the fused kernels do not.

    Slices whose max magnitude is zero, infinite, or NaN—or whose computed
    scale would overflow or underflow the carrier—fall back to a scale of 1.
    Scales are computed on-device without host synchronization and compile
    cleanly with ``torch.compile``. NaNs and infinities then follow the
    format's saturation mode (note that ``SaturationMode.SAT_FINITE`` clamps
    infinities to the maximum finite value, which can mask overflow from a
    loss scaler).

    Scaling pairs naturally with saturating formats: under
    ``SaturationMode.SAT_FINITE``, the largest element lands on ``target`` in
    every rounding mode, whereas ``SAT_NONE`` can carry it to infinity when it
    rounds away from zero (``RU`` on a positive peak, ``RD`` on a negative one,
    or stochastic rounding).

    Args:
        fmt: Target format (:class:`~mptorch.BinaryK`,
            :class:`~mptorch.OCPFloat`, :class:`~mptorch.SuperFP`, or
            :class:`~mptorch.FixedPoint`). Block formats manage their own
            scales and are rejected here (use :class:`Quant` or
            :class:`BlockQuant`).
        rounding: Rounding mode for the format cast. Defaults to
            ``RoundMode.RNE``.
        target: Magnitude to map ``max|x|`` onto. Defaults to ``None``
            (``fmt.max_finite`` for float formats, ``fmt.max_value`` for fixed
            point). Pass ``448.0`` or ``57344.0`` to match OCP E4M3 and E5M2
            maxima.
        margin: Scale to ``target / 2**margin`` to reserve ``margin`` binades
            of headroom. Defaults to ``0``.
        granularity: Scope of each scale factor: ``"tensor"`` (whole tensor),
            ``"row"`` (each slice along ``axis``), or ``"block"`` (1D blocks of
            ``block_size`` elements along ``axis``, or 2D tiles of
            ``block_size=(rows, cols)`` along ``axis=(a0, a1)``; trailing
            blocks/tiles may be shorter). Defaults to ``"tensor"``.
        axis: Dimension (``int``) reduced by ``"row"`` or partitioned by 1D
            ``"block"``, or a pair of distinct dimensions (``tuple[int, int]``)
            partitioned by 2D ``"block"``. Defaults to ``-1`` for ``"tensor"``,
            ``"row"``, and 1D ``"block"``, and ``(-2, -1)`` for 2D ``"block"``.
        block_size: Block length (positive ``int``) or 2D tile shape
            (``tuple[int, int]`` of positive ints, e.g. ``(128, 128)`` for
            DeepSeek-V3-style FP32-scaled weight tiles) required when
            ``granularity="block"`` and disallowed otherwise. Defaults to
            ``None``.
        pow2: Round each scale down to a power of two so scaling and unscaling
            are exact (barring overflow or underflow), leaving only the format
            cast's rounding. Defaults to ``False``.
        carrier: Carrier dtype. ``torch.float64`` computes every step in
            binary64; ``torch.float32`` uses binary32 and rejects ``float64``
            inputs. Defaults to ``None`` (the input's default carrier).
        eps: Lower floor on ``max|x|`` when computing the scale, bounding the
            scale of near-zero tensors. Defaults to ``1e-30``.
        prng_bits: Optional override for ``fmt.prng_bits``, as in :class:`Quant`
            (e.g., ``ScaledQuant(e4m3, RoundMode.SR, prng_bits=8)``). Defaults
            to ``None``.

    Raises:
        TypeError: If ``fmt`` is not a ``BinaryK``, ``SuperFP``, or
            ``FixedPoint``, or if ``carrier`` is not a ``torch.dtype``.
        ValueError: If ``target`` or ``eps`` is not positive and finite,
            ``granularity`` is unknown, ``block_size`` disagrees with
            ``granularity``, or ``carrier`` is not a valid carrier dtype.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK, SaturationMode
        >>> from mptorch.quant import Quant, ScaledQuant
        >>> e5m2 = BinaryK(8, 3, bias=15, saturation=SaturationMode.SAT_FINITE)
        >>> g = torch.tensor([1e-6, -3e-7, 2e-8])
        >>> Quant(e5m2)(g)  # all below E5M2's smallest value, 2**-16
        tensor([0., 0., 0.])
        >>> ScaledQuant(e5m2, target=57344.0)(g)  # OCP E5M2's largest value
        tensor([ 1.0000e-06, -2.8571e-07,  1.7857e-08])
    """

    fmt: Number
    rounding: RoundMode = RoundMode.RNE
    _: KW_ONLY
    target: float | None = None
    margin: int = 0
    granularity: str = "tensor"
    axis: int | tuple[int, int] | None = None
    block_size: int | tuple[int, int] | None = None
    pow2: bool = False
    carrier: torch.dtype | None = None
    eps: float = 1e-30
    prng_bits: int | None = field(default=None, repr=False, compare=False)
    _quant: Quant = field(init=False, repr=False, compare=False)
    _fused: tuple[Callable[..., torch.Tensor], _QuantSpec] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        fmt = self.fmt
        if isinstance(fmt, BlockFormat):
            raise TypeError(
                "ScaledQuant takes a BinaryK, SuperFP, FixedPoint or OCPFloat format, and a block "
                "format scales each of its blocks itself: use Quant(fmt) or BlockQuant(fmt)"
            )
        if not isinstance(fmt, BinaryK | SuperFP | FixedPoint | OCPFloat):
            raise TypeError(
                "ScaledQuant takes a BinaryK, SuperFP, FixedPoint or OCPFloat format, "
                f"got {type(fmt).__name__}"
            )
        fmt = _apply_prng_bits(fmt, self.prng_bits)
        assert isinstance(fmt, BinaryK | SuperFP | FixedPoint | OCPFloat)
        object.__setattr__(self, "fmt", fmt)
        target = self.target
        if target is None:
            target = fmt.max_value if isinstance(fmt, FixedPoint) else fmt.max_finite
        target = float(target)
        if not (math.isfinite(target) and target > 0):
            raise ValueError(f"target must be a positive finite value, got {self.target}")
        object.__setattr__(self, "target", target)
        if not (math.isfinite(self.eps) and self.eps > 0):
            raise ValueError(f"eps must be a positive finite value, got {self.eps}")
        if self.granularity not in _GRANULARITIES:
            raise ValueError(
                f"granularity is one of {', '.join(map(repr, _GRANULARITIES))}, "
                f"got {self.granularity!r}"
            )
        if self.granularity == "block":
            bs = self.block_size
            if _is_int(bs):
                assert isinstance(bs, int)
                if bs < 1:
                    raise ValueError(
                        f"granularity='block' needs a block_size of at least 1, got {bs!r}"
                    )
                if self.axis is None:
                    object.__setattr__(self, "axis", -1)
                elif not _is_int(self.axis):
                    raise ValueError(
                        f"1D block_size={bs} expects an integer axis, got {self.axis!r}"
                    )
            elif isinstance(bs, tuple):
                if len(bs) != 2 or not all(_is_int(b) and b >= 1 for b in bs):
                    raise ValueError(
                        f"2D block_size must be a 2-tuple of positive integers, got {bs!r}"
                    )
                if self.axis is None:
                    object.__setattr__(self, "axis", (-2, -1))
                elif not (
                    isinstance(self.axis, tuple)
                    and len(self.axis) == 2
                    and all(_is_int(a) for a in self.axis)
                ):
                    raise ValueError(
                        f"2D block_size={bs} expects a 2-tuple of integer axes, got {self.axis!r}"
                    )
                elif self.axis[0] == self.axis[1]:
                    raise ValueError(
                        f"2D axis must name two distinct dimensions, got {self.axis!r}"
                    )
            else:
                raise ValueError(
                    "granularity='block' needs a block_size of at least 1 or a 2-tuple of "
                    f"positive integers, got {bs!r}"
                )
        else:
            if self.block_size is not None:
                raise ValueError(
                    f"block_size belongs to granularity='block', and this one is "
                    f"{self.granularity!r}"
                )
            if self.axis is None:
                object.__setattr__(self, "axis", -1)
            elif not _is_int(self.axis):
                raise ValueError(
                    f"granularity={self.granularity!r} expects an integer axis, got {self.axis!r}"
                )
        _checked_carrier(self.carrier)
        if (
            isinstance(fmt, BinaryK | SuperFP | OCPFloat)
            and fmt.saturation is SaturationMode.SAT_NONE
            and self.margin == 0
            and target >= fmt.max_finite
            and self.rounding
            in (
                RoundMode.RU,
                RoundMode.RD,
                RoundMode.RO,
                RoundMode.SR,
                RoundMode.SR_B,
                RoundMode.SR_C,
            )
        ):
            warnings.warn(
                f"ScaledQuant with SaturationMode.SAT_NONE, margin=0, and "
                f"RoundMode.{self.rounding.name} can push the scaled peak past "
                f"max_finite ({fmt.max_finite:g}) to infinity (or NaN in Domain.FINITE); "
                "use SaturationMode.SAT_FINITE or margin >= 1 to prevent peak overflow",
                UserWarning,
                skip_file_prefixes=(*_library_frames(), "<string>"),
            )
        # The tensor the format rounds is already in the carrier, so the inner
        # quantizer names none, and it rounds that tensor in place.
        object.__setattr__(self, "_quant", Quant(fmt, self.rounding, inplace=True))
        # The fused op of the format's family, with the format resolved as the
        # family's flat quantizer resolves it: its arguments and its findings.
        spec = self._quant._spec
        assert spec is not None  # an elementwise format, checked above
        object.__setattr__(self, "_fused", (_FUSED[spec.name], spec))

    def _scale(self, amax: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """The scale of each slice whose largest magnitude is ``amax``."""
        assert self.target is not None  # resolved by __post_init__
        dtype = amax.dtype if out_dtype is None else out_dtype
        if (
            amax.device.type in ("cpu", "cuda", "mps")
            and dtype in (torch.float32, torch.float64)
            and amax.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        ):
            return torch.ops.mptorch._compute_scale.default(
                amax, self.target, self.margin, self.eps, self.pow2, dtype
            )
        if amax.dtype is not dtype:
            amax = amax.to(dtype)
        s = self.target / amax.clamp_min(self.eps)
        if self.margin:
            s = s / 2.0**self.margin
        if self.pow2:
            # the largest power of two at most s; log2 may round onto the
            # power of two above or below, which the two selects correct
            p = torch.exp2(torch.floor(torch.log2(s)))
            p = torch.where(p > s, p * 0.5, p)
            s = torch.where(p * 2 <= s, p * 2, p)
        ok = torch.isfinite(amax) & (amax > 0) & torch.isfinite(s) & (s > 0)
        return torch.where(ok, s, 1.0)

    def _views(self, t: torch.Tensor) -> list[torch.Tensor]:
        """Views of ``t`` that together cover it once, one per scale or
        tensor of scales: ``t`` itself, ``t`` with the scaled axis last, its
        full 1D blocks and shorter last block, or (for 2D blocks) up to four
        quadrant views of shape ``(*batch, nr, nc, bh, bw)``. The input, the
        carrier tensor and the result take the same views, so they line up."""
        if self.granularity == "tensor":
            return [t]
        bs = self.block_size
        if isinstance(bs, tuple):
            bh, bw = bs
            assert isinstance(self.axis, tuple)
            a0, a1 = self.axis
            ndim = t.dim()
            if ndim < 2:
                raise ValueError(
                    f"2D block_size={bs} requires a tensor of rank >= 2, got shape {tuple(t.shape)}"
                )
            if not (-ndim <= a0 < ndim and -ndim <= a1 < ndim):
                raise IndexError(f"2D axis={self.axis} out of range for shape {tuple(t.shape)}")
            if a0 % ndim == a1 % ndim:
                raise ValueError(
                    f"2D axis={self.axis} refers to the same dimension ({a0 % ndim}) "
                    f"for shape {tuple(t.shape)}"
                )
            moved = t.movedim((a0, a1), (-2, -1))
            h, w = moved.shape[-2], moved.shape[-1]
            full_h, full_w = h // bh * bh, w // bw * bw
            row_parts: list[torch.Tensor] = []
            if full_h:
                row_parts.append(moved.narrow(-2, 0, full_h).unflatten(-2, (full_h // bh, bh)))
            if full_h < h:
                row_parts.append(moved.narrow(-2, full_h, h - full_h).unsqueeze(-3))
            views: list[torch.Tensor] = []
            for rp in row_parts:
                if full_w:
                    views.append(
                        rp.narrow(-1, 0, full_w).unflatten(-1, (full_w // bw, bw)).movedim(-3, -2)
                    )
                if full_w < w:
                    views.append(rp.narrow(-1, full_w, w - full_w).unsqueeze(-2).movedim(-3, -2))
            return views
        assert isinstance(self.axis, int)
        moved = t.movedim(self.axis, -1)
        if self.granularity == "row":
            return [moved]
        assert isinstance(bs, int)  # checked by __post_init__
        length = moved.shape[-1]
        full = length // bs * bs
        views = []
        if full:
            views.append(moved.narrow(-1, 0, full).unflatten(-1, (full // bs, bs)))
        if full < length:
            views.append(moved.narrow(-1, full, length - full))
        return views

    def _largest(self, view: torch.Tensor) -> torch.Tensor:
        """``max |view|`` per scale, with as many dimensions as ``view``: a
        tensor of scales broadcasts against its view, and torch's type
        promotion then computes in the scales' dtype, the carrier, even for a
        narrower view (a 0-d scale would leave the product in the view's
        dtype)."""
        if self.granularity == "tensor":
            return _amax(view).reshape((1,) * view.dim())
        if isinstance(self.block_size, tuple):
            return _maxabs_2d(view)
        return _maxabs(view)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        wide, widen = _call_carrier(self.carrier, x.dtype)
        if x.numel() and self._fusable(x):
            return self._fused_call(x, wide, widen)
        return self._unfused_call(x, wide)

    def _fusable(self, x: torch.Tensor) -> bool:
        """Whether the fused op takes this call: a CPU, CUDA or MPS tensor,
        with one scale or the 1D scaled axis last."""
        if x.device.type not in _FUSED_DEVICES:
            return False
        if self.granularity == "tensor":
            return True
        if isinstance(self.block_size, tuple):
            return False
        assert isinstance(self.axis, int)
        return x.dim() > 0 and self.axis % x.dim() == x.dim() - 1

    def _fused_call(self, x: torch.Tensor, wide: bool, widen: bool) -> torch.Tensor:
        """The call through the fused ops. On CUDA a row (up to 65,536
        elements, 16,384 in binary64) or a block (up to 256) runs one pass
        that finds its largest magnitude, computes its scale and multiplies,
        rounds, divides and stores (``*_quant_scaled_1pass``); otherwise two
        passes, one for the largest magnitudes and the scales and one that
        multiplies, rounds, divides and stores
        (``csrc/common/scaled_quant_host.h``). Either gives the unfused
        call's bits: the same carrier operations in the same order, the same
        scales, and under stochastic rounding the same random word for each
        element."""
        op, spec = self._fused
        found = spec.findings[wide]
        if found is not None:
            _report_per_call(*found)
        carrier = torch.float64 if wide else torch.float32
        src = x.double() if widen else x
        if self.granularity == "tensor":
            rows = src.reshape(1, -1)
            scale = self._scale(_amax(src), carrier).reshape(1, 1)
            block_size = 0
        else:
            rows = src.reshape(-1, src.shape[-1])
            if self.granularity == "row":
                block_size = 0
                if src.is_cuda and rows.shape[1] <= (16384 if wide else 65536):
                    assert self.target is not None
                    out = _FUSED_1PASS[spec.name](
                        rows,
                        0,
                        self.target,
                        self.margin,
                        self.eps,
                        self.pow2,
                        *spec.args,
                    ).view(x.shape)
                    return _narrowed(out, x.dtype) if widen else out
                scale = self._scale(_maxabs(rows), carrier)
            else:
                block_size = self.block_size
                assert isinstance(block_size, int)  # 2D blocks bypass _fused_call
                if src.is_cuda and block_size <= 256:
                    assert self.target is not None
                    out = _FUSED_1PASS[spec.name](
                        rows,
                        block_size,
                        self.target,
                        self.margin,
                        self.eps,
                        self.pow2,
                        *spec.args,
                    ).view(x.shape)
                    return _narrowed(out, x.dtype) if widen else out
                scale = self._scale(_block_maxabs(rows, block_size), carrier)
        out = op(rows, scale, block_size, *spec.args).view(x.shape)
        return _narrowed(out, x.dtype) if widen else out

    def _unfused_call(self, x: torch.Tensor, wide: bool) -> torch.Tensor:
        """The call as separate passes: the largest magnitudes, the product
        into a carrier tensor, the rounding in place, the quotient. Any
        device, any granularity and axis; the fused op's statement."""
        dtype = x.dtype
        carrier = torch.float64 if wide else torch.float32
        if not x.numel():
            return torch.empty_like(x, memory_format=torch.contiguous_format)
        # The largest magnitudes are read from x itself, whose values the
        # carrier holds exactly. The product goes straight from x into the
        # carrier tensor y, and the quotient straight from y into the result,
        # where torch's op computes in one dtype and stores in another at full
        # speed: on CUDA, and wherever the two dtypes are the same. That makes four
        # passes over the tensor (the largest magnitudes, the product, the
        # rounding in place, the quotient). On the CPU an op whose operands'
        # dtypes differ runs a scalar casting loop, slower than converting in
        # a pass of its own (2^24 bfloat16 elements: 308 ms against 165 on one
        # thread), so a narrower tensor is converted there, as it is on MPS,
        # in two passes more.
        in_op = dtype is carrier or x.device.type == "cuda"
        sources = self._views(x)
        scales = [self._scale(self._largest(v), carrier) for v in sources]
        if in_op:
            y = torch.empty_like(x, dtype=carrier, memory_format=torch.contiguous_format)
            targets = self._views(y)
            for src, dst, s in zip(sources, targets, scales, strict=True):
                _mul_into(src, s, dst)
        else:
            y = x.to(carrier, memory_format=torch.contiguous_format, copy=True)
            targets = self._views(y)
            for dst, s in zip(targets, scales, strict=True):
                dst.mul_(s)
        self._quant(y)
        # binary64 into float16 or bfloat16 takes _narrowed's pass, since
        # torch's own conversion would round twice
        if not in_op or dtype is carrier or (wide and dtype is not torch.float32):
            for dst, s in zip(targets, scales, strict=True):
                dst.div_(s)
            if dtype is carrier:
                return y
            return _narrowed(y, dtype) if wide else y.to(dtype)
        out = torch.empty_like(y, dtype=dtype)
        for dst, res, s in zip(targets, self._views(out), scales, strict=True):
            _div_into(dst, s, res)
        return out


# The fused op of each family, keyed by the name of the family's flat
# quantizer (`_QuantSpec.name`), and the devices it has kernels for. Any other
# device takes the unfused call, which computes the same values.
_FUSED: dict[str, Callable[..., torch.Tensor]] = {
    "binaryK_quantize": torch.ops.mptorch.binaryK_quant_scaled.default,
    "superfp_quantize": torch.ops.mptorch.superfp_quant_scaled.default,
    "fixedpoint_quantize": torch.ops.mptorch.fixedpoint_quant_scaled.default,
    "ocp_quantize": torch.ops.mptorch.ocp_quant_scaled.default,
}
_FUSED_1PASS: dict[str, Callable[..., torch.Tensor]] = {
    "binaryK_quantize": torch.ops.mptorch.binaryK_quant_scaled_1pass.default,
    "superfp_quantize": torch.ops.mptorch.superfp_quant_scaled_1pass.default,
    "fixedpoint_quantize": torch.ops.mptorch.fixedpoint_quant_scaled_1pass.default,
    "ocp_quantize": torch.ops.mptorch.ocp_quant_scaled_1pass.default,
}
_FUSED_DEVICES = frozenset(("cpu", "cuda", "mps"))


def _block_maxabs(rows: torch.Tensor, block_size: int) -> torch.Tensor:
    """``max |rows|`` over each block of ``block_size`` elements of each row,
    the last block of a row shorter when the row's length is not a multiple:
    one column per block."""
    length = rows.shape[-1]
    full = length // block_size * block_size
    parts = []
    if full:
        blocks = rows[:, :full].unflatten(-1, (full // block_size, block_size))
        parts.append(_maxabs(blocks)[..., 0])
    if full < length:
        parts.append(_maxabs(rows[:, full:]))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


# Dynamo does not trace an `out=` tensor that is not contiguous, as a row along
# another axis or a block is, so under torch.compile those views take a copy
# and an in-place op instead, which compute the same values (and which
# Inductor fuses into one loop anyway).


def _mul_into(src: torch.Tensor, s: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst = src * s``, computed in ``dst``'s dtype, the carrier.

    Compiled, the product is a copy into ``dst`` and an in-place multiply:
    Dynamo refuses an ``out=`` view that is not contiguous, and Inductor's
    functionalization gives the ``out=`` tensor the strides of the
    out-of-place product, so that a transposed ``src`` (GPT-2's ``Conv1D``
    weight, as ``simulate`` passes it) made the carrier tensor transposed
    and the in-place rounding refused it. The copy keeps ``dst``'s layout,
    and the values are the same."""
    if torch.compiler.is_compiling():
        dst.copy_(src).mul_(s)
    else:
        torch.mul(src, s, out=dst)


def _div_into(src: torch.Tensor, s: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst = src / s``, computed in the carrier and rounded once into
    ``dst``'s narrower dtype."""
    if torch.compiler.is_compiling() and not dst.is_contiguous():
        dst.copy_(torch.div(src, s))
    else:
        torch.div(src, s, out=dst)
