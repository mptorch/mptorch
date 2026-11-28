"""Operations on packed block tensors: IEEE P3109 block ops and MPTorch reductions.

IEEE P3109 (arXiv:2606.04028, Section VIII) defines block operations on a block
represented by a scale code and element codes. Here each block belongs to a
:class:`~mptorch.quant.BlockPacked` tensor. Every operation decodes its operands into
the carrier, computes there with nearest rounding, and projects the result once:

* :func:`block_map` (P3109 ``BlockMap``): applies a function to decoded operands and
  projects onto given scale codes via :func:`~mptorch.quant.block_project`. When
  ``scales`` is omitted, the format's rule selects scales via
  :func:`~mptorch.quant.block_pack`.
* :func:`block_exp` (``BlockExp``): :func:`block_map` with ``torch.exp``.
* :func:`block_scaled_add` (``ScaledAdd``): :func:`block_map` with ``torch.add``.
* :func:`convert_to_block_max_abs_finite` (``ConvertToBlockMaxAbsFinite``): stores a
  tensor with each block's scale set to its largest finite magnitude, scaling its
  largest element near 1.

P3109 names ``BlockReduceAdd`` and ``BlockDotProduct`` without specifying their
definitions. MPTorch defines both as reductions to one value per block using
:func:`~mptorch.quant.qsum` or :func:`~mptorch.quant.qbmm`:

* :func:`block_reduce_add`: sums each block's decoded values in order.
* :func:`block_dot`: computes the dot product of each paired block's decoded values.

A block consists of ``block_size`` consecutive elements along the packed axis (one
row of a tile when ``block_rows > 1``). None of these functions is differentiable.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from mptorch.number import BinaryK, BlockFormat, RoundMode, SaturationMode, SuperFP
from mptorch.number.block import _minifloat, _minifloat_value

from ..mac import Quant
from ..ops._checks import _CARRIER, _call_carrier, _checked_carrier
from ..ops.block import (
    BlockPacked,
    _float32,
    _storage_view,
    _tensor_scale,
    block_pack,
    block_project,
    block_unpack,
)
from .matmul import qbmm
from .reduce import qsum

__all__ = [
    "block_map",
    "block_exp",
    "block_scaled_add",
    "convert_to_block_max_abs_finite",
    "block_reduce_add",
    "block_dot",
]


def _same_layout(packed: tuple[BlockPacked, ...], op: str) -> BlockPacked:
    """Check that ``packed`` is one or more :class:`BlockPacked` of one
    logical shape, packed along one axis, and return the first."""
    if not packed:
        raise TypeError(f"{op} takes at least one BlockPacked")
    for p in packed:
        if not isinstance(p, BlockPacked):
            raise TypeError(f"{op} takes BlockPacked operands, got {type(p).__name__}")
    first = packed[0]
    for p in packed[1:]:
        if p.shape != first.shape or p.axis != first.axis:
            raise ValueError(
                f"{op} pairs its operands' blocks, so they must have one shape and one packed "
                f"axis, got {first.shape} along axis {first.axis} and {p.shape} along axis "
                f"{p.axis}"
            )
    return first


def _carrier(packed: tuple[BlockPacked, ...]) -> torch.dtype:
    """The carrier the operands are decoded and computed in: binary64 if any
    of them was packed in it, binary32 otherwise."""
    return torch.float64 if any(p.carrier is torch.float64 for p in packed) else torch.float32


def _relabeled(q: BlockPacked, dtype: torch.dtype) -> BlockPacked:
    """``q`` recorded as packed from ``dtype``, the dtype it unpacks to by default."""
    return BlockPacked(q.data, q.scales, q.fmt, q.shape, q.axis, q.tensor_scale, dtype, q.carrier)


# --- P3109's operations ---------------------------------------------------------


def block_map(
    fn: Callable[..., torch.Tensor],
    *packed: BlockPacked,
    scales: torch.Tensor | None = None,
    fmt: BlockFormat | None = None,
    rounding: RoundMode = RoundMode.RNE,
    tensor_scale: float | None = None,
) -> BlockPacked:
    """Apply ``fn`` to decoded packed tensors and repack the result (P3109 ``BlockMap``).

    Each operand is decoded (:func:`~mptorch.quant.block_unpack`) into the carrier
    (binary64 if any operand used binary64, otherwise binary32), which represents
    every decoded value exactly. ``fn`` receives the decoded tensors and computes in
    that carrier dtype. The output is then packed into ``fmt`` using ``rounding``:
    onto ``scales`` via :func:`~mptorch.quant.block_project`, or with fresh scales
    chosen by :func:`~mptorch.quant.block_pack` when ``scales=None``. Overall, the
    result rounds twice: once inside ``fn`` in the carrier and once to the target
    block format.

    Args:
        fn: Callable accepting one decoded tensor per operand and returning a tensor
            with the same shape and carrier dtype.
        *packed: One or more :class:`~mptorch.quant.BlockPacked` operands sharing one
            logical shape and packed axis (their block formats may differ).
        scales: Optional scale codes matching the layout of ``BlockPacked.scales``.
            Default: ``None`` (choose scales via the format's rule).
        fmt: Output block format. Default: ``None`` (use the first operand's format).
        rounding: Rounding mode for output elements. Default: ``RoundMode.RNE``.
        tensor_scale: Optional per-tensor scale for formats that use one. When
            ``None``, inherits the first operand's tensor scale if ``scales`` is
            given and both formats have a tensor scale; otherwise uses the default
            from :func:`~mptorch.quant.block_pack`. Default: ``None``.

    Returns:
        BlockPacked: Result packed along the operands' axis, tagged with the first
        operand's original dtype.

    Raises:
        TypeError: If an operand is not a :class:`~mptorch.quant.BlockPacked`, or if
            ``fn`` does not return a tensor in the carrier dtype.
        ValueError: For mismatched operand shapes or axes, a wrong output shape from
            ``fn``, or any validation error from :func:`~mptorch.quant.block_project`.

    Example::

        >>> import torch
        >>> from mptorch import MXFP8_E4M3
        >>> from mptorch.quant import block_map, block_pack
        >>> p = block_pack(torch.tensor([[0.5, -1.0, 2.0, 4.0] * 8]), MXFP8_E4M3)
        >>> block_map(torch.square, p).unpack()[0, :4]  # new scales, by the format's rule
        tensor([ 0.2500,  1.0000,  4.0000, 16.0000])
        >>> block_map(torch.square, p, scales=p.scales).unpack()[0, :4]  # p's: 16 saturates
        tensor([0.2500, 1.0000, 4.0000, 7.0000])
    """
    first = _same_layout(packed, "block_map")
    carrier = _carrier(packed)
    values = [block_unpack(p, dtype=carrier) for p in packed]
    y = fn(*values)
    if not isinstance(y, torch.Tensor) or y.dtype is not carrier:
        raise TypeError(
            f"block_map's fn must return a {carrier} tensor, the carrier's dtype, got "
            f"{y.dtype if isinstance(y, torch.Tensor) else type(y).__name__}"
        )
    if tuple(y.shape) != first.shape:
        raise ValueError(
            f"block_map's fn must return a tensor of its operands' shape {first.shape}, got "
            f"{tuple(y.shape)}"
        )
    out_fmt = first.fmt if fmt is None else fmt
    if scales is None:
        q = block_pack(
            y, out_fmt, first.axis, rounding=rounding, tensor_scale=tensor_scale, carrier=carrier
        )
    else:
        if tensor_scale is None and isinstance(out_fmt, BlockFormat):
            if out_fmt.has_tensor_scale and first.fmt.has_tensor_scale:
                tensor_scale = first.tensor_scale
        q = block_project(
            y,
            out_fmt,
            scales,
            first.axis,
            rounding=rounding,
            tensor_scale=tensor_scale,
            carrier=carrier,
        )
    return _relabeled(q, first.dtype)


def block_exp(
    p: BlockPacked,
    scales: torch.Tensor | None = None,
    *,
    rounding: RoundMode = RoundMode.RNE,
    tensor_scale: float | None = None,
) -> BlockPacked:
    """Compute the exponential of a packed tensor in its format (P3109 ``BlockExp``).

    Equivalent to ``block_map(torch.exp, p, scales=scales, ...)``. Each block is
    decoded, ``torch.exp`` runs in the carrier, and the result is stored under
    ``scales`` (or fresh scales chosen by the format's rule when ``scales=None``).
    Calling :func:`~mptorch.quant.block_project` with the scales chosen by
    :func:`~mptorch.quant.block_pack` produces bit-identical codes, as P3109 requires.

    Args:
        p: Input packed tensor.
        scales: Optional output scale codes. Default: ``None``.
        rounding: Rounding mode for output elements. Default: ``RoundMode.RNE``.
        tensor_scale: Optional per-tensor scale, as in :func:`block_map`.
            Default: ``None``.

    Returns:
        BlockPacked: ``exp(p)`` in the format of ``p``.

    Example::

        >>> import torch
        >>> from mptorch import MXFP8_E4M3
        >>> from mptorch.quant import block_exp, block_pack
        >>> p = block_pack(torch.tensor([[0.0, 1.0, -1.0, 2.0] * 8]), MXFP8_E4M3)
        >>> block_exp(p).unpack()[0, :4]
        tensor([1.0000, 2.7500, 0.3750, 7.0000])
    """
    return block_map(torch.exp, p, scales=scales, rounding=rounding, tensor_scale=tensor_scale)


def block_scaled_add(
    a: BlockPacked,
    b: BlockPacked,
    scales: torch.Tensor | None = None,
    *,
    fmt: BlockFormat | None = None,
    rounding: RoundMode = RoundMode.RNE,
    tensor_scale: float | None = None,
) -> BlockPacked:
    """Add two packed tensors and store in a block format (P3109 ``ScaledAdd``).

    Extends P3109's single-element ``ScaledAdd`` to full packed tensors of matching
    shape in any block formats via ``block_map(torch.add, a, b, ...)``. The sum runs
    in the carrier and is stored under ``scales`` (or scales chosen by the format's
    rule when ``scales=None``).

    Args:
        a: First packed operand.
        b: Second packed operand, matching the logical shape and packed axis of ``a``.
        scales: Optional output scale codes. Default: ``None``.
        fmt: Output block format. Default: ``None`` (use the format of ``a``).
        rounding: Rounding mode for output elements. Default: ``RoundMode.RNE``.
        tensor_scale: Optional per-tensor scale, as in :func:`block_map`.
            Default: ``None``.

    Returns:
        BlockPacked: Packed representation of ``a + b``.

    Example::

        >>> import torch
        >>> from mptorch import MXFP4_E2M1
        >>> from mptorch.quant import block_pack, block_scaled_add
        >>> a = block_pack(torch.tensor([[1.0, 2.0, 3.0, 4.0] * 8]), MXFP4_E2M1)
        >>> b = block_pack(torch.tensor([[0.5, 0.5, 0.5, 1.5] * 8]), MXFP4_E2M1)
        >>> block_scaled_add(a, b).unpack()[0, :4]  # 2.5, 3.5 and 5.5 round to E2M1
        tensor([1.5000, 2.0000, 4.0000, 6.0000])
    """
    return block_map(
        torch.add, a, b, scales=scales, fmt=fmt, rounding=rounding, tensor_scale=tensor_scale
    )


def _tile_amax(a: torch.Tensor, fmt: BlockFormat) -> torch.Tensor:
    """The largest of ``a``'s values in each tile: ``a`` is ``[(batch,) rows,
    cols]``, non-negative, and the result ``[(batch,) row_tiles, n_blocks]``,
    as a :class:`BlockPacked`'s scales are laid out."""
    bs, br = fmt.block_size, fmt.block_rows
    rows, cols = a.shape[-2:]
    n_blocks, row_tiles = -(-cols // bs), -(-rows // br)
    batched = a.dim() == 3
    a = a if batched else a.unsqueeze(0)
    a = F.pad(a, (0, n_blocks * bs - cols, 0, row_tiles * br - rows))
    m = a.reshape(a.shape[0], row_tiles, br, n_blocks, bs).amax(dim=(2, 4))
    return m if batched else m.squeeze(0)


@lru_cache(maxsize=64)
def _scale_values(scale: BinaryK | SuperFP) -> tuple[float, ...]:
    """The value of each magnitude code of a cast scale below its NaN, in
    code order, which is increasing order."""
    mf = _minifloat(scale)
    nan_mag = (1 << (mf.bits - int(mf.is_signed))) - 1
    return tuple(float(_minifloat_value(mf, mag)) for mag in range(nan_mag))


def _scale_codes(m: torch.Tensor, fmt: BlockFormat, ts: float) -> torch.Tensor:
    """The scale code nearest each block's largest finite magnitude ``m``
    (divided by the tensor scale ``ts`` for a cast scale), as ``uint8``.

    A power-of-two scale rounds ``m`` to the nearest power of two, a tie to
    the even exponent as every cast in the library breaks one, and clamps it
    to the scale's codes; a block of zeros gets code 0, the smallest scale.
    A cast scale is the scale format's own rounding of ``m / ts`` to nearest
    even, saturating to ``scale_max``, so a block whose ``m / ts`` is below
    half the smallest scale gets the zero scale."""
    scale = fmt.scale
    assert scale is not None
    if isinstance(scale, BinaryK) and scale.P == 1:
        assert scale.bias is not None
        mant, e = torch.frexp(m)  # m = mant * 2^e, mant in [0.5, 1)
        k = e - 1  # floor(log2(m))
        up = (mant > 0.75) | ((mant == 0.75) & (k % 2 != 0))
        code = (k + up.to(k.dtype) + scale.bias).clamp(0, (1 << scale.K) - 2)
        return torch.where(m > 0, code, torch.zeros_like(code)).to(torch.uint8)
    cast = Quant(replace(scale, saturation=SaturationMode.SAT_FINITE, domain=None), RoundMode.RNE)
    q = cast(m / torch.tensor(ts, dtype=m.dtype, device=m.device))
    table = torch.tensor(_scale_values(scale), dtype=m.dtype, device=m.device)
    q = torch.minimum(q, table[-1])
    return torch.searchsorted(table, q.contiguous()).to(torch.uint8)


def convert_to_block_max_abs_finite(
    x: torch.Tensor,
    fmt: BlockFormat,
    axis: int = -1,
    *,
    rounding: RoundMode = RoundMode.RNE,
    tensor_scale: float | None = None,
    carrier: torch.dtype | None = None,
) -> BlockPacked:
    """Pack ``x`` scaled by each block's max finite magnitude (``ConvertToBlockMaxAbsFinite``).

    Sets each block's scale to its largest finite magnitude ``m`` rounded into the
    scale format, placing the block's largest element near ±1 (unlike
    :func:`~mptorch.quant.block_pack`, which maps it near the element format's
    maximum). Elements are then projected under those scales via
    :func:`~mptorch.quant.block_project` using ``rounding``, so infinities saturate to
    the largest element value and NaNs follow :func:`~mptorch.quant.block_project`.

    Scales round to nearest. Power-of-two scales (E8M0) pick the power of two nearest
    ``m`` (ties to even exponent), placing the largest element in ``[2/3, 4/3]``, with
    all-zero blocks receiving the smallest scale. Cast scales (such as NVFP4's E4M3)
    round ``m / tensor_scale`` to nearest even, saturating at ``scale_max``; the
    default ``tensor_scale`` is ``max(|x|) / scale_max`` over finite entries. Any
    block whose ``m / tensor_scale`` rounds to zero receives the zero scale, and P3109
    stores all its elements as 0.

    Args:
        x: Input floating-point tensor (float32, float64, float16, or bfloat16) of
            rank at least 1.
        fmt: Target block format (must have a scale format).
        axis: Axis along which blocks are packed. Default: ``-1``.
        rounding: Rounding mode for packed elements. Default: ``RoundMode.RNE``.
        tensor_scale: Optional per-tensor scale for formats that use one. Default:
            ``None`` (``max(|x|) / scale_max``).
        carrier: Carrier dtype, as in :func:`~mptorch.quant.block_pack`.
            Default: ``None``.

    Returns:
        BlockPacked: Packed element codes and selected block scales.

    Raises:
        TypeError: If ``fmt`` is not a :class:`~mptorch.BlockFormat`.
        ValueError: For a scaleless format, a 0D tensor, or any error from
            :func:`~mptorch.quant.block_project`.

    Example::

        >>> import torch
        >>> from mptorch import MXFP8_E4M3
        >>> from mptorch.quant import convert_to_block_max_abs_finite
        >>> x = torch.tensor([[0.25, -1.0, 2.0, 4.0] * 8])
        >>> convert_to_block_max_abs_finite(x, MXFP8_E4M3).data[0, :4]  # 1/16, -1/4, 1/2, 1
        tensor([ 24, 168,  48,  56], dtype=torch.uint8)
    """
    op = "convert_to_block_max_abs_finite"
    if not isinstance(fmt, BlockFormat):
        raise TypeError(f"{op} takes a BlockFormat, got {type(fmt).__name__}")
    if fmt.scale is None:
        raise ValueError(f"{op} chooses each block's scale, so it needs a format with a scale")
    if x.dim() == 0:
        raise ValueError(f"{op} needs a tensor with at least one dimension")
    wide, _ = _call_carrier(_checked_carrier(carrier), x.dtype)
    dtype = _CARRIER[wide]
    axis = axis % x.dim()
    a = _storage_view(x.detach(), axis, op).abs().to(dtype)
    a = torch.where(torch.isfinite(a), a, torch.zeros((), dtype=dtype, device=a.device))
    ts = 1.0
    if fmt.has_tensor_scale:
        if tensor_scale is not None:
            ts = _tensor_scale(x, fmt, tensor_scale, wide)
        else:
            amax = a.amax().item() if a.numel() else 0.0
            ts = amax / fmt.scale_max if amax > 0 else 1.0
            ts = ts if wide else _float32(ts)
    elif tensor_scale is not None:
        _tensor_scale(x, fmt, tensor_scale, wide)  # raises: the format has no tensor scale
    codes = _scale_codes(_tile_amax(a, fmt), fmt, ts)
    return block_project(
        x,
        fmt,
        codes,
        axis,
        rounding=rounding,
        tensor_scale=ts if fmt.has_tensor_scale else None,
        carrier=carrier,
    )


# --- mptorch's reductions -------------------------------------------------------


def _per_block(
    v: torch.Tensor, block_size: int, reduce: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """``reduce`` over each block of ``v``'s last dimension: ``reduce`` takes
    ``[..., n, k]`` and returns ``[..., n]``. A last block shorter than the
    others is reduced on its own, rather than padded with zeros, which a
    compensated or stochastic sum would not treat as nothing."""
    cols = v.shape[-1]
    full = cols // block_size
    parts = []
    if full:
        parts.append(reduce(v[..., : full * block_size].unflatten(-1, (full, block_size))))
    if cols > full * block_size:
        parts.append(reduce(v[..., full * block_size :].unsqueeze(-2)))
    return torch.cat(parts, -1)


def block_reduce_add(p: BlockPacked, mac: Any = None) -> torch.Tensor:
    """Sum each block of a packed tensor (MPTorch's P3109 ``BlockReduceAdd``).

    Decodes each block into the carrier and sums its elements in order via
    :func:`~mptorch.quant.qsum` under ``mac``, supporting any format, accumulate
    algorithm, and rounding mode. With ``mac=None``, uses ``torch.sum`` in the
    carrier. A trailing partial block is summed over only its existing elements.

    Args:
        p: Input packed tensor.
        mac: Accumulation specification, as accepted by :func:`~mptorch.quant.qsum`
            (:class:`~mptorch.quant.FusedMac`, :class:`~mptorch.quant.SplitMac`,
            :class:`~mptorch.Number`, or ``None``). Default: ``None``.

    Returns:
        Tensor: Tensor with the shape of ``p`` except the packed axis length is
        replaced by the number of blocks, in the carrier dtype (float32, or float64
        for tensors packed in binary64).

    Example::

        >>> import torch
        >>> from mptorch import BinaryK, MXFP8_E4M3
        >>> from mptorch.quant import block_pack, block_reduce_add
        >>> p = block_pack(torch.tensor([[1.0, 0.0625, 0.0625, 0.0] * 8]), MXFP8_E4M3)
        >>> block_reduce_add(p), block_reduce_add(p, mac=BinaryK(8, 4))
        (tensor([[9.]]), tensor([[8.]]))
    """
    if not isinstance(p, BlockPacked):
        raise TypeError(f"block_reduce_add takes a BlockPacked, got {type(p).__name__}")
    v = block_unpack(p, dtype=p.carrier).movedim(p.axis, -1)
    out = _per_block(v, p.fmt.block_size, lambda t: qsum(t, -1, mac))
    return out.movedim(-1, p.axis)


def block_dot(a: BlockPacked, b: BlockPacked, mac: Any = None) -> torch.Tensor:
    """Compute the dot product of each paired block (MPTorch's P3109 ``BlockDotProduct``).

    ``a`` and ``b`` must share the same shape, packed axis, and block size. Each
    paired block is decoded into the carrier and multiplied as a ``[1, k] @ [k, 1]``
    GEMM via :func:`~mptorch.quant.qbmm` under ``mac``. With ``mac=None``, uses
    ``torch.bmm`` in the carrier. A trailing partial block multiplies only its
    existing elements.

    Args:
        a: First packed operand.
        b: Second packed operand, matching the shape, packed axis, and block size of
            ``a``.
        mac: Dot-product arithmetic specification, as accepted by
            :func:`~mptorch.quant.qmatmul` (``None``, :class:`~mptorch.Number`,
            :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
            :class:`~mptorch.quant.BlockMac`, or
            :class:`~mptorch.quant.QMatmulFormats`). Default: ``None``.

    Returns:
        Tensor: Tensor with the operands' shape except the packed axis length is
        replaced by the number of blocks, in the carrier dtype.

    Example::

        >>> import torch
        >>> from mptorch import MXFP8_E4M3
        >>> from mptorch.quant import block_dot, block_pack
        >>> a = block_pack(torch.ones(1, 64), MXFP8_E4M3)
        >>> b = block_pack(torch.full((1, 64), 0.5), MXFP8_E4M3)
        >>> block_dot(a, b)
        tensor([[16., 16.]])
    """
    first = _same_layout((a, b), "block_dot")
    if a.fmt.block_size != b.fmt.block_size:
        raise ValueError(
            "block_dot pairs its operands' blocks, so they must have one block size, got "
            f"{a.fmt.block_size} and {b.fmt.block_size}"
        )
    carrier = _carrier((a, b))
    va = block_unpack(a, dtype=carrier).movedim(first.axis, -1)
    vb = block_unpack(b, dtype=carrier).movedim(first.axis, -1)
    pairs = torch.stack((va, vb), 0)

    def dots(t: torch.Tensor) -> torch.Tensor:
        lead, k = t.shape[1:-1], t.shape[-1]
        x = t[0].reshape(-1, 1, k)
        y = t[1].reshape(-1, k, 1)
        return qbmm(x, y, mac).reshape(lead)

    out = _per_block(pairs, a.fmt.block_size, dots)
    return out.movedim(-1, first.axis)
