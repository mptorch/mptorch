"""Walsh-Hadamard rotations along a product's reduction axis.

Because a block format shares one scale per block, a single outlier degrades
precision across its entire block. Rotating both operands of a matrix product along
``K`` before quantization spreads outliers across the block while preserving the
exact product: ``(x R)(W R)^T = x W^T`` for any orthonormal ``R`` (see
:doc:`/kernels/block`, "Rotating before block quantization").

``R`` is block-diagonal: ``D`` times the orthonormal Walsh-Hadamard transform of
order ``r`` repeated along ``K``, where ``D`` is a diagonal of ``+1`` and ``-1``
(``signed=True``) or the identity. :class:`Hadamard` configures the rotation and
:func:`hadamard_rotate` applies it. Setting ``rotation`` on
:class:`~mptorch.quant.GemmFormats` rotates forward-pass operands before quantization
and rotates backward-pass gradients back out of the rotated basis.

The transform runs as an O(K log r) butterfly of additions in the carrier rather than
a matrix multiply. Additions produce bit-identical results across backends and
``torch.backends`` settings (avoiding TF32 on CUDA) and trace cleanly under Dynamo.
Random signs are computed on device via an integer hash of the seed and channel
index, leaving stochastic-rounding RNG streams untouched and matching across devices.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .._opaque import _opaque_backward
from ..ops._checks import _call_carrier, _checked_carrier, _narrowed

_SEED_LIMIT = 2**31


@dataclass(frozen=True)
class Hadamard:
    """Orthonormal Walsh-Hadamard rotation along a product's reduction axis.

    ``R`` is block-diagonal with blocks of ``size`` channels along ``K``, each
    applying the Walsh-Hadamard transform of order ``size`` scaled by
    ``1 / sqrt(size)``. When ``signed=True``, channels are first multiplied by random
    ``+1`` / ``-1`` signs derived from ``seed`` (QuaRot's randomized Hadamard) to
    break up outliers aligned with the transform. If ``size`` does not divide ``K``,
    blocks use the largest power of two dividing both (no rotation when that is 1).

    Pass this as ``rotation`` on :class:`~mptorch.quant.GemmFormats` to rotate
    forward-pass operands before quantization and rotate gradients back, or invoke
    :func:`hadamard_rotate` directly.

    Args:
        size: Order of each transform block (a power of two, at least 2).
        signed: Multiply by random channel signs before the transform.
            Default: ``True``.
        seed: Hash seed for random signs, in ``[0, 2**31)``. Default: ``0``.
        carrier: Carrier dtype for the rotation, as in
            :class:`~mptorch.quant.Quant`. Default: ``None`` (binary32 for
            float16/bfloat16/float32, binary64 for float64).

    Raises:
        TypeError: For ``size``, ``signed``, ``seed``, or ``carrier`` of the wrong
            type.
        ValueError: For a ``size`` that is not a power of two >= 2, a ``seed``
            outside ``[0, 2**31)``, or an unsupported ``carrier`` dtype.

    Example::

        >>> from mptorch import MXFP4_E2M1
        >>> from mptorch.quant import BlockMac, GemmFormats, Hadamard
        >>> gf = GemmFormats(fwd_mac=BlockMac(MXFP4_E2M1), rotation=Hadamard(128))
    """

    size: int
    signed: bool = True
    seed: int = 0
    carrier: torch.dtype | None = None

    def __post_init__(self) -> None:
        if type(self.size) is not int:
            raise TypeError(f"Hadamard's size is an int, got {self.size!r}")
        if self.size < 2 or self.size & (self.size - 1):
            raise ValueError(
                f"Hadamard's size is the order of a Walsh-Hadamard transform, a power of two of "
                f"at least 2, got {self.size}"
            )
        if type(self.signed) is not bool:
            raise TypeError(f"Hadamard's signed is True or False, got {self.signed!r}")
        if type(self.seed) is not int:
            raise TypeError(f"Hadamard's seed is an int, got {self.seed!r}")
        if not 0 <= self.seed < _SEED_LIMIT:
            raise ValueError(f"Hadamard's seed is in [0, 2**31), got {self.seed}")
        _checked_carrier(self.carrier)

    def block(self, k: int) -> int:
        """The order of the blocks a ``k``-channel axis is rotated in: the
        largest power of two dividing both ``k`` and ``size``, which is 1 (no
        rotation) for an odd ``k``."""
        return math.gcd(self.size, k)

    def label(self) -> str:
        """``H128`` or ``DH128``: the transform, with ``D`` for the signs."""
        return f"{'DH' if self.signed else 'H'}{self.size}"


def _signs(k: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``k`` signs, +1 or -1, one per channel: the low bit of a 32-bit
    integer hash of the channel's index and the seed, computed on ``device``.

    Every intermediate stays below 2^59, inside int64, so the hash is exact
    on every backend: a 32-bit value times the 27-bit multiplier, masked
    back to 32 bits after each product."""
    mask = 0xFFFFFFFF
    x = torch.arange(k, device=device, dtype=torch.int64) ^ ((seed * 0x9E3779B9) & mask)
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    x = (x >> 16) ^ x
    return (1 - 2 * (x & 1)).to(dtype)


def _butterfly(x: torch.Tensor, r: int) -> torch.Tensor:
    """``x``'s last axis times the Walsh-Hadamard matrix of order ``r``
    (unscaled, Sylvester's order), block by block: log2(r) stages of
    ``(a + b, a - b)``, each pair ``h`` channels apart."""
    shape = x.shape
    blocks = x.reshape(-1, shape[-1] // r, r)
    rows, n = blocks.shape[0], blocks.shape[1]
    h = 1
    while h < r:
        pairs = blocks.view(rows, n, r // (2 * h), 2, h)
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        blocks = torch.stack((a + b, a - b), dim=-2).view(rows, n, r)
        h *= 2
    return blocks.reshape(shape)


def _store(y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A result computed in its carrier, stored in ``dtype`` with one rounding."""
    if y.dtype is dtype:
        return y
    if y.dtype is torch.float64:
        return _narrowed(y, dtype)
    return y.to(dtype)


def hadamard_rotate(
    x: torch.Tensor,
    rotation: Hadamard,
    dim: int = -1,
    *,
    inverse: bool = False,
    carrier: torch.dtype | None = None,
) -> torch.Tensor:
    """Rotate ``x`` along ``dim`` by ``rotation`` (or its inverse ``R^T``).

    The forward rotation multiplies by signs ``D`` and applies the scaled
    Walsh-Hadamard transform to blocks of ``rotation.block(k)`` channels, where
    ``k = x.shape[dim]``. Because the transform is symmetric and orthonormal
    (``R^-1 = R^T``), the inverse applies the transform first and then ``D``.
    Computation runs in the carrier with one rounding per butterfly stage and one for
    scaling by ``1 / sqrt(r)``, storing the result in the dtype of ``x``. Axes not
    divisible by any power of two above 1 are returned unchanged.

    Args:
        x: Input floating-point tensor.
        rotation: Rotation configuration.
        dim: Axis to rotate along. Default: ``-1``.
        inverse: Apply ``R^T`` instead of ``R``. Default: ``False``.
        carrier: Carrier dtype (never narrower than ``x``). Default: ``None`` (uses
            ``rotation.carrier``, or binary32 for float16/bfloat16/float32 and
            binary64 for float64).

    Returns:
        torch.Tensor: Rotated tensor with the dtype and shape of ``x``.

    Raises:
        TypeError: If ``carrier`` is not a ``torch.dtype`` or ``None``.
        ValueError: If ``carrier`` is narrower than ``x`` or not a supported carrier.

    Example::

        >>> import torch
        >>> from mptorch.quant import Hadamard, hadamard_rotate
        >>> x = torch.randn(4, 64)
        >>> back = hadamard_rotate(hadamard_rotate(x, Hadamard(32)), Hadamard(32), inverse=True)
        >>> bool(torch.allclose(back, x, atol=1e-6))
        True
    """
    k = x.shape[dim]
    r = rotation.block(k)
    if r == 1:
        return x
    wide, _ = _call_carrier(
        _checked_carrier(carrier if carrier is not None else rotation.carrier), x.dtype
    )
    if not wide and x.is_cuda:
        from .._triton import triton_available

        if triton_available():
            from .._triton.hadamard import triton_hadamard_rotate

            triton_out = triton_hadamard_rotate(x, dim, r, rotation.signed, rotation.seed, inverse)
            if triton_out is not None:
                return triton_out
    c = torch.float64 if wide else torch.float32
    moved = dim not in (-1, x.dim() - 1)
    t = (x.movedim(dim, -1) if moved else x).to(c)
    signs = _signs(k, rotation.seed, x.device, c) if rotation.signed else None
    if signs is not None and not inverse:
        t = t * signs
    t = _butterfly(t, r) * torch.tensor(1 / math.sqrt(r), dtype=c, device=x.device)
    if signs is not None and inverse:
        t = t * signs
    y = _store(t, x.dtype)
    return y.movedim(-1, dim) if moved else y


class _Rotation(torch.autograd.Function):
    """``hadamard_rotate(x, rotation, dim)`` with the inverse rotation as its
    backward: the gradient rotated back exactly as ``_RotatedGrad`` rotates
    it, rather than autograd's reversal of the butterfly's stages. Flash
    attention rotates ``q`` and ``k`` whole with it, outside its tile loop,
    so that their gradients are summed over the tiles in the rotated basis
    and rotated back once."""

    @staticmethod
    def forward(ctx, x, rotation, dim):
        with torch._C.DisableTorchFunction():
            ctx.rotation, ctx.dim = rotation, dim
            return hadamard_rotate(x, rotation, dim)

    @staticmethod
    def backward(ctx, *grads):
        with _opaque_backward():
            return hadamard_rotate(grads[0], ctx.rotation, ctx.dim, inverse=True), None, None


class _RotatedQuant:
    """An operand slot that rotates along K, then runs the slot's quantizer
    (or nothing, for an empty slot).

    K is the last axis of a Linear's input and weight and of a matmul's
    ``a`` (``dim=-1``), and axis -2 of a matmul's ``b`` (``dim=-2``), whose
    rotation is ``R^T b``; a 1D ``b`` is rotated along its only axis. The
    attributes are read by ``_saved._known``, which counts the slot
    stateless when its quantizer is, and by ``QPackedLinear``."""

    def __init__(self, rotation: Hadamard, quant: Callable | None, dim: int) -> None:
        self.rotation, self.quant, self.dim = rotation, quant, dim

    def __call__(self, x: Any) -> Any:
        d = self.dim if x.dim() > 1 else -1
        if self.quant is not None and x.is_cuda:
            k = x.shape[d]
            r = self.rotation.block(k)
            if r > 1:
                wide, _ = _call_carrier(_checked_carrier(self.rotation.carrier), x.dtype)
                if not wide:
                    from .._triton import triton_available

                    if triton_available():
                        from .._triton.hadamard import triton_hadamard_rotate

                        triton_out = triton_hadamard_rotate(
                            x,
                            d,
                            r,
                            self.rotation.signed,
                            self.rotation.seed,
                            False,
                            quant=self.quant,
                        )
                        if triton_out is not None:
                            return triton_out
        rotated = hadamard_rotate(x, self.rotation, d)
        return self.quant(rotated) if self.quant is not None else rotated

    def __repr__(self) -> str:
        return f"rotate {self.rotation.label()}, then {self.quant!r}"


class _RotatedGrad:
    """A gradient hook whose result is rotated back along K.

    The Functions pass gradients straight through the operand quantizers,
    so a hook over rotated operands returns its operand's gradient in the
    rotated basis: ``dX R`` for ``dX``. The hook's result is ``[..., K]``
    for a Linear's input and weight and a matmul's ``a`` (``dim=-1``), and
    ``[..., K, N]`` for a matmul's ``b`` (``dim=-2``): the Function promotes
    a 1D operand before it calls the hook."""

    def __init__(self, rotation: Hadamard, hook: Callable, dim: int) -> None:
        self.rotation, self.hook, self.dim = rotation, hook, dim

    def __call__(self, grad: torch.Tensor, operand: Any) -> torch.Tensor:
        return hadamard_rotate(self.hook(grad, operand), self.rotation, self.dim, inverse=True)
