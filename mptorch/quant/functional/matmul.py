"""Differentiable matrix products: ``qmm``, ``qbmm``, and ``qmatmul``.

These are the recommended matrix-product functions for models. The twelve
``*_matmul*`` functions in ``mptorch.quant.ops`` form the low-level tier: one
non-differentiable function per kernel op with every integer argument spelled out.
The functions here sit above them, accepting a format object and supporting autograd.

``formats`` accepts five kinds of value, from simplest to most complete:

* ``None``: plain ``torch.matmul``, useful as an unquantized baseline.
* A :class:`~mptorch.Number`: for any elementwise format (``BinaryK``, ``SuperFP``,
  or ``FixedPoint``), shorthand for ``SplitMac(fmt, fmt)``, where one format rounds
  both products and running sums. For a ``BlockFormat``, shorthand for
  ``BlockMac(fmt)``, which packs both operands in that format and leaves the sum
  unrounded in the carrier.
* A :class:`~mptorch.quant.BlockMac`: the block formats of two packed operands and
  the arithmetic of their product (:func:`~mptorch.quant.block_matmul_formats`).
* A :class:`~mptorch.quant.SplitMac` or :class:`~mptorch.quant.FusedMac`: the
  dot-product arithmetic. Placing a :class:`~mptorch.quant.Palette` in any slot
  selects a format per output element and requires ``prec_idx``. Its ``carrier``
  sets the floating-point arithmetic used for the product (binary64 with
  ``carrier=torch.float64``, never narrower than the operands).
* A :class:`~mptorch.quant.QMatmulFormats`: the arithmetic of each pass and the
  operand quantizers, covering everything a layer can vary.

Every value other than ``QMatmulFormats`` is converted into a ``QMatmulFormats``
(cached for a ``Number`` or mac), so all calls share one implementation.
"""

from functools import lru_cache
from typing import Any

import torch

from mptorch.number import BlockFormat, Number

from ..factories.matmul import block_matmul_formats, matmul_formats
from ..mac import BlockMac, FusedMac, SplitMac
from ..modules.format import QMatmulFormats
from ..modules.linear import _NoGradCtx
from ..modules.matmul import CustomArithMatmul

__all__ = ["qmm", "qbmm", "qmatmul", "as_matmul_formats"]


@lru_cache(maxsize=128)
def _formats_for(spelling: Any, prec_idx: Any = None) -> QMatmulFormats:
    """Return the ``QMatmulFormats`` for a format object and ``prec_idx``, built once.

    Cached for the same reason ``spec_for_mac`` is: a call such as
    ``qmatmul(a, b, BinaryK(8, 4))`` in a loop must not pay 2.3 to 6.4
    microseconds to resolve the format again on every call. A bare ``Number``
    is expanded *inside* the cache, so that it costs one lookup instead of
    building a new ``SplitMac`` (and the two ``Palette`` objects it holds) on
    every call. ``prec_idx`` is part of the key by identity, since a tensor
    cannot be hashed by value, and that is the right key: a map rebuilt on
    every call misses both this cache and the C++ cache of maps whose bounds
    were already checked (``csrc/common/gemm_host.h``), while a map kept and
    reused hits both.
    """
    if isinstance(spelling, BlockFormat):
        spelling = BlockMac(spelling)
    elif isinstance(spelling, Number):
        spelling = SplitMac(spelling, spelling)
    if isinstance(spelling, BlockMac):
        if prec_idx is not None:
            raise ValueError("prec_idx selects a palette entry, and a block format has none")
        return block_matmul_formats(spelling)
    if isinstance(spelling, SplitMac | FusedMac):
        return matmul_formats(spelling, prec_idx=prec_idx)
    return spelling.matmul()


def as_matmul_formats(formats: Any, prec_idx: torch.Tensor | None = None) -> QMatmulFormats:
    """Convert any accepted ``formats`` value to a ``QMatmulFormats``.

    This helper is the single place that resolves the five value kinds documented in
    the module docstring, so :func:`~mptorch.quant.qmatmul` and
    :class:`~mptorch.quant.QMatmul` accept the exact same inputs.

    Args:
        formats: Matrix-product arithmetic specification. Accepts ``None``, a
            :class:`~mptorch.Number`, a :class:`~mptorch.quant.SplitMac`, a
            :class:`~mptorch.quant.FusedMac`, a :class:`~mptorch.quant.BlockMac`, or a
            :class:`~mptorch.quant.QMatmulFormats`.
        prec_idx: Forward-pass palette index map for a ``SplitMac`` or ``FusedMac``
            containing a palette. Default: ``None``.

    Returns:
        QMatmulFormats: ``formats`` itself if it is already one, an empty
        ``QMatmulFormats()`` for ``None``, or the cached container built from the
        format or mac.

    Raises:
        ValueError: If ``prec_idx`` is passed with ``None``, a block format (which has
            no palette), or a ``QMatmulFormats`` (whose maps are already bound by
            :func:`~mptorch.quant.matmul_formats`).
        TypeError: If ``formats`` is not one of the accepted types.
    """
    if formats is None:
        if prec_idx is not None:
            raise ValueError("prec_idx has no meaning without a format to select")
        return QMatmulFormats()
    if isinstance(formats, QMatmulFormats):
        if prec_idx is not None:
            raise ValueError(
                "a QMatmulFormats already carries its math hooks: give prec_idx to the "
                "factory that built it (mptorch.quant.matmul_formats) rather than to the call"
            )
        return formats
    from ..instrument.recipe import GemmFormats

    if isinstance(formats, GemmFormats):
        if prec_idx is not None:
            raise ValueError(
                "GemmFormats builds its own matmul container: pass prec_idx via "
                "set_palette_maps_ on a QMatmul(formats) module, or pass SplitMac/FusedMac "
                "directly with prec_idx"
            )
        return _formats_for(formats, None)
    if not isinstance(formats, Number | SplitMac | FusedMac | BlockMac):
        raise TypeError(
            "formats must be None, a Number, a SplitMac/FusedMac/BlockMac, a GemmFormats "
            f"or a QMatmulFormats, got {type(formats).__name__}"
        )
    return _formats_for(formats, prec_idx)


def qmatmul(
    a: torch.Tensor,
    b: torch.Tensor,
    formats: Any = None,
    *,
    prec_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``torch.matmul(a, b)`` in the arithmetic described by ``formats``.

    Accepts every operand shape supported by ``torch.matmul``: a 1D operand on either
    side is promoted to a matrix, and leading batch dimensions of any rank broadcast
    against each other. The operation is differentiable in both operands, and each
    gradient is computed in the arithmetic of its own hook. Float64 operands use a
    binary64 carrier, and all other float dtypes use binary32 unless a mac sets
    ``carrier=torch.float64``. Each pass checks the formats against its carrier and
    emits :class:`~mptorch.FormatRangeWarning` for any range the carrier cannot hold.

    Two operand shapes avoid copies:

    * An operand that is the transpose of a contiguous tensor (``q @ k.mT``) sets the
      kernel transpose flag instead of copying.
    * ``[..., M, K] @ [K, N]`` merges leading batch dimensions into ``M``, running one
      large GEMM instead of a batch of small ones.

    Both optimizations produce bit-identical results to the batched computation,
    including under stochastic rounding, because each output element draws its random
    bits from a stream keyed by its output index.

    Args:
        a: Left operand tensor, 1D or higher.
        b: Right operand tensor, 1D or higher, with the same dtype as ``a``.
        formats: Matrix-product arithmetic specification. Accepts ``None``, a
            :class:`~mptorch.Number`, a :class:`~mptorch.quant.SplitMac`, a
            :class:`~mptorch.quant.FusedMac`, a :class:`~mptorch.quant.BlockMac`, or a
            :class:`~mptorch.quant.QMatmulFormats`. See the module docstring for how
            each value is interpreted. Default: ``None`` (plain ``torch.matmul``).
        prec_idx: Integer map shaped like the forward output (``[M, N]``, ``[M, 1]``,
            or ``[1, N]``, optionally batched) selecting a palette entry per output
            element. Required for palette formats and rejected by all others. Applies
            to the forward pass only; pass ``agrad_prec_idx`` and ``bgrad_prec_idx``
            to :func:`~mptorch.quant.matmul_formats` for backward-pass maps.
            Default: ``None``.

    Returns:
        Tensor: ``a @ b`` in the operand dtype with the output shape of
        ``torch.matmul``.

    Raises:
        ValueError: For a palette without ``prec_idx``, a ``prec_idx`` without a
            palette, or a ``carrier`` narrower than the operands.
        TypeError: If ``formats`` is not one of the accepted types.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import SplitMac, qmatmul
        >>> a, b = torch.randn(5, 2, 4, 8), torch.randn(8, 3)
        >>> qmatmul(a, b, BinaryK(8, 4)).shape
        torch.Size([5, 2, 4, 3])
        >>> qmatmul(a, b, SplitMac(BinaryK(8, 4), acc=None)).shape
        torch.Size([5, 2, 4, 3])
    """
    fmts = as_matmul_formats(formats, prec_idx)
    if not torch.is_grad_enabled():
        return CustomArithMatmul.forward(_NoGradCtx(), a, b, fmts)
    return CustomArithMatmul.apply(a, b, fmts)


def qmm(
    a: torch.Tensor,
    b: torch.Tensor,
    formats: Any = None,
    *,
    prec_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`qmatmul` restricted to two 2D matrices, analogous to ``torch.mm``.

    Args:
        a: Left ``[M, K]`` matrix.
        b: Right ``[K, N]`` matrix of the same dtype as ``a``.
        formats: Matrix-product arithmetic specification, as accepted by
            :func:`qmatmul` (``None``, :class:`~mptorch.Number`,
            :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
            :class:`~mptorch.quant.BlockMac`, or
            :class:`~mptorch.quant.QMatmulFormats`). Default: ``None``.
        prec_idx: Forward-pass palette index map, as in :func:`qmatmul`.
            Default: ``None``.

    Returns:
        Tensor: The ``[M, N]`` matrix product.

    Raises:
        ValueError: If either operand is not 2D, or for any validation error raised by
            :func:`qmatmul`.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import qmm
        >>> qmm(torch.randn(4, 8), torch.randn(8, 3), BinaryK(8, 4)).shape
        torch.Size([4, 3])
    """
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"qmm expects 2D tensors, got {a.dim()}D and {b.dim()}D")
    return qmatmul(a, b, formats, prec_idx=prec_idx)


def qbmm(
    a: torch.Tensor,
    b: torch.Tensor,
    formats: Any = None,
    *,
    prec_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`qmatmul` restricted to two 3D batches of matrices, analogous to ``torch.bmm``.

    Unlike :func:`qmatmul`, this function does not broadcast batch dimensions: the two
    batch sizes must match, as required by ``torch.bmm``.

    Args:
        a: Left ``[B, M, K]`` batch of matrices.
        b: Right ``[B, K, N]`` batch of matrices of the same dtype as ``a``.
        formats: Matrix-product arithmetic specification, as accepted by
            :func:`qmatmul` (``None``, :class:`~mptorch.Number`,
            :class:`~mptorch.quant.SplitMac`, :class:`~mptorch.quant.FusedMac`,
            :class:`~mptorch.quant.BlockMac`, or
            :class:`~mptorch.quant.QMatmulFormats`). Default: ``None``.
        prec_idx: Forward-pass palette index map, as in :func:`qmatmul`.
            Default: ``None``.

    Returns:
        Tensor: The ``[B, M, N]`` batch of matrix products.

    Raises:
        ValueError: If either operand is not 3D, if the batch sizes differ, or for any
            validation error raised by :func:`qmatmul`.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import FusedMac, qbmm
        >>> a, b = torch.randn(2, 4, 8), torch.randn(2, 8, 3)
        >>> qbmm(a, b, FusedMac(BinaryK(8, 4))).shape
        torch.Size([2, 4, 3])
    """
    if a.dim() != 3 or b.dim() != 3:
        raise ValueError(f"qbmm expects 3D tensors, got {a.dim()}D and {b.dim()}D")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"qbmm expects equal batch dimensions, got {a.shape[0]} and {b.shape[0]}")
    return qmatmul(a, b, formats, prec_idx=prec_idx)
