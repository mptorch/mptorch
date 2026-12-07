"""Single-kernel Triton Walsh-Hadamard rotation (and fused rotate + Quant).

Implements the exact O(K log r) Sylvester-order Walsh-Hadamard butterfly in
SRAM/registers with inline 32-bit hash signs (matching ``rotation._signs`` bit
for bit), strided loading for arbitrary ``dim`` (eliminating ``movedim`` copies),
and optional fused epilogue deterministic quantization for ``_RotatedQuant``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from . import triton_available
from .casts import SLOT_FLOAT_LEN, SLOT_INT_LEN, apply_rne_slot, encode_det_slot

_MAX_TRITON_R = 1024
_NO_QUANT_INTS = [0] * SLOT_INT_LEN
_NO_QUANT_FLOATS = [0.0] * SLOT_FLOAT_LEN


@triton.jit
def _hadamard_hash_signs(ch_idx, seed_mix: tl.constexpr):
    """Exact Triton mirror of ``rotation._signs`` in uint32 arithmetic."""
    h = ch_idx.to(tl.uint32) ^ tl.full((), seed_mix, dtype=tl.uint32)
    h = ((h >> 16) ^ h) * tl.full((), 0x45D9F3B, dtype=tl.uint32)
    h = ((h >> 16) ^ h) * tl.full((), 0x45D9F3B, dtype=tl.uint32)
    h = (h >> 16) ^ h
    return tl.where((h & 1) != 0, -1.0, 1.0)


@triton.jit
def _fwht_kernel_last(
    x_ptr,
    y_ptr,
    total_blocks,
    n_blocks_per_row,
    inv_sqrt_r,
    seed_mix: tl.constexpr,
    SIGNED: tl.constexpr,
    INVERSE: tl.constexpr,
    R: tl.constexpr,
    LOG_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_QUANT: tl.constexpr,
    Q_KIND: tl.constexpr,
    Q_SIGNED: tl.constexpr,
    Q_I0: tl.constexpr,
    Q_I1: tl.constexpr,
    Q_I2: tl.constexpr,
    Q_I3: tl.constexpr,
    Q_I4: tl.constexpr,
    Q_F0: tl.constexpr,
    Q_F1: tl.constexpr,
    Q_F2: tl.constexpr,
    Q_F3: tl.constexpr,
    Q_F4: tl.constexpr,
):
    """Single-pass FWHT along the contiguous last axis (inner == 1).

    Each program handles ``BLOCK_M`` blocks of size ``R``. Uses the cyclic
    perfect-shuffle butterfly so every stage operates on adjacent pairs
    ``(a, b)`` with the exact same floating-point add/sub order as
    ``rotation._butterfly``.
    """
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < total_blocks
    r_idx = tl.arange(0, R)

    offs = m_idx[:, None].to(tl.int64) * R + r_idx[None, :]
    x_raw = tl.load(x_ptr + offs, mask=m_mask[:, None], other=0.0)
    orig_dtype = x_raw.dtype
    v = x_raw.to(tl.float32)

    if SIGNED:
        blk_in_row = m_idx % n_blocks_per_row
        ch = blk_in_row[:, None] * R + r_idx[None, :]
        signs = _hadamard_hash_signs(ch, seed_mix)
        if not INVERSE:
            v = v * signs

    for _ in tl.static_range(LOG_R):
        v3 = tl.reshape(v, [BLOCK_M, R // 2, 2])
        a, b = tl.split(v3)
        s = a + b
        d = a - b
        joined = tl.join(s, d)  # [BLOCK_M, R // 2, 2]
        v = tl.reshape(tl.trans(joined, (0, 2, 1)), [BLOCK_M, R])

    v = v * inv_sqrt_r

    if SIGNED:
        if INVERSE:
            v = v * signs

    out = v.to(orig_dtype)
    if HAS_QUANT:
        # Match _RotatedQuant: store rotated value in orig_dtype, then quantize in fp32
        vf = out.to(tl.float32)
        vf = apply_rne_slot(
            vf,
            Q_KIND,
            Q_SIGNED,
            Q_I0,
            Q_I1,
            Q_I2,
            Q_I3,
            Q_I4,
            Q_F0,
            Q_F1,
            Q_F2,
            Q_F3,
            Q_F4,
        )
        out = vf.to(orig_dtype)

    tl.store(y_ptr + offs, out, mask=m_mask[:, None])


@triton.jit
def _fwht_kernel_strided(
    x_ptr,
    y_ptr,
    outer_n,
    k_size,
    inner_n,
    n_blocks,
    inv_sqrt_r,
    seed_mix: tl.constexpr,
    SIGNED: tl.constexpr,
    INVERSE: tl.constexpr,
    R: tl.constexpr,
    LOG_R: tl.constexpr,
    BLOCK_I: tl.constexpr,
    HAS_QUANT: tl.constexpr,
    Q_KIND: tl.constexpr,
    Q_SIGNED: tl.constexpr,
    Q_I0: tl.constexpr,
    Q_I1: tl.constexpr,
    Q_I2: tl.constexpr,
    Q_I3: tl.constexpr,
    Q_I4: tl.constexpr,
    Q_F0: tl.constexpr,
    Q_F1: tl.constexpr,
    Q_F2: tl.constexpr,
    Q_F3: tl.constexpr,
    Q_F4: tl.constexpr,
):
    """Single-pass FWHT along an interior axis ``dim != -1`` on a contiguous tensor.

    Treats ``x`` as ``[outer_n, n_blocks, R, inner_n]``. Tiles ``BLOCK_I`` along
    the contiguous ``inner_n`` axis so global loads and stores are coalesced,
    avoiding any ``movedim`` copy.
    """
    pid_i = tl.program_id(0)
    pid_ob = tl.program_id(1)
    o_idx = pid_ob // n_blocks
    blk_idx = pid_ob % n_blocks

    i_idx = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    i_mask = i_idx < inner_n
    r_idx = tl.arange(0, R)

    base = (o_idx.to(tl.int64) * k_size + blk_idx.to(tl.int64) * R) * inner_n
    offs = base + r_idx[None, :].to(tl.int64) * inner_n + i_idx[:, None].to(tl.int64)
    x_raw = tl.load(x_ptr + offs, mask=i_mask[:, None], other=0.0)
    orig_dtype = x_raw.dtype
    v = x_raw.to(tl.float32)

    if SIGNED:
        ch = blk_idx * R + r_idx
        signs = _hadamard_hash_signs(ch, seed_mix)[None, :]
        if not INVERSE:
            v = v * signs

    for _ in tl.static_range(LOG_R):
        v3 = tl.reshape(v, [BLOCK_I, R // 2, 2])
        a, b = tl.split(v3)
        s = a + b
        d = a - b
        joined = tl.join(s, d)
        v = tl.reshape(tl.trans(joined, (0, 2, 1)), [BLOCK_I, R])

    v = v * inv_sqrt_r

    if SIGNED:
        if INVERSE:
            v = v * signs

    out = v.to(orig_dtype)
    if HAS_QUANT:
        vf = out.to(tl.float32)
        vf = apply_rne_slot(
            vf,
            Q_KIND,
            Q_SIGNED,
            Q_I0,
            Q_I1,
            Q_I2,
            Q_I3,
            Q_I4,
            Q_F0,
            Q_F1,
            Q_F2,
            Q_F3,
            Q_F4,
        )
        out = vf.to(orig_dtype)

    tl.store(y_ptr + offs, out, mask=i_mask[:, None])


def _choose_block_m(r: int) -> int:
    if r >= 512:
        return 2
    if r >= 256:
        return 4
    if r >= 128:
        return 8
    if r >= 64:
        return 16
    if r >= 32:
        return 32
    return 64


def _choose_block_i(r: int, inner_n: int) -> int:
    cap = _choose_block_m(r)
    bm = min(cap, 32)
    if inner_n <= 8:
        return max(2, min(bm, 8))
    if inner_n <= 16:
        return max(2, min(bm, 16))
    return max(2, bm)


@triton_op("mptorch::triton_hadamard_rotate", mutates_args={})
def _triton_hadamard_rotate_op(
    x: torch.Tensor,
    dim: int,
    r: int,
    signed: bool,
    seed: int,
    inverse: bool,
    has_quant: bool,
    q_ints: list[int],
    q_floats: list[float],
) -> torch.Tensor:
    xc = x.contiguous()
    y = torch.empty_like(xc)
    if xc.numel() == 0:
        return y

    d = dim % xc.ndim
    k_size = xc.shape[d]
    outer_n = math.prod(xc.shape[:d])
    inner_n = math.prod(xc.shape[d + 1 :])
    n_blocks = k_size // r
    log_r = r.bit_length() - 1
    seed_mix = (seed * 0x9E3779B9) & 0xFFFFFFFF
    inv_sqrt_r = float(torch.tensor(1.0 / math.sqrt(r), dtype=torch.float32).item())

    qi0, qi1, qi2, qi3, qi4, qi5, qi6 = q_ints
    qf0, qf1, qf2, qf3, qf4 = q_floats

    if inner_n == 1:
        total_blocks = outer_n * n_blocks
        block_m = _choose_block_m(r)
        grid = (triton.cdiv(total_blocks, block_m),)
        wrap_triton(_fwht_kernel_last)[grid](
            xc,
            y,
            total_blocks,
            n_blocks,
            inv_sqrt_r,
            seed_mix=seed_mix,
            SIGNED=signed,
            INVERSE=inverse,
            R=r,
            LOG_R=log_r,
            BLOCK_M=block_m,
            HAS_QUANT=has_quant,
            Q_KIND=qi0,
            Q_SIGNED=qi1,
            Q_I0=qi2,
            Q_I1=qi3,
            Q_I2=qi4,
            Q_I3=qi5,
            Q_I4=qi6,
            Q_F0=qf0,
            Q_F1=qf1,
            Q_F2=qf2,
            Q_F3=qf3,
            Q_F4=qf4,
        )
    else:
        block_i = _choose_block_i(r, inner_n)
        grid = (triton.cdiv(inner_n, block_i), outer_n * n_blocks)
        wrap_triton(_fwht_kernel_strided)[grid](
            xc,
            y,
            outer_n,
            k_size,
            inner_n,
            n_blocks,
            inv_sqrt_r,
            seed_mix=seed_mix,
            SIGNED=signed,
            INVERSE=inverse,
            R=r,
            LOG_R=log_r,
            BLOCK_I=block_i,
            HAS_QUANT=has_quant,
            Q_KIND=qi0,
            Q_SIGNED=qi1,
            Q_I0=qi2,
            Q_I1=qi3,
            Q_I2=qi4,
            Q_I3=qi5,
            Q_I4=qi6,
            Q_F0=qf0,
            Q_F1=qf1,
            Q_F2=qf2,
            Q_F3=qf3,
            Q_F4=qf4,
        )
    return y


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _, dim, r, signed, seed, inverse, _, _, _ = inputs
    ctx.meta = (dim, r, signed, seed, inverse)


def _backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
    dim, r, signed, seed, inverse = ctx.meta
    gx = _triton_hadamard_rotate_op(
        grad_out,
        dim,
        r,
        signed,
        seed,
        not inverse,
        False,
        _NO_QUANT_INTS,
        _NO_QUANT_FLOATS,
    )
    return gx, None, None, None, None, None, None, None, None


_triton_hadamard_rotate_op.register_autograd(_backward, setup_context=_setup_context)


def triton_hadamard_rotate(
    x: torch.Tensor,
    dim: int,
    r: int,
    signed: bool,
    seed: int,
    inverse: bool,
    quant: Any = None,
) -> torch.Tensor | None:
    """Run single-kernel Triton FWHT (optionally fused with ``quant``), or return ``None``."""
    if not triton_available():
        return None
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if r < 2 or r > _MAX_TRITON_R or (r & (r - 1)) != 0:
        return None
    if quant is not None:
        if torch.is_grad_enabled() and x.requires_grad:
            return None
        enc = encode_det_slot(quant)
        if enc is None:
            return None
        from .fused_gemm import _check_slot_findings

        _check_slot_findings(quant, x.dtype)
        q_ints, q_floats = list(enc[0]), list(enc[1])
        has_quant = True
    else:
        q_ints = _NO_QUANT_INTS
        q_floats = _NO_QUANT_FLOATS
        has_quant = False
    return _triton_hadamard_rotate_op(x, dim, r, signed, seed, inverse, has_quant, q_ints, q_floats)
