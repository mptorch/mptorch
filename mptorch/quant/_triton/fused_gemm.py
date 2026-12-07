"""Fused on-the-fly load-quantize + carrier IEEE FP32 GEMM in Triton.

Eliminates intermediate quantized operand allocations and separate quantizer
kernel launches when a layer uses carrier-only ``FusedMac(None)`` accumulation
and at least one operand does not need its materialized quantized copy saved
for backward (inference / ``torch.no_grad()``, frozen weights, first layer, or
recomputed operands).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from . import triton_available
from .casts import (
    SLOT_NONE,
    apply_rne_slot,
    encode_det_slot,
)

_TL_SLOT_NONE = tl.constexpr(SLOT_NONE)

_FUSED_GEMM_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=8,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 16, "GROUP_M": 8},
        num_stages=2,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=2,
        num_warps=4,
    ),
]


_FUSED_GEMM_ACTIVE_CONFIGS = (
    _FUSED_GEMM_CONFIGS[-1:]
    if os.environ.get("MPTORCH_TRITON_FAST_AUTOTUNE") == "1"
    else _FUSED_GEMM_CONFIGS
)


@triton.autotune(configs=_FUSED_GEMM_ACTIVE_CONFIGS, key=["M", "N", "K", "A_KIND", "B_KIND"])
@triton.jit
def _fused_quant_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    HAS_BIAS: tl.constexpr,
    NARROW_IO: tl.constexpr,
    A_KIND: tl.constexpr,
    A_I0: tl.constexpr,
    A_I1: tl.constexpr,
    A_I2: tl.constexpr,
    A_I3: tl.constexpr,
    A_I4: tl.constexpr,
    A_I5: tl.constexpr,
    A_F0: tl.constexpr,
    A_F1: tl.constexpr,
    A_F2: tl.constexpr,
    A_F3: tl.constexpr,
    A_F4: tl.constexpr,
    B_KIND: tl.constexpr,
    B_I0: tl.constexpr,
    B_I1: tl.constexpr,
    B_I2: tl.constexpr,
    B_I3: tl.constexpr,
    B_I4: tl.constexpr,
    B_I5: tl.constexpr,
    B_F0: tl.constexpr,
    B_F1: tl.constexpr,
    B_F2: tl.constexpr,
    B_F3: tl.constexpr,
    B_F4: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_base = a_ptr + pid_b * stride_ab
    b_base = b_ptr + pid_b * stride_bb

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
        b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)

        a_ptrs = a_base + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak
        b_ptrs = b_base + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn

        a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0).to(tl.float32)
        if A_KIND != _TL_SLOT_NONE:
            a_tile = apply_rne_slot(
                a_tile,
                A_KIND,
                A_I0,
                A_I1,
                A_I2,
                A_I3,
                A_I4,
                A_I5,
                A_F0,
                A_F1,
                A_F2,
                A_F3,
                A_F4,
            )
            if NARROW_IO:
                a_tile = a_tile.to(a_ptr.dtype.element_ty).to(tl.float32)
            a_tile = tl.where(a_mask, a_tile, 0.0)

        b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0).to(tl.float32)
        if B_KIND != _TL_SLOT_NONE:
            b_tile = apply_rne_slot(
                b_tile,
                B_KIND,
                B_I0,
                B_I1,
                B_I2,
                B_I3,
                B_I4,
                B_I5,
                B_F0,
                B_F1,
                B_F2,
                B_F3,
                B_F4,
            )
            if NARROW_IO:
                b_tile = b_tile.to(b_ptr.dtype.element_ty).to(tl.float32)
            b_tile = tl.where(b_mask, b_tile, 0.0)

        acc = tl.dot(a_tile, b_tile, acc=acc, input_precision="ieee")

    if HAS_BIAS:
        bias_vals = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        if NARROW_IO:
            out_tile = (acc.to(c_ptr.dtype.element_ty).to(tl.float32) + bias_vals[None, :]).to(
                c_ptr.dtype.element_ty
            )
        else:
            out_tile = acc + bias_vals[None, :]
    else:
        out_tile = acc.to(c_ptr.dtype.element_ty) if NARROW_IO else acc

    c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, out_tile, mask=c_mask)


@triton_op("mptorch::triton_fused_quant_gemm", mutates_args={})
def _triton_fused_quant_gemm_op(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    trans_a: bool,
    trans_b: bool,
    a_ints: Sequence[int],
    a_floats: Sequence[float],
    b_ints: Sequence[int],
    b_floats: Sequence[float],
) -> torch.Tensor:
    """Batched 3D fused load-quantize + IEEE FP32 carrier GEMM.

    ``a`` has shape ``[B, M, K]`` (or ``[B, K, M]`` if ``trans_a``) and
    ``b`` has shape ``[B, K, N]`` (or ``[B, N, K]`` if ``trans_b``).
    """
    B = a.shape[0]
    M = a.shape[2] if trans_a else a.shape[1]
    K = a.shape[1] if trans_a else a.shape[2]
    N = b.shape[1] if trans_b else b.shape[2]

    out = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    if B == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        if bias is not None:
            out.add_(bias)
        return out

    stride_ab = a.stride(0)
    stride_am = a.stride(2) if trans_a else a.stride(1)
    stride_ak = a.stride(1) if trans_a else a.stride(2)

    stride_bb = b.stride(0)
    stride_bk = b.stride(2) if trans_b else b.stride(1)
    stride_bn = b.stride(1) if trans_b else b.stride(2)

    has_bias = bias is not None
    bias_tensor = bias.contiguous() if bias is not None else out
    narrow_io = a.dtype is not torch.float32

    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), B)

    wrap_triton(_fused_quant_gemm_kernel)[grid](
        a,
        b,
        out,
        bias_tensor,
        M,
        N,
        K,
        stride_ab,
        stride_am,
        stride_ak,
        stride_bb,
        stride_bk,
        stride_bn,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HAS_BIAS=has_bias,
        NARROW_IO=narrow_io,
        A_KIND=a_ints[0],
        A_I0=a_ints[1],
        A_I1=a_ints[2],
        A_I2=a_ints[3],
        A_I3=a_ints[4],
        A_I4=a_ints[5],
        A_I5=a_ints[6],
        A_F0=a_floats[0],
        A_F1=a_floats[1],
        A_F2=a_floats[2],
        A_F3=a_floats[3],
        A_F4=a_floats[4],
        B_KIND=b_ints[0],
        B_I0=b_ints[1],
        B_I1=b_ints[2],
        B_I2=b_ints[3],
        B_I3=b_ints[4],
        B_I4=b_ints[5],
        B_I5=b_ints[6],
        B_F0=b_floats[0],
        B_F1=b_floats[1],
        B_F2=b_floats[2],
        B_F3=b_floats[3],
        B_F4=b_floats[4],
    )
    return out


@_triton_fused_quant_gemm_op.register_fake
def _triton_fused_quant_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    trans_a: bool,
    trans_b: bool,
    a_ints: Sequence[int],
    a_floats: Sequence[float],
    b_ints: Sequence[int],
    b_floats: Sequence[float],
) -> torch.Tensor:
    B = a.shape[0]
    M = a.shape[2] if trans_a else a.shape[1]
    N = b.shape[1] if trans_b else b.shape[2]
    return torch.empty((B, M, N), device=a.device, dtype=a.dtype)


_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _check_slot_findings(slot: Any, dtype: torch.dtype) -> None:
    """Emit the same carrier/storage findings that ``Quant.__call__`` reports."""
    if slot is None:
        return
    spec = getattr(slot, "_spec", None)
    if spec is None:
        return
    from mptorch.number.base import _report_per_call

    found = spec.findings[False]
    if found is not None:
        _report_per_call(*found)
    stored = spec.stored[False].get(dtype)
    if stored is not None:
        _report_per_call(*stored)


def can_fuse_quant_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    quant_a: Any,
    quant_b: Any,
) -> tuple[list[int], list[float], list[int], list[float]] | None:
    """Return encoded slot tuples if ``a``/``b`` and ``quant_a``/``quant_b`` can
    run through the fused Triton load-quantize + carrier GEMM, else ``None``.

    At least one of ``quant_a`` or ``quant_b`` must be a non-None Triton-encoded
    deterministic ``Quant`` slot so plain unquantized carrier GEMMs stay on cuBLAS/SGEMM.
    """
    if quant_a is None and quant_b is None:
        return None
    if not (a.is_cuda and b.is_cuda):
        return None
    if a.dtype not in _SUPPORTED_DTYPES or b.dtype is not a.dtype:
        return None
    if not triton_available():
        return None
    enc_a = encode_det_slot(quant_a)
    if enc_a is None:
        return None
    enc_b = encode_det_slot(quant_b)
    if enc_b is None:
        return None
    _check_slot_findings(quant_a, a.dtype)
    _check_slot_findings(quant_b, b.dtype)
    return list(enc_a[0]), list(enc_a[1]), list(enc_b[0]), list(enc_b[1])


def triton_fused_quant_gemm_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    bias: torch.Tensor | None = None,
    a_ints: Sequence[int],
    a_floats: Sequence[float],
    b_ints: Sequence[int],
    b_floats: Sequence[float],
) -> torch.Tensor:
    """Run the fused Triton load-quantize + carrier GEMM on 2D tensors."""
    fuse_bias = bias if (bias is not None and bias.dtype is a.dtype and bias.dim() == 1) else None
    out = _triton_fused_quant_gemm_op(
        a.unsqueeze(0),
        b.unsqueeze(0),
        fuse_bias,
        trans_a,
        trans_b,
        a_ints,
        a_floats,
        b_ints,
        b_floats,
    ).squeeze(0)
    # detach(): a view of the op's result, returned from a layer's autograd
    # Function, would refuse an in-place op after the layer (factories/_hooks.py's
    # _unviewed says why); nothing else refers to the result.
    out = out.detach()
    if bias is not None and fuse_bias is None:
        return out + bias
    return out


def triton_fused_quant_gemm_nd(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    a_ints: Sequence[int],
    a_floats: Sequence[float],
    b_ints: Sequence[int],
    b_floats: Sequence[float],
) -> torch.Tensor:
    """Run the fused Triton load-quantize + carrier GEMM on 2D or batched ND tensors."""
    if a.dim() == 2 and b.dim() == 2:
        return (
            _triton_fused_quant_gemm_op(
                a.unsqueeze(0),
                b.unsqueeze(0),
                None,
                trans_a,
                trans_b,
                a_ints,
                a_floats,
                b_ints,
                b_floats,
            )
            .squeeze(0)
            .detach()
        )
    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_exp = a.expand(*batch_shape, a.shape[-2], a.shape[-1])
    b_exp = b.expand(*batch_shape, b.shape[-2], b.shape[-1])
    B = 1
    for d in batch_shape:
        B *= d
    # Reshape batch dims; if expanded with stride 0 on a broadcast dim, reshape
    # may materialize a copy only when needed.
    a_3d = a_exp.reshape(B, a.shape[-2], a.shape[-1])
    b_3d = b_exp.reshape(B, b.shape[-2], b.shape[-1])
    out = _triton_fused_quant_gemm_op(
        a_3d,
        b_3d,
        None,
        trans_a,
        trans_b,
        a_ints,
        a_floats,
        b_ints,
        b_floats,
    )
    return out.reshape(*batch_shape, out.shape[1], out.shape[2]).detach()
