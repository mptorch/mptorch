"""Opt-in hardware FP8 and MXFP8 Tensor Core GEMMs in Triton (``sm_89+``).

These kernels use native FP8 Tensor Core MMA instructions (``tl.dot`` on
``tl.float8e4nv`` / ``tl.float8e5`` with FP32 accumulation), whose internal
accumulation tree order differs from sequential IEEE FP32 FMA. They are
strictly **opt-in** via ``FusedMac(None, tensor_core=True)`` or
``BlockMac(..., acc=None, tensor_core=True)`` and are never enabled by default.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from mptorch.number import Domain, OCPFloat, RoundMode, SaturationMode
from mptorch.quant.ops._params import mxfp8_format_is_e5m2 as mxfp8_format_is_e5m2

from . import triton_available

# FP8 operand format codes for _fp8_tc_gemm_kernel
FP8_E4M3_SAT = 0
FP8_E5M2_SAT = 1
FP8_E5M2_NONSAT = 2
FP8_E4M3_NONSAT = 3

_TL_FP8_E4M3_SAT = tl.constexpr(FP8_E4M3_SAT)
_TL_FP8_E5M2_SAT = tl.constexpr(FP8_E5M2_SAT)
_TL_FP8_E5M2_NONSAT = tl.constexpr(FP8_E5M2_NONSAT)
_TL_FP8_E4M3_NONSAT = tl.constexpr(FP8_E4M3_NONSAT)


def require_fp8_tensor_core(device: torch.device) -> None:
    """Validate that ``device`` supports Triton FP8 Tensor Core GEMMs (``sm_89+``)."""
    if device.type != "cuda":
        raise RuntimeError(
            f"tensor_core=True requires a CUDA device with compute capability >= 8.9, got {device}"
        )
    if not triton_available():
        raise RuntimeError(
            "tensor_core=True requires Triton to be installed and enabled (MPTORCH_TRITON != 0)"
        )
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9):
        raise RuntimeError(
            f"tensor_core=True requires CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell), "
            f"got sm_{major}{minor}"
        )


def _ocp_fp8_code(fmt: Any) -> int | None:
    if not isinstance(fmt, OCPFloat):
        return None
    if fmt.man_bits == 3 and fmt.exp_bits == 4 and fmt.bias == 7 and fmt.reserved_codes == 1:
        if fmt.saturation is SaturationMode.SAT_FINITE:
            return FP8_E4M3_SAT
        if fmt.saturation is SaturationMode.SAT_NONE and fmt.domain is Domain.FINITE:
            return FP8_E4M3_NONSAT
    if fmt.man_bits == 2 and fmt.exp_bits == 5 and fmt.bias == 15 and fmt.reserved_codes == 4:
        if fmt.saturation is SaturationMode.SAT_FINITE:
            return FP8_E5M2_SAT
        if fmt.saturation is SaturationMode.SAT_NONE and fmt.domain is Domain.EXTENDED:
            return FP8_E5M2_NONSAT
    return None


def fp8_format_code(slot: Any) -> int | None:
    """Return the FP8 Tensor Core format code for an ``OCPFloat`` RNE ``Quant``
    slot (``OFP8_E4M3`` or ``OFP8_E5M2``), or ``None`` if incompatible."""
    from mptorch.quant.mac import Quant

    if type(slot) is not Quant or slot.inplace:
        return None
    if slot.rounding is not RoundMode.RNE:
        return None
    if slot.carrier is not None and slot.carrier is not torch.float32:
        return None
    return _ocp_fp8_code(slot.fmt)


# Scale modes for _fp8_tc_gemm_kernel
SCALE_NONE = 0
SCALE_TENSOR = 1
SCALE_ROW = 2
_TL_SCALE_TENSOR = tl.constexpr(SCALE_TENSOR)
_TL_SCALE_ROW = tl.constexpr(SCALE_ROW)


def fp8_slot_spec(slot: Any, *, allow_row: bool = True) -> tuple[int, int, Any] | None:
    """Return ``(fmt_code, scale_mode, scaled_slot_or_none)`` for an FP8 TC operand.

    Accepts RNE ``Quant(OFP8_E4M3/E5M2)`` as well as RNE
    ``ScaledQuant(OFP8_E4M3/E5M2, granularity="tensor"|"row")`` (with
    ``granularity="row"`` allowed when the scaled axis is the contracting axis,
    so the per-row scale factors cleanly into the GEMM epilogue).
    """
    from mptorch.quant.scaled import ScaledQuant

    code = fp8_format_code(slot)
    if code is not None:
        return (code, SCALE_NONE, None)
    if type(slot) is ScaledQuant:
        if slot.rounding is not RoundMode.RNE:
            return None
        if slot.carrier is not None and slot.carrier is not torch.float32:
            return None
        code = _ocp_fp8_code(slot.fmt)
        if code is None:
            return None
        if slot.granularity == "tensor":
            return (code, SCALE_TENSOR, slot)
        if slot.granularity == "row" and allow_row and slot.axis == -1:
            return (code, SCALE_ROW, slot)
    return None


def compute_fp8_tc_scale(x: torch.Tensor, scaled_slot: Any, scale_mode: int) -> torch.Tensor | None:
    """Compute the FP32 scale tensor for a ``ScaledQuant`` FP8 TC operand."""
    if scale_mode == SCALE_NONE or scaled_slot is None:
        return None
    from mptorch.quant.ops.block import _amax
    from mptorch.quant.scaled import _maxabs

    if scale_mode == SCALE_TENSOR:
        return scaled_slot._scale(_amax(x), torch.float32).reshape(1)
    # SCALE_ROW: last dim of x is K (reduced), leading dims match (B, M) or (B, N)
    return scaled_slot._scale(_maxabs(x).squeeze(-1), torch.float32)


@triton.jit
def _cast_to_fp8(x, FMT_CODE: tl.constexpr):
    """Convert FP32 tile ``x`` to hardware FP8 matching OCP E4M3/E5M2 saturation."""
    if FMT_CODE == _TL_FP8_E4M3_SAT:
        clamped = tl.where(x == x, tl.minimum(tl.maximum(x, -448.0), 448.0), x)
        return clamped.to(tl.float8e4nv)
    elif FMT_CODE == _TL_FP8_E4M3_NONSAT:
        # Values >= 464.0 (midway between 448 and 480) or +/-Inf become NaN in
        # non-saturating OFP8_E4M3.
        ovf = tl.abs(x) >= 464.0
        clean = tl.where(ovf, float("nan"), x)
        return clean.to(tl.float8e4nv)
    elif FMT_CODE == _TL_FP8_E5M2_SAT:
        clamped = tl.where(x == x, tl.minimum(tl.maximum(x, -57344.0), 57344.0), x)
        return clamped.to(tl.float8e5)
    else:
        return x.to(tl.float8e5)


_FP8_TC_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=3,
        num_warps=8,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
]


_FP8_TC_ACTIVE_CONFIGS = (
    _FP8_TC_CONFIGS[-1:]
    if os.environ.get("MPTORCH_TRITON_FAST_AUTOTUNE") == "1"
    else _FP8_TC_CONFIGS
)


@triton.autotune(
    configs=_FP8_TC_ACTIVE_CONFIGS, key=["M", "N", "K", "FMT_A", "FMT_B", "SCALE_A", "SCALE_B"]
)
@triton.jit
def _fp8_tc_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    sa_ptr,
    sb_ptr,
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
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    HAS_BIAS: tl.constexpr,
    NARROW_IO: tl.constexpr,
    FMT_A: tl.constexpr,
    FMT_B: tl.constexpr,
    SCALE_A: tl.constexpr,
    SCALE_B: tl.constexpr,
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

    if SCALE_A == _TL_SCALE_TENSOR:
        sa_scalar = tl.load(sa_ptr).to(tl.float32)
    elif SCALE_A == _TL_SCALE_ROW:
        sa_vec = tl.load(
            sa_ptr + pid_b * stride_sab + offs_m * stride_sam,
            mask=offs_m < M,
            other=1.0,
        ).to(tl.float32)
    if SCALE_B == _TL_SCALE_TENSOR:
        sb_scalar = tl.load(sb_ptr).to(tl.float32)
    elif SCALE_B == _TL_SCALE_ROW:
        sb_vec = tl.load(
            sb_ptr + pid_b * stride_sbb + offs_n * stride_sbn,
            mask=offs_n < N,
            other=1.0,
        ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
        b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)

        a_tile = tl.load(
            a_base + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
            mask=a_mask,
            other=0.0,
        ).to(tl.float32)
        b_tile = tl.load(
            b_base + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=b_mask,
            other=0.0,
        ).to(tl.float32)

        if SCALE_A == _TL_SCALE_TENSOR:
            a_tile = a_tile * sa_scalar
        elif SCALE_A == _TL_SCALE_ROW:
            a_tile = a_tile * sa_vec[:, None]
        if SCALE_B == _TL_SCALE_TENSOR:
            b_tile = b_tile * sb_scalar
        elif SCALE_B == _TL_SCALE_ROW:
            b_tile = b_tile * sb_vec[None, :]

        a_fp8 = _cast_to_fp8(a_tile, FMT_A)
        b_fp8 = _cast_to_fp8(b_tile, FMT_B)
        acc = tl.dot(a_fp8, b_fp8, acc=acc)

    if SCALE_A == _TL_SCALE_TENSOR:
        acc = tl.div_rn(acc, sa_scalar)
    elif SCALE_A == _TL_SCALE_ROW:
        acc = tl.div_rn(acc, sa_vec[:, None])
    if SCALE_B == _TL_SCALE_TENSOR:
        acc = tl.div_rn(acc, sb_scalar)
    elif SCALE_B == _TL_SCALE_ROW:
        acc = tl.div_rn(acc, sb_vec[None, :])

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


@triton_op("mptorch::triton_fp8_tc_gemm", mutates_args={})
def _triton_fp8_tc_gemm_op(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    trans_a: bool,
    trans_b: bool,
    fmt_a: int,
    fmt_b: int,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    scale_a_mode: int = 0,
    scale_b_mode: int = 0,
) -> torch.Tensor:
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

    sa_tensor = scale_a.contiguous() if scale_a is not None else out
    sb_tensor = scale_b.contiguous() if scale_b is not None else out
    stride_sab = sa_tensor.stride(0) if (scale_a_mode == SCALE_ROW and sa_tensor.ndim >= 2) else 0
    stride_sam = sa_tensor.stride(-1) if scale_a_mode == SCALE_ROW else 0
    stride_sbb = sb_tensor.stride(0) if (scale_b_mode == SCALE_ROW and sb_tensor.ndim >= 2) else 0
    stride_sbn = sb_tensor.stride(-1) if scale_b_mode == SCALE_ROW else 0

    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), B)

    wrap_triton(_fp8_tc_gemm_kernel)[grid](
        a,
        b,
        out,
        bias_tensor,
        sa_tensor,
        sb_tensor,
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
        stride_sab,
        stride_sam,
        stride_sbb,
        stride_sbn,
        HAS_BIAS=has_bias,
        NARROW_IO=narrow_io,
        FMT_A=fmt_a,
        FMT_B=fmt_b,
        SCALE_A=scale_a_mode,
        SCALE_B=scale_b_mode,
    )
    return out


@_triton_fp8_tc_gemm_op.register_fake
def _triton_fp8_tc_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    trans_a: bool,
    trans_b: bool,
    fmt_a: int,
    fmt_b: int,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    scale_a_mode: int = 0,
    scale_b_mode: int = 0,
) -> torch.Tensor:
    B = a.shape[0]
    M = a.shape[2] if trans_a else a.shape[1]
    N = b.shape[1] if trans_b else b.shape[2]
    return torch.empty((B, M, N), device=a.device, dtype=a.dtype)


def triton_fp8_tc_gemm_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    bias: torch.Tensor | None = None,
    fmt_a: int = FP8_E4M3_SAT,
    fmt_b: int = FP8_E4M3_SAT,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    scale_a_mode: int = SCALE_NONE,
    scale_b_mode: int = SCALE_NONE,
) -> torch.Tensor:
    """Run opt-in hardware FP8 Tensor Core GEMM on 2D tensors."""
    require_fp8_tensor_core(a.device)
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16) or b.dtype is not a.dtype:
        raise ValueError(
            "tensor_core=True expects matching float32/float16/bfloat16 operands, "
            f"got {a.dtype} and {b.dtype}"
        )
    fuse_bias = bias if (bias is not None and bias.dtype is a.dtype and bias.dim() == 1) else None
    sa = (
        scale_a.unsqueeze(0)
        if (scale_a is not None and scale_a_mode == SCALE_ROW and scale_a.ndim == 1)
        else scale_a
    )
    sb = (
        scale_b.unsqueeze(0)
        if (scale_b is not None and scale_b_mode == SCALE_ROW and scale_b.ndim == 1)
        else scale_b
    )
    out = _triton_fp8_tc_gemm_op(
        a.unsqueeze(0),
        b.unsqueeze(0),
        fuse_bias,
        trans_a,
        trans_b,
        fmt_a,
        fmt_b,
        sa,
        sb,
        scale_a_mode,
        scale_b_mode,
    ).squeeze(0)
    if bias is not None and fuse_bias is None:
        return out + bias
    return out


def triton_fp8_tc_gemm_nd(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    fmt_a: int = FP8_E4M3_SAT,
    fmt_b: int = FP8_E4M3_SAT,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    scale_a_mode: int = SCALE_NONE,
    scale_b_mode: int = SCALE_NONE,
) -> torch.Tensor:
    """Run opt-in hardware FP8 Tensor Core GEMM on 2D or batched ND tensors."""
    require_fp8_tensor_core(a.device)
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16) or b.dtype is not a.dtype:
        raise ValueError(
            "tensor_core=True expects matching float32/float16/bfloat16 operands, "
            f"got {a.dtype} and {b.dtype}"
        )
    if a.dim() == 2 and b.dim() == 2:
        sa = (
            scale_a.unsqueeze(0)
            if (scale_a is not None and scale_a_mode == SCALE_ROW and scale_a.ndim == 1)
            else scale_a
        )
        sb = (
            scale_b.unsqueeze(0)
            if (scale_b is not None and scale_b_mode == SCALE_ROW and scale_b.ndim == 1)
            else scale_b
        )
        return _triton_fp8_tc_gemm_op(
            a.unsqueeze(0),
            b.unsqueeze(0),
            None,
            trans_a,
            trans_b,
            fmt_a,
            fmt_b,
            sa,
            sb,
            scale_a_mode,
            scale_b_mode,
        ).squeeze(0)
    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_exp = a.expand(*batch_shape, a.shape[-2], a.shape[-1])
    b_exp = b.expand(*batch_shape, b.shape[-2], b.shape[-1])
    B = 1
    for d in batch_shape:
        B *= d
    sa = (
        scale_a.expand(*batch_shape, scale_a.shape[-1]).reshape(B, scale_a.shape[-1])
        if (scale_a is not None and scale_a_mode == SCALE_ROW)
        else scale_a
    )
    sb = (
        scale_b.expand(*batch_shape, scale_b.shape[-1]).reshape(B, scale_b.shape[-1])
        if (scale_b is not None and scale_b_mode == SCALE_ROW)
        else scale_b
    )
    out = _triton_fp8_tc_gemm_op(
        a_exp.reshape(B, a.shape[-2], a.shape[-1]),
        b_exp.reshape(B, b.shape[-2], b.shape[-1]),
        None,
        trans_a,
        trans_b,
        fmt_a,
        fmt_b,
        sa,
        sb,
        scale_a_mode,
        scale_b_mode,
    )
    return out.reshape(*batch_shape, out.shape[1], out.shape[2])


# ---------------------------------------------------------------------------
# MXFP8 Factored-Scale FP8 Tensor Core GEMM (block_size = 32, E8M0 scale)
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e8m0_u8(c_u8):
    c = c_u8.to(tl.uint32)
    qnan = tl.cast(0x7FC00000, tl.uint32)
    sub_min = tl.cast(0x00400000, tl.uint32)
    bits = tl.where(c == 255, qnan, tl.where(c == 0, sub_min, c << 23))
    return bits.to(tl.float32, bitcast=True)


_MXFP8_TC_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
]


_MXFP8_TC_ACTIVE_CONFIGS = (
    _MXFP8_TC_CONFIGS[-1:]
    if os.environ.get("MPTORCH_TRITON_FAST_AUTOTUNE") == "1"
    else _MXFP8_TC_CONFIGS
)


@triton.autotune(configs=_MXFP8_TC_ACTIVE_CONFIGS, key=["M", "N", "K", "A_IS_E5M2", "B_IS_E5M2"])
@triton.jit
def _mxfp8_tc_gemm_kernel(
    a_data_ptr,
    a_scales_ptr,
    b_data_ptr,
    b_scales_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_adb,
    stride_adm,
    stride_adk,
    stride_asb,
    stride_asm,
    stride_ask,
    stride_bdb,
    stride_bdn,
    stride_bdk,
    stride_bsb,
    stride_bsn,
    stride_bsk,
    stride_cb,
    stride_cm,
    stride_cn,
    A_IS_E5M2: tl.constexpr,
    B_IS_E5M2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
    offs_k = tl.arange(0, 32)

    a_data_base = a_data_ptr + pid_b * stride_adb
    a_scale_base = a_scales_ptr + pid_b * stride_asb
    b_data_base = b_data_ptr + pid_b * stride_bdb
    b_scale_base = b_scales_ptr + pid_b * stride_bsb

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_blocks = tl.cdiv(K, 32)

    for kb in range(0, n_blocks):
        k_idx = kb * 32 + offs_k
        a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
        b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)

        a_u8 = tl.load(
            a_data_base + offs_m[:, None] * stride_adm + k_idx[None, :] * stride_adk,
            mask=a_mask,
            other=0,
        )
        b_u8 = tl.load(
            b_data_base + offs_n[None, :] * stride_bdn + k_idx[:, None] * stride_bdk,
            mask=b_mask,
            other=0,
        )

        a_fp8 = a_u8.to(tl.float8e5 if A_IS_E5M2 else tl.float8e4nv, bitcast=True)
        b_fp8 = b_u8.to(tl.float8e5 if B_IS_E5M2 else tl.float8e4nv, bitcast=True)

        blk_dot = tl.dot(a_fp8, b_fp8)

        sa_u8 = tl.load(
            a_scale_base + offs_m * stride_asm + kb * stride_ask,
            mask=offs_m < M,
            other=127,
        )
        sb_u8 = tl.load(
            b_scale_base + offs_n * stride_bsn + kb * stride_bsk,
            mask=offs_n < N,
            other=127,
        )
        sa = _decode_e8m0_u8(sa_u8)
        sb = _decode_e8m0_u8(sb_u8)

        acc += (blk_dot * sa[:, None]) * sb[None, :]

    c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton_op("mptorch::triton_mxfp8_tc_gemm", mutates_args={})
def _triton_mxfp8_tc_gemm_op(
    a_data: torch.Tensor,
    a_scales: torch.Tensor,
    b_data: torch.Tensor,
    b_scales: torch.Tensor,
    K: int,
    a_is_e5m2: bool,
    b_is_e5m2: bool,
) -> torch.Tensor:
    """Batched 3D MXFP8 Tensor Core GEMM returning binary32 carrier output."""
    B = a_data.shape[0]
    M = a_data.shape[1]
    N = b_data.shape[1]
    out = torch.empty((B, M, N), device=a_data.device, dtype=torch.float32)
    if B == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out

    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), B)

    wrap_triton(_mxfp8_tc_gemm_kernel)[grid](
        a_data,
        a_scales,
        b_data,
        b_scales,
        out,
        M,
        N,
        K,
        a_data.stride(0),
        a_data.stride(1),
        a_data.stride(2),
        a_scales.stride(0),
        a_scales.stride(1),
        a_scales.stride(2),
        b_data.stride(0),
        b_data.stride(1),
        b_data.stride(2),
        b_scales.stride(0),
        b_scales.stride(1),
        b_scales.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        A_IS_E5M2=a_is_e5m2,
        B_IS_E5M2=b_is_e5m2,
    )
    return out


@_triton_mxfp8_tc_gemm_op.register_fake
def _triton_mxfp8_tc_gemm_fake(
    a_data: torch.Tensor,
    a_scales: torch.Tensor,
    b_data: torch.Tensor,
    b_scales: torch.Tensor,
    K: int,
    a_is_e5m2: bool,
    b_is_e5m2: bool,
) -> torch.Tensor:
    B = a_data.shape[0]
    M = a_data.shape[1]
    N = b_data.shape[1]
    return torch.empty((B, M, N), device=a_data.device, dtype=torch.float32)


def triton_mxfp8_tc_gemm_packed(
    a_data: torch.Tensor,
    a_scales: torch.Tensor,
    a_cols: int,
    a_lead: tuple[int, ...],
    a_is_e5m2: bool,
    b_data: torch.Tensor,
    b_scales: torch.Tensor,
    b_cols: int,
    b_lead: tuple[int, ...],
    b_is_e5m2: bool,
) -> torch.Tensor:
    """Run opt-in MXFP8 Tensor Core GEMM on ``BlockPacked`` storage tensors.

    Returns a ``float32`` carrier tensor of shape ``(*lead, M, N)``, matching
    the carrier output contract of ``custom_matmul_block``.
    """
    require_fp8_tensor_core(a_data.device)
    if a_cols != b_cols:
        raise ValueError(f"MXFP8 GEMM K-dimension mismatch: {a_cols} vs {b_cols}")
    lead = a_lead or b_lead
    a_d = a_data.unsqueeze(0) if a_data.dim() == 2 else a_data
    a_s = a_scales.unsqueeze(0) if a_scales.dim() == 2 else a_scales
    b_d = b_data.unsqueeze(0) if b_data.dim() == 2 else b_data
    b_s = b_scales.unsqueeze(0) if b_scales.dim() == 2 else b_scales

    B = max(a_d.shape[0], b_d.shape[0])
    if a_d.shape[0] != B:
        a_d = a_d.expand(B, a_d.shape[1], a_d.shape[2])
        a_s = a_s.expand(B, a_s.shape[1], a_s.shape[2])
    if b_d.shape[0] != B:
        b_d = b_d.expand(B, b_d.shape[1], b_d.shape[2])
        b_s = b_s.expand(B, b_s.shape[1], b_s.shape[2])

    out = _triton_mxfp8_tc_gemm_op(a_d, a_s, b_d, b_s, a_cols, a_is_e5m2, b_is_e5m2)
    return out.reshape(*lead, out.shape[1], out.shape[2])
