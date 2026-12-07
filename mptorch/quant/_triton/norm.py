"""Single-kernel Triton implementations of quantized softmax and norms.

Covers ``qsoftmax``, ``qlayernorm``, ``qrmsnorm``, and ``qgroupnorm`` (forward
and closed-form backward) in binary32 carrier with inline deterministic
quantizer slots and exact-order sequential register accumulation for
``FusedMac`` / ``SplitMac`` reductions (matching ``qsum`` bit for bit)
alongside fast parallel ``tl.sum`` when no accumulation mac is configured.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from mptorch.number import AccumulateAlgorithm, FixedPoint, Overflow, RoundMode

from . import triton_available
from .casts import (
    EMPTY_SLOT_FLOATS,
    EMPTY_SLOT_INTS,
    SLOT_FLOAT_LEN,
    SLOT_INT_LEN,
    apply_rne_slot,
    encode_det_slot,
    encode_rne_format,
    rn_add_f32,
    rn_mul_f32,
    rn_sub_f32,
)

# Accumulation mode codes for row/column reductions
_ACC_PARALLEL = 0
_ACC_SEQ_CARRIER = 1
_ACC_SEQ_FUSED = 2
_ACC_SEQ_SPLIT = 3

# Deviation mode codes matching norm._DEVIATIONS
_DEV_STD = 0
_DEV_L1 = 1
_DEV_LINF = 2

_MAX_PARALLEL_N = 4096
_L1_KAPPA_F32 = tl.constexpr(
    float(torch.tensor(math.sqrt(2.0 / math.pi), dtype=torch.float32).item())
)


# ---------------------------------------------------------------------------
# Host slot & mac encoders
# ---------------------------------------------------------------------------


def _encode_slot_or_none(slot: Any) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    if slot is None:
        return EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS
    return encode_det_slot(slot)


def _encode_acc_mac(
    mac: Any,
) -> tuple[int, tuple[int, ...], tuple[float, ...], tuple[int, ...], tuple[float, ...]] | None:
    """Encode an ``acc`` / ``bwd_acc`` mac slot for exact Triton reduction."""
    from mptorch.quant.mac import FusedMac, SplitMac

    if mac is None:
        return (
            _ACC_PARALLEL,
            EMPTY_SLOT_INTS,
            EMPTY_SLOT_FLOATS,
            EMPTY_SLOT_INTS,
            EMPTY_SLOT_FLOATS,
        )
    if type(mac) is FusedMac:
        if (
            mac.rounding != RoundMode.RNE
            or mac.carrier_rounding != RoundMode.RNE
            or mac.accumulate_algorithm != AccumulateAlgorithm.NAIVE
            or (mac.carrier is not None and mac.carrier != torch.float32)
            or mac.overflow != Overflow.SATURATE
        ):
            return None
        if mac.fma is None:
            return (
                _ACC_SEQ_CARRIER,
                EMPTY_SLOT_INTS,
                EMPTY_SLOT_FLOATS,
                EMPTY_SLOT_INTS,
                EMPTY_SLOT_FLOATS,
            )
        if len(mac.fma.formats) != 1:
            return None
        fmt = mac.fma.formats[0]
        # FusedMac(FixedPoint) uses exact integer grid accumulation; defer to C++
        if isinstance(fmt, FixedPoint):
            return None
        enc = encode_rne_format(fmt)
        if enc is None:
            return None
        return (_ACC_SEQ_FUSED, EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS, enc[0], enc[1])
    if type(mac) is SplitMac:
        if (
            mac.rounding != RoundMode.RNE
            or mac.carrier_rounding != RoundMode.RNE
            or mac.accumulate_algorithm != AccumulateAlgorithm.NAIVE
            or (mac.carrier is not None and mac.carrier != torch.float32)
            or mac.overflow != Overflow.SATURATE
        ):
            return None
        if len(mac.mul.formats) != 1:
            return None
        enc_mul = encode_rne_format(mac.mul.formats[0])
        if enc_mul is None:
            return None
        if mac.acc is None:
            enc_acc = (EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS)
        else:
            if len(mac.acc.formats) != 1:
                return None
            enc_acc = encode_rne_format(mac.acc.formats[0])
            if enc_acc is None:
                return None
        return (_ACC_SEQ_SPLIT, enc_mul[0], enc_mul[1], enc_acc[0], enc_acc[1])
    return None


def _pack_slots(
    slots: tuple[Any, ...],
) -> tuple[list[int], list[float]] | None:
    ints: list[int] = []
    floats: list[float] = []
    for s in slots:
        enc = _encode_slot_or_none(s)
        if enc is None:
            return None
        ints.extend(enc[0])
        floats.extend(enc[1])
    return ints, floats


def _pack_slot_tuples(
    *slot_pairs: tuple[tuple[int, ...], tuple[float, ...]],
) -> tuple[list[int], list[float]]:
    ints: list[int] = []
    floats: list[float] = []
    for si, sf in slot_pairs:
        ints.extend(si)
        floats.extend(sf)
    return ints, floats


# ---------------------------------------------------------------------------
# Device helpers: exact sequential 8-wide accumulator & FISR
# ---------------------------------------------------------------------------


@triton.jit
def _acc_step(
    s,
    v,
    valid,
    ACC_MODE: tl.constexpr,
    M_KIND: tl.constexpr,
    M_SGN: tl.constexpr,
    M_I0: tl.constexpr,
    M_I1: tl.constexpr,
    M_I2: tl.constexpr,
    M_I3: tl.constexpr,
    M_I4: tl.constexpr,
    M_F0: tl.constexpr,
    M_F1: tl.constexpr,
    M_F2: tl.constexpr,
    M_F3: tl.constexpr,
    M_F4: tl.constexpr,
    A_KIND: tl.constexpr,
    A_SGN: tl.constexpr,
    A_I0: tl.constexpr,
    A_I1: tl.constexpr,
    A_I2: tl.constexpr,
    A_I3: tl.constexpr,
    A_I4: tl.constexpr,
    A_F0: tl.constexpr,
    A_F1: tl.constexpr,
    A_F2: tl.constexpr,
    A_F3: tl.constexpr,
    A_F4: tl.constexpr,
):
    """One exact sequential accumulation step matching ``qsum`` (``1.0 * v + s``)."""
    if ACC_MODE == 1:
        nxt = rn_add_f32(s, v)
    elif ACC_MODE == 2:
        nxt = apply_rne_slot(
            rn_add_f32(s, v),
            A_KIND,
            A_SGN,
            A_I0,
            A_I1,
            A_I2,
            A_I3,
            A_I4,
            A_F0,
            A_F1,
            A_F2,
            A_F3,
            A_F4,
        )
    else:
        p = apply_rne_slot(
            v,
            M_KIND,
            M_SGN,
            M_I0,
            M_I1,
            M_I2,
            M_I3,
            M_I4,
            M_F0,
            M_F1,
            M_F2,
            M_F3,
            M_F4,
        )
        nxt = apply_rne_slot(
            rn_add_f32(s, p),
            A_KIND,
            A_SGN,
            A_I0,
            A_I1,
            A_I2,
            A_I3,
            A_I4,
            A_F0,
            A_F1,
            A_F2,
            A_F3,
            A_F4,
        )
    return tl.where(valid, nxt, s)


@triton.jit
def _seq_accum8(
    s,
    tile,
    k_base,
    N,
    BLOCK_M: tl.constexpr,
    ACC_MODE: tl.constexpr,
    M_KIND: tl.constexpr,
    M_SGN: tl.constexpr,
    M_I0: tl.constexpr,
    M_I1: tl.constexpr,
    M_I2: tl.constexpr,
    M_I3: tl.constexpr,
    M_I4: tl.constexpr,
    M_F0: tl.constexpr,
    M_F1: tl.constexpr,
    M_F2: tl.constexpr,
    M_F3: tl.constexpr,
    M_F4: tl.constexpr,
    A_KIND: tl.constexpr,
    A_SGN: tl.constexpr,
    A_I0: tl.constexpr,
    A_I1: tl.constexpr,
    A_I2: tl.constexpr,
    A_I3: tl.constexpr,
    A_I4: tl.constexpr,
    A_F0: tl.constexpr,
    A_F1: tl.constexpr,
    A_F2: tl.constexpr,
    A_F3: tl.constexpr,
    A_F4: tl.constexpr,
):
    """Unpack ``tile`` ([BLOCK_M, 8]) via zero-cost ``tl.split`` and accumulate in exact order."""
    t0, t1 = tl.split(tl.reshape(tile, [BLOCK_M, 4, 2]))
    t00, t01 = tl.split(tl.reshape(t0, [BLOCK_M, 2, 2]))
    t10, t11 = tl.split(tl.reshape(t1, [BLOCK_M, 2, 2]))
    c0, c4 = tl.split(t00)
    c2, c6 = tl.split(t01)
    c1, c5 = tl.split(t10)
    c3, c7 = tl.split(t11)

    s = _acc_step(
        s,
        c0,
        k_base + 0 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c1,
        k_base + 1 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c2,
        k_base + 2 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c3,
        k_base + 3 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c4,
        k_base + 4 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c5,
        k_base + 5 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c6,
        k_base + 6 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    s = _acc_step(
        s,
        c7,
        k_base + 7 < N,
        ACC_MODE,
        M_KIND,
        M_SGN,
        M_I0,
        M_I1,
        M_I2,
        M_I3,
        M_I4,
        M_F0,
        M_F1,
        M_F2,
        M_F3,
        M_F4,
        A_KIND,
        A_SGN,
        A_I0,
        A_I1,
        A_I2,
        A_I3,
        A_I4,
        A_F0,
        A_F1,
        A_F2,
        A_F3,
        A_F4,
    )
    return s


@triton.jit
def _max_or_nan(a, b):
    """The larger of ``a`` and ``b``, or NaN when either is NaN: ``torch.amax``'s
    rule, which ``tl.max`` (NaN-ignoring) does not follow."""
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _compute_inv_std(
    v,
    FISR_STEPS: tl.constexpr,
    R_KIND: tl.constexpr,
    R_SGN: tl.constexpr,
    R_I0: tl.constexpr,
    R_I1: tl.constexpr,
    R_I2: tl.constexpr,
    R_I3: tl.constexpr,
    R_I4: tl.constexpr,
    R_F0: tl.constexpr,
    R_F1: tl.constexpr,
    R_F2: tl.constexpr,
    R_F3: tl.constexpr,
    R_F4: tl.constexpr,
):
    """Exact mirror of ``norm._inverse`` for ``rsqrt`` or ``FISR(steps)``."""
    if FISR_STEPS < 0:
        y = libdevice.rsqrt(v)
        return apply_rne_slot(
            y, R_KIND, R_SGN, R_I0, R_I1, R_I2, R_I3, R_I4, R_F0, R_F1, R_F2, R_F3, R_F4
        )
    y = (0x5F3759DF - (v.to(tl.int32, bitcast=True) >> 1)).to(tl.float32, bitcast=True)
    if FISR_STEPS == 0:
        return apply_rne_slot(
            y, R_KIND, R_SGN, R_I0, R_I1, R_I2, R_I3, R_I4, R_F0, R_F1, R_F2, R_F3, R_F4
        )
    half = rn_mul_f32(v, 0.5)
    for _ in tl.static_range(FISR_STEPS):
        hy = rn_mul_f32(half, y)
        hyy = rn_mul_f32(hy, y)
        y = rn_mul_f32(y, rn_sub_f32(1.5, hyy))
        y = apply_rne_slot(
            y, R_KIND, R_SGN, R_I0, R_I1, R_I2, R_I3, R_I4, R_F0, R_F1, R_F2, R_F3, R_F4
        )
    return y


# ---------------------------------------------------------------------------
# Softmax Forward Kernels (parallel & exact-sequential)
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_fwd_parallel_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
    # sub slot
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    S6: tl.constexpr,
    SF0: tl.constexpr,
    SF1: tl.constexpr,
    SF2: tl.constexpr,
    SF3: tl.constexpr,
    SF4: tl.constexpr,
    # exp slot
    E0: tl.constexpr,
    E1: tl.constexpr,
    E2: tl.constexpr,
    E3: tl.constexpr,
    E4: tl.constexpr,
    E5: tl.constexpr,
    E6: tl.constexpr,
    EF0: tl.constexpr,
    EF1: tl.constexpr,
    EF2: tl.constexpr,
    EF3: tl.constexpr,
    EF4: tl.constexpr,
    # div slot
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    D5: tl.constexpr,
    D6: tl.constexpr,
    DF0: tl.constexpr,
    DF1: tl.constexpr,
    DF2: tl.constexpr,
    DF3: tl.constexpr,
    DF4: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offs = row.to(tl.int64) * N + cols
    x_raw = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    orig_dtype = x_raw.dtype
    xc = tl.where(mask, x_raw.to(tl.float32), -float("inf"))

    row_max = tl.max(xc, axis=0)
    d = rn_sub_f32(xc, row_max)
    d = apply_rne_slot(d, S0, S1, S2, S3, S4, S5, S6, SF0, SF1, SF2, SF3, SF4)
    e = tl.where(mask, libdevice.exp(d), 0.0)
    e = tl.where(mask, apply_rne_slot(e, E0, E1, E2, E3, E4, E5, E6, EF0, EF1, EF2, EF3, EF4), 0.0)
    denom = tl.sum(e, axis=0)
    q = tl.div_rn(e, denom)
    q = apply_rne_slot(q, D0, D1, D2, D3, D4, D5, D6, DF0, DF1, DF2, DF3, DF4)
    tl.store(y_ptr + offs, q.to(orig_dtype), mask=mask)


@triton.jit
def _softmax_fwd_seq_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    ACC_MODE: tl.constexpr,
    # sub slot
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    S6: tl.constexpr,
    SF0: tl.constexpr,
    SF1: tl.constexpr,
    SF2: tl.constexpr,
    SF3: tl.constexpr,
    SF4: tl.constexpr,
    # exp slot
    E0: tl.constexpr,
    E1: tl.constexpr,
    E2: tl.constexpr,
    E3: tl.constexpr,
    E4: tl.constexpr,
    E5: tl.constexpr,
    E6: tl.constexpr,
    EF0: tl.constexpr,
    EF1: tl.constexpr,
    EF2: tl.constexpr,
    EF3: tl.constexpr,
    EF4: tl.constexpr,
    # div slot
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    D5: tl.constexpr,
    D6: tl.constexpr,
    DF0: tl.constexpr,
    DF1: tl.constexpr,
    DF2: tl.constexpr,
    DF3: tl.constexpr,
    DF4: tl.constexpr,
    # acc mul slot
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    M4: tl.constexpr,
    M5: tl.constexpr,
    M6: tl.constexpr,
    MF0: tl.constexpr,
    MF1: tl.constexpr,
    MF2: tl.constexpr,
    MF3: tl.constexpr,
    MF4: tl.constexpr,
    # acc sum slot
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    A5: tl.constexpr,
    A6: tl.constexpr,
    AF0: tl.constexpr,
    AF1: tl.constexpr,
    AF2: tl.constexpr,
    AF3: tl.constexpr,
    AF4: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    c_off = tl.arange(0, 8)
    row_base = m_idx[:, None].to(tl.int64) * N

    # Pass 1: exact row max
    row_max = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=-float("inf")).to(
            tl.float32
        )
        xv = tl.where(mask, xv, -float("inf"))
        row_max = tl.maximum(row_max, tl.max(xv, axis=1))

    # Pass 2: exact sequential sum of exp(Q_sub(x - row_max))
    denom = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        d = rn_sub_f32(xv, row_max[:, None])
        d = apply_rne_slot(d, S0, S1, S2, S3, S4, S5, S6, SF0, SF1, SF2, SF3, SF4)
        e = libdevice.exp(d)
        e = apply_rne_slot(e, E0, E1, E2, E3, E4, E5, E6, EF0, EF1, EF2, EF3, EF4)
        if ACC_MODE == 0:
            denom = denom + tl.sum(tl.where(mask, e, 0.0), axis=1)
        else:
            denom = _seq_accum8(
                denom,
                e,
                k,
                N,
                BLOCK_M,
                ACC_MODE,
                M0,
                M1,
                M2,
                M3,
                M4,
                M5,
                M6,
                MF0,
                MF1,
                MF2,
                MF3,
                MF4,
                A0,
                A1,
                A2,
                A3,
                A4,
                A5,
                A6,
                AF0,
                AF1,
                AF2,
                AF3,
                AF4,
            )

    # Pass 3: normalize and write output
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        x_raw = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0)
        orig_dtype = x_raw.dtype
        xv = x_raw.to(tl.float32)
        d = rn_sub_f32(xv, row_max[:, None])
        d = apply_rne_slot(d, S0, S1, S2, S3, S4, S5, S6, SF0, SF1, SF2, SF3, SF4)
        e = libdevice.exp(d)
        e = apply_rne_slot(e, E0, E1, E2, E3, E4, E5, E6, EF0, EF1, EF2, EF3, EF4)
        q = tl.div_rn(e, denom[:, None])
        q = apply_rne_slot(q, D0, D1, D2, D3, D4, D5, D6, DF0, DF1, DF2, DF3, DF4)
        tl.store(y_ptr + row_base + cols[None, :], q.to(orig_dtype), mask=mask)


# ---------------------------------------------------------------------------
# Softmax Backward Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_bwd_parallel_kernel(
    y_ptr,
    g_ptr,
    gx_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
    # bwd_mul
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BM2: tl.constexpr,
    BM3: tl.constexpr,
    BM4: tl.constexpr,
    BM5: tl.constexpr,
    BM6: tl.constexpr,
    BMF0: tl.constexpr,
    BMF1: tl.constexpr,
    BMF2: tl.constexpr,
    BMF3: tl.constexpr,
    BMF4: tl.constexpr,
    # bwd_sub
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BS2: tl.constexpr,
    BS3: tl.constexpr,
    BS4: tl.constexpr,
    BS5: tl.constexpr,
    BS6: tl.constexpr,
    BSF0: tl.constexpr,
    BSF1: tl.constexpr,
    BSF2: tl.constexpr,
    BSF3: tl.constexpr,
    BSF4: tl.constexpr,
    # bwd_out
    BO0: tl.constexpr,
    BO1: tl.constexpr,
    BO2: tl.constexpr,
    BO3: tl.constexpr,
    BO4: tl.constexpr,
    BO5: tl.constexpr,
    BO6: tl.constexpr,
    BOF0: tl.constexpr,
    BOF1: tl.constexpr,
    BOF2: tl.constexpr,
    BOF3: tl.constexpr,
    BOF4: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offs = row.to(tl.int64) * N + cols
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
    orig_dtype = g_raw.dtype
    gc = g_raw.to(tl.float32)

    gy = rn_mul_f32(gc, y)
    gy = tl.where(
        mask,
        apply_rne_slot(gy, BM0, BM1, BM2, BM3, BM4, BM5, BM6, BMF0, BMF1, BMF2, BMF3, BMF4),
        0.0,
    )
    s = tl.sum(gy, axis=0)
    diff = rn_sub_f32(gc, s)
    diff = apply_rne_slot(diff, BS0, BS1, BS2, BS3, BS4, BS5, BS6, BSF0, BSF1, BSF2, BSF3, BSF4)
    gx = rn_mul_f32(y, diff)
    gx = apply_rne_slot(gx, BO0, BO1, BO2, BO3, BO4, BO5, BO6, BOF0, BOF1, BOF2, BOF3, BOF4)
    tl.store(gx_ptr + offs, gx.to(orig_dtype), mask=mask)


@triton.jit
def _softmax_bwd_seq_kernel(
    y_ptr,
    g_ptr,
    gx_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    ACC_MODE: tl.constexpr,
    # bwd_mul
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BM2: tl.constexpr,
    BM3: tl.constexpr,
    BM4: tl.constexpr,
    BM5: tl.constexpr,
    BM6: tl.constexpr,
    BMF0: tl.constexpr,
    BMF1: tl.constexpr,
    BMF2: tl.constexpr,
    BMF3: tl.constexpr,
    BMF4: tl.constexpr,
    # bwd_sub
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BS2: tl.constexpr,
    BS3: tl.constexpr,
    BS4: tl.constexpr,
    BS5: tl.constexpr,
    BS6: tl.constexpr,
    BSF0: tl.constexpr,
    BSF1: tl.constexpr,
    BSF2: tl.constexpr,
    BSF3: tl.constexpr,
    BSF4: tl.constexpr,
    # bwd_out
    BO0: tl.constexpr,
    BO1: tl.constexpr,
    BO2: tl.constexpr,
    BO3: tl.constexpr,
    BO4: tl.constexpr,
    BO5: tl.constexpr,
    BO6: tl.constexpr,
    BOF0: tl.constexpr,
    BOF1: tl.constexpr,
    BOF2: tl.constexpr,
    BOF3: tl.constexpr,
    BOF4: tl.constexpr,
    # acc mul
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    M4: tl.constexpr,
    M5: tl.constexpr,
    M6: tl.constexpr,
    MF0: tl.constexpr,
    MF1: tl.constexpr,
    MF2: tl.constexpr,
    MF3: tl.constexpr,
    MF4: tl.constexpr,
    # acc sum
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    A5: tl.constexpr,
    A6: tl.constexpr,
    AF0: tl.constexpr,
    AF1: tl.constexpr,
    AF2: tl.constexpr,
    AF3: tl.constexpr,
    AF4: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    c_off = tl.arange(0, 8)
    row_base = m_idx[:, None].to(tl.int64) * N

    s = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        y = tl.load(y_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gc = tl.load(g_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gy = rn_mul_f32(gc, y)
        gy = apply_rne_slot(gy, BM0, BM1, BM2, BM3, BM4, BM5, BM6, BMF0, BMF1, BMF2, BMF3, BMF4)
        if ACC_MODE == 0:
            s = s + tl.sum(tl.where(mask, gy, 0.0), axis=1)
        else:
            s = _seq_accum8(
                s,
                gy,
                k,
                N,
                BLOCK_M,
                ACC_MODE,
                M0,
                M1,
                M2,
                M3,
                M4,
                M5,
                M6,
                MF0,
                MF1,
                MF2,
                MF3,
                MF4,
                A0,
                A1,
                A2,
                A3,
                A4,
                A5,
                A6,
                AF0,
                AF1,
                AF2,
                AF3,
                AF4,
            )

    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        y = tl.load(y_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + row_base + cols[None, :], mask=mask, other=0.0)
        orig_dtype = g_raw.dtype
        gc = g_raw.to(tl.float32)
        diff = rn_sub_f32(gc, s[:, None])
        diff = apply_rne_slot(diff, BS0, BS1, BS2, BS3, BS4, BS5, BS6, BSF0, BSF1, BSF2, BSF3, BSF4)
        gx = rn_mul_f32(y, diff)
        gx = apply_rne_slot(gx, BO0, BO1, BO2, BO3, BO4, BO5, BO6, BOF0, BOF1, BOF2, BOF3, BOF4)
        tl.store(gx_ptr + row_base + cols[None, :], gx.to(orig_dtype), mask=mask)


# ---------------------------------------------------------------------------
# LayerNorm / RMSNorm / GroupNorm Forward Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _norm_fwd_parallel_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    M,
    N,
    eps,
    groups,
    c_per_group,
    spatial,
    RMS: tl.constexpr,
    DEV_MODE: tl.constexpr,
    FISR_STEPS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    IS_GROUPNORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    # 8 forward quant slots: div, sub, sq, rsqrt, norm, mul, add, out
    DV0: tl.constexpr,
    DV1: tl.constexpr,
    DV2: tl.constexpr,
    DV3: tl.constexpr,
    DV4: tl.constexpr,
    DV5: tl.constexpr,
    DV6: tl.constexpr,
    DVF0: tl.constexpr,
    DVF1: tl.constexpr,
    DVF2: tl.constexpr,
    DVF3: tl.constexpr,
    DVF4: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    SB2: tl.constexpr,
    SB3: tl.constexpr,
    SB4: tl.constexpr,
    SB5: tl.constexpr,
    SB6: tl.constexpr,
    SBF0: tl.constexpr,
    SBF1: tl.constexpr,
    SBF2: tl.constexpr,
    SBF3: tl.constexpr,
    SBF4: tl.constexpr,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SQ2: tl.constexpr,
    SQ3: tl.constexpr,
    SQ4: tl.constexpr,
    SQ5: tl.constexpr,
    SQ6: tl.constexpr,
    SQF0: tl.constexpr,
    SQF1: tl.constexpr,
    SQF2: tl.constexpr,
    SQF3: tl.constexpr,
    SQF4: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    RS2: tl.constexpr,
    RS3: tl.constexpr,
    RS4: tl.constexpr,
    RS5: tl.constexpr,
    RS6: tl.constexpr,
    RSF0: tl.constexpr,
    RSF1: tl.constexpr,
    RSF2: tl.constexpr,
    RSF3: tl.constexpr,
    RSF4: tl.constexpr,
    NR0: tl.constexpr,
    NR1: tl.constexpr,
    NR2: tl.constexpr,
    NR3: tl.constexpr,
    NR4: tl.constexpr,
    NR5: tl.constexpr,
    NR6: tl.constexpr,
    NRF0: tl.constexpr,
    NRF1: tl.constexpr,
    NRF2: tl.constexpr,
    NRF3: tl.constexpr,
    NRF4: tl.constexpr,
    ML0: tl.constexpr,
    ML1: tl.constexpr,
    ML2: tl.constexpr,
    ML3: tl.constexpr,
    ML4: tl.constexpr,
    ML5: tl.constexpr,
    ML6: tl.constexpr,
    MLF0: tl.constexpr,
    MLF1: tl.constexpr,
    MLF2: tl.constexpr,
    MLF3: tl.constexpr,
    MLF4: tl.constexpr,
    AD0: tl.constexpr,
    AD1: tl.constexpr,
    AD2: tl.constexpr,
    AD3: tl.constexpr,
    AD4: tl.constexpr,
    AD5: tl.constexpr,
    AD6: tl.constexpr,
    ADF0: tl.constexpr,
    ADF1: tl.constexpr,
    ADF2: tl.constexpr,
    ADF3: tl.constexpr,
    ADF4: tl.constexpr,
    OT0: tl.constexpr,
    OT1: tl.constexpr,
    OT2: tl.constexpr,
    OT3: tl.constexpr,
    OT4: tl.constexpr,
    OT5: tl.constexpr,
    OT6: tl.constexpr,
    OTF0: tl.constexpr,
    OTF1: tl.constexpr,
    OTF2: tl.constexpr,
    OTF3: tl.constexpr,
    OTF4: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offs = row.to(tl.int64) * N + cols
    x_raw = tl.load(x_ptr + offs, mask=mask, other=0.0)
    orig_dtype = x_raw.dtype
    xc = tl.where(mask, x_raw.to(tl.float32), 0.0)
    n_f32 = N.to(tl.float32)

    if RMS:
        centred = xc
    else:
        mean = tl.div_rn(tl.sum(xc, axis=0), n_f32)
        mean = apply_rne_slot(mean, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)
        centred = rn_sub_f32(xc, mean)
        centred = tl.where(
            mask,
            apply_rne_slot(
                centred, SB0, SB1, SB2, SB3, SB4, SB5, SB6, SBF0, SBF1, SBF2, SBF3, SBF4
            ),
            0.0,
        )

    if DEV_MODE == 0:
        sq = rn_mul_f32(centred, centred)
        sq = tl.where(
            mask,
            apply_rne_slot(sq, SQ0, SQ1, SQ2, SQ3, SQ4, SQ5, SQ6, SQF0, SQF1, SQF2, SQF3, SQF4),
            0.0,
        )
        var = tl.div_rn(tl.sum(sq, axis=0), n_f32)
        var = apply_rne_slot(var, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)
        inv = _compute_inv_std(
            rn_add_f32(var, eps),
            FISR_STEPS,
            RS0,
            RS1,
            RS2,
            RS3,
            RS4,
            RS5,
            RS6,
            RSF0,
            RSF1,
            RSF2,
            RSF3,
            RSF4,
        )
    elif DEV_MODE == 1:
        a = tl.where(mask, tl.abs(centred), 0.0)
        d = tl.div_rn(tl.sum(a, axis=0), n_f32)
        d = apply_rne_slot(d, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)
        inv = tl.div_rn(_L1_KAPPA_F32, rn_add_f32(d, eps))
        inv = apply_rne_slot(inv, RS0, RS1, RS2, RS3, RS4, RS5, RS6, RSF0, RSF1, RSF2, RSF3, RSF4)
    else:
        a = tl.where(mask, tl.abs(centred), 0.0)
        d = tl.reduce(a, 0, _max_or_nan)
        inv = tl.div_rn(1.0, rn_add_f32(d, eps))
        inv = apply_rne_slot(inv, RS0, RS1, RS2, RS3, RS4, RS5, RS6, RSF0, RSF1, RSF2, RSF3, RSF4)

    t = rn_mul_f32(centred, inv)
    t = apply_rne_slot(t, NR0, NR1, NR2, NR3, NR4, NR5, NR6, NRF0, NRF1, NRF2, NRF3, NRF4)

    if IS_GROUPNORM:
        g_idx = row % groups
        p_idx = g_idx * c_per_group + (cols // spatial)
    else:
        p_idx = cols

    if HAS_W:
        w = tl.load(w_ptr + p_idx, mask=mask, other=1.0).to(tl.float32)
        t = rn_mul_f32(t, w)
        t = apply_rne_slot(t, ML0, ML1, ML2, ML3, ML4, ML5, ML6, MLF0, MLF1, MLF2, MLF3, MLF4)
    if HAS_B:
        b = tl.load(b_ptr + p_idx, mask=mask, other=0.0).to(tl.float32)
        t = rn_add_f32(t, b)
        t = apply_rne_slot(t, AD0, AD1, AD2, AD3, AD4, AD5, AD6, ADF0, ADF1, ADF2, ADF3, ADF4)

    t = apply_rne_slot(t, OT0, OT1, OT2, OT3, OT4, OT5, OT6, OTF0, OTF1, OTF2, OTF3, OTF4)
    tl.store(y_ptr + offs, t.to(orig_dtype), mask=mask)


@triton.jit
def _norm_fwd_seq_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    M,
    N,
    eps,
    groups,
    c_per_group,
    spatial,
    BLOCK_M: tl.constexpr,
    ACC_MODE: tl.constexpr,
    RMS: tl.constexpr,
    DEV_MODE: tl.constexpr,
    FISR_STEPS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    IS_GROUPNORM: tl.constexpr,
    # 8 forward quant slots: div, sub, sq, rsqrt, norm, mul, add, out
    DV0: tl.constexpr,
    DV1: tl.constexpr,
    DV2: tl.constexpr,
    DV3: tl.constexpr,
    DV4: tl.constexpr,
    DV5: tl.constexpr,
    DV6: tl.constexpr,
    DVF0: tl.constexpr,
    DVF1: tl.constexpr,
    DVF2: tl.constexpr,
    DVF3: tl.constexpr,
    DVF4: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    SB2: tl.constexpr,
    SB3: tl.constexpr,
    SB4: tl.constexpr,
    SB5: tl.constexpr,
    SB6: tl.constexpr,
    SBF0: tl.constexpr,
    SBF1: tl.constexpr,
    SBF2: tl.constexpr,
    SBF3: tl.constexpr,
    SBF4: tl.constexpr,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SQ2: tl.constexpr,
    SQ3: tl.constexpr,
    SQ4: tl.constexpr,
    SQ5: tl.constexpr,
    SQ6: tl.constexpr,
    SQF0: tl.constexpr,
    SQF1: tl.constexpr,
    SQF2: tl.constexpr,
    SQF3: tl.constexpr,
    SQF4: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    RS2: tl.constexpr,
    RS3: tl.constexpr,
    RS4: tl.constexpr,
    RS5: tl.constexpr,
    RS6: tl.constexpr,
    RSF0: tl.constexpr,
    RSF1: tl.constexpr,
    RSF2: tl.constexpr,
    RSF3: tl.constexpr,
    RSF4: tl.constexpr,
    NR0: tl.constexpr,
    NR1: tl.constexpr,
    NR2: tl.constexpr,
    NR3: tl.constexpr,
    NR4: tl.constexpr,
    NR5: tl.constexpr,
    NR6: tl.constexpr,
    NRF0: tl.constexpr,
    NRF1: tl.constexpr,
    NRF2: tl.constexpr,
    NRF3: tl.constexpr,
    NRF4: tl.constexpr,
    ML0: tl.constexpr,
    ML1: tl.constexpr,
    ML2: tl.constexpr,
    ML3: tl.constexpr,
    ML4: tl.constexpr,
    ML5: tl.constexpr,
    ML6: tl.constexpr,
    MLF0: tl.constexpr,
    MLF1: tl.constexpr,
    MLF2: tl.constexpr,
    MLF3: tl.constexpr,
    MLF4: tl.constexpr,
    AD0: tl.constexpr,
    AD1: tl.constexpr,
    AD2: tl.constexpr,
    AD3: tl.constexpr,
    AD4: tl.constexpr,
    AD5: tl.constexpr,
    AD6: tl.constexpr,
    ADF0: tl.constexpr,
    ADF1: tl.constexpr,
    ADF2: tl.constexpr,
    ADF3: tl.constexpr,
    ADF4: tl.constexpr,
    OT0: tl.constexpr,
    OT1: tl.constexpr,
    OT2: tl.constexpr,
    OT3: tl.constexpr,
    OT4: tl.constexpr,
    OT5: tl.constexpr,
    OT6: tl.constexpr,
    OTF0: tl.constexpr,
    OTF1: tl.constexpr,
    OTF2: tl.constexpr,
    OTF3: tl.constexpr,
    OTF4: tl.constexpr,
    # acc mul & sum slots
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    M4: tl.constexpr,
    M5: tl.constexpr,
    M6: tl.constexpr,
    MF0: tl.constexpr,
    MF1: tl.constexpr,
    MF2: tl.constexpr,
    MF3: tl.constexpr,
    MF4: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    A5: tl.constexpr,
    A6: tl.constexpr,
    AF0: tl.constexpr,
    AF1: tl.constexpr,
    AF2: tl.constexpr,
    AF3: tl.constexpr,
    AF4: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    c_off = tl.arange(0, 8)
    row_base = m_idx[:, None].to(tl.int64) * N
    n_f32 = N.to(tl.float32)

    # Pass 1: mean (if not RMS)
    mean = tl.zeros([BLOCK_M], dtype=tl.float32)
    if not RMS:
        s_m = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k in range(0, N, 8):
            cols = k + c_off
            mask = m_mask[:, None] & (cols[None, :] < N)
            xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if ACC_MODE == 0:
                s_m = s_m + tl.sum(tl.where(mask, xv, 0.0), axis=1)
            else:
                s_m = _seq_accum8(
                    s_m,
                    xv,
                    k,
                    N,
                    BLOCK_M,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )
        mean = tl.div_rn(s_m, n_f32)
        mean = apply_rne_slot(mean, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)

    # Pass 2: variance / deviation
    stat = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if RMS:
            centred = xv
        else:
            centred = rn_sub_f32(xv, mean[:, None])
            centred = apply_rne_slot(
                centred, SB0, SB1, SB2, SB3, SB4, SB5, SB6, SBF0, SBF1, SBF2, SBF3, SBF4
            )
        if DEV_MODE == 0:
            val = rn_mul_f32(centred, centred)
            val = apply_rne_slot(
                val, SQ0, SQ1, SQ2, SQ3, SQ4, SQ5, SQ6, SQF0, SQF1, SQF2, SQF3, SQF4
            )
            if ACC_MODE == 0:
                stat = stat + tl.sum(tl.where(mask, val, 0.0), axis=1)
            else:
                stat = _seq_accum8(
                    stat,
                    val,
                    k,
                    N,
                    BLOCK_M,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )
        elif DEV_MODE == 1:
            val = tl.abs(centred)
            if ACC_MODE == 0:
                stat = stat + tl.sum(tl.where(mask, val, 0.0), axis=1)
            else:
                stat = _seq_accum8(
                    stat,
                    val,
                    k,
                    N,
                    BLOCK_M,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )
        else:
            val = tl.where(mask, tl.abs(centred), 0.0)
            stat = _max_or_nan(stat, tl.reduce(val, 1, _max_or_nan))

    if DEV_MODE == 0:
        var = tl.div_rn(stat, n_f32)
        var = apply_rne_slot(var, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)
        inv = _compute_inv_std(
            rn_add_f32(var, eps),
            FISR_STEPS,
            RS0,
            RS1,
            RS2,
            RS3,
            RS4,
            RS5,
            RS6,
            RSF0,
            RSF1,
            RSF2,
            RSF3,
            RSF4,
        )
    elif DEV_MODE == 1:
        d = tl.div_rn(stat, n_f32)
        d = apply_rne_slot(d, DV0, DV1, DV2, DV3, DV4, DV5, DV6, DVF0, DVF1, DVF2, DVF3, DVF4)
        inv = tl.div_rn(_L1_KAPPA_F32, rn_add_f32(d, eps))
        inv = apply_rne_slot(inv, RS0, RS1, RS2, RS3, RS4, RS5, RS6, RSF0, RSF1, RSF2, RSF3, RSF4)
    else:
        inv = tl.div_rn(1.0, rn_add_f32(stat, eps))
        inv = apply_rne_slot(inv, RS0, RS1, RS2, RS3, RS4, RS5, RS6, RSF0, RSF1, RSF2, RSF3, RSF4)

    # Pass 3: normalize + affine + store
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        x_raw = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0)
        orig_dtype = x_raw.dtype
        xv = x_raw.to(tl.float32)
        if RMS:
            centred = xv
        else:
            centred = rn_sub_f32(xv, mean[:, None])
            centred = apply_rne_slot(
                centred, SB0, SB1, SB2, SB3, SB4, SB5, SB6, SBF0, SBF1, SBF2, SBF3, SBF4
            )
        t = rn_mul_f32(centred, inv[:, None])
        t = apply_rne_slot(t, NR0, NR1, NR2, NR3, NR4, NR5, NR6, NRF0, NRF1, NRF2, NRF3, NRF4)

        if IS_GROUPNORM:
            g_idx = m_idx % groups
            p_idx = g_idx[:, None] * c_per_group + (cols[None, :] // spatial)
        else:
            p_idx = cols[None, :]

        if HAS_W:
            w = tl.load(w_ptr + p_idx, mask=mask, other=1.0).to(tl.float32)
            t = rn_mul_f32(t, w)
            t = apply_rne_slot(t, ML0, ML1, ML2, ML3, ML4, ML5, ML6, MLF0, MLF1, MLF2, MLF3, MLF4)
        if HAS_B:
            b = tl.load(b_ptr + p_idx, mask=mask, other=0.0).to(tl.float32)
            t = rn_add_f32(t, b)
            t = apply_rne_slot(t, AD0, AD1, AD2, AD3, AD4, AD5, AD6, ADF0, ADF1, ADF2, ADF3, ADF4)

        t = apply_rne_slot(t, OT0, OT1, OT2, OT3, OT4, OT5, OT6, OTF0, OTF1, OTF2, OTF3, OTF4)
        tl.store(y_ptr + row_base + cols[None, :], t.to(orig_dtype), mask=mask)


# ---------------------------------------------------------------------------
# LayerNorm / RMSNorm / GroupNorm Backward Kernels (dx + dweight/dbias)
# ---------------------------------------------------------------------------


@triton.jit
def _norm_bwd_dx_seq_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    gx_ptr,
    mean_ptr,
    rstd_ptr,
    M,
    N,
    eps,
    groups,
    c_per_group,
    spatial,
    BLOCK_M: tl.constexpr,
    ACC_MODE: tl.constexpr,
    RMS: tl.constexpr,
    HAS_W: tl.constexpr,
    IS_GROUPNORM: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    WRITE_GX: tl.constexpr,
    # bwd_mul
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BM2: tl.constexpr,
    BM3: tl.constexpr,
    BM4: tl.constexpr,
    BM5: tl.constexpr,
    BM6: tl.constexpr,
    BMF0: tl.constexpr,
    BMF1: tl.constexpr,
    BMF2: tl.constexpr,
    BMF3: tl.constexpr,
    BMF4: tl.constexpr,
    # bwd_out
    BO0: tl.constexpr,
    BO1: tl.constexpr,
    BO2: tl.constexpr,
    BO3: tl.constexpr,
    BO4: tl.constexpr,
    BO5: tl.constexpr,
    BO6: tl.constexpr,
    BOF0: tl.constexpr,
    BOF1: tl.constexpr,
    BOF2: tl.constexpr,
    BOF3: tl.constexpr,
    BOF4: tl.constexpr,
    # bwd_acc mul & sum
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    M4: tl.constexpr,
    M5: tl.constexpr,
    M6: tl.constexpr,
    MF0: tl.constexpr,
    MF1: tl.constexpr,
    MF2: tl.constexpr,
    MF3: tl.constexpr,
    MF4: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    A5: tl.constexpr,
    A6: tl.constexpr,
    AF0: tl.constexpr,
    AF1: tl.constexpr,
    AF2: tl.constexpr,
    AF3: tl.constexpr,
    AF4: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    c_off = tl.arange(0, 8)
    row_base = m_idx[:, None].to(tl.int64) * N
    n_f32 = N.to(tl.float32)

    # Unrounded mean & rstd
    mean = tl.zeros([BLOCK_M], dtype=tl.float32)
    if not RMS:
        sm = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k in range(0, N, 8):
            cols = k + c_off
            mask = m_mask[:, None] & (cols[None, :] < N)
            xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            sm = sm + tl.sum(tl.where(mask, xv, 0.0), axis=1)
        mean = tl.div_rn(sm, n_f32)

    sv = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        c = xv if RMS else rn_sub_f32(xv, mean[:, None])
        sv = sv + tl.sum(tl.where(mask, rn_mul_f32(c, c), 0.0), axis=1)
    var = tl.div_rn(sv, n_f32)
    rstd = libdevice.rsqrt(rn_add_f32(var, eps))

    if WRITE_STATS:
        tl.store(mean_ptr + m_idx, mean, mask=m_mask)
        tl.store(rstd_ptr + m_idx, rstd, mask=m_mask)

    if not WRITE_GX:
        return

    # Pass 3: b = sum(bwd_mul(dyhat * xhat)) / N and m_dy = sum(dyhat) / N
    s_b = tl.zeros([BLOCK_M], dtype=tl.float32)
    s_dy = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gc = tl.load(g_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        c = xv if RMS else rn_sub_f32(xv, mean[:, None])
        xhat = rn_mul_f32(c, rstd[:, None])

        if HAS_W:
            if IS_GROUPNORM:
                g_idx = m_idx % groups
                p_idx = g_idx[:, None] * c_per_group + (cols[None, :] // spatial)
            else:
                p_idx = cols[None, :]
            w = tl.load(w_ptr + p_idx, mask=mask, other=1.0).to(tl.float32)
            dyhat = apply_rne_slot(
                rn_mul_f32(gc, w),
                BM0,
                BM1,
                BM2,
                BM3,
                BM4,
                BM5,
                BM6,
                BMF0,
                BMF1,
                BMF2,
                BMF3,
                BMF4,
            )
        else:
            dyhat = gc

        prod = apply_rne_slot(
            rn_mul_f32(dyhat, xhat),
            BM0,
            BM1,
            BM2,
            BM3,
            BM4,
            BM5,
            BM6,
            BMF0,
            BMF1,
            BMF2,
            BMF3,
            BMF4,
        )
        if ACC_MODE == 0:
            s_b = s_b + tl.sum(tl.where(mask, prod, 0.0), axis=1)
            if not RMS:
                s_dy = s_dy + tl.sum(tl.where(mask, dyhat, 0.0), axis=1)
        else:
            s_b = _seq_accum8(
                s_b,
                prod,
                k,
                N,
                BLOCK_M,
                ACC_MODE,
                M0,
                M1,
                M2,
                M3,
                M4,
                M5,
                M6,
                MF0,
                MF1,
                MF2,
                MF3,
                MF4,
                A0,
                A1,
                A2,
                A3,
                A4,
                A5,
                A6,
                AF0,
                AF1,
                AF2,
                AF3,
                AF4,
            )
            if not RMS:
                s_dy = _seq_accum8(
                    s_dy,
                    dyhat,
                    k,
                    N,
                    BLOCK_M,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )

    b_val = tl.div_rn(s_b, n_f32)
    m_dy = tl.div_rn(s_dy, n_f32)

    # Pass 4: gx = bwd_out(rstd * (dyhat - xhat * b_val [- m_dy]))
    for k in range(0, N, 8):
        cols = k + c_off
        mask = m_mask[:, None] & (cols[None, :] < N)
        xv = tl.load(x_ptr + row_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + row_base + cols[None, :], mask=mask, other=0.0)
        orig_dtype = g_raw.dtype
        gc = g_raw.to(tl.float32)
        c = xv if RMS else rn_sub_f32(xv, mean[:, None])
        xhat = rn_mul_f32(c, rstd[:, None])

        if HAS_W:
            if IS_GROUPNORM:
                g_idx = m_idx % groups
                p_idx = g_idx[:, None] * c_per_group + (cols[None, :] // spatial)
            else:
                p_idx = cols[None, :]
            w = tl.load(w_ptr + p_idx, mask=mask, other=1.0).to(tl.float32)
            dyhat = apply_rne_slot(
                rn_mul_f32(gc, w),
                BM0,
                BM1,
                BM2,
                BM3,
                BM4,
                BM5,
                BM6,
                BMF0,
                BMF1,
                BMF2,
                BMF3,
                BMF4,
            )
        else:
            dyhat = gc

        centred_g = rn_sub_f32(dyhat, rn_mul_f32(xhat, b_val[:, None]))
        if not RMS:
            centred_g = rn_sub_f32(centred_g, m_dy[:, None])
        gx = rn_mul_f32(rstd[:, None], centred_g)
        gx = apply_rne_slot(gx, BO0, BO1, BO2, BO3, BO4, BO5, BO6, BOF0, BOF1, BOF2, BOF3, BOF4)
        tl.store(gx_ptr + row_base + cols[None, :], gx.to(orig_dtype), mask=mask)


@triton.jit
def _norm_bwd_dwb_kernel(
    x_ptr,
    g_ptr,
    mean_ptr,
    rstd_ptr,
    gw_ptr,
    gb_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
    ACC_MODE: tl.constexpr,
    RMS: tl.constexpr,
    NEEDS_W: tl.constexpr,
    NEEDS_B: tl.constexpr,
    # bwd_mul
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BM2: tl.constexpr,
    BM3: tl.constexpr,
    BM4: tl.constexpr,
    BM5: tl.constexpr,
    BM6: tl.constexpr,
    BMF0: tl.constexpr,
    BMF1: tl.constexpr,
    BMF2: tl.constexpr,
    BMF3: tl.constexpr,
    BMF4: tl.constexpr,
    # bwd_out
    BO0: tl.constexpr,
    BO1: tl.constexpr,
    BO2: tl.constexpr,
    BO3: tl.constexpr,
    BO4: tl.constexpr,
    BO5: tl.constexpr,
    BO6: tl.constexpr,
    BOF0: tl.constexpr,
    BOF1: tl.constexpr,
    BOF2: tl.constexpr,
    BOF3: tl.constexpr,
    BOF4: tl.constexpr,
    # bwd_acc mul & sum
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    M4: tl.constexpr,
    M5: tl.constexpr,
    M6: tl.constexpr,
    MF0: tl.constexpr,
    MF1: tl.constexpr,
    MF2: tl.constexpr,
    MF3: tl.constexpr,
    MF4: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    A5: tl.constexpr,
    A6: tl.constexpr,
    AF0: tl.constexpr,
    AF1: tl.constexpr,
    AF2: tl.constexpr,
    AF3: tl.constexpr,
    AF4: tl.constexpr,
):
    """Column-wise dweight / dbias reduction for LayerNorm/RMSNorm in exact ``bwd_acc`` order."""
    pid = tl.program_id(0)
    n_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_idx < N
    r_off = tl.arange(0, 8)

    acc_w = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK_N], dtype=tl.float32)

    for m0 in range(0, M, 8):
        rows = m0 + r_off  # [8]
        rmask = rows < M
        mask = n_mask[:, None] & rmask[None, :]  # [BLOCK_N, 8]
        offs = rows[None, :].to(tl.int64) * N + n_idx[:, None].to(tl.int64)
        gc = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if NEEDS_W:
            xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
            if RMS:
                xhat = rn_mul_f32(xv, rstd[None, :])
            else:
                mean = tl.load(mean_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
                xhat = rn_mul_f32(rn_sub_f32(xv, mean[None, :]), rstd[None, :])
            gx_h = apply_rne_slot(
                rn_mul_f32(gc, xhat),
                BM0,
                BM1,
                BM2,
                BM3,
                BM4,
                BM5,
                BM6,
                BMF0,
                BMF1,
                BMF2,
                BMF3,
                BMF4,
            )
            if ACC_MODE == 0:
                acc_w = acc_w + tl.sum(tl.where(mask, gx_h, 0.0), axis=1)
            else:
                acc_w = _seq_accum8(
                    acc_w,
                    gx_h,
                    m0,
                    M,
                    BLOCK_N,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )
        if NEEDS_B:
            if ACC_MODE == 0:
                acc_b = acc_b + tl.sum(tl.where(mask, gc, 0.0), axis=1)
            else:
                acc_b = _seq_accum8(
                    acc_b,
                    gc,
                    m0,
                    M,
                    BLOCK_N,
                    ACC_MODE,
                    M0,
                    M1,
                    M2,
                    M3,
                    M4,
                    M5,
                    M6,
                    MF0,
                    MF1,
                    MF2,
                    MF3,
                    MF4,
                    A0,
                    A1,
                    A2,
                    A3,
                    A4,
                    A5,
                    A6,
                    AF0,
                    AF1,
                    AF2,
                    AF3,
                    AF4,
                )

    if NEEDS_W:
        out_w = apply_rne_slot(
            acc_w, BO0, BO1, BO2, BO3, BO4, BO5, BO6, BOF0, BOF1, BOF2, BOF3, BOF4
        )
        tl.store(gw_ptr + n_idx, out_w.to(gw_ptr.dtype.element_ty), mask=n_mask)
    if NEEDS_B:
        out_b = apply_rne_slot(
            acc_b, BO0, BO1, BO2, BO3, BO4, BO5, BO6, BOF0, BOF1, BOF2, BOF3, BOF4
        )
        tl.store(gb_ptr + n_idx, out_b.to(gb_ptr.dtype.element_ty), mask=n_mask)


# ---------------------------------------------------------------------------
# Registered triton_op entry points (Dynamo / torch.compile safe)
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    return 1 << max(4, (n - 1).bit_length())


def _unpack_slot(ints: list[int], floats: list[float], idx: int) -> tuple[Any, ...]:
    io = idx * SLOT_INT_LEN
    fo = idx * SLOT_FLOAT_LEN
    return (
        ints[io + 0],
        ints[io + 1],
        ints[io + 2],
        ints[io + 3],
        ints[io + 4],
        ints[io + 5],
        ints[io + 6],
        floats[fo + 0],
        floats[fo + 1],
        floats[fo + 2],
        floats[fo + 3],
        floats[fo + 4],
    )


@triton_op("mptorch::triton_qsoftmax_fwd", mutates_args={})
def _triton_qsoftmax_fwd_op(
    x: torch.Tensor,
    acc_mode: int,
    slot_ints: list[int],
    slot_floats: list[float],
) -> torch.Tensor:
    xc = x.contiguous()
    y = torch.empty_like(xc)
    if xc.numel() == 0:
        return y
    N = xc.shape[-1]
    M = xc.numel() // N
    s_sub = _unpack_slot(slot_ints, slot_floats, 0)
    s_exp = _unpack_slot(slot_ints, slot_floats, 1)
    s_div = _unpack_slot(slot_ints, slot_floats, 2)
    s_mul = _unpack_slot(slot_ints, slot_floats, 3)
    s_acc = _unpack_slot(slot_ints, slot_floats, 4)

    if acc_mode == _ACC_PARALLEL and N <= _MAX_PARALLEL_N:
        block_n = _next_pow2(N)
        wrap_triton(_softmax_fwd_parallel_kernel)[(M,)](
            xc, y, M, N, block_n, *s_sub, *s_exp, *s_div
        )
    else:
        block_m = 64 if M >= 64 else (32 if M >= 32 else 16)
        grid = (triton.cdiv(M, block_m),)
        wrap_triton(_softmax_fwd_seq_kernel)[grid](
            xc, y, M, N, block_m, acc_mode, *s_sub, *s_exp, *s_div, *s_mul, *s_acc
        )
    return y


@triton_op("mptorch::triton_qsoftmax_bwd", mutates_args={})
def _triton_qsoftmax_bwd_op(
    y: torch.Tensor,
    g: torch.Tensor,
    acc_mode: int,
    slot_ints: list[int],
    slot_floats: list[float],
) -> torch.Tensor:
    yc = y.contiguous()
    gc = g.contiguous()
    gx = torch.empty_like(gc)
    if gc.numel() == 0:
        return gx
    N = gc.shape[-1]
    M = gc.numel() // N
    s_bmul = _unpack_slot(slot_ints, slot_floats, 0)
    s_bsub = _unpack_slot(slot_ints, slot_floats, 1)
    s_bout = _unpack_slot(slot_ints, slot_floats, 2)
    s_mul = _unpack_slot(slot_ints, slot_floats, 3)
    s_acc = _unpack_slot(slot_ints, slot_floats, 4)

    if acc_mode == _ACC_PARALLEL and N <= _MAX_PARALLEL_N:
        block_n = _next_pow2(N)
        wrap_triton(_softmax_bwd_parallel_kernel)[(M,)](
            yc, gc, gx, M, N, block_n, *s_bmul, *s_bsub, *s_bout
        )
    else:
        block_m = 64 if M >= 64 else (32 if M >= 32 else 16)
        grid = (triton.cdiv(M, block_m),)
        wrap_triton(_softmax_bwd_seq_kernel)[grid](
            yc, gc, gx, M, N, block_m, acc_mode, *s_bmul, *s_bsub, *s_bout, *s_mul, *s_acc
        )
    return gx


@triton_op("mptorch::triton_qnorm_fwd", mutates_args={})
def _triton_qnorm_fwd_op(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    has_w: bool,
    has_b: bool,
    n_cols: int,
    eps: float,
    groups: int,
    c_per_group: int,
    spatial: int,
    is_groupnorm: bool,
    rms: bool,
    dev_mode: int,
    fisr_steps: int,
    acc_mode: int,
    slot_ints: list[int],
    slot_floats: list[float],
) -> torch.Tensor:
    xc = x.contiguous()
    wc = w.contiguous()
    bc = b.contiguous()
    y = torch.empty_like(xc)
    if xc.numel() == 0:
        return y
    M = xc.numel() // n_cols
    slots = [_unpack_slot(slot_ints, slot_floats, i) for i in range(10)]
    fwd_args = [a for s in slots[:8] for a in s]
    acc_args = [a for s in slots[8:10] for a in s]

    if acc_mode == _ACC_PARALLEL and n_cols <= _MAX_PARALLEL_N:
        block_n = _next_pow2(n_cols)
        wrap_triton(_norm_fwd_parallel_kernel)[(M,)](
            xc,
            wc,
            bc,
            y,
            M,
            n_cols,
            eps,
            groups,
            c_per_group,
            spatial,
            rms,
            dev_mode,
            fisr_steps,
            has_w,
            has_b,
            is_groupnorm,
            block_n,
            *fwd_args,
        )
    else:
        block_m = 64 if M >= 64 else (32 if M >= 32 else 16)
        grid = (triton.cdiv(M, block_m),)
        wrap_triton(_norm_fwd_seq_kernel)[grid](
            xc,
            wc,
            bc,
            y,
            M,
            n_cols,
            eps,
            groups,
            c_per_group,
            spatial,
            block_m,
            acc_mode,
            rms,
            dev_mode,
            fisr_steps,
            has_w,
            has_b,
            is_groupnorm,
            *fwd_args,
            *acc_args,
        )
    return y


@triton_op("mptorch::triton_qnorm_bwd_dx", mutates_args={})
def _triton_qnorm_bwd_dx_op(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    has_w: bool,
    n_cols: int,
    eps: float,
    groups: int,
    c_per_group: int,
    spatial: int,
    is_groupnorm: bool,
    rms: bool,
    write_stats: bool,
    write_gx: bool,
    acc_mode: int,
    slot_ints: list[int],
    slot_floats: list[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    gc = g.contiguous()
    wc = w.contiguous()
    M = xc.numel() // n_cols if n_cols > 0 else 0
    gx = torch.empty_like(gc) if write_gx else torch.empty(0, device=gc.device, dtype=gc.dtype)
    mean_out = (
        torch.empty((M,), device=gc.device, dtype=torch.float32)
        if write_stats
        else torch.empty(0, device=gc.device, dtype=torch.float32)
    )
    rstd_out = (
        torch.empty((M,), device=gc.device, dtype=torch.float32)
        if write_stats
        else torch.empty(0, device=gc.device, dtype=torch.float32)
    )
    if xc.numel() == 0:
        return gx, mean_out, rstd_out

    s_bmul = _unpack_slot(slot_ints, slot_floats, 0)
    s_bout = _unpack_slot(slot_ints, slot_floats, 1)
    s_mul = _unpack_slot(slot_ints, slot_floats, 2)
    s_acc = _unpack_slot(slot_ints, slot_floats, 3)

    block_m = 64 if M >= 64 else (32 if M >= 32 else 16)
    grid = (triton.cdiv(M, block_m),)
    wrap_triton(_norm_bwd_dx_seq_kernel)[grid](
        xc,
        gc,
        wc,
        gx,
        mean_out,
        rstd_out,
        M,
        n_cols,
        eps,
        groups,
        c_per_group,
        spatial,
        block_m,
        acc_mode,
        rms,
        has_w,
        is_groupnorm,
        write_stats,
        write_gx,
        *s_bmul,
        *s_bout,
        *s_mul,
        *s_acc,
    )
    return gx, mean_out, rstd_out


@triton_op("mptorch::triton_qnorm_bwd_dwb", mutates_args={})
def _triton_qnorm_bwd_dwb_op(
    x: torch.Tensor,
    g: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    n_cols: int,
    w_dtype_code: int,
    b_dtype_code: int,
    needs_w: bool,
    needs_b: bool,
    rms: bool,
    acc_mode: int,
    slot_ints: list[int],
    slot_floats: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    _CODE_TO_DTYPE = {0: torch.float32, 1: torch.float16, 2: torch.bfloat16}
    xc = x.contiguous()
    gc = g.contiguous()
    M = xc.numel() // n_cols if n_cols > 0 else 0
    gw = (
        torch.empty((n_cols,), device=gc.device, dtype=_CODE_TO_DTYPE[w_dtype_code])
        if needs_w
        else torch.empty(0, device=gc.device, dtype=torch.float32)
    )
    gb = (
        torch.empty((n_cols,), device=gc.device, dtype=_CODE_TO_DTYPE[b_dtype_code])
        if needs_b
        else torch.empty(0, device=gc.device, dtype=torch.float32)
    )
    if xc.numel() == 0:
        return gw, gb

    s_bmul = _unpack_slot(slot_ints, slot_floats, 0)
    s_bout = _unpack_slot(slot_ints, slot_floats, 1)
    s_mul = _unpack_slot(slot_ints, slot_floats, 2)
    s_acc = _unpack_slot(slot_ints, slot_floats, 3)

    block_n = 64 if n_cols >= 64 else (32 if n_cols >= 32 else 16)
    grid = (triton.cdiv(n_cols, block_n),)
    wrap_triton(_norm_bwd_dwb_kernel)[grid](
        xc,
        gc,
        mean,
        rstd,
        gw,
        gb,
        M,
        n_cols,
        block_n,
        acc_mode,
        rms,
        needs_w,
        needs_b,
        *s_bmul,
        *s_bout,
        *s_mul,
        *s_acc,
    )
    return gw, gb


# ---------------------------------------------------------------------------
# High-level dispatch helpers called from mptorch/quant/functional/norm.py
# ---------------------------------------------------------------------------

_DTYPE_TO_CODE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def _common_eligible(x: torch.Tensor, carrier: torch.dtype | None) -> bool:
    if not triton_available():
        return False
    if not x.is_cuda or x.dtype not in _DTYPE_TO_CODE:
        return False
    if carrier is not None and carrier != torch.float32:
        return False
    return True


def _check_all_findings(slots: tuple[Any, ...], dtype: torch.dtype) -> None:
    from .fused_gemm import _check_slot_findings

    for s in slots:
        _check_slot_findings(s, dtype)


def try_triton_softmax_forward(x: torch.Tensor, dim: int, f: Any) -> torch.Tensor | None:
    if not _common_eligible(x, f.carrier):
        return None
    if x.ndim == 0 or (dim % x.ndim) != x.ndim - 1:
        return None
    enc_mac = _encode_acc_mac(f.acc)
    if enc_mac is None:
        return None
    acc_mode, mi, mf, ai, af = enc_mac
    packed = _pack_slots((f.sub, f.exp, f.div))
    if packed is None:
        return None
    _check_all_findings((f.sub, f.exp, f.div), x.dtype)
    si, sf = packed
    si.extend(mi)
    si.extend(ai)
    sf.extend(mf)
    sf.extend(af)
    return _triton_qsoftmax_fwd_op(x, acc_mode, si, sf)


def try_triton_softmax_backward(
    x: torch.Tensor, dim: int, f: Any, g: torch.Tensor
) -> torch.Tensor | None:
    if not _common_eligible(g, f.carrier):
        return None
    if g.ndim == 0 or (dim % g.ndim) != g.ndim - 1:
        return None
    enc_mac = _encode_acc_mac(f.bwd_acc)
    if enc_mac is None:
        return None
    acc_mode, mi, mf, ai, af = enc_mac
    packed = _pack_slots((f.bwd_mul, f.bwd_sub, f.bwd_out))
    if packed is None:
        return None
    _check_all_findings((f.bwd_mul, f.bwd_sub, f.bwd_out), g.dtype)
    si, sf = packed
    si.extend(mi)
    si.extend(ai)
    sf.extend(mf)
    sf.extend(af)
    # Exact unrounded softmax matching PyTorch's closed-form backward definition
    y = torch.softmax(x, dim, dtype=torch.float32)
    return _triton_qsoftmax_bwd_op(y, g, acc_mode, si, sf)


def try_triton_norm_forward(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    n_cols: int,
    eps: float,
    f: Any,
    *,
    rms: bool,
    is_groupnorm: bool = False,
    groups: int = 1,
    c_per_group: int = 1,
    spatial: int = 1,
) -> torch.Tensor | None:
    from ..functional.pwl import FISR
    from . import triton_available as _avail  # noqa: F401

    if not _common_eligible(x, f.carrier):
        return None
    if weight is not None and weight.dtype not in _DTYPE_TO_CODE:
        return None
    if bias is not None and bias.dtype not in _DTYPE_TO_CODE:
        return None
    if f.inverse is None:
        fisr_steps = -1
    elif isinstance(f.inverse, FISR):
        fisr_steps = f.inverse.steps
    else:
        return None  # PWLTable falls back to host/CUDA path

    dev_map = {"std": _DEV_STD, "l1": _DEV_L1, "linf": _DEV_LINF}
    dev_mode = dev_map.get(f.deviation, -1)
    if dev_mode < 0:
        return None

    enc_mac = _encode_acc_mac(f.acc)
    if enc_mac is None:
        return None
    acc_mode, mi, mf, ai, af = enc_mac
    fwd_slots = (f.div, f.sub, f.sq, f.rsqrt, f.norm, f.mul, f.add, f.out)
    packed = _pack_slots(fwd_slots)
    if packed is None:
        return None
    _check_all_findings(fwd_slots, x.dtype)
    si, sf = packed
    si.extend(mi)
    si.extend(ai)
    sf.extend(mf)
    sf.extend(af)

    dummy = x.new_empty((1,))
    w_arg = weight if weight is not None else dummy
    b_arg = bias if bias is not None else dummy
    return _triton_qnorm_fwd_op(
        x,
        w_arg,
        b_arg,
        weight is not None,
        bias is not None,
        n_cols,
        float(eps),
        groups,
        c_per_group,
        spatial,
        is_groupnorm,
        rms,
        dev_mode,
        fisr_steps,
        acc_mode,
        si,
        sf,
    )


def try_triton_norm_backward(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    g: torch.Tensor,
    needs: tuple[bool, bool, bool],
    n_cols: int,
    eps: float,
    f: Any,
    *,
    rms: bool,
    is_groupnorm: bool = False,
    groups: int = 1,
    c_per_group: int = 1,
    spatial: int = 1,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    if not _common_eligible(g, f.carrier):
        return None
    if f.deviation != "std":
        return None
    if is_groupnorm and (needs[1] or needs[2]):
        # GroupNorm param grads reduce across (N, spatial); handle gx in Triton when w/b
        # are not needed, else fall back cleanly so channel-axis reduction stays bit-exact.
        return None
    if weight is not None and weight.dtype not in _DTYPE_TO_CODE:
        return None
    if bias is not None and bias.dtype not in _DTYPE_TO_CODE:
        return None
    enc_mac = _encode_acc_mac(f.bwd_acc)
    if enc_mac is None:
        return None
    acc_mode, mi, mf, ai, af = enc_mac
    bwd_slots = (f.bwd_mul, f.bwd_out)
    packed = _pack_slots(bwd_slots)
    if packed is None:
        return None
    _check_all_findings(bwd_slots, g.dtype)
    si, sf = packed
    si.extend(mi)
    si.extend(ai)
    sf.extend(mf)
    sf.extend(af)

    needs_x, needs_w, needs_b = needs
    needs_w = needs_w and (weight is not None)
    needs_b = needs_b and (bias is not None)
    if not (needs_x or needs_w or needs_b):
        return None, None, None

    dummy = x.new_empty((1,))
    w_arg = weight if weight is not None else dummy
    gx_t, mean_t, rstd_t = _triton_qnorm_bwd_dx_op(
        x,
        g,
        w_arg,
        weight is not None,
        n_cols,
        float(eps),
        groups,
        c_per_group,
        spatial,
        is_groupnorm,
        rms,
        needs_w,
        needs_x,
        acc_mode,
        si,
        sf,
    )
    gx = gx_t if needs_x else None
    gw = None
    gb = None
    if needs_w or needs_b:
        w_code = _DTYPE_TO_CODE[weight.dtype] if weight is not None else 0
        b_code = _DTYPE_TO_CODE[bias.dtype] if bias is not None else 0
        gw_t, gb_t = _triton_qnorm_bwd_dwb_op(
            x, g, mean_t, rstd_t, n_cols, w_code, b_code, needs_w, needs_b, rms, acc_mode, si, sf
        )
        if needs_w and weight is not None:
            gw = gw_t.reshape(weight.shape)
        if needs_b and bias is not None:
            gb = gb_t.reshape(bias.shape)
    return gx, gw, gb
