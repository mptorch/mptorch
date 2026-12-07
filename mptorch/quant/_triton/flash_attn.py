"""Single-kernel Triton FlashAttention-2 forward and backward with inline RNE casts.

Registered via ``torch.library.triton_op`` and ``register_autograd`` so
``torch.compile(fullgraph=True)`` lowers the full sequence length into an O(1)
graph node with O(L) activation memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from mptorch.number import AccumulateAlgorithm, RoundMode
from mptorch.quant.mac import FusedMac

from . import triton_available
from .casts import (
    SLOT_FLOAT_LEN,
    SLOT_INT_LEN,
    apply_rne_slot,
    encode_rne_slot,
)

if TYPE_CHECKING:
    from mptorch.quant.functional.attention import AttentionFormats

# Slot order packed into spec_ints / spec_floats (9 slots total):
#   0: qk.input_quant  (q)
#   1: qk.weight_quant (k)
#   2: pv.input_quant  (p)
#   3: pv.weight_quant (v)
#   4: pv.output_quant (out)
#   5: pv.igrad_quant  (dO for dP = dO @ V^T)
#   6: pv.wgrad_quant  (dO for dV = P^T @ dO)
#   7: qk.igrad_quant  (dS for dQ = dS @ K)
#   8: qk.wgrad_quant  (dS for dK = dS^T @ Q)
_NUM_SLOTS = 9
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)
_SUPPORTED_BLOCK_KV = (16, 32, 64, 128)


def _is_carrier_mac(mac: Any) -> bool:
    """True if ``mac`` is None or plain binary32 carrier ``FusedMac(None)``."""
    if mac is None:
        return True
    if type(mac) is not FusedMac:
        return False
    return (
        mac.fma is None
        and mac.rounding == RoundMode.RNE
        and mac.carrier_rounding == RoundMode.RNE
        and mac.accumulate_algorithm == AccumulateAlgorithm.NAIVE
        and (mac.carrier is None or mac.carrier == torch.float32)
    )


def _encode_all_slots(
    formats: AttentionFormats,
) -> tuple[list[int], list[float]] | None:
    qk, pv = formats.qk, formats.pv
    raw_slots = (
        None if qk is None else qk.input_quant,
        None if qk is None else qk.weight_quant,
        None if pv is None else pv.input_quant,
        None if pv is None else pv.weight_quant,
        None if pv is None else pv.output_quant,
        None if pv is None else pv.igrad_quant,
        None if pv is None else pv.wgrad_quant,
        None if qk is None else qk.igrad_quant,
        None if qk is None else qk.wgrad_quant,
    )
    ints: list[int] = []
    floats: list[float] = []
    for s in raw_slots:
        enc = encode_rne_slot(s)
        if enc is None:
            return None
        si, sf = enc
        ints.extend(si)
        floats.extend(sf)
    return ints, floats


def triton_flash_eligible(
    formats: AttentionFormats,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[list[int], list[float]] | None:
    """Return encoded slot lists if the Triton FA2 path handles this call, else ``None``."""
    if not triton_available():
        return None
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return None
    if mask is not None:
        return None
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    fl = formats.flash
    if fl is None:
        return None
    if fl.carrier is not None and fl.carrier != torch.float32:
        return None
    if fl.rescale is not None or fl.combine is not None or fl.lse is not None:
        return None
    if fl.block_kv not in _SUPPORTED_BLOCK_KV:
        return None
    d_k, d_v = q.size(-1), v.size(-1)
    if d_k != d_v or d_k not in _SUPPORTED_HEAD_DIMS:
        return None
    if q.size(-2) == 0 or k.size(-2) == 0:
        return None
    sc = formats.scores
    if sc is not None and (sc.quant is not None or sc.grad_quant is not None):
        return None
    sm = formats.softmax
    if sm is not None:
        for attr in ("sub", "exp", "div", "acc", "bwd_mul", "bwd_acc", "bwd_sub", "bwd_out"):
            if getattr(sm, attr) is not None:
                return None
    qk, pv = formats.qk, formats.pv
    if qk is not None:
        if qk.output_quant is not None:
            return None
        if not (
            _is_carrier_mac(qk.fwd_mac)
            and _is_carrier_mac(qk.igrad_mac)
            and _is_carrier_mac(qk.wgrad_mac)
        ):
            return None
    if pv is not None:
        if pv.rotation is not None:
            return None
        if not (
            _is_carrier_mac(pv.fwd_mac)
            and _is_carrier_mac(pv.igrad_mac)
            and _is_carrier_mac(pv.wgrad_mac)
        ):
            return None
    return _encode_all_slots(formats)


def _slot_kwargs(prefix: str, ints: list[int], floats: list[float], idx: int) -> dict[str, Any]:
    i0 = idx * SLOT_INT_LEN
    f0 = idx * SLOT_FLOAT_LEN
    return {
        f"{prefix}_KIND": ints[i0 + 0],
        f"{prefix}_SIGNED": ints[i0 + 1],
        f"{prefix}_I0": ints[i0 + 2],
        f"{prefix}_I1": ints[i0 + 3],
        f"{prefix}_I2": ints[i0 + 4],
        f"{prefix}_I3": ints[i0 + 5],
        f"{prefix}_I4": ints[i0 + 6],
        f"{prefix}_F0": floats[f0 + 0],
        f"{prefix}_F1": floats[f0 + 1],
        f"{prefix}_F2": floats[f0 + 2],
        f"{prefix}_F3": floats[f0 + 3],
        f"{prefix}_F4": floats[f0 + 4],
    }


# ---------------------------------------------------------------------------
# Forward kernel (FA2 Algorithm 1)
# ---------------------------------------------------------------------------


@triton.jit
def _flash_attn_fwd_kernel(
    Q,
    K,
    V,
    Out,
    Lse,
    stride_qbh,
    stride_qm,
    stride_qd,
    stride_kbh,
    stride_kn,
    stride_kd,
    stride_vbh,
    stride_vn,
    stride_vd,
    stride_obh,
    stride_om,
    stride_od,
    stride_lbh,
    stride_lm,
    L,
    S,
    scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    # Slot 0: Q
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
    # Slot 1: K
    K_KIND: tl.constexpr,
    K_SIGNED: tl.constexpr,
    K_I0: tl.constexpr,
    K_I1: tl.constexpr,
    K_I2: tl.constexpr,
    K_I3: tl.constexpr,
    K_I4: tl.constexpr,
    K_F0: tl.constexpr,
    K_F1: tl.constexpr,
    K_F2: tl.constexpr,
    K_F3: tl.constexpr,
    K_F4: tl.constexpr,
    # Slot 2: P
    P_KIND: tl.constexpr,
    P_SIGNED: tl.constexpr,
    P_I0: tl.constexpr,
    P_I1: tl.constexpr,
    P_I2: tl.constexpr,
    P_I3: tl.constexpr,
    P_I4: tl.constexpr,
    P_F0: tl.constexpr,
    P_F1: tl.constexpr,
    P_F2: tl.constexpr,
    P_F3: tl.constexpr,
    P_F4: tl.constexpr,
    # Slot 3: V
    V_KIND: tl.constexpr,
    V_SIGNED: tl.constexpr,
    V_I0: tl.constexpr,
    V_I1: tl.constexpr,
    V_I2: tl.constexpr,
    V_I3: tl.constexpr,
    V_I4: tl.constexpr,
    V_F0: tl.constexpr,
    V_F1: tl.constexpr,
    V_F2: tl.constexpr,
    V_F3: tl.constexpr,
    V_F4: tl.constexpr,
    # Slot 4: Out
    O_KIND: tl.constexpr,
    O_SIGNED: tl.constexpr,
    O_I0: tl.constexpr,
    O_I1: tl.constexpr,
    O_I2: tl.constexpr,
    O_I3: tl.constexpr,
    O_I4: tl.constexpr,
    O_F0: tl.constexpr,
    O_F1: tl.constexpr,
    O_F2: tl.constexpr,
    O_F3: tl.constexpr,
    O_F4: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, HEAD_DIM)
    rn_base = tl.arange(0, BLOCK_N)
    q_mask = rm < L

    q_ptrs = Q + pid_bh * stride_qbh + rm[:, None] * stride_qm + rd[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    q = apply_rne_slot(
        q, Q_KIND, Q_SIGNED, Q_I0, Q_I1, Q_I2, Q_I3, Q_I4, Q_F0, Q_F1, Q_F2, Q_F3, Q_F4
    )

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    hi_n = tl.minimum((pid_m + 1) * BLOCK_M, S) if IS_CAUSAL else S
    k_base = K + pid_bh * stride_kbh
    v_base = V + pid_bh * stride_vbh

    for start_n in range(0, hi_n, BLOCK_N):
        rn = start_n + rn_base
        k_mask = rn < S
        k_t = tl.load(
            k_base + rn[None, :] * stride_kn + rd[:, None] * stride_kd,
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        k_t = apply_rne_slot(
            k_t, K_KIND, K_SIGNED, K_I0, K_I1, K_I2, K_I3, K_I4, K_F0, K_F1, K_F2, K_F3, K_F4
        )

        s = tl.dot(q, k_t, input_precision="ieee") * scale
        if IS_CAUSAL:
            valid = (rm[:, None] >= rn[None, :]) & k_mask[None, :]
        else:
            valid = k_mask[None, :] & q_mask[:, None]
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - safe[:, None])
        alpha = tl.exp(m_i - safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        p_q = apply_rne_slot(
            p, P_KIND, P_SIGNED, P_I0, P_I1, P_I2, P_I3, P_I4, P_F0, P_F1, P_F2, P_F3, P_F4
        )
        v = tl.load(
            v_base + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v = apply_rne_slot(
            v, V_KIND, V_SIGNED, V_I0, V_I1, V_I2, V_I3, V_I4, V_F0, V_F1, V_F2, V_F3, V_F4
        )
        acc = tl.dot(p_q, v, acc=acc, input_precision="ieee")
        m_i = m_new

    dead = l_i == 0.0
    o = acc / tl.where(dead, 1.0, l_i)[:, None]
    o = apply_rne_slot(
        o, O_KIND, O_SIGNED, O_I0, O_I1, O_I2, O_I3, O_I4, O_F0, O_F1, O_F2, O_F3, O_F4
    )
    safe_m = tl.where(m_i == float("-inf"), 0.0, m_i)
    lse = tl.where(dead, float("-inf"), safe_m + tl.log(l_i))

    o_ptrs = Out + pid_bh * stride_obh + rm[:, None] * stride_om + rd[None, :] * stride_od
    tl.store(o_ptrs, o.to(Out.dtype.element_ty), mask=q_mask[:, None])
    lse_ptrs = Lse + pid_bh * stride_lbh + rm * stride_lm
    tl.store(lse_ptrs, lse, mask=q_mask)


# ---------------------------------------------------------------------------
# Backward kernels (FA2 Algorithm 2, atomic-free split dK/dV + dQ)
# ---------------------------------------------------------------------------


@triton.jit
def _flash_attn_bwd_preprocess_kernel(
    Out,
    dO,
    Delta,
    stride_obh,
    stride_om,
    stride_od,
    stride_dobh,
    stride_dom,
    stride_dod,
    stride_dbh,
    stride_dm,
    L,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, HEAD_DIM)
    mask = rm < L
    o = tl.load(
        Out + pid_bh * stride_obh + rm[:, None] * stride_om + rd[None, :] * stride_od,
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + pid_bh * stride_dobh + rm[:, None] * stride_dom + rd[None, :] * stride_dod,
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + pid_bh * stride_dbh + rm * stride_dm, delta, mask=mask)


@triton.jit
def _flash_attn_bwd_dkdv_kernel(
    Q,
    K,
    V,
    dO,
    Lse,
    Delta,
    dK,
    dV,
    stride_qbh,
    stride_qm,
    stride_qd,
    stride_kbh,
    stride_kn,
    stride_kd,
    stride_vbh,
    stride_vn,
    stride_vd,
    stride_dobh,
    stride_dom,
    stride_dod,
    stride_lbh,
    stride_lm,
    stride_dbh,
    stride_dm,
    stride_dkbh,
    stride_dkn,
    stride_dkd,
    stride_dvbh,
    stride_dvn,
    stride_dvd,
    L,
    S,
    scale,
    IS_CAUSAL: tl.constexpr,
    NEED_K: tl.constexpr,
    NEED_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    # Q, K, P, V, dO_p, dO_v, dS_k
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
    K_KIND: tl.constexpr,
    K_SIGNED: tl.constexpr,
    K_I0: tl.constexpr,
    K_I1: tl.constexpr,
    K_I2: tl.constexpr,
    K_I3: tl.constexpr,
    K_I4: tl.constexpr,
    K_F0: tl.constexpr,
    K_F1: tl.constexpr,
    K_F2: tl.constexpr,
    K_F3: tl.constexpr,
    K_F4: tl.constexpr,
    P_KIND: tl.constexpr,
    P_SIGNED: tl.constexpr,
    P_I0: tl.constexpr,
    P_I1: tl.constexpr,
    P_I2: tl.constexpr,
    P_I3: tl.constexpr,
    P_I4: tl.constexpr,
    P_F0: tl.constexpr,
    P_F1: tl.constexpr,
    P_F2: tl.constexpr,
    P_F3: tl.constexpr,
    P_F4: tl.constexpr,
    V_KIND: tl.constexpr,
    V_SIGNED: tl.constexpr,
    V_I0: tl.constexpr,
    V_I1: tl.constexpr,
    V_I2: tl.constexpr,
    V_I3: tl.constexpr,
    V_I4: tl.constexpr,
    V_F0: tl.constexpr,
    V_F1: tl.constexpr,
    V_F2: tl.constexpr,
    V_F3: tl.constexpr,
    V_F4: tl.constexpr,
    DOP_KIND: tl.constexpr,
    DOP_SIGNED: tl.constexpr,
    DOP_I0: tl.constexpr,
    DOP_I1: tl.constexpr,
    DOP_I2: tl.constexpr,
    DOP_I3: tl.constexpr,
    DOP_I4: tl.constexpr,
    DOP_F0: tl.constexpr,
    DOP_F1: tl.constexpr,
    DOP_F2: tl.constexpr,
    DOP_F3: tl.constexpr,
    DOP_F4: tl.constexpr,
    DOV_KIND: tl.constexpr,
    DOV_SIGNED: tl.constexpr,
    DOV_I0: tl.constexpr,
    DOV_I1: tl.constexpr,
    DOV_I2: tl.constexpr,
    DOV_I3: tl.constexpr,
    DOV_I4: tl.constexpr,
    DOV_F0: tl.constexpr,
    DOV_F1: tl.constexpr,
    DOV_F2: tl.constexpr,
    DOV_F3: tl.constexpr,
    DOV_F4: tl.constexpr,
    DSK_KIND: tl.constexpr,
    DSK_SIGNED: tl.constexpr,
    DSK_I0: tl.constexpr,
    DSK_I1: tl.constexpr,
    DSK_I2: tl.constexpr,
    DSK_I3: tl.constexpr,
    DSK_I4: tl.constexpr,
    DSK_F0: tl.constexpr,
    DSK_F1: tl.constexpr,
    DSK_F2: tl.constexpr,
    DSK_F3: tl.constexpr,
    DSK_F4: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rd = tl.arange(0, HEAD_DIM)
    rm_base = tl.arange(0, BLOCK_M)
    k_mask = rn < S

    k = tl.load(
        K + pid_bh * stride_kbh + rn[:, None] * stride_kn + rd[None, :] * stride_kd,
        mask=k_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    k = apply_rne_slot(
        k, K_KIND, K_SIGNED, K_I0, K_I1, K_I2, K_I3, K_I4, K_F0, K_F1, K_F2, K_F3, K_F4
    )
    if NEED_K:
        v = tl.load(
            V + pid_bh * stride_vbh + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v = apply_rne_slot(
            v, V_KIND, V_SIGNED, V_I0, V_I1, V_I2, V_I3, V_I4, V_F0, V_F1, V_F2, V_F3, V_F4
        )
    else:
        v = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    lo_m = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M if IS_CAUSAL else 0
    q_base = Q + pid_bh * stride_qbh
    do_base = dO + pid_bh * stride_dobh
    lse_base = Lse + pid_bh * stride_lbh
    d_base = Delta + pid_bh * stride_dbh

    for start_m in range(lo_m, L, BLOCK_M):
        rm = start_m + rm_base
        q_mask = rm < L
        q = tl.load(
            q_base + rm[:, None] * stride_qm + rd[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        q = apply_rne_slot(
            q, Q_KIND, Q_SIGNED, Q_I0, Q_I1, Q_I2, Q_I3, Q_I4, Q_F0, Q_F1, Q_F2, Q_F3, Q_F4
        )
        do = tl.load(
            do_base + rm[:, None] * stride_dom + rd[None, :] * stride_dod,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(lse_base + rm * stride_lm, mask=q_mask, other=float("-inf"))

        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        if IS_CAUSAL:
            valid = (rm[:, None] >= rn[None, :]) & q_mask[:, None] & k_mask[None, :]
        else:
            valid = q_mask[:, None] & k_mask[None, :]
        s = tl.where(valid, s, float("-inf"))
        lse_safe = tl.where(lse == float("-inf"), 0.0, lse)
        p = tl.exp(s - lse_safe[:, None])

        if NEED_V:
            p_q = apply_rne_slot(
                p, P_KIND, P_SIGNED, P_I0, P_I1, P_I2, P_I3, P_I4, P_F0, P_F1, P_F2, P_F3, P_F4
            )
            do_v = apply_rne_slot(
                do,
                DOV_KIND,
                DOV_SIGNED,
                DOV_I0,
                DOV_I1,
                DOV_I2,
                DOV_I3,
                DOV_I4,
                DOV_F0,
                DOV_F1,
                DOV_F2,
                DOV_F3,
                DOV_F4,
            )
            dv = tl.dot(tl.trans(p_q), do_v, acc=dv, input_precision="ieee")

        if NEED_K:
            delta = tl.load(d_base + rm * stride_dm, mask=q_mask, other=0.0)
            do_p = apply_rne_slot(
                do,
                DOP_KIND,
                DOP_SIGNED,
                DOP_I0,
                DOP_I1,
                DOP_I2,
                DOP_I3,
                DOP_I4,
                DOP_F0,
                DOP_F1,
                DOP_F2,
                DOP_F3,
                DOP_F4,
            )
            dp = tl.dot(do_p, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * scale
            ds_k = apply_rne_slot(
                ds,
                DSK_KIND,
                DSK_SIGNED,
                DSK_I0,
                DSK_I1,
                DSK_I2,
                DSK_I3,
                DSK_I4,
                DSK_F0,
                DSK_F1,
                DSK_F2,
                DSK_F3,
                DSK_F4,
            )
            dk = tl.dot(tl.trans(ds_k), q, acc=dk, input_precision="ieee")

    if NEED_K:
        tl.store(
            dK + pid_bh * stride_dkbh + rn[:, None] * stride_dkn + rd[None, :] * stride_dkd,
            dk.to(dK.dtype.element_ty),
            mask=k_mask[:, None],
        )
    if NEED_V:
        tl.store(
            dV + pid_bh * stride_dvbh + rn[:, None] * stride_dvn + rd[None, :] * stride_dvd,
            dv.to(dV.dtype.element_ty),
            mask=k_mask[:, None],
        )


@triton.jit
def _flash_attn_bwd_dq_kernel(
    Q,
    K,
    V,
    dO,
    Lse,
    Delta,
    dQ,
    stride_qbh,
    stride_qm,
    stride_qd,
    stride_kbh,
    stride_kn,
    stride_kd,
    stride_vbh,
    stride_vn,
    stride_vd,
    stride_dobh,
    stride_dom,
    stride_dod,
    stride_lbh,
    stride_lm,
    stride_dbh,
    stride_dm,
    stride_dqbh,
    stride_dqm,
    stride_dqd,
    L,
    S,
    scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    # Q, K, V, dO_p, dS_q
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
    K_KIND: tl.constexpr,
    K_SIGNED: tl.constexpr,
    K_I0: tl.constexpr,
    K_I1: tl.constexpr,
    K_I2: tl.constexpr,
    K_I3: tl.constexpr,
    K_I4: tl.constexpr,
    K_F0: tl.constexpr,
    K_F1: tl.constexpr,
    K_F2: tl.constexpr,
    K_F3: tl.constexpr,
    K_F4: tl.constexpr,
    V_KIND: tl.constexpr,
    V_SIGNED: tl.constexpr,
    V_I0: tl.constexpr,
    V_I1: tl.constexpr,
    V_I2: tl.constexpr,
    V_I3: tl.constexpr,
    V_I4: tl.constexpr,
    V_F0: tl.constexpr,
    V_F1: tl.constexpr,
    V_F2: tl.constexpr,
    V_F3: tl.constexpr,
    V_F4: tl.constexpr,
    DOP_KIND: tl.constexpr,
    DOP_SIGNED: tl.constexpr,
    DOP_I0: tl.constexpr,
    DOP_I1: tl.constexpr,
    DOP_I2: tl.constexpr,
    DOP_I3: tl.constexpr,
    DOP_I4: tl.constexpr,
    DOP_F0: tl.constexpr,
    DOP_F1: tl.constexpr,
    DOP_F2: tl.constexpr,
    DOP_F3: tl.constexpr,
    DOP_F4: tl.constexpr,
    DSQ_KIND: tl.constexpr,
    DSQ_SIGNED: tl.constexpr,
    DSQ_I0: tl.constexpr,
    DSQ_I1: tl.constexpr,
    DSQ_I2: tl.constexpr,
    DSQ_I3: tl.constexpr,
    DSQ_I4: tl.constexpr,
    DSQ_F0: tl.constexpr,
    DSQ_F1: tl.constexpr,
    DSQ_F2: tl.constexpr,
    DSQ_F3: tl.constexpr,
    DSQ_F4: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, HEAD_DIM)
    rn_base = tl.arange(0, BLOCK_N)
    q_mask = rm < L

    q = tl.load(
        Q + pid_bh * stride_qbh + rm[:, None] * stride_qm + rd[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q = apply_rne_slot(
        q, Q_KIND, Q_SIGNED, Q_I0, Q_I1, Q_I2, Q_I3, Q_I4, Q_F0, Q_F1, Q_F2, Q_F3, Q_F4
    )
    do = tl.load(
        dO + pid_bh * stride_dobh + rm[:, None] * stride_dom + rd[None, :] * stride_dod,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do_p = apply_rne_slot(
        do,
        DOP_KIND,
        DOP_SIGNED,
        DOP_I0,
        DOP_I1,
        DOP_I2,
        DOP_I3,
        DOP_I4,
        DOP_F0,
        DOP_F1,
        DOP_F2,
        DOP_F3,
        DOP_F4,
    )
    lse = tl.load(Lse + pid_bh * stride_lbh + rm * stride_lm, mask=q_mask, other=float("-inf"))
    delta = tl.load(Delta + pid_bh * stride_dbh + rm * stride_dm, mask=q_mask, other=0.0)
    lse_safe = tl.where(lse == float("-inf"), 0.0, lse)

    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    hi_n = tl.minimum((pid_m + 1) * BLOCK_M, S) if IS_CAUSAL else S
    k_base = K + pid_bh * stride_kbh
    v_base = V + pid_bh * stride_vbh

    for start_n in range(0, hi_n, BLOCK_N):
        rn = start_n + rn_base
        k_mask = rn < S
        k = tl.load(
            k_base + rn[:, None] * stride_kn + rd[None, :] * stride_kd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        k = apply_rne_slot(
            k, K_KIND, K_SIGNED, K_I0, K_I1, K_I2, K_I3, K_I4, K_F0, K_F1, K_F2, K_F3, K_F4
        )
        v = tl.load(
            v_base + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v = apply_rne_slot(
            v, V_KIND, V_SIGNED, V_I0, V_I1, V_I2, V_I3, V_I4, V_F0, V_F1, V_F2, V_F3, V_F4
        )

        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        if IS_CAUSAL:
            valid = (rm[:, None] >= rn[None, :]) & q_mask[:, None] & k_mask[None, :]
        else:
            valid = q_mask[:, None] & k_mask[None, :]
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - lse_safe[:, None])

        dp = tl.dot(do_p, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None]) * scale
        ds_q = apply_rne_slot(
            ds,
            DSQ_KIND,
            DSQ_SIGNED,
            DSQ_I0,
            DSQ_I1,
            DSQ_I2,
            DSQ_I3,
            DSQ_I4,
            DSQ_F0,
            DSQ_F1,
            DSQ_F2,
            DSQ_F3,
            DSQ_F4,
        )
        dq = tl.dot(ds_q, k, acc=dq, input_precision="ieee")

    tl.store(
        dQ + pid_bh * stride_dqbh + rm[:, None] * stride_dqm + rd[None, :] * stride_dqd,
        dq.to(dQ.dtype.element_ty),
        mask=q_mask[:, None],
    )


# ---------------------------------------------------------------------------
# torch.library.triton_op wrappers + autograd registration
# ---------------------------------------------------------------------------


def _block_m_for(block_kv: int) -> int:
    return 32 if block_kv <= 32 else 16


@triton_op("mptorch::triton_flash_attn_fwd", mutates_args={})
def _triton_flash_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    is_causal: bool,
    block_kv: int,
    spec_ints: list[int],
    spec_floats: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    bh, L, D = q.shape
    S = k.size(1)
    out = torch.empty_like(q)
    lse = torch.empty((bh, L), dtype=torch.float32, device=q.device)
    bm = _block_m_for(block_kv)
    num_stages = 2 if block_kv <= 64 else 1
    grid = (triton.cdiv(L, bm), bh)
    kwargs: dict[str, Any] = {}
    kwargs.update(_slot_kwargs("Q", spec_ints, spec_floats, 0))
    kwargs.update(_slot_kwargs("K", spec_ints, spec_floats, 1))
    kwargs.update(_slot_kwargs("P", spec_ints, spec_floats, 2))
    kwargs.update(_slot_kwargs("V", spec_ints, spec_floats, 3))
    kwargs.update(_slot_kwargs("O", spec_ints, spec_floats, 4))
    wrap_triton(_flash_attn_fwd_kernel)[grid](
        q,
        k,
        v,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        L,
        S,
        scale,
        IS_CAUSAL=is_causal,
        BLOCK_M=bm,
        BLOCK_N=block_kv,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=num_stages,
        **kwargs,
    )
    return out, lse


@triton_op("mptorch::triton_flash_attn_bwd", mutates_args={})
def _triton_flash_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    is_causal: bool,
    block_kv: int,
    need_q: bool,
    need_k: bool,
    need_v: bool,
    spec_ints: list[int],
    spec_floats: list[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, L, D = q.shape
    S = k.size(1)
    do = grad_out.contiguous()
    dq = torch.empty_like(q) if need_q else q.new_empty((0,))
    dk = torch.empty_like(k) if need_k else k.new_empty((0,))
    dv = torch.empty_like(v) if need_v else v.new_empty((0,))
    bm = _block_m_for(block_kv)
    num_stages = 2 if block_kv <= 64 else 1

    delta = torch.empty((bh, L), dtype=torch.float32, device=q.device)
    if need_q or need_k:
        wrap_triton(_flash_attn_bwd_preprocess_kernel)[(triton.cdiv(L, 32), bh)](
            out,
            do,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            delta.stride(0),
            delta.stride(1),
            L,
            BLOCK_M=32,
            HEAD_DIM=D,
            num_warps=4,
        )

    if need_k or need_v:
        # Use non-empty dummy buffers for skipped outputs (never written due to NEED_K/NEED_V).
        dk_buf = dk if need_k else k
        dv_buf = dv if need_v else v
        kw_dkdv: dict[str, Any] = {}
        kw_dkdv.update(_slot_kwargs("Q", spec_ints, spec_floats, 0))
        kw_dkdv.update(_slot_kwargs("K", spec_ints, spec_floats, 1))
        kw_dkdv.update(_slot_kwargs("P", spec_ints, spec_floats, 2))
        kw_dkdv.update(_slot_kwargs("V", spec_ints, spec_floats, 3))
        kw_dkdv.update(_slot_kwargs("DOP", spec_ints, spec_floats, 5))
        kw_dkdv.update(_slot_kwargs("DOV", spec_ints, spec_floats, 6))
        kw_dkdv.update(_slot_kwargs("DSK", spec_ints, spec_floats, 8))
        # Keep backward tiles <= 32x32 so SRAM/register pressure never spills in fp32.
        bwd_bm = 32 if block_kv <= 32 else 16
        bwd_bn = min(block_kv, 32)
        wrap_triton(_flash_attn_bwd_dkdv_kernel)[(triton.cdiv(S, bwd_bn), bh)](
            q,
            k,
            v,
            do,
            lse,
            delta,
            dk_buf,
            dv_buf,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            lse.stride(0),
            lse.stride(1),
            delta.stride(0),
            delta.stride(1),
            dk_buf.stride(0),
            dk_buf.stride(1),
            dk_buf.stride(2),
            dv_buf.stride(0),
            dv_buf.stride(1),
            dv_buf.stride(2),
            L,
            S,
            scale,
            IS_CAUSAL=is_causal,
            NEED_K=need_k,
            NEED_V=need_v,
            BLOCK_M=bwd_bm,
            BLOCK_N=bwd_bn,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=num_stages,
            **kw_dkdv,
        )

    if need_q:
        kw_dq: dict[str, Any] = {}
        kw_dq.update(_slot_kwargs("Q", spec_ints, spec_floats, 0))
        kw_dq.update(_slot_kwargs("K", spec_ints, spec_floats, 1))
        kw_dq.update(_slot_kwargs("V", spec_ints, spec_floats, 3))
        kw_dq.update(_slot_kwargs("DOP", spec_ints, spec_floats, 5))
        kw_dq.update(_slot_kwargs("DSQ", spec_ints, spec_floats, 7))
        bwd_bn = min(block_kv, 32)
        wrap_triton(_flash_attn_bwd_dq_kernel)[(triton.cdiv(L, bm), bh)](
            q,
            k,
            v,
            do,
            lse,
            delta,
            dq,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            lse.stride(0),
            lse.stride(1),
            delta.stride(0),
            delta.stride(1),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            L,
            S,
            scale,
            IS_CAUSAL=is_causal,
            BLOCK_M=bm,
            BLOCK_N=bwd_bn,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=num_stages,
            **kw_dq,
        )
    return dq, dk, dv


def _setup_flash_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]
) -> None:
    q, k, v, scale, is_causal, block_kv, spec_ints, spec_floats = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.scale = scale
    ctx.is_causal = is_causal
    ctx.block_kv = block_kv
    ctx.spec_ints = spec_ints
    ctx.spec_floats = spec_floats


def _flash_backward(
    ctx: Any, grad_out: torch.Tensor, _grad_lse: torch.Tensor
) -> tuple[torch.Tensor | None, ...]:
    q, k, v, out, lse = ctx.saved_tensors
    need_q, need_k, need_v = ctx.needs_input_grad[:3]
    dq, dk, dv = _triton_flash_attn_bwd(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        ctx.scale,
        ctx.is_causal,
        ctx.block_kv,
        need_q,
        need_k,
        need_v,
        ctx.spec_ints,
        ctx.spec_floats,
    )
    return (
        dq if need_q else None,
        dk if need_k else None,
        dv if need_v else None,
        None,
        None,
        None,
        None,
        None,
    )


_triton_flash_attn_fwd.register_autograd(_flash_backward, setup_context=_setup_flash_context)


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    is_causal: bool,
    block_kv: int,
    spec_ints: list[int],
    spec_floats: list[float],
) -> torch.Tensor:
    """Execute Triton FA2 on arbitrary ``(*batch, L, D)`` / ``(*batch, S, D)`` inputs."""
    batch = q.shape[:-2]
    L, D = q.shape[-2], q.shape[-1]
    S = k.shape[-2]
    q3 = q.contiguous().reshape(-1, L, D)
    k3 = k.contiguous().reshape(-1, S, D)
    v3 = v.contiguous().reshape(-1, S, D)
    out3, _lse = _triton_flash_attn_fwd(
        q3, k3, v3, scale, is_causal, block_kv, spec_ints, spec_floats
    )
    return out3.reshape(*batch, L, D)
