"""Single-kernel Triton FlashAttention-2/3 forward and backward with inline casts.

Supports:
- Broadcastable boolean and additive float ``attn_mask`` (forward & backward)
- All deterministic binary32 ``Quant`` slots (RNE & directed)
- Inline SRAM per-tile / per-row ``ScaledQuant`` (FA3-style dynamic scaling)
- Inline ``SoftmaxFormats`` pointwise slots, ``scores`` slots, and ``FlashFormats`` slots
- Opt-in ``sm_89+`` hardware FP8 Tensor Core ``Q@K^T`` and ``P@V`` (``tensor_core=True``)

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
from triton.language.extra.cuda import libdevice

from mptorch.number import AccumulateAlgorithm, RoundMode
from mptorch.quant.mac import FusedMac

from . import triton_available
from .casts import (
    EMPTY_SLOT_FLOATS,
    EMPTY_SLOT_INTS,
    SLOT_FLOAT_LEN,
    SLOT_INT_LEN,
    apply_rne_slot,
    encode_det_slot,
    encode_rne_format,
)
from .tensorcore_gemm import _cast_to_fp8, _ocp_fp8_code, require_fp8_tensor_core

if TYPE_CHECKING:
    from mptorch.quant.functional.attention import AttentionFormats

# Slot layout in spec_ints / spec_floats (20 slots total):
#   0: qk.input_quant    (Q)         [Quant or ScaledQuant]
#   1: qk.weight_quant   (K)         [Quant or ScaledQuant]
#   2: pv.input_quant    (P)         [Quant or ScaledQuant]
#   3: pv.weight_quant   (V)         [Quant or ScaledQuant]
#   4: pv.output_quant   (Out)       [Quant]
#   5: pv.igrad_quant    (dO for dP) [Quant or ScaledQuant]
#   6: pv.wgrad_quant    (dO for dV) [Quant or ScaledQuant]
#   7: qk.igrad_quant    (dS for dQ) [Quant or ScaledQuant]
#   8: qk.wgrad_quant    (dS for dK) [Quant or ScaledQuant]
#   9: scores.quant      (S * scale)
#  10: scores.grad_quant (dS * scale)
#  11: softmax.sub
#  12: softmax.exp
#  13: softmax.div
#  14: softmax.bwd_mul
#  15: softmax.bwd_sub
#  16: softmax.bwd_out
#  17: flash.rescale
#  18: flash.combine
#  19: flash.lse
_NUM_OPERAND_SLOTS = 9
_NUM_SLOTS = 20
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)
_SUPPORTED_BLOCK_KV = (16, 32, 64, 128)
_SUPPORTED_BLOCK_Q = (16, 32, 64)

# ScaledQuant per-tile mode codes
_SQ_NONE = 0
_SQ_TILE = 1
_SQ_ROW = 2
_TL_SQ_NONE = tl.constexpr(_SQ_NONE)
_TL_SQ_TILE = tl.constexpr(_SQ_TILE)
_TL_SQ_ROW = tl.constexpr(_SQ_ROW)

# Mask mode codes
_MASK_NONE = 0
_MASK_BOOL = 1
_MASK_FLOAT = 2
_TL_MASK_NONE = tl.constexpr(_MASK_NONE)
_TL_MASK_BOOL = tl.constexpr(_MASK_BOOL)
_TL_MASK_FLOAT = tl.constexpr(_MASK_FLOAT)


def _is_carrier_mac(mac: Any, *, allow_tc: bool = False) -> bool:
    """True if ``mac`` is None or binary32 carrier ``FusedMac(None)``."""
    if mac is None:
        return True
    if type(mac) is not FusedMac:
        return False
    if not allow_tc and mac.tensor_core:
        return False
    return (
        mac.fma is None
        and mac.rounding == RoundMode.RNE
        and mac.carrier_rounding == RoundMode.RNE
        and mac.accumulate_algorithm == AccumulateAlgorithm.NAIVE
        and (mac.carrier is None or mac.carrier == torch.float32)
    )


def _mac_is_tc(mac: Any) -> bool:
    return type(mac) is FusedMac and bool(mac.tensor_core)


def _encode_operand_slot(
    slot: Any, *, allow_scaled: bool, allow_row: bool
) -> tuple[tuple[int, ...], tuple[float, ...], int, int, float, float, int] | None:
    """Encode an operand slot (``None``, deterministic ``Quant``, or ``ScaledQuant``).

    Returns ``(slot_ints, slot_floats, sq_mode, sq_pow2, sq_target_eff, sq_eps, fp8_code)``
    where ``fp8_code`` is ``-1`` if not an OCP FP8 RNE slot.
    """
    from mptorch.quant.mac import Quant
    from mptorch.quant.scaled import ScaledQuant

    if slot is None:
        return (EMPTY_SLOT_INTS, EMPTY_SLOT_FLOATS, _SQ_NONE, 0, 1.0, 1e-30, -1)
    if type(slot) is Quant:
        enc = encode_det_slot(slot)
        if enc is None:
            return None
        fp8 = (
            _ocp_fp8_code(slot.fmt)
            if (slot.rounding == RoundMode.RNE and not slot.inplace)
            else None
        )
        return (enc[0], enc[1], _SQ_NONE, 0, 1.0, 1e-30, -1 if fp8 is None else fp8)
    if allow_scaled and type(slot) is ScaledQuant:
        if slot.carrier is not None and slot.carrier != torch.float32:
            return None
        if slot.granularity == "tensor":
            sq_mode = _SQ_TILE
        elif slot.granularity == "row" and allow_row and slot.axis == -1:
            sq_mode = _SQ_ROW
        else:
            return None
        if slot.rounding == RoundMode.RNE:
            enc = encode_rne_format(slot.fmt)
        else:
            enc = encode_det_slot(slot._quant) if not slot._quant.inplace else None
            if enc is None:
                enc = encode_det_slot(Quant(slot.fmt, slot.rounding))
        if enc is None:
            return None
        assert slot.target is not None
        target_eff = float(slot.target) / (2.0**slot.margin) if slot.margin else float(slot.target)
        fp8 = _ocp_fp8_code(slot.fmt) if slot.rounding == RoundMode.RNE else None
        return (
            enc[0],
            enc[1],
            sq_mode,
            int(slot.pow2),
            target_eff,
            float(slot.eps),
            -1 if fp8 is None else fp8,
        )
    return None


def _encode_all_slots(
    formats: AttentionFormats,
    device: torch.device,
) -> tuple[list[int], list[float], list[int], list[float], list[int], int] | None:
    qk, pv, sc, sm, fl = formats.qk, formats.pv, formats.scores, formats.softmax, formats.flash
    assert fl is not None

    # Operand slots 0..8
    # Note: K in _flash_forward is transposed (k.mT), so row-granularity on K reduces over
    # block_kv rather than HEAD_DIM; keep allow_row=False on K (tile-tensor is always exact).
    operand_specs = (
        (None if qk is None else qk.input_quant, True, True),  # 0: Q
        (None if qk is None else qk.weight_quant, True, False),  # 1: K
        (None if pv is None else pv.input_quant, True, True),  # 2: P
        (None if pv is None else pv.weight_quant, True, True),  # 3: V
        (None if pv is None else pv.output_quant, False, False),  # 4: Out
        (None if pv is None else pv.igrad_quant, True, True),  # 5: dO_p
        (None if pv is None else pv.wgrad_quant, True, True),  # 6: dO_v
        (None if qk is None else qk.igrad_quant, True, True),  # 7: dS_q
        (None if qk is None else qk.wgrad_quant, True, True),  # 8: dS_k
    )

    spec_ints: list[int] = []
    spec_floats: list[float] = []
    sq_ints: list[int] = []
    sq_floats: list[float] = []
    fp8_codes: list[int] = []
    any_tile_scaled = False

    for raw_s, allow_sq, allow_row in operand_specs:
        res = _encode_operand_slot(raw_s, allow_scaled=allow_sq, allow_row=allow_row)
        if res is None:
            return None
        si, sf, sq_mode, sq_pow2, sq_target, sq_eps, fp8_c = res
        spec_ints.extend(si)
        spec_floats.extend(sf)
        sq_ints.extend((sq_mode, sq_pow2))
        sq_floats.extend((sq_target, sq_eps))
        fp8_codes.append(fp8_c)
        if sq_mode == _SQ_TILE:
            any_tile_scaled = True

    # Pointwise slots 9..19
    pw_slots = (
        None if sc is None else sc.quant,
        None if sc is None else sc.grad_quant,
        None if sm is None else sm.sub,
        None if sm is None else sm.exp,
        None if sm is None else sm.div,
        None if sm is None else sm.bwd_mul,
        None if sm is None else sm.bwd_sub,
        None if sm is None else sm.bwd_out,
        fl.rescale,
        fl.combine,
        fl.lse,
    )
    for raw_s in pw_slots:
        enc = encode_det_slot(raw_s)
        if enc is None:
            return None
        spec_ints.extend(enc[0])
        spec_floats.extend(enc[1])

    # Opt-in FP8 Tensor Core flags for the 6 attention GEMMs (qk/pv fwd, igrad, wgrad)
    qk_fwd_tc = _mac_is_tc(None if qk is None else qk.fwd_mac)
    pv_fwd_tc = _mac_is_tc(None if pv is None else pv.fwd_mac)
    pv_igrad_tc = _mac_is_tc(None if pv is None else pv.igrad_mac)
    pv_wgrad_tc = _mac_is_tc(None if pv is None else pv.wgrad_mac)
    qk_igrad_tc = _mac_is_tc(None if qk is None else qk.igrad_mac)
    qk_wgrad_tc = _mac_is_tc(None if qk is None else qk.wgrad_mac)
    any_tc = qk_fwd_tc or pv_fwd_tc or pv_igrad_tc or pv_wgrad_tc or qk_igrad_tc or qk_wgrad_tc
    if any_tc:
        require_fp8_tensor_core(device)
        # Validate every TC matmul has compatible FP8 operand slots (unscaled or tile-scaled)
        pairs = (
            (qk_fwd_tc, 0, 1),
            (pv_fwd_tc, 2, 3),
            (pv_igrad_tc, 5, 3),
            (pv_wgrad_tc, 2, 6),
            (qk_igrad_tc, 7, 1),
            (qk_wgrad_tc, 8, 0),
        )
        for enabled, a_idx, b_idx in pairs:
            if not enabled:
                continue
            if fp8_codes[a_idx] < 0 or fp8_codes[b_idx] < 0:
                raise ValueError(
                    "tensor_core=True in FlashAttention requires RNE OFP8_E4M3 or OFP8_E5M2 "
                    "Quant or tile-granularity ScaledQuant operand slots"
                )
            if sq_ints[a_idx * 2] == _SQ_ROW or sq_ints[b_idx * 2] == _SQ_ROW:
                raise ValueError(
                    "tensor_core=True in FlashAttention supports Quant or tensor-granularity "
                    "ScaledQuant (per-tile), not row-granularity ScaledQuant"
                )

    tc_ints = [
        fp8_codes[0] if qk_fwd_tc else -1,
        fp8_codes[1] if qk_fwd_tc else -1,
        fp8_codes[2] if pv_fwd_tc else -1,
        fp8_codes[3] if pv_fwd_tc else -1,
        fp8_codes[5] if pv_igrad_tc else -1,
        fp8_codes[3] if pv_igrad_tc else -1,
        fp8_codes[2] if pv_wgrad_tc else -1,
        fp8_codes[6] if pv_wgrad_tc else -1,
        fp8_codes[7] if qk_igrad_tc else -1,
        fp8_codes[1] if qk_igrad_tc else -1,
        fp8_codes[8] if qk_wgrad_tc else -1,
        fp8_codes[0] if qk_wgrad_tc else -1,
    ]

    if any_tile_scaled:
        if fl.block_q not in _SUPPORTED_BLOCK_Q:
            return None
        block_q = fl.block_q
    else:
        block_q = 32 if fl.block_kv <= 32 else 16

    return spec_ints, spec_floats, sq_ints, sq_floats, tc_ints, block_q


def triton_flash_eligible(
    formats: AttentionFormats,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[list[int], list[float], list[int], list[float], list[int], int] | None:
    """Return encoded slot lists if the Triton FA2/3 path handles this call, else ``None``."""
    if not triton_available():
        return None
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return None
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if mask is not None:
        if not mask.is_cuda:
            return None
        if mask.dtype not in (torch.bool, torch.float32, torch.float16, torch.bfloat16):
            return None
    fl = formats.flash
    if fl is None:
        return None
    if fl.carrier is not None and fl.carrier != torch.float32:
        return None
    if fl.block_kv not in _SUPPORTED_BLOCK_KV:
        return None
    d_k, d_v = q.size(-1), v.size(-1)
    if d_k != d_v or d_k not in _SUPPORTED_HEAD_DIMS:
        return None
    if q.size(-2) == 0 or k.size(-2) == 0:
        return None
    sc = formats.scores
    if sc is not None and sc.carrier is not None and sc.carrier != torch.float32:
        return None
    sm = formats.softmax
    if sm is not None:
        if sm.carrier is not None and sm.carrier != torch.float32:
            return None
        if sm.acc is not None or sm.bwd_acc is not None:
            return None
    qk, pv = formats.qk, formats.pv
    if qk is not None:
        if qk.output_quant is not None:
            return None
        if not (
            _is_carrier_mac(qk.fwd_mac, allow_tc=True)
            and _is_carrier_mac(qk.igrad_mac, allow_tc=True)
            and _is_carrier_mac(qk.wgrad_mac, allow_tc=True)
        ):
            return None
    if pv is not None:
        if pv.rotation is not None:
            return None
        if not (
            _is_carrier_mac(pv.fwd_mac, allow_tc=True)
            and _is_carrier_mac(pv.igrad_mac, allow_tc=True)
            and _is_carrier_mac(pv.wgrad_mac, allow_tc=True)
        ):
            return None
    return _encode_all_slots(formats, q.device)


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


def _sq_kwargs(prefix: str, sq_ints: list[int], sq_floats: list[float], idx: int) -> dict[str, Any]:
    i0 = idx * 2
    return {
        f"{prefix}_SQM": sq_ints[i0 + 0],
        f"{prefix}_SQP2": sq_ints[i0 + 1],
        f"{prefix}_SQT": sq_floats[i0 + 0],
        f"{prefix}_SQE": sq_floats[i0 + 1],
    }


# ---------------------------------------------------------------------------
# Inline tile ScaledQuant & FP8 TC dot helpers
# ---------------------------------------------------------------------------


@triton.jit
def _max_or_nan(a, b):
    """The larger of ``a`` and ``b``, or NaN when either is NaN: ``torch.amax``'s
    rule, which ``tl.max`` (NaN-ignoring) does not follow."""
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _compute_tile_scale(amax, TARGET_EFF: tl.constexpr, EPS: tl.constexpr, POW2: tl.constexpr):
    """Exact mirror of ``ScaledQuant._scale`` in FP32 inside SRAM."""
    a_clamped = tl.maximum(amax, EPS)
    s = tl.div_rn(TARGET_EFF, a_clamped)
    if POW2 != 0:
        p = libdevice.exp2(tl.floor(libdevice.log2(s)))
        p = tl.where(p > s, p * 0.5, p)
        s = tl.where(p * 2.0 <= s, p * 2.0, p)
    ok = (amax > 0.0) & (amax < float("inf")) & (s > 0.0) & (s < float("inf"))
    return tl.where(ok, s, 1.0)


@triton.jit
def _apply_operand_slot(
    x,
    KIND: tl.constexpr,
    SIGNED: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    I2: tl.constexpr,
    I3: tl.constexpr,
    I4: tl.constexpr,
    F0: tl.constexpr,
    F1: tl.constexpr,
    F2: tl.constexpr,
    F3: tl.constexpr,
    F4: tl.constexpr,
    SQM: tl.constexpr,
    SQP2: tl.constexpr,
    SQT: tl.constexpr,
    SQE: tl.constexpr,
):
    """Apply ``Quant`` or inline SRAM ``ScaledQuant`` (tile or row) to a 2D tile."""
    if SQM == _TL_SQ_NONE:
        return apply_rne_slot(x, KIND, SIGNED, I0, I1, I2, I3, I4, F0, F1, F2, F3, F4)
    if SQM == _TL_SQ_TILE:
        amax = tl.reduce(tl.reduce(tl.abs(x), 1, _max_or_nan), 0, _max_or_nan)
        s = _compute_tile_scale(amax, SQT, SQE, SQP2)
        q = apply_rne_slot(x * s, KIND, SIGNED, I0, I1, I2, I3, I4, F0, F1, F2, F3, F4)
        return tl.div_rn(q, s)
    # _SQ_ROW along axis 1
    amax = tl.reduce(tl.abs(x), 1, _max_or_nan)
    s = _compute_tile_scale(amax, SQT, SQE, SQP2)[:, None]
    q = apply_rne_slot(x * s, KIND, SIGNED, I0, I1, I2, I3, I4, F0, F1, F2, F3, F4)
    return tl.div_rn(q, s)


@triton.jit
def _prep_fp8_operand(
    x,
    FMT_CODE: tl.constexpr,
    SQM: tl.constexpr,
    SQP2: tl.constexpr,
    SQT: tl.constexpr,
    SQE: tl.constexpr,
):
    """Prepare FP8 Tensor Core operand + scalar scale factor (1.0 when unscaled)."""
    if SQM == _TL_SQ_TILE:
        amax = tl.reduce(tl.reduce(tl.abs(x), 1, _max_or_nan), 0, _max_or_nan)
        s = _compute_tile_scale(amax, SQT, SQE, SQP2)
        return _cast_to_fp8(x * s, FMT_CODE), s
    return _cast_to_fp8(x, FMT_CODE), 1.0


@triton.jit
def _apply_mask_tile(
    s,
    Mask,
    pid_bh,
    stride_mbh,
    stride_mm,
    stride_mn,
    rm,
    rn,
    q_mask,
    k_mask,
    IS_CAUSAL: tl.constexpr,
    MASK_MODE: tl.constexpr,
):
    if MASK_MODE == _TL_MASK_BOOL:
        m_valid = q_mask[:, None] & k_mask[None, :]
        m_tile = tl.load(
            Mask + pid_bh * stride_mbh + rm[:, None] * stride_mm + rn[None, :] * stride_mn,
            mask=m_valid,
            other=False,
        )
        return tl.where(m_valid & m_tile, s, float("-inf"))
    if MASK_MODE == _TL_MASK_FLOAT:
        m_valid = q_mask[:, None] & k_mask[None, :]
        m_tile = tl.load(
            Mask + pid_bh * stride_mbh + rm[:, None] * stride_mm + rn[None, :] * stride_mn,
            mask=m_valid,
            other=float("-inf"),
        ).to(tl.float32)
        return tl.where(m_valid, s + m_tile, float("-inf"))
    if IS_CAUSAL:
        valid = (rm[:, None] >= rn[None, :]) & q_mask[:, None] & k_mask[None, :]
    else:
        valid = q_mask[:, None] & k_mask[None, :]
    return tl.where(valid, s, float("-inf"))


# ---------------------------------------------------------------------------
# Forward kernel (FA2/FA3 Algorithm 1)
# ---------------------------------------------------------------------------


@triton.jit
def _flash_attn_fwd_kernel(
    Q,
    K,
    V,
    Mask,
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
    stride_mbh,
    stride_mm,
    stride_mn,
    stride_obh,
    stride_om,
    stride_od,
    stride_lbh,
    stride_lm,
    L,
    S,
    scale,
    IS_CAUSAL: tl.constexpr,
    MASK_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QK_TC_A: tl.constexpr,
    QK_TC_B: tl.constexpr,
    PV_TC_A: tl.constexpr,
    PV_TC_B: tl.constexpr,
    # Operand slots: Q, K, P, V, O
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
    Q_SQM: tl.constexpr,
    Q_SQP2: tl.constexpr,
    Q_SQT: tl.constexpr,
    Q_SQE: tl.constexpr,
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
    K_SQM: tl.constexpr,
    K_SQP2: tl.constexpr,
    K_SQT: tl.constexpr,
    K_SQE: tl.constexpr,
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
    P_SQM: tl.constexpr,
    P_SQP2: tl.constexpr,
    P_SQT: tl.constexpr,
    P_SQE: tl.constexpr,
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
    V_SQM: tl.constexpr,
    V_SQP2: tl.constexpr,
    V_SQT: tl.constexpr,
    V_SQE: tl.constexpr,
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
    # Pointwise slots: scores.quant, sm.sub, sm.exp, sm.div, fl.rescale, fl.combine, fl.lse
    SC_KIND: tl.constexpr,
    SC_SIGNED: tl.constexpr,
    SC_I0: tl.constexpr,
    SC_I1: tl.constexpr,
    SC_I2: tl.constexpr,
    SC_I3: tl.constexpr,
    SC_I4: tl.constexpr,
    SC_F0: tl.constexpr,
    SC_F1: tl.constexpr,
    SC_F2: tl.constexpr,
    SC_F3: tl.constexpr,
    SC_F4: tl.constexpr,
    SUB_KIND: tl.constexpr,
    SUB_SIGNED: tl.constexpr,
    SUB_I0: tl.constexpr,
    SUB_I1: tl.constexpr,
    SUB_I2: tl.constexpr,
    SUB_I3: tl.constexpr,
    SUB_I4: tl.constexpr,
    SUB_F0: tl.constexpr,
    SUB_F1: tl.constexpr,
    SUB_F2: tl.constexpr,
    SUB_F3: tl.constexpr,
    SUB_F4: tl.constexpr,
    EXP_KIND: tl.constexpr,
    EXP_SIGNED: tl.constexpr,
    EXP_I0: tl.constexpr,
    EXP_I1: tl.constexpr,
    EXP_I2: tl.constexpr,
    EXP_I3: tl.constexpr,
    EXP_I4: tl.constexpr,
    EXP_F0: tl.constexpr,
    EXP_F1: tl.constexpr,
    EXP_F2: tl.constexpr,
    EXP_F3: tl.constexpr,
    EXP_F4: tl.constexpr,
    DIV_KIND: tl.constexpr,
    DIV_SIGNED: tl.constexpr,
    DIV_I0: tl.constexpr,
    DIV_I1: tl.constexpr,
    DIV_I2: tl.constexpr,
    DIV_I3: tl.constexpr,
    DIV_I4: tl.constexpr,
    DIV_F0: tl.constexpr,
    DIV_F1: tl.constexpr,
    DIV_F2: tl.constexpr,
    DIV_F3: tl.constexpr,
    DIV_F4: tl.constexpr,
    RSC_KIND: tl.constexpr,
    RSC_SIGNED: tl.constexpr,
    RSC_I0: tl.constexpr,
    RSC_I1: tl.constexpr,
    RSC_I2: tl.constexpr,
    RSC_I3: tl.constexpr,
    RSC_I4: tl.constexpr,
    RSC_F0: tl.constexpr,
    RSC_F1: tl.constexpr,
    RSC_F2: tl.constexpr,
    RSC_F3: tl.constexpr,
    RSC_F4: tl.constexpr,
    CMB_KIND: tl.constexpr,
    CMB_SIGNED: tl.constexpr,
    CMB_I0: tl.constexpr,
    CMB_I1: tl.constexpr,
    CMB_I2: tl.constexpr,
    CMB_I3: tl.constexpr,
    CMB_I4: tl.constexpr,
    CMB_F0: tl.constexpr,
    CMB_F1: tl.constexpr,
    CMB_F2: tl.constexpr,
    CMB_F3: tl.constexpr,
    CMB_F4: tl.constexpr,
    LSE_KIND: tl.constexpr,
    LSE_SIGNED: tl.constexpr,
    LSE_I0: tl.constexpr,
    LSE_I1: tl.constexpr,
    LSE_I2: tl.constexpr,
    LSE_I3: tl.constexpr,
    LSE_I4: tl.constexpr,
    LSE_F0: tl.constexpr,
    LSE_F1: tl.constexpr,
    LSE_F2: tl.constexpr,
    LSE_F3: tl.constexpr,
    LSE_F4: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, HEAD_DIM)
    rn_base = tl.arange(0, BLOCK_N)
    q_mask = rm < L

    q_ptrs = Q + pid_bh * stride_qbh + rm[:, None] * stride_qm + rd[None, :] * stride_qd
    q_raw = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
    if QK_TC_A >= 0:
        q_fp8, sq_q = _prep_fp8_operand(q_raw, QK_TC_A, Q_SQM, Q_SQP2, Q_SQT, Q_SQE)
    else:
        q = _apply_operand_slot(
            q_raw,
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
            Q_SQM,
            Q_SQP2,
            Q_SQT,
            Q_SQE,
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
        k_t_raw = tl.load(
            k_base + rn[None, :] * stride_kn + rd[:, None] * stride_kd,
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if QK_TC_A >= 0:
            k_fp8, sq_k = _prep_fp8_operand(k_t_raw, QK_TC_B, K_SQM, K_SQP2, K_SQT, K_SQE)
            s_raw = tl.div_rn(tl.dot(q_fp8, k_fp8), sq_q * sq_k)
        else:
            k_t = _apply_operand_slot(
                k_t_raw,
                K_KIND,
                K_SIGNED,
                K_I0,
                K_I1,
                K_I2,
                K_I3,
                K_I4,
                K_F0,
                K_F1,
                K_F2,
                K_F3,
                K_F4,
                K_SQM,
                K_SQP2,
                K_SQT,
                K_SQE,
            )
            s_raw = tl.dot(q, k_t, input_precision="ieee")

        s = apply_rne_slot(
            s_raw * scale,
            SC_KIND,
            SC_SIGNED,
            SC_I0,
            SC_I1,
            SC_I2,
            SC_I3,
            SC_I4,
            SC_F0,
            SC_F1,
            SC_F2,
            SC_F3,
            SC_F4,
        )
        s = _apply_mask_tile(
            s,
            Mask,
            pid_bh,
            stride_mbh,
            stride_mm,
            stride_mn,
            rm,
            rn,
            q_mask,
            k_mask,
            IS_CAUSAL,
            MASK_MODE,
        )

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        s_sub = apply_rne_slot(
            s - safe[:, None],
            SUB_KIND,
            SUB_SIGNED,
            SUB_I0,
            SUB_I1,
            SUB_I2,
            SUB_I3,
            SUB_I4,
            SUB_F0,
            SUB_F1,
            SUB_F2,
            SUB_F3,
            SUB_F4,
        )
        p = apply_rne_slot(
            libdevice.exp(s_sub),
            EXP_KIND,
            EXP_SIGNED,
            EXP_I0,
            EXP_I1,
            EXP_I2,
            EXP_I3,
            EXP_I4,
            EXP_F0,
            EXP_F1,
            EXP_F2,
            EXP_F3,
            EXP_F4,
        )
        alpha = apply_rne_slot(
            libdevice.exp(m_i - safe),
            RSC_KIND,
            RSC_SIGNED,
            RSC_I0,
            RSC_I1,
            RSC_I2,
            RSC_I3,
            RSC_I4,
            RSC_F0,
            RSC_F1,
            RSC_F2,
            RSC_F3,
            RSC_F4,
        )
        l_i = apply_rne_slot(
            l_i * alpha + tl.sum(p, axis=1),
            CMB_KIND,
            CMB_SIGNED,
            CMB_I0,
            CMB_I1,
            CMB_I2,
            CMB_I3,
            CMB_I4,
            CMB_F0,
            CMB_F1,
            CMB_F2,
            CMB_F3,
            CMB_F4,
        )

        v_raw = tl.load(
            v_base + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        if PV_TC_A >= 0:
            p_fp8, sq_p = _prep_fp8_operand(p, PV_TC_A, P_SQM, P_SQP2, P_SQT, P_SQE)
            v_fp8, sq_v = _prep_fp8_operand(v_raw, PV_TC_B, V_SQM, V_SQP2, V_SQT, V_SQE)
            pv_tile = tl.div_rn(tl.dot(p_fp8, v_fp8), sq_p * sq_v)
            acc = apply_rne_slot(
                acc * alpha[:, None] + pv_tile,
                CMB_KIND,
                CMB_SIGNED,
                CMB_I0,
                CMB_I1,
                CMB_I2,
                CMB_I3,
                CMB_I4,
                CMB_F0,
                CMB_F1,
                CMB_F2,
                CMB_F3,
                CMB_F4,
            )
        else:
            p_q = _apply_operand_slot(
                p,
                P_KIND,
                P_SIGNED,
                P_I0,
                P_I1,
                P_I2,
                P_I3,
                P_I4,
                P_F0,
                P_F1,
                P_F2,
                P_F3,
                P_F4,
                P_SQM,
                P_SQP2,
                P_SQT,
                P_SQE,
            )
            v = _apply_operand_slot(
                v_raw,
                V_KIND,
                V_SIGNED,
                V_I0,
                V_I1,
                V_I2,
                V_I3,
                V_I4,
                V_F0,
                V_F1,
                V_F2,
                V_F3,
                V_F4,
                V_SQM,
                V_SQP2,
                V_SQT,
                V_SQE,
            )
            if CMB_KIND == 0:
                acc = acc * alpha[:, None]
                acc = tl.dot(p_q, v, acc=acc, input_precision="ieee")
            else:
                pv_tile = tl.dot(p_q, v, input_precision="ieee")
                acc = apply_rne_slot(
                    acc * alpha[:, None] + pv_tile,
                    CMB_KIND,
                    CMB_SIGNED,
                    CMB_I0,
                    CMB_I1,
                    CMB_I2,
                    CMB_I3,
                    CMB_I4,
                    CMB_F0,
                    CMB_F1,
                    CMB_F2,
                    CMB_F3,
                    CMB_F4,
                )
        m_i = m_new

    dead = l_i == 0.0
    o = tl.div_rn(acc, tl.where(dead, 1.0, l_i)[:, None])
    o = apply_rne_slot(
        o,
        DIV_KIND,
        DIV_SIGNED,
        DIV_I0,
        DIV_I1,
        DIV_I2,
        DIV_I3,
        DIV_I4,
        DIV_F0,
        DIV_F1,
        DIV_F2,
        DIV_F3,
        DIV_F4,
    )
    o = apply_rne_slot(
        o,
        O_KIND,
        O_SIGNED,
        O_I0,
        O_I1,
        O_I2,
        O_I3,
        O_I4,
        O_F0,
        O_F1,
        O_F2,
        O_F3,
        O_F4,
    )
    safe_m = tl.where(m_i == float("-inf"), 0.0, m_i)
    lse_val = apply_rne_slot(
        safe_m + libdevice.log(tl.where(dead, 1.0, l_i)),
        LSE_KIND,
        LSE_SIGNED,
        LSE_I0,
        LSE_I1,
        LSE_I2,
        LSE_I3,
        LSE_I4,
        LSE_F0,
        LSE_F1,
        LSE_F2,
        LSE_F3,
        LSE_F4,
    )
    lse = tl.where(dead, float("-inf"), lse_val)

    o_ptrs = Out + pid_bh * stride_obh + rm[:, None] * stride_om + rd[None, :] * stride_od
    tl.store(o_ptrs, o.to(Out.dtype.element_ty), mask=q_mask[:, None])
    lse_ptrs = Lse + pid_bh * stride_lbh + rm * stride_lm
    tl.store(lse_ptrs, lse, mask=q_mask)


# ---------------------------------------------------------------------------
# Backward kernels (FA2/FA3 Algorithm 2, atomic-free split dK/dV + dQ)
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
    BMUL_KIND: tl.constexpr,
    BMUL_SIGNED: tl.constexpr,
    BMUL_I0: tl.constexpr,
    BMUL_I1: tl.constexpr,
    BMUL_I2: tl.constexpr,
    BMUL_I3: tl.constexpr,
    BMUL_I4: tl.constexpr,
    BMUL_F0: tl.constexpr,
    BMUL_F1: tl.constexpr,
    BMUL_F2: tl.constexpr,
    BMUL_F3: tl.constexpr,
    BMUL_F4: tl.constexpr,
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
    prod = apply_rne_slot(
        o * do,
        BMUL_KIND,
        BMUL_SIGNED,
        BMUL_I0,
        BMUL_I1,
        BMUL_I2,
        BMUL_I3,
        BMUL_I4,
        BMUL_F0,
        BMUL_F1,
        BMUL_F2,
        BMUL_F3,
        BMUL_F4,
    )
    delta = tl.sum(prod, axis=1)
    tl.store(Delta + pid_bh * stride_dbh + rm * stride_dm, delta, mask=mask)


@triton.jit
def _flash_attn_bwd_dkdv_kernel(
    Q,
    K,
    V,
    Mask,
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
    stride_mbh,
    stride_mm,
    stride_mn,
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
    MASK_MODE: tl.constexpr,
    NEED_K: tl.constexpr,
    NEED_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QK_TC_A: tl.constexpr,
    QK_TC_B: tl.constexpr,
    PVIG_TC_A: tl.constexpr,
    PVIG_TC_B: tl.constexpr,
    PVWG_TC_A: tl.constexpr,
    PVWG_TC_B: tl.constexpr,
    QKWG_TC_A: tl.constexpr,
    QKWG_TC_B: tl.constexpr,
    # Operand slots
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
    Q_SQM: tl.constexpr,
    Q_SQP2: tl.constexpr,
    Q_SQT: tl.constexpr,
    Q_SQE: tl.constexpr,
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
    K_SQM: tl.constexpr,
    K_SQP2: tl.constexpr,
    K_SQT: tl.constexpr,
    K_SQE: tl.constexpr,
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
    P_SQM: tl.constexpr,
    P_SQP2: tl.constexpr,
    P_SQT: tl.constexpr,
    P_SQE: tl.constexpr,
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
    V_SQM: tl.constexpr,
    V_SQP2: tl.constexpr,
    V_SQT: tl.constexpr,
    V_SQE: tl.constexpr,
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
    DOP_SQM: tl.constexpr,
    DOP_SQP2: tl.constexpr,
    DOP_SQT: tl.constexpr,
    DOP_SQE: tl.constexpr,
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
    DOV_SQM: tl.constexpr,
    DOV_SQP2: tl.constexpr,
    DOV_SQT: tl.constexpr,
    DOV_SQE: tl.constexpr,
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
    DSK_SQM: tl.constexpr,
    DSK_SQP2: tl.constexpr,
    DSK_SQT: tl.constexpr,
    DSK_SQE: tl.constexpr,
    # Pointwise slots: scores.quant, scores.grad_quant, sm.bwd_sub, sm.bwd_out, fl.combine
    SC_KIND: tl.constexpr,
    SC_SIGNED: tl.constexpr,
    SC_I0: tl.constexpr,
    SC_I1: tl.constexpr,
    SC_I2: tl.constexpr,
    SC_I3: tl.constexpr,
    SC_I4: tl.constexpr,
    SC_F0: tl.constexpr,
    SC_F1: tl.constexpr,
    SC_F2: tl.constexpr,
    SC_F3: tl.constexpr,
    SC_F4: tl.constexpr,
    SCG_KIND: tl.constexpr,
    SCG_SIGNED: tl.constexpr,
    SCG_I0: tl.constexpr,
    SCG_I1: tl.constexpr,
    SCG_I2: tl.constexpr,
    SCG_I3: tl.constexpr,
    SCG_I4: tl.constexpr,
    SCG_F0: tl.constexpr,
    SCG_F1: tl.constexpr,
    SCG_F2: tl.constexpr,
    SCG_F3: tl.constexpr,
    SCG_F4: tl.constexpr,
    BSUB_KIND: tl.constexpr,
    BSUB_SIGNED: tl.constexpr,
    BSUB_I0: tl.constexpr,
    BSUB_I1: tl.constexpr,
    BSUB_I2: tl.constexpr,
    BSUB_I3: tl.constexpr,
    BSUB_I4: tl.constexpr,
    BSUB_F0: tl.constexpr,
    BSUB_F1: tl.constexpr,
    BSUB_F2: tl.constexpr,
    BSUB_F3: tl.constexpr,
    BSUB_F4: tl.constexpr,
    BOUT_KIND: tl.constexpr,
    BOUT_SIGNED: tl.constexpr,
    BOUT_I0: tl.constexpr,
    BOUT_I1: tl.constexpr,
    BOUT_I2: tl.constexpr,
    BOUT_I3: tl.constexpr,
    BOUT_I4: tl.constexpr,
    BOUT_F0: tl.constexpr,
    BOUT_F1: tl.constexpr,
    BOUT_F2: tl.constexpr,
    BOUT_F3: tl.constexpr,
    BOUT_F4: tl.constexpr,
    CMB_KIND: tl.constexpr,
    CMB_SIGNED: tl.constexpr,
    CMB_I0: tl.constexpr,
    CMB_I1: tl.constexpr,
    CMB_I2: tl.constexpr,
    CMB_I3: tl.constexpr,
    CMB_I4: tl.constexpr,
    CMB_F0: tl.constexpr,
    CMB_F1: tl.constexpr,
    CMB_F2: tl.constexpr,
    CMB_F3: tl.constexpr,
    CMB_F4: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rd = tl.arange(0, HEAD_DIM)
    rm_base = tl.arange(0, BLOCK_M)
    k_mask = rn < S

    k_raw = tl.load(
        K + pid_bh * stride_kbh + rn[:, None] * stride_kn + rd[None, :] * stride_kd,
        mask=k_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if QK_TC_A >= 0:
        k_t_fp8, sq_k = _prep_fp8_operand(tl.trans(k_raw), QK_TC_B, K_SQM, K_SQP2, K_SQT, K_SQE)
    else:
        k = _apply_operand_slot(
            k_raw,
            K_KIND,
            K_SIGNED,
            K_I0,
            K_I1,
            K_I2,
            K_I3,
            K_I4,
            K_F0,
            K_F1,
            K_F2,
            K_F3,
            K_F4,
            K_SQM,
            K_SQP2,
            K_SQT,
            K_SQE,
        )

    if NEED_K:
        v_raw = tl.load(
            V + pid_bh * stride_vbh + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if PVIG_TC_A >= 0:
            v_t_fp8, sq_v = _prep_fp8_operand(
                tl.trans(v_raw), PVIG_TC_B, V_SQM, V_SQP2, V_SQT, V_SQE
            )
        else:
            v = _apply_operand_slot(
                v_raw,
                V_KIND,
                V_SIGNED,
                V_I0,
                V_I1,
                V_I2,
                V_I3,
                V_I4,
                V_F0,
                V_F1,
                V_F2,
                V_F3,
                V_F4,
                V_SQM,
                V_SQP2,
                V_SQT,
                V_SQE,
            )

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
        q_raw = tl.load(
            q_base + rm[:, None] * stride_qm + rd[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if QK_TC_A >= 0 or QKWG_TC_A >= 0:
            q_fp8, sq_q = _prep_fp8_operand(
                q_raw, QK_TC_A if QK_TC_A >= 0 else QKWG_TC_B, Q_SQM, Q_SQP2, Q_SQT, Q_SQE
            )
        if QK_TC_A < 0 or QKWG_TC_A < 0:
            q = _apply_operand_slot(
                q_raw,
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
                Q_SQM,
                Q_SQP2,
                Q_SQT,
                Q_SQE,
            )

        do = tl.load(
            do_base + rm[:, None] * stride_dom + rd[None, :] * stride_dod,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(lse_base + rm * stride_lm, mask=q_mask, other=float("-inf"))

        if QK_TC_A >= 0:
            s_raw = tl.div_rn(tl.dot(q_fp8, k_t_fp8), sq_q * sq_k)
        else:
            s_raw = tl.dot(q, tl.trans(k), input_precision="ieee")

        s = apply_rne_slot(
            s_raw * scale,
            SC_KIND,
            SC_SIGNED,
            SC_I0,
            SC_I1,
            SC_I2,
            SC_I3,
            SC_I4,
            SC_F0,
            SC_F1,
            SC_F2,
            SC_F3,
            SC_F4,
        )
        s = _apply_mask_tile(
            s,
            Mask,
            pid_bh,
            stride_mbh,
            stride_mm,
            stride_mn,
            rm,
            rn,
            q_mask,
            k_mask,
            IS_CAUSAL,
            MASK_MODE,
        )
        lse_safe = tl.where(lse == float("-inf"), 0.0, lse)
        p = libdevice.exp(s - lse_safe[:, None])

        if NEED_V:
            if PVWG_TC_A >= 0:
                p_fp8, sq_p = _prep_fp8_operand(p, PVWG_TC_A, P_SQM, P_SQP2, P_SQT, P_SQE)
                dov_fp8, sq_dov = _prep_fp8_operand(
                    do, PVWG_TC_B, DOV_SQM, DOV_SQP2, DOV_SQT, DOV_SQE
                )
                dv_ij = tl.div_rn(tl.dot(tl.trans(p_fp8), dov_fp8), sq_p * sq_dov)
                dv = apply_rne_slot(
                    dv + dv_ij,
                    CMB_KIND,
                    CMB_SIGNED,
                    CMB_I0,
                    CMB_I1,
                    CMB_I2,
                    CMB_I3,
                    CMB_I4,
                    CMB_F0,
                    CMB_F1,
                    CMB_F2,
                    CMB_F3,
                    CMB_F4,
                )
            else:
                p_q = _apply_operand_slot(
                    p,
                    P_KIND,
                    P_SIGNED,
                    P_I0,
                    P_I1,
                    P_I2,
                    P_I3,
                    P_I4,
                    P_F0,
                    P_F1,
                    P_F2,
                    P_F3,
                    P_F4,
                    P_SQM,
                    P_SQP2,
                    P_SQT,
                    P_SQE,
                )
                do_v = _apply_operand_slot(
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
                    DOV_SQM,
                    DOV_SQP2,
                    DOV_SQT,
                    DOV_SQE,
                )
                if CMB_KIND == 0:
                    dv = tl.dot(tl.trans(p_q), do_v, acc=dv, input_precision="ieee")
                else:
                    dv = apply_rne_slot(
                        dv + tl.dot(tl.trans(p_q), do_v, input_precision="ieee"),
                        CMB_KIND,
                        CMB_SIGNED,
                        CMB_I0,
                        CMB_I1,
                        CMB_I2,
                        CMB_I3,
                        CMB_I4,
                        CMB_F0,
                        CMB_F1,
                        CMB_F2,
                        CMB_F3,
                        CMB_F4,
                    )

        if NEED_K:
            delta = tl.load(d_base + rm * stride_dm, mask=q_mask, other=0.0)
            if PVIG_TC_A >= 0:
                dop_fp8, sq_dop = _prep_fp8_operand(
                    do, PVIG_TC_A, DOP_SQM, DOP_SQP2, DOP_SQT, DOP_SQE
                )
                dp = tl.div_rn(tl.dot(dop_fp8, v_t_fp8), sq_dop * sq_v)
            else:
                do_p = _apply_operand_slot(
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
                    DOP_SQM,
                    DOP_SQP2,
                    DOP_SQT,
                    DOP_SQE,
                )
                dp = tl.dot(do_p, tl.trans(v), input_precision="ieee")

            diff = apply_rne_slot(
                dp - delta[:, None],
                BSUB_KIND,
                BSUB_SIGNED,
                BSUB_I0,
                BSUB_I1,
                BSUB_I2,
                BSUB_I3,
                BSUB_I4,
                BSUB_F0,
                BSUB_F1,
                BSUB_F2,
                BSUB_F3,
                BSUB_F4,
            )
            ds = apply_rne_slot(
                p * diff,
                BOUT_KIND,
                BOUT_SIGNED,
                BOUT_I0,
                BOUT_I1,
                BOUT_I2,
                BOUT_I3,
                BOUT_I4,
                BOUT_F0,
                BOUT_F1,
                BOUT_F2,
                BOUT_F3,
                BOUT_F4,
            )
            ds = apply_rne_slot(
                ds * scale,
                SCG_KIND,
                SCG_SIGNED,
                SCG_I0,
                SCG_I1,
                SCG_I2,
                SCG_I3,
                SCG_I4,
                SCG_F0,
                SCG_F1,
                SCG_F2,
                SCG_F3,
                SCG_F4,
            )

            if QKWG_TC_A >= 0:
                dsk_fp8, sq_dsk = _prep_fp8_operand(
                    ds, QKWG_TC_A, DSK_SQM, DSK_SQP2, DSK_SQT, DSK_SQE
                )
                dk_ij = tl.div_rn(tl.dot(tl.trans(dsk_fp8), q_fp8), sq_dsk * sq_q)
                dk = apply_rne_slot(
                    dk + dk_ij,
                    CMB_KIND,
                    CMB_SIGNED,
                    CMB_I0,
                    CMB_I1,
                    CMB_I2,
                    CMB_I3,
                    CMB_I4,
                    CMB_F0,
                    CMB_F1,
                    CMB_F2,
                    CMB_F3,
                    CMB_F4,
                )
            else:
                ds_k = _apply_operand_slot(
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
                    DSK_SQM,
                    DSK_SQP2,
                    DSK_SQT,
                    DSK_SQE,
                )
                if CMB_KIND == 0:
                    dk = tl.dot(tl.trans(ds_k), q, acc=dk, input_precision="ieee")
                else:
                    dk = apply_rne_slot(
                        dk + tl.dot(tl.trans(ds_k), q, input_precision="ieee"),
                        CMB_KIND,
                        CMB_SIGNED,
                        CMB_I0,
                        CMB_I1,
                        CMB_I2,
                        CMB_I3,
                        CMB_I4,
                        CMB_F0,
                        CMB_F1,
                        CMB_F2,
                        CMB_F3,
                        CMB_F4,
                    )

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
    Mask,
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
    stride_mbh,
    stride_mm,
    stride_mn,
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
    MASK_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QK_TC_A: tl.constexpr,
    QK_TC_B: tl.constexpr,
    PVIG_TC_A: tl.constexpr,
    PVIG_TC_B: tl.constexpr,
    QKIG_TC_A: tl.constexpr,
    QKIG_TC_B: tl.constexpr,
    # Operand slots: Q, K, V, dO_p, dS_q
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
    Q_SQM: tl.constexpr,
    Q_SQP2: tl.constexpr,
    Q_SQT: tl.constexpr,
    Q_SQE: tl.constexpr,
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
    K_SQM: tl.constexpr,
    K_SQP2: tl.constexpr,
    K_SQT: tl.constexpr,
    K_SQE: tl.constexpr,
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
    V_SQM: tl.constexpr,
    V_SQP2: tl.constexpr,
    V_SQT: tl.constexpr,
    V_SQE: tl.constexpr,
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
    DOP_SQM: tl.constexpr,
    DOP_SQP2: tl.constexpr,
    DOP_SQT: tl.constexpr,
    DOP_SQE: tl.constexpr,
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
    DSQ_SQM: tl.constexpr,
    DSQ_SQP2: tl.constexpr,
    DSQ_SQT: tl.constexpr,
    DSQ_SQE: tl.constexpr,
    # Pointwise slots: scores.quant, scores.grad_quant, sm.bwd_sub, sm.bwd_out, fl.combine
    SC_KIND: tl.constexpr,
    SC_SIGNED: tl.constexpr,
    SC_I0: tl.constexpr,
    SC_I1: tl.constexpr,
    SC_I2: tl.constexpr,
    SC_I3: tl.constexpr,
    SC_I4: tl.constexpr,
    SC_F0: tl.constexpr,
    SC_F1: tl.constexpr,
    SC_F2: tl.constexpr,
    SC_F3: tl.constexpr,
    SC_F4: tl.constexpr,
    SCG_KIND: tl.constexpr,
    SCG_SIGNED: tl.constexpr,
    SCG_I0: tl.constexpr,
    SCG_I1: tl.constexpr,
    SCG_I2: tl.constexpr,
    SCG_I3: tl.constexpr,
    SCG_I4: tl.constexpr,
    SCG_F0: tl.constexpr,
    SCG_F1: tl.constexpr,
    SCG_F2: tl.constexpr,
    SCG_F3: tl.constexpr,
    SCG_F4: tl.constexpr,
    BSUB_KIND: tl.constexpr,
    BSUB_SIGNED: tl.constexpr,
    BSUB_I0: tl.constexpr,
    BSUB_I1: tl.constexpr,
    BSUB_I2: tl.constexpr,
    BSUB_I3: tl.constexpr,
    BSUB_I4: tl.constexpr,
    BSUB_F0: tl.constexpr,
    BSUB_F1: tl.constexpr,
    BSUB_F2: tl.constexpr,
    BSUB_F3: tl.constexpr,
    BSUB_F4: tl.constexpr,
    BOUT_KIND: tl.constexpr,
    BOUT_SIGNED: tl.constexpr,
    BOUT_I0: tl.constexpr,
    BOUT_I1: tl.constexpr,
    BOUT_I2: tl.constexpr,
    BOUT_I3: tl.constexpr,
    BOUT_I4: tl.constexpr,
    BOUT_F0: tl.constexpr,
    BOUT_F1: tl.constexpr,
    BOUT_F2: tl.constexpr,
    BOUT_F3: tl.constexpr,
    BOUT_F4: tl.constexpr,
    CMB_KIND: tl.constexpr,
    CMB_SIGNED: tl.constexpr,
    CMB_I0: tl.constexpr,
    CMB_I1: tl.constexpr,
    CMB_I2: tl.constexpr,
    CMB_I3: tl.constexpr,
    CMB_I4: tl.constexpr,
    CMB_F0: tl.constexpr,
    CMB_F1: tl.constexpr,
    CMB_F2: tl.constexpr,
    CMB_F3: tl.constexpr,
    CMB_F4: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, HEAD_DIM)
    rn_base = tl.arange(0, BLOCK_N)
    q_mask = rm < L

    q_raw = tl.load(
        Q + pid_bh * stride_qbh + rm[:, None] * stride_qm + rd[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if QK_TC_A >= 0:
        q_fp8, sq_q = _prep_fp8_operand(q_raw, QK_TC_A, Q_SQM, Q_SQP2, Q_SQT, Q_SQE)
    else:
        q = _apply_operand_slot(
            q_raw,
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
            Q_SQM,
            Q_SQP2,
            Q_SQT,
            Q_SQE,
        )

    do_raw = tl.load(
        dO + pid_bh * stride_dobh + rm[:, None] * stride_dom + rd[None, :] * stride_dod,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if PVIG_TC_A >= 0:
        dop_fp8, sq_dop = _prep_fp8_operand(do_raw, PVIG_TC_A, DOP_SQM, DOP_SQP2, DOP_SQT, DOP_SQE)
    else:
        do_p = _apply_operand_slot(
            do_raw,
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
            DOP_SQM,
            DOP_SQP2,
            DOP_SQT,
            DOP_SQE,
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
        k_raw = tl.load(
            k_base + rn[:, None] * stride_kn + rd[None, :] * stride_kd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if QK_TC_A >= 0 or QKIG_TC_A >= 0:
            k_fp8, sq_k = _prep_fp8_operand(
                k_raw, QK_TC_B if QK_TC_A >= 0 else QKIG_TC_B, K_SQM, K_SQP2, K_SQT, K_SQE
            )
        if QK_TC_A < 0 or QKIG_TC_A < 0:
            k = _apply_operand_slot(
                k_raw,
                K_KIND,
                K_SIGNED,
                K_I0,
                K_I1,
                K_I2,
                K_I3,
                K_I4,
                K_F0,
                K_F1,
                K_F2,
                K_F3,
                K_F4,
                K_SQM,
                K_SQP2,
                K_SQT,
                K_SQE,
            )

        v_raw = tl.load(
            v_base + rn[:, None] * stride_vn + rd[None, :] * stride_vd,
            mask=k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if PVIG_TC_A >= 0:
            v_fp8, sq_v = _prep_fp8_operand(v_raw, PVIG_TC_B, V_SQM, V_SQP2, V_SQT, V_SQE)
        else:
            v = _apply_operand_slot(
                v_raw,
                V_KIND,
                V_SIGNED,
                V_I0,
                V_I1,
                V_I2,
                V_I3,
                V_I4,
                V_F0,
                V_F1,
                V_F2,
                V_F3,
                V_F4,
                V_SQM,
                V_SQP2,
                V_SQT,
                V_SQE,
            )

        if QK_TC_A >= 0:
            s_raw = tl.div_rn(tl.dot(q_fp8, tl.trans(k_fp8)), sq_q * sq_k)
        else:
            s_raw = tl.dot(q, tl.trans(k), input_precision="ieee")

        s = apply_rne_slot(
            s_raw * scale,
            SC_KIND,
            SC_SIGNED,
            SC_I0,
            SC_I1,
            SC_I2,
            SC_I3,
            SC_I4,
            SC_F0,
            SC_F1,
            SC_F2,
            SC_F3,
            SC_F4,
        )
        s = _apply_mask_tile(
            s,
            Mask,
            pid_bh,
            stride_mbh,
            stride_mm,
            stride_mn,
            rm,
            rn,
            q_mask,
            k_mask,
            IS_CAUSAL,
            MASK_MODE,
        )
        p = libdevice.exp(s - lse_safe[:, None])

        if PVIG_TC_A >= 0:
            dp = tl.div_rn(tl.dot(dop_fp8, tl.trans(v_fp8)), sq_dop * sq_v)
        else:
            dp = tl.dot(do_p, tl.trans(v), input_precision="ieee")

        diff = apply_rne_slot(
            dp - delta[:, None],
            BSUB_KIND,
            BSUB_SIGNED,
            BSUB_I0,
            BSUB_I1,
            BSUB_I2,
            BSUB_I3,
            BSUB_I4,
            BSUB_F0,
            BSUB_F1,
            BSUB_F2,
            BSUB_F3,
            BSUB_F4,
        )
        ds = apply_rne_slot(
            p * diff,
            BOUT_KIND,
            BOUT_SIGNED,
            BOUT_I0,
            BOUT_I1,
            BOUT_I2,
            BOUT_I3,
            BOUT_I4,
            BOUT_F0,
            BOUT_F1,
            BOUT_F2,
            BOUT_F3,
            BOUT_F4,
        )
        ds = apply_rne_slot(
            ds * scale,
            SCG_KIND,
            SCG_SIGNED,
            SCG_I0,
            SCG_I1,
            SCG_I2,
            SCG_I3,
            SCG_I4,
            SCG_F0,
            SCG_F1,
            SCG_F2,
            SCG_F3,
            SCG_F4,
        )

        if QKIG_TC_A >= 0:
            dsq_fp8, sq_dsq = _prep_fp8_operand(ds, QKIG_TC_A, DSQ_SQM, DSQ_SQP2, DSQ_SQT, DSQ_SQE)
            dq_ij = tl.div_rn(tl.dot(dsq_fp8, k_fp8), sq_dsq * sq_k)
            dq = apply_rne_slot(
                dq + dq_ij,
                CMB_KIND,
                CMB_SIGNED,
                CMB_I0,
                CMB_I1,
                CMB_I2,
                CMB_I3,
                CMB_I4,
                CMB_F0,
                CMB_F1,
                CMB_F2,
                CMB_F3,
                CMB_F4,
            )
        else:
            ds_q = _apply_operand_slot(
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
                DSQ_SQM,
                DSQ_SQP2,
                DSQ_SQT,
                DSQ_SQE,
            )
            if CMB_KIND == 0:
                dq = tl.dot(ds_q, k, acc=dq, input_precision="ieee")
            else:
                dq = apply_rne_slot(
                    dq + tl.dot(ds_q, k, input_precision="ieee"),
                    CMB_KIND,
                    CMB_SIGNED,
                    CMB_I0,
                    CMB_I1,
                    CMB_I2,
                    CMB_I3,
                    CMB_I4,
                    CMB_F0,
                    CMB_F1,
                    CMB_F2,
                    CMB_F3,
                    CMB_F4,
                )

    tl.store(
        dQ + pid_bh * stride_dqbh + rm[:, None] * stride_dqm + rd[None, :] * stride_dqd,
        dq.to(dQ.dtype.element_ty),
        mask=q_mask[:, None],
    )


# ---------------------------------------------------------------------------
# torch.library.triton_op wrappers + autograd registration
# ---------------------------------------------------------------------------


def _mask_mode_and_strides(
    mask: torch.Tensor | None, fallback: torch.Tensor
) -> tuple[torch.Tensor, int, int, int, int]:
    if mask is None:
        return fallback, 0, 0, 0, _MASK_NONE
    mode = _MASK_BOOL if mask.dtype == torch.bool else _MASK_FLOAT
    return mask, mask.stride(0), mask.stride(1), mask.stride(2), mode


@triton_op("mptorch::triton_flash_attn_fwd", mutates_args={})
def _triton_flash_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
    is_causal: bool,
    block_q: int,
    block_kv: int,
    spec_ints: list[int],
    spec_floats: list[float],
    sq_ints: list[int],
    sq_floats: list[float],
    tc_ints: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    bh, L, D = q.shape
    S = k.size(1)
    out = torch.empty_like(q)
    lse = torch.empty((bh, L), dtype=torch.float32, device=q.device)
    bm = block_q
    num_stages = 2 if (block_kv <= 64 and bm <= 32) else 1
    grid = (triton.cdiv(L, bm), bh)
    m_buf, sm_bh, sm_m, sm_n, m_mode = _mask_mode_and_strides(mask, q)

    kwargs: dict[str, Any] = {}
    for name, idx in (("Q", 0), ("K", 1), ("P", 2), ("V", 3)):
        kwargs.update(_slot_kwargs(name, spec_ints, spec_floats, idx))
        kwargs.update(_sq_kwargs(name, sq_ints, sq_floats, idx))
    for name, idx in (
        ("O", 4),
        ("SC", 9),
        ("SUB", 11),
        ("EXP", 12),
        ("DIV", 13),
        ("RSC", 17),
        ("CMB", 18),
        ("LSE", 19),
    ):
        kwargs.update(_slot_kwargs(name, spec_ints, spec_floats, idx))

    wrap_triton(_flash_attn_fwd_kernel)[grid](
        q,
        k,
        v,
        m_buf,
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
        sm_bh,
        sm_m,
        sm_n,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        L,
        S,
        scale,
        IS_CAUSAL=is_causal,
        MASK_MODE=m_mode,
        BLOCK_M=bm,
        BLOCK_N=block_kv,
        HEAD_DIM=D,
        QK_TC_A=tc_ints[0],
        QK_TC_B=tc_ints[1],
        PV_TC_A=tc_ints[2],
        PV_TC_B=tc_ints[3],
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
    mask: torch.Tensor | None,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    is_causal: bool,
    block_q: int,
    block_kv: int,
    need_q: bool,
    need_k: bool,
    need_v: bool,
    spec_ints: list[int],
    spec_floats: list[float],
    sq_ints: list[int],
    sq_floats: list[float],
    tc_ints: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, L, D = q.shape
    S = k.size(1)
    do = grad_out.contiguous()
    dq = torch.empty_like(q) if need_q else q.new_empty((0,))
    dk = torch.empty_like(k) if need_k else k.new_empty((0,))
    dv = torch.empty_like(v) if need_v else v.new_empty((0,))
    any_tile_sq = any(sq_ints[i * 2] == _SQ_TILE for i in range(_NUM_OPERAND_SLOTS))
    bm = block_q if any_tile_sq else min(block_q, 32)
    bwd_bn = block_kv if any_tile_sq else min(block_kv, 32)
    num_stages = 2 if (bwd_bn <= 32 and bm <= 32) else 1
    m_buf, sm_bh, sm_m, sm_n, m_mode = _mask_mode_and_strides(mask, q)

    delta = torch.empty((bh, L), dtype=torch.float32, device=q.device)
    if need_q or need_k:
        kw_pre = _slot_kwargs("BMUL", spec_ints, spec_floats, 14)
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
            **kw_pre,
        )

    if need_k or need_v:
        dk_buf = dk if need_k else k
        dv_buf = dv if need_v else v
        kw_dkdv: dict[str, Any] = {}
        for name, idx in (
            ("Q", 0),
            ("K", 1),
            ("P", 2),
            ("V", 3),
            ("DOP", 5),
            ("DOV", 6),
            ("DSK", 8),
        ):
            kw_dkdv.update(_slot_kwargs(name, spec_ints, spec_floats, idx))
            kw_dkdv.update(_sq_kwargs(name, sq_ints, sq_floats, idx))
        for name, idx in (("SC", 9), ("SCG", 10), ("BSUB", 15), ("BOUT", 16), ("CMB", 18)):
            kw_dkdv.update(_slot_kwargs(name, spec_ints, spec_floats, idx))

        wrap_triton(_flash_attn_bwd_dkdv_kernel)[(triton.cdiv(S, bwd_bn), bh)](
            q,
            k,
            v,
            m_buf,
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
            sm_bh,
            sm_m,
            sm_n,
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
            MASK_MODE=m_mode,
            NEED_K=need_k,
            NEED_V=need_v,
            BLOCK_M=bm,
            BLOCK_N=bwd_bn,
            HEAD_DIM=D,
            QK_TC_A=tc_ints[0],
            QK_TC_B=tc_ints[1],
            PVIG_TC_A=tc_ints[4],
            PVIG_TC_B=tc_ints[5],
            PVWG_TC_A=tc_ints[6],
            PVWG_TC_B=tc_ints[7],
            QKWG_TC_A=tc_ints[10],
            QKWG_TC_B=tc_ints[11],
            num_warps=4,
            num_stages=num_stages,
            **kw_dkdv,
        )

    if need_q:
        kw_dq: dict[str, Any] = {}
        for name, idx in (("Q", 0), ("K", 1), ("V", 3), ("DOP", 5), ("DSQ", 7)):
            kw_dq.update(_slot_kwargs(name, spec_ints, spec_floats, idx))
            kw_dq.update(_sq_kwargs(name, sq_ints, sq_floats, idx))
        for name, idx in (("SC", 9), ("SCG", 10), ("BSUB", 15), ("BOUT", 16), ("CMB", 18)):
            kw_dq.update(_slot_kwargs(name, spec_ints, spec_floats, idx))

        wrap_triton(_flash_attn_bwd_dq_kernel)[(triton.cdiv(L, bm), bh)](
            q,
            k,
            v,
            m_buf,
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
            sm_bh,
            sm_m,
            sm_n,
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
            MASK_MODE=m_mode,
            BLOCK_M=bm,
            BLOCK_N=bwd_bn,
            HEAD_DIM=D,
            QK_TC_A=tc_ints[0],
            QK_TC_B=tc_ints[1],
            PVIG_TC_A=tc_ints[4],
            PVIG_TC_B=tc_ints[5],
            QKIG_TC_A=tc_ints[8],
            QKIG_TC_B=tc_ints[9],
            num_warps=4,
            num_stages=num_stages,
            **kw_dq,
        )
    return dq, dk, dv


def _setup_flash_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]
) -> None:
    (
        q,
        k,
        v,
        mask,
        scale,
        is_causal,
        block_q,
        block_kv,
        spec_ints,
        spec_floats,
        sq_ints,
        sq_floats,
        tc_ints,
    ) = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, mask, out, lse)
    ctx.scale = scale
    ctx.is_causal = is_causal
    ctx.block_q = block_q
    ctx.block_kv = block_kv
    ctx.spec_ints = spec_ints
    ctx.spec_floats = spec_floats
    ctx.sq_ints = sq_ints
    ctx.sq_floats = sq_floats
    ctx.tc_ints = tc_ints


def _flash_backward(
    ctx: Any, grad_out: torch.Tensor, _grad_lse: torch.Tensor
) -> tuple[torch.Tensor | None, ...]:
    q, k, v, mask, out, lse = ctx.saved_tensors
    need_q, need_k, need_v = ctx.needs_input_grad[:3]
    dq, dk, dv = _triton_flash_attn_bwd(
        q,
        k,
        v,
        mask,
        out,
        lse,
        grad_out,
        ctx.scale,
        ctx.is_causal,
        ctx.block_q,
        ctx.block_kv,
        need_q,
        need_k,
        need_v,
        ctx.spec_ints,
        ctx.spec_floats,
        ctx.sq_ints,
        ctx.sq_floats,
        ctx.tc_ints,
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
    mask: torch.Tensor | None,
    scale: float,
    is_causal: bool,
    block_q: int,
    block_kv: int,
    spec_ints: list[int],
    spec_floats: list[float],
    sq_ints: list[int],
    sq_floats: list[float],
    tc_ints: list[int],
) -> torch.Tensor:
    """Execute Triton FA2/3 on arbitrary ``(*batch, L, D)`` / ``(*batch, S, D)`` inputs."""
    batch = q.shape[:-2]
    L, D = q.shape[-2], q.shape[-1]
    S = k.shape[-2]
    q3 = q.contiguous().reshape(-1, L, D)
    k3 = k.contiguous().reshape(-1, S, D)
    v3 = v.contiguous().reshape(-1, S, D)
    if mask is None:
        m3 = None
    elif len(batch) == 0:
        m3 = mask.contiguous().unsqueeze(0)
    elif all(mask.stride(i) == 0 for i in range(len(batch))):
        # Zero-copy broadcast mask over all batch/head dims (stride_mbh == 0)
        m_base = mask[tuple(0 for _ in batch)].contiguous()
        m3 = m_base.unsqueeze(0).expand(q3.size(0), L, S)
    else:
        m3 = mask.contiguous().reshape(-1, L, S)

    out3, _lse = _triton_flash_attn_fwd(
        q3,
        k3,
        v3,
        m3,
        scale,
        is_causal,
        block_q,
        block_kv,
        spec_ints,
        spec_floats,
        sq_ints,
        sq_floats,
        tc_ints,
    )
    return out3.reshape(*batch, L, D)
