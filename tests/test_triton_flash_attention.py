"""Tests for the optional Triton FlashAttention-2 backend."""

from __future__ import annotations

import math

import pytest
import torch

from mptorch import E4M3, E5M2, OFP8_E4M3, OFP8_E5M2, BinaryK, FixedPoint, SuperFP
from mptorch.quant import (
    AttentionFormats,
    FlashFormats,
    FusedMac,
    GemmFormats,
    Hadamard,
    PointwiseFormats,
    Quant,
    ScaledQuant,
    SoftmaxFormats,
    qattention,
)
from mptorch.quant._triton import triton_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_available()),
    reason="CUDA + Triton required",
)


def _qkv(B=2, H=4, L=64, S=64, D=64, dtype=torch.float32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(B, H, L if i == 0 else S, D, generator=gen, dtype=dtype).cuda().requires_grad_()
        for i in range(3)
    ]


def _ref_flash(monkeypatch, q, k, v, af, **kwargs):
    """Run qattention with MPTORCH_TRITON=0 (shipped PyTorch/CUDA FlashAttention)."""
    with monkeypatch.context() as m:
        m.setenv("MPTORCH_TRITON", "0")
        q2 = q.detach().clone().requires_grad_(q.requires_grad)
        k2 = k.detach().clone().requires_grad_(k.requires_grad)
        v2 = v.detach().clone().requires_grad_(v.requires_grad)
        out = qattention(q2, k2, v2, af, **kwargs)
        return out, (q2, k2, v2)


@pytest.mark.parametrize(
    ("is_causal", "L", "S", "D", "block_kv", "fmt"),
    [
        # Full shape & causal sweep
        pytest.param(False, 64, 64, 64, 32, None, id="64x64_d64_none"),
        pytest.param(True, 64, 64, 64, 32, None, id="64x64_d64_causal_none"),
        pytest.param(False, 53, 71, 32, 32, E4M3, id="ragged_d32_e4m3"),
        pytest.param(True, 53, 71, 32, 32, E4M3, id="ragged_d32_causal_e4m3"),
        pytest.param(False, 96, 96, 64, 64, E4M3, id="96x96_bkv64_e4m3"),
        pytest.param(True, 96, 96, 64, 64, E5M2, id="96x96_bkv64_causal_e5m2"),
        pytest.param(False, 48, 48, 128, 32, None, id="48x48_d128_none"),
        pytest.param(True, 48, 48, 128, 32, E4M3, id="48x48_d128_causal_e4m3"),
        # Remaining format families (E5M2 non-causal, FixedPoint, SuperFP)
        pytest.param(False, 64, 64, 64, 32, E5M2, id="64x64_e5m2"),
        pytest.param(True, 64, 64, 64, 32, FixedPoint(8, 6), id="64x64_causal_fx8_6"),
        pytest.param(False, 64, 64, 64, 32, SuperFP(3, 4, 2, 7), id="64x64_sfp"),
    ],
)
def test_triton_flash_matches_reference_fwd_bwd(monkeypatch, is_causal, L, S, D, block_kv, fmt):
    """Triton FA2 forward & backward match shipped _FlashAttention across formats and shapes."""
    q, k, v = _qkv(B=2, H=2, L=L, S=S, D=D, seed=7)
    if fmt is None:
        af = AttentionFormats(flash=FlashFormats(block_q=32, block_kv=block_kv))
    else:
        qslot = Quant(fmt)
        mac = FusedMac(None)
        gf = GemmFormats(
            input_quant=qslot,
            weight_quant=qslot,
            fwd_mac=mac,
            igrad_mac=mac,
            wgrad_mac=mac,
            igrad_quant=qslot,
            wgrad_quant=qslot,
        )
        af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=block_kv))

    out_tri = qattention(q, k, v, af, is_causal=is_causal)
    g = torch.randn_like(out_tri)
    dq_tri, dk_tri, dv_tri = torch.autograd.grad(out_tri, (q, k, v), g)

    out_ref, (q2, k2, v2) = _ref_flash(monkeypatch, q, k, v, af, is_causal=is_causal)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q2, k2, v2), g)

    torch.testing.assert_close(out_tri, out_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dq_tri, dq_ref, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(dk_tri, dk_ref, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(dv_tri, dv_ref, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_flash_narrow_dtypes(monkeypatch, dtype):
    q, k, v = _qkv(B=2, H=2, L=64, S=64, D=64, dtype=dtype, seed=11)
    q8 = Quant(E4M3)
    gf = GemmFormats(input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None))
    af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=32))

    out_tri = qattention(q, k, v, af, is_causal=True)
    g = torch.randn_like(out_tri)
    grads_tri = torch.autograd.grad(out_tri, (q, k, v), g)

    out_ref, (q2, k2, v2) = _ref_flash(monkeypatch, q, k, v, af, is_causal=True)
    grads_ref = torch.autograd.grad(out_ref, (q2, k2, v2), g)

    assert out_tri.dtype == dtype
    torch.testing.assert_close(out_tri, out_ref, rtol=2e-3, atol=2e-3)
    for gt, gr in zip(grads_tri, grads_ref, strict=True):
        assert gt.dtype == dtype
        torch.testing.assert_close(gt, gr, rtol=5e-3, atol=5e-3)


def test_triton_flash_partial_grads_and_gqa_and_rotation(monkeypatch):
    """Partial requires_grad, GQA, output_quant, and Hadamard rotation on QK."""
    q8 = Quant(E4M3)
    gf_qk = GemmFormats(
        input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None), rotation=Hadamard(16)
    )
    gf_pv = GemmFormats(
        input_quant=q8,
        weight_quant=q8,
        output_quant=Quant(BinaryK(16, 11)),
        fwd_mac=FusedMac(None),
    )
    af = AttentionFormats(qk=gf_qk, pv=gf_pv, flash=FlashFormats(block_q=32, block_kv=32))

    gen = torch.Generator().manual_seed(3)
    q = torch.randn(2, 4, 64, 32, generator=gen).cuda().requires_grad_(True)
    k = torch.randn(2, 2, 64, 32, generator=gen).cuda().requires_grad_(False)
    v = torch.randn(2, 2, 64, 32, generator=gen).cuda().requires_grad_(True)

    out_tri = qattention(q, k, v, af, is_causal=True, enable_gqa=True)
    g = torch.randn_like(out_tri)
    dq_tri, dv_tri = torch.autograd.grad(out_tri, (q, v), g)

    out_ref, (q2, _k2, v2) = _ref_flash(monkeypatch, q, k, v, af, is_causal=True, enable_gqa=True)
    dq_ref, dv_ref = torch.autograd.grad(out_ref, (q2, v2), g)

    # Output is quantized to BinaryK(16, 11) (fp16), so a 1-FP32-ULP reduction
    # difference on a midpoint can move an element by 1 fp16 ULP (2^-12).
    torch.testing.assert_close(out_tri, out_ref, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(dq_tri, dq_ref, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(dv_tri, dv_ref, rtol=1e-3, atol=5e-4)


def test_triton_flash_opcheck():
    """torch.library.opcheck passes on mptorch::triton_flash_attn_fwd."""
    from mptorch.quant._triton.flash_attn import _triton_flash_attn_fwd, triton_flash_eligible

    q8 = Quant(E4M3)
    gf = GemmFormats(input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None))
    af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=32))
    q = torch.randn(2, 32, 32, device="cuda", requires_grad=True)
    k = torch.randn(2, 32, 32, device="cuda", requires_grad=True)
    v = torch.randn(2, 32, 32, device="cuda", requires_grad=True)
    encoded = triton_flash_eligible(af, q, k, v, None)
    assert encoded is not None
    spec_ints, spec_floats, sq_ints, sq_floats, tc_ints, block_q = encoded
    torch.library.opcheck(
        _triton_flash_attn_fwd,
        (
            q,
            k,
            v,
            None,
            1.0 / math.sqrt(32),
            True,
            block_q,
            32,
            spec_ints,
            spec_floats,
            sq_ints,
            sq_floats,
            tc_ints,
        ),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )


def test_triton_flash_compiles_fullgraph_and_long_seq():
    """torch.compile(fullgraph=True) traces Triton FA2 in O(1) graph size even at L=4096."""
    torch._dynamo.reset()
    q8 = Quant(E4M3)
    gf = GemmFormats(input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None))
    af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=32))

    def fn(q, k, v):
        return qattention(q, k, v, af, is_causal=True)

    compiled = torch.compile(fn, fullgraph=True)

    # Forward + backward parity on L=128
    q, k, v = _qkv(B=1, H=2, L=128, S=128, D=64, seed=19)
    out_e = fn(q, k, v)
    g = torch.randn_like(out_e)
    ge = torch.autograd.grad(out_e, (q, k, v), g)

    q2, k2, v2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    out_c = compiled(q2, k2, v2)
    gc = torch.autograd.grad(out_c, (q2, k2, v2), g)

    torch.testing.assert_close(out_c, out_e, rtol=1e-5, atol=1e-5)
    for a, b in zip(gc, ge, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    # Long sequence L=4096 executes cleanly with O(L) memory
    q_long = torch.randn(1, 4, 4096, 64, device="cuda")
    k_long = torch.randn(1, 4, 4096, 64, device="cuda")
    v_long = torch.randn(1, 4, 4096, 64, device="cuda")
    with torch.no_grad():
        out_long = compiled(q_long, k_long, v_long)
    assert out_long.shape == q_long.shape
    assert torch.isfinite(out_long).all()


def test_triton_disable_env_var(monkeypatch):
    """MPTORCH_TRITON=0 disables Triton dispatch cleanly."""
    from mptorch.quant._triton import triton_available

    monkeypatch.setenv("MPTORCH_TRITON", "0")
    assert not triton_available()


@pytest.mark.parametrize("mask_kind", ["bool_2d", "bool_4d", "float_2d", "float_4d"])
def test_triton_flash_attn_mask_fwd_bwd(mask_kind, monkeypatch):
    """Broadcastable bool and additive float attn_mask match reference FA2 (fwd + bwd)."""
    q, k, v = _qkv(B=2, H=3, L=67, S=71, D=64, seed=31)
    q_ref, k_ref, v_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    gen = torch.Generator().manual_seed(44)
    if mask_kind == "bool_2d":
        mask = (torch.rand(67, 71, generator=gen) > 0.3).cuda()
        mask[:, 0] = True
    elif mask_kind == "bool_4d":
        mask = (torch.rand(2, 1, 67, 71, generator=gen) > 0.3).cuda()
        mask[..., 0] = True
    elif mask_kind == "float_2d":
        mask = (torch.randn(67, 71, generator=gen) * 0.25).cuda()
    else:
        mask = (torch.randn(2, 3, 67, 71, generator=gen) * 0.25).cuda()

    q8 = Quant(OFP8_E4M3)
    gf = GemmFormats(input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None))
    af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=32))
    g = torch.randn(2, 3, 67, 64, device="cuda")

    monkeypatch.setenv("MPTORCH_TRITON", "1")
    out_tri = qattention(q, k, v, af, attn_mask=mask)
    dq_tri, dk_tri, dv_tri = torch.autograd.grad(out_tri, (q, k, v), g)

    monkeypatch.setenv("MPTORCH_TRITON", "0")
    out_ref = qattention(q_ref, k_ref, v_ref, af, attn_mask=mask)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)

    torch.testing.assert_close(out_tri, out_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dq_tri, dq_ref, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(dk_tri, dk_ref, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(dv_tri, dv_ref, rtol=1e-3, atol=5e-4)


@pytest.mark.parametrize("pow2", [False, True])
def test_triton_flash_fa3_tile_scaled_quant_fwd_bwd(pow2, monkeypatch):
    """Inline SRAM per-tile ScaledQuant matches reference FA2 tile scaling (fwd + bwd)."""
    # At B=1, H=1, each (b, h) tile has the exact same scope as reference _flash_forward.
    q, k, v = [t * 1e-3 for t in _qkv(B=1, H=1, L=64, S=64, D=64, seed=52)]
    q, k, v = [t.detach().requires_grad_(True) for t in (q, k, v)]
    q_ref, k_ref, v_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    sq8 = ScaledQuant(OFP8_E4M3, granularity="tensor", pow2=pow2)
    sqg = ScaledQuant(OFP8_E5M2, granularity="tensor", pow2=pow2)
    gf = GemmFormats(
        input_quant=sq8,
        weight_quant=sq8,
        igrad_quant=sqg,
        wgrad_quant=sqg,
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
    )
    af = AttentionFormats(qk=gf, pv=gf, flash=FlashFormats(block_q=32, block_kv=32))
    g = torch.randn_like(q) * 1e-3

    monkeypatch.setenv("MPTORCH_TRITON", "1")
    out_tri = qattention(q, k, v, af, is_causal=True)
    dq_tri, dk_tri, dv_tri = torch.autograd.grad(out_tri, (q, k, v), g)

    monkeypatch.setenv("MPTORCH_TRITON", "0")
    out_ref = qattention(q_ref, k_ref, v_ref, af, is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)

    torch.testing.assert_close(out_tri, out_ref, rtol=1e-3, atol=1e-6)
    torch.testing.assert_close(dq_tri, dq_ref, rtol=2e-3, atol=1e-6)
    torch.testing.assert_close(dk_tri, dk_ref, rtol=2e-3, atol=1e-6)
    torch.testing.assert_close(dv_tri, dv_ref, rtol=2e-3, atol=1e-6)

    # Multi-head (B=2, H=2) per-head-tile scaling stays accurate to unquantized FA2
    qm, km, vm = [t * 1e-3 for t in _qkv(B=2, H=2, L=64, S=64, D=64, seed=53)]
    monkeypatch.setenv("MPTORCH_TRITON", "1")
    out_m = qattention(qm, km, vm, af, is_causal=True)
    out_fp32 = torch.nn.functional.scaled_dot_product_attention(qm, km, vm, is_causal=True)
    torch.testing.assert_close(out_m, out_fp32, rtol=5e-2, atol=5e-5)


def test_triton_flash_softmax_scores_and_flash_slots_fwd_bwd(monkeypatch):
    """Inline SoftmaxFormats, ScoreFormats, and FlashFormats slots match reference FA2."""
    q, k, v = _qkv(B=2, H=2, L=64, S=64, D=64, seed=63)
    q_ref, k_ref, v_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    q12 = Quant(BinaryK(16, 11))
    q8 = Quant(OFP8_E4M3)
    gf = GemmFormats(input_quant=q8, weight_quant=q8, fwd_mac=FusedMac(None))
    af = AttentionFormats(
        qk=gf,
        pv=gf,
        scores=PointwiseFormats(quant=q12, grad_quant=q12),
        softmax=SoftmaxFormats(sub=q12, exp=q12, div=q12, bwd_mul=q12, bwd_sub=q12, bwd_out=q12),
        flash=FlashFormats(block_q=32, block_kv=32, rescale=q12, combine=q12, lse=q12),
    )
    g = torch.randn_like(q)

    monkeypatch.setenv("MPTORCH_TRITON", "1")
    out_tri = qattention(q, k, v, af, is_causal=True)
    dq_tri, dk_tri, dv_tri = torch.autograd.grad(out_tri, (q, k, v), g)

    monkeypatch.setenv("MPTORCH_TRITON", "0")
    out_ref = qattention(q_ref, k_ref, v_ref, af, is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)

    torch.testing.assert_close(out_tri, out_ref, rtol=2e-3, atol=5e-4)
    torch.testing.assert_close(dq_tri, dq_ref, rtol=5e-3, atol=1e-3)
    torch.testing.assert_close(dk_tri, dk_ref, rtol=5e-3, atol=1e-3)
    torch.testing.assert_close(dv_tri, dv_ref, rtol=5e-3, atol=1e-3)


@pytest.mark.parametrize("scaled", [False, True])
def test_triton_flash_fp8_tensorcore_fwd_bwd_and_compile(scaled):
    """Opt-in sm_89+ FP8 Tensor Core FlashAttention matches reference FA2."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 Tensor Core FlashAttention requires sm_89+")
    torch._dynamo.reset()
    scale_in = 1e-3 if scaled else 1.0
    q, k, v = [t * scale_in for t in _qkv(B=2, H=2, L=64, S=64, D=64, seed=74)]
    q, k, v = [t.detach().requires_grad_(True) for t in (q, k, v)]
    q_ref, k_ref, v_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]

    q_op = ScaledQuant(OFP8_E4M3, granularity="tensor") if scaled else Quant(OFP8_E4M3)
    g_op = ScaledQuant(OFP8_E5M2, granularity="tensor") if scaled else Quant(OFP8_E5M2)
    gf_tc = GemmFormats(
        input_quant=q_op,
        weight_quant=q_op,
        igrad_quant=g_op,
        wgrad_quant=g_op,
        fwd_mac=FusedMac(None, tensor_core=True),
        igrad_mac=FusedMac(None, tensor_core=True),
        wgrad_mac=FusedMac(None, tensor_core=True),
    )
    gf_ref = GemmFormats(
        input_quant=q_op,
        weight_quant=q_op,
        igrad_quant=g_op,
        wgrad_quant=g_op,
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
    )
    af_tc = AttentionFormats(qk=gf_tc, pv=gf_tc, flash=FlashFormats(block_q=32, block_kv=32))
    af_ref = AttentionFormats(qk=gf_ref, pv=gf_ref, flash=FlashFormats(block_q=32, block_kv=32))
    g = torch.randn_like(q) * scale_in

    compiled = torch.compile(
        lambda a, b, c: qattention(a, b, c, af_tc, is_causal=True), fullgraph=True
    )
    out_tc = compiled(q, k, v)
    dq_tc, dk_tc, dv_tc = torch.autograd.grad(out_tc, (q, k, v), g)

    out_ref = qattention(q_ref, k_ref, v_ref, af_ref, is_causal=True)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)

    # Hardware sm_89 FP8 Tensor Cores accumulate internally at reduced precision vs IEEE FP32
    torch.testing.assert_close(out_tc, out_ref, rtol=2e-2, atol=1e-2 * scale_in)
    torch.testing.assert_close(dq_tc, dq_ref, rtol=3e-2, atol=1e-2 * scale_in)
    torch.testing.assert_close(dk_tc, dk_ref, rtol=3e-2, atol=1e-2 * scale_in)
    torch.testing.assert_close(dv_tc, dv_ref, rtol=3e-2, atol=1e-2 * scale_in)


@pytest.mark.parametrize("granularity", ["tensor", "row"])
def test_triton_flash_scaled_quant_nan_propagates_to_scale(granularity, monkeypatch):
    """Inline ScaledQuant in Triton FlashAttention propagates NaN in amax, so a
    tile/row holding a NaN falls back to scale=1.0 like ScaledQuant._scale
    rather than rescaling finite elements (which NaN-ignoring tl.max does)."""
    torch.manual_seed(0)
    q = torch.randn(1, 1, 64, 64, device="cuda")
    k = torch.randn(1, 1, 64, 64, device="cuda")
    # Values > OFP8_E4M3.max_finite (448): scale=1 saturates them to 448,
    # whereas ignoring NaN in amax would scale them cleanly to ~1000.
    v = torch.full((1, 1, 64, 64), 1000.0, device="cuda")
    v[0, 0, 0, 0] = float("nan")

    sq = ScaledQuant(OFP8_E4M3, granularity=granularity)
    af = AttentionFormats(
        pv=GemmFormats(weight_quant=sq, fwd_mac=FusedMac(None)),
        flash=FlashFormats(block_q=64, block_kv=64),
    )

    monkeypatch.setenv("MPTORCH_TRITON", "1")
    out_tri = qattention(q, k, v, af)
    monkeypatch.setenv("MPTORCH_TRITON", "0")
    out_ref = qattention(q, k, v, af)

    assert torch.isnan(out_tri[0, 0, :, 0]).all()
    assert torch.isnan(out_ref[0, 0, :, 0]).all()
    torch.testing.assert_close(out_tri[0, 0, :, 1:], out_ref[0, 0, :, 1:], rtol=1e-3, atol=1e-2)
