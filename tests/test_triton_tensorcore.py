"""Tests for opt-in hardware FP8 and MXFP8 Tensor Core GEMMs (sm_89+)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from mptorch import (
    E8M0,
    MXFP4_E2M1,
    MXFP8_E4M3,
    MXFP8_E5M2,
    OFP8_E4M3,
    OFP8_E5M2,
    AccumulateAlgorithm,
    BinaryK,
    BlockFormat,
    SaturationMode,
)
from mptorch.quant import (
    BlockMac,
    FusedMac,
    GemmFormats,
    QLinear,
    QMatmul,
    Quant,
    ScaledQuant,
    block_pack,
    qmm,
)
from tests.markers import cuda_devices

triton = pytest.importorskip("triton")


def _requires_sm89(device: str) -> None:
    if torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("FP8 Tensor Core tests require sm_89+")


def test_validation_rejects_invalid_tensor_core_configs():
    bad_flag: Any = 1
    with pytest.raises(TypeError, match="tensor_core must be a bool"):
        FusedMac(None, tensor_core=bad_flag)
    with pytest.raises(ValueError, match="requires fma=None"):
        FusedMac(BinaryK(8, 4), tensor_core=True)
    with pytest.raises(ValueError, match="requires AccumulateAlgorithm.NAIVE"):
        FusedMac(None, accumulate_algorithm=AccumulateAlgorithm.KAHAN, tensor_core=True)
    with pytest.raises(ValueError, match="does not support float64 carrier"):
        FusedMac(None, carrier=torch.float64, tensor_core=True)

    with pytest.raises(TypeError, match="tensor_core must be a bool"):
        BlockMac(MXFP8_E4M3, tensor_core=bad_flag)
    with pytest.raises(ValueError, match="requires acc=None"):
        BlockMac(MXFP8_E4M3, acc=BinaryK(16, 11), tensor_core=True)
    with pytest.raises(ValueError, match="requires MXFP8_E4M3 or MXFP8_E5M2"):
        BlockMac(MXFP4_E2M1, tensor_core=True)
    with pytest.raises(ValueError, match="requires AccumulateAlgorithm.NAIVE"):
        BlockMac(
            MXFP8_E4M3,
            accumulate_algorithm=AccumulateAlgorithm.BLOCK,
            block_size=32,
            tensor_core=True,
        )


@pytest.mark.parametrize("device", cuda_devices)
def test_default_paths_never_silently_use_tensor_core(device, monkeypatch):
    """Default FusedMac(None) and BlockMac(MXFP8_E4M3) must NOT invoke TC kernels."""
    import mptorch.quant._triton.tensorcore_gemm as tc

    called = []
    monkeypatch.setattr(tc, "triton_fp8_tc_gemm_2d", lambda *a, **k: called.append("fp8"))
    monkeypatch.setattr(tc, "triton_mxfp8_tc_gemm_packed", lambda *a, **k: called.append("mxfp8"))

    gf = GemmFormats(
        fwd_mac=FusedMac(None), input_quant=Quant(OFP8_E4M3), weight_quant=Quant(OFP8_E4M3)
    )
    layer = QLinear(64, 64, device=device, formats=gf)
    x = torch.randn(16, 64, device=device)
    _ = layer(x)

    a = torch.randn(32, 64, device=device)
    b = torch.randn(64, 32, device=device)
    _ = qmm(a, b, BlockMac(MXFP8_E4M3))

    assert called == []


@pytest.mark.parametrize("device", cuda_devices)
def test_opcheck_tensorcore_ops(device):
    _requires_sm89(device)
    from mptorch.quant._triton.tensorcore_gemm import (
        FP8_E4M3_SAT,
        FP8_E5M2_NONSAT,
        _triton_fp8_tc_gemm_op,
        _triton_mxfp8_tc_gemm_op,
    )

    a = torch.randn(2, 33, 67, device=device, dtype=torch.float32) * 0.5
    b = torch.randn(2, 67, 29, device=device, dtype=torch.float32) * 0.5
    bias = torch.randn(29, device=device, dtype=torch.float32)
    torch.library.opcheck(
        _triton_fp8_tc_gemm_op, (a, b, bias, False, False, FP8_E4M3_SAT, FP8_E5M2_NONSAT)
    )

    pa = block_pack(torch.randn(33, 67, device=device), MXFP8_E4M3, axis=-1)
    pb = block_pack(torch.randn(67, 29, device=device), MXFP8_E5M2, axis=-2)
    torch.library.opcheck(
        _triton_mxfp8_tc_gemm_op,
        (
            pa.data.unsqueeze(0),
            pa.scales.unsqueeze(0),
            pb.data.unsqueeze(0),
            pb.scales.unsqueeze(0),
            67,
            False,
            True,
        ),
    )


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "fmt_a,fmt_b",
    [
        (OFP8_E4M3, OFP8_E4M3),
        (OFP8_E5M2, OFP8_E5M2),
        (OFP8_E4M3, OFP8_E5M2),
        (OFP8_E5M2, OFP8_E4M3),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fp8_tc_qlinear_fwd_bwd_accuracy(device, fmt_a, fmt_b, dtype):
    _requires_sm89(device)
    torch.manual_seed(101)
    gf_tc = GemmFormats(
        fwd_mac=FusedMac(None, tensor_core=True),
        igrad_mac=FusedMac(None, tensor_core=True),
        wgrad_mac=FusedMac(None, tensor_core=True),
        input_quant=Quant(fmt_a),
        weight_quant=Quant(fmt_b),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    gf_ref = GemmFormats(
        fwd_mac=FusedMac(None),
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        input_quant=Quant(fmt_a),
        weight_quant=Quant(fmt_b),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    l_tc = QLinear(137, 73, bias=True, device=device, dtype=dtype, formats=gf_tc)
    l_ref = QLinear(137, 73, bias=True, device=device, dtype=dtype, formats=gf_ref)
    l_ref.load_state_dict(l_tc.state_dict())

    x_tc = (torch.randn(2, 19, 137, device=device, dtype=dtype) * 0.2).requires_grad_(True)
    x_ref = x_tc.detach().clone().requires_grad_(True)
    go = torch.randn(2, 19, 73, device=device, dtype=dtype) * 0.2

    y_tc = l_tc(x_tc)
    y_tc.backward(go)
    y_ref = l_ref(x_ref)
    y_ref.backward(go)

    # Hardware FP8 MMA uses low-precision internal accumulator alignment vs sequential FP32 FMA
    atol = 1e-2 if dtype is torch.float32 else 5e-2
    rtol = 1e-2 if dtype is torch.float32 else 3e-2
    torch.testing.assert_close(y_tc, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_tc.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(l_tc.weight.grad, l_ref.weight.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("device", cuda_devices)
def test_fp8_tc_refuses_non_ocp_quantizer(device):
    _requires_sm89(device)
    gf = GemmFormats(
        fwd_mac=FusedMac(None, tensor_core=True),
        input_quant=Quant(BinaryK(8, 4, saturation=SaturationMode.SAT_FINITE)),
        weight_quant=Quant(OFP8_E4M3),
    )
    layer = QLinear(64, 64, device=device, formats=gf)
    with pytest.raises(ValueError, match="OFP8_E4M3 or OFP8_E5M2"):
        _ = layer(torch.randn(16, 64, device=device))

    with pytest.raises(ValueError, match="OFP8_E4M3 or OFP8_E5M2"):
        _ = qmm(
            torch.randn(16, 64, device=device),
            torch.randn(64, 16, device=device),
            FusedMac(None, tensor_core=True),
        )


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "fmt_a,fmt_b",
    [
        (MXFP8_E4M3, MXFP8_E4M3),
        (MXFP8_E5M2, MXFP8_E5M2),
        (MXFP8_E4M3, MXFP8_E5M2),
        (BlockFormat(OFP8_E4M3, E8M0, 32), BlockFormat(OFP8_E5M2, E8M0, 32)),
    ],
)
def test_mxfp8_tc_qmm_and_qlinear_accuracy(device, fmt_a, fmt_b):
    _requires_sm89(device)
    torch.manual_seed(55)
    # Ragged M, K, N to cover partial 32-element tail block
    a = torch.randn(37, 137, device=device, dtype=torch.float32) * 0.5
    b = torch.randn(137, 53, device=device, dtype=torch.float32) * 0.5

    y_tc = qmm(a, b, BlockMac(fmt_a, fmt_b, tensor_core=True))
    y_ref = qmm(a, b, BlockMac(fmt_a, fmt_b))
    torch.testing.assert_close(y_tc, y_ref, atol=2e-2, rtol=1e-2)

    # Also test QLinear + backward via GemmFormats.uniform(BlockMac(...))
    l_tc = QLinear(
        128,
        64,
        device=device,
        formats=GemmFormats.uniform(BlockMac(fmt_a, fmt_b, tensor_core=True)),
    )
    l_ref = QLinear(128, 64, device=device, formats=GemmFormats.uniform(BlockMac(fmt_a, fmt_b)))
    l_ref.load_state_dict(l_tc.state_dict())
    x_tc = torch.randn(16, 128, device=device, requires_grad=True)
    x_ref = x_tc.detach().clone().requires_grad_(True)
    go = torch.randn(16, 64, device=device)

    out_tc = l_tc(x_tc)
    out_tc.backward(go)
    out_ref = l_ref(x_ref)
    out_ref.backward(go)

    torch.testing.assert_close(out_tc, out_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x_tc.grad, x_ref.grad, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(l_tc.weight.grad, l_ref.weight.grad, atol=2e-2, rtol=1e-2)


@pytest.mark.filterwarnings("ignore:Dynamo detected a call to a `functools.lru_cache`:UserWarning")
@pytest.mark.parametrize("device", cuda_devices)
def test_tensorcore_torch_compile_fullgraph(device):
    _requires_sm89(device)
    torch.manual_seed(77)

    # FP8 TC QLinear
    gf = GemmFormats(
        fwd_mac=FusedMac(None, tensor_core=True),
        igrad_mac=FusedMac(None, tensor_core=True),
        wgrad_mac=FusedMac(None, tensor_core=True),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(OFP8_E4M3),
        igrad_quant=Quant(OFP8_E5M2),
        wgrad_quant=Quant(OFP8_E5M2),
    )
    layer = QLinear(128, 64, device=device, formats=gf)
    compiled = torch.compile(layer, fullgraph=True)
    x = torch.randn(32, 128, device=device, requires_grad=True)
    y_c = compiled(x)
    y_c.sum().backward()
    y_e = layer(x.detach())
    torch.testing.assert_close(y_c.detach(), y_e, atol=1e-5, rtol=1e-5)

    # MXFP8 TC QMatmul
    mm = QMatmul(BlockMac(MXFP8_E4M3, tensor_core=True))
    mm_c = torch.compile(mm, fullgraph=True)
    a = torch.randn(2, 32, 128, device=device)
    b = torch.randn(2, 128, 64, device=device)
    torch.testing.assert_close(mm_c(a, b), mm(a, b), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("granularity", ["tensor", "row"])
@pytest.mark.parametrize("pow2", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scaled_fp8_tensorcore_qlinear_and_qmatmul(device, granularity, pow2, dtype):
    _requires_sm89(device)
    torch.manual_seed(99 + int(pow2))
    sq_a = ScaledQuant(OFP8_E4M3, granularity=granularity, pow2=pow2)
    sq_w = ScaledQuant(OFP8_E4M3, granularity=granularity, pow2=pow2)
    sq_g = ScaledQuant(OFP8_E5M2, granularity="tensor", pow2=pow2)

    # Small magnitude inputs (1e-4) that would underflow unscaled FP8
    x_tc = (torch.randn(37, 128, dtype=torch.float32) * 1e-4).to(dtype).to(device)
    w_init = (torch.randn(64, 128, dtype=torch.float32) * 1e-4).to(dtype).to(device)

    gf_tc = GemmFormats(
        fwd_mac=FusedMac(None, tensor_core=True),
        input_quant=sq_a,
        weight_quant=sq_w,
        igrad_mac=FusedMac(None, tensor_core=True) if granularity == "tensor" else FusedMac(None),
        wgrad_mac=FusedMac(None, tensor_core=True) if granularity == "tensor" else FusedMac(None),
        igrad_quant=sq_g,
        wgrad_quant=sq_g,
    )
    gf_ref = GemmFormats(
        fwd_mac=FusedMac(None),
        input_quant=sq_a,
        weight_quant=sq_w,
        igrad_mac=FusedMac(None),
        wgrad_mac=FusedMac(None),
        igrad_quant=sq_g,
        wgrad_quant=sq_g,
    )
    l_tc = QLinear(128, 64, bias=True, device=device, dtype=dtype, formats=gf_tc)
    l_ref = QLinear(128, 64, bias=True, device=device, dtype=dtype, formats=gf_ref)
    with torch.no_grad():
        l_tc.weight.copy_(w_init)
        l_ref.weight.copy_(w_init)
        assert l_tc.bias is not None and l_ref.bias is not None
        l_ref.bias.copy_(l_tc.bias)

    x_tc_r = x_tc.clone().requires_grad_(True)
    x_ref_r = x_tc.clone().requires_grad_(True)
    go = (torch.randn(37, 64, dtype=torch.float32) * 1e-4).to(dtype).to(device)

    y_tc = l_tc(x_tc_r)
    y_tc.backward(go)
    y_ref = l_ref(x_ref_r)
    y_ref.backward(go)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(y_tc, y_ref, rtol=tol, atol=1e-6)
    assert x_tc_r.grad is not None and x_ref_r.grad is not None
    assert l_tc.weight.grad is not None and l_ref.weight.grad is not None
    torch.testing.assert_close(x_tc_r.grad, x_ref_r.grad, rtol=tol, atol=1e-6)
    torch.testing.assert_close(l_tc.weight.grad, l_ref.weight.grad, rtol=tol, atol=1e-6)

    # Also test batched QMatmul with tensor-scaled FP8 TC
    if granularity == "tensor" and dtype == torch.float32:
        mf_tc = GemmFormats(
            fwd_mac=FusedMac(None, tensor_core=True),
            input_quant=sq_a,
            weight_quant=sq_w,
        )
        mf_ref = GemmFormats(fwd_mac=FusedMac(None), input_quant=sq_a, weight_quant=sq_w)
        a = torch.randn(3, 33, 64, device=device) * 1e-4
        b = torch.randn(3, 64, 49, device=device) * 1e-4
        torch.testing.assert_close(
            QMatmul(mf_tc)(a, b), QMatmul(mf_ref)(a, b), rtol=1e-3, atol=1e-6
        )


def test_triton_autotune_configs_well_formed():
    """Verify full production autotune config lists are non-empty and valid."""
    from mptorch.quant._triton.fused_gemm import _FUSED_GEMM_CONFIGS
    from mptorch.quant._triton.tensorcore_gemm import _FP8_TC_CONFIGS, _MXFP8_TC_CONFIGS

    for cfgs in (_FUSED_GEMM_CONFIGS, _FP8_TC_CONFIGS, _MXFP8_TC_CONFIGS):
        assert len(cfgs) >= 4
        for cfg in cfgs:
            assert isinstance(cfg, triton.Config)
            assert cfg.num_warps >= 4 and cfg.num_stages >= 2


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("mac_kind", ["fp8", "mxfp8"])
@pytest.mark.parametrize("layer_kind", ["linear", "matmul"])
@pytest.mark.parametrize("batched", [False, True])
def test_an_in_place_op_after_a_tensor_core_layer(device, mac_kind, layer_kind, batched):
    """The tensor-core path returns a tensor autograd does not take for a view
    of a Function's output: an in-place activation after the layer runs, and
    gives the same words and gradients as the out-of-place one."""
    _requires_sm89(device)
    if mac_kind == "fp8":
        mac = FusedMac(None, tensor_core=True)
        gf = GemmFormats(
            fwd_mac=mac,
            igrad_mac=mac,
            wgrad_mac=mac,
            input_quant=Quant(OFP8_E4M3),
            weight_quant=Quant(OFP8_E4M3),
            igrad_quant=Quant(OFP8_E5M2),
            wgrad_quant=Quant(OFP8_E5M2),
        )
    else:
        gf = GemmFormats.uniform(BlockMac(MXFP8_E4M3, tensor_core=True))
    lead = (3,) if batched else ()
    torch.manual_seed(41)
    if layer_kind == "linear":
        layer = QLinear(128, 64, device=device, formats=gf)
        args = [torch.randn(*lead, 16, 128, device=device) * 0.5]
    else:
        layer = QMatmul(formats=gf).to(device)
        args = [
            torch.randn(*lead, 16, 128, device=device) * 0.5,
            torch.randn(*lead, 128, 64, device=device) * 0.5,
        ]
    results = []
    for act in (torch.relu_, torch.relu):
        leaves = [t.detach().clone().requires_grad_() for t in args]
        layer.zero_grad(set_to_none=True)
        y = act(layer(*leaves))
        y.sum().backward()
        grads = [t.grad for t in leaves]
        if isinstance(layer, QLinear):
            grads.append(layer.weight.grad)
        results.append((y.detach(), grads))
    (y_in, g_in), (y_out, g_out) = results
    assert torch.equal(y_in.view(torch.int32), y_out.view(torch.int32))
    for a, b in zip(g_in, g_out, strict=True):
        assert a is not None and b is not None
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("device", cuda_devices)
def test_tensor_core_without_triton_names_the_requirement(device, monkeypatch):
    """Without Triton, every tensor-core path raises the requirement's message
    before importing the tensor-core module, which does not import then."""
    import sys

    import mptorch.quant._triton as tr

    monkeypatch.setattr(tr, "_HAS_TRITON", False)
    monkeypatch.setitem(sys.modules, "mptorch.quant._triton.tensorcore_gemm", None)
    gf = GemmFormats(
        fwd_mac=FusedMac(None, tensor_core=True),
        input_quant=Quant(OFP8_E4M3),
        weight_quant=Quant(OFP8_E4M3),
    )
    a = torch.randn(32, 64, device=device)
    b = torch.randn(64, 32, device=device)
    calls = {
        "QLinear": lambda: QLinear(64, 32, device=device, formats=gf)(a),
        "QMatmul": lambda: QMatmul(gf)(a, b),
        "BlockMac": lambda: qmm(a, b, BlockMac(MXFP8_E4M3, tensor_core=True)),
    }
    for name, call in calls.items():
        with pytest.raises(RuntimeError, match="requires Triton to be installed"):
            call()
            pytest.fail(name)
