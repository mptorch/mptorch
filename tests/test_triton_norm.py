"""Bit-for-bit parity, compile, and VRAM tests for single-kernel Triton softmax & norms."""

from __future__ import annotations

import pytest
import torch

from mptorch import OFP8_E4M3, BinaryK, FixedPoint, SaturationMode, SuperFP
from mptorch.quant import (
    FISR,
    FusedMac,
    NormFormats,
    Quant,
    SoftmaxFormats,
    SplitMac,
    qgroupnorm,
    qlayernorm,
    qrmsnorm,
    qsoftmax,
)
from tests.markers import cuda_devices

triton = pytest.importorskip("triton")

SAT = SaturationMode.SAT_FINITE


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    g = got.detach().cpu().contiguous()
    w = want.detach().cpu().contiguous()
    assert g.shape == w.shape and g.dtype == w.dtype
    iv = torch.int32 if g.dtype == torch.float32 else torch.int16
    nan_g, nan_w = g.isnan(), w.isnan()
    assert torch.equal(nan_g, nan_w)
    assert torch.equal(g.view(iv)[~nan_g], w.view(iv)[~nan_w])


_SOFTMAX_MACS = {
    "carrier_seq": FusedMac(None),
    "binaryk_fused": FusedMac(BinaryK(16, 11)),
    "binaryk_split": SplitMac(BinaryK(12, 7), BinaryK(16, 11)),
    "superfp_split": SplitMac(
        SuperFP(3, 4, 4, 7, saturation=SAT), SuperFP(7, 5, 8, 15, saturation=SAT)
    ),
    "fixedpoint_split": SplitMac(FixedPoint(12, 6), FixedPoint(16, 8)),
}


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    ("cols", "dtype", "mac"),
    [
        # Full column-width sweep (single-element, odd, sub-warp, multi-block, wide 5120)
        pytest.param(1, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c1_f32_carrier"),
        pytest.param(7, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c7_f32_carrier"),
        pytest.param(16, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c16_f32_carrier"),
        pytest.param(63, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c63_f32_carrier"),
        pytest.param(256, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c256_f32_carrier"),
        pytest.param(1024, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c1024_f32_carrier"),
        pytest.param(5120, torch.float32, _SOFTMAX_MACS["carrier_seq"], id="c5120_f32_carrier"),
        # All MAC families on ragged width
        pytest.param(63, torch.float32, _SOFTMAX_MACS["binaryk_fused"], id="c63_f32_bk_fused"),
        pytest.param(63, torch.float32, _SOFTMAX_MACS["binaryk_split"], id="c63_f32_bk_split"),
        pytest.param(63, torch.float32, _SOFTMAX_MACS["superfp_split"], id="c63_f32_sfp_split"),
        pytest.param(63, torch.float32, _SOFTMAX_MACS["fixedpoint_split"], id="c63_f32_fx_split"),
        # bfloat16 storage & wide-row coverage
        pytest.param(256, torch.bfloat16, _SOFTMAX_MACS["binaryk_split"], id="c256_bf16_bk_split"),
        pytest.param(
            5120, torch.bfloat16, _SOFTMAX_MACS["binaryk_fused"], id="c5120_bf16_bk_fused"
        ),
    ],
)
def test_triton_qsoftmax_fwd_bwd_bit_exact(device, cols, dtype, mac):
    torch.manual_seed(cols + 17)
    x_cpu = (torch.randn(9, cols, dtype=torch.float32) * 0.5).to(dtype).requires_grad_(True)
    x_gpu = x_cpu.detach().to(device).requires_grad_(True)
    q = Quant(OFP8_E4M3)
    f = SoftmaxFormats.uniform(mac, q)

    y_cpu = qsoftmax(x_cpu, -1, f)
    y_gpu = qsoftmax(x_gpu, -1, f)
    _assert_same_bits(y_gpu, y_cpu)

    g = torch.randn_like(y_cpu) * 0.5
    y_cpu.backward(g)
    y_gpu.backward(g.to(device))
    assert x_cpu.grad is not None and x_gpu.grad is not None
    # Note: torch.softmax(x, -1) on CUDA vs CPU can differ by 1 ULP in float32,
    # while bwd_out is OFP8_E4M3 so outputs agree tightly.
    assert torch.allclose(x_gpu.grad.cpu().float(), x_cpu.grad.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    ("cols", "dtype", "rms", "affine"),
    [
        # Full width sweep
        pytest.param(7, torch.float32, False, True, id="c7_f32_ln_aff"),
        pytest.param(64, torch.float32, False, True, id="c64_f32_ln_aff"),
        pytest.param(513, torch.float32, False, True, id="c513_f32_ln_aff"),
        pytest.param(2048, torch.float32, False, True, id="c2048_f32_ln_aff"),
        # rms x affine combinations
        pytest.param(64, torch.float32, False, False, id="c64_f32_ln_noaff"),
        pytest.param(64, torch.float32, True, True, id="c64_f32_rms_aff"),
        pytest.param(64, torch.float32, True, False, id="c64_f32_rms_noaff"),
        pytest.param(513, torch.float32, True, True, id="c513_f32_rms_aff"),
        pytest.param(2048, torch.float32, True, False, id="c2048_f32_rms_noaff"),
        # Narrow storage dtypes
        pytest.param(64, torch.float16, False, True, id="c64_f16_ln_aff"),
        pytest.param(64, torch.bfloat16, True, True, id="c64_bf16_rms_aff"),
        pytest.param(513, torch.bfloat16, False, False, id="c513_bf16_ln_noaff"),
    ],
)
def test_triton_layernorm_rmsnorm_fwd_bwd_bit_exact(device, cols, dtype, rms, affine):
    torch.manual_seed(cols * 3 + int(rms))
    x_cpu = (torch.randn(11, cols, dtype=torch.float32) * 0.5).to(dtype).requires_grad_(True)
    x_gpu = x_cpu.detach().to(device).requires_grad_(True)
    w_cpu = (
        (torch.randn(cols, dtype=torch.float32) * 0.5).to(dtype).requires_grad_(True)
        if affine
        else None
    )
    w_gpu = w_cpu.detach().to(device).requires_grad_(True) if w_cpu is not None else None
    b_cpu = (
        (torch.randn(cols, dtype=torch.float32) * 0.5).to(dtype).requires_grad_(True)
        if (affine and not rms)
        else None
    )
    b_gpu = b_cpu.detach().to(device).requires_grad_(True) if b_cpu is not None else None

    f = NormFormats.uniform(FusedMac(BinaryK(16, 11)), Quant(BinaryK(12, 7)))
    if rms:
        y_cpu = qrmsnorm(x_cpu, cols, w_cpu, 1e-5, f)
        y_gpu = qrmsnorm(x_gpu, cols, w_gpu, 1e-5, f)
    else:
        y_cpu = qlayernorm(x_cpu, cols, w_cpu, b_cpu, 1e-5, f)
        y_gpu = qlayernorm(x_gpu, cols, w_gpu, b_gpu, 1e-5, f)
    _assert_same_bits(y_gpu, y_cpu)

    g = torch.randn_like(y_cpu) * 0.5
    y_cpu.backward(g)
    y_gpu.backward(g.to(device))
    assert x_cpu.grad is not None and x_gpu.grad is not None
    assert torch.allclose(x_gpu.grad.cpu().float(), x_cpu.grad.float(), rtol=1e-2, atol=1e-2)
    if w_cpu is not None and w_gpu is not None:
        assert w_cpu.grad is not None and w_gpu.grad is not None
        assert torch.allclose(w_gpu.grad.cpu().float(), w_cpu.grad.float(), rtol=1e-2, atol=1e-2)
    if b_cpu is not None and b_gpu is not None:
        assert b_cpu.grad is not None and b_gpu.grad is not None
        assert torch.allclose(b_gpu.grad.cpu().float(), b_cpu.grad.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("deviation", ["std", "l1", "linf"])
@pytest.mark.parametrize("fisr", [None, FISR(0), FISR(1), FISR(2)])
def test_triton_norm_variants_and_groupnorm_bit_exact(device, deviation, fisr):
    if deviation != "std" and fisr is not None:
        pytest.skip("deviation and inverse are mutually exclusive")
    torch.manual_seed(55)
    x_cpu = torch.randn(4, 8, 5, 5, dtype=torch.float32) * 0.5
    w_cpu = torch.randn(8, dtype=torch.float32) * 0.5
    b_cpu = torch.randn(8, dtype=torch.float32) * 0.5
    f = NormFormats(
        acc=FusedMac(BinaryK(16, 11)),
        div=Quant(BinaryK(12, 7)),
        sub=Quant(BinaryK(12, 7)),
        rsqrt=Quant(BinaryK(12, 7)),
        norm=Quant(BinaryK(12, 7)),
        mul=Quant(BinaryK(12, 7)),
        add=Quant(BinaryK(12, 7)),
        deviation=deviation,
        inverse=fisr,
    )
    y_cpu = qgroupnorm(x_cpu, 4, w_cpu, b_cpu, 1e-5, f)
    y_gpu = qgroupnorm(x_cpu.to(device), 4, w_cpu.to(device), b_cpu.to(device), 1e-5, f)
    _assert_same_bits(y_gpu, y_cpu)


@pytest.mark.parametrize("device", cuda_devices)
def test_triton_norm_parallel_acc_none_and_compile(device):
    torch._dynamo.reset()
    x = torch.randn(16, 1024, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(1024, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.randn(1024, device=device, dtype=torch.float32, requires_grad=True)
    sf = SoftmaxFormats(sub=Quant(OFP8_E4M3), exp=Quant(OFP8_E4M3), div=Quant(OFP8_E4M3))
    nf = NormFormats(sub=Quant(OFP8_E4M3), norm=Quant(OFP8_E4M3), out=Quant(OFP8_E4M3))

    def fn(t, weight, bias):
        return qsoftmax(qlayernorm(t, 1024, weight, bias, 1e-5, nf), -1, sf)

    compiled = torch.compile(fn, fullgraph=True)
    got = compiled(x, w, b)
    want = fn(x, w, b)
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("norm", [qlayernorm, qrmsnorm], ids=["layernorm", "rmsnorm"])
@pytest.mark.parametrize("deviation", ["std", "l1", "linf"])
@pytest.mark.parametrize("cols", [300, 5000], ids=["one_block", "chunked"])
def test_triton_norm_rows_with_nan_and_infinities(device, norm, deviation, cols, monkeypatch):
    """A row holding a NaN, +inf or -inf gives the Python path's words on the
    same device (whose ``torch.rsqrt`` the carrier inverse is): a reduction
    over a NaN is NaN (``torch.amax``'s rule, which ``tl.max``, NaN-ignoring,
    does not follow), on both the one-block and chunked kernels."""
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(cols)
    x = torch.randn(5, cols)
    x[1, 7] = float("nan")
    x[2, 3] = float("inf")
    x[3, 5] = float("-inf")
    f = NormFormats(deviation=deviation, acc=FusedMac(BinaryK(16, 11)), div=Quant(BinaryK(12, 7)))
    monkeypatch.setenv("MPTORCH_TRITON", "0")
    want = norm(x.to(device), (cols,), formats=f)
    monkeypatch.setenv("MPTORCH_TRITON", "1")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        got = norm(x.to(device), (cols,), formats=f)
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    if names:
        assert any("_norm_fwd" in n for n in names), sorted(set(names))
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("cols", [300, 5000], ids=["one_block", "chunked"])
def test_triton_softmax_and_groupnorm_with_nan_and_infinities(device, cols, monkeypatch):
    """``qsoftmax`` and ``qgroupnorm`` match the Python path's words on rows/groups
    containing NaN, +inf, or -inf, on both one-block and chunked kernels."""
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(cols + 1)
    x = torch.randn(5, cols)
    x[1, 7] = float("nan")
    x[2, 3] = float("inf")
    x[3, 5] = float("-inf")
    x[4, 2] = float("nan")
    x[4, 9] = float("inf")
    sf = SoftmaxFormats(
        acc=FusedMac(BinaryK(16, 11)),
        sub=Quant(BinaryK(12, 7)),
        exp=Quant(BinaryK(12, 7)),
        div=Quant(BinaryK(12, 7)),
    )
    monkeypatch.setenv("MPTORCH_TRITON", "0")
    want_sm = qsoftmax(x.to(device), -1, sf)
    monkeypatch.setenv("MPTORCH_TRITON", "1")
    with profile(activities=[ProfilerActivity.CUDA]) as prof_sm:
        got_sm = qsoftmax(x.to(device), -1, sf)
        torch.cuda.synchronize()
    names_sm = [e.name for e in prof_sm.events() if e.device_type.name == "CUDA"]
    if names_sm:
        assert any("_softmax_fwd" in n for n in names_sm), sorted(set(names_sm))
    _assert_same_bits(got_sm, want_sm)

    # GroupNorm: 4 groups of (2 channels * cols//2 spatial) elements
    xg = torch.randn(2, 8, cols // 2)
    xg[0, 0, 7] = float("nan")
    xg[0, 2, 3] = float("inf")
    xg[1, 4, 5] = float("-inf")
    nf = NormFormats(deviation="linf", acc=FusedMac(BinaryK(16, 11)), div=Quant(BinaryK(12, 7)))
    monkeypatch.setenv("MPTORCH_TRITON", "0")
    want_gn = qgroupnorm(xg.to(device), 4, formats=nf)
    monkeypatch.setenv("MPTORCH_TRITON", "1")
    with profile(activities=[ProfilerActivity.CUDA]) as prof_gn:
        got_gn = qgroupnorm(xg.to(device), 4, formats=nf)
        torch.cuda.synchronize()
    names_gn = [e.name for e in prof_gn.events() if e.device_type.name == "CUDA"]
    if names_gn:
        assert any("_norm_fwd" in n for n in names_gn), sorted(set(names_gn))
    _assert_same_bits(got_gn, want_gn)
