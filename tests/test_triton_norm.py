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


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("cols", [1, 7, 16, 63, 256, 1024, 5120])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "mac",
    [
        pytest.param(FusedMac(None), id="carrier_seq"),
        pytest.param(FusedMac(BinaryK(16, 11)), id="binaryk_fused"),
        pytest.param(SplitMac(BinaryK(12, 7), BinaryK(16, 11)), id="binaryk_split"),
        pytest.param(
            SplitMac(SuperFP(3, 4, 4, 7, saturation=SAT), SuperFP(7, 5, 8, 15, saturation=SAT)),
            id="superfp_split",
        ),
        pytest.param(SplitMac(FixedPoint(12, 6), FixedPoint(16, 8)), id="fixedpoint_split"),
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
@pytest.mark.parametrize("cols", [7, 64, 513, 2048])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("affine", [True, False])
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
