"""Bit-for-bit parity, compile, and VRAM tests for single-kernel Triton Hadamard rotation."""

from __future__ import annotations

import pytest
import torch

from mptorch import OFP8_E4M3, BinaryK, FixedPoint, SaturationMode, SuperFP
from mptorch.quant import GemmFormats, Hadamard, QLinear, Quant, hadamard_rotate, qmatmul
from mptorch.quant.functional.rotation import _RotatedQuant
from tests.markers import cuda_devices

triton = pytest.importorskip("triton")

SAT = SaturationMode.SAT_FINITE


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    got_c = got.detach().cpu().contiguous()
    want_c = want.detach().cpu().contiguous()
    assert got_c.shape == want_c.shape
    assert got_c.dtype == want_c.dtype
    iv = torch.int32 if got_c.dtype == torch.float32 else torch.int16
    assert torch.equal(got_c.view(iv), want_c.view(iv))


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    ("r", "signed", "inverse"),
    [
        # Every power-of-two order r in [2..1024], covering signed/unsigned and fwd/inverse
        (2, True, False),
        (4, False, True),
        (8, True, True),
        (16, False, False),
        (32, True, False),
        (64, False, True),
        (128, True, True),
        (256, False, False),
        (512, True, False),
        (1024, True, True),
        (1024, False, False),
        (64, True, False),
    ],
)
def test_triton_hadamard_last_dim_bit_exact(device, r, signed, inverse):
    torch.manual_seed(r * 13 + int(signed) + 2 * int(inverse))
    k = r * 3 if r <= 256 else r * 2
    x = torch.randn(7, k, dtype=torch.float32) * 0.5
    rot = Hadamard(r, signed=signed, seed=42)
    want = hadamard_rotate(x, rot, dim=-1, inverse=inverse)
    got = hadamard_rotate(x.to(device), rot, dim=-1, inverse=inverse)
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    ("r", "dim", "signed", "inverse"),
    [
        (8, -2, True, False),
        (8, 0, False, True),
        (32, 1, True, True),
        (32, 0, False, False),
        (128, -2, False, False),
        (128, 1, True, False),
        (128, 0, True, True),
        (256, -2, True, True),
        (256, 0, False, False),
    ],
)
def test_triton_hadamard_strided_dim_bit_exact(device, r, dim, signed, inverse):
    torch.manual_seed(r + abs(dim) * 17)
    shape = [3, r * 2, 19] if dim in (1, -2) else [r * 2, 5, 13]
    x = torch.randn(*shape, dtype=torch.float32) * 0.5
    rot = Hadamard(r, signed=signed, seed=123456)
    want = hadamard_rotate(x, rot, dim=dim, inverse=inverse)
    got = hadamard_rotate(x.to(device), rot, dim=dim, inverse=inverse)
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    ("dtype", "dim", "fmt"),
    [
        pytest.param(torch.float32, -1, OFP8_E4M3, id="f32_d-1_ocp_e4m3"),
        pytest.param(torch.float32, -1, BinaryK(8, 4, saturation=SAT), id="f32_d-1_binaryk"),
        pytest.param(torch.float32, -1, SuperFP(3, 4, 4, 7, saturation=SAT), id="f32_d-1_superfp"),
        pytest.param(torch.float32, -1, FixedPoint(8, 4), id="f32_d-1_fixedpoint"),
        pytest.param(torch.float16, -1, OFP8_E4M3, id="f16_d-1_ocp_e4m3"),
        pytest.param(torch.bfloat16, -1, BinaryK(8, 4, saturation=SAT), id="bf16_d-1_binaryk"),
        pytest.param(torch.float32, -2, SuperFP(3, 4, 4, 7, saturation=SAT), id="f32_d-2_superfp"),
        pytest.param(torch.bfloat16, -2, FixedPoint(8, 4), id="bf16_d-2_fixedpoint"),
    ],
)
def test_triton_rotated_quant_fused_bit_exact(device, dtype, dim, fmt):
    torch.manual_seed(777)
    x = (torch.randn(5, 128, 128) * 0.5).to(dtype)
    rot = Hadamard(64, signed=True, seed=99)
    rq = _RotatedQuant(rot, Quant(fmt), dim)
    want = rq(x)
    got = rq(x.to(device))
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
def test_triton_hadamard_autograd_and_compile(device):
    torch._dynamo.reset()
    rot = Hadamard(128, signed=True, seed=7)
    x = torch.randn(4, 256, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x)

    def fn(t):
        return hadamard_rotate(t, rot, dim=-1)

    compiled = torch.compile(fn, fullgraph=True)
    y = compiled(x)
    y.backward(g)
    gx_got = x.grad
    assert gx_got is not None

    x_cpu = x.detach().cpu().requires_grad_(True)
    y_cpu = hadamard_rotate(x_cpu, rot, dim=-1)
    y_cpu.backward(g.cpu())
    assert x_cpu.grad is not None
    _assert_same_bits(y, y_cpu)
    _assert_same_bits(gx_got, hadamard_rotate(g.cpu(), rot, dim=-1, inverse=True))
    assert torch.allclose(gx_got.cpu(), x_cpu.grad, rtol=1e-6, atol=1e-6)

    # Also test end-to-end QLinear & qmatmul with rotation + Quant
    fmts = GemmFormats(input_quant=Quant(OFP8_E4M3), weight_quant=Quant(OFP8_E4M3), rotation=rot)
    a = torch.randn(8, 256, dtype=torch.float32)
    lin_cpu = QLinear(256, 64, bias=False, formats=fmts)
    lin_gpu = QLinear(256, 64, bias=False, formats=fmts).to(device)
    with torch.no_grad():
        lin_gpu.weight.copy_(lin_cpu.weight)
    _assert_same_bits(lin_gpu(a.to(device)), lin_cpu(a))
    w = lin_cpu.weight.detach()
    _assert_same_bits(
        qmatmul(a.to(device), w.t().contiguous().to(device), formats=fmts),
        qmatmul(a, w.t().contiguous(), formats=fmts),
    )
