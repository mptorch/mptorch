"""Bit-for-bit CUDA vs CPU parity tests for extended register-blocked GEMM,
implicit-GEMM QConvNd, hardware-directed FixedPoint, and M==1 GEMV / qsum paths."""

from __future__ import annotations

import pytest
import torch

from mptorch import (
    MXFP8_E4M3,
    AccumulateAlgorithm,
    BinaryK,
    FixedPoint,
    Overflow,
    RoundMode,
    SaturationMode,
    SuperFP,
)
from mptorch.quant import (
    BlockMac,
    FusedMac,
    GemmFormats,
    QConv1d,
    QConv2d,
    QConv3d,
    Quant,
    SplitMac,
    qmatmul,
    qmean,
    qsum,
)
from tests.markers import cuda_devices

SAT = SaturationMode.SAT_FINITE


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor) -> None:
    got_cpu = got.detach().cpu().contiguous()
    want_cpu = want.detach().cpu().contiguous()
    assert got_cpu.shape == want_cpu.shape
    assert got_cpu.dtype == want_cpu.dtype
    if got_cpu.dtype == torch.float32:
        iv = torch.int32
    elif got_cpu.dtype in (torch.float16, torch.bfloat16):
        iv = torch.int16
    else:
        iv = torch.int64
    nan_g = got_cpu.isnan()
    nan_w = want_cpu.isnan()
    assert torch.equal(nan_g, nan_w), "NaN mask mismatch"
    gb = got_cpu.view(iv)[~nan_g]
    wb = want_cpu.view(iv)[~nan_w]
    assert torch.equal(gb, wb), (
        f"Bit mismatch: {(gb != wb).sum().item()} / {gb.numel()} elements differ"
    )


def _compare_matmul(mac, a: torch.Tensor, b: torch.Tensor, device: str) -> None:
    fmt = GemmFormats(fwd_mac=mac)
    want = qmatmul(a, b, formats=fmt)
    got = qmatmul(a.to(device), b.to(device), formats=fmt)
    _assert_same_bits(got, want)


# ---------------------------------------------------------------------------
# SuperFP RNE SplitMac & FusedMac + BLOCK accumulation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("shape", [(73, 130, 67), (64, 64, 64), (1, 130, 67)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["split", "split_noacc", "fused", "block_acc"])
def test_superfp_rne_regblock_parity(device, shape, dtype, kind):
    M, K, N = shape
    torch.manual_seed(101 + M + K + N)
    a = (torch.randn(M, K) * 0.5).to(dtype)
    b = (torch.randn(K, N) * 0.5).to(dtype)
    s_mul = SuperFP(3, 4, 4, 7, saturation=SAT)
    s_acc = SuperFP(7, 5, 8, 15, saturation=SAT)
    if kind == "split":
        mac = SplitMac(s_mul, s_acc)
    elif kind == "split_noacc":
        mac = SplitMac(s_mul, None)
    elif kind == "fused":
        mac = FusedMac(s_acc)
    else:
        mac = SplitMac(
            s_mul,
            s_acc,
            accumulate_algorithm=AccumulateAlgorithm.BLOCK,
            block_size=16,
            outer=s_acc,
        )
    _compare_matmul(mac, a, b, device)


# ---------------------------------------------------------------------------
# BlockMac(..., acc=BinaryK) RNE + BLOCK accumulation on BlockMac
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("shape", [(70, 128, 65), (64, 96, 64)])
@pytest.mark.parametrize(
    "mac",
    [
        pytest.param(BlockMac(MXFP8_E4M3, acc=BinaryK(16, 11)), id="block_acc_fp16"),
        pytest.param(
            BlockMac(MXFP8_E4M3, acc=BinaryK(16, 11), fused=True), id="block_acc_fp16_fma"
        ),
        pytest.param(
            BlockMac(
                MXFP8_E4M3,
                acc=BinaryK(16, 11),
                accumulate_algorithm=AccumulateAlgorithm.BLOCK,
                block_size=32,
                outer=BinaryK(16, 11),
            ),
            id="block_acc_block_algo",
        ),
    ],
)
def test_block_mac_binaryk_acc_regblock_parity(device, shape, mac):
    M, K, N = shape
    torch.manual_seed(202 + M)
    a = torch.randn(M, K, dtype=torch.float32) * 0.5
    b = torch.randn(K, N, dtype=torch.float32) * 0.5
    _compare_matmul(mac, a, b, device)


# ---------------------------------------------------------------------------
# Hardware-directed FixedPoint elementwise, SplitMac, and FusedMac
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("rm", [RoundMode.RNE, RoundMode.RU, RoundMode.RD, RoundMode.RZ])
@pytest.mark.parametrize("is_signed,symmetric", [(True, False), (True, True), (False, False)])
def test_fixedpoint_elementwise_fast_directed(device, rm, is_signed, symmetric):
    torch.manual_seed(303)
    x = torch.cat(
        [
            torch.randn(8192, dtype=torch.float32) * 5.0,
            torch.tensor(
                [0.0, -0.0, 1e-30, -1e-30, 1e20, -1e20, float("inf"), float("-inf"), float("nan")],
                dtype=torch.float32,
            ),
        ]
    )
    q = Quant(FixedPoint(8, 4, is_signed=is_signed, symmetric=symmetric), rm)
    want = q(x)
    got = q(x.to(device))
    _assert_same_bits(got, want)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("rm", [RoundMode.RNE, RoundMode.RU, RoundMode.RD, RoundMode.RZ])
@pytest.mark.parametrize("shape", [(71, 97, 69), (1, 97, 69)])
def test_fixedpoint_split_directed_regblock_parity(device, rm, shape):
    M, K, N = shape
    torch.manual_seed(404 + M)
    a = torch.randn(M, K, dtype=torch.float32) * 0.5
    b = torch.randn(K, N, dtype=torch.float32) * 0.5
    mac = SplitMac(FixedPoint(8, 4), FixedPoint(16, 8), rounding=rm)
    _compare_matmul(mac, a, b, device)


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "rm",
    [RoundMode.RNE, RoundMode.RNA, RoundMode.RU, RoundMode.RD, RoundMode.RZ, RoundMode.RO],
)
@pytest.mark.parametrize("overflow", [Overflow.SATURATE, Overflow.WRAP])
@pytest.mark.parametrize("acc_wl", [16, 24])
def test_fixedpoint_fused_regblock_parity(device, rm, overflow, acc_wl):
    torch.manual_seed(505 + acc_wl)
    a = torch.randn(67, 73, dtype=torch.float32) * 0.4
    b = torch.randn(73, 65, dtype=torch.float32) * 0.4
    mac = FusedMac(FixedPoint(acc_wl, 8), rounding=rm, overflow=overflow)
    _compare_matmul(mac, a, b, device)


# ---------------------------------------------------------------------------
# BinaryK directed SplitMac & FusedMac (RNA/RU/RD/RZ/RO)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "rm",
    [RoundMode.RNA, RoundMode.RU, RoundMode.RD, RoundMode.RZ, RoundMode.RO],
)
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("shape", [(69, 81, 67), (1, 81, 67)])
def test_binaryk_directed_regblock_parity(device, rm, fused, shape):
    M, K, N = shape
    torch.manual_seed(606 + M)
    a = torch.randn(M, K, dtype=torch.float32) * 0.5
    b = torch.randn(K, N, dtype=torch.float32) * 0.5
    mul = BinaryK(8, 4, saturation=SAT)
    acc = BinaryK(16, 11, saturation=SAT)
    mac = FusedMac(acc, rounding=rm) if fused else SplitMac(mul, acc, rounding=rm)
    _compare_matmul(mac, a, b, device)


# ---------------------------------------------------------------------------
# Implicit-GEMM QConv1d / QConv2d / QConv3d (FWD + IGRAD + WGRAD)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize(
    "mac",
    [
        pytest.param(FusedMac(None), id="carrier"),
        pytest.param(SplitMac(BinaryK(8, 4, saturation=SAT), BinaryK(16, 11)), id="binaryk_split"),
        pytest.param(FusedMac(BinaryK(16, 11)), id="binaryk_fused"),
        pytest.param(
            SplitMac(SuperFP(3, 4, 4, 7, saturation=SAT), SuperFP(7, 5, 8, 15, saturation=SAT)),
            id="superfp_split",
        ),
        pytest.param(FusedMac(SuperFP(7, 5, 8, 15, saturation=SAT)), id="superfp_fused"),
        pytest.param(
            SplitMac(FixedPoint(8, 4), FixedPoint(16, 8), rounding=RoundMode.RZ),
            id="fixedpoint_rz",
        ),
    ],
)
@pytest.mark.parametrize("groups", [1, 2])
def test_qconv2d_regblock_fwd_bwd_parity(device, mac, groups):
    torch.manual_seed(707 + groups)
    fmt = GemmFormats(fwd_mac=mac, igrad_mac=mac, wgrad_mac=mac)
    conv_cpu = QConv2d(
        8,
        16,
        kernel_size=(3, 5),
        stride=(2, 1),
        padding=(1, 2),
        dilation=(1, 2),
        groups=groups,
        bias=True,
        formats=fmt,
    )
    conv_gpu = QConv2d(
        8,
        16,
        kernel_size=(3, 5),
        stride=(2, 1),
        padding=(1, 2),
        dilation=(1, 2),
        groups=groups,
        bias=True,
        formats=fmt,
    ).to(device)
    with torch.no_grad():
        conv_gpu.weight.copy_(conv_cpu.weight)
        assert conv_gpu.bias is not None and conv_cpu.bias is not None
        conv_gpu.bias.copy_(conv_cpu.bias)

    x_cpu = (torch.randn(3, 8, 13, 15, dtype=torch.float32) * 0.5).requires_grad_(True)
    x_gpu = x_cpu.detach().to(device).requires_grad_(True)

    y_cpu = conv_cpu(x_cpu)
    y_gpu = conv_gpu(x_gpu)
    _assert_same_bits(y_gpu, y_cpu)

    g_cpu = torch.randn_like(y_cpu) * 0.5
    y_cpu.backward(g_cpu)
    y_gpu.backward(g_cpu.to(device))
    assert x_cpu.grad is not None and x_gpu.grad is not None
    assert conv_cpu.weight.grad is not None and conv_gpu.weight.grad is not None
    _assert_same_bits(x_gpu.grad, x_cpu.grad)
    _assert_same_bits(conv_gpu.weight.grad, conv_cpu.weight.grad)


@pytest.mark.parametrize("device", cuda_devices)
def test_qconv1d_and_qconv3d_regblock_parity(device):
    torch.manual_seed(808)
    mac = SplitMac(BinaryK(8, 4, saturation=SAT), BinaryK(16, 11))
    fmt = GemmFormats(fwd_mac=mac, igrad_mac=mac, wgrad_mac=mac)

    c1_cpu = QConv1d(6, 12, kernel_size=3, stride=2, padding=1, groups=3, formats=fmt)
    c1_gpu = QConv1d(6, 12, kernel_size=3, stride=2, padding=1, groups=3, formats=fmt).to(device)
    with torch.no_grad():
        c1_gpu.weight.copy_(c1_cpu.weight)
        assert c1_gpu.bias is not None and c1_cpu.bias is not None
        c1_gpu.bias.copy_(c1_cpu.bias)
    x1 = torch.randn(2, 6, 37, dtype=torch.float32) * 0.5
    _assert_same_bits(c1_gpu(x1.to(device)), c1_cpu(x1))

    c3_cpu = QConv3d(4, 8, kernel_size=(2, 3, 2), stride=(1, 2, 1), padding=(1, 0, 1), formats=fmt)
    c3_gpu = QConv3d(
        4, 8, kernel_size=(2, 3, 2), stride=(1, 2, 1), padding=(1, 0, 1), formats=fmt
    ).to(device)
    with torch.no_grad():
        c3_gpu.weight.copy_(c3_cpu.weight)
        assert c3_gpu.bias is not None and c3_cpu.bias is not None
        c3_gpu.bias.copy_(c3_cpu.bias)
    x3 = torch.randn(2, 4, 5, 7, 6, dtype=torch.float32) * 0.5
    _assert_same_bits(c3_gpu(x3.to(device)), c3_cpu(x3))


# ---------------------------------------------------------------------------
# M == 1 GEMV / qsum / qmean reductions (last dim & interior dim)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", cuda_devices)
@pytest.mark.parametrize("dim", [-1, 1, 0])
@pytest.mark.parametrize(
    "mac",
    [
        pytest.param(FusedMac(None), id="carrier"),
        pytest.param(FusedMac(BinaryK(16, 11)), id="binaryk_rne"),
        pytest.param(FusedMac(BinaryK(16, 11), rounding=RoundMode.RD), id="binaryk_rd"),
        pytest.param(FusedMac(SuperFP(7, 5, 8, 15, saturation=SAT)), id="superfp_rne"),
        pytest.param(
            SplitMac(FixedPoint(16, 8), FixedPoint(16, 8), rounding=RoundMode.RU),
            id="fixedpoint_ru",
        ),
    ],
)
def test_qsum_qmean_gemv_parity(device, dim, mac):
    torch.manual_seed(909 + dim)
    x = torch.randn(17, 131, 293, dtype=torch.float32) * 0.25
    want_sum = qsum(x, dim=dim, mac=mac)
    got_sum = qsum(x.to(device), dim=dim, mac=mac)
    _assert_same_bits(got_sum, want_sum)

    q_div = Quant(BinaryK(16, 11))
    want_mean = qmean(x, dim=dim, mac=mac, quant=q_div)
    got_mean = qmean(x.to(device), dim=dim, mac=mac, quant=q_div)
    _assert_same_bits(got_mean, want_mean)
