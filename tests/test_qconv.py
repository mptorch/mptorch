"""
``QConv1d``, ``QConv2d`` and ``QConv3d`` against ``nn.Conv{1,2,3}d``, a
hand-written baseline, and per-pass MAC / output-rounding configurations.

The three tiers every layer test module follows:
- Tier 1 (exact): identity quantizers match the vanilla layer's forward and
  backward to within float32 noise, plus the 3x3 depthwise Winograd / grad-mode
  dispatch checks.
- Tier 2 (statistical): real ``binaryK_quantize`` quantizers keep outputs and
  gradients close to the vanilla layer in cosine similarity across float32,
  float16, and bfloat16.
- Tier 3 (manual baseline): hand-computed ``F.conv*d`` forward and
  ``torch.nn.grad.conv*d_{input,weight}`` backward confirm the layer quantizes
  exactly the tensors it claims to and nowhere else.
- Per-pass MACs and ``output_quant`` via ``GemmFormats(...).conv()``, including
  batched, unbatched, and ``channels_last`` layouts.
"""

import copy
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import torch.nn.grad
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from mptorch.number import BinaryK, RoundMode
from mptorch.quant import (
    FusedMac,
    GemmFormats,
    QAffineFormats,
    QConv1d,
    QConv2d,
    QConv3d,
    Quant,
    SplitMac,
    binaryK_quantize,
)
from tests.markers import available_devices

_CONV_SPECS: dict[int, dict[str, Any]] = {
    1: {
        "nn_cls": nn.Conv1d,
        "q_cls": QConv1d,
        "f_conv": F.conv1d,
        "grad_in": torch.nn.grad.conv1d_input,
        "grad_w": torch.nn.grad.conv1d_weight,
        "spatial": (16,),
        "bias_dims": (0, 2),
    },
    2: {
        "nn_cls": nn.Conv2d,
        "q_cls": QConv2d,
        "f_conv": F.conv2d,
        "grad_in": torch.nn.grad.conv2d_input,
        "grad_w": torch.nn.grad.conv2d_weight,
        "spatial": (8, 8),
        "bias_dims": (0, 2, 3),
    },
    3: {
        "nn_cls": nn.Conv3d,
        "q_cls": QConv3d,
        "f_conv": F.conv3d,
        "grad_in": torch.nn.grad.conv3d_input,
        "grad_w": torch.nn.grad.conv3d_weight,
        "spatial": (6, 6, 6),
        "bias_dims": (0, 2, 3, 4),
    },
}


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("nd", [1, 2, 3], ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("bias", [True, False])
def test_qconv_tier1_exact(device, nd, bias):
    """Tier 1: with identity quantizers on every tensor, ``QConv{1,2,3}d`` matches
    vanilla ``nn.Conv{1,2,3}d`` in forward and all three gradients."""
    spec = _CONV_SPECS[nd]
    dtype = torch.float32
    formats = QAffineFormats(
        weight_quant=lambda x: x,
        input_quant=lambda x: x,
        bias_quant=lambda x: x,
        igrad_quant=lambda x: x,
        wgrad_quant=lambda x: x,
        bgrad_quant=lambda x: x,
    )
    vanilla = spec["nn_cls"](4, 8, kernel_size=3, padding=1, bias=bias, device=device, dtype=dtype)
    q_layer = spec["q_cls"](
        4, 8, kernel_size=3, padding=1, bias=bias, formats=formats, device=device, dtype=dtype
    )
    with torch.no_grad():
        q_layer.weight.copy_(vanilla.weight)
        if bias:
            assert vanilla.bias is not None and q_layer.bias is not None
            q_layer.bias.copy_(vanilla.bias)

    x_v = torch.randn(2, 4, *spec["spatial"], device=device, dtype=dtype, requires_grad=True)
    x_q = x_v.clone().detach().requires_grad_(True)

    out_v = vanilla(x_v)
    out_q = q_layer(x_q)
    assert torch.allclose(out_v, out_q, atol=1e-5), "Forward pass divergence!"

    out_v.sum().backward()
    out_q.sum().backward()

    assert x_v.grad is not None and x_q.grad is not None
    assert vanilla.weight.grad is not None and q_layer.weight.grad is not None
    assert torch.allclose(x_v.grad, x_q.grad, atol=1e-5), "Input grad divergence!"
    assert torch.allclose(vanilla.weight.grad, q_layer.weight.grad, atol=1e-5), (
        "Weight grad divergence!"
    )
    if bias:
        assert vanilla.bias is not None and vanilla.bias.grad is not None
        assert q_layer.bias is not None and q_layer.bias.grad is not None
        assert torch.allclose(vanilla.bias.grad, q_layer.bias.grad, atol=1e-5), (
            "Bias grad divergence!"
        )


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("grad", [True, False])
def test_qconv_depthwise_3x3_is_exact(device, grad):
    """
    Tier 1, word for word, on the convolution for which an ARM CPU has an
    inference-only kernel (3x3, depthwise, stride 1, float32: PyTorch's
    Winograd kernel, run only on a call not recorded for backward): with
    nothing rounded, ``QConv2d`` returns ``nn.Conv2d``'s output, training and
    under ``no_grad``, and its gradients.
    """
    torch.manual_seed(0)
    vanilla = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False, device=device)
    q_layer = QConv2d.from_float(vanilla, QAffineFormats())
    x = torch.randn(2, 16, 6, 6, device=device)
    results = []
    for layer in (vanilla, q_layer):
        x_l = x.clone().requires_grad_(grad)
        vanilla.weight.grad = None
        with torch.set_grad_enabled(grad):
            out = layer(x_l)
        if grad:
            out.backward(torch.ones_like(out))
            assert x_l.grad is not None and vanilla.weight.grad is not None
            results.append((out, x_l.grad, vanilla.weight.grad))
        else:
            results.append((out,))
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)


class _ConvCalls(TorchDispatchMode):
    """Whether each ``aten.convolution`` call is recorded for backward."""

    def __init__(self):
        super().__init__()
        self.recorded = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.convolution.default:
            operands = [t for t in args[:3] if t is not None]
            recorded = torch.is_grad_enabled() and any(t.requires_grad for t in operands)
            self.recorded.append(recorded)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("nd", [1, 2, 3], ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("input_grad", [True, False])
@pytest.mark.parametrize("weight_grad", [True, False])
def test_qconv_calls_the_convolution_nn_conv_calls(nd, grad, input_grad, weight_grad):
    """With nothing rounded each layer hands ``aten.convolution`` a call recorded
    for backward iff ``nn.Conv*d`` does."""
    spec = _CONV_SPECS[nd]
    vanilla = spec["nn_cls"](8, 8, 3, padding=1, groups=8)
    vanilla.requires_grad_(weight_grad)
    q_layer = spec["q_cls"].from_float(vanilla, QAffineFormats())
    x = torch.randn(2, 8, *[4] * nd, requires_grad=input_grad)
    seen = []
    for layer in (vanilla, q_layer):
        with torch.set_grad_enabled(grad), _ConvCalls() as calls:
            layer(x)
        seen.append(calls.recorded)
    assert seen[0] == seen[1] == [grad and (input_grad or weight_grad)]


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("nd", [1, 2, 3], ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_qconv_tier2_statistical(device, nd, dtype, bias):
    """Tier 2: with a real K=8, P=4 quantizer on every tensor, outputs and
    gradients stay close to the vanilla layer in cosine similarity."""
    spec = _CONV_SPECS[nd]

    def quant_fn(x):
        return binaryK_quantize(x, K=8, P=4, rounding_mode=RoundMode.RNE)

    formats = QAffineFormats(
        weight_quant=quant_fn,
        input_quant=quant_fn,
        bias_quant=quant_fn,
        igrad_quant=quant_fn,
        wgrad_quant=quant_fn,
        bgrad_quant=quant_fn,
    )
    vanilla = spec["nn_cls"](4, 8, kernel_size=3, padding=1, bias=bias, device=device, dtype=dtype)
    q_layer = spec["q_cls"](
        4, 8, kernel_size=3, padding=1, bias=bias, formats=formats, device=device, dtype=dtype
    )
    with torch.no_grad():
        q_layer.weight.copy_(vanilla.weight)
        if bias:
            assert vanilla.bias is not None and q_layer.bias is not None
            q_layer.bias.copy_(vanilla.bias)

    x_v = torch.randn(2, 4, *spec["spatial"], device=device, dtype=dtype, requires_grad=True)
    x_q = x_v.clone().detach().requires_grad_(True)

    out_v = vanilla(x_v)
    out_q = q_layer(x_q)
    cos_sim_out = F.cosine_similarity(
        out_v.flatten().float(), out_q.flatten().float(), dim=0
    ).item()
    assert cos_sim_out > 0.85, f"Forward Cosine Sim too low: {cos_sim_out}"

    g_out = torch.randn_like(out_v)
    out_v.backward(g_out)
    out_q.backward(g_out)

    assert x_v.grad is not None and x_q.grad is not None
    assert vanilla.weight.grad is not None and q_layer.weight.grad is not None
    cos_sim_igrad = F.cosine_similarity(
        x_v.grad.flatten().float(), x_q.grad.flatten().float(), dim=0
    ).item()
    cos_sim_wgrad = F.cosine_similarity(
        vanilla.weight.grad.flatten().float(), q_layer.weight.grad.flatten().float(), dim=0
    ).item()
    assert cos_sim_igrad > 0.80, f"Input Grad Cosine Sim too low: {cos_sim_igrad}"
    assert cos_sim_wgrad > 0.80, f"Weight Grad Cosine Sim too low: {cos_sim_wgrad}"


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("nd", [1, 2, 3], ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_qconv_tier3_manual_baseline(device, nd, dtype, bias):
    """Tier 3: hand-written ``F.conv*d`` forward and ``torch.nn.grad`` backward
    match ``QConv{1,2,3}d``."""
    spec = _CONV_SPECS[nd]

    def quant_fn(x):
        return binaryK_quantize(x, K=8, P=4, rounding_mode=RoundMode.RNE)

    formats = QAffineFormats(
        weight_quant=quant_fn,
        input_quant=quant_fn,
        bias_quant=quant_fn,
        igrad_quant=quant_fn,
        wgrad_quant=quant_fn,
        bgrad_quant=quant_fn,
    )
    q_layer = spec["q_cls"](
        4, 8, kernel_size=3, padding=1, bias=bias, formats=formats, device=device, dtype=dtype
    )
    w = q_layer.weight.clone().detach().requires_grad_(True)
    b = q_layer.bias.clone().detach().requires_grad_(True) if bias else None
    x_man = torch.randn(2, 4, *spec["spatial"], device=device, dtype=dtype, requires_grad=True)
    x_q_layer = x_man.clone().detach().requires_grad_(True)

    with torch.no_grad():
        qw = quant_fn(w)
        qx = quant_fn(x_man)
        qb = quant_fn(b) if bias else None
    out_man = spec["f_conv"](
        qx,
        qw,
        qb,
        stride=q_layer.stride,
        padding=q_layer.padding,
        dilation=q_layer.dilation,
        groups=q_layer.groups,
    )
    out_layer = q_layer(x_q_layer)
    assert torch.all(out_man == out_layer), "Manual Forward divergence!"

    g_out = torch.randn_like(out_man)
    q_igrad_out = quant_fn(g_out)
    q_wgrad_out = quant_fn(g_out)
    q_bgrad_out = quant_fn(g_out) if bias else None

    igrad_man = spec["grad_in"](
        qx.shape,
        qw,
        q_igrad_out,
        stride=q_layer.stride,
        padding=q_layer.padding,
        dilation=q_layer.dilation,
        groups=q_layer.groups,
    )
    wgrad_man = spec["grad_w"](
        qx,
        qw.shape,
        q_wgrad_out,
        stride=q_layer.stride,
        padding=q_layer.padding,
        dilation=q_layer.dilation,
        groups=q_layer.groups,
    )
    bgrad_man = q_bgrad_out.sum(dim=spec["bias_dims"]) if bias and q_bgrad_out is not None else None

    out_layer.backward(g_out)

    assert x_q_layer.grad is not None and q_layer.weight.grad is not None
    assert torch.allclose(x_q_layer.grad.detach(), igrad_man.detach(), atol=1e-3, rtol=1e-3), (
        "Manual Input Grad divergence!"
    )
    assert torch.allclose(q_layer.weight.grad.detach(), wgrad_man.detach(), atol=1e-3, rtol=1e-3), (
        "Manual Weight Grad divergence!"
    )
    if bias:
        assert q_layer.bias is not None and q_layer.bias.grad is not None and bgrad_man is not None
        assert torch.allclose(
            q_layer.bias.grad.detach(), bgrad_man.detach(), atol=1e-3, rtol=1e-3
        ), "Manual Bias Grad divergence!"


# --- Per-pass MACs and output_quant --------------------------------------------

_FWD_MAC = SplitMac(BinaryK(8, 4), BinaryK(16, 11))
_IGRAD_MAC = FusedMac(BinaryK(12, 7))
_WGRAD_MAC = SplitMac(BinaryK(8, 5), BinaryK(10, 5))
_OUT_QUANT = Quant(BinaryK(8, 3))


def _step(layer, x, grad_seed=3):
    x = x.detach().clone().requires_grad_()
    layer.zero_grad(set_to_none=True)
    out = layer(x)
    torch.manual_seed(grad_seed)
    out.backward(torch.randn(out.shape, dtype=out.dtype).to(out.device))
    grads = {"input": x.grad}
    grads.update({n: p.grad for n, p in layer.named_parameters()})
    return out.detach(), grads


@pytest.mark.parametrize("device", available_devices)
def test_conv_runs_one_mac_per_pass(device):
    """A convolution with distinct ``fwd_mac``, ``igrad_mac``, and ``wgrad_mac``
    matches three single-mac layers pass for pass."""

    def make(gf: GemmFormats):
        torch.manual_seed(0)
        return QConv2d(3, 4, 3, stride=2, padding=1, formats=gf.conv()).to(device)

    x = torch.randn(2, 3, 9, 9, device=device)
    out, grads = _step(
        make(GemmFormats(fwd_mac=_FWD_MAC, igrad_mac=_IGRAD_MAC, wgrad_mac=_WGRAD_MAC)), x
    )
    out_f, grads_f = _step(make(GemmFormats.uniform(_FWD_MAC)), x)
    _, grads_i = _step(make(GemmFormats.uniform(_IGRAD_MAC)), x)
    _, grads_w = _step(make(GemmFormats.uniform(_WGRAD_MAC)), x)
    assert torch.equal(out, out_f)
    assert torch.equal(grads["input"], grads_i["input"])
    assert torch.equal(grads["weight"], grads_w["weight"])
    assert torch.equal(grads["bias"], grads_f["bias"])
    assert not torch.equal(grads_f["input"], grads_i["input"])
    assert not torch.equal(grads_f["weight"], grads_w["weight"])


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "hooks,layout",
    [(h, layout) for h in (False, True) for layout in ("batched", "unbatched", "channels_last")],
    ids=lambda v: ("mac" if v else "plain") if isinstance(v, bool) else v,
)
def test_conv_output_rounding(device, hooks, layout):
    """``output_quant`` rounds the forward result straight-through across
    batched, unbatched, and non-contiguous ``channels_last`` layouts."""
    base_gf = GemmFormats.uniform(_FWD_MAC) if hooks else GemmFormats()
    rounded_gf = GemmFormats(
        fwd_mac=_FWD_MAC if hooks else None,
        igrad_mac=_FWD_MAC if hooks else None,
        wgrad_mac=_FWD_MAC if hooks else None,
        output_quant=_OUT_QUANT,
    )
    torch.manual_seed(0)
    if layout == "unbatched":
        plain, x = QConv1d(3, 4, 3, padding=1, formats=base_gf.conv()), torch.randn(3, 11)
    else:
        plain, x = QConv2d(3, 4, 3, padding=1, formats=base_gf.conv()), torch.randn(2, 3, 7, 7)
    plain, x = plain.to(device), x.to(device)
    if layout == "channels_last":
        plain = plain.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    rounded = copy.deepcopy(plain)
    rounded.formats = rounded_gf.conv()

    got, got_grads = _step(rounded, x)
    want, want_grads = _step(plain, x)
    assert torch.equal(got, _OUT_QUANT(want))
    assert not torch.equal(got, want)
    for name, g in want_grads.items():
        assert torch.equal(got_grads[name], g), name
