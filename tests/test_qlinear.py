"""
``QLinear`` against ``nn.Linear`` and against a hand-written baseline.

The three tiers every layer test module follows. Tier 1 (exact): identity
quantizers, and the quantized layer must match the vanilla layer's forward
and backward to within float32 noise, which validates the autograd plumbing
(the custom Function, its saved tensors, the bias handling) with no numerics
in the way. Tier 2 (statistical): real ``binaryK_quantize`` quantizers on
every tensor, and the outputs and gradients must stay close to the vanilla
layer's in cosine similarity, over float32, float16 and bfloat16. Tier 3
(manual baseline): the expected result is recomputed by hand from the
formats' own quantizers and the plain ``F.linear`` and matmul spellings of
the backward, so the layer must quantize exactly the tensors it claims to,
where it claims to, and nowhere else. A last case runs the layer over the
custom-arithmetic GEMM hooks that ``binaryK_gemm_formats`` installs,
including an input with extra leading dimensions.
"""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mptorch.number import BinaryK, RoundMode, SuperFP
from mptorch.quant import (
    FusedMac,
    GemmFormats,
    QAffineFormats,
    QLinear,
    QMatmul,
    Quant,
    SplitMac,
    binaryK_gemm_formats,
    binaryK_gemm_formats_fma,
    binaryK_quantize,
    superfp_gemm_formats,
)
from tests.markers import available_devices


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("bias", [True, False])
def test_qlinear_tier1_exact(device, bias):
    """
    Tier 1: with identity quantizers on every tensor, ``QLinear`` matches a
    vanilla ``nn.Linear`` in forward and in all three gradients, so any
    divergence is in the autograd plumbing rather than in a format.
    """
    dtype = torch.float32
    # Identity lambdas rather than a wide binaryK format: the point is that
    # the graph is the native one, with no rounding at all in the way. Tier 3
    # is where binaryK_quantize proves the arithmetic.

    formats = QAffineFormats(
        weight_quant=lambda x: x,
        input_quant=lambda x: x,
        bias_quant=lambda x: x,
        igrad_quant=lambda x: x,
        wgrad_quant=lambda x: x,
        bgrad_quant=lambda x: x,
    )

    vanilla = nn.Linear(32, 16, bias=bias, device=device, dtype=dtype)
    q_layer = QLinear(32, 16, bias=bias, formats=formats, device=device, dtype=dtype)

    with torch.no_grad():
        q_layer.weight.copy_(vanilla.weight)
        if bias:
            q_layer.bias.copy_(vanilla.bias)

    x_v = torch.randn(8, 32, device=device, dtype=dtype, requires_grad=True)
    x_q = x_v.clone().detach().requires_grad_(True)

    out_v = vanilla(x_v)
    out_q = q_layer(x_q)

    assert torch.allclose(out_v, out_q, atol=1e-6), "Forward pass divergence!"

    loss_v = out_v.sum()
    loss_q = out_q.sum()

    loss_v.backward()
    loss_q.backward()

    assert x_v.grad is not None
    assert x_q.grad is not None
    assert vanilla.weight.grad is not None
    assert q_layer.weight.grad is not None
    assert torch.allclose(x_v.grad, x_q.grad, atol=1e-6), "Input grad divergence!"
    assert torch.allclose(
        vanilla.weight.grad,
        q_layer.weight.grad,
        atol=1e-6,
    ), "Weight grad divergence!"
    if bias:
        assert vanilla.bias is not None and vanilla.bias.grad is not None
        assert q_layer.bias is not None and q_layer.bias.grad is not None
        assert torch.allclose(
            vanilla.bias.grad,
            q_layer.bias.grad,
            atol=1e-6,
        ), "Bias grad divergence!"


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_qlinear_tier2_statistical(device, dtype, bias):
    """
    Tier 2: with a real K=8, P=4 quantizer on every tensor, the forward output
    and both gradients stay close to the vanilla layer's in cosine similarity
    (a bound that tolerates the format's rounding but not a wrong tensor or a
    dropped path), for float32, float16 and bfloat16 parameters.
    """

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

    vanilla = nn.Linear(32, 16, bias=bias, device=device, dtype=dtype)
    q_layer = QLinear(32, 16, bias=bias, formats=formats, device=device, dtype=dtype)

    with torch.no_grad():
        q_layer.weight.copy_(vanilla.weight)
        if bias:
            q_layer.bias.copy_(vanilla.bias)

    x_v = torch.randn(8, 32, device=device, dtype=dtype, requires_grad=True)
    x_q = x_v.clone().detach().requires_grad_(True)

    out_v = vanilla(x_v)
    out_q = q_layer(x_q)

    # Cosine similarity is computed in float32 whatever the layer's dtype.
    cos_sim_out = F.cosine_similarity(
        out_v.flatten().float(), out_q.flatten().float(), dim=0
    ).item()
    assert cos_sim_out > 0.90, f"Forward Cosine Sim too low: {cos_sim_out}"

    g_out = torch.randn_like(out_v)

    out_v.backward(g_out)
    out_q.backward(g_out)

    assert x_v.grad is not None
    assert x_q.grad is not None
    assert vanilla.weight.grad is not None
    assert q_layer.weight.grad is not None

    cos_sim_igrad = F.cosine_similarity(
        x_v.grad.flatten().float(), x_q.grad.flatten().float(), dim=0
    ).item()
    cos_sim_wgrad = F.cosine_similarity(
        vanilla.weight.grad.flatten().float(),
        q_layer.weight.grad.flatten().float(),
        dim=0,
    ).item()

    assert cos_sim_igrad > 0.85, f"Input Grad Cosine Sim too low: {cos_sim_igrad}"
    assert cos_sim_wgrad > 0.85, f"Weight Grad Cosine Sim too low: {cos_sim_wgrad}"


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_qlinear_tier3_manual_baseline(device, dtype, bias):
    """
    Tier 3: the layer computes exactly what a hand-written script does with
    the same quantizers, ``F.linear`` for the forward and plain matmuls for
    the two gradients, so the custom Function quantizes exactly the tensors
    it claims to, forward and backward, and nothing else.
    """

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

    q_layer = QLinear(32, 16, bias=bias, formats=formats, device=device, dtype=dtype)

    # The manual baseline, on detached copies of the layer's parameters.
    w = q_layer.weight.clone().detach().requires_grad_(True)
    b = q_layer.bias.clone().detach().requires_grad_(True) if bias else None
    x_man = torch.randn(8, 32, device=device, dtype=dtype, requires_grad=True)
    x_q_layer = x_man.clone().detach().requires_grad_(True)

    # Under no_grad because these quantize tensors that require grad and then
    # read only the values: nothing backprops through the quantizer here, and
    # the raw quantize ops raise on a requires_grad operand under grad mode
    # rather than hand back a tensor whose gradient would silently vanish
    # (csrc/autograd_ops.cpp).
    with torch.no_grad():
        qw = quant_fn(w)
        qx = quant_fn(x_man)
        qb = quant_fn(b) if bias else None
    out_man = F.linear(qx, qw, qb)

    out_layer = q_layer(x_q_layer)

    # The forward must be bit-identical: same quantized operands, same op.
    assert torch.all(out_man == out_layer), "Manual Forward divergence!"

    g_out = torch.randn_like(out_man)

    q_igrad_out = quant_fn(g_out)
    q_wgrad_out = quant_fn(g_out)
    q_bgrad_out = quant_fn(g_out) if bias else None

    igrad_man = q_igrad_out.matmul(qw)
    wgrad_man = q_wgrad_out.t().matmul(qx)
    if bias:
        assert q_bgrad_out is not None
        bgrad_man = q_bgrad_out.sum(0)

    out_layer.backward(g_out)

    # The gradients are held to a small tolerance rather than to equality, a
    # margin for torch reducing two spellings of the same product in a
    # different order. A quantizer applied to the wrong tensor, or skipped,
    # moves a K=8, P=4 result far beyond 1e-5.
    assert x_q_layer.grad is not None
    assert q_layer.weight.grad is not None
    assert torch.allclose(x_q_layer.grad.detach(), igrad_man.detach(), atol=1e-5), (
        "Manual Input Grad divergence!"
    )
    assert torch.allclose(q_layer.weight.grad.detach(), wgrad_man.detach(), atol=1e-5), (
        "Manual Weight Grad divergence!"
    )
    if bias:
        assert q_layer.bias is not None
        assert q_layer.bias.grad is not None
        assert torch.allclose(q_layer.bias.grad.detach(), bgrad_man.detach(), atol=1e-5), (
            "Manual Bias Grad divergence!"
        )


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("input_shape", [(8, 32), (4, 3, 32)])
def test_qlinear_gemm_formats_end_to_end(device, bias, input_shape):
    """
    ``binaryK_gemm_formats`` (mptorch/quant/factories/linear.py) wires the custom GEMM
    into the ``fwd_math``, ``bwd_igrad_math`` and ``bwd_wgrad_math`` hooks:
    with a near-identity format the forward tracks a vanilla ``nn.Linear``,
    and the backward produces finite, correctly shaped gradients, including
    for an input with an extra leading dimension, which the hooks flatten
    into the row dimension before the GEMM and restore afterwards.
    """
    dtype = torch.float32
    formats = binaryK_gemm_formats(mul_K=33, mul_P=24)

    vanilla = nn.Linear(32, 16, bias=bias, device=device, dtype=dtype)
    q_layer = QLinear(32, 16, bias=bias, formats=formats, device=device, dtype=dtype)

    with torch.no_grad():
        q_layer.weight.copy_(vanilla.weight)
        if bias:
            q_layer.bias.copy_(vanilla.bias)

    x_v = torch.randn(*input_shape, device=device, dtype=dtype, requires_grad=True)
    x_q = x_v.clone().detach().requires_grad_(True)

    out_v = vanilla(x_v)
    out_q = q_layer(x_q)

    assert out_q.shape == out_v.shape
    assert torch.allclose(out_v, out_q, atol=1e-4, rtol=1e-4), "Forward pass divergence!"

    g_out = torch.randn_like(out_v)
    out_v.backward(g_out)
    out_q.backward(g_out)

    assert x_v.grad is not None
    assert x_q.grad is not None and torch.isfinite(x_q.grad).all()
    assert x_q.grad.shape == x_v.grad.shape
    assert torch.allclose(x_v.grad, x_q.grad, atol=1e-3, rtol=1e-3), "Input grad divergence!"

    assert vanilla.weight.grad is not None
    assert q_layer.weight.grad is not None and torch.isfinite(q_layer.weight.grad).all()
    assert torch.allclose(vanilla.weight.grad, q_layer.weight.grad, atol=1e-3, rtol=1e-3), (
        "Weight grad divergence!"
    )
    if bias:
        assert vanilla.bias is not None and vanilla.bias.grad is not None
        assert q_layer.bias is not None and q_layer.bias.grad is not None
        assert torch.allclose(vanilla.bias.grad, q_layer.bias.grad, atol=1e-4), (
            "Bias grad divergence!"
        )


# --- Per-pass MACs and output_quant --------------------------------------------

_FWD_MAC = SplitMac(BinaryK(8, 4), BinaryK(16, 11))
_IGRAD_MAC = FusedMac(BinaryK(12, 7))
_WGRAD_MAC = SplitMac(BinaryK(8, 5), BinaryK(10, 5))
_OUT_QUANT = Quant(BinaryK(8, 3))


def _pass_step(layer, *inputs, grad_seed=3):
    inputs = [x.detach().clone().requires_grad_() for x in inputs]
    layer.zero_grad(set_to_none=True)
    out = layer(*inputs)
    torch.manual_seed(grad_seed)
    out.backward(torch.randn(out.shape, dtype=out.dtype).to(out.device))
    grads = {f"input{i}": x.grad for i, x in enumerate(inputs)}
    grads.update({n.removeprefix("_orig_mod."): p.grad for n, p in layer.named_parameters()})
    return out.detach(), grads


def _held_to_unrounded(rounded, plain, inputs, out_q=_OUT_QUANT):
    got, got_grads = _pass_step(rounded, *inputs)
    want, want_grads = _pass_step(plain, *inputs)
    assert torch.equal(got, out_q(want))
    assert not torch.equal(got, want)
    for name, g in want_grads.items():
        assert torch.equal(got_grads[name], g), name


@pytest.mark.parametrize("device", available_devices)
def test_linear_runs_one_mac_per_pass(device):
    """A ``QLinear`` with distinct ``fwd_mac``, ``igrad_mac``, and ``wgrad_mac``
    matches three single-mac layers pass for pass; omitted grad macs fall back
    to PyTorch while ``GemmFormats.uniform`` applies one mac to all passes."""

    def make(gf: GemmFormats):
        torch.manual_seed(0)
        return QLinear(16, 8, formats=gf.affine()).to(device)

    x = torch.randn(2, 5, 16, device=device)
    out, grads = _pass_step(
        make(GemmFormats(fwd_mac=_FWD_MAC, igrad_mac=_IGRAD_MAC, wgrad_mac=_WGRAD_MAC)), x
    )
    out_f, grads_f = _pass_step(make(GemmFormats.uniform(_FWD_MAC)), x)
    _, grads_i = _pass_step(make(GemmFormats.uniform(_IGRAD_MAC)), x)
    _, grads_w = _pass_step(make(GemmFormats.uniform(_WGRAD_MAC)), x)
    assert torch.equal(out, out_f)
    assert torch.equal(grads["input0"], grads_i["input0"])
    assert torch.equal(grads["weight"], grads_w["weight"])
    assert torch.equal(grads["bias"], grads_f["bias"])
    assert not torch.equal(grads_f["input0"], grads_i["input0"])
    assert not torch.equal(grads_f["weight"], grads_w["weight"])

    # GemmFormats.uniform(mac) equals passing the same mac to all three passes.
    got = _pass_step(make(GemmFormats.uniform(_FWD_MAC)), x)
    want = _pass_step(
        make(GemmFormats(fwd_mac=_FWD_MAC, igrad_mac=_FWD_MAC, wgrad_mac=_FWD_MAC)), x
    )
    assert torch.equal(got[0], want[0])
    for name in want[1]:
        assert torch.equal(got[1][name], want[1][name]), name


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "factory,mac",
    [
        pytest.param(
            lambda: binaryK_gemm_formats(mul_K=8, mul_P=4, acc_K=16, acc_P=11),
            SplitMac(BinaryK(8, 4), BinaryK(16, 11)),
            id="binaryK",
        ),
        pytest.param(
            lambda: binaryK_gemm_formats_fma(fma_K=12, fma_P=7),
            FusedMac(BinaryK(12, 7)),
            id="binaryK_fma",
        ),
        pytest.param(
            lambda: superfp_gemm_formats(
                3, 4, 1, 7, acc_man_bits=7, acc_exp_bits=5, acc_normal_binades=8, acc_bias=15
            ),
            SplitMac(SuperFP(3, 4, 1, 7), SuperFP(7, 5, 8, 15)),
            id="superfp",
        ),
    ],
)
def test_a_single_mac_factory_runs_its_mac_in_every_pass(device, factory, mac):
    """A flat factory given one mac runs it in the forward and in both
    gradient passes, as the three-pass spelling does."""

    def make(formats):
        torch.manual_seed(0)
        return QLinear(16, 8, formats=formats).to(device)

    x = torch.randn(2, 5, 16, device=device)
    got = _pass_step(make(factory()), x)
    want = _pass_step(make(GemmFormats(fwd_mac=mac, igrad_mac=mac, wgrad_mac=mac).affine()), x)
    assert torch.equal(got[0], want[0])
    for name in want[1]:
        assert torch.equal(got[1][name], want[1][name]), name
    # the gradient passes do round: PyTorch's arithmetic there gives other words
    plain = _pass_step(make(GemmFormats(fwd_mac=mac).affine()), x)
    assert not torch.equal(got[1]["input0"], plain[1]["input0"])
    assert not torch.equal(got[1]["weight"], plain[1]["weight"])


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("hooks", [False, True], ids=["plain", "mac"])
def test_linear_and_matmul_output_rounding(device, hooks):
    """``GemmFormats.output_quant`` rounds the forward result straight-through
    for both ``QLinear`` and ``QMatmul``, with or without custom MAC hooks."""
    base_gf = GemmFormats.uniform(_FWD_MAC) if hooks else GemmFormats()
    rounded_gf = GemmFormats(
        fwd_mac=_FWD_MAC if hooks else None,
        igrad_mac=_FWD_MAC if hooks else None,
        wgrad_mac=_FWD_MAC if hooks else None,
        output_quant=_OUT_QUANT,
    )
    torch.manual_seed(0)
    plain = QLinear(16, 8, formats=base_gf.affine()).to(device)
    rounded = copy.deepcopy(plain)
    rounded.formats = rounded_gf.affine()
    _held_to_unrounded(rounded, plain, [torch.randn(2, 5, 16, device=device)])

    plain_mm = QMatmul(base_gf.matmul())
    rounded_mm = QMatmul(rounded_gf.matmul())
    a, b = torch.randn(3, 4, 16, device=device), torch.randn(16, 5, device=device)
    _held_to_unrounded(rounded_mm, plain_mm, [a, b])


def test_widening_and_compiled_output_rounding():
    """A widening-carrier ``output_quant`` runs out-of-place, and an in-place
    ``output_quant`` functionalizes cleanly under ``torch.compile``."""
    wide_out = Quant(BinaryK(8, 3), carrier=torch.float64)
    torch.manual_seed(0)
    plain = QLinear(16, 8, formats=GemmFormats.uniform(_FWD_MAC).affine())
    rounded = copy.deepcopy(plain)
    rounded.formats = GemmFormats(
        fwd_mac=_FWD_MAC, igrad_mac=_FWD_MAC, wgrad_mac=_FWD_MAC, output_quant=wide_out
    ).affine()
    _held_to_unrounded(rounded, plain, [torch.randn(4, 16)], out_q=wide_out)

    rounded_in = copy.deepcopy(plain)
    rounded_in.formats = GemmFormats(
        fwd_mac=_FWD_MAC, igrad_mac=_FWD_MAC, wgrad_mac=_FWD_MAC, output_quant=_OUT_QUANT
    ).affine()
    torch._dynamo.reset()
    compiled = torch.compile(copy.deepcopy(rounded_in), backend="aot_eager", fullgraph=True)
    x = torch.randn(4, 16)
    got, got_grads = _pass_step(compiled, x)
    want, want_grads = _pass_step(rounded_in, x)
    assert torch.equal(got, want)
    for name, g in want_grads.items():
        assert torch.equal(got_grads[name], g), name


@pytest.mark.parametrize("device", available_devices)
def test_stochastic_output_rounding_draws_once(device):
    """Under SR, ``output_quant`` draws once from the RNG, matching calling the
    quantizer on the unrounded layer's output."""
    out_q = Quant(BinaryK(8, 3, prng_bits=8), RoundMode.SR)
    torch.manual_seed(0)
    plain = QLinear(16, 8, formats=GemmFormats.uniform(_FWD_MAC).affine()).to(device)
    rounded = copy.deepcopy(plain)
    rounded.formats = GemmFormats(
        fwd_mac=_FWD_MAC, igrad_mac=_FWD_MAC, wgrad_mac=_FWD_MAC, output_quant=out_q
    ).affine()
    x = torch.randn(6, 16, device=device)
    with torch.no_grad():
        torch.manual_seed(11)
        got = rounded(x)
        after = torch.get_rng_state()
        torch.manual_seed(11)
        want = out_q(plain(x))
    assert torch.equal(got, want)
    assert torch.equal(after, torch.get_rng_state())
