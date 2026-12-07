"""OCP floating-point quantization: ocp_quantize, ocp_quantize_, Quant, and ScaledQuant."""

import torch

from mptorch import OCP_E2M1, OFP8_E4M3, OFP8_E5M2, RoundMode, SaturationMode
from mptorch.quant import Quant, ScaledQuant, ocp_quantize, ocp_quantize_

torch.manual_seed(0)
torch.set_printoptions(precision=5)

x = torch.tensor([-1e-9, -1.3, 0.15, 1.3, 3.14159, 500.0])
print("x                ", x)
print("OFP8_E4M3 (Quant)", Quant(OFP8_E4M3)(x))
print("OFP8_E5M2 (Quant)", Quant(OFP8_E5M2)(x))
print("OCP_E2M1  (Quant)", Quant(OCP_E2M1)(x))

# Flat function matches Quant(OFP8_E4M3) bit for bit (including -0.0).
flat = ocp_quantize(
    x,
    man_bits=3,
    exp_bits=4,
    bias=7,
    reserved_codes=1,
    saturation_mode=SaturationMode.SAT_FINITE,
    preserve_neg_zero=True,
)
print(
    "\nQuant == ocp_quantize:",
    torch.equal(Quant(OFP8_E4M3)(x).view(torch.int32), flat.view(torch.int32)),
)

# In-place twin writes over its input and returns it.
y = x.clone()
out = ocp_quantize_(
    y,
    man_bits=3,
    exp_bits=4,
    bias=7,
    reserved_codes=1,
    saturation_mode=SaturationMode.SAT_FINITE,
    preserve_neg_zero=True,
)
print("in place:            ", out is y, torch.equal(y.view(torch.int32), flat.view(torch.int32)))

# Stochastic rounding with prng_bits override, and ScaledQuant using OFP8_E4M3's max_finite=448.
q_sr = Quant(OFP8_E4M3, RoundMode.SR, prng_bits=8)
print("SR (prng_bits=8):    ", q_sr(x))

tiny_grad = torch.randn(4096) * 1e-5
q_plain = Quant(OFP8_E4M3)(tiny_grad)
q_scaled = ScaledQuant(OFP8_E4M3)(tiny_grad)
print(
    f"\ntiny grad zeros: plain {(q_plain == 0).float().mean():.1%}, "
    f"ScaledQuant(OFP8_E4M3) {(q_scaled == 0).float().mean():.1%}"
)

# CPU and CUDA match bit for bit in all deterministic modes.
if torch.cuda.is_available():
    xc = torch.randn(1 << 16) * 4
    modes = [m for m in RoundMode if not m.is_stochastic]
    same = all(
        torch.equal(
            Quant(OFP8_E4M3, m)(xc).view(torch.int32),
            Quant(OFP8_E4M3, m)(xc.cuda()).cpu().view(torch.int32),
        )
        for m in modes
    )
    print("CPU == CUDA across all deterministic modes:", same)
