"""OCPFloat: exact OCP OFP8 rev 1.0 and MX v1.0 floating-point formats."""

import torch

from mptorch import (
    E4M3,
    E5M2,
    OCP_E2M1,
    OCP_E2M3,
    OCP_E3M2,
    OFP8_E4M3,
    OFP8_E5M2,
)
from mptorch.quant import Quant

presets = [
    ("OFP8_E4M3", OFP8_E4M3),
    ("OFP8_E5M2", OFP8_E5M2),
    ("OCP_E2M3", OCP_E2M3),
    ("OCP_E3M2", OCP_E3M2),
    ("OCP_E2M1", OCP_E2M1),
]

for name, fmt in presets:
    print(
        f"{name:<10} man={fmt.man_bits} exp={fmt.exp_bits} bias={fmt.bias:<2} "
        f"reserved={fmt.reserved_codes} sat={fmt.saturation.name:<10} "
        f"max_finite={fmt.max_finite:g}"
    )

# Boundary differences from IEEE P3109 BinaryK (E4M3 / E5M2):
# - OFP8_E4M3 clamps overflow to 448 (no Inf) and preserves -0.0;
#   P3109 E4M3 overflows to +inf under default SAT_NONE and returns +0.0.
# - OFP8_E5M2 reserves the whole top exponent field (max 57344, overflow -> inf);
#   P3109 E5M2 extends one binade further (up to 98304).
probe_e4m3 = torch.tensor([-1e-9, 448.0, 500.0, float("inf")])
probe_e5m2 = torch.tensor([-1e-9, 57344.0, 65536.0, float("inf")])

y_ocp4 = Quant(OFP8_E4M3)(probe_e4m3)
y_p3109_4 = Quant(E4M3)(probe_e4m3)
print("\nOFP8_E4M3:", y_ocp4.tolist(), "neg_zero:", torch.signbit(y_ocp4[0]).item())
print("E4M3     :", y_p3109_4.tolist(), "neg_zero:", torch.signbit(y_p3109_4[0]).item())

y_ocp5 = Quant(OFP8_E5M2)(probe_e5m2)
y_p3109_5 = Quant(E5M2)(probe_e5m2)
print("OFP8_E5M2:", y_ocp5.tolist(), "neg_zero:", torch.signbit(y_ocp5[0]).item())
print("E5M2     :", y_p3109_5.tolist(), "neg_zero:", torch.signbit(y_p3109_5[0]).item())

# Exact bit-for-bit match against PyTorch's native float8 dtypes (including -0.0).
vals = torch.tensor([-1e-9, -0.0, 0.0, 0.1, 1.3, 448.0, 500.0, 57344.0, 65536.0])
ref4 = vals.to(torch.float8_e4m3fn).float()
ref5 = vals.to(torch.float8_e5m2).float()
got4 = Quant(OFP8_E4M3)(vals)
got5 = Quant(OFP8_E5M2)(vals)
print(
    "\nExact bit match vs torch.float8_e4m3fn:",
    torch.equal(got4.view(torch.int32), ref4.view(torch.int32)),
)
print(
    "Exact bit match vs torch.float8_e5m2  :",
    torch.equal(got5.view(torch.int32), ref5.view(torch.int32)),
)
