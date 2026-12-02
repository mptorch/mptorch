"""What happens at the two ends of the range: subnormals and saturation."""

import torch

from mptorch import BinaryK, Domain, RoundMode, SaturationMode, SubnormalsMode
from mptorch.quant import Quant

torch.set_printoptions(precision=6, sci_mode=False)

# Small values, in E4M3's layout (bias 7): the smallest normal is 2**-6. Under
# EXTENDED_NORMALS the binade below it holds normals as well, but its
# mantissa-zero code is still the zero -- so 2**-7 is not one of them, and
# that binade starts at 1.125 * 2**-7.
small = torch.tensor([2.0**-5, 2.0**-6, 2.0**-7, 2.0**-8, 2.0**-9, 2.0**-10])
print("input               ", small.tolist())
for mode in SubnormalsMode:
    q = Quant(BinaryK(8, 4, bias=7, subnormals=mode))
    print(f"{mode.name:<20}", q(small).tolist())

# Large values, same layout: the top code, 480, is a number in the finite
# domain (SAT_FINITE's default) and infinity in the extended one (the other
# two modes' default), whose largest finite value is 448. Each mode in its
# default domain, then SatFinite in the extended domain and SatNone in the
# finite domain.
large = torch.tensor([448.0, 480.0, 500.0, 1e6, float("inf"), -float("inf"), float("nan")])
print("\ninput               ", large.tolist())
for mode in SaturationMode:
    q = Quant(BinaryK(8, 4, bias=7, saturation=mode))
    print(f"{mode.name:<20}", q(large).tolist())
q = Quant(BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE, domain=Domain.EXTENDED))
print(f"{'SAT_FINITE, extended':<20}", q(large).tolist())
q = Quant(BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_NONE, domain=Domain.FINITE))
print(f"{'SAT_NONE, finite':<20}", q(large).tolist())

# Under SAT_NONE a value rounded toward zero stops at the largest finite value, as
# in IEEE 754 and P3109's interim report v4.1, while an infinite input stays one.
q = Quant(BinaryK(8, 4, bias=7), RoundMode.RZ)
print(f"{'SAT_NONE, RZ':<20}", q(large).tolist())

# In the finite domain SatPropagate is SatFinite (P3109 clamps an infinite
# input there too), and a format stores it so: the two spellings are one.
f = BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_PROPAGATE, domain=Domain.FINITE)
print(
    f"\n{f.saturation.name}, {f.domain.name}:",
    f == BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE),
)

# An unsigned format has no sign bit, so negative inputs collapse to zero and
# the freed bit goes to the exponent (bias 16 instead of 8).
u = BinaryK(8, 4, is_signed=False)
print(f"\n{u}")
print("unsigned            ", Quant(u)(torch.tensor([-3.0, -0.001, 0.0, 3.0, 3000.0])).tolist())
