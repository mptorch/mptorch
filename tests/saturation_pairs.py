"""The (saturation mode, domain) pairs the kernels implement, for tests that run each one.

IEEE P3109 gives a format a saturation mode and, separately, a domain. Five
pairs behave differently: the three modes in their default domains, SatFinite
in the extended domain (which keeps the infinity codes, so its largest finite
value is SatNone's, while clamping like SatFinite), and SatNone in the finite
domain (which has no infinity codes, so its largest finite value is
SatFinite's, and overflows away from zero and infinite inputs become signed
quiet NaN). SatPropagate in the finite domain is SatFinite there, and a format
stores it so.
"""

import pytest

from mptorch.number import Domain, SaturationMode

#: The five pairs, as ``(saturation, domain)`` tuples.
SATURATIONS = [
    (SaturationMode.SAT_FINITE, Domain.FINITE),
    (SaturationMode.SAT_FINITE, Domain.EXTENDED),
    (SaturationMode.SAT_PROPAGATE, Domain.EXTENDED),
    (SaturationMode.SAT_NONE, Domain.EXTENDED),
    (SaturationMode.SAT_NONE, Domain.FINITE),
]

#: The same, as parameters of ``"saturation_mode,domain"``, with readable ids.
SATURATION_PAIRS = [
    pytest.param(saturation, domain, id=f"{saturation.name}-{domain.name.lower()}")
    for saturation, domain in SATURATIONS
]
