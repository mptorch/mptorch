"""The (saturation mode, domain) pairs the kernels implement, for tests that run each one.

IEEE P3109 gives a format a saturation mode and, separately, a domain. Four
pairs behave differently: the three modes in their default domains, and
SatFinite in the extended domain, which keeps the infinity codes (so its
largest finite value is SatNone's) but clamps like SatFinite. SatPropagate in
the finite domain is SatFinite there, and a format stores it so; SatNone in
the finite domain is not implemented. A test that ran every ``SaturationMode``
when the extended SatFinite was a member of its own runs these instead.
"""

import pytest

from mptorch.number import Domain, SaturationMode

#: The four pairs, as ``(saturation, domain)`` tuples.
SATURATIONS = [
    (SaturationMode.SAT_FINITE, Domain.FINITE),
    (SaturationMode.SAT_FINITE, Domain.EXTENDED),
    (SaturationMode.SAT_PROPAGATE, Domain.EXTENDED),
    (SaturationMode.SAT_NONE, Domain.EXTENDED),
]

#: The same, as parameters of ``"saturation_mode,domain"``, with readable ids.
SATURATION_PAIRS = [
    pytest.param(saturation, domain, id=f"{saturation.name}-{domain.name.lower()}")
    for saturation, domain in SATURATIONS
]
