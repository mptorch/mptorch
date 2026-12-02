"""A format's saturation mode and domain, given apart, reach the kernels together.

IEEE P3109 gives a format a saturation mode and, separately, a domain: in the
extended domain the top code is an infinity, in the finite domain a finite
value, so the largest finite value of Binary8p4 is 224 in the first and 240
in the second. The schemas carry the pair as one integer per format role, the
saturation code (``csrc/common/modes.h``): the mode, plus 4 when the domain is
not the mode's default. These tests hold the code to its definition, and each
GEMM role, the flat functions' ``*_domain`` arguments and ``mac.py``'s format
objects to the kernel, by the value an overflow clamps to under SatFinite.
"""

import math
from typing import Any

import pytest
import torch

from mptorch import (
    AccumulateAlgorithm,
    BinaryK,
    Domain,
    RoundMode,
    SaturationMode,
    SubnormalsMode,
    SuperFP,
)
from mptorch.number.base import _resolve_domain
from mptorch.number.modes import _saturation_code, _saturation_from_code
from mptorch.quant import (
    Palette,
    SplitMac,
    binaryK_matmul,
    binaryK_matmul_fma,
    qmm,
    superfp_matmul,
)
from tests.markers import available_devices
from tests.saturation_pairs import SATURATIONS

SAT, FIN, EXT = SaturationMode.SAT_FINITE, Domain.FINITE, Domain.EXTENDED

# Binary8p4's largest finite value in each domain (P3109's code points)
TOP = {FIN: 240.0, EXT: 224.0}


def test_the_saturation_code_both_ways():
    """The five pairs the kernels implement are codes 0, 4, 1, 2 and 6, and each
    code decodes to its pair. SatPropagate in the finite domain, which P3109
    makes SatFinite, is stored as SatFinite and so coded 0."""
    codes = [_saturation_code(s, d) for s, d in SATURATIONS]
    assert codes == [0, 4, 1, 2, 6]
    for (s, d), code in zip(SATURATIONS, codes, strict=True):
        assert _saturation_from_code(code) == (s, d)
    assert _resolve_domain(SaturationMode.SAT_PROPAGATE, FIN, "test") == (SAT, FIN)
    assert _resolve_domain(SaturationMode.SAT_NONE, FIN, "test") == (SaturationMode.SAT_NONE, FIN)


@pytest.mark.parametrize("device", available_devices)
def test_code_5_is_sat_finite(device):
    """A raw call with code 5, SatPropagate in the finite domain, rounds as
    code 0, SatFinite in it, word for word, infinities included: P3109 clamps
    an infinite input in the finite domain under both modes."""
    x = torch.tensor([1.0, 239.0, 250.0, 3.0e38, -3.0e38, math.inf, -math.inf], device=device)
    ops = torch.ops.mptorch
    for rm in (RoundMode.RNE, RoundMode.RZ, RoundMode.RU):
        five = ops.binaryK_quant(x, 8, 4, 8, 0, True, rm.value, 5, 0)
        zero = ops.binaryK_quant(x, 8, 4, 8, 0, True, rm.value, 0, 0)
        assert torch.equal(five.view(torch.int32), zero.view(torch.int32)), rm
        assert five.abs().max().item() == TOP[FIN], rm
        five = ops.superfp_quant(x, 3, 4, 2, 7, 0, True, rm.value, 5)
        zero = ops.superfp_quant(x, 3, 4, 2, 7, 0, True, rm.value, 0)
        assert torch.equal(five.view(torch.int32), zero.view(torch.int32)), rm


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("domain", [FIN, EXT], ids=["finite", "extended"])
def test_each_gemm_role_takes_its_domain(device, domain):
    """SatFinite clamps an overflow to the largest finite value, which the
    domain sets: the multiply, accumulate, fused and outer formats of the flat
    GEMMs each clamp to their own domain's value, whatever the other roles'
    domains are (the other formats are wide, under SatNone)."""
    top = TOP[domain]
    one = torch.ones(1, 1, device=device)
    big = torch.full((1, 1), 1000.0, device=device)
    wide: dict[str, Any] = dict(saturation_mode=SaturationMode.SAT_NONE)
    # the product rounds to the multiply format and stays there in the sum
    out = binaryK_matmul(
        big, one, mul_K=8, mul_P=4, acc_K=16, acc_P=11, saturation_mode=SAT, domain=domain,
        acc_saturation_mode=SaturationMode.SAT_NONE,
    )  # fmt: skip
    assert out.item() == top
    # a wide product, rounded to the accumulate format
    out = binaryK_matmul(
        big, one, mul_K=16, mul_P=11, acc_K=8, acc_P=4, **wide, acc_saturation_mode=SAT,
        acc_domain=domain,
    )  # fmt: skip
    assert out.item() == top
    out = binaryK_matmul_fma(big, one, fma_K=8, fma_P=4, saturation_mode=SAT, domain=domain)
    assert out.item() == top
    # BLOCK sums two blocks of 16 products of 100 in the wide accumulate
    # format, 1600 each, and rounds their sum, 3200, to the outer format
    a = torch.full((1, 32), 100.0, device=device)
    b = torch.ones(32, 1, device=device)
    out = binaryK_matmul(
        a, b, mul_K=16, mul_P=11, **wide, accumulate_algorithm=AccumulateAlgorithm.BLOCK,
        block_size=16, outer_K=8, outer_P=4, outer_saturation_mode=SAT, outer_domain=domain,
    )  # fmt: skip
    assert out.item() == top
    # superfp: SuperFP(3, 4, 2, 7) tops out at 448 extended and 480 finite
    out = superfp_matmul(
        big, one, mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=2, mul_bias=7,
        accumulate_quant=False, saturation_mode=SAT, domain=domain,
    )  # fmt: skip
    assert out.item() == {FIN: 480.0, EXT: 448.0}[domain]


@pytest.mark.parametrize("device", available_devices)
def test_a_format_object_carries_its_domain_to_the_gemm(device):
    """``mac.py`` passes each format's domain beside its saturation mode, so a
    SatFinite format in the extended domain clamps to the extended value."""
    one = torch.ones(1, 1, device=device)
    big = torch.full((1, 1), 1000.0, device=device)
    for domain, top in TOP.items():
        fmt = BinaryK(8, 4, saturation=SAT, domain=domain)
        assert qmm(big, one, SplitMac(fmt, BinaryK(16, 11))).item() == top


def test_a_palette_shares_one_domain():
    """A palette's entries share the fields the kernels take once for all of
    them, the domain among them, so entries that disagree are refused."""
    finite = BinaryK(8, 4, saturation=SAT)
    extended = BinaryK(8, 3, saturation=SAT, domain=EXT)
    with pytest.raises(ValueError, match="domain"):
        Palette([finite, extended])
    Palette([finite, BinaryK(8, 3, saturation=SAT)])
    with pytest.raises(ValueError, match="domain"):
        Palette(
            [SuperFP(3, 4, 2, 7, saturation=SAT), SuperFP(2, 4, 2, 7, saturation=SAT, domain=EXT)]
        )


@pytest.mark.parametrize("device", available_devices)
def test_sat_none_in_the_finite_domain_across_gemm_roles(device):
    """SatNone in the finite domain (code 6) keeps the finite domain's largest
    finite value (240 for Binary8p4, 480 for SuperFP(3, 4, 2, 7)) and turns an
    overflow away from zero into a signed quiet NaN across every GEMM role."""
    none = SaturationMode.SAT_NONE
    one = torch.ones(1, 1, device=device)
    big = torch.full((1, 1), 1000.0, device=device)
    neg_big = torch.full((1, 1), -1000.0, device=device)
    edge = torch.full((1, 1), TOP[FIN], device=device)
    # 240 is exact in Binary8p4sf, whereas Binary8p4se overflows it to inf
    out = binaryK_matmul(
        edge, one, mul_K=8, mul_P=4, acc_K=16, acc_P=11, saturation_mode=none, domain=FIN,
        acc_saturation_mode=none,
    )  # fmt: skip
    assert out.item() == TOP[FIN]
    # Multiply role overflow -> NaN (subsequent additions in a GEMM tile may
    # canonicalize a NaN's sign bit on a GPU, so GEMM roles check isnan;
    # test_binaryk_p3109 and test_binaryk_quantize check the single-cast sign).
    pos_out = binaryK_matmul(
        big, one, mul_K=8, mul_P=4, acc_K=16, acc_P=11, saturation_mode=none, domain=FIN,
        acc_saturation_mode=none,
    )  # fmt: skip
    neg_out = binaryK_matmul(
        neg_big, one, mul_K=8, mul_P=4, acc_K=16, acc_P=11, saturation_mode=none, domain=FIN,
        acc_saturation_mode=none,
    )  # fmt: skip
    assert math.isnan(pos_out.item()) and math.isnan(neg_out.item())
    # RZ clamps finite overflow to max_finite even under SatNone in finite domain
    rz_out = binaryK_matmul(
        big, one, mul_K=8, mul_P=4, acc_K=16, acc_P=11, rounding_mode=RoundMode.RZ,
        saturation_mode=none, domain=FIN, acc_saturation_mode=none,
    )  # fmt: skip
    assert rz_out.item() == TOP[FIN]
    # Accumulate role
    acc_out = binaryK_matmul(
        big, one, mul_K=16, mul_P=11, acc_K=8, acc_P=4, saturation_mode=none,
        acc_saturation_mode=none, acc_domain=FIN,
    )  # fmt: skip
    acc_neg = binaryK_matmul(
        neg_big, one, mul_K=16, mul_P=11, acc_K=8, acc_P=4, saturation_mode=none,
        acc_saturation_mode=none, acc_domain=FIN,
    )  # fmt: skip
    assert math.isnan(acc_out.item()) and math.isnan(acc_neg.item())
    # Fused role
    fma_out = binaryK_matmul_fma(big, one, fma_K=8, fma_P=4, saturation_mode=none, domain=FIN)
    fma_neg = binaryK_matmul_fma(neg_big, one, fma_K=8, fma_P=4, saturation_mode=none, domain=FIN)
    assert math.isnan(fma_out.item()) and math.isnan(fma_neg.item())
    # Outer role (BLOCK)
    a = torch.full((1, 32), 100.0, device=device)
    b = torch.ones(32, 1, device=device)
    outer_out = binaryK_matmul(
        a, b, mul_K=16, mul_P=11, saturation_mode=none,
        accumulate_algorithm=AccumulateAlgorithm.BLOCK, block_size=16,
        outer_K=8, outer_P=4, outer_saturation_mode=none, outer_domain=FIN,
    )  # fmt: skip
    assert math.isnan(outer_out.item())
    # SuperFP role
    sfp_edge = torch.full((1, 1), 480.0, device=device)
    assert (
        superfp_matmul(
            sfp_edge, one, mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=2, mul_bias=7,
            accumulate_quant=False, saturation_mode=none, domain=FIN,
        ).item()
        == 480.0
    )  # fmt: skip
    sfp_ovf = superfp_matmul(
        big, one, mul_man_bits=3, mul_exp_bits=4, mul_normal_binades=2, mul_bias=7,
        accumulate_quant=False, saturation_mode=none, domain=FIN,
    )  # fmt: skip
    assert math.isnan(sfp_ovf.item())
    # Format object through SplitMac / qmm
    fmt = BinaryK(8, 4, subnormals=SubnormalsMode.SUBNORMALS, saturation=none, domain=FIN)
    assert fmt.max_finite == TOP[FIN]
    qmm_out = qmm(neg_big, one, SplitMac(BinaryK(16, 11), fmt))
    assert math.isnan(qmm_out.item())
