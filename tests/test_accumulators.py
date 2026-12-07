"""The accumulate algorithms past NAIVE: KAHAN, BLOCK and TREE.

``csrc/common/gemm_accumulate.h`` states what each computes. The references
here are written from that statement rather than from the kernels: plain
Python over ``[M, N]`` tensors, one K-step at a time, with the elementwise
quantizers standing in for the three roundings (``mul``, ``add``, ``outer``)
and a Python list standing in for TREE's levels. Tier 3 holds the CPU and CUDA
kernels to them with ``torch.equal`` in every deterministic rounding mode, in
binary32 and, on float64 operands, in binary64, where the references compute
in float64 and the quantizers round in binary64. The binary32 cases run on
MPS too, where the references are computed on the CPU, and an MPS call is
also held to the CPU op's words, SR included.
"""

import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from mptorch import AccumulateAlgorithm, BinaryK, RoundMode, SuperFP
from mptorch.quant import (
    FusedMac,
    Quant,
    SplitMac,
    binaryK_matmul,
    binaryK_matmul_fma,
    qmatmul,
    qmm,
    superfp_matmul,
    superfp_matmul_fma,
)
from mptorch.quant.mac import spec_for_mac
from mptorch.quant.ops._checks import _narrowed

from .markers import (
    HAS_ODD,
    HAS_ODD_ACCUMULATED,
    available_devices,
    float64_devices,
    requires_cuda,
    requires_mps,
    requires_odd_accumulated,
)
from .test_carrier_rounding import _quantize64, _ro53

NAIVE, KAHAN, BLOCK, TREE = (
    AccumulateAlgorithm.NAIVE,
    AccumulateAlgorithm.KAHAN,
    AccumulateAlgorithm.BLOCK,
    AccumulateAlgorithm.TREE,
)
DETERMINISTIC = [m for m in RoundMode if not m.is_stochastic]

# Every backend; a test that needs float64 tensors on its device (binary64,
# the widening carrier) takes float64_devices instead.
kernel_devices = available_devices

# One narrow and one wider format per family: products in the narrow one,
# sums in the wider, so the accumulate rounding is neither exact nor a no-op.
_BINARYK_FAMILIES = (BinaryK(8, 4), BinaryK(12, 7), BinaryK(16, 11))
_SUPERFP_FAMILIES = (SuperFP(3, 4, 8, 7), SuperFP(5, 5, 16, 15), SuperFP(8, 6, 32, 31))
FAMILIES: dict[str, tuple[Any, ...]] = {
    "binaryK": _BINARYK_FAMILIES,
    "superfp": _SUPERFP_FAMILIES,
}
# Formats only binary64 holds: significands past binary32's 24 bits, and a
# superfp whose supernormals reach below binary32's subnormals.
FAMILIES64: dict[str, tuple[Any, ...]] = {
    "binaryK_wide": (BinaryK(32, 27), BinaryK(40, 33), BinaryK(48, 40)),
    "superfp_wide": (SuperFP(3, 8, 8, 127), SuperFP(26, 6, 32, 31), SuperFP(30, 9, 256, 255)),
}

# K values that leave partial 16-step slabs and partial blocks of every size.
KS = (5, 16, 17, 40, 64, 70)
BLOCK_SIZES = (2, 4, 8, 16, 32, 64)
TREE_SIZES = (2, 4, 16, 32, 128)


def _operands(M, K, N, device, dtype=torch.float32):
    """Operands whose dot products cancel enough for the algorithms to differ."""
    g = torch.Generator().manual_seed(K * 1000 + M)
    a = torch.randn(M, K, generator=g)
    b = torch.randn(K, N, generator=g)
    return a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)


# --- the references ------------------------------------------------------------


def _rounding(fmt, mode):
    """One of the three roundings: a format's quantizer, or the identity."""
    return (lambda x: x) if fmt is None else Quant(fmt, mode)


def _fma32(a, b, c):
    """a*b + c with one rounding to float32, elementwise.

    The product of two 24-bit significands is exact in x87's 80-bit
    ``np.longdouble``, and the sum is at most one rounding far below
    float32's precision before the one that counts.
    """
    wide = np.longdouble(a.numpy()) * np.longdouble(b.numpy()) + np.longdouble(c.numpy())
    return torch.from_numpy(wide.astype(np.float32))


def _fma1(x: float, y: float, z: float) -> float:
    """x*y + z with one rounding to float64.

    Exact in rationals: a ``Fraction``'s conversion to float rounds to
    nearest even once, a reference that shares nothing with ``math.fma``. A
    non-finite operand takes IEEE's rules, which float arithmetic has, and a
    finite result past binary64's range is an infinity.
    """
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return x * y + z
    exact = Fraction(x) * Fraction(y) + Fraction(z)
    try:
        return float(exact)
    except OverflowError:
        return math.copysign(math.inf, exact)


def _fma64(a, b, c):
    """a*b + c with one rounding to float64, elementwise."""
    out = [
        _fma1(x, y, z)
        for x, y, z in zip(
            a.flatten().tolist(), b.flatten().tolist(), c.flatten().tolist(), strict=True
        )
    ]
    return torch.tensor(out, dtype=torch.float64).reshape(a.shape)


def _fma(a, b, c):
    """The carrier's fused multiply-add: float64 operands round in binary64."""
    return _fma64(a, b, c) if a.dtype is torch.float64 else _fma32(a, b, c)


class _Reference:
    """One dot-product reduction over ``[M, N]`` outputs at once.

    ``a`` is ``[M, K]`` and ``b`` ``[K, N]`` on the CPU, in the carrier: float32
    (the values a binary32 kernel loads, whatever dtype they were stored in) or
    float64. ``mul`` is ``None`` for a fused mac, whose step is then one FMA
    rounded by ``add``.
    """

    def __init__(self, a, b, mul, add, outer, mode):
        self.a, self.b = a, b
        self.fused = mul is None
        self.mul = _rounding(mul, mode)
        self.add = _rounding(add, mode)
        self.outer = _rounding(outer, mode)
        self.K = a.shape[1]
        self.zero = torch.zeros(a.shape[0], b.shape[1], dtype=a.dtype)

    def operands(self, k):
        return self.a[:, k, None].expand_as(self.zero), self.b[None, k, :].expand_as(self.zero)

    # The carrier operations, each with the rounding that follows it: the
    # carrier's nearest operation here, and in _OddReference the format's
    # rounding of the exact value wherever a format rounds the result.

    def rounded_product(self, x, y):
        return self.mul(x * y)

    def rounded_sum(self, x, y):
        return self.add(x + y)

    def rounded_diff(self, x, y):
        return self.add(x - y)

    def rounded_fma(self, x, y, z):
        return self.add(_fma(x, y, z))

    def folded(self, tot, x):
        return self.outer(tot + x)

    def product(self, k):
        return self.rounded_product(*self.operands(k))

    def step(self, k, s):
        """NAIVE's step: the sum ``s`` after product ``k``."""
        if self.fused:
            x, y = self.operands(k)
            return self.rounded_fma(x, y, s)
        return self.rounded_sum(s, self.product(k))

    def naive(self):
        s = self.zero
        for k in range(self.K):
            s = self.step(k, s)
        return s

    def kahan(self):
        s, c = self.zero, self.zero
        for k in range(self.K):
            if self.fused:
                x, y = self.operands(k)
                y = self.rounded_fma(x, y, -c)
            else:
                y = self.rounded_diff(self.product(k), c)
            t = self.rounded_sum(s, y)
            c = self.rounded_diff(self.rounded_diff(t, s), y)
            s = t
        return s

    def block(self, block_size):
        tot, blk = self.zero, self.zero
        for k in range(self.K):
            blk = self.step(k, blk)
            if (k + 1) % block_size == 0 or k + 1 == self.K:
                tot = self.folded(tot, blk)
                blk = self.zero
        return tot

    def tree(self, block_size):
        assert not self.fused
        tot = self.zero
        for start in range(0, self.K, block_size):
            # A binary counter: level l holds a finished subtree of 2^l
            # products, or nothing.
            levels = {}
            for i, k in enumerate(range(start, min(start + block_size, self.K))):
                v, level = self.product(k), 0
                while i >> level & 1:
                    v = self.rounded_sum(levels.pop(level), v)
                    level += 1
                levels[level] = v
            # A whole block has left one subtree, at the top level. A partial
            # one is flushed lowest level first.
            root = None
            for level in sorted(levels):
                root = levels[level] if root is None else self.rounded_sum(levels[level], root)
            assert root is not None
            tot = self.folded(tot, root)
        return tot

    def run(self, algorithm, block_size):
        if algorithm is KAHAN:
            return self.kahan()
        if algorithm is BLOCK:
            return self.block(block_size)
        if algorithm is TREE:
            return self.tree(block_size)
        return self.naive()


def _mac(kind, family, algorithm, mode, block_size=None, outer=None):
    """The mac of one of the four kinds, and the reference's (mul, add)."""
    narrow, wide, _ = {**FAMILIES, **FAMILIES64}[family]
    extra: dict[str, Any] = dict(
        rounding=mode, accumulate_algorithm=algorithm, block_size=block_size, outer=outer
    )
    if kind == "split":
        return SplitMac(narrow, wide, **extra), (narrow, wide)
    if kind == "split_exact_sum":
        return SplitMac(narrow, None, **extra), (narrow, None)
    if kind == "fused":
        return FusedMac(wide, **extra), (None, wide)
    return FusedMac(None, **extra), (None, None)


KINDS = ("split", "split_exact_sum", "fused", "fused_unrounded")


def _check(device, kind, family, algorithm, mode, block_size, outer, K, dtype=torch.float32):
    a, b = _operands(5, K, 3, device, dtype)
    mac, (mul, add) = _mac(kind, family, algorithm, mode, block_size, outer)
    out = qmm(a, b, mac)
    carrier = torch.float64 if dtype is torch.float64 else torch.float32
    ref = _Reference(a.cpu().to(carrier), b.cpu().to(carrier), mul, add, outer, mode).run(
        algorithm, block_size
    )
    assert out.dtype is dtype
    assert torch.equal(out.cpu(), ref.to(dtype)), (
        f"{algorithm.name} {kind} {family} {mode.name} block_size={block_size} outer={outer} K={K}"
    )


# --- tier 1: exact formats against torch.matmul --------------------------------


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
def test_tier1_unrounded_matches_matmul(device, algorithm):
    """With nothing rounded each algorithm is a float32 dot product in its own
    order, within float32's tolerance of ``torch.matmul``."""
    a, b = _operands(37, 203, 19, device)
    ref = a.cpu().double() @ b.cpu().double()
    # TREE needs a multiply format; a 24-bit binaryK leaves float32 products alone.
    exact = BinaryK(32, 24)
    block_size = None if algorithm is KAHAN else 16
    if algorithm is TREE:
        mac = SplitMac(exact, None, accumulate_algorithm=algorithm, block_size=block_size)
    else:
        mac = FusedMac(None, accumulate_algorithm=algorithm, block_size=block_size)
    out = qmm(a, b, mac)
    torch.testing.assert_close(out.cpu().double(), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", kernel_devices)
def test_tier1_kahan_recovers_what_naive_loses(device):
    """The classic demonstration: a sum of terms far below the running sum's
    last bit. NAIVE float32 drops every one; KAHAN carries them."""
    K = 4096
    a = torch.ones(1, K, device=device)
    b = torch.full((K, 1), 1e-8, device=device)
    b[0, 0] = 1.0
    exact = 1.0 + (K - 1) * 1e-8
    naive = qmm(a, b, FusedMac(None)).item()
    kahan = qmm(a, b, FusedMac(None, accumulate_algorithm=KAHAN)).item()
    assert naive == 1.0
    assert abs(kahan - exact) < 2e-7
    assert abs(kahan - exact) < abs(naive - exact) / 100


# --- tier 3: every deterministic mode against the references -------------------


# Orthogonal factoring for the Tier-3 accumulator grids:
# 1) every (family, kind[, with_outer]) under RNE (and full KS / block sizes)
# 2) every deterministic rounding mode across representative (family, kind[, with_outer])
_KAHAN_GRID = list(
    dict.fromkeys(
        [
            (fam, kind, mode)
            for fam in FAMILIES
            for kind in KINDS
            for mode in (RoundMode.RNE, RoundMode.RD)
        ]
        + [
            (fam, kind, mode)
            for fam, kind in (("binaryK", "split"), ("superfp", "fused"))
            for mode in DETERMINISTIC
        ]
    )
)
_BLOCK_GRID = list(
    dict.fromkeys(
        [
            (fam, kind, RoundMode.RNE, wo)
            for fam in FAMILIES
            for kind in KINDS
            for wo in (False, True)
        ]
        + [
            (fam, kind, mode, wo)
            for fam, kind, wo in (("binaryK", "split", True), ("superfp", "fused", False))
            for mode in DETERMINISTIC
        ]
    )
)
_TREE_GRID = list(
    dict.fromkeys(
        [
            (fam, kind, RoundMode.RNE, wo)
            for fam in FAMILIES
            for kind in ("split", "split_exact_sum")
            for wo in (False, True)
        ]
        + [
            (fam, kind, mode, wo)
            for fam, kind, wo in (("binaryK", "split", True), ("superfp", "split_exact_sum", False))
            for mode in DETERMINISTIC
        ]
    )
)
_B64_GRID = list(
    dict.fromkeys(
        [(fam, kind, RoundMode.RNE) for fam in (*FAMILIES, *FAMILIES64) for kind in KINDS]
        + [
            (fam, kind, mode)
            for fam, kind in (("binaryK_wide", "split"), ("superfp_wide", "fused"))
            for mode in DETERMINISTIC
        ]
    )
)


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("family,kind,mode", _KAHAN_GRID, ids=str)
def test_tier3_kahan(device, family, kind, mode):
    ks = KS if mode is RoundMode.RNE else (17, 40)
    for K in ks:
        _check(device, kind, family, KAHAN, mode, None, None, K)


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("family,kind,mode,with_outer", _BLOCK_GRID, ids=str)
def test_tier3_block(device, family, kind, mode, with_outer):
    outer = FAMILIES[family][2] if with_outer else None
    bsizes = BLOCK_SIZES if mode is RoundMode.RNE else (4, 32)
    ks = KS if mode is RoundMode.RNE else (17, 40)
    for block_size in bsizes:
        for K in ks:
            _check(device, kind, family, BLOCK, mode, block_size, outer, K)


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("family,kind,mode,with_outer", _TREE_GRID, ids=str)
def test_tier3_tree(device, family, kind, mode, with_outer):
    outer = FAMILIES[family][2] if with_outer else None
    tsizes = TREE_SIZES if mode is RoundMode.RNE else (4, 32)
    ks = KS if mode is RoundMode.RNE else (17, 40)
    for block_size in tsizes:
        for K in ks:
            _check(device, kind, family, TREE, mode, block_size, outer, K)


@pytest.mark.parametrize("device", kernel_devices)
def test_tier3_tree_long_blocks(device):
    """Levels 4 to 7 of the tree, across slabs: whole 256-blocks, and every
    partial one a K below and above the block size leaves."""
    outer = FAMILIES["binaryK"][2]
    for block_size in (64, 256):
        for K in (255, 256, 257, 300, 517):
            _check(device, "split", "binaryK", TREE, RoundMode.RNE, block_size, outer, K)


@pytest.mark.parametrize("device", kernel_devices)
def test_tier3_block_sizes_past_a_slab(device):
    """BLOCK sizes that are a multiple of 16 but not a power of two."""
    outer = FAMILIES["binaryK"][2]
    for block_size in (48, 80):
        for K in (47, 48, 49, 100, 161):
            _check(device, "split", "binaryK", BLOCK, RoundMode.RNE, block_size, outer, K)


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
def test_tier3_narrow_storage(device, dtype, algorithm):
    """float16 and bfloat16 operands are loaded into binary32, reduced there
    and stored back with one conversion, as under NAIVE."""
    block_size = None if algorithm is KAHAN else 8
    _check(device, "split", "binaryK", algorithm, RoundMode.RNE, block_size, None, 40, dtype)


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("family,kind,mode", _B64_GRID, ids=str)
def test_tier3_binary64(device, family, kind, mode):
    """float64 operands run the binary64 kernels: the three algorithms in
    every deterministic mode against the references in float64, on the
    families binary32 holds and on formats only binary64 does."""
    outer = {**FAMILIES, **FAMILIES64}[family][2]
    f64 = torch.float64
    for K in (17, 40):
        _check(device, kind, family, KAHAN, mode, None, None, K, f64)
        for block_size in (4, 32):
            _check(device, kind, family, BLOCK, mode, block_size, outer, K, f64)
            if kind in ("split", "split_exact_sum"):
                _check(device, kind, family, TREE, mode, block_size, None, K, f64)


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
def test_tier3_flat_wrappers_and_layouts(device, algorithm):
    """The schema tier, a transposed operand and a batch, against the mac tier."""
    narrow, wide, outer = _BINARYK_FAMILIES
    block_size = None if algorithm is KAHAN else 4
    has_outer = algorithm is not KAHAN
    a = torch.randn(3, 6, 21, device=device)
    b = torch.randn(5, 21, device=device)
    mac = SplitMac(
        narrow,
        wide,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        outer=outer if has_outer else None,
    )
    flat = binaryK_matmul(
        a,
        b,
        trans_b=True,
        mul_K=narrow.K,
        mul_P=narrow.P,
        acc_K=wide.K,
        acc_P=wide.P,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        outer_K=outer.K if has_outer else None,
        outer_P=outer.P if has_outer else None,
    )
    assert torch.equal(flat, qmatmul(a, b.mT, mac))
    # Each batch element is the 2D call on it.
    for i in range(a.shape[0]):
        assert torch.equal(flat[i], qmm(a[i], b.mT, mac))


# --- properties ----------------------------------------------------------------


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("kind", KINDS)
def test_one_block_is_naive(device, family, kind):
    """A block at least as long as K, folded into an unrounded total, is the
    NAIVE sum: ``0 + blk``."""
    a, b = _operands(9, 40, 7, device)
    naive, _ = _mac(kind, family, NAIVE, RoundMode.RNE)
    blocked, _ = _mac(kind, family, BLOCK, RoundMode.RNE, block_size=64)
    assert torch.equal(qmm(a, b, blocked), qmm(a, b, naive))


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("family", list(FAMILIES))
def test_tree_of_two_is_block_of_two(device, family):
    """With one format for the products and the sums, a pair summed as a tree
    and a pair summed in order are the same two roundings."""
    a, b = _operands(9, 41, 7, device)
    narrow, _, outer = FAMILIES[family]
    both: dict[str, Any] = dict(block_size=2, outer=outer)
    tree = SplitMac(narrow, narrow, accumulate_algorithm=TREE, **both)
    block = SplitMac(narrow, narrow, accumulate_algorithm=BLOCK, **both)
    assert torch.equal(qmm(a, b, tree), qmm(a, b, block))


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
def test_empty_and_degenerate_shapes(device, algorithm):
    block_size = None if algorithm is KAHAN else 4
    mac = SplitMac(BinaryK(8, 4), None, accumulate_algorithm=algorithm, block_size=block_size)
    assert qmm(torch.zeros(0, 5, device=device), torch.zeros(5, 3, device=device), mac).shape == (
        0,
        3,
    )
    # K = 0: every reduction is empty, and its result is +0.0.
    out = qmm(torch.zeros(2, 0, device=device), torch.zeros(0, 3, device=device), mac)
    assert out.shape == (2, 3)
    assert not out.any() and not torch.signbit(out).any()
    # K = 1: one product, flushed or folded at once.
    a, b = _operands(4, 1, 3, device)
    ref = Quant(BinaryK(8, 4))(a.cpu() @ b.cpu())
    assert torch.equal(qmm(a, b, mac).cpu(), ref)


# --- stochastic rounding -------------------------------------------------------


def _sr_mac(algorithm):
    # prng_bits is the format's: with the default 0, SR has nothing to draw.
    narrow, wide, outer = (BinaryK(f.K, f.P, prng_bits=12) for f in _BINARYK_FAMILIES)
    block_size = None if algorithm is KAHAN else 8
    return SplitMac(
        narrow,
        wide,
        rounding=RoundMode.SR,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        outer=None if algorithm is KAHAN else outer,
    )


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_sr_is_seeded_and_keyed_on_the_element(device, algorithm, dtype):
    """One seed, one result; another seed, another; and batch element 0 of a
    batched call is the 2D call, since a stream is keyed on the element's
    index into the whole output. In binary64 a draw is two Philox words."""
    mac = _sr_mac(algorithm)
    a = torch.randn(3, 33, 45, device=device, dtype=dtype)
    b = torch.randn(45, 17, device=device, dtype=dtype)

    def run(x, seed):
        torch.manual_seed(seed)
        return qmatmul(x, b, mac)

    first = run(a, 7)
    assert torch.equal(first, run(a, 7))
    assert not torch.equal(first, run(a, 8))
    assert torch.equal(first[0], run(a[0], 7))


@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_sr_is_independent_of_the_thread_count(algorithm, dtype):
    mac = _sr_mac(algorithm)
    a, b = _operands(70, 45, 66, "cpu", dtype)
    before = torch.get_num_threads()
    try:
        results = []
        for threads in (1, 4):
            torch.set_num_threads(threads)
            torch.manual_seed(3)
            results.append(qmm(a, b, mac))
    finally:
        torch.set_num_threads(before)
    assert torch.equal(results[0], results[1])


@pytest.mark.parametrize("device", kernel_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
def test_sr_is_bracketed_and_unbiased(device, algorithm):
    """Every SR draw rounds to one of the two neighbours, so the mean over
    many seeds of a one-step reduction is the unrounded value."""
    fmt = BinaryK(8, 4, prng_bits=16)
    block_size = None if algorithm is KAHAN else 4
    mac = SplitMac(
        fmt, None, rounding=RoundMode.SR, accumulate_algorithm=algorithm, block_size=block_size
    )
    n = 20000
    a = torch.full((n, 1), 1.3, device=device)
    b = torch.full((1, 1), 0.7, device=device)
    torch.manual_seed(11)
    out = qmm(a, b, mac).flatten()
    lo = Quant(fmt, RoundMode.RD)(a[:1] * b).item()
    hi = Quant(fmt, RoundMode.RU)(a[:1] * b).item()
    assert set(out.unique().tolist()) == {lo, hi}
    assert abs(out.cpu().double().mean().item() - 1.3 * 0.7) < 3 * (hi - lo) / (2 * n**0.5)


# --- what is refused -----------------------------------------------------------


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("mode", [RoundMode.RNE, RoundMode.SR], ids=lambda m: m.name)
def test_widened_carrier_is_the_float64_call(device, algorithm, dtype, mode):
    """``carrier=torch.float64`` on narrower operands is the float64 call on
    the widened operands, narrowed back with one rounding: bit for bit, SR
    draws included, for the mac tier and for the flat wrapper."""
    # the outer format is the accumulate's, which a bfloat16 result holds
    narrow, wide = (BinaryK(f.K, f.P, prng_bits=8) for f in _BINARYK_FAMILIES[:2])
    outer = wide
    block_size = None if algorithm is KAHAN else 8
    extra: dict[str, Any] = dict(
        rounding=mode,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        outer=None if algorithm is KAHAN else outer,
    )
    a, b = _operands(9, 37, 6, device, dtype)

    def run(fn, seed=5):
        torch.manual_seed(seed)
        return fn()

    plain = SplitMac(narrow, wide, **extra)
    named = SplitMac(narrow, wide, carrier=torch.float64, **extra)
    expect = _narrowed(run(lambda: qmm(a.double(), b.double(), plain)), dtype)
    got = run(lambda: qmm(a, b, named))
    assert got.dtype is dtype
    assert torch.equal(got, expect)
    flat = run(
        lambda: binaryK_matmul(
            a,
            b,
            mul_K=narrow.K,
            mul_P=narrow.P,
            mul_prng_bits=8,
            acc_K=wide.K,
            acc_P=wide.P,
            acc_prng_bits=8,
            rounding_mode=mode,
            accumulate_algorithm=algorithm,
            block_size=block_size,
            outer_K=None if algorithm is KAHAN else outer.K,
            outer_P=None if algorithm is KAHAN else outer.P,
            outer_prng_bits=0 if algorithm is KAHAN else 8,
            carrier=torch.float64,
        )
    )
    assert torch.equal(flat, expect)


def test_binary64_findings():
    """A format binary32 cannot carry is refused on float32 operands with the
    finding that names binary64, and runs on float64 ones."""
    narrow, wide, _ = FAMILIES64["binaryK_wide"]
    mac = SplitMac(narrow, wide, accumulate_algorithm=KAHAN)
    a, b = _operands(3, 9, 2, "cpu", torch.float64)
    assert qmm(a, b, mac).dtype is torch.float64
    with pytest.raises(ValueError, match="binary64"):
        qmm(a.float(), b.float(), mac)


@requires_mps
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("mode", [RoundMode.RNE, RoundMode.RU, RoundMode.SR], ids=lambda m: m.name)
def test_mps_is_the_cpu(algorithm, mode):
    """An MPS call returns the CPU op's words, SR included: both draw one seed
    from the CPU generator and key every element's stream on it alike."""
    block_size = None if algorithm is KAHAN else 4
    fmt = BinaryK(8, 4, prng_bits=8)
    acc = BinaryK(12, 7, prng_bits=8)
    mac = SplitMac(
        fmt, acc, rounding=mode, accumulate_algorithm=algorithm, block_size=block_size,
        outer=None if algorithm is KAHAN else BinaryK(16, 11, prng_bits=8),
    )  # fmt: skip
    a, b = _operands(19, 70, 23, "cpu")
    torch.manual_seed(5)
    ref = qmm(a, b, mac)
    torch.manual_seed(5)
    got = qmm(a.to("mps"), b.to("mps"), mac)
    assert got.device.type == "mps"
    assert torch.equal(got.cpu().view(torch.int32), ref.view(torch.int32))


def test_validation():
    e, w, s = BinaryK(8, 4), BinaryK(16, 11), SuperFP(3, 4, 8, 7)
    with pytest.raises(ValueError, match="BLOCK needs a block_size"):
        SplitMac(e, w, accumulate_algorithm=BLOCK)
    for bad in (0, 3, 5, 24, -16):
        with pytest.raises(ValueError, match="divides 16 or is a multiple of 16"):
            SplitMac(e, w, accumulate_algorithm=BLOCK, block_size=bad)
    for bad in (1, 3, 24, 512):
        with pytest.raises(ValueError, match="power of two in \\[2, 256\\]"):
            SplitMac(e, w, accumulate_algorithm=TREE, block_size=bad)
    tree = spec_for_mac(SplitMac(e, w, accumulate_algorithm=TREE))
    assert tree.args[-9] == 16  # the block size TREE defaults to
    with pytest.raises(ValueError, match="no product term"):
        FusedMac(e, accumulate_algorithm=TREE)
    for algorithm in (NAIVE, KAHAN):
        with pytest.raises(ValueError, match="takes no block_size and no outer format"):
            SplitMac(e, w, accumulate_algorithm=algorithm, block_size=4)
        with pytest.raises(ValueError, match="takes no block_size and no outer format"):
            FusedMac(e, accumulate_algorithm=algorithm, outer=w)
    with pytest.raises(TypeError, match="outer must be of the accumulate format's family"):
        SplitMac(e, None, accumulate_algorithm=BLOCK, block_size=4, outer=s)
    with pytest.raises(TypeError, match="one BinaryK or SuperFP format"):
        SplitMac(e, w, accumulate_algorithm=BLOCK, block_size=4, outer=cast(Any, [w, w]))
    with pytest.raises(ValueError, match="single format per slot"):
        SplitMac([e, w], None, accumulate_algorithm=KAHAN)
    # An unrounded fused step has no family of its own: the outer format's.
    for outer in (w, s):
        mac = FusedMac(None, accumulate_algorithm=BLOCK, block_size=4, outer=outer)
        assert qmm(torch.ones(2, 8), torch.ones(8, 2), mac).shape == (2, 2)


def test_flat_wrapper_validation():
    a, b = torch.ones(2, 8), torch.ones(8, 2)
    with pytest.raises(ValueError, match="outer_K and outer_P name the outer format together"):
        binaryK_matmul(a, b, mul_K=8, mul_P=4, accumulate_algorithm=BLOCK, block_size=4, outer_K=16)
    with pytest.raises(ValueError, match="name the outer format together"):
        superfp_matmul(
            a,
            b,
            mul_man_bits=3,
            mul_exp_bits=4,
            mul_normal_binades=8,
            mul_bias=7,
            accumulate_algorithm=BLOCK,
            block_size=4,
            outer_man_bits=5,
        )
    with pytest.raises(ValueError, match="takes no block_size"):
        binaryK_matmul_fma(a, b, fma_K=8, fma_P=4, block_size=4)
    with pytest.raises(ValueError, match="takes no block_size"):
        superfp_matmul_fma(
            a, b, fma_man_bits=3, fma_exp_bits=4, fma_normal_binades=8, fma_bias=7, outer_bias=7
        )


def test_raw_op_validation():
    """``torch.ops.mptorch.*`` is a public entry point: what the wrappers
    refuse, the ops refuse too. NAIVE is the four ops it always was, and the
    other three algorithms are their ``*_accumulated`` twins."""
    a, b = torch.ones(2, 8), torch.ones(8, 2)
    head = (a, b, False, False, 8, 4, 8, True, True, 8, 4, 8, True)
    modes = (0, 0, 0, 0, 0, 0, 0)
    no_outer = (False, 0, 0, 0, True, 0, 0, 0)

    naive = torch.ops.mptorch.custom_matmul_binaryK.default
    assert naive(*head, 0, *modes).shape == (2, 2)
    with pytest.raises(RuntimeError, match="is not an AccumulateAlgorithm"):
        naive(*head, 4, *modes)
    with pytest.raises(RuntimeError, match="NAIVE only.*_accumulated"):
        naive(*head, 1, *modes)

    op = torch.ops.mptorch.custom_matmul_binaryK_accumulated.default
    assert op(*head, 1, *modes, 0, *no_outer).shape == (2, 2)
    with pytest.raises(RuntimeError, match="is not an AccumulateAlgorithm"):
        op(*head, 4, *modes, 0, *no_outer)
    with pytest.raises(RuntimeError, match="NAIVE is the op without the _accumulated suffix"):
        op(*head, 0, *modes, 0, *no_outer)
    with pytest.raises(RuntimeError, match="KAHAN takes no block_size"):
        op(*head, 1, *modes, 4, *no_outer)
    with pytest.raises(RuntimeError, match="divides 16 or is a multiple of 16"):
        op(*head, 2, *modes, 5, *no_outer)
    with pytest.raises(RuntimeError, match="power of two in \\[2, 256\\]"):
        op(*head, 3, *modes, 512, *no_outer)
    fused = torch.ops.mptorch.custom_matmul_binaryK_fma_accumulated.default
    with pytest.raises(RuntimeError, match="no product term"):
        fused(a, b, False, False, True, 8, 4, 8, True, 3, 0, 0, 0, 0, 16, *no_outer)
    mixed = torch.ops.mptorch.custom_matmul_binaryK_fma_mixed.default
    idx = torch.zeros(2, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="NAIVE only"):
        mixed(a, b, idx, False, False, True, [8], [4], [8], True, 1, 0, 0, 0, 0)


def test_the_accumulated_ops_need_a_gradient_entry_point_too():
    """They are in the Autograd raise list like every other op."""
    a = torch.ones(2, 8, requires_grad=True)
    b = torch.ones(8, 2)
    with pytest.raises(RuntimeError, match="is not differentiable.*qmatmul"):
        binaryK_matmul(a, b, mul_K=8, mul_P=4, accumulate_algorithm=KAHAN)
    # The differentiable entry point runs them, forward and backward.
    mac = SplitMac(BinaryK(8, 4), None, accumulate_algorithm=KAHAN)
    qmatmul(a, b, mac).sum().backward()
    assert a.grad is not None and a.grad.shape == a.shape


# --- the odd carrier step (carrier_rounding=RoundMode.RO) ---------------------
#
# The odd step rounds to odd every carrier operation a format rounds next, so
# the format rounds the exact value (common/carrier_odd_accumulate.h). The
# reference is _Reference with those operations exact: each one's value in
# rationals, rounded to the format, which test_carrier_rounding's reference
# forms as round to odd at 53 bits followed by the binary64 quantizer (exactly
# the format's rounding of the exact value, for a format inside binary64's
# bound). The operations no format rounds stay the carrier's nearest: an
# unrounded sum, and an unrounded total. The formats sit at the binary32 bound
# (P = 22), where the carrier's last bits decide the format's rounding often:
# test_the_default_step_double_rounds_where_the_odd_one_does_not checks that
# the cases tell the two steps apart.

ODD = RoundMode.RO
ODD_FAMILIES: dict[str, tuple[Any, ...]] = {
    "binaryK": (BinaryK(28, 21), BinaryK(28, 22), BinaryK(29, 22)),
    "superfp": (
        SuperFP(18, 6, 40, 31),
        SuperFP(19, 6, 40, 31),
        SuperFP(19, 6, 48, 31),
    ),
}
# binary64's bound, P = 51, for the binary64 kernels' cases.
ODD_FAMILIES64: dict[str, tuple[Any, ...]] = {
    "binaryK_wide": (BinaryK(60, 50), BinaryK(60, 51), BinaryK(61, 51)),
    "superfp_wide": (
        SuperFP(49, 8, 200, 127),
        SuperFP(50, 8, 200, 127),
        SuperFP(50, 8, 240, 127),
    ),
}


class _OddReference(_Reference):
    """_Reference with each carrier operation a format rounds next exact."""

    def __init__(self, a, b, mul, add, outer, mode):
        super().__init__(a, b, mul, add, outer, mode)
        self.formats = (mul, add, outer)
        self.mode = mode

    @staticmethod
    def _exact(t):
        return [Fraction(v) for v in t.double().flatten().tolist()]

    def _rounded(self, fmt, values):
        q = _quantize64(_ro53(values), fmt, self.mode)
        return q.to(self.zero.dtype).reshape(self.zero.shape)

    def rounded_product(self, x, y):
        X, Y = self._exact(x), self._exact(y)
        return self._rounded(self.formats[0], [p * q for p, q in zip(X, Y, strict=True)])

    def rounded_sum(self, x, y):
        if self.formats[1] is None:
            return x + y
        X, Y = self._exact(x), self._exact(y)
        return self._rounded(self.formats[1], [p + q for p, q in zip(X, Y, strict=True)])

    def rounded_diff(self, x, y):
        if self.formats[1] is None:
            return x - y
        X, Y = self._exact(x), self._exact(y)
        return self._rounded(self.formats[1], [p - q for p, q in zip(X, Y, strict=True)])

    def rounded_fma(self, x, y, z):
        X, Y, Z = self._exact(x), self._exact(y), self._exact(z)
        exact = [p * q + r for p, q, r in zip(X, Y, Z, strict=True)]
        return self._rounded(self.formats[1], exact)

    def folded(self, tot, x):
        if self.formats[2] is None:
            return tot + x
        T, X = self._exact(tot), self._exact(x)
        return self._rounded(self.formats[2], [p + q for p, q in zip(T, X, strict=True)])


def _odd_operands(M, K, N, device, dtype):
    """Operands whose carrier sums are inexact at the carrier's last bits:
    exponents spread over 2^-10..2^10, and pairs of products that nearly
    cancel."""
    g = torch.Generator().manual_seed(K * 7919 + M)
    exps = torch.randint(-10, 11, (M, K), generator=g).double()
    a = torch.randn(M, K, generator=g, dtype=torch.float64) * torch.pow(2.0, exps)
    b = torch.randn(K, N, generator=g, dtype=torch.float64)
    for k in range(0, min(K, 8) - 1, 2):
        a[:, k + 1] = a[:, k]
        b[k + 1] = -b[k] * (1 + 2.0 ** -(9 + 3 * k))
    return a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)


def _odd_mac(kind, fmts, algorithm, mode, block_size=None, outer=None, carrier_rounding=ODD):
    narrow, wide, _ = fmts
    extra: dict[str, Any] = dict(
        rounding=mode,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        outer=outer,
        carrier_rounding=carrier_rounding,
    )
    if kind == "split":
        return SplitMac(narrow, wide, **extra), (narrow, wide)
    if kind == "split_exact_sum":
        return SplitMac(narrow, None, **extra), (narrow, None)
    return FusedMac(wide, **extra), (None, wide)


def _odd_case(device, kind, fmts, algorithm, mode, block_size, outer, K, dtype):
    """The odd kernel's result, and _OddReference's."""
    a, b = _odd_operands(5, K, 3, device, dtype)
    mac, (mul, add) = _odd_mac(kind, fmts, algorithm, mode, block_size, outer)
    got = qmm(a, b, mac).cpu()
    ref = _OddReference(a.cpu(), b.cpu(), mul, add, outer, mode).run(algorithm, block_size)
    return got, ref


# KAHAN, then BLOCK and TREE each with a block inside a slab and one past it,
# one with the outer format and one without.
_ODD_RUNS = (
    (KAHAN, None, False),
    (BLOCK, 4, True),
    (BLOCK, 32, False),
    (TREE, 4, False),
    (TREE, 32, True),
)


def _odd_check(device, kind, fmts, mode, dtype, Ks=(17, 40)):
    for algorithm, block_size, with_outer in _ODD_RUNS:
        if algorithm is TREE and kind == "fused":
            continue
        outer = fmts[2] if with_outer else None
        for K in Ks:
            got, ref = _odd_case(device, kind, fmts, algorithm, mode, block_size, outer, K, dtype)
            assert torch.equal(got, ref), (
                f"{algorithm.name} {kind} {mode.name} block_size={block_size} outer={outer} K={K}"
            )


_ODD_ACC_GRID = list(
    dict.fromkeys(
        [
            (fam, kind, mode)
            for fam in ODD_FAMILIES
            for kind in ("split", "split_exact_sum", "fused")
            for mode in (RoundMode.RNE, RoundMode.RU)
        ]
        + [
            (fam, kind, mode)
            for fam, kind in (("binaryK", "split"), ("superfp", "fused"))
            for mode in DETERMINISTIC
        ]
    )
)


@requires_odd_accumulated
@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("family,kind,mode", _ODD_ACC_GRID, ids=str)
def test_the_odd_accumulators_round_each_exact_step(device, family, kind, mode):
    _odd_check(device, kind, ODD_FAMILIES[family], mode, torch.float32)


@requires_odd_accumulated
@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("family", list(ODD_FAMILIES64))
@pytest.mark.parametrize("kind", ["split", "split_exact_sum", "fused"])
@pytest.mark.parametrize("mode", [RoundMode.RNE, RoundMode.RU, RoundMode.RZ], ids=lambda m: m.name)
def test_the_odd_accumulators_in_binary64(device, family, kind, mode):
    _odd_check(device, kind, ODD_FAMILIES64[family], mode, torch.float64, Ks=(40,))


@requires_odd_accumulated
@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "pair,mode",
    [(("binaryK", "superfp"), m) for m in DETERMINISTIC]
    + [(("superfp", "binaryK"), m) for m in (RoundMode.RNE, RoundMode.RU, RoundMode.RO)],
    ids=str,
)
def test_the_odd_cross_family_accumulators(device, pair, mode):
    """A binaryK multiply with a superfp accumulate, and the reverse: the outer
    format is the accumulate format's family."""
    mul_family, acc_family = pair
    fmts = (ODD_FAMILIES[mul_family][0], ODD_FAMILIES[acc_family][1], ODD_FAMILIES[acc_family][2])
    _odd_check(device, "split", fmts, mode, torch.float32)


@requires_odd_accumulated
@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("mode", [RoundMode.RNE, RoundMode.RU], ids=lambda m: m.name)
def test_the_default_step_double_rounds_where_the_odd_one_does_not(device, algorithm, mode):
    """What the odd step is for: on these operands the default step's carrier
    rounding moves the format's result, KAHAN's compensation included (under
    RNE), and the odd step's result is the exact reduction's. So the cases
    above tell the two steps apart."""
    fmts = ODD_FAMILIES["binaryK"]
    block_size = None if algorithm is KAHAN else 4
    outer = None if algorithm is KAHAN else fmts[2]
    a, b = _odd_operands(5, 40, 3, device, torch.float32)
    ref = _OddReference(a.cpu(), b.cpu(), fmts[0], fmts[1], outer, mode).run(algorithm, block_size)
    odd, _ = _odd_mac("split", fmts, algorithm, mode, block_size, outer)
    nearest, _ = _odd_mac("split", fmts, algorithm, mode, block_size, outer, RoundMode.RNE)
    assert torch.equal(qmm(a, b, odd).cpu(), ref)
    assert not torch.equal(qmm(a, b, nearest).cpu(), ref)


@requires_odd_accumulated
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["b32", "b64"])
@pytest.mark.parametrize("mode", DETERMINISTIC, ids=lambda m: m.name)
def test_the_cpu_and_cuda_odd_accumulators_agree_word_for_word(dtype, mode):
    """Every odd accumulated op, on shapes past a tile, NaN-free operands."""
    word = torch.int32 if dtype is torch.float32 else torch.int64
    a, b = _odd_operands(33, 70, 17, "cpu", dtype)
    bk, sf = ODD_FAMILIES["binaryK"], ODD_FAMILIES["superfp"]
    macs = []
    for algorithm, block_size, with_outer in _ODD_RUNS:
        for kind in ("split", "split_exact_sum", "fused"):
            if algorithm is TREE and kind == "fused":
                continue
            for fmts in (bk, sf, (bk[0], sf[1], sf[2]), (sf[0], bk[1], bk[2])):
                if kind != "split" and type(fmts[0]) is not type(fmts[1]):
                    continue
                outer = fmts[2] if with_outer else None
                macs.append(_odd_mac(kind, fmts, algorithm, mode, block_size, outer)[0])
    for mac in macs:
        cpu = qmm(a, b, mac)
        cuda = qmm(a.cuda(), b.cuda(), mac).cpu()
        assert torch.equal(cpu.view(word), cuda.view(word)), mac


@requires_odd_accumulated
@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("algorithm", [KAHAN, BLOCK, TREE], ids=lambda a: a.name)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_odd_sr_is_seeded_and_bracketed(device, algorithm, dtype):
    """Under SR the odd accumulators draw as the default ones do: a seed
    repeats a result, another seed moves it, and a one-step reduction lands
    on one of the two neighbours of the exact product."""
    fmt = BinaryK(16, 11, prng_bits=8)
    block_size = None if algorithm is KAHAN else 4
    mac = SplitMac(
        fmt,
        fmt,
        rounding=RoundMode.SR,
        accumulate_algorithm=algorithm,
        block_size=block_size,
        carrier_rounding=ODD,
    )
    a, b = _odd_operands(9, 40, 7, device, dtype)
    torch.manual_seed(5)
    first = qmm(a, b, mac)
    torch.manual_seed(5)
    assert torch.equal(qmm(a, b, mac), first)
    torch.manual_seed(6)
    assert not torch.equal(qmm(a, b, mac), first)
    x = torch.full((4000, 1), 1.3, device=device, dtype=dtype)
    y = torch.full((1, 1), 0.7, device=device, dtype=dtype)
    one = qmm(x, y, SplitMac(fmt, None, rounding=RoundMode.SR, accumulate_algorithm=algorithm,
                             block_size=block_size, carrier_rounding=ODD)).flatten()  # fmt: skip
    lo = Quant(fmt, RoundMode.RD)(x[:1] * y).item()
    hi = Quant(fmt, RoundMode.RU)(x[:1] * y).item()
    assert set(one.unique().tolist()) == {lo, hi}


@requires_odd_accumulated
def test_the_odd_accumulated_specs_are_the_flat_wrappers():
    """Both API tiers resolve an odd accumulated mac to one spec."""
    bk = BinaryK(16, 11)
    mac = SplitMac(
        BinaryK(8, 4),
        bk,
        accumulate_algorithm=BLOCK,
        block_size=8,
        outer=BinaryK(20, 14),
        rounding=RoundMode.RU,
        carrier_rounding=ODD,
    )
    spec = spec_for_mac(mac)
    assert str(spec.op).endswith("custom_matmul_binaryK_accumulated_odd.default")
    a, b = _operands(4, 24, 3, "cpu")
    flat = binaryK_matmul(
        a, b, mul_K=8, mul_P=4, acc_K=16, acc_P=11, accumulate_algorithm=BLOCK, block_size=8,
        outer_K=20, outer_P=14, rounding_mode=RoundMode.RU, carrier_rounding=ODD,
    )  # fmt: skip
    assert torch.equal(flat, qmm(a, b, mac))


def test_the_odd_accumulators_bound_the_outer_format():
    """The outer format's cast rounds an odd sum too, so it is held to the
    same bound as the mac's formats."""
    a = torch.ones(2, 2)
    with pytest.raises(ValueError, match="outer format"):
        binaryK_matmul(
            a, a, mul_K=8, mul_P=4, acc_K=16, acc_P=11, accumulate_algorithm=BLOCK,
            block_size=4, outer_K=30, outer_P=23, carrier_rounding=ODD,
        )  # fmt: skip
    mac = SplitMac(BinaryK(8, 4), BinaryK(16, 11), accumulate_algorithm=TREE, block_size=4,
                   outer=BinaryK(30, 23), carrier_rounding=ODD)  # fmt: skip
    with pytest.raises(ValueError, match="outer format"):
        qmm(a, a, mac)


@pytest.mark.skipif(
    not HAS_ODD or HAS_ODD_ACCUMULATED,
    reason="the odd accumulated kernels are built (or no odd kernel is)",
)
def test_without_the_flag_the_odd_accumulators_raise_naming_it():
    a = torch.ones(2, 8)
    mac = FusedMac(BinaryK(8, 4), accumulate_algorithm=KAHAN, carrier_rounding=ODD)
    with pytest.raises(RuntimeError, match="MPTORCH_ODD_ACCUMULATED=1"):
        qmm(a, a.T, mac)


def test_every_odd_accumulated_unit_includes_the_overloads():
    """Each of the 36 instantiation units of the odd step under KAHAN, BLOCK
    and TREE (18 CPU, 18 CUDA) includes common/carrier_odd_accumulate.h, whose
    AccumulateFamily<OddArgs<B>> it cannot compile without, and a CPU one
    also cpu/custom_matmul_odd_kernel.h, which every CPU odd unit includes so
    that all of them see one set of the tile trait's specializations."""
    csrc = Path(__file__).resolve().parents[1] / "mptorch" / "csrc"
    stem = re.compile(r"_(kahan|block|tree)_odd(_f64)?\.(cpp|cu)$")
    units = sorted(
        p for d in ("cpu", "cuda") for p in (csrc / d / "inst").iterdir() if stem.search(p.name)
    )
    assert len(units) == 36
    for unit in units:
        text = unit.read_text()
        assert '#include "../../common/carrier_odd_accumulate.h"' in text, unit.name
        if unit.parent.parent.name == "cpu":
            assert '#include "../custom_matmul_odd_kernel.h"' in text, unit.name
