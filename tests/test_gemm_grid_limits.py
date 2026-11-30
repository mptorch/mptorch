"""The CUDA GEMM past its grid's per-launch limits.

The kernel computes one 16 x 16 output tile per block, with the row tiles on
gridDim.y and the batch on gridDim.z, both capped at 65,535 per launch. Past a
cap the launcher splits the work into several launches (a row-tile or batch
base per launch), so M above 65,535 x 16 = 1,048,560 rows and a batch above
65,535 elements give exactly what one launch would. Rows on both sides of the
split are checked against the CPU kernel, and the stochastic streams against
a batched spelling that needs no split. Every launch is checked, so a launch
the runtime refuses raises at its own call instead of returning an unwritten
result.
"""

from typing import Any

import pytest
import torch

from mptorch.number import AccumulateAlgorithm, RoundMode
from mptorch.quant import (
    binaryK_matmul,
    binaryK_matmul_fma,
    binaryK_matmul_mixed,
    fixedpoint_matmul,
)
from tests.markers import requires_cuda

ROW_LIMIT = 65535 * 16  # the rows one launch covers
M = ROW_LIMIT + 1_003  # past the limit and not a multiple of 16
K, N = 9, 8

BK: dict[str, Any] = dict(mul_K=8, mul_P=4)


def _rows(m: int) -> torch.Tensor:
    """The rows a split can get wrong: the first, both sides of the split, the last."""
    edges = [0, ROW_LIMIT - 16, ROW_LIMIT, m - 32]
    return torch.cat([torch.arange(e, min(e + 32, m)) for e in edges])


def _check_rows(op, a: torch.Tensor, b: torch.Tensor, trans_a: bool = False, **kw) -> None:
    got = op(a.cuda(), b.cuda(), trans_a=trans_a, **kw)
    rows = _rows(got.shape[0])
    a_rows = a[:, rows] if trans_a else a[rows]
    ref = op(a_rows, b, trans_a=trans_a, **kw)
    assert torch.equal(got[rows.cuda()].cpu(), ref)


@pytest.fixture(scope="module")
def operands():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(M, K, generator=g)
    b = torch.randn(K, N, generator=g)
    return a, b


@requires_cuda
def test_split_mac_past_the_row_limit(operands):
    a, b = operands
    _check_rows(binaryK_matmul, a, b, **BK)


@requires_cuda
def test_fused_mac_past_the_row_limit(operands):
    a, b = operands
    _check_rows(binaryK_matmul_fma, a, b, fma_K=8, fma_P=4)


@requires_cuda
def test_block_accumulation_past_the_row_limit(operands):
    a, b = operands
    _check_rows(
        binaryK_matmul, a, b, accumulate_algorithm=AccumulateAlgorithm.BLOCK, block_size=16, **BK
    )


@requires_cuda
def test_transposed_a_past_the_row_limit(operands):
    """A stored transposed is addressed with M as its leading dimension, so a
    split must keep the full M, not the launch's share of it."""
    a, b = operands
    _check_rows(binaryK_matmul, a.T.contiguous(), b, trans_a=True, **BK)


@requires_cuda
def test_fixed_point_past_the_row_limit(operands):
    a, b = operands
    _check_rows(fixedpoint_matmul, a, b, mul_wl=8, mul_fl=4, acc_wl=16, acc_fl=8)


@requires_cuda
def test_palette_past_the_row_limit(operands):
    """The palette entry is read per output element from the precision map,
    whose row is the element's global row."""
    a, b = operands
    idx = torch.randint(0, 2, (M, N), generator=torch.Generator().manual_seed(1))
    pal: dict[str, Any] = dict(mul_K=[8, 6], mul_P=[4, 3])
    got = binaryK_matmul_mixed(a.cuda(), b.cuda(), idx.cuda(), **pal)
    rows = _rows(M)
    ref = binaryK_matmul_mixed(a[rows], b, idx[rows], **pal)
    assert torch.equal(got[rows.cuda()].cpu(), ref)


@requires_cuda
def test_sr_past_the_row_limit_matches_the_batched_spelling():
    """The SR stream is keyed on the element's index into [batch, M, N], so a
    2D call of 2h rows (split, h > ROW_LIMIT / 2) draws what a batched call of
    two h-row elements (no split) draws."""
    h = ROW_LIMIT // 2 + 4_001
    g = torch.Generator().manual_seed(2)
    a = torch.randn(2 * h, K, generator=g).cuda()
    b = torch.randn(K, N, generator=g).cuda()
    fmt: dict[str, Any] = dict(rounding_mode=RoundMode.SR, mul_prng_bits=5, acc_prng_bits=5, **BK)
    torch.manual_seed(1234)
    flat = binaryK_matmul(a, b, **fmt)
    torch.manual_seed(1234)
    batched = binaryK_matmul(a.view(2, h, K), b.expand(2, K, N).contiguous(), **fmt)
    assert torch.equal(flat, batched.reshape(2 * h, N))
    torch.manual_seed(4321)  # the control: another seed draws other words
    assert not torch.equal(flat, binaryK_matmul(a, b, **fmt))


@requires_cuda
def test_batch_past_the_grid_limit():
    """A batch above gridDim.z's 65,535 is split into launches too."""
    batch = 65535 + 7
    g = torch.Generator().manual_seed(3)
    a = torch.randn(batch, 3, 5, generator=g)
    b = torch.randn(batch, 5, 2, generator=g)
    fmt: dict[str, Any] = dict(fma_K=8, fma_P=4)
    got = binaryK_matmul_fma(a.cuda(), b.cuda(), **fmt).cpu()
    assert torch.equal(got, binaryK_matmul_fma(a, b, **fmt))
