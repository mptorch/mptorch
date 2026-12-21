"""
``ScaledQuant``: scale into a format's range, round, and scale back.

``mptorch/quant/scaled.py`` computes ``s = target / max|x|`` in the carrier,
multiplies a carrier copy of ``x`` by it, rounds the copy to the format in
place, divides it back and narrows the result to ``x``'s dtype once. The
tests hold it to that statement written out with plain torch operations
(tier 3), to the class the FP8 tutorial used to define for itself, and to its
own granularities computed one slice at a time; then they cover the scale's
options, the inputs that get a scale of 1, the dtypes and carriers, the
errors, and its use in a layer, recomputed in backward and compiled.

On MPS, torch's own elementwise arithmetic flushes binary32 subnormals, so the
data here stay in the normal range, where the GPU computes what the CPU does.
"""

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from mptorch import E4M3, E5M2, OFP8_E4M3, BinaryK, FixedPoint, RoundMode, SaturationMode, SuperFP
from mptorch.number import MXFP8_E4M3
from mptorch.quant import QLinear, Quant, ScaledQuant
from mptorch.quant.ops._checks import _narrowed
from tests.markers import available_devices, cuda_devices, float64_devices
from tests.test_recompute import _equal, _formats, _step

SAT = SaturationMode.SAT_FINITE
SR = RoundMode.SR
# The finite domain's SatFinite, as the tutorial built them: `domain=None`
# lets the mode choose the domain, where `replace` alone would keep E4M3's
# extended one (SatFinite there, which saturates at 448).
E4M3_SAT = replace(E4M3, saturation=SAT, domain=None)
E5M2_SAT = replace(E5M2, saturation=SAT, domain=None)

# (format, rounding, target): the OCP layouts as the FP8 recipes scale them,
# a format's own largest value, the other two families, stochastic rounding.
CASES = [
    (E4M3_SAT, RoundMode.RNE, 448.0),
    (E5M2_SAT, RoundMode.RNE, 57344.0),
    (BinaryK(8, 4, prng_bits=8, saturation=SAT), SR, None),
    (BinaryK(8, 3, bias=15, saturation=SAT), RoundMode.RU, None),
    (SuperFP(3, 4, 2, 7, saturation=SAT), RoundMode.RD, None),
    (FixedPoint(8, 4, prng_bits=6), SR, None),
]


def _seeded(device):
    torch.manual_seed(99)
    if device == "cuda":
        torch.cuda.manual_seed_all(99)


def _data(device, dtype=torch.float32, shape=(6, 40)):
    torch.manual_seed(5)
    return (torch.randn(*shape, dtype=torch.float64) * 1e-2).to(dtype).to(device)


def _reference(x, fmt, rounding, target, carrier=None):
    """The statement of ``ScaledQuant``'s ``"tensor"`` granularity, in torch
    operations: widen to the carrier, scale, round, unscale, narrow once."""
    wide = x.dtype is torch.float64 or carrier is torch.float64
    c = torch.float64 if wide else torch.float32
    if target is None:
        target = fmt.max_value if isinstance(fmt, FixedPoint) else fmt.max_finite
    xc = x.to(c)
    s = target / xc.abs().amax().clamp_min(1e-30)
    y = Quant(fmt, rounding)(xc * s) / s
    if y.dtype is x.dtype:
        return y
    return _narrowed(y, x.dtype) if wide else y.to(x.dtype)


def _same_bits(a, b):
    """``torch.equal``, with NaNs equal to NaNs: torch's CUDA arithmetic may
    change a NaN's payload where the quantizers pass it through whole."""
    nan = a.isnan()
    return torch.equal(nan, b.isnan()) and torch.equal(a[~nan], b[~nan])


def _run(device, fn, x):
    _seeded(device)
    return fn(x)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("fmt,rounding,target", CASES, ids=str)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tier3_the_statement_in_torch(device, fmt, rounding, target, dtype):
    x = _data(device, dtype)
    sq = ScaledQuant(fmt, rounding, target=target)
    got = _run(device, sq, x)
    want = _run(device, lambda t: _reference(t, fmt, rounding, target), x)
    assert got.dtype is dtype and torch.equal(got, want)


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("fmt,rounding,target", CASES, ids=str)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_tier3_in_binary64(device, fmt, rounding, target, dtype):
    """A float64 tensor, and a narrower one under ``carrier=torch.float64``,
    round in binary64 and are narrowed once."""
    x = _data(device, dtype)
    sq = ScaledQuant(fmt, rounding, target=target, carrier=torch.float64)
    got = _run(device, sq, x)
    want = _run(device, lambda t: _reference(t, fmt, rounding, target, torch.float64), x)
    assert got.dtype is dtype and torch.equal(got, want)


class _TutorialScaledQuant:
    """The class ``docs/snippets/tutorial/fp8_04_linear.py`` defined before
    the library had one, with the rounding mode added."""

    def __init__(self, fmt, max_finite, rounding=RoundMode.RNE):
        bits = fmt.prng_bits or (8 if rounding.is_stochastic else 0)
        self.q = Quant(
            BinaryK(fmt.K, fmt.P, bias=fmt.bias, prng_bits=bits, saturation=SAT), rounding
        )
        self.max_finite = max_finite

    def __call__(self, t):
        scale = self.max_finite / t.abs().amax().clamp_min(1e-30)
        return self.q(t * scale) / scale


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "fmt,target", [(E4M3, 448.0), (E5M2, 57344.0), (BinaryK(8, 4, prng_bits=8), 448.0)]
)
@pytest.mark.parametrize("rounding", [RoundMode.RNE, RoundMode.RZ, RoundMode.RU, SR])
def test_the_tutorials_class(device, fmt, target, rounding):
    g = _data(device) * 0.1
    tutorial = _TutorialScaledQuant(fmt, target, rounding)
    bits = fmt.prng_bits or (8 if rounding.is_stochastic else 0)
    sq = ScaledQuant(
        BinaryK(fmt.K, fmt.P, bias=fmt.bias, prng_bits=bits, saturation=SAT),
        rounding,
        target=target,
    )
    assert torch.equal(_run(device, sq, g), _run(device, tutorial, g))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_a_row_is_a_tensor(device, axis):
    """``"row"`` scales each slice along ``axis`` as ``"tensor"`` scales a
    tensor of that one slice."""
    x = _data(device, shape=(5, 7, 9))
    x[1] *= 1e4  # rows of different sizes
    got = ScaledQuant(E4M3_SAT, granularity="row", axis=axis)(x)
    moved_x, moved_got = x.movedim(axis, -1), got.movedim(axis, -1)
    per = ScaledQuant(E4M3_SAT)
    for idx in torch.cartesian_prod(*[torch.arange(n) for n in moved_x.shape[:-1]]):
        i = tuple(idx.tolist())
        assert torch.equal(moved_got[i], per(moved_x[i]))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("length,block_size", [(32, 8), (30, 8), (5, 8)])
def test_a_block_is_a_tensor(device, length, block_size):
    """``"block"`` scales each block, the last one shorter when the length is
    not a multiple of the block size, as ``"tensor"`` scales that block."""
    x = _data(device, shape=(3, length))
    got = ScaledQuant(E4M3_SAT, granularity="block", block_size=block_size)(x)
    per = ScaledQuant(E4M3_SAT)
    for r in range(x.shape[0]):
        for start in range(0, length, block_size):
            sl = slice(start, start + block_size)
            assert torch.equal(got[r, sl], per(x[r, sl]))
    # along the other axis: blocks of rows 0-1 and row 2 in each column
    down = ScaledQuant(E4M3_SAT, granularity="block", block_size=2, axis=0)(x)
    for c in range(length):
        assert torch.equal(down[0:2, c], per(x[0:2, c]))
        assert torch.equal(down[2:, c], per(x[2:, c]))


@pytest.mark.parametrize("device", available_devices)
def test_a_power_of_two_scale(device):
    """``pow2`` rounds the scale down to a power of two: the largest
    magnitude lands in ``(target / 2, target]``, and the result is the format
    applied to ``x * s``, divided by ``s``, with no other rounding."""
    for amax in (1e-3, 112.0, 0.4375, 3.0e-5):  # 448 / 112 is exactly 4
        x = torch.tensor([amax, -amax / 3, amax / 7, 0.0], device=device)
        s = 2.0 ** math.floor(math.log2(448.0 / amax))
        s = s / 2 if s > 448.0 / amax else s
        got = ScaledQuant(E4M3_SAT, pow2=True)(x)
        assert torch.equal(got, Quant(E4M3_SAT)(x * s) / s)
        assert 224.0 < amax * s <= 448.0


@pytest.mark.parametrize("device", available_devices)
def test_a_margin(device):
    x = _data(device)
    got = ScaledQuant(E4M3_SAT, margin=2)(x)
    assert torch.equal(got, _reference(x, E4M3_SAT, RoundMode.RNE, E4M3_SAT.max_finite / 4))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_a_non_finite_element_gives_a_scale_of_1(device, bad):
    x = _data(device)
    x[0, 3] = bad
    assert _same_bits(ScaledQuant(E4M3_SAT)(x), Quant(E4M3_SAT)(x))
    # per row: only the row that holds it is scaled by 1
    rows = ScaledQuant(E4M3_SAT, granularity="row")(x)
    assert _same_bits(rows[0], Quant(E4M3_SAT)(x[0]))
    assert torch.equal(rows[1:], ScaledQuant(E4M3_SAT, granularity="row")(x[1:]))


@pytest.mark.parametrize("device", available_devices)
def test_zeros_and_tiny_tensors(device):
    zeros = torch.zeros(3, 4, device=device)
    assert torch.equal(ScaledQuant(E4M3_SAT)(zeros), zeros)
    rows = torch.stack([torch.zeros(4), torch.full((4,), 0.5)]).to(device)
    assert torch.equal(
        ScaledQuant(E4M3_SAT, granularity="row")(rows)[0], torch.zeros(4, device=device)
    )
    # a target so large that target / eps overflows binary32: scaled by 1
    huge = ScaledQuant(BinaryK(16, 8, saturation=SAT), target=1e30)
    tiny = torch.full((4,), 1e-35, device=device)
    assert torch.equal(huge(tiny), Quant(BinaryK(16, 8, saturation=SAT))(tiny))
    assert ScaledQuant(E4M3_SAT)(torch.empty(0, 3, device=device)).shape == (0, 3)


@pytest.mark.parametrize("device", available_devices)
def test_float16_is_scaled_in_the_carrier(device):
    """E5M2's 57344 over a gradient of size 1e-3 is a scale of 5.7e7, past
    float16's range: computed in binary32, the result is finite."""
    g = _data(device, torch.float16) * 0.1
    out = ScaledQuant(E5M2_SAT, target=57344.0)(g)
    assert out.dtype is torch.float16 and out.isfinite().all()
    assert (out == 0).sum() < (Quant(E5M2)(g) == 0).sum()


@pytest.mark.parametrize("device", available_devices)
def test_the_input_is_not_written(device):
    x = _data(device)
    before = x.clone()
    for sq in (ScaledQuant(E4M3_SAT), ScaledQuant(E4M3_SAT, granularity="row")):
        sq(x)
        sq(x.mT)  # a strided view too
    assert torch.equal(x, before)


def test_carrier_float32_on_float64_raises():
    with pytest.raises(ValueError, match="narrower than float64"):
        ScaledQuant(E4M3_SAT, carrier=torch.float32)(torch.ones(3, dtype=torch.float64))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(fmt=MXFP8_E4M3), TypeError),
        (dict(fmt="E4M3"), TypeError),
        (dict(target=0.0), ValueError),
        (dict(target=float("inf")), ValueError),
        (dict(eps=0.0), ValueError),
        (dict(granularity="channel"), ValueError),
        (dict(granularity="block"), ValueError),
        (dict(granularity="block", block_size=0), ValueError),
        (dict(block_size=32), ValueError),
        (dict(carrier="float64"), TypeError),
        (dict(carrier=torch.float16), ValueError),
    ],
)
def test_construction_errors(kwargs, error):
    arguments: dict[str, Any] = {"fmt": E4M3_SAT, **kwargs}
    with pytest.raises(error):
        ScaledQuant(**arguments)


def test_defaults():
    assert ScaledQuant(E4M3).target == E4M3.max_finite
    assert ScaledQuant(FixedPoint(8, 4)).target == FixedPoint(8, 4).max_value
    assert ScaledQuant(E4M3) == ScaledQuant(E4M3, target=E4M3.max_finite)
    assert hash(ScaledQuant(E4M3)) == hash(ScaledQuant(E4M3))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("kind", ["linear", "conv2d", "matmul"])
def test_recomputed_in_backward(device, kind):
    """A layer that runs it again in backward gets the gradients of the saved
    copy, bit for bit, under stochastic rounding too."""
    q = ScaledQuant(BinaryK(8, 4, prng_bits=8, saturation=SAT), SR)
    kept = _step(kind, device, _formats(kind, q, flags=(False, False)))
    again = _step(kind, device, _formats(kind, q, flags=(True, True)))
    _equal(kept, again)


@pytest.mark.parametrize("device", available_devices)
def test_compiles(device):
    sq = ScaledQuant(E4M3_SAT, granularity="block", block_size=16, pow2=True)
    x = _data(device, shape=(4, 40))
    torch._dynamo.reset()
    assert torch.equal(torch.compile(sq, backend="aot_eager", fullgraph=True)(x), sq(x))
    layer = QLinear(40, 8).to(device)
    layer.formats.input_quant = layer.formats.weight_quant = ScaledQuant(E4M3_SAT)
    xr = x.clone().requires_grad_(True)
    eager = layer(xr)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)(xr)
    assert torch.equal(eager, compiled)


# --- unfused non-last-axis fallback against the five-pass spelling ------------------
#
# When the scaled axis is not the last dimension (``axis != -1``), ScaledQuant
# takes its unfused path rather than the fused kernel. Hold those layouts to
# the explicit five-pass reference spelling across formats, dtypes, and carriers.

UNFUSED_LAYOUTS = [
    ("row", None, 0, (3, 5, 9)),
    ("block", 7, 1, (5, 30, 2)),  # another axis, and a shorter last block
]


def _five_passes(sq, x, device):
    """The five-pass spelling: a carrier copy of ``x``, scaled, rounded and
    unscaled in place, one view per scale, then narrowed to ``x``'s dtype."""
    wide = x.dtype is torch.float64 or sq.carrier is torch.float64
    carrier = torch.float64 if wide else torch.float32
    y = x.to(carrier, memory_format=torch.contiguous_format, copy=True)
    if sq.granularity == "tensor":
        views = [y]
        scales = [sq._scale(y.abs().amax())]
    else:
        moved = y.movedim(sq.axis, -1)
        step = moved.shape[-1] if sq.granularity == "row" else sq.block_size
        views = [moved[..., i : i + step] for i in range(0, moved.shape[-1], step)]
        scales = [sq._scale(v.abs().amax(-1, keepdim=True)) for v in views]
    for v, sv in zip(views, scales, strict=True):
        v.mul_(sv)
    _seeded(device)
    Quant(sq.fmt, sq.rounding, inplace=True)(y)
    for v, sv in zip(views, scales, strict=True):
        v.div_(sv)
    if x.dtype is carrier:
        return y
    return _narrowed(y, x.dtype) if wide else y.to(x.dtype)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("fmt,rounding,target", CASES, ids=str)
@pytest.mark.parametrize("granularity,block_size,axis,shape", UNFUSED_LAYOUTS, ids=str)
def test_unfused_non_last_axis_matches_five_passes(
    device, fmt, rounding, target, granularity, block_size, axis, shape
):
    for dtype in (torch.float32, torch.bfloat16):
        x = _data(device, dtype, shape) * torch.logspace(-3, 3, shape[-1], device=device).to(dtype)
        sq = ScaledQuant(
            fmt,
            rounding,
            target=target,
            granularity=granularity,
            block_size=block_size,
            axis=axis,
        )
        got = _run(device, sq, x)
        assert got.dtype is dtype and got.shape == x.shape and got.is_contiguous()
        assert torch.equal(got, _five_passes(sq, x, device))
        strided = x.mT
        assert torch.equal(_run(device, sq, strided), _five_passes(sq, strided, device))


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("granularity,block_size,axis,shape", UNFUSED_LAYOUTS, ids=str)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_unfused_non_last_axis_in_binary64(device, granularity, block_size, axis, shape, dtype):
    for fmt, rounding, target in (CASES[0], CASES[2], CASES[4], CASES[5]):
        x = _data(device, dtype, shape)
        sq = ScaledQuant(
            fmt,
            rounding,
            target=target,
            granularity=granularity,
            block_size=block_size,
            axis=axis,
            carrier=torch.float64,
        )
        got = _run(device, sq, x)
        assert got.dtype is dtype and torch.equal(got, _five_passes(sq, x, device))


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "granularity,block_size,axis", [("tensor", None, -1), ("row", None, 0), ("block", 6, -1)]
)
def test_compiles_on_every_layout(device, dtype, granularity, block_size, axis):
    """Strided views take a copy and an in-place op under compile, with the same values."""
    sq = ScaledQuant(
        BinaryK(8, 4, prng_bits=8, saturation=SAT),
        SR,
        granularity=granularity,
        block_size=block_size,
        axis=axis,
    )
    x = _data(device, dtype, (4, 20))
    eager = _run(device, sq, x)
    torch._dynamo.reset()  # each case compiles ScaledQuant.__call__ for its own layout
    compiled = _run(device, torch.compile(sq, backend="aot_eager", fullgraph=True), x)
    assert torch.equal(eager, compiled)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiles_on_a_transposed_input(device, dtype, backend):
    """A transposed input, as simulate passes GPT-2's Conv1D weight: compiled,
    the carrier tensor stays contiguous for the in-place rounding (functionalized,
    an ``out=`` product took the input's strides, and the rounding refused it)."""
    sq_tensor = ScaledQuant(BinaryK(8, 4, saturation=SAT), granularity="tensor", axis=-1)
    sq_row = ScaledQuant(BinaryK(8, 4, saturation=SAT), granularity="row", axis=0)

    def fn(t):
        return sq_tensor(t), sq_row(t)

    x = _data(device, dtype, (20, 12)).mT
    eager_t, eager_r = _run(device, fn, x)
    torch._dynamo.reset()
    comp_t, comp_r = _run(device, torch.compile(fn, backend=backend, fullgraph=True), x)
    for eager, compiled in ((eager_t, comp_t), (eager_r, comp_r)):
        if backend == "inductor" and device == "cuda" and dtype is torch.float32:
            # Inductor's division by the scale can differ from eager's in the last place
            torch.testing.assert_close(compiled, eager, rtol=2**-20, atol=0)
        else:
            assert torch.equal(eager, compiled)


# --- the fused op -------------------------------------------------------------------
#
# With one scale for the tensor or the scaled axis last, a call is one pass of
# the fused op (csrc/common/scaled_quant_host.h) after the largest magnitudes
# are found; anywhere else it is the unfused spelling, which the tests above
# hold to the statement. The fused op gives the unfused spelling's bits on the
# CPU and CUDA. On MPS, PyTorch's own arithmetic in the unfused spelling
# flushes binary32 subnormals and the Metal kernel does not, so MPS's fused op
# is held to the CPU's in ``tests/test_mps.py`` instead.

FUSED_CASES = CASES + [
    (BinaryK(8, 4, prng_bits=8, saturation=SAT), RoundMode.SR_B, None),
    (BinaryK(8, 3, bias=15, saturation=SAT), RoundMode.RO, None),
    (SuperFP(3, 4, 2, 7, prng_bits=8, saturation=SAT), SR, None),
    (FixedPoint(8, 4), RoundMode.RZ, None),
]
LAYOUTS = [
    ("tensor", None, (6, 40)),
    ("tensor", None, (77,)),
    ("tensor", None, (2, 3, 13)),
    ("row", None, (6, 40)),
    ("row", None, (3, 5, 9)),
    ("block", 8, (6, 40)),
    ("block", 7, (5, 30)),  # a shorter last block
    ("block", 3, (2, 2, 2)),  # rows shorter than a vector
    ("block", 64, (4, 30)),  # a block longer than the row
]
# The devices where torch's own arithmetic, which the unfused call runs, is
# IEEE's. MPS is not one: it flushes binary32 subnormals, so tests/test_mps.py
# holds its fused kernel to the CPU instead. The list is spelled out because
# available_devices holds pytest.param values, which no string compares equal to.
UNFUSED_TWIN_DEVICES = ["cpu", *cuda_devices]


def _fused_and_unfused(sq, x, device):
    wide = x.dtype is torch.float64 or sq.carrier is torch.float64
    fused = _run(device, sq, x)
    unfused = _run(device, lambda t: sq._unfused_call(t, wide), x)
    return fused, unfused


def _spread(device, dtype, shape):
    return _data(device, dtype, shape) * torch.logspace(-3, 3, shape[-1], device=device).to(dtype)


# Orthogonal factoring of (case, layout, dtype):
# 1) every FUSED_CASE on a representative block layout + float32
# 2) every LAYOUT on deterministic + stochastic formats + float32
# 3) every storage dtype on representative formats and layouts
_FUSED_GRID = list(
    dict.fromkeys(
        [(case, LAYOUTS[6], torch.float32) for case in FUSED_CASES]
        + [
            (case, layout, torch.float32)
            for case in (FUSED_CASES[0], FUSED_CASES[2])
            for layout in LAYOUTS
        ]
        + [
            (case, layout, dtype)
            for case in (FUSED_CASES[0], FUSED_CASES[2], FUSED_CASES[4], FUSED_CASES[5])
            for layout in (LAYOUTS[0], LAYOUTS[3], LAYOUTS[6])
            for dtype in (torch.float16, torch.bfloat16)
        ]
    )
)

_FUSED_GRID64 = list(
    dict.fromkeys(
        [(case, LAYOUTS[6], torch.float64) for case in FUSED_CASES]
        + [
            (case, layout, torch.float64)
            for case in (FUSED_CASES[0], FUSED_CASES[2])
            for layout in LAYOUTS[::2]
        ]
        + [
            (case, layout, dtype)
            for case in (FUSED_CASES[0], FUSED_CASES[2], FUSED_CASES[4], FUSED_CASES[5])
            for layout in (LAYOUTS[0], LAYOUTS[6])
            for dtype in (torch.float32, torch.bfloat16)
        ]
    )
)


@pytest.mark.parametrize("device", UNFUSED_TWIN_DEVICES)
@pytest.mark.parametrize("case,layout,dtype", _FUSED_GRID, ids=str)
def test_the_fused_op_is_the_unfused_spelling(device, case, layout, dtype):
    fmt, rounding, target = case
    granularity, block_size, shape = layout
    x = _spread(device, dtype, shape)
    sq = ScaledQuant(fmt, rounding, target=target, granularity=granularity, block_size=block_size)
    fused, unfused = _fused_and_unfused(sq, x, device)
    assert fused.dtype is dtype and fused.shape == x.shape
    assert torch.equal(fused, unfused)


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("case,layout,dtype", _FUSED_GRID64, ids=str)
def test_the_fused_op_in_binary64(device, case, layout, dtype):
    fmt, rounding, target = case
    granularity, block_size, shape = layout
    x = _data(device, dtype, shape)
    sq = ScaledQuant(
        fmt,
        rounding,
        target=target,
        granularity=granularity,
        block_size=block_size,
        carrier=torch.float64,
    )
    fused, unfused = _fused_and_unfused(sq, x, device)
    assert fused.dtype is dtype and torch.equal(fused, unfused)


@pytest.mark.parametrize("device", available_devices)
def test_the_fused_op_on_special_values_and_layouts(device):
    """Non-finite elements (a scale of 1, NaN positions kept), a strided
    input, a view off a 16-byte boundary, and a power-of-two scale. The fused
    op is held to the unfused call on the same device, and on MPS to the
    CPU's fused op."""
    x = _data(device, shape=(8, 33))
    x[1, 3], x[2, 5], x[5, 0] = float("inf"), float("nan"), float("-inf")
    for sq in (
        ScaledQuant(E4M3_SAT, granularity="row"),
        ScaledQuant(E4M3_SAT, granularity="block", block_size=4, pow2=True),
        ScaledQuant(E5M2_SAT, pow2=True, margin=1),
    ):
        for t in (x, x.mT, x.flatten()[1:]):
            if device == "mps":
                got, want = _run(device, sq, t).cpu(), _run("cpu", sq, t.cpu())
            else:
                got, want = _fused_and_unfused(sq, t, device)
            assert _same_bits(got, want)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "fmt", [BinaryK(8, 4, saturation=SAT), SuperFP(3, 4, 2, 7), FixedPoint(8, 4)], ids=str
)
def test_the_call_runs_the_fused_op_where_it_can(device, fmt, monkeypatch):
    import mptorch.quant.scaled as scaled

    calls = []
    for table in (scaled._FUSED, scaled._FUSED_1PASS):
        for name, op in list(table.items()):
            monkeypatch.setitem(
                table, name, lambda *a, _op=op, **k: calls.append(_op) or _op(*a, **k)
            )
    sq_tensor, sq_block = ScaledQuant(fmt), ScaledQuant(fmt, granularity="block", block_size=4)
    x = _data(device, shape=(4, 16))
    sq_tensor(x)
    sq_block(x)
    assert len(calls) == 2
    ScaledQuant(fmt, granularity="row", axis=0)(x)  # another axis: the unfused spelling
    assert len(calls) == 2


def _op_args(rows, scale, block_size):
    return (rows, scale, block_size, 8, 4, 8, 0, True, 0, 2, 0)


@pytest.mark.parametrize(
    "rows,scale,block_size,match",
    [
        (torch.ones(4, 8, dtype=torch.int32), torch.ones(4, 1), 0, "float32, float64"),
        (torch.ones(32), torch.ones(1, 1), 0, "2D tensor of rows"),
        (torch.ones(4, 8), torch.ones(4, 1, dtype=torch.float64), 0, "values of the carrier"),
        (
            torch.ones(4, 8, dtype=torch.bfloat16),
            torch.ones(4, 1, dtype=torch.bfloat16),
            0,
            "carrier",
        ),
        (torch.ones(4, 8), torch.ones(4), 0, "2D tensor, one row"),
        (torch.ones(4, 8), torch.ones(4, 1), -1, "block_size is 0"),
        (torch.ones(4, 8), torch.ones(4, 2), 0, "takes 4 x 1 scales"),
        (torch.ones(4, 8), torch.ones(4, 2), 3, "takes 4 x 3 scales"),
        (torch.ones(4, 8), torch.ones(3, 1), 0, "takes 4 x 1 scales"),
    ],
)
def test_the_op_refuses_bad_operands_on_every_backend(rows, scale, block_size, match):
    """The CPU and Meta kernels refuse the same operands with the same message."""
    op = torch.ops.mptorch.binaryK_quant_scaled
    with pytest.raises(RuntimeError, match=match) as cpu:
        op(*_op_args(rows, scale, block_size))
    meta_rows = torch.empty_like(rows, device="meta")
    meta_scale = torch.empty_like(scale, device="meta")
    with pytest.raises(RuntimeError) as meta:
        op(*_op_args(meta_rows, meta_scale, block_size))
    assert str(meta.value).split("\n")[0] == str(cpu.value).split("\n")[0]


@pytest.mark.parametrize("device", available_devices)
def test_the_op_on_its_own(device):
    """A direct call: the scale is applied per row and per block as the
    layout says, and an empty tensor returns an empty result."""
    op = torch.ops.mptorch.binaryK_quant_scaled
    rows = _data(device, shape=(3, 10))
    s = torch.tensor([[2.0, 4.0, 8.0]] * 3, device=device)
    got = op(*_op_args(rows, s, 4))
    q = Quant(BinaryK(8, 4))
    want = torch.cat(
        [q(rows[:, :4] * 2) / 2, q(rows[:, 4:8] * 4) / 4, q(rows[:, 8:] * 8) / 8], dim=1
    )
    assert torch.equal(got, want)
    assert op(*_op_args(rows[:0], s[:0], 4)).shape == (0, 10)
    if device == "cuda":
        with pytest.raises(RuntimeError, match="the scales are on cpu"):
            op(*_op_args(rows, s.cpu(), 4))


def _ref_compute_scale(
    amax: torch.Tensor, target: float, margin: int, eps: float, pow2: bool, out_dtype: torch.dtype
) -> torch.Tensor:
    a = amax.to(out_dtype)
    s = target / a.clamp_min(eps)
    if margin:
        s = s / (2.0**margin)
    ok = a.isfinite() & (a > 0) & s.isfinite() & (s > 0)
    s = torch.where(ok, s, torch.ones_like(s))
    if pow2:
        s = torch.exp2(torch.floor(torch.log2(s)))
    return s


_COMPUTE_SCALE_CASES = list(
    dict.fromkeys(
        [
            (in_dt, out_dt, True, 3)
            for in_dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64)
            for out_dt in (torch.float32, torch.float64)
        ]
        + [
            (dt, dt, pow2, margin)
            for dt in (torch.float32, torch.float64)
            for pow2 in (False, True)
            for margin in (0, 3, -2)
        ]
    )
)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize("in_dtype,out_dtype,pow2,margin", _COMPUTE_SCALE_CASES, ids=str)
def test_compute_scale_bit_identity(device, in_dtype, out_dtype, pow2, margin):
    """``_compute_scale`` matches the reference PyTorch formula bit for bit
    across normal, subnormal, zero, infinite, and NaN inputs."""
    if device == "mps" and (in_dtype is torch.float64 or out_dtype is torch.float64):
        pytest.skip("MPS has no float64")
    vals = [
        0.0,
        -0.0,
        1e-45,
        1e-38,
        1e-30,
        1e-20,
        1e-6,
        0.25,
        1.0,
        1.5,
        2.0,
        3.75,
        1e6,
        1e20,
        1e37,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    if in_dtype is torch.float64:
        vals += [1e-320, 1e-308, 1e300, 1.7e308]
    g = torch.Generator().manual_seed(17)
    rand = (torch.rand(64, generator=g, dtype=torch.float64) * 5.0).tolist()
    amax = torch.tensor(vals + rand, dtype=in_dtype, device=device).reshape(2, -1)
    # Also exercise non-contiguous views.
    amax_nc = amax.transpose(0, 1)
    for t in (amax, amax_nc, amax[:, :0]):
        got = torch.ops.mptorch._compute_scale.default(t, 448.0, margin, 1e-30, pow2, out_dtype)
        # On MPS, PyTorch's eager ops flush binary32/bfloat16 subnormals to 0 in
        # `(a > 0)`, while `_compute_scale` preserves exact IEEE subnormal semantics
        # (matching the CPU reference bit for bit).
        ref_in = t.cpu() if device == "mps" else t
        want = _ref_compute_scale(ref_in, 448.0, margin, 1e-30, pow2, out_dtype).to(device)
        assert got.dtype is out_dtype
        assert got.shape == t.shape
        assert torch.equal(got, want)


# --- 2D block / tile scaling --------------------------------------------------------


def _tile_reference_2d(
    x: torch.Tensor,
    sq: ScaledQuant,
    bh: int,
    bw: int,
    axes: tuple[int, int],
) -> torch.Tensor:
    """Reference for 2D ``ScaledQuant``: apply ``granularity="tensor"`` to each
    ``bh x bw`` tile (and shorter edge tiles) independently."""
    tile_sq = ScaledQuant(
        sq.fmt,
        sq.rounding,
        target=sq.target,
        margin=sq.margin,
        granularity="tensor",
        pow2=sq.pow2,
        carrier=sq.carrier,
        eps=sq.eps,
    )
    moved = x.movedim(axes, (-2, -1))
    out = torch.empty_like(moved)
    h, w = moved.shape[-2], moved.shape[-1]
    batch_shape = moved.shape[:-2]
    moved_flat = moved.reshape(-1, h, w)
    out_flat = out.reshape(-1, h, w)
    for b in range(moved_flat.shape[0]):
        for r0 in range(0, h, bh):
            r1 = min(r0 + bh, h)
            for c0 in range(0, w, bw):
                c1 = min(c0 + bw, w)
                out_flat[b, r0:r1, c0:c1] = tile_sq(moved_flat[b, r0:r1, c0:c1])
    return out_flat.reshape(*batch_shape, h, w).movedim((-2, -1), axes)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "shape,block_size,axis",
    [
        ((8, 12), (4, 4), None),  # exact multiples (1 quadrant)
        ((8, 10), (4, 4), None),  # col tail (2 quadrants)
        ((7, 11), (3, 5), None),  # row + col tails (4 quadrants)
        ((3, 4), (8, 8), None),  # tile larger than tensor
        ((7, 11), (3, 5), (1, 0)),  # transposed 2D axes
        ((3, 7, 11), (3, 5), (0, 2)),  # non-adjacent axes on 3D
        ((2, 7, 3, 11), (3, 5), (1, 3)),  # non-adjacent axes on 4D
    ],
    ids=str,
)
def test_2d_block_matches_per_tile_tensor_scaling(device, shape, block_size, axis):
    x = _data(device, shape=shape)
    sq = ScaledQuant(OFP8_E4M3, granularity="block", block_size=block_size, axis=axis)
    axes = (-2, -1) if axis is None else axis
    assert sq.axis == axes
    got = sq(x)
    want = _tile_reference_2d(x, sq, block_size[0], block_size[1], axes)
    assert got.dtype is x.dtype and got.shape == x.shape
    assert torch.equal(got, want)


@pytest.mark.parametrize("device", available_devices)
@pytest.mark.parametrize(
    "fmt,rounding,pow2,margin,dtype",
    [
        (E4M3_SAT, RoundMode.RNE, False, 0, torch.float32),
        (OFP8_E4M3, RoundMode.RU, True, 1, torch.float16),
        (SuperFP(3, 4, 2, 7, saturation=SAT), RoundMode.RD, False, 0, torch.bfloat16),
        (FixedPoint(8, 4), RoundMode.RNE, True, 0, torch.float32),
    ],
    ids=str,
)
def test_2d_block_families_options_and_dtypes(device, fmt, rounding, pow2, margin, dtype):
    x = _data(device, dtype=dtype, shape=(7, 11))
    sq = ScaledQuant(
        fmt,
        rounding,
        granularity="block",
        block_size=(3, 5),
        pow2=pow2,
        margin=margin,
    )
    got = sq(x)
    want = _tile_reference_2d(x, sq, 3, 5, (-2, -1))
    assert got.dtype is dtype
    assert torch.equal(got, want)


@pytest.mark.parametrize("device", float64_devices)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_2d_block_in_binary64(device, dtype):
    x = _data(device, dtype=dtype, shape=(7, 11))
    sq = ScaledQuant(
        OFP8_E4M3,
        granularity="block",
        block_size=(3, 5),
        carrier=torch.float64,
    )
    got = sq(x)
    want = _tile_reference_2d(x, sq, 3, 5, (-2, -1))
    assert got.dtype is dtype
    assert torch.equal(got, want)


@pytest.mark.parametrize("device", available_devices)
def test_2d_block_special_values_isolated_to_their_tile(device):
    """A zero, Inf, or NaN tile falls back to scale=1 for that tile only,
    matching per-tile ``ScaledQuant`` while sibling tiles keep scaling."""
    x = _data(device, shape=(8, 8)) * 1000.0
    x[:4, :4] = 0.0  # all-zero tile
    x[:4, 4:] = 1000.0
    x[0, 4] = float("nan")  # NaN + large finite -> scale=1 -> saturates to 448
    x[4:, :4] = 1000.0
    x[4, 0] = float("inf")  # Inf + large finite -> scale=1 -> saturates to 448
    # x[4:, 4:] stays ordinary finite (~10) and scales normally
    sq = ScaledQuant(OFP8_E4M3, granularity="block", block_size=(4, 4))
    got = sq(x)
    want = _tile_reference_2d(x, sq, 4, 4, (-2, -1))
    assert _same_bits(got, want)
    assert torch.equal(got[:4, :4], torch.zeros(4, 4, device=device))
    assert torch.isnan(got[0, 4])
    assert torch.all(got[1:4, 4:] == OFP8_E4M3.max_finite)
    assert torch.all(got[5:, :4] == OFP8_E4M3.max_finite)


@pytest.mark.parametrize("device", available_devices)
def test_2d_square_tile_is_transpose_invariant(device):
    """Square 2D tiles cover identical sets of elements along both matrix axes,
    so ``sq(W).T`` and ``sq(W.T)`` are bit-identical in deterministic modes."""
    w = _data(device, shape=(11, 13))
    sq = ScaledQuant(OFP8_E4M3, granularity="block", block_size=(4, 4))
    assert torch.equal(sq(w).T, sq(w.T))


@pytest.mark.parametrize("device", available_devices)
def test_2d_block_qlinear_recompute_and_compile(device):
    """DeepSeek-V3-style ``1x128`` activations + ``128x128`` weights work in
    ``QLinear`` with backward recompute (including SR) and ``torch.compile``."""
    a_q = ScaledQuant(OFP8_E4M3, granularity="block", block_size=128)
    w_q = ScaledQuant(OFP8_E4M3, granularity="block", block_size=(128, 128))
    w_q_sr = ScaledQuant(
        BinaryK(8, 4, prng_bits=8, saturation=SAT),
        SR,
        granularity="block",
        block_size=(16, 16),
    )

    kept = _step("linear", device, _formats("linear", w_q_sr, flags=(False, False)))
    again = _step("linear", device, _formats("linear", w_q_sr, flags=(True, True)))
    _equal(kept, again)

    layer = QLinear(130, 132).to(device)
    layer.formats.input_quant = a_q
    layer.formats.weight_quant = w_q
    x = _data(device, shape=(4, 130)).requires_grad_(True)
    eager = layer(x)
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)(x)
    assert torch.equal(eager, compiled)

    if device == "cuda":
        w_det = layer.weight.detach()
        torch._dynamo.reset()
        ind = torch.compile(w_q, fullgraph=True)(w_det)
        # Inductor's float32 division by the scale can differ from eager's by 1 ULP.
        torch.testing.assert_close(ind, w_q(w_det), rtol=2**-20, atol=0)
        w_q_p2 = ScaledQuant(OFP8_E4M3, granularity="block", block_size=(128, 128), pow2=True)
        torch._dynamo.reset()
        assert torch.equal(torch.compile(w_q_p2, fullgraph=True)(w_det), w_q_p2(w_det))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(granularity="block", block_size=(0, 4)), ValueError),
        (dict(granularity="block", block_size=(4, -1)), ValueError),
        (dict(granularity="block", block_size=(4,)), ValueError),
        (dict(granularity="block", block_size=(4, 4, 4)), ValueError),
        (dict(granularity="block", block_size=(True, 4)), ValueError),
        (dict(granularity="block", block_size=(4, 4), axis=-1), ValueError),
        (dict(granularity="block", block_size=(4, 4), axis=(0, 0)), ValueError),
        (dict(granularity="block", block_size=(4, 4), axis=(0, 1, 2)), ValueError),
        (dict(granularity="block", block_size=(4, 4), axis=(True, 1)), ValueError),
        (dict(granularity="block", block_size=4, axis=(-2, -1)), ValueError),
        (dict(granularity="row", axis=(-2, -1)), ValueError),
        (dict(granularity="tensor", axis=(-2, -1)), ValueError),
    ],
)
def test_2d_block_construction_errors(kwargs, error):
    with pytest.raises(error):
        ScaledQuant(E4M3_SAT, **kwargs)


def test_2d_block_runtime_errors_and_empty():
    sq = ScaledQuant(OFP8_E4M3, granularity="block", block_size=(4, 4))
    with pytest.raises(ValueError, match="rank >= 2"):
        sq(torch.randn(8))
    with pytest.raises(ValueError, match="same dimension"):
        ScaledQuant(OFP8_E4M3, granularity="block", block_size=(4, 4), axis=(0, -2))(
            torch.randn(8, 8)
        )
    with pytest.raises(IndexError, match="out of range"):
        ScaledQuant(OFP8_E4M3, granularity="block", block_size=(4, 4), axis=(0, 3))(
            torch.randn(8, 8)
        )
    empty = torch.empty(0, 8)
    assert sq(empty).shape == (0, 8)
