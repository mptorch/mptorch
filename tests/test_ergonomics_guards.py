"""Tests for API ergonomics guards, default checks, and auto-conversions."""

import dataclasses
import pickle
import warnings
from typing import Any

import pytest
import torch
from torch import nn

from mptorch import (
    E4M3,
    E5M2,
    MXFP8_E4M3,
    BinaryK,
    BlockFormat,
    FixedPoint,
    RoundMode,
    SaturationMode,
    SuperFP,
)
from mptorch.quant import (
    QGELU,
    ActivationFormats,
    AttentionFormats,
    BlockMac,
    BlockQuant,
    FusedMac,
    GemmFormats,
    NormFormats,
    PointwiseFormats,
    PWLTable,
    QAffineFormats,
    QAttentionFormats,
    QBatchNorm1d,
    QBatchNorm2d,
    QBatchNorm3d,
    QConv1d,
    QConv2d,
    QConv3d,
    QEmbedding,
    QGroupNorm,
    QHardsigmoid,
    QHardswish,
    QLayerNorm,
    QLinear,
    QMatmul,
    QMultiheadAttention,
    QReLU,
    QRMSNorm,
    QSiLU,
    QSoftmax,
    Quant,
    ScaledQuant,
    SoftmaxFormats,
    SplitMac,
    qadd,
    qdiv,
    qexp,
    qmatmul,
    qmean,
    qmul,
    qpow,
    qpwl,
    qrsqrt,
    qsqrt,
    qsub,
    qsum,
)

# --- Positional formats guards on Q* modules ------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: QLinear(8, 4, QAffineFormats()),  # ty: ignore[invalid-argument-type]
        lambda: QLinear(8, 4, GemmFormats(input_quant=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QConv1d(3, 4, 3, QAffineFormats()),  # ty: ignore[invalid-argument-type]
        lambda: QConv2d(3, 4, 3, QAffineFormats()),  # ty: ignore[invalid-argument-type]
        lambda: QConv3d(3, 4, 3, QAffineFormats()),  # ty: ignore[invalid-argument-type]
        lambda: QConv2d(3, 4, 3, 1, 0, 1, 1, QAffineFormats()),  # ty: ignore[invalid-argument-type]
        lambda: QReLU(ActivationFormats(out=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QSiLU(ActivationFormats(out=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QHardswish(ActivationFormats(out=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QHardsigmoid(ActivationFormats(out=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QGELU(ActivationFormats(out=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QSoftmax(SoftmaxFormats(div=E4M3)),  # ty: ignore[invalid-argument-type]
        lambda: QLayerNorm(8, NormFormats(out=E4M3)),
        lambda: QRMSNorm(8, NormFormats(out=E4M3)),
        lambda: QGroupNorm(2, 8, NormFormats(out=E4M3)),
        lambda: QBatchNorm1d(8, NormFormats(out=E4M3)),
        lambda: QBatchNorm2d(8, NormFormats(out=E4M3)),
        lambda: QBatchNorm3d(8, NormFormats(out=E4M3)),
        lambda: QEmbedding(10, 4, PointwiseFormats(quant=E4M3)),
        lambda: QMultiheadAttention(8, 2, QAttentionFormats()),
    ],
)
def test_positional_formats_rejected(build):
    with pytest.raises(TypeError, match="pass formats=... by keyword"):
        build()


# --- GemmFormats auto-conversion in layer constructors --------------------------------------


def test_gemm_formats_autoconvert_in_layers():
    mac = SplitMac(BinaryK(8, 4), BinaryK(16, 11))
    gf = GemmFormats.uniform(mac, Quant(E4M3))

    torch.manual_seed(0)
    a_auto = QLinear(16, 8, formats=gf)
    torch.manual_seed(0)
    a_explicit = QLinear(16, 8, formats=gf.affine())
    x = torch.randn(4, 16)
    assert isinstance(a_auto.formats, QAffineFormats)
    assert torch.equal(a_auto(x), a_explicit(x))

    # Two layers built from the same GemmFormats get distinct QAffineFormats submodules
    a_other = QLinear(16, 8, formats=gf)
    assert a_auto.formats is not a_other.formats

    # from_float auto-converts too
    base_lin = nn.Linear(16, 8)
    wrapped = QLinear.from_float(base_lin, formats=gf)
    assert isinstance(wrapped.formats, QAffineFormats)
    assert torch.equal(wrapped(x), QLinear.from_float(base_lin, formats=gf.affine())(x))

    # Convolutions
    for QConv, Conv, shape in [
        (QConv1d, nn.Conv1d, (2, 3, 8)),
        (QConv2d, nn.Conv2d, (2, 3, 6, 6)),
        (QConv3d, nn.Conv3d, (1, 3, 4, 4, 4)),
    ]:
        torch.manual_seed(0)
        c_auto = QConv(3, 4, 3, padding=1, formats=gf)
        torch.manual_seed(0)
        c_explicit = QConv(3, 4, 3, padding=1, formats=gf.conv())
        cx = torch.randn(shape)
        assert isinstance(c_auto.formats, QAffineFormats)
        assert torch.equal(c_auto(cx), c_explicit(cx))
        base_c: Any = Conv(3, 4, 3, padding=1)
        qconv_cls: Any = QConv
        assert torch.equal(
            qconv_cls.from_float(base_c, formats=gf)(cx),
            qconv_cls.from_float(base_c, formats=gf.conv())(cx),
        )

    # QMatmul and qmatmul
    u, v = torch.randn(4, 16), torch.randn(16, 6)
    mm1, mm2 = QMatmul(gf), QMatmul(gf)
    assert mm1.formats is not mm2.formats
    assert torch.equal(mm1(u, v), QMatmul(gf.matmul())(u, v))
    assert torch.equal(qmatmul(u, v, gf), QMatmul(gf.matmul())(u, v))

    # QAttentionFormats accepts GemmFormats for projections
    af = QAttentionFormats(in_proj=gf, out_proj=gf, attention=AttentionFormats.uniform(mac, E4M3))
    assert isinstance(af.in_proj, QAffineFormats)
    assert isinstance(af.out_proj, QAffineFormats)
    assert af.in_proj is not af.out_proj

    # Invalid formats type raises at __init__
    with pytest.raises(TypeError, match="QAffineFormats, GemmFormats, or None"):
        QLinear(8, 4, formats=E4M3)


# --- prng_bits == 0 warning & Quant/ScaledQuant prng_bits override --------------------------


@pytest.mark.parametrize(
    "rm,det_tag",
    [
        (RoundMode.SR, "RZ"),
        (RoundMode.SR_B, "RNA"),
        (RoundMode.SR_C, "ties toward zero"),
    ],
)
def test_zero_prng_bits_under_stochastic_warns(rm, det_tag):
    with pytest.warns(UserWarning, match=f"prng_bits=0.*{det_tag}"):
        Quant(E4M3, rm)
    with pytest.warns(UserWarning, match=f"prng_bits=0.*{det_tag}"):
        BlockQuant(MXFP8_E4M3, rm)
    with pytest.warns(UserWarning, match="prng_bits=0"):
        SplitMac(BinaryK(8, 4), BinaryK(16, 11), rounding=rm)
    with pytest.warns(UserWarning, match="prng_bits=0"):
        FusedMac(BinaryK(8, 4), rounding=rm)
    with pytest.warns(UserWarning, match="prng_bits=0"):
        BlockMac(MXFP8_E4M3, acc=BinaryK(16, 11), rounding=rm)
    with pytest.warns(UserWarning, match="prng_bits=0"):
        ScaledQuant(
            dataclasses.replace(E4M3, saturation=SaturationMode.SAT_FINITE),
            rm,
        )


def test_prng_bits_override_on_quant_and_scaled_quant():
    # No warning when prng_bits > 0 is passed via override
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        q = Quant(E4M3, RoundMode.SR, prng_bits=8)
        sat_e4m3 = dataclasses.replace(E4M3, saturation=SaturationMode.SAT_FINITE)
        sq = ScaledQuant(sat_e4m3, RoundMode.SR, prng_bits=8)
        qb = Quant(MXFP8_E4M3, RoundMode.SR, prng_bits=4)
        bq = BlockQuant(MXFP8_E4M3, RoundMode.SR, prng_bits=8)
    assert not caught

    q_manual = Quant(dataclasses.replace(E4M3, prng_bits=8), RoundMode.SR)
    assert q == q_manual
    assert hash(q) == hash(q_manual)
    assert isinstance(q.fmt, BinaryK)
    assert q.fmt.prng_bits == 8

    sq_manual = ScaledQuant(dataclasses.replace(sat_e4m3, prng_bits=8), RoundMode.SR)
    assert sq == sq_manual
    assert hash(sq) == hash(sq_manual)
    assert isinstance(sq.fmt, BinaryK)
    assert sq.fmt.prng_bits == 8

    assert isinstance(qb.fmt, BlockFormat)
    assert isinstance(qb.fmt.elem, BinaryK)
    assert qb.fmt.elem.prng_bits == 4

    bq_manual = BlockQuant(
        dataclasses.replace(MXFP8_E4M3, elem=dataclasses.replace(MXFP8_E4M3.elem, prng_bits=8)),
        RoundMode.SR,
    )
    assert bq == bq_manual
    assert hash(bq) == hash(bq_manual)
    assert bq.fmt.elem.prng_bits == 8

    # Deterministic mode with prng_bits=0 never warns
    with warnings.catch_warnings(record=True) as caught_det:
        warnings.simplefilter("always")
        Quant(E4M3, RoundMode.RNE)
        SplitMac(E4M3, BinaryK(16, 11), rounding=RoundMode.RNE)
        FusedMac(SuperFP(3, 4, 2, 7), rounding=RoundMode.RZ)
        Quant(FixedPoint(8, 4), RoundMode.RU)
    assert not caught_det


# --- SplitMac requires acc explicitly -------------------------------------------------------


def test_split_mac_requires_acc():
    with pytest.raises(TypeError, match="acc"):
        SplitMac(BinaryK(8, 4))  # ty: ignore[missing-argument]
    m_carrier = SplitMac(BinaryK(8, 4), None)
    m_same = SplitMac(BinaryK(8, 4), BinaryK(8, 4))
    assert m_carrier.acc is None
    assert m_same.acc is not None


# --- Bare Number formats in pointwise, PWL, and reduction ops -------------------------------


def test_pointwise_pwl_and_reduce_accept_bare_formats():
    fmt = BinaryK(8, 4)
    q = Quant(fmt)
    x = torch.rand(8) + 0.5
    y = torch.rand(8) + 0.5
    for fn in (qadd, qsub, qmul, qdiv):
        assert torch.equal(fn(x, y, fmt), fn(x, y, q))
    for fn in (qsqrt, qrsqrt, qexp):
        assert torch.equal(fn(x, fmt), fn(x, q))
    assert torch.equal(qpow(x, 2, fmt), qpow(x, 2, q))

    tbl = PWLTable.fit(torch.tanh, -2.0, 2.0, 8)
    assert torch.equal(qpwl(x, tbl, quant=fmt), qpwl(x, tbl, quant=q))

    assert torch.equal(qmean(x, 0, quant=fmt), qmean(x, 0, quant=q))
    xg = x.clone().requires_grad_(True)
    qsum(xg, 0, grad_quant=fmt).backward()
    assert xg.grad is not None


def test_bare_formats_compile_once():
    """A bare format resolves to a ``Quant`` once, kept on the format object.
    A compiled call reads it under ``fullgraph``, gives the eager words, and
    stays one graph while eager calls resolve other formats (a read of the
    module cache recompiled at every new format). A format no eager call has
    resolved raises inside the trace, naming the fix, and the kept ``Quant``
    stays out of the format's pickle."""
    from torch._dynamo.testing import CompileCounterWithBackend

    fmt = BinaryK(8, 4)
    x = torch.rand(64) + 0.5
    y = torch.rand(64) + 0.5

    def f(a, b):
        return qmul(qadd(a, b, fmt), b, fmt)

    want = f(x, y)
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(f, backend=counter, fullgraph=True)
    for P in (3, 5, 6):
        assert torch.equal(compiled(x, y), want)
        qadd(x, y, BinaryK(8, P))  # resolves another format
    assert counter.frame_count == 1

    unseen = BinaryK(9, 4)
    with pytest.raises(Exception, match=r"build Quant\(fmt\) outside the compiled code"):
        torch.compile(lambda a, b: qadd(a, b, unseen), backend="aot_eager", fullgraph=True)(x, y)

    back = pickle.loads(pickle.dumps(fmt))
    assert back == fmt and "_resolved_quant" not in vars(back)
    assert torch.equal(qmul(qadd(x, y, back), y, back), want)


# Building the format in the trace runs its constructor's checks, which are
# memoized with lru_cache; Dynamo traces through the cache and says so.
@pytest.mark.filterwarnings("ignore:Dynamo detected a call to a .functools.lru_cache.:UserWarning")
def test_a_bare_format_built_in_compiled_code_compiles():
    """A format built inside the compiled code is a new object each call, with
    no ``Quant`` kept on it: the call finds an equal format an eager call
    resolved in the module cache, under ``fullgraph``, with the eager words."""
    from torch._dynamo.testing import CompileCounterWithBackend

    x = torch.rand(64) + 0.5
    y = torch.rand(64) + 0.5

    def f(a, b):
        return qadd(a, b, BinaryK(8, 4))

    want = f(x, y)
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(f, backend=counter, fullgraph=True)
    for _ in range(3):
        assert torch.equal(compiled(x, y), want)
    assert counter.frame_count == 1


# --- ScaledQuant SAT_NONE peak-overflow warning ---------------------------------------------


@pytest.mark.parametrize("rm", [RoundMode.RU, RoundMode.RD, RoundMode.RO, RoundMode.SR])
def test_scaled_quant_sat_none_away_from_zero_warns(rm):
    fmt = dataclasses.replace(E4M3, prng_bits=8)
    with pytest.warns(UserWarning, match="SAT_NONE"):
        ScaledQuant(fmt, rm)


def test_scaled_quant_no_spurious_sat_none_warning():
    fmt = dataclasses.replace(E4M3, prng_bits=8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ScaledQuant(fmt, RoundMode.RNE)
        ScaledQuant(fmt, RoundMode.RNA)
        ScaledQuant(fmt, RoundMode.RZ)
        ScaledQuant(fmt, RoundMode.RU, margin=1)
        ScaledQuant(dataclasses.replace(fmt, saturation=SaturationMode.SAT_FINITE), RoundMode.RU)
        # E5M2 with OCP target=57344.0 sits well below E5M2.max_finite=98304.0
        ScaledQuant(dataclasses.replace(E5M2, prng_bits=8), RoundMode.RU, target=57344.0)
        ScaledQuant(FixedPoint(8, 4, prng_bits=4), RoundMode.SR)
    assert not caught
