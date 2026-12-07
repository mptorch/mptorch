"""Exhaustive 2^32 binary32 exactness sweep for ``mptorch.quant._triton.casts``.

Compares every Triton device cast in ``mptorch/quant/_triton/casts.py`` against
the shipped binary32 CUDA kernels over all 4,294,967,296 binary32 bit patterns,
plus a contracted-Veltkamp negative control that must fail with ~249M
mismatches to prove the sweep detects FMA contraction.

Run:
    TRITON_CACHE_DIR=/tmp/triton_cache python3 dev/benchmarks/sweeps/triton_cast_sweep.py
"""

from __future__ import annotations

import sys
import time

import torch
import triton
import triton.language as tl

from mptorch import BinaryK, Domain, FixedPoint, RoundMode, SaturationMode, SuperFP
from mptorch.quant import Quant
from mptorch.quant._triton.casts import (
    cast_binaryK_rne_fast,
    cast_binaryK_rne_fast_contracted,
    cast_binaryK_sr,
    cast_binaryK_up,
    cast_fixedpoint_rne_fast,
    cast_superfp_rne_fast,
    make_binaryK_params,
    make_fixedpoint_fast_params,
    make_stochastic_binaryK_params,
    make_superfp_fast_params,
    philox4x32_10,
)

CHUNK = 1 << 24  # 16,777,216 elements per chunk (256 chunks cover all 2^32)
BLOCK = 1024


@triton.jit
def _k_bk_rne(
    inp_ptr,
    out_ptr,
    n_elements,
    IS_SIGNED: tl.constexpr,
    MIN_NUM: tl.constexpr,
    MAX_NUM: tl.constexpr,
    FAST_SPLIT_C: tl.constexpr,
    FAST_MAGIC: tl.constexpr,
    FAST_MIN_NORMAL: tl.constexpr,
    FAST_MAX_FINITE: tl.constexpr,
    FAST_CLAMP_HI: tl.constexpr,
    FAST_OVF_BITS: tl.constexpr,
    CONTRACTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    if CONTRACTED:
        y = cast_binaryK_rne_fast_contracted(
            x,
            IS_SIGNED=IS_SIGNED,
            FAST_SPLIT_C=FAST_SPLIT_C,
            FAST_MAGIC=FAST_MAGIC,
            FAST_MIN_NORMAL=FAST_MIN_NORMAL,
            FAST_MAX_FINITE=FAST_MAX_FINITE,
            FAST_CLAMP_HI=FAST_CLAMP_HI,
            FAST_OVF_BITS=FAST_OVF_BITS,
        )
    else:
        y = cast_binaryK_rne_fast(
            x,
            IS_SIGNED=IS_SIGNED,
            MIN_NUM=MIN_NUM,
            MAX_NUM=MAX_NUM,
            FAST_SPLIT_C=FAST_SPLIT_C,
            FAST_MAGIC=FAST_MAGIC,
            FAST_MIN_NORMAL=FAST_MIN_NORMAL,
            FAST_MAX_FINITE=FAST_MAX_FINITE,
            FAST_CLAMP_HI=FAST_CLAMP_HI,
            FAST_OVF_BITS=FAST_OVF_BITS,
        )
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _k_bk_up(
    inp_ptr,
    out_ptr,
    n_elements,
    IS_SIGNED: tl.constexpr,
    ALLOW_SUB: tl.constexpr,
    MAN_BITS: tl.constexpr,
    MIN_EXP: tl.constexpr,
    ROUND_BYPASS: tl.constexpr,
    ROUND_MASK: tl.constexpr,
    SAT_RULE: tl.constexpr,
    MIN_NUM: tl.constexpr,
    MAX_NUM: tl.constexpr,
    SUB_MIN_EXP_STORE: tl.constexpr,
    OVF_AWAY_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    y = cast_binaryK_up(
        x,
        IS_SIGNED=IS_SIGNED,
        ALLOW_SUB=ALLOW_SUB,
        MAN_BITS=MAN_BITS,
        MIN_EXP=MIN_EXP,
        ROUND_BYPASS=ROUND_BYPASS,
        ROUND_MASK=ROUND_MASK,
        SAT_RULE=SAT_RULE,
        MIN_NUM=MIN_NUM,
        MAX_NUM=MAX_NUM,
        SUB_MIN_EXP_STORE=SUB_MIN_EXP_STORE,
        OVF_AWAY_BITS=OVF_AWAY_BITS,
    )
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _k_fx_rne(
    inp_ptr,
    out_ptr,
    n_elements,
    MAGIC: tl.constexpr,
    LO: tl.constexpr,
    HI: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    y = cast_fixedpoint_rne_fast(x, MAGIC=MAGIC, LO=LO, HI=HI)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _k_sfp_rne(
    inp_ptr,
    out_ptr,
    n_elements,
    IS_SIGNED: tl.constexpr,
    NORMAL_BITS: tl.constexpr,
    MIN_BITS: tl.constexpr,
    LO_BITS: tl.constexpr,
    HALF_BITS: tl.constexpr,
    FAST_SPLIT_C: tl.constexpr,
    FAST_MAX_FINITE: tl.constexpr,
    FAST_CLAMP_HI: tl.constexpr,
    FAST_OVF_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    y = cast_superfp_rne_fast(
        x,
        IS_SIGNED=IS_SIGNED,
        NORMAL_BITS=NORMAL_BITS,
        MIN_BITS=MIN_BITS,
        LO_BITS=LO_BITS,
        HALF_BITS=HALF_BITS,
        FAST_SPLIT_C=FAST_SPLIT_C,
        FAST_MAX_FINITE=FAST_MAX_FINITE,
        FAST_CLAMP_HI=FAST_CLAMP_HI,
        FAST_OVF_BITS=FAST_OVF_BITS,
    )
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _k_bk_sr(
    inp_ptr,
    out_ptr,
    n_elements,
    seed_lo,
    seed_hi,
    offset_lo,
    offset_hi,
    IS_SIGNED: tl.constexpr,
    MAN_BITS: tl.constexpr,
    MIN_EXP: tl.constexpr,
    SAT_RULE: tl.constexpr,
    MAX_NUM: tl.constexpr,
    OVF_AWAY_BITS: tl.constexpr,
    ST_BITS: tl.constexpr,
    ST_VARIANT: tl.constexpr,
    ST_SHIFT: tl.constexpr,
    ST_FIELD: tl.constexpr,
    ST_DRAW: tl.constexpr,
    ST_OR_V: tl.constexpr,
    ST_TIE: tl.constexpr,
    ST_KEEP: tl.constexpr,
    ST_WMASK: tl.constexpr,
    ST_LO: tl.constexpr,
    ST_SPAN: tl.constexpr,
    SUB_STEP_WORD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base_blk = pid * BLOCK + tl.arange(0, BLOCK)
    blk_u64 = base_blk.to(tl.uint64)
    c0 = tl.full(base_blk.shape, offset_lo, tl.uint32)
    c1 = tl.full(base_blk.shape, offset_hi, tl.uint32)
    c2 = (blk_u64 & tl.cast(0xFFFFFFFF, tl.uint64)).to(tl.uint32)
    c3 = (blk_u64 >> tl.cast(32, tl.uint64)).to(tl.uint32)
    k0 = tl.full(base_blk.shape, seed_lo, tl.uint32)
    k1 = tl.full(base_blk.shape, seed_hi, tl.uint32)
    r0, r1, r2, r3 = philox4x32_10(c0, c1, c2, c3, k0, k1)
    for lane in tl.static_range(4):
        offs = base_blk.to(tl.int64) * 4 + lane
        mask = offs < n_elements
        x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
        rv = r0 if lane == 0 else (r1 if lane == 1 else (r2 if lane == 2 else r3))
        y = cast_binaryK_sr(
            x,
            rv,
            IS_SIGNED=IS_SIGNED,
            MAN_BITS=MAN_BITS,
            MIN_EXP=MIN_EXP,
            SAT_RULE=SAT_RULE,
            MAX_NUM=MAX_NUM,
            OVF_AWAY_BITS=OVF_AWAY_BITS,
            ST_BITS=ST_BITS,
            ST_VARIANT=ST_VARIANT,
            ST_SHIFT=ST_SHIFT,
            ST_FIELD=ST_FIELD,
            ST_DRAW=ST_DRAW,
            ST_OR_V=ST_OR_V,
            ST_TIE=ST_TIE,
            ST_KEEP=ST_KEEP,
            ST_WMASK=ST_WMASK,
            ST_LO=ST_LO,
            ST_SPAN=ST_SPAN,
            SUB_STEP_WORD=SUB_STEP_WORD,
        )
        tl.store(out_ptr + offs, y, mask=mask)


def sweep_2p32(name: str, ref_fn, tri_fn, expect_fail: bool = False) -> bool:
    t0 = time.perf_counter()
    base = torch.arange(CHUNK, device="cuda", dtype=torch.int64)
    out_tri = torch.empty(CHUNK, device="cuda", dtype=torch.float32)
    mismatches = 0
    for chunk_idx in range(1 << 32 // CHUNK if False else (1 << 32) // CHUNK):
        bits = (base + chunk_idx * CHUNK).to(torch.uint32).view(torch.float32)
        ref = ref_fn(bits)
        tri_fn(bits, out_tri)
        diff = (ref.view(torch.int32) != out_tri.view(torch.int32)).sum().item()
        mismatches += diff
    dt = time.perf_counter() - t0
    ok = (mismatches > 0) if expect_fail else (mismatches == 0)
    tag = "PASS (expected fail)" if (expect_fail and ok) else ("PASS" if ok else "FAIL")
    print(f"[{tag:20s}] {name:42s} mismatches={mismatches:12d} ({dt:.2f}s)")
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA not available; skipping Triton 2^32 sweep.")
        return 0
    grid = (triton.cdiv(CHUNK, BLOCK),)
    all_ok = True

    # 1. BinaryK RNE (signed, unsigned, SAT_NONE, SAT_FINITE)
    bk_cases = [
        (
            "BinaryK(8,4,b=7,SAT_FINITE)",
            BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE),
        ),
        ("BinaryK(8,4,b=8,SAT_NONE)", BinaryK(8, 4, bias=8, saturation=SaturationMode.SAT_NONE)),
        ("BinaryK(8,3,b=15,SAT_NONE)", BinaryK(8, 3, bias=15, saturation=SaturationMode.SAT_NONE)),
        (
            "BinaryK(8,4,b=8,unsigned,SAT_FINITE)",
            BinaryK(8, 4, bias=8, is_signed=False, saturation=SaturationMode.SAT_FINITE),
        ),
    ]
    for label, fmt in bk_cases:
        p = make_binaryK_params(
            fmt.K, fmt.P, fmt.bias, fmt.is_signed, fmt.saturation, fmt.domain, fmt.subnormals
        )
        assert p.fast_rne
        q = Quant(fmt, RoundMode.RNE)
        all_ok &= sweep_2p32(
            f"{label} RNE",
            q,
            lambda x, out, p=p: _k_bk_rne[grid](
                x,
                out,
                CHUNK,
                IS_SIGNED=p.is_signed,
                MIN_NUM=p.min_num,
                MAX_NUM=p.max_num,
                FAST_SPLIT_C=p.fast_split_c,
                FAST_MAGIC=p.fast_magic,
                FAST_MIN_NORMAL=p.fast_min_normal,
                FAST_MAX_FINITE=p.fast_max_finite,
                FAST_CLAMP_HI=p.fast_clamp_hi,
                FAST_OVF_BITS=p.fast_ovf_bits,
                CONTRACTED=False,
                BLOCK=BLOCK,
            ),
        )

    # 2. Negative control: contracted Veltkamp MUST fail
    p0 = make_binaryK_params(8, 4, 7, True, SaturationMode.SAT_FINITE, Domain.FINITE)
    q0 = Quant(BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE), RoundMode.RNE)
    all_ok &= sweep_2p32(
        "NEGATIVE CONTROL: contracted Veltkamp",
        q0,
        lambda x, out: _k_bk_rne[grid](
            x,
            out,
            CHUNK,
            IS_SIGNED=p0.is_signed,
            MIN_NUM=p0.min_num,
            MAX_NUM=p0.max_num,
            FAST_SPLIT_C=p0.fast_split_c,
            FAST_MAGIC=p0.fast_magic,
            FAST_MIN_NORMAL=p0.fast_min_normal,
            FAST_MAX_FINITE=p0.fast_max_finite,
            FAST_CLAMP_HI=p0.fast_clamp_hi,
            FAST_OVF_BITS=p0.fast_ovf_bits,
            CONTRACTED=True,
            BLOCK=BLOCK,
        ),
        expect_fail=True,
    )

    # 3. BinaryK RU
    fmt_ru = BinaryK(8, 4, bias=7, saturation=SaturationMode.SAT_FINITE)
    p_ru = make_binaryK_params(8, 4, 7, True, SaturationMode.SAT_FINITE, Domain.FINITE)
    all_ok &= sweep_2p32(
        "BinaryK(8,4,b=7,SAT_FINITE) RU",
        Quant(fmt_ru, RoundMode.RU),
        lambda x, out: _k_bk_up[grid](
            x,
            out,
            CHUNK,
            IS_SIGNED=p_ru.is_signed,
            ALLOW_SUB=p_ru.subnormals_mode == 0,
            MAN_BITS=p_ru.man_bits,
            MIN_EXP=p_ru.min_exp,
            ROUND_BYPASS=p_ru.round_bypass,
            ROUND_MASK=p_ru.round_mask,
            SAT_RULE=p_ru.saturation_rule,
            MIN_NUM=p_ru.min_num,
            MAX_NUM=p_ru.max_num,
            SUB_MIN_EXP_STORE=p_ru.subnormal_min_exponent_store,
            OVF_AWAY_BITS=p_ru.ovf_away_bits,
            BLOCK=BLOCK,
        ),
    )

    # 4. FixedPoint RNE
    fx = FixedPoint(8, 6)
    fp = make_fixedpoint_fast_params(fx.wl, fx.fl, fx.is_signed, fx.symmetric)
    all_ok &= sweep_2p32(
        "FixedPoint(8,6) RNE",
        Quant(fx, RoundMode.RNE),
        lambda x, out: _k_fx_rne[grid](
            x, out, CHUNK, MAGIC=fp.magic, LO=fp.lo, HI=fp.hi, BLOCK=BLOCK
        ),
    )

    # 5. SuperFP RNE
    sfp = SuperFP(3, 4, 2, 7)
    sp = make_superfp_fast_params(3, 4, 2, 7, True, sfp.saturation, sfp.domain)
    all_ok &= sweep_2p32(
        "SuperFP(3,4,2,7) RNE",
        Quant(sfp, RoundMode.RNE),
        lambda x, out: _k_sfp_rne[grid](
            x,
            out,
            CHUNK,
            IS_SIGNED=sp.is_signed,
            NORMAL_BITS=sp.normal_bits,
            MIN_BITS=sp.min_bits,
            LO_BITS=sp.lo_bits,
            HALF_BITS=sp.half_bits,
            FAST_SPLIT_C=sp.fast_split_c,
            FAST_MAX_FINITE=sp.fast_max_finite,
            FAST_CLAMP_HI=sp.fast_clamp_hi,
            FAST_OVF_BITS=sp.fast_ovf_bits,
            BLOCK=BLOCK,
        ),
    )

    # 6. Philox4x32-10 SR / SR_B / SR_C parity on 4M elements
    n_sr = 1 << 22
    x_sr = torch.randn(n_sr, device="cuda", dtype=torch.float32) * 3.0
    out_sr = torch.empty_like(x_sr)
    for variant, rm in [(0, RoundMode.SR), (1, RoundMode.SR_B), (2, RoundMode.SR_C)]:
        fmt_sr = BinaryK(8, 4, bias=7, prng_bits=8, saturation=SaturationMode.SAT_FINITE)
        p_sr = make_binaryK_params(8, 4, 7, True, SaturationMode.SAT_FINITE, Domain.FINITE)
        sr = make_stochastic_binaryK_params(p_sr, 8, variant)
        torch.cuda.manual_seed(1234)
        gen = torch.cuda.default_generators[0]
        state = gen.get_state()
        seed = int.from_bytes(state[:8].numpy().tobytes(), "little")
        offset = int.from_bytes(state[8:16].numpy().tobytes(), "little")
        ref_sr = Quant(fmt_sr, rm)(x_sr)
        n_blocks = (n_sr + 3) // 4
        _k_bk_sr[(triton.cdiv(n_blocks, BLOCK),)](
            x_sr,
            out_sr,
            n_sr,
            seed & 0xFFFFFFFF,
            (seed >> 32) & 0xFFFFFFFF,
            offset & 0xFFFFFFFF,
            (offset >> 32) & 0xFFFFFFFF,
            IS_SIGNED=p_sr.is_signed,
            MAN_BITS=p_sr.man_bits,
            MIN_EXP=p_sr.min_exp,
            SAT_RULE=p_sr.saturation_rule,
            MAX_NUM=p_sr.max_num,
            OVF_AWAY_BITS=p_sr.ovf_away_bits,
            ST_BITS=sr.bits,
            ST_VARIANT=sr.variant,
            ST_SHIFT=sr.shift,
            ST_FIELD=sr.field,
            ST_DRAW=sr.draw,
            ST_OR_V=sr.or_v,
            ST_TIE=sr.tie,
            ST_KEEP=sr.keep,
            ST_WMASK=sr.wmask,
            ST_LO=sr.lo,
            ST_SPAN=sr.span,
            SUB_STEP_WORD=sr.sub_step_word,
            BLOCK=BLOCK,
        )
        diff = (ref_sr.view(torch.int32) != out_sr.view(torch.int32)).sum().item()
        ok = diff == 0
        all_ok &= ok
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag:20s}] BinaryK(8,4,b=7) {rm.name:25s} mismatches={diff:12d}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
