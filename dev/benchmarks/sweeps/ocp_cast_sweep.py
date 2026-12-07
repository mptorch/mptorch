"""Exhaustive 2^32 binary32 sweep for exact OCP floating-point formats.

Checks every single 32-bit IEEE 754 float word (all 4,294,967,296 patterns,
including -0.0, all subnormals, all NaNs, +/-Inf, and overflow midpoints)
against an independent pure-bit OFP8 rev 1.0 (section 5.2.1) & MX v1.0
(section 5.3) reference on CUDA, plus:
  - Triton ``apply_rne_slot`` vs CUDA ``ocp_quant`` across all 2^32 words;
  - Negative control: P3109 ``E4M3`` vs ``OFP8_E4M3`` (must report mismatches);
  - Cross-check against ``torch.float8_e4m3fn`` / ``torch.float8_e5m2``;
  - Throughput benchmark vs ``binaryK_quant`` on CUDA and CPU.

Usage:
    TRITON_CACHE_DIR=/tmp/triton_cache uv run --no-sync python \\
        dev/benchmarks/sweeps/ocp_cast_sweep.py
"""

from __future__ import annotations

import dataclasses
import time

import torch

from mptorch import (
    E4M3,
    OCP_E2M1,
    OCP_E2M3,
    OCP_E3M2,
    OFP8_E4M3,
    OFP8_E5M2,
    Domain,
    OCPFloat,
    RoundMode,
    SaturationMode,
)
from mptorch.quant import Quant


def _ref_ocp_rne_u32(
    words_i32: torch.Tensor,
    man_bits: int,
    exp_bits: int,
    bias: int,
    reserved_codes: int,
    saturate: bool,
    has_inf: bool,
    preserve_neg_zero: bool,
) -> torch.Tensor:
    """Independent pure-bit OFP8 §5.2.1 / MX §5.3 RNE reference over int32 words."""
    w = words_i32.to(torch.int64) & 0xFFFFFFFF
    sign = w & 0x80000000
    ax = w & 0x7FFFFFFF

    # Compute exact max finite magnitude word
    codes = 1 << man_bits
    top_code = codes - 1 - reserved_codes
    top_field = (1 << exp_bits) - 1
    while top_code < 0:
        top_code += codes
        top_field -= 1
    max_exp = top_field - bias
    max_num = ((max_exp + 127) << 23) | (top_code << (23 - man_bits))
    min_exp = 1 - bias
    min_num = (min_exp + 127) << 23

    # Non-finite inputs: NaN stays NaN; Inf -> +-max (SAT), +-Inf (ext NONSAT), qNaN (fin NONSAT)
    is_nan = ax > 0x7F800000
    is_inf = ax == 0x7F800000
    if saturate:
        ovf_mag = max_num
    elif has_inf:
        ovf_mag = 0x7F800000
    else:
        ovf_mag = 0x7FC00000

    # Normal range: ax >= min_num and finite -> RNE on significand bits, then compare > max_num
    shift = 23 - man_bits
    tie = 1 << (shift - 1)
    mask = (1 << shift) - 1
    lsb = (ax >> shift) & 1
    rounded_norm = (ax + (tie - 1) + lsb) & (~mask)
    norm_mag = torch.where(rounded_norm > max_num, ovf_mag, rounded_norm)

    # Subnormal range: 0 <= ax < min_num -> round in grid of spacing 2^(min_exp - man_bits)
    # Using exact binary32 magic addition: float(|x|) + 1.5 * 2^(23 + min_exp - man_bits) - magic
    # (independent of bitwise Veltkamp: exact binary64 round-to-even on multiples of step!)
    step_exp = min_exp - man_bits
    x_abs_f64 = torch.bitwise_and(words_i32, 0x7FFFFFFF).view(torch.float32).to(torch.float64)
    scale_up = float(2.0 ** (-step_exp))
    q_sub_f64 = torch.round(x_abs_f64 * scale_up) * float(2.0**step_exp)
    sub_mag = q_sub_f64.to(torch.float32).view(torch.int32).to(torch.int64) & 0x7FFFFFFF

    mag = torch.where(ax >= min_num, norm_mag, sub_mag)
    mag = torch.where(is_inf, ovf_mag, mag)

    if preserve_neg_zero:
        out = mag | sign
        out = torch.where(is_nan, w, out)
    else:
        out = torch.where(mag == 0, torch.zeros_like(mag), mag | sign)
        out = torch.where(is_nan, w, out)

    return out.to(torch.uint32).view(torch.int32)


def sweep_all_f32(name: str, fmt: OCPFloat, q_fn, check_triton: bool = True) -> bool:
    device = torch.device("cuda")
    chunk = 1 << 25  # 33.5M words per chunk -> 128 chunks = 2^32
    total_mismatch = 0
    triton_mismatch = 0
    first_bad = None

    triton_kernel = None
    slot = None
    if check_triton:
        import triton
        import triton.language as tl

        from mptorch.quant._triton.casts import apply_rne_slot, encode_rne_slot

        slot = encode_rne_slot(Quant(fmt, RoundMode.RNE))
        assert slot is not None, f"Triton encode_rne_slot returned None for {name}"

        @triton.jit
        def _k(
            x_ptr,
            y_ptr,
            n,
            KIND: tl.constexpr,
            IS_SIGNED: tl.constexpr,
            I0: tl.constexpr,
            I1: tl.constexpr,
            I2: tl.constexpr,
            I3: tl.constexpr,
            I4: tl.constexpr,
            F0: tl.constexpr,
            F1: tl.constexpr,
            F2: tl.constexpr,
            F3: tl.constexpr,
            F4: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask)
            y = apply_rne_slot(x, KIND, IS_SIGNED, I0, I1, I2, I3, I4, F0, F1, F2, F3, F4)
            tl.store(y_ptr + offs, y, mask=mask)

        triton_kernel = _k

    saturate = fmt.saturation is SaturationMode.SAT_FINITE
    has_inf = fmt.domain is Domain.EXTENDED

    for base in range(0, 1 << 32, chunk):
        words = torch.arange(base, base + chunk, dtype=torch.int64, device=device).to(torch.int32)
        x = words.view(torch.float32)

        got = q_fn(x).view(torch.int32)
        ref = _ref_ocp_rne_u32(
            words,
            fmt.man_bits,
            fmt.exp_bits,
            fmt.bias,
            fmt.reserved_codes,
            saturate,
            has_inf,
            fmt.preserve_neg_zero,
        )
        diff = got != ref
        cnt = int(diff.sum().item())
        if cnt:
            total_mismatch += cnt
            if first_bad is None:
                idx = int(torch.nonzero(diff, as_tuple=False)[0].item())
                first_bad = (
                    int(words[idx].item()) & 0xFFFFFFFF,
                    int(got[idx].item()) & 0xFFFFFFFF,
                    int(ref[idx].item()) & 0xFFFFFFFF,
                )

        if triton_kernel is not None and slot is not None:
            si, sf = slot
            ty = torch.empty_like(x)
            grid = (triton.cdiv(chunk, 1024),)
            triton_kernel[grid](
                x,
                ty,
                chunk,
                si[0],
                si[1],
                si[2],
                si[3],
                si[4],
                si[5],
                si[6],
                sf[0],
                sf[1],
                sf[2],
                sf[3],
                sf[4],
                BLOCK=1024,
            )
            tdiff = ty.view(torch.int32) != got
            triton_mismatch += int(tdiff.sum().item())

    ok = total_mismatch == 0 and triton_mismatch == 0
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] {name:24s} | CUDA vs ref: {total_mismatch:10d} | "
        f"Triton vs CUDA: {triton_mismatch:10d}"
    )
    if first_bad is not None:
        w, g, r = first_bad
        print(f"       first mismatch: in=0x{w:08x} got=0x{g:08x} ref=0x{r:08x}")
    return ok


def check_torch_fp8_parity() -> bool:
    """Cross-check OFP8_E4M3 SAT and OFP8_E5M2 NONSAT against PyTorch FP8 casts."""
    device = torch.device("cuda")
    chunk = 1 << 25
    e4m3_mismatch = 0
    e5m2_mismatch = 0
    q_e4m3 = Quant(OFP8_E4M3)
    q_e5m2 = Quant(OFP8_E5M2)

    for base in range(0, 1 << 32, chunk):
        words = torch.arange(base, base + chunk, dtype=torch.int64, device=device).to(torch.int32)
        x = words.view(torch.float32)

        # OFP8 E4M3 SAT vs torch.float8_e4m3fn (torch canonicalizes NaN sign/payload)
        got = q_e4m3(x)
        ref = x.to(torch.float8_e4m3fn).to(torch.float32)
        both_nan = torch.isnan(got) & torch.isnan(ref)
        diff = (~both_nan) & (got.view(torch.int32) != ref.view(torch.int32))
        e4m3_mismatch += int(diff.sum().item())

        # OFP8 E5M2 NONSAT vs torch.float8_e5m2
        got5 = q_e5m2(x)
        ref5 = x.to(torch.float8_e5m2).to(torch.float32)
        both_nan5 = torch.isnan(got5) & torch.isnan(ref5)
        diff5 = (~both_nan5) & (got5.view(torch.int32) != ref5.view(torch.int32))
        e5m2_mismatch += int(diff5.sum().item())

    ok = e4m3_mismatch == 0 and e5m2_mismatch == 0
    print(
        f"[{'PASS' if ok else 'FAIL'}] torch fp8 cross-check    | "
        f"e4m3fn: {e4m3_mismatch:10d} | e5m2: {e5m2_mismatch:10d}"
    )
    return ok


def bench_speed() -> None:
    n = 1 << 24
    for dev in ("cuda", "cpu"):
        x = torch.randn(n, device=dev, dtype=torch.float32)
        q_bk = Quant(
            dataclasses.replace(E4M3, saturation=SaturationMode.SAT_FINITE, domain=Domain.EXTENDED)
        )
        q_ocp = Quant(OFP8_E4M3)
        q_fp4 = Quant(OCP_E2M1)
        benches = [
            ("BinaryK E4M3 SAT", q_bk),
            ("OFP8_E4M3 (sign0)", q_ocp),
            ("OCP_E2M1", q_fp4),
        ]
        for label, fn in benches:
            for _ in range(3):
                fn(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 50 if dev == "cuda" else 10
            for _ in range(iters):
                fn(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            ns = dt * 1e9 / n
            print(f"  {dev:4s} | {label:20s}: {dt * 1e3:6.3f} ms ({ns:.4f} ns/elem)")


def main() -> None:
    t0 = time.perf_counter()
    cases = [
        ("OFP8_E4M3 (SAT)", OFP8_E4M3),
        ("OFP8_E4M3 (NONSAT)", dataclasses.replace(OFP8_E4M3, saturation=SaturationMode.SAT_NONE)),
        ("OFP8_E5M2 (NONSAT)", OFP8_E5M2),
        ("OFP8_E5M2 (SAT)", dataclasses.replace(OFP8_E5M2, saturation=SaturationMode.SAT_FINITE)),
        ("OCP_E2M3", OCP_E2M3),
        ("OCP_E3M2", OCP_E3M2),
        ("OCP_E2M1", OCP_E2M1),
    ]
    all_ok = True
    for name, fmt in cases:
        ok = sweep_all_f32(name, fmt, Quant(fmt, RoundMode.RNE), check_triton=True)
        all_ok = all_ok and ok

    # Negative control: P3109 E4M3 (SAT_NONE) must NOT match OFP8_E4M3 (SAT)
    neg_ok = not sweep_all_f32(
        "NEG_CTRL P3109 E4M3", OFP8_E4M3, Quant(E4M3, RoundMode.RNE), check_triton=False
    )
    print(f"[{'PASS' if neg_ok else 'FAIL'}] negative control (P3109 E4M3 != OFP8_E4M3)")
    all_ok = all_ok and neg_ok

    all_ok = all_ok and check_torch_fp8_parity()
    print(f"\nSweep finished in {time.perf_counter() - t0:.1f}s")
    print("\nThroughput (2^24 float32 elements):")
    bench_speed()

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
