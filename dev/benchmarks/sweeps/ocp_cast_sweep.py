"""Sweep the OCP casts over binary32 words in every rounding mode.

Checks ``ocp_quant`` on CUDA and on the CPU (its vector loops; ``cpu-scalar``
runs the CPU again in a child process under ``MPTORCH_CPU_SIMD=0``, which the
extension reads once, when it loads) and the Triton slot casts
(``apply_rne_slot`` over ``encode_det_slot``) against a reference built from the
format's value set alone. The reference finds each input's two neighbours on
the format's grid continued past its top binade (OFP8 rev 1.0 section 5.2.1, MX
v1.0 section 5.3), picks one by the mode (ties to the even code, ties away, up,
down, toward zero, the odd code), and then applies P3109's rules at the top of
the range (concepts.rst, "Top of the range"):

  - ``SAT_FINITE`` clamps every overflow, infinite inputs included, to
    ``max_finite``; ``SAT_PROPAGATE`` clamps finite overflows and keeps
    infinities;
  - ``SAT_NONE`` gives infinity (extended domain) or a quiet NaN of the
    overflow's sign (finite domain), unless the value was rounded toward zero
    (``RZ``, ``RD`` above zero, ``RU`` below), which gives ``max_finite``;
  - a NaN passes through with its payload; with ``preserve_neg_zero`` every
    result keeps the input's sign, and otherwise the one zero is unsigned.

It shares no code with ``common/cast_binaryK.h``, whose casts the OCP casts
reuse with ``make_ocp_params`` (a copy of ``make_binaryK_params``' fast-RNE gate
included: this sweep is what shows the two gates apart). gfloat's OCP formats,
an independent oracle, check the reference itself on the sampled words.

Passes, in order:
  1. every format and deterministic mode, every backend, word for word;
  2. negative controls, which must fail: P3109 ``E4M3`` against OFP8 E4M3's
     reference, and ``RNA``'s and ``RO``'s casts against ``RNE``'s and ``RZ``'s
     references (so the words reach ties and inexact inputs);
  3. the reference against gfloat (sampled words; gfloat has no
     ``SAT_PROPAGATE``, which is checked on finite inputs only);
  4. the stochastic modes' means: each input repeated, the share rounded up
     against P3109's exact probability for ``SR``/``SR_B``/``SR_C``
     (``tests/test_stochastic_rounding.py``'s ``_expected_up``), and every
     result one of the two neighbours;
  5. ``torch.float8_e4m3fn``/``float8_e5m2`` against ``OFP8_E4M3``/``OFP8_E5M2``.

Usage:
    uv run --no-sync python dev/benchmarks/sweeps/ocp_cast_sweep.py --short
    uv run --no-sync python dev/benchmarks/sweeps/ocp_cast_sweep.py   # all 2^32 words

``--short`` takes every word within two ulps of a grid value or midpoint of
each format, the specials, and every 251st word (17.1M): ~30 s, the gate for
a change. Without it, every pass takes all 2^32 words: ~9 minutes a mode for
the nine formats on every backend (half of it the scalar loop's child), so run
the full sweep a mode at a time (``--modes RNE``); ``--backends`` narrows it.
``--bench`` adds a throughput table.

Results, 2026-12-07, Ryzen laptop with an RTX 4060 Laptop GPU: ``--short``
passes in 30 s, every negative control mismatching (11.9M words for P3109
E4M3, 126 ties for RNA against RNE, 16.0M words for RO against RZ); all 2^32
words pass under RNE on CUDA, Triton and both CPU loops (9 min) and under
RNA, RU, RD, RZ and RO on CUDA and Triton.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator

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

R = RoundMode
DETERMINISTIC = [R.RNE, R.RNA, R.RU, R.RD, R.RZ, R.RO]
STOCHASTIC = [R.SR, R.SR_B, R.SR_C]

CASES = [
    ("OFP8_E4M3", OFP8_E4M3),
    ("OFP8_E4M3 SAT_NONE", dataclasses.replace(OFP8_E4M3, saturation=SaturationMode.SAT_NONE)),
    ("OFP8_E4M3 unsigned zero", dataclasses.replace(OFP8_E4M3, preserve_neg_zero=False)),
    ("OFP8_E5M2", OFP8_E5M2),
    ("OFP8_E5M2 SAT_FINITE", dataclasses.replace(OFP8_E5M2, saturation=SaturationMode.SAT_FINITE)),
    (
        "OFP8_E5M2 SAT_PROPAGATE",
        dataclasses.replace(OFP8_E5M2, saturation=SaturationMode.SAT_PROPAGATE),
    ),
    ("OCP_E2M3", OCP_E2M3),
    ("OCP_E3M2", OCP_E3M2),
    ("OCP_E2M1", OCP_E2M1),
]

SIGN = -(1 << 31)  # the sign bit as an int32
INF_WORD = 0x7F800000
QNAN_WORD = 0x7FC00000
CHUNK = 1 << 24
STRIDE = 251


# --- the reference --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Grid:
    """A format's non-negative values on its grid continued past the top
    binade (float64, exact), the index of ``max_finite`` among them, and its
    domain and saturation. A value's index has the parity of its code."""

    values: torch.Tensor
    max_index: int
    saturation: SaturationMode
    extended: bool
    preserve_neg_zero: bool

    @property
    def max_finite(self) -> float:
        return float(self.values[self.max_index])


def make_grid(fmt: OCPFloat, device: torch.device) -> Grid:
    m, min_exp = fmt.man_bits, 1 - fmt.bias
    codes = 1 << m
    sub = torch.arange(codes, dtype=torch.float64) * 2.0 ** (min_exp - m)
    # binades up to 2^129, past binary32's largest finite value
    binades = torch.exp2(torch.arange(min_exp, 130, dtype=torch.float64))
    mantissas = 1 + torch.arange(codes, dtype=torch.float64) / codes
    values = torch.cat([sub, (binades[:, None] * mantissas[None, :]).reshape(-1)])
    top = (1 << fmt.exp_bits) - 1 - fmt.bias
    max_index = (top - min_exp + 1) * codes + codes - 1 - fmt.reserved_codes
    grid = Grid(
        values.to(device),
        max_index,
        fmt.saturation,
        fmt.domain is Domain.EXTENDED,
        fmt.preserve_neg_zero,
    )
    assert grid.max_finite == fmt.max_finite, (grid.max_finite, fmt.max_finite)
    return grid


def neighbours(grid: Grid, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Indices of the grid values below and above each magnitude ``a``
    (float64), and whether ``a`` is one of them."""
    lo = torch.searchsorted(grid.values, a, right=True) - 1
    exact = grid.values[lo] == a
    return lo, lo + (~exact).long(), exact


def reference(words: torch.Tensor, grid: Grid, mode: RoundMode) -> torch.Tensor:
    """The word each binary32 word rounds to under ``mode``."""
    x = words.view(torch.float32)
    negative = words < 0
    nan, inf = torch.isnan(x), torch.isinf(x)
    a = torch.where(nan | inf, 0.0, x.abs()).to(torch.float64)
    lo, hi, exact = neighbours(grid, a)
    if mode is R.RZ:
        up = torch.zeros_like(exact)
    elif mode is R.RU:
        up = ~negative
    elif mode is R.RD:
        up = negative
    elif mode is R.RO:
        up = hi % 2 == 1
    else:
        below, above = a - grid.values[lo], grid.values[hi] - a  # exact in binary64
        tie = above == below
        up = (above < below) | (tie & (hi % 2 == 0) if mode is R.RNE else tie)
    index = torch.where(up & ~exact, hi, lo)

    max_word = torch.tensor(grid.max_finite, dtype=torch.float32).view(torch.int32).item()
    mag = grid.values[index.clamp(max=grid.max_index)].to(torch.float32).view(torch.int32)
    toward_zero = (
        torch.ones_like(negative)
        if mode is R.RZ
        else (
            ~negative
            if mode is R.RD
            else (negative if mode is R.RU else torch.zeros_like(negative))
        )
    )
    past = INF_WORD if grid.extended else QNAN_WORD
    overflow = torch.full_like(mag, max_word)
    if grid.saturation is SaturationMode.SAT_NONE:
        overflow = torch.where(toward_zero, overflow, torch.full_like(mag, past))
    mag = torch.where(index > grid.max_index, overflow, mag)
    keeps_inf = grid.saturation is not SaturationMode.SAT_FINITE
    mag = torch.where(inf, past if keeps_inf else max_word, mag)

    signed = negative & ((mag != 0) | grid.preserve_neg_zero)
    out = torch.where(signed, mag | SIGN, mag)
    return torch.where(nan, words, out)


# --- the words ------------------------------------------------------------------------------


def edge_words(grid: Grid, device: torch.device) -> torch.Tensor:
    """Words within two ulps of every grid value and midpoint in binary32's
    range, both signs, and binary32's specials."""
    v = grid.values[grid.values < 2.0**128]
    points = torch.cat([v, (v[:-1] + v[1:]) / 2]).to(torch.float32).view(torch.int32)
    near = points[:, None].long() + torch.arange(-2, 3, device=device)[None, :]
    near = near.reshape(-1).to(torch.int32)
    specials = torch.tensor(
        [
            0,
            1,
            0x007FFFFF,
            0x00800000,
            0x7F7FFFFF,
            INF_WORD,
            INF_WORD + 1,
            QNAN_WORD,
            0x7FC00001,
            0x7FFFFFFF,
        ],
        dtype=torch.int64,
        device=device,
    ).to(torch.int32)
    words = torch.cat([near, specials])
    return torch.unique(torch.cat([words, words | SIGN]))


def word_chunks(short: bool, grid: Grid, device: torch.device) -> Iterator[torch.Tensor]:
    if short:
        yield edge_words(grid, device)
        for base in range(0, 1 << 32, CHUNK * STRIDE):
            stop = min(base + CHUNK * STRIDE, 1 << 32)
            yield torch.arange(base, stop, STRIDE, dtype=torch.int64, device=device).to(torch.int32)
        return
    for base in range(0, 1 << 32, CHUNK):
        yield torch.arange(base, base + CHUNK, dtype=torch.int64, device=device).to(torch.int32)


# --- the backends ---------------------------------------------------------------------------


def _triton_cast(fmt: OCPFloat, mode: RoundMode):
    import triton
    import triton.language as tl

    from mptorch.quant._triton.casts import apply_rne_slot, encode_det_slot

    slot = encode_det_slot(Quant(fmt, mode))
    if slot is None:
        return None
    si, sf = slot

    @triton.jit
    def _k(
        x_ptr,
        y_ptr,
        n,
        KIND: tl.constexpr,
        I0: tl.constexpr,
        I1: tl.constexpr,
        I2: tl.constexpr,
        I3: tl.constexpr,
        I4: tl.constexpr,
        I5: tl.constexpr,
        F0: tl.constexpr,
        F1: tl.constexpr,
        F2: tl.constexpr,
        F3: tl.constexpr,
        F4: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = apply_rne_slot(x, KIND, I0, I1, I2, I3, I4, I5, F0, F1, F2, F3, F4)
        tl.store(y_ptr + offs, y, mask=mask)

    def run(x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        _k[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), *si, *sf, BLOCK=1024)
        return y

    return run


def backend_casts(fmt: OCPFloat, mode: RoundMode, backends: list[str]) -> dict:
    q = Quant(fmt, mode)
    casts: dict = {}
    if "cuda" in backends:
        casts["cuda"] = q
    if "triton" in backends:
        cast = _triton_cast(fmt, mode)
        if cast is not None:
            casts["triton"] = cast
    if "cpu" in backends:
        casts["cpu"] = lambda x: q(x.cpu()).to(x.device)
    return casts


# --- the passes -----------------------------------------------------------------------------


def sweep(name, fmt, mode, backends, short, device, *, against=None) -> dict[str, int]:
    """Mismatched words per backend; ``against`` names another format and
    mode whose reference the casts are held to (a negative control)."""
    ref_fmt, ref_mode = against or (fmt, mode)
    grid = make_grid(ref_fmt, device)
    casts = backend_casts(fmt, mode, backends)
    bad = dict.fromkeys(casts, 0)
    first: dict[str, tuple[int, int, int]] = {}
    for words in word_chunks(short, grid, device):
        want = reference(words, grid, ref_mode)
        x = words.view(torch.float32)
        for backend, cast in casts.items():
            diff = cast(x).view(torch.int32) != want
            count = int(diff.sum())
            if count:
                bad[backend] += count
                if backend not in first:
                    i = int(diff.nonzero()[0])
                    got = cast(x[i : i + 1]).view(torch.int32)
                    first[backend] = (int(words[i]), int(got[0]), int(want[i]))
    if against is None:
        status = "PASS" if not any(bad.values()) else "FAIL"
        counts = "  ".join(f"{b}: {n:9d}" for b, n in bad.items())
        print(f"[{status}] {name:24s} {mode.name:3s} | {counts}")
        for backend, (w, g, r) in first.items():
            print(
                f"       {backend}: in=0x{w & 0xFFFFFFFF:08x} got=0x{g & 0xFFFFFFFF:08x} "
                f"want=0x{r & 0xFFFFFFFF:08x}"
            )
    return bad


def negative_controls(backends, short, device) -> bool:
    """Each must report mismatches: a sweep that cannot fail shows nothing."""
    controls = [
        ("P3109 E4M3 vs OFP8_E4M3", E4M3, R.RNE, (OFP8_E4M3, R.RNE)),
        ("RNA vs RNE (ties reached)", OFP8_E4M3, R.RNA, (OFP8_E4M3, R.RNE)),
        ("RO vs RZ (inexact reached)", OFP8_E5M2, R.RO, (OFP8_E5M2, R.RZ)),
    ]
    ok = True
    for name, fmt, mode, against in controls:
        bad = sweep(name, fmt, mode, backends, short, device, against=against)
        bites = all(bad.values())
        ok = ok and bites
        counts = "  ".join(f"{b}: {n:9d}" for b, n in bad.items())
        print(f"[{'PASS' if bites else 'FAIL'}] control {name:30s} | {counts}")
    return ok


_GFLOAT_MODES = {
    R.RNE: "TiesToEven",
    R.RNA: "TiesToAway",
    R.RU: "TowardPositive",
    R.RD: "TowardNegative",
    R.RZ: "TowardZero",
    R.RO: "ToOdd",
}
_GFLOAT_FORMATS = {(3, 4): "e4m3", (2, 5): "e5m2", (3, 2): "e2m3", (2, 3): "e3m2", (1, 2): "e2m1"}


def gfloat_check(device, modes, short) -> bool:
    """The reference against gfloat on the edge words and a random sample
    (every word when not ``short`` would take hours in numpy)."""
    from gfloat import RoundMode as G
    from gfloat import formats, round_ndarray

    warnings.filterwarnings("ignore", category=DeprecationWarning, module="gfloat")
    gen = torch.Generator(device="cpu").manual_seed(0)
    sample = torch.randint(-(1 << 31), 1 << 31, (1 << (18 if short else 22),), generator=gen)
    ok = True
    for name, fmt in CASES:
        fi = getattr(formats, f"format_info_ocp_{_GFLOAT_FORMATS[fmt.man_bits, fmt.exp_bits]}")
        grid = make_grid(fmt, device)
        words = torch.cat([edge_words(grid, device).cpu(), sample.to(torch.int32)])
        x = words.view(torch.float32)
        propagate = fmt.saturation is SaturationMode.SAT_PROPAGATE
        keep = ~torch.isnan(x) & ~(torch.isinf(x) if propagate else torch.zeros_like(x, dtype=bool))
        words, x = words[keep], x[keep]
        sat = fmt.saturation is not SaturationMode.SAT_NONE
        for mode in modes:
            got = reference(words.to(device), grid, mode).cpu().view(torch.float32)
            want = torch.from_numpy(
                round_ndarray(fi, x.double().numpy(), getattr(G, _GFLOAT_MODES[mode]), sat=sat)
            ).float()
            if not fmt.preserve_neg_zero:  # gfloat's OCP zero is signed
                want = torch.where(want == 0, 0.0, want)
            same = (got.view(torch.int32) == want.view(torch.int32)) | (
                torch.isnan(got) & torch.isnan(want)
            )
            count = int((~same).sum())
            ok = ok and count == 0
            if count:
                i = int((~same).nonzero()[0])
                print(
                    f"[FAIL] gfloat {name:24s} {mode.name:3s} | {count} words, e.g. "
                    f"{x[i].item()!r}: reference {got[i].item()!r}, gfloat {want[i].item()!r}"
                )
    print(
        f"[{'PASS' if ok else 'FAIL'}] reference against gfloat ({len(CASES)} formats, "
        f"{len(modes)} modes)"
    )
    return ok


def sr_means(backends, device, repeats=4096) -> bool:
    """Each input sits a chosen fraction of the way between two neighbours
    (below 2^-(N+1), at X = 1/2 and 3/2 where SR_B and SR_C part from SR, and
    two plain fractions), both signs; every result must be a neighbour, and
    the share rounded up P3109's probability within six standard deviations
    (exactly zero where the probability is zero)."""
    ok = True
    for name, fmt in CASES:
        grid = make_grid(fmt, device)
        lo = grid.values[: grid.max_index]
        step = grid.values[1 : grid.max_index + 1] - lo
        for n in (4, 8):
            fracs = torch.tensor(
                [2.0 ** -(n + 2), 2.0 ** -(n + 1), 3 * 2.0 ** -(n + 1), 1 / 3, 0.9],
                dtype=torch.float64,
                device=device,
            )
            mags = (lo[:, None] + fracs[None, :] * step[:, None]).reshape(-1)
            x32 = torch.cat([mags, -mags]).to(torch.float32)
            a = x32.abs().double()
            lo_i, hi_i, exact = neighbours(grid, a)
            x32, a, lo_i, hi_i = x32[~exact], a[~exact], lo_i[~exact], hi_i[~exact]
            lo_v, hi_v = grid.values[lo_i], grid.values[hi_i]
            X = (a - lo_v) / (hi_v - lo_v) * 2**n  # exact: the step is a power of two
            expected = {R.SR: X.floor(), R.SR_B: (X + 0.5).floor(), R.SR_C: X.round()}
            for mode in STOCHASTIC:
                p = expected[mode] / 2**n
                q = Quant(fmt, mode, prng_bits=n)
                for backend in [b for b in backends if b in ("cuda", "cpu")]:
                    xs = x32.repeat(repeats).to(backend)
                    out = q(xs).to(device).view(repeats, -1).abs().double()
                    on_grid = ((out == lo_v) | (out == hi_v)).all()
                    ups = (out == hi_v).sum(0).double()
                    sd = (repeats * p * (1 - p)).sqrt()
                    off = (ups - repeats * p).abs() > 6 * sd + 1e-9
                    bad = int(off.sum()) + (0 if on_grid else 1)
                    ok = ok and bad == 0
                    if bad:
                        print(
                            f"[FAIL] SR mean {name:24s} {mode.name:4s} N={n} {backend}: "
                            f"{int(off.sum())} inputs off, on grid: {bool(on_grid)}"
                        )
    print(
        f"[{'PASS' if ok else 'FAIL'}] stochastic means ({len(CASES)} formats, "
        f"SR/SR_B/SR_C, N = 4 and 8)"
    )
    return ok


def torch_fp8_check(device, short) -> bool:
    """``torch.float8_e4m3fn`` saturates and ``float8_e5m2`` does not, as
    ``OFP8_E4M3`` and ``OFP8_E5M2``; NaN payloads are torch's own."""
    bad = 0
    for fmt, dtype in ((OFP8_E4M3, torch.float8_e4m3fn), (OFP8_E5M2, torch.float8_e5m2)):
        q = Quant(fmt)
        for words in word_chunks(short, make_grid(fmt, device), device):
            x = words.view(torch.float32)
            got, want = q(x), x.to(dtype).to(torch.float32)
            same = (got.view(torch.int32) == want.view(torch.int32)) | (
                torch.isnan(got) & torch.isnan(want)
            )
            bad += int((~same).sum())
    print(f"[{'PASS' if bad == 0 else 'FAIL'}] torch float8 casts | mismatched: {bad}")
    return bad == 0


def bench_speed() -> None:
    n = 1 << 24
    for dev in ("cuda", "cpu"):
        x = torch.randn(n, device=dev, dtype=torch.float32)
        q_bk = Quant(
            dataclasses.replace(E4M3, saturation=SaturationMode.SAT_FINITE, domain=Domain.EXTENDED)
        )
        for label, fn in (
            ("BinaryK E4M3 SAT", q_bk),
            ("OFP8_E4M3", Quant(OFP8_E4M3)),
            ("OCP_E2M1", Quant(OCP_E2M1)),
        ):
            for _ in range(3):
                fn(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            iters = 50 if dev == "cuda" else 10
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            print(f"  {dev:4s} | {label:20s}: {dt * 1e3:6.3f} ms ({dt * 1e9 / n:.4f} ns/elem)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--short", action="store_true", help="edge words and a stride sample")
    parser.add_argument("--backends", default="cuda,triton,cpu,cpu-scalar")
    parser.add_argument("--modes", default=",".join(m.name for m in DETERMINISTIC))
    parser.add_argument("--no-extras", action="store_true", help="only pass 1 (the child's)")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    backends = args.backends.split(",")
    modes = [R[m] for m in args.modes.split(",")]
    device = torch.device("cuda")
    t0 = time.perf_counter()
    print(
        f"MPTORCH_CPU_SIMD={os.environ.get('MPTORCH_CPU_SIMD', '(unset)')}, "
        f"{'short' if args.short else 'all 2^32 words'}, backends {backends}"
    )

    ok = True
    for name, fmt in CASES:
        for mode in modes:
            ok = not any(sweep(name, fmt, mode, backends, args.short, device).values()) and ok
    if not args.no_extras:
        ok = (
            negative_controls([b for b in backends if b != "cpu-scalar"], args.short, device) and ok
        )
        ok = gfloat_check(device, modes, args.short) and ok
        ok = sr_means(backends, device) and ok
        ok = torch_fp8_check(device, args.short) and ok
    if "cpu-scalar" in backends:
        child = [
            sys.executable,
            __file__,
            "--backends",
            "cpu",
            "--modes",
            args.modes,
            "--no-extras",
        ]
        if args.short:
            child.append("--short")
        print("--- the CPU's scalar loop (MPTORCH_CPU_SIMD=0) ---", flush=True)
        env = dict(os.environ, MPTORCH_CPU_SIMD="0")
        ok = subprocess.run(child, env=env).returncode == 0 and ok
    print(f"\n{'PASS' if ok else 'FAIL'}: finished in {time.perf_counter() - t0:.1f} s")
    if args.bench:
        print("\nThroughput (2^24 float32 elements):")
        bench_speed()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
