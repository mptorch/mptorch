"""mptorch's exact Triton kernels under Triton's default FP contraction.

``conftest.py`` turns Triton's contraction of a multiply and an add into an
FMA off for the whole suite, so that compiled code computes what eager
computes: Inductor's generated kernels would contract otherwise. Users run
Triton's default, contraction on. The word-for-word claims of mptorch's own
Triton kernels (the norms and softmax, the Hadamard rotation, the fused GEMM,
the Inductor quantizer lowerings) must not depend on it, so this test runs the
modules that hold those claims again, in a child process with contraction on.

Triton reads the setting once per process, so it cannot be changed inside the
suite. Triton's own cache keys on it; Inductor's cache is given a directory of
its own, since nothing says its key does.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
import tempfile
import textwrap

import pytest

from tests.markers import requires_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_EXACT_MODULES = [
    "tests/test_triton_norm.py",
    "tests/test_triton_hadamard.py",
    "tests/test_triton_fused_gemm.py",
    "tests/test_inductor_lowering.py",
]

# a * b + c with c = -RN(a * b): zero unless the kernel contracts to an FMA
_CONTRACTS = textwrap.dedent(
    """
    import torch, triton, triton.language as tl

    @triton.jit
    def k(x, y, z, o, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(o + i, tl.load(x + i) * tl.load(y + i) + tl.load(z + i))

    x = torch.randn(256, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    y = x.flip(0) + 0.5
    z = -(x.double() * y.double()).float()
    o = torch.empty_like(x)
    k[(1,)](x, y, z, o, 256)
    print(int((o != 0).sum()))
    """
)


def _child_env() -> dict[str, str]:
    inductor = os.path.join(tempfile.gettempdir(), f"torchinductor_{getpass.getuser()}_fp_fusion")
    return {**os.environ, "TRITON_DEFAULT_FP_FUSION": "1", "TORCHINDUCTOR_CACHE_DIR": inductor}


@requires_cuda
def test_exact_triton_kernels_keep_their_words_under_contraction():
    pytest.importorskip("triton")
    from mptorch.quant._triton import triton_available

    if not triton_available():
        pytest.skip("Triton is disabled or unavailable")
    env = _child_env()
    # the child really contracts: a kernel whose result is an FMA's residue
    probe = subprocess.run(
        [sys.executable, "-c", _CONTRACTS], cwd=_ROOT, env=env, capture_output=True, text=True
    )
    assert probe.returncode == 0, probe.stderr[-2000:]
    assert int(probe.stdout.split()[-1]) > 0, "the child process did not contract"

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *_EXACT_MODULES],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
