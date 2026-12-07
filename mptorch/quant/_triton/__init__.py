"""Optional Triton backend for fused quantized kernels on CUDA.

Every symbol here is loaded lazily on first use so importing ``mptorch`` incurs
zero Triton import overhead and remains fully functional when Triton is absent
or disabled via ``MPTORCH_TRITON=0``.
"""

from __future__ import annotations

import os

_HAS_TRITON: bool | None = None


def _has_triton() -> bool:
    global _HAS_TRITON
    if _HAS_TRITON is None:
        try:
            import triton  # noqa: F401
            import triton.language  # noqa: F401

            _HAS_TRITON = True
        except Exception:
            _HAS_TRITON = False
    return _HAS_TRITON


def triton_available() -> bool:
    """Return True if Triton is installed and not disabled by ``MPTORCH_TRITON=0``."""
    if os.environ.get("MPTORCH_TRITON", "1") == "0":
        return False
    return _has_triton()


def triton_fused_gemm_enabled() -> bool:
    """Return True if opt-in low-VRAM Triton load-quantize GEMM fusion is enabled.

    Enabled via ``MPTORCH_TRITON_FUSE_GEMM=1`` (default off, because the C++
    carrier SGEMM path is faster on compute-bound shapes while Triton fusion
    eliminates intermediate operand buffers for 3x lower extra peak VRAM).
    """
    return os.environ.get("MPTORCH_TRITON_FUSE_GEMM", "0") == "1" and triton_available()
