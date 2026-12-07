"""Optional Triton backend for fused quantized kernels on CUDA.

Every symbol here is loaded lazily on first use so importing ``mptorch`` incurs
zero Triton import overhead and remains fully functional when Triton is absent
or disabled via ``MPTORCH_TRITON=0``.
"""

from __future__ import annotations

import os

import torch

_HAS_TRITON: bool | None = None


def _has_triton() -> bool:
    """Whether the kernels' imports load: Triton, its CUDA libdevice and
    torch's ``triton_op``. A Triton too old or too new for one of them makes
    every path fall back to the C++ kernels instead of raising on first use."""
    global _HAS_TRITON
    if _HAS_TRITON is None:
        try:
            import triton  # noqa: F401
            import triton.language  # noqa: F401
            from torch.library import triton_op, wrap_triton  # noqa: F401
            from triton.language.extra.cuda import libdevice  # noqa: F401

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


# A device's compute capability, by device index: the query costs 2.2 us, on
# every tensor-core GEMM.
_CAPABILITY: dict[int, tuple[int, int]] = {}


def require_fp8_tensor_core(device: torch.device) -> None:
    """Validate that ``device`` supports Triton FP8 Tensor Core GEMMs (``sm_89+``).

    It imports no Triton, so a caller runs it before importing the
    tensor-core module, which fails without Triton."""
    if device.type != "cuda":
        raise RuntimeError(
            f"tensor_core=True requires a CUDA device with compute capability >= 8.9, got {device}"
        )
    if not triton_available():
        raise RuntimeError(
            "tensor_core=True requires Triton to be installed and enabled (MPTORCH_TRITON != 0)"
        )
    index = device.index
    capability = _CAPABILITY.get(index) if index is not None else None
    if capability is None:
        capability = torch.cuda.get_device_capability(device)
        if index is not None and not torch.compiler.is_compiling():
            _CAPABILITY[index] = capability
    major, minor = capability
    if (major, minor) < (8, 9):
        raise RuntimeError(
            f"tensor_core=True requires CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell), "
            f"got sm_{major}{minor}"
        )
