"""MPTorch: mixed-precision arithmetic simulation for PyTorch.

Importing this package loads the compiled ``mptorch._C`` extension, registers
the ``torch.ops.mptorch`` operators, and re-exports the number formats,
presets, and rounding modes from :mod:`mptorch.number`. Quantizers,
differentiable ops, layers, and model instrumentation live in
:mod:`mptorch.quant`.
"""

import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

import torch

from . import _C  # type: ignore # noqa: F401

# Pin torch's CUDA architecture list to the GPUs that are present, unless the
# environment already names one. Anything torch compiles later in this process
# (`torch.utils.cpp_extension.load`, a JIT-built extension) then targets those
# architectures instead of torch's default of every architecture it knows,
# which is a large difference in compile time. The extension imported above is
# prebuilt, so this does not affect it. Every visible GPU's architecture is
# named, not GPU 0's alone, or a JIT build could not run on the others of a
# machine with GPUs of two generations.
if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
    _archs = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(f"{a}.{b}" for a, b in sorted(_archs))
    del _archs

from .number import (
    E2M1,
    E2M3,
    E3M2,
    E4M3,
    E5M2,
    E8M0,
    MXFP4_E2M1,
    MXFP6_E2M3,
    MXFP6_E3M2,
    MXFP8_E4M3,
    MXFP8_E5M2,
    NVFP4,
    OCP_E2M1,
    OCP_E2M3,
    OCP_E3M2,
    OFP8_E4M3,
    OFP8_E5M2,
    AccumulateAlgorithm,
    BinaryK,
    BlockFormat,
    Domain,
    FixedPoint,
    FloatFormat,
    FormatRangeWarning,
    Number,
    OCPFloat,
    Overflow,
    RoundMode,
    SaturationMode,
    ScaleRounding,
    SubnormalsMode,
    SuperFP,
    bfp,
)

# The version is pyproject.toml's, which `uv sync` installs with the package.
# A source tree imported without being installed (the extension built in place
# and the directory on sys.path) has no such metadata.
try:
    __version__ = _dist_version("mptorch")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "SaturationMode",
    "Domain",
    "Overflow",
    "SubnormalsMode",
    "RoundMode",
    "AccumulateAlgorithm",
    "Number",
    "FloatFormat",
    "BinaryK",
    "OCPFloat",
    "SuperFP",
    "BlockFormat",
    "ScaleRounding",
    "FixedPoint",
    "FormatRangeWarning",
    "E8M0",
    "E4M3",
    "E5M2",
    "E2M1",
    "E2M3",
    "E3M2",
    "OFP8_E4M3",
    "OFP8_E5M2",
    "OCP_E2M3",
    "OCP_E3M2",
    "OCP_E2M1",
    "MXFP8_E4M3",
    "MXFP8_E5M2",
    "MXFP6_E2M3",
    "MXFP6_E3M2",
    "MXFP4_E2M1",
    "NVFP4",
    "bfp",
]
