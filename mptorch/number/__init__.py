"""Number formats, rounding modes, and carrier/storage compatibility checks.

The format classes are :class:`BinaryK`, :class:`OCPFloat`, and
:class:`SuperFP` (floating-point formats), :class:`FixedPoint`, and
:class:`BlockFormat` (blocks of elements sharing a scale), together with
presets for OCP OFP8, OCP MX v1.0, NVFP4, and :func:`bfp`. Every format object
is frozen and hashable.

:class:`RoundMode`, :class:`SaturationMode`, :class:`Domain`,
:class:`SubnormalsMode`, and :class:`AccumulateAlgorithm` mirror the C++
enums in ``csrc/common/modes.h`` by name and integer value. Kernels receive
``.value`` through ``torch.ops``, except a format's saturation mode and
domain, which travel as one integer (``modes._saturation_code``), so Python
and C++ definitions must stay in sync. :class:`Overflow` exists only in
Python: fixed-point MACs pass it as a boolean flag.

The ``check_*`` functions validate a format against two float types: the
*carrier* (binary32 or binary64) used for rounding, and the *storage* dtype of
the output tensor when it is narrower than the carrier. They raise
:exc:`ValueError` when the format cannot be simulated in that type, and emit
:class:`FormatRangeWarning` when only part of its range fits.
"""

# One module per format family, plus the modules they share:
#
#   modes        the enums: rounding, saturation, subnormals, accumulation, Domain and Overflow
#   base         the base classes Number and FloatFormat, FormatRangeWarning, and the
#                helpers that raise or warn about a format from inside a call
#   binaryk      BinaryK and its carrier and storage checks
#   ocp          OCPFloat (exact OCP OFP8 / MX element formats) and its checks
#   superfp      SuperFP and its carrier and storage checks
#   fixedpoint   FixedPoint and its carrier and storage checks
#   block        BlockFormat, ScaleRounding, and the code layout the block kernels decode
#   presets      the OCP MX and NVFP4 formats, and bfp
#   _carrier     the limits of the binary32 and binary64 carriers, and the range check
#                that BinaryK and SuperFP share
#   _storage     the checks that a narrower storage dtype can hold a format's results
#
# A new family gets a module of its own (its class, its checks and the code
# behind them), a line in this table, and its public names imported below.

from .base import FloatFormat, FormatRangeWarning, Number
from .binaryk import BinaryK
from .binaryk import check_binaryK as check_binaryK
from .binaryk import check_binaryK_carrier as check_binaryK_carrier
from .binaryk import check_binaryK_storage as check_binaryK_storage
from .block import BlockFormat
from .block import ScaleRounding as ScaleRounding
from .block import check_block_carrier as check_block_carrier
from .block import check_block_storage as check_block_storage
from .fixedpoint import FixedPoint
from .fixedpoint import check_fixedpoint as check_fixedpoint
from .fixedpoint import check_fixedpoint_carrier as check_fixedpoint_carrier
from .fixedpoint import check_fixedpoint_storage as check_fixedpoint_storage
from .modes import AccumulateAlgorithm, Domain, Overflow, RoundMode, SaturationMode, SubnormalsMode
from .ocp import OCPFloat
from .ocp import check_ocp as check_ocp
from .ocp import check_ocp_carrier as check_ocp_carrier
from .ocp import check_ocp_storage as check_ocp_storage
from .presets import (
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
    bfp,
)
from .superfp import SuperFP
from .superfp import check_superfp as check_superfp
from .superfp import check_superfp_carrier as check_superfp_carrier
from .superfp import check_superfp_storage as check_superfp_storage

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
