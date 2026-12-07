import os

import pytest
import torch

# Triton 3.9 contracts a multiply and an add into an FMA in the kernels Inductor
# generates around the ops, unless told otherwise, and warns that 3.10 stops by
# default. The suite takes 3.10's default now, which is also eager's: eager runs
# the two as separate kernels. Triton reads it when it compiles a kernel, after
# this module is imported. mptorch's own Triton kernels must give the same words
# either way: test_triton_contraction.py runs their exact tests with it on.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
# Collapse Triton autotune grids to one config during unit tests so small test
# shapes do not compile and benchmark every tile schedule from scratch.
os.environ.setdefault("MPTORCH_TRITON_FAST_AUTOTUNE", "1")


@pytest.fixture(scope="function", autouse=True)
def seed(request):
    """Seed torch's CPU and CUDA generators and make cuDNN deterministic before
    every test, so random inputs and stochastic-rounding draws repeat from run
    to run. The seed is 1234 unless the test carries
    ``tests.markers.parametrize_seed(...)``, which supplies each of its values
    through ``request.param``. Returns the seed in use, for a test that wants
    to seed a generator of its own the same way.

    A CUDA error such as an illegal memory access is sticky: once a kernel has
    raised one, every later CUDA call in the process fails, and this fixture
    would turn each remaining test, CPU ones included, into an error. The
    session stops at the first such call instead, so that the report ends at
    the test that broke the context rather than burying it under thousands of
    errors."""
    if hasattr(request, "param"):
        value = request.param
    else:
        value = 1234  # no parametrize_seed on the test
    try:
        # torch.manual_seed seeds every CUDA device too, so it is the first
        # call to fail
        torch.manual_seed(value)
        torch.cuda.manual_seed(value)
    except RuntimeError as error:  # torch.AcceleratorError is a RuntimeError
        pytest.exit(
            f"CUDA is unusable before {request.node.nodeid}: {error}\n"
            "An earlier CUDA test left a sticky error; it is the first CUDA failure "
            "reported above. Rerun that test alone with CUDA_LAUNCH_BLOCKING=1 to see "
            "the kernel that raised it.",
            returncode=1,
        )
    torch.backends.cudnn.deterministic = True
    return value


@pytest.fixture(autouse=True)
def _no_float64_on_mps(request):
    """Skip the MPS cases of a test parametrized over a device and a float64
    dtype or the binary64 carrier (a parameter that is ``torch.float64`` or
    the string ``"binary64"``): MPS has no float64 tensors, so there is
    nothing to run. A test that needs float64 on its device whatever its
    parameters takes ``tests.markers.float64_devices`` instead."""
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if params.get("device") == "mps" and any(
        v is torch.float64 or v == "binary64" for v in params.values()
    ):
        pytest.skip("MPS has no float64 tensors.")
