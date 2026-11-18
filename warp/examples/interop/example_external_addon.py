# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example External Addon
#
# A small external package provides a native value, a header-defined function,
# and independent CPU/CUDA headers. An optional addon-managed host library
# supplies configuration through ctypes; generated kernels use only headers.
#
# Run without a host library:
#   python -m warp.examples.interop.example_external_addon --device cpu
#
# Build the optional host runtime on Linux:
#   c++ -shared -fPIC warp/examples/interop/external_addon/runtime.cpp -o /tmp/libexample_addon.so
#   python -m warp.examples.interop.example_external_addon --host-library /tmp/libexample_addon.so
###########################################################################

import argparse
import ctypes
from pathlib import Path

import numpy as np

import warp as wp
import warp.experimental.build


class Config(ctypes.Structure):
    _fields_ = [("scale", ctypes.c_float), ("offset", ctypes.c_float)]


wp.experimental.build.add_native_type(
    Config,
    native_name="example_addon::Config",
    fields="auto",
    initializer="aggregate",
)
transform = wp.experimental.build.add_builtin(
    "transform",
    {"config": Config, "value": wp.float32},
    wp.float32,
    native_name="example_addon::transform",
    scope=__name__,
)


def build_options():
    """Describe all direct and transitive implementation dependencies."""
    root = Path(__file__).resolve().parent / "external_addon"
    return wp.ModuleBuildOptions(
        include_dirs=[root],
        cpu_headers=["operations_cpu.h"],
        cuda_headers=["operations_cuda.h"],
        extra_build_dependencies=[root / "config.h", root / "operations_cpu.h", root / "operations_cuda.h"],
    )


class Addon:
    """Own an optional host runtime and its native configuration.

    Args:
        host_library: Optional path to the separately built host shared library.
    """

    def __init__(self, host_library=None):
        self.library = None
        scale = 2.0
        if host_library is not None:
            path = Path(host_library).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"External addon host library does not exist: {path}")
            try:
                self.library = ctypes.CDLL(str(path))
            except OSError as error:
                raise RuntimeError(f"Cannot load external addon host shared library {path}: {error}") from error
            try:
                get_scale = self.library.example_addon_default_scale
            except AttributeError as error:
                raise RuntimeError(
                    f"External addon host library {path} is missing example_addon_default_scale"
                ) from error
            get_scale.argtypes = []
            get_scale.restype = ctypes.c_float
            scale = get_scale()
        self.config = Config(scale, 1.0)


@wp.kernel(enable_backward=False)
def apply(config: Config, output: wp.array[wp.float32]):
    """Transform each index using the addon configuration and header implementation."""
    i = wp.tid()
    output[i] = transform(config, wp.float32(i))


def run(device=None, host_library=None):
    """Execute the addon and return its transformed values as a NumPy array.

    Args:
        device: Device on which to execute the addon.
        host_library: Optional host shared library supplying the scale factor.

    Returns:
        Four transformed values copied to a NumPy array.
    """
    addon = Addon(host_library)
    wp.set_module_build_options(build_options(), key=__name__, module=apply.module)
    output = wp.empty(4, dtype=wp.float32, device=device)
    wp.launch(apply, dim=output.size, inputs=[addon.config], outputs=[output], device=device)
    # numpy() synchronizes before addon (and its library handle) leaves scope.
    result = output.numpy()
    np.testing.assert_allclose(result, np.arange(4) * addon.config.scale + addon.config.offset)
    print(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--host-library", default=None)
    args = parser.parse_args()
    run(args.device, args.host_library)
