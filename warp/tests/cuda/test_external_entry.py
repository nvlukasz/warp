# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import sys
import tempfile
import unittest

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices

external_scale = wp.experimental.build.add_builtin(
    "external_scale", {"address": wp.uint64, "factor": wp.int32}, native_name="external_entry::scale"
)


@wp.kernel(module="unique", name="external_scale", entry_point_abi="external", enable_backward=False)
def scale(address: wp.uint64, factor: wp.int32):
    external_scale(address, factor)


wp.set_module_options(
    {
        "extra_build_options": wp.ModuleBuildOptions(
            extra_cuda_preamble="""
namespace external_entry {
__device__ inline void scale(unsigned long long address, int factor) {
    unsigned index = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * (blockIdx.x + gridDim.x * blockIdx.y));
    reinterpret_cast<int*>(address)[index] *= factor;
}
}
"""
        )
    },
    module=scale.module,
)


def launch_artifact(test, device, kernel, values, params):
    """Launch a public AOT artifact with a physical 2D grid and block."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    signatures = {
        "cuCtxPushCurrent_v2": [ctypes.c_void_p],
        "cuCtxPopCurrent_v2": [ctypes.POINTER(ctypes.c_void_p)],
        "cuModuleLoad": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p],
        "cuModuleGetFunction": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
        "cuModuleUnload": [ctypes.c_void_p],
        "cuLaunchKernel": [ctypes.c_void_p]
        + [ctypes.c_uint] * 7
        + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
    }
    for name, args in signatures.items():
        func = getattr(driver, name)
        func.argtypes = args
        func.restype = ctypes.c_int

    stream = wp.Stream(device)
    module = ctypes.c_void_p()
    previous = ctypes.c_void_p()
    with tempfile.TemporaryDirectory() as output_dir:
        artifacts = wp.compile_aot_module(
            kernel.module, device=device, module_dir=output_dir, use_ptx=False, strip_hash=True
        )
        test.assertEqual(len(artifacts), 1)
        test.assertEqual(driver.cuCtxPushCurrent_v2(device.context), 0)
        try:
            test.assertEqual(driver.cuModuleLoad(ctypes.byref(module), str(artifacts[0]).encode()), 0)
            function = ctypes.c_void_p()
            test.assertEqual(driver.cuModuleGetFunction(ctypes.byref(function), module, kernel.key.encode()), 0)
            test.assertEqual(driver.cuLaunchKernel(function, 2, 2, 1, 4, 2, 1, 0, stream.cuda_stream, params, None), 0)
            wp.synchronize_stream(stream)
            np.testing.assert_array_equal(values.numpy(), np.full(32, 6, dtype=np.int32))
        finally:
            # Keep the module and allocations alive until native work finishes.
            wp.synchronize_stream(stream)
            if module.value:
                test.assertEqual(driver.cuModuleUnload(module), 0)
            test.assertEqual(driver.cuCtxPopCurrent_v2(ctypes.byref(previous)), 0)


def test_external_driver_launch(test, device):
    values = wp.full(32, 2, dtype=wp.int32, device=device)
    address = ctypes.c_uint64(values.ptr)
    factor = ctypes.c_int32(3)
    params = (ctypes.c_void_p * 2)(ctypes.addressof(address), ctypes.addressof(factor))
    launch_artifact(test, device, scale, values, params)


def test_external_driver_launch_no_arguments(test, device):
    values = wp.full(32, 2, dtype=wp.int32, device=device)
    address = wp.uint64(values.ptr)

    @wp.kernel(module="unique", name="external_captured_scale", entry_point_abi="external", enable_backward=False)
    def captured_scale():
        external_scale(address, 3)

    wp.set_module_options(wp.get_module_options(scale.module), module=captured_scale.module)
    launch_artifact(test, device, captured_scale, values, None)


class TestExternalEntry(unittest.TestCase):
    def test_requires_forward_only(self):
        with self.assertRaisesRegex(ValueError, "requires enable_backward=False"):

            @wp.kernel(module="unique", entry_point_abi="external")
            def invalid():
                pass

    def test_rejects_cpu(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaisesRegex(wp.WarpCodegenError, "not supported by the CPU backend"):
                wp.compile_aot_module(scale.module, device="cpu", module_dir=output_dir)

    def test_rejects_warp_launch(self):
        with self.assertRaisesRegex(RuntimeError, "cannot be launched with wp.launch"):
            wp.launch(scale, dim=1, inputs=[wp.uint64(0), 1], device="cpu")


def test_external_rejects_tid(test, device):
    """Require a caller-defined indexing convention for external entry points."""

    @wp.kernel(module="unique", entry_point_abi="external", enable_backward=False)
    def invalid():
        i = wp.tid()

    with tempfile.TemporaryDirectory() as output_dir:
        with test.assertRaisesRegex(wp.WarpCodegenError, "cannot use wp.tid"):
            wp.compile_aot_module(invalid.module, device=device, module_dir=output_dir)


add_function_test(
    TestExternalEntry, "test_external_driver_launch", test_external_driver_launch, devices=get_cuda_test_devices()
)
add_function_test(
    TestExternalEntry,
    "test_external_driver_launch_no_arguments",
    test_external_driver_launch_no_arguments,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestExternalEntry, "test_external_rejects_tid", test_external_rejects_tid, devices=get_cuda_test_devices()
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
