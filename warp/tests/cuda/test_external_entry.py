# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import sys
import tempfile
import unittest
from typing import Any

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices

wp.experimental.build.add_builtin(
    "_external_entry_scale", {"address": wp.uint64, "factor": wp.int32}, native_name="external_entry::scale"
)


class NativeArguments(ctypes.Structure):
    """Describe the native by-value launch arguments."""

    _fields_ = [("data", ctypes.c_void_p), ("factor", ctypes.c_int32), ("bias", ctypes.c_int32)]


wp.experimental.build.add_native_type(NativeArguments, native_name="external_entry::Arguments")
wp.experimental.build.add_builtin(
    "_external_entry_native_scale", {"arguments": NativeArguments}, native_name="external_entry::native_scale"
)


@wp.kernel(module="unique", name="external_scale", entry_point_abi="external", enable_backward=False)
def scale(address: wp.uint64, factor: wp.int32):
    """Scale native memory with the external runtime's physical thread indexing."""
    wp._external_entry_scale(address, factor)


wp.set_module_options(
    {
        "extra_build_options": wp.ModuleBuildOptions(
            extra_cuda_preamble="""
namespace external_entry {
__device__ inline void scale(unsigned long long address, int factor) {
    unsigned index = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * (threadIdx.z + blockDim.z *
        (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))));
    reinterpret_cast<int*>(address)[index] *= factor;
}
struct Arguments { int* data; int factor; int bias; };
__device__ inline void native_scale(Arguments arguments) {
    unsigned index = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * (threadIdx.z + blockDim.z *
        (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))));
    arguments.data[index] = arguments.data[index] * arguments.factor + arguments.bias;
}
}
"""
        )
    },
    module=scale.module,
)


def launch_artifact(test, device, kernel, values, params, *, block=(4, 2, 1), expected=6):
    """Launch a public AOT artifact with the requested physical block geometry."""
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
            stream.wait_stream(wp.get_stream(device))
            test.assertEqual(driver.cuLaunchKernel(function, 2, 2, 1, *block, 0, stream.cuda_stream, params, None), 0)
            wp.synchronize_stream(stream)
            np.testing.assert_array_equal(values.numpy(), np.full(values.shape, expected, dtype=np.int32))
        finally:
            # Keep the module and allocations alive until native work finishes.
            wp.synchronize_stream(stream)
            if module.value:
                test.assertEqual(driver.cuModuleUnload(module), 0)
            test.assertEqual(driver.cuCtxPopCurrent_v2(ctypes.byref(previous)), 0)


def test_external_driver_launch(test, device):
    """Launch declared scalar arguments through the CUDA Driver API."""
    values = wp.full(32, 2, dtype=wp.int32, device=device)
    address = ctypes.c_uint64(values.ptr)
    factor = ctypes.c_int32(3)
    params = (ctypes.c_void_p * 2)(ctypes.addressof(address), ctypes.addressof(factor))
    launch_artifact(test, device, scale, values, params)


def test_external_driver_launch_no_arguments(test, device):
    """Launch a zero-argument entry that captures a device allocation address."""
    values = wp.full(32, 2, dtype=wp.int32, device=device)
    address = wp.uint64(values.ptr)

    @wp.kernel(module="unique", name="external_captured_scale", entry_point_abi="external", enable_backward=False)
    def captured_scale():
        """Scale the captured allocation without implicit launch arguments."""
        wp._external_entry_scale(address, 3)

    wp.set_module_options(wp.get_module_options(scale.module), module=captured_scale.module)
    launch_artifact(test, device, captured_scale, values, None)


def test_external_driver_launch_native_argument(test, device):
    """Pass a native descriptor by value through the CUDA Driver API."""
    values = wp.full(32, 2, dtype=wp.int32, device=device)

    @wp.kernel(module="unique", name="external_native_scale", entry_point_abi="external", enable_backward=False)
    def native_scale(arguments: NativeArguments):
        """Update native memory using the declared descriptor argument."""
        wp._external_entry_native_scale(arguments)

    wp.set_module_options(wp.get_module_options(scale.module), module=native_scale.module)
    arguments = NativeArguments(values.ptr, 2, 2)
    params = (ctypes.c_void_p * 1)(ctypes.addressof(arguments))
    launch_artifact(test, device, native_scale, values, params)


def test_external_block_dim(test, device):
    """Count every thread in physical one-, two-, and three-dimensional blocks."""

    @wp.kernel(module="unique", name="external_block_size", entry_point_abi="external", enable_backward=False)
    def block_size(address: wp.uint64):
        """Scale native memory by the total physical thread count."""
        wp._external_entry_scale(address, wp.block_dim())

    wp.set_module_options(wp.get_module_options(scale.module), module=block_size.module)
    for block in ((8, 1, 1), (4, 2, 1), (2, 2, 2)):
        with test.subTest(block=block):
            values = wp.full(32, 2, dtype=wp.int32, device=device)
            address = ctypes.c_uint64(values.ptr)
            params = (ctypes.c_void_p * 1)(ctypes.addressof(address))
            launch_artifact(test, device, block_size, values, params, block=block, expected=16)


@wp.func_native(
    """
return threadIdx.x + blockDim.x *
    (threadIdx.y + blockDim.y * (threadIdx.z + blockDim.z *
    (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))));
"""
)
def external_query_index() -> int:
    """Flatten the external runtime's physical CUDA launch coordinates."""
    ...


@wp.func
def external_bvh_count(identifier: wp.uint64):
    """Count BVH intersections through a user-function boundary."""
    query = wp.bvh_query_aabb(identifier, wp.vec3(-1.0), wp.vec3(200.0))
    count = int(0)
    index = int(0)
    # Bound malformed traversals so a shared-stack regression cannot hang the test.
    for _step in range(1024):
        if wp.bvh_query_next(query, index):
            count += 1
        else:
            break
    return count


@wp.func_native(
    """
auto query = wp::mesh_query_aabb(identifier, wp::vec3(-1.0f), wp::vec3(200.0f));
int count = 0;
int index = 0;
for (int step = 0; step < 1024 && wp::mesh_query_aabb_next(query, index); ++step)
    ++count;
return count;
"""
)
def external_mesh_count(identifier: wp.uint64) -> int:
    """Count mesh intersections inside a native helper."""
    ...


@wp.struct
class QueryStackParams:
    """Provide a valid constant-parameter entry signature."""

    value: int


def test_external_query_stacks(test, device):
    """Traverse BVH and mesh queries with more physical threads than compiled lanes."""
    bounds = np.repeat(np.arange(128, dtype=np.float32)[:, None], 3, axis=1)
    bvh = wp.Bvh(
        wp.array(bounds, dtype=wp.vec3, device=device),
        wp.array(bounds + 0.25, dtype=wp.vec3, device=device),
    )
    vertices = np.zeros((384, 3), dtype=np.float32)
    vertices[:, 0] = np.repeat(np.arange(128), 3)
    vertices[1::3, 1] = 0.5
    vertices[2::3, 2] = 0.5
    mesh = wp.Mesh(
        wp.array(vertices, dtype=wp.vec3, device=device),
        wp.array(np.arange(384), dtype=int, device=device),
    )

    def make_kernel(count_query):
        """Bind the query helper before compiling its external entry."""

        @wp.kernel(
            module="unique",
            module_options={"block_dim": 128},
            name="external_query_count",
            entry_point_abi="external",
            cuda_max_registers=64,
            enable_backward=False,
        )
        def query_count(identifier: wp.uint64, output: wp.array[int]):
            """Write each physical thread's query result through the external ABI."""
            output[external_query_index()] = count_query(identifier)

        return query_count

    for count_query, geometry, block in (
        (external_bvh_count, bvh, (256, 1, 1)),
        (external_mesh_count, mesh, (8, 8, 4)),
    ):
        with test.subTest(query=count_query.key, block=block):
            query_count = make_kernel(count_query)
            values = wp.full(1024, -1, dtype=int, device=device)
            identifier = ctypes.c_uint64(geometry.id)
            descriptor = values.__ctype__()
            params = (ctypes.c_void_p * 2)(ctypes.addressof(identifier), ctypes.addressof(descriptor))
            launch_artifact(test, device, query_count, values, params, block=block, expected=128)


class TestExternalEntry(unittest.TestCase):
    """Check the external CUDA entry ABI and its unsupported operations."""

    def test_requires_forward_only(self):
        """Reject external entries without an explicit forward-only contract."""
        with self.assertRaisesRegex(ValueError, "requires enable_backward=False"):

            @wp.kernel(module="unique", entry_point_abi="external")
            def invalid():
                """Exercise the rejected backward-enabled external entry declaration."""
                pass

    def test_rejects_cpu(self):
        """Reject compiling an external CUDA entry for the CPU backend."""
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaisesRegex(wp.WarpCodegenError, "not supported by the CPU backend"):
                wp.compile_aot_module(scale.module, device="cpu", module_dir=output_dir)

    def test_rejects_warp_launch(self):
        """Reject launching an external entry through Warp."""
        with self.assertRaisesRegex(RuntimeError, "cannot be launched with wp.launch"):
            wp.launch(scale, dim=1, inputs=[wp.uint64(0), 1], device="cpu")


def test_external_rejects_tid(test, device):
    """Require a caller-defined indexing convention for external entry points."""

    @wp.kernel(module="unique", entry_point_abi="external", enable_backward=False)
    def invalid():
        """Exercise the unsupported Warp thread-indexing builtin."""
        i = wp.tid()

    with tempfile.TemporaryDirectory() as output_dir:
        with test.assertRaisesRegex(wp.WarpCodegenError, "cannot use wp.tid"):
            wp.compile_aot_module(invalid.module, device=device, module_dir=output_dir)


def test_external_rejects_tiles(test, device):
    """Reject shared tiles directly and register tiles through nested Warp helpers."""

    @wp.func
    def write_tile(out: wp.array[int]):
        """Write a register tile inside a leaf helper."""
        tile = wp.tile_ones(shape=256, dtype=int, storage="register")
        wp.tile_store(out, tile)

    @wp.func
    def forward(out: wp.array[int]):
        """Reach the tile without declaring local tile storage."""
        write_tile(out)

    def make_kernel(nested):
        """Select the direct or nested tile path before compilation."""

        @wp.kernel(module="unique", entry_point_abi="external", enable_backward=False)
        def invalid(out: wp.array[int]):
            """Exercise unsupported cooperative operations through the public kernel API."""
            if wp.static(nested):
                forward(out)
            else:
                tile = wp.tile_ones(shape=256, dtype=int, storage="shared")
                wp.tile_store(out, tile)

        return invalid

    for nested in (False, True):
        with test.subTest(nested=nested), tempfile.TemporaryDirectory() as output_dir:
            with test.assertRaisesRegex(wp.WarpCodegenError, "cannot use Warp tiles"):
                wp.compile_aot_module(make_kernel(nested).module, device=device, module_dir=output_dir)


def test_external_tile_query_admission(test, device):
    """Reject cooperative query state only for the new external ABI."""

    @wp.func
    def mesh_query_valid(identifier: Any):
        """Construct a cooperative query in a generic helper through its deprecated alias."""
        query = wp.mesh_query_aabb_tiled(identifier, wp.vec3(-1.0), wp.vec3(1.0))
        return wp.tile_query_valid(query)

    @wp.func
    def forward(identifier: wp.uint64):
        """Reach the cooperative query without declaring local query state."""
        return mesh_query_valid(identifier)

    def make_kernel(kind, abi):
        """Isolate each admission case from the other kernels in the module."""

        @wp.kernel(module="unique", entry_point_abi=abi, enable_backward=False)
        def query_entry(params: QueryStackParams):
            """Exercise query construction without a tile-valued advancement result."""
            if wp.static(kind == "bvh_aabb"):
                query = wp.tile_bvh_query_aabb(wp.uint64(params.value), wp.vec3(-1.0), wp.vec3(1.0))
                wp.tile_query_valid(query)
            elif wp.static(kind == "bvh_ray"):
                wp.tile_bvh_query_ray(wp.uint64(params.value), wp.vec3(-1.0), wp.vec3(1.0))
            else:
                forward(wp.uint64(params.value))

        return query_entry

    for kind, abi in (
        ("bvh_aabb", "external"),
        ("bvh_ray", "external"),
        ("mesh_aabb", "external"),
        ("mesh_aabb", "warp"),
        ("mesh_aabb", "external_constant_params"),
    ):
        with test.subTest(query=kind, abi=abi):
            kernel = make_kernel(kind, abi)
            with tempfile.TemporaryDirectory() as output_dir:
                if abi == "external":
                    with test.assertRaisesRegex(wp.WarpCodegenError, "cannot use Warp tiles"):
                        wp.compile_aot_module(kernel.module, device=device, module_dir=output_dir)
                else:
                    artifacts = wp.compile_aot_module(kernel.module, device=device, module_dir=output_dir)
                    test.assertEqual(len(artifacts), 1)


add_function_test(
    TestExternalEntry, "test_external_driver_launch", test_external_driver_launch, devices=get_cuda_test_devices()
)
add_function_test(
    TestExternalEntry, "test_external_block_dim", test_external_block_dim, devices=get_cuda_test_devices()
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

add_function_test(
    TestExternalEntry,
    "test_external_driver_launch_native_argument",
    test_external_driver_launch_native_argument,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestExternalEntry, "test_external_rejects_tiles", test_external_rejects_tiles, devices=get_cuda_test_devices()
)
add_function_test(
    TestExternalEntry,
    "test_external_tile_query_admission",
    test_external_tile_query_admission,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestExternalEntry, "test_external_query_stacks", test_external_query_stacks, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
