# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_test_devices


class Descriptor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("bias", ctypes.c_int32)]


wp.build_experimental.add_native_type(Descriptor, native_name="native_snapshot::Descriptor", initializer="bytes")
wp.build_experimental.add_builtin(
    "_snapshot_read", {"descriptor": Descriptor}, wp.int32, native_name="native_snapshot::read"
)

PREAMBLE = """
namespace native_snapshot {
struct Descriptor { const int* data; int bias; };
CUDA_CALLABLE inline int read(Descriptor value) { return value.data[0] + value.bias; }
}
"""


def make_snapshot_kernel(captured):
    @wp.kernel(module="unique", enable_backward=False)
    def read(out: wp.array[wp.int32]):
        local = Descriptor(captured)
        out[0] = wp._snapshot_read(local)

    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=PREAMBLE, extra_cuda_preamble=PREAMBLE)},
        module=read.module,
    )
    return read


def test_native_snapshot(test, device):
    """Snapshot opaque descriptors without confusing separate captured allocations."""
    first_data = wp.array([2], dtype=wp.int32, device=device)
    second_data = wp.array([11], dtype=wp.int32, device=device)
    first = make_snapshot_kernel(Descriptor(first_data.ptr, 5))
    second = make_snapshot_kernel(Descriptor(second_data.ptr, 9))
    output = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(first, dim=1, outputs=[output], device=device)
    test.assertEqual(int(output.numpy()[0]), 7)
    wp.launch(second, dim=1, outputs=[output], device=device)
    test.assertEqual(int(output.numpy()[0]), 20)
    # Pointee contents remain runtime data, not part of the compiled snapshot.
    first_data.fill_(13)
    wp.launch(first, dim=1, outputs=[output], device=device)
    test.assertEqual(int(output.numpy()[0]), 18)


def test_native_snapshot_rejects_nontrivial_type(test, device):
    """Preserve the ABI guard when a binding opts into byte initialization."""

    @wp.kernel(module="unique", enable_backward=False)
    def read(value: Descriptor, out: wp.array[wp.int32]):
        out[0] = wp._snapshot_read(value)

    nontrivial = PREAMBLE.replace(
        "struct Descriptor { const int* data; int bias; };",
        "struct Descriptor { const int* data; int bias; CUDA_CALLABLE ~Descriptor() {} };",
    )
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=nontrivial, extra_cuda_preamble=nontrivial)},
        module=read.module,
    )
    output = wp.zeros(1, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(Exception, "kernel build failed"):
        wp.launch(read, dim=1, inputs=[Descriptor(output.ptr, 0)], outputs=[output], device=device)


class TestExternalNativeValues(unittest.TestCase):
    pass


add_function_test(TestExternalNativeValues, "test_native_snapshot", test_native_snapshot, devices=get_test_devices())
add_function_test(
    TestExternalNativeValues,
    "test_native_snapshot_rejects_nontrivial_type",
    test_native_snapshot_rejects_nontrivial_type,
    devices=get_test_devices(),
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
