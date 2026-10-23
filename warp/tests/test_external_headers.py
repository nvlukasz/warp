# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import warp as wp
from warp.tests.unittest_utils import add_function_test, get_test_devices


@wp.func_native("return addon_value(x);")
def addon_value(x: int) -> int: ...


# A deliberately limited addon-owned declaration facade: it permits host API
# declarations using vector references, without claiming to implement vector.
_HOST_VECTOR_DECLARATIONS = """
#pragma once
namespace std {
template <class T> class allocator;
template <class T, class Allocator = allocator<T>> class vector;
}
"""
_MIXED_FRAMEWORK_HEADER = """
#pragma once
#include <vector>
#include "addon/value.h"
namespace addon {
int host_size(const std::vector<int>& values);
__device__ int twice(int x) { return x + x; }
}
__device__ int addon_value(int x) { return addon::twice(x) + ADDON_VALUE; }
"""


def _header_options(value):
    return wp.ModuleBuildOptions(
        extra_cuda_headers={
            "vector": _HOST_VECTOR_DECLARATIONS,
            "addon/framework.h": _MIXED_FRAMEWORK_HEADER,
            "addon/value.h": f"#define ADDON_VALUE {value}\n",
        },
        extra_cuda_preamble='#include "addon/framework.h"',
        extra_cpu_preamble=f"int addon_value(int x) {{ return x + x + {value}; }}",
    )


class TestExternalHeaders(unittest.TestCase):
    def test_validation(self):
        for headers in ([], {1: "source"}, {"header.h": b"source"}):
            with self.subTest(headers=headers), self.assertRaises(TypeError):
                wp.ModuleBuildOptions(extra_cuda_headers=headers)
        for name in ("", "/header.h", "../header.h", "a/./b.h", "a//b.h", "C:/x", "a\\b", "a\0b", 'a"b', "a\nb"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                wp.ModuleBuildOptions(extra_cuda_headers={name: "source"})
        with self.assertRaisesRegex(ValueError, "NUL"):
            wp.ModuleBuildOptions(extra_cuda_headers={"header.h": "source\0ignored"})
        original = {"header.h": "one"}
        options = wp.ModuleBuildOptions(extra_cuda_headers=original)
        original["header.h"] = "two"
        self.assertEqual(options.extra_cuda_headers["header.h"], "one")

    def test_composition(self):
        first = wp.ModuleBuildOptions(extra_cuda_headers={"a.h": "a", "shared.h": "same"})
        second = wp.ModuleBuildOptions(extra_cuda_headers={"b.h": "b", "shared.h": "same"})
        combined = first.merged(second)
        self.assertEqual(combined.extra_cuda_headers, {"a.h": "a", "b.h": "b", "shared.h": "same"})
        self.assertEqual(first.extra_cuda_headers, {"a.h": "a", "shared.h": "same"})
        second.extra_cuda_headers["shared.h"] = "different"
        with self.assertRaisesRegex(ValueError, "shared.h"):
            first.merged(second)

    def test_header_identity(self):
        @wp.kernel(module="unique")
        def empty():
            return

        def identity(headers):
            options = wp.ModuleBuildOptions(extra_cuda_headers=headers)
            wp.set_module_options({"extra_build_options": options}, module=empty.module)
            return empty.module.hash_module()

        first = identity({"a.h": "a", "b.h": "b"})
        self.assertEqual(first, identity({"b.h": "b", "a.h": "a"}))
        self.assertNotEqual(first, identity({"a.h": "changed", "b.h": "b"}))
        self.assertNotEqual(first, identity({"renamed.h": "a", "b.h": "b"}))

        options = wp.get_module_options(empty.module)["extra_build_options"]
        options.extra_cuda_headers["bad.h"] = "\0"
        with self.assertRaisesRegex(ValueError, "NUL"):
            empty.module.resolve_options(wp.config)


def test_mixed_headers(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def mixed(out: wp.array[int]):
        out[0] = addon_value(7)

    output = wp.empty(1, dtype=int, device=device)
    # Alternate the same virtual paths and module with different source contents.
    # Reusing PCH state must not retain the earlier header definitions.
    for precompiled in (False, True):
        with mock.patch.object(wp.config, "use_precompiled_headers", precompiled):
            for value in (3, 9):
                wp.set_module_options({"extra_build_options": _header_options(value)}, module=mixed.module)
                wp.launch(mixed, dim=1, outputs=[output], device=device)
                np.testing.assert_array_equal(output.numpy(), [14 + value])


def test_header_scope_and_precedence(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def with_headers(out: wp.array[int]):
        out[0] = addon_value(2)

    @wp.kernel(module="unique", enable_backward=False)
    def without_headers(out: wp.array[int]):
        out[0] = addon_value(2)

    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "addon.h").write_text("int addon_value(int x) { return x + 100; }", encoding="utf-8")
        virtual = wp.ModuleBuildOptions(
            extra_cuda_headers={"addon.h": "int addon_value(int x) { return x + 200; }"},
            extra_cuda_include_dirs=[directory],
            extra_cuda_preamble='#include "addon.h"',
        )
        physical = wp.ModuleBuildOptions(extra_cuda_include_dirs=[directory], extra_cuda_preamble='#include "addon.h"')
        wp.set_module_options({"extra_build_options": virtual}, module=with_headers.module)
        wp.set_module_options({"extra_build_options": physical}, module=without_headers.module)
        output = wp.empty(1, dtype=int, device=device)
        wp.launch(with_headers, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [202])
        wp.launch(without_headers, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [102])


def test_host_call_rejected(test, device):
    @wp.func_native("return host_operation(x);")
    def host_operation(x: int) -> int: ...

    @wp.kernel(module="unique", enable_backward=False)
    def bad_call(out: wp.array[int]):
        out[0] = host_operation(7)

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cuda_headers={"host.h": "__host__ int host_operation(int);"},
                extra_cuda_preamble='#include "host.h"',
            )
        },
        module=bad_call.module,
    )
    output = wp.empty(1, dtype=int, device=device)
    with test.assertRaisesRegex(Exception, "CUDA kernel build failed"):
        wp.launch(bad_call, dim=1, outputs=[output], device=device)


def test_libcudacxx_header(test, device):
    toolkit = next(
        (os.environ[key] for key in ("WARP_CUDA_PATH", "CUDA_HOME", "CUDA_PATH") if os.environ.get(key)), None
    )
    if toolkit is None:
        test.skipTest("Set WARP_CUDA_PATH to test the optional CUDA Toolkit/libcu++ headers")
    include = Path(toolkit) / "include"
    cccl = include / "cccl"
    if not (cccl / "cuda/std/array").is_file():
        test.skipTest("The configured toolkit does not contain libcu++ headers")

    @wp.kernel(module="unique", enable_backward=False)
    def stdlib(out: wp.array[int]):
        out[0] = addon_value(7)

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cuda_include_dirs=[include, cccl],
                extra_cuda_headers={
                    "addon.h": """
#include <cuda/std/array>
#include <cuda/std/type_traits>
__device__ int addon_value(int x) {
    static_assert(cuda::std::is_integral<int>::value, "integral");
    cuda::std::array<int, 2> values = {x, 5};
    return values[0] + values[1];
}
""",
                },
                extra_cuda_preamble='#include "addon.h"',
            )
        },
        module=stdlib.module,
    )
    output = wp.empty(1, dtype=int, device=device)
    wp.launch(stdlib, dim=1, outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [12])


def test_aot_headers(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def exported(out: wp.array[int]):
        out[0] = addon_value(4)

    wp.set_module_options({"extra_build_options": _header_options(3), "cpu_compiler_flags": ""}, module=exported.module)
    with tempfile.TemporaryDirectory() as directory:
        artifacts = wp.compile_aot_module(exported.module, device=device, module_dir=directory)
        test.assertEqual(len(artifacts), 1)
        test.assertTrue(Path(artifacts[0]).is_file())
        wp.load_aot_module(exported.module, device=device, module_dir=directory)
        output = wp.empty(1, dtype=int, device=device)
        wp.launch(exported, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [11])


def test_portable_source_rejected(test, device):
    @wp.kernel(module="unique", enable_backward=False)
    def captured(out: wp.array[int]):
        out[0] = addon_value(7)

    wp.set_module_options({"extra_build_options": _header_options(3)}, module=captured.module)
    output = wp.empty(1, dtype=int, device=device)
    wp.load_module(module=captured.module, device=device)
    with wp.ScopedCapture(device=device, apic=True) as capture:
        wp.launch(captured, dim=1, outputs=[output], device=device)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "capture")
        with test.assertRaisesRegex(RuntimeError, "virtual CUDA headers"):
            wp.capture_save(capture.graph, path, source_fallback=True)
        wp.capture_save(capture.graph, path, source_fallback=False, outputs={"out": output})
    wp.synchronize_device(device)


devices = get_test_devices()
cuda_devices = [device for device in devices if device.is_cuda]
add_function_test(TestExternalHeaders, "test_mixed_headers", test_mixed_headers, devices=devices)
add_function_test(TestExternalHeaders, "test_aot_headers", test_aot_headers, devices=devices)
add_function_test(
    TestExternalHeaders, "test_header_scope_and_precedence", test_header_scope_and_precedence, devices=cuda_devices
)
add_function_test(TestExternalHeaders, "test_host_call_rejected", test_host_call_rejected, devices=cuda_devices)
add_function_test(TestExternalHeaders, "test_libcudacxx_header", test_libcudacxx_header, devices=cuda_devices)
add_function_test(
    TestExternalHeaders, "test_portable_source_rejected", test_portable_source_rejected, devices=cuda_devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
