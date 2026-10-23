# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


def make_addon(name, native_namespace):
    """Create an independent Python addon with native value and function bindings."""
    addon = types.ModuleType(name)

    class Color(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    addon.Color = wp.experimental.build.add_native_type(
        Color, native_name=f"{native_namespace}::Color", fields={"value": wp.int32}, initializer="aggregate"
    )
    addon.scale = wp.experimental.build.add_builtin(
        "scale", {"value": wp.int32}, wp.int32, native_name=f"{native_namespace}::scale", scope=addon
    )
    wp.experimental.build.add_builtin(
        "scale", {"value": wp.float32}, wp.float32, native_name=f"{native_namespace}::scale", scope=addon
    )
    addon.read = wp.experimental.build.add_builtin(
        "read", {"color": addon.Color}, wp.int32, native_name=f"{native_namespace}::read", scope=addon
    )
    return addon


addon_a = make_addon("warp.tests.external_addon_a", "warp_addon_a")
addon_b = make_addon("warp.tests.external_addon_b", "warp_addon_b")
imported_scale = addon_a.scale
missing_addon = types.ModuleType("warp.tests.missing_addon")

_PREAMBLE = """
namespace warp_addon_a {
struct Color { int value; };
CUDA_CALLABLE inline int scale(int value) { return value + 10; }
CUDA_CALLABLE inline float scale(float value) { return value + 30.0f; }
CUDA_CALLABLE inline int read(Color color) { return scale(color.value); }
}
namespace warp_addon_b {
struct Color { int value; };
CUDA_CALLABLE inline int scale(int value) { return value + 20; }
CUDA_CALLABLE inline float scale(float value) { return value + 40.0f; }
CUDA_CALLABLE inline int read(Color color) { return scale(color.value); }
}
"""
_BUILD_OPTIONS = wp.ModuleBuildOptions(extra_cpu_preamble=_PREAMBLE, extra_cuda_preamble=_PREAMBLE)


@wp.func
def apply_operation(operation: wp.Function, value: int):
    """Invoke a scoped external function passed as a callable."""
    return operation(value)


@wp.kernel(module="test_external_namespace_execution", enable_backward=False)
def namespace_kernel(output: wp.array[int]):
    """Exercise scoped operations through module, local, imported, and static aliases."""
    output[0] = addon_a.scale(1)
    output[1] = addon_b.scale(1)
    operation = addon_a.scale
    output[2] = operation(2)
    output[3] = apply_operation(addon_b.scale, 2)
    selected = wp.static(addon_a.scale)
    output[4] = selected(3)
    output[5] = addon_a.read(addon_a.Color(4))
    output[6] = addon_b.read(addon_b.Color(4))
    output[7] = imported_scale(5)
    output[8] = int(addon_a.scale(1.0))
    output[9] = int(addon_b.scale(1.0))


wp.set_module_options({"extra_build_options": _BUILD_OPTIONS}, module=namespace_kernel.module)


def test_namespace_execution(test, device):
    """Verify scoped operations in ordinary execution and live/saved API Capture replay."""
    expected = [11, 21, 12, 22, 13, 14, 24, 15, 31, 41]
    output = wp.empty(len(expected), dtype=int, device=device)
    wp.launch(namespace_kernel, dim=1, outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), expected)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(namespace_kernel, dim=1, outputs=[output], device=device)
    output.fill_(-1)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(output.numpy(), expected)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "scoped_operations")
        wp.capture_save(capture.graph, path, outputs={"output": output})
        loaded = wp.capture_load(path, device=device)
        output.fill_(-1)
        loaded.set_param("output", output)
        wp.capture_launch(loaded)
        loaded.get_param("output", output)
        np.testing.assert_array_equal(output.numpy(), expected)


def test_namespace_capture_hash(test, device):
    """Keep captured scoped functions distinct in compiled kernel identities."""

    def make_kernel(operation):
        """Build identical kernel source around the supplied external operation."""

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: wp.array[int]):
            """Call the captured scoped operation."""
            output[0] = operation(1)

        wp.set_module_options({"extra_build_options": _BUILD_OPTIONS}, module=kernel.module)
        return kernel

    left = make_kernel(addon_a.scale)
    right = make_kernel(addon_b.scale)
    same = make_kernel(addon_a.scale)
    test.assertNotEqual(left.module.hash_module(), right.module.hash_module())
    test.assertEqual(left.module.hash_module(), same.module.hash_module())
    output = wp.empty(1, dtype=int, device=device)
    for kernel, expected in ((left, 11), (right, 21), (same, 11)):
        wp.launch(kernel, dim=1, outputs=[output], device=device)
        test.assertEqual(output.numpy()[0], expected)


def test_reference_lifecycle(test, device):
    """Preserve captures and overloaded callable defaults through unload and relaunch."""
    captured = addon_a.Color(7)
    increment = 3

    @wp.func
    def choose(value: int, operation: wp.Function = addon_a.scale):
        return operation(value)

    @wp.func
    def choose(value: float, operation: wp.Function = addon_b.scale):
        return operation(int(value))

    def make_kernel(dtype):
        @wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": _BUILD_OPTIONS})
        def kernel(value: dtype, output: wp.array[int]):
            local = value
            output[0] = choose(local)
            output[1] = addon_a.read(captured) + increment
            output[2] = captured.value + increment

        return kernel

    output = wp.empty(3, dtype=int, device=device)
    for dtype, expected in ((int, 20), (float, 30)):
        with test.subTest(dtype=dtype):
            kernel = make_kernel(dtype)
            for _ in range(2):
                output.fill_(-1)
                wp.launch(kernel, dim=1, inputs=[dtype(10)], outputs=[output], device=device)
                np.testing.assert_array_equal(output.numpy(), [expected, 20, 10])
                kernel.module.unload()


def test_late_namespace_registration(test, device):
    """Keep unresolved addon closures distinct through registration and warm launches."""

    def make_kernel(addon):
        """Declare a kernel before its addon operations are registered."""

        @wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": _BUILD_OPTIONS})
        def kernel(output: wp.array[int]):
            """Call a late-registered operation through several aliases."""
            output[0] = addon.ops.fetch(1)
            operation = addon.ops.fetch
            output[1] = operation(2)
            output[2] = apply_operation(addon.ops.fetch, 3)
            selected = wp.static(addon.ops.fetch)
            output[3] = selected(4)

        return kernel

    addons = [types.ModuleType(f"late_{index}") for index in range(2)]
    for addon in addons:
        addon.ops = types.ModuleType(f"{addon.__name__}.ops")
    kernels = [make_kernel(addon) for addon in addons]
    test.assertIsNot(kernels[0], kernels[1])
    for index, addon in enumerate(addons):
        # The published attribute need not match either the registered name
        # or its scope; identity follows the actual handle after assignment.
        addon.ops.fetch = wp.experimental.build.add_builtin(
            "scale",
            {"value": int},
            int,
            scope=f"warp.tests.late_registered_{index}",
            native_name=f"warp_addon_{'a' if index == 0 else 'b'}::scale",
        )
    output = wp.empty(4, dtype=int, device=device)
    for _ in range(2):
        for index, kernel in enumerate(kernels):
            wp.launch(kernel, dim=1, outputs=[output], device=device)
            np.testing.assert_array_equal(output.numpy(), np.arange(1, 5) + 10 * (index + 1))


def test_late_python_helper(test, device):
    """Preserve ordinary Warp helpers defined after their consuming unique kernels."""

    def make_kernel(increment, output_type):
        """Declare a kernel before its generic helper is defined."""

        @wp.kernel(module="unique", enable_backward=False)
        def kernel(output: output_type):
            """Call the helper defined after this kernel."""
            output[0] = helper(1)

        @wp.func
        def helper(value: Any):
            """Add the captured increment to the input."""
            return value + increment

        return kernel

    output = wp.empty(1, dtype=int, device=device)
    for output_type in (wp.array[int], wp.array[Any]):
        kernels = [make_kernel(10, output_type), make_kernel(20, output_type)]
        test.assertIsNot(kernels[0], kernels[1])
        for kernel, expected in zip(kernels, (11, 21), strict=True):
            wp.launch(kernel, dim=1, outputs=[output], device=device)
            test.assertEqual(output.numpy()[0], expected)


def test_late_helper_reload(test, device):
    """Reload late-defined helpers before reusing their consuming kernels."""
    with tempfile.TemporaryDirectory(prefix="warp_late_helper_") as directory:
        module_name = Path(directory).name
        source = Path(directory) / f"{module_name}.py"
        source.write_text("import warp as wp\n", encoding="utf-8")
        with mock.patch.object(sys, "path", [directory, *sys.path]):
            addon = importlib.import_module(module_name)
            try:

                @wp.kernel(module="unique", enable_backward=False)
                def kernel(output: wp.array[int]):
                    output[0] = addon.operation(1)
                    operation = addon.operation
                    output[1] = operation(1)

                output = wp.empty(2, dtype=int, device=device)
                # Different source sizes invalidate Python bytecode without timestamp sleeps.
                for increment in (10, 200):
                    source.write_text(
                        f"import warp as wp\n@wp.func\ndef operation(value: int):\n    return value + {increment}\n",
                        encoding="utf-8",
                    )
                    importlib.invalidate_caches()
                    importlib.reload(addon)
                    wp.launch(kernel, dim=1, outputs=[output], device=device)
                    np.testing.assert_array_equal(output.numpy(), [increment + 1, increment + 1])
            finally:
                sys.modules.pop(module_name, None)


def test_late_namespace_cache(test, device):
    """Resolve late registrations before reusing binaries from an earlier process."""
    with tempfile.TemporaryDirectory(prefix="warp-late-registration-") as cache:
        env = dict(os.environ, WARP_CACHE_PATH=cache, CUDA_CACHE_PATH=os.path.join(cache, "cuda"))
        results = []
        for target in ("a", "b", "a", "b"):
            process = subprocess.run(
                [sys.executable, "-m", "warp.tests.aux_test_late_registration", target, device.alias],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            test.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            result = next(
                line.removeprefix("RESULT ") for line in process.stdout.splitlines() if line.startswith("RESULT ")
            )
            results.append(json.loads(result))
        test.assertEqual([result["value"] for result in results], [11, 21, 11, 21])
        test.assertNotEqual(results[0]["identity"], results[1]["identity"])
        test.assertEqual(results[0]["identity"], results[2]["identity"])
        test.assertEqual(results[1]["identity"], results[3]["identity"])


class TestExternalNamespaces(unittest.TestCase):
    def test_scope_registration(self):
        """Keep scoped registrations idempotent without exporting Warp attributes."""
        before = set(vars(wp))
        scope = types.ModuleType("warp.tests.scoped_registration")
        function = wp.experimental.build.add_builtin(
            "scale", {"value": int}, int, scope=scope, native_name="::warp_addon_a::scale"
        )
        duplicate = wp.experimental.build.add_builtin(
            "scale", {"value": wp.int32}, wp.int32, scope=scope.__name__, native_name="::warp_addon_a::scale"
        )
        self.assertIs(function, duplicate)
        self.assertEqual(set(vars(wp)), before)
        self.assertFalse(hasattr(scope, "scale"))
        with self.assertRaisesRegex(RuntimeError, "warp.tests.scoped_registration.scale"):
            wp.experimental.build.add_builtin(
                "scale", {"value": int}, int, scope=scope, native_name="warp_addon_b::scale"
            )

    def test_scope_validation(self):
        """Reject malformed scopes before modifying the function registry."""
        for scope in ("", ".addon", "addon.", "addon..child", "not-an-addon", 7, object()):
            with self.subTest(scope=scope):
                with self.assertRaisesRegex(ValueError, "scope must be a Python module or dotted module name"):
                    wp.experimental.build.add_builtin("scale", scope=scope)

    def test_missing_attribute_does_not_fall_back_to_global_builtin(self):
        """Reject missing addon attributes instead of resolving global Warp builtins."""

        @wp.kernel(module="unique")
        def invalid_kernel(output: wp.array[float]):
            """Attempt to call an absent addon operation with a global builtin name."""
            output[0] = missing_addon.sin(1.0)

        output = wp.empty(1, dtype=float, device="cpu")
        with self.assertRaisesRegex(wp.WarpCodegenAttributeError, "Could not find function"):
            wp.launch(invalid_kernel, dim=1, outputs=[output], device="cpu")


add_function_test(
    TestExternalNamespaces, "test_namespace_execution", test_namespace_execution, devices=get_test_devices()
)
add_function_test(
    TestExternalNamespaces, "test_namespace_capture_hash", test_namespace_capture_hash, devices=get_test_devices()
)


add_function_test(
    TestExternalNamespaces,
    "test_late_namespace_registration",
    test_late_namespace_registration,
    devices=get_test_devices(),
)
add_function_test(
    TestExternalNamespaces, "test_late_python_helper", test_late_python_helper, devices=get_test_devices()
)
add_function_test(
    TestExternalNamespaces, "test_late_namespace_cache", test_late_namespace_cache, devices=get_test_devices()
)


add_function_test(
    TestExternalNamespaces, "test_reference_lifecycle", test_reference_lifecycle, devices=get_test_devices()
)


add_function_test(
    TestExternalNamespaces, "test_late_helper_reload", test_late_helper_reload, devices=get_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
