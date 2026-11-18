# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


class Counter(ctypes.Structure):
    """Represent a native counter with registered read and mutation methods."""

    _fields_ = [("value", ctypes.c_int32)]

    def read(self):
        """Return a distinct host result to distinguish Python and kernel dispatch."""
        return self.value + 1000

    @property
    def read_property(self):
        """Reject host property evaluation while resolving registered kernel methods."""
        raise AssertionError("Kernel method resolution must not evaluate the host property")

    @staticmethod
    def read_static():
        """Return a distinct host result without a receiver."""
        return -1000


class Container(ctypes.Structure):
    """Expose a native counter nested inside another native value."""

    _fields_ = [("counter", Counter)]


wp.experimental.build.add_native_type(
    Counter, native_name="warp_methods::Counter", fields={"value": wp.int32}, initializer="aggregate"
)
wp.experimental.build.add_native_type(
    Container, native_name="warp_methods::Container", fields={"counter": Counter}, initializer="aggregate"
)
read_counter = wp.experimental.build.add_method(Counter, "read", value_type=int, native_name="warp_methods::read")
wp.experimental.build.add_method(Counter, "read_property", value_type=int, native_name="warp_methods::read")
wp.experimental.build.add_method(Counter, "read_static", value_type=int, native_name="warp_methods::read")
add_counter = wp.experimental.build.add_method(
    Counter, "add", {"amount": int}, native_name="warp_methods::add", mutates_self=True
)
wp.experimental.build.add_method(
    Counter, "add", {"amount": float}, native_name="warp_methods::add_float", mutates_self=True
)
make_counter = wp.experimental.build.add_builtin(
    "make", {"value": int}, Counter, native_name="warp_methods::make", scope=__name__
)

_CONSTANT = Counter(19)
_PREAMBLE = """
namespace warp_methods {
struct Counter { int value; };
struct Container { Counter counter; };
CUDA_CALLABLE inline int read(Counter self) { return self.value; }
CUDA_CALLABLE inline int read_other(Counter self) { return self.value + 100; }
CUDA_CALLABLE inline void add(Counter& self, int amount) { self.value += amount; }
CUDA_CALLABLE inline void add_float(Counter& self, float amount) { self.value += int(amount); }
CUDA_CALLABLE inline Counter make(int value) { return Counter{value}; }
}
"""
_OPTIONS = wp.ModuleBuildOptions(extra_cpu_preamble=_PREAMBLE, extra_cuda_preamble=_PREAMBLE)


@wp.kernel(module="test_external_methods", enable_backward=False)
def method_kernel(counters: wp.array[Counter], containers: wp.array[Container], output: wp.array[int]):
    """Exercise native methods on array elements, locals, fields, returns, and captures."""
    counters[0].add(amount=2)
    counters[0].add(3.0)
    local = counters[0]
    local.add(7)
    containers[0].counter.add(4)
    output[0] = counters[0].read()
    output[1] = local.read()
    output[2] = containers[0].counter.read()
    output[3] = make_counter(11).read()
    output[4] = _CONSTANT.read()
    output[5] = read_counter(local)


wp.set_module_options({"extra_build_options": _OPTIONS}, module=method_kernel.module)


def test_equivalent_adapter_methods(test, device):
    """Equivalent addon wrappers share native method contracts and reference writes."""

    class OtherCounter(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    wp.experimental.build.add_native_type(
        OtherCounter, native_name="warp_methods::Counter", fields="auto", initializer="aggregate"
    )
    test.assertIs(
        wp.experimental.build.add_method(OtherCounter, "read", value_type=int, native_name="warp_methods::read"),
        read_counter,
    )
    test.assertIs(
        wp.experimental.build.add_method(
            OtherCounter, "add", {"amount": int}, native_name="warp_methods::add", mutates_self=True
        ),
        add_counter,
    )

    make_other = wp.experimental.build.add_builtin(
        "make", {"value": int}, OtherCounter, native_name="warp_methods::make", scope=__name__
    )
    test.assertIs(make_other, make_counter)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(counters: wp.array[OtherCounter], output: wp.array[int]):
        counters[0].add(3)
        local = OtherCounter(make_counter(11))
        local.add(5)
        output[0] = counters[0].read()
        output[1] = local.read()
        output[2] = read_counter(local)
        output[3] = make_other(17).read_equivalent()

    # Publish a complete identity before adding a method through an equivalent
    # adapter. The canonical factory's result and existing consumers must see it.
    wp.set_module_options({"extra_build_options": _OPTIONS}, module=sample.module)
    sample.module.get_module_hash()
    wp.experimental.build.add_method(OtherCounter, "read_equivalent", value_type=int, native_name="warp_methods::read")
    counters = wp.array([Counter(2)], dtype=Counter, device=device)
    output = wp.empty(4, dtype=int, device=device)
    wp.launch(sample, dim=1, inputs=[counters], outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [5, 16, 16, 17])


def test_method_execution(test, device):
    """Verify receiver mutation, value copies, overloads, and free-function aliases."""
    counters = wp.array([Counter(1)], dtype=Counter, device=device)
    containers = wp.array([Container(Counter(5))], dtype=Container, device=device)
    output = wp.empty(6, dtype=int, device=device)
    wp.launch(method_kernel, dim=1, inputs=[counters, containers], outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [6, 13, 9, 11, 19, 13])
    np.testing.assert_array_equal(counters.numpy()["value"], [6])
    np.testing.assert_array_equal(containers.numpy()["counter"]["value"], [9])


def test_host_method_precedence(test, device):
    """Prefer registered methods on captured and runtime receivers over host methods."""
    captured = Counter(23)
    runtime = Counter(29)
    test.assertEqual(_CONSTANT.read(), 1019)
    test.assertEqual(captured.read(), 1023)
    test.assertEqual(runtime.read(), 1029)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(value: Counter, output: wp.array[int]):
        """Compare global, closure, argument, returned value, and function-handle dispatch."""
        output[0] = _CONSTANT.read()
        output[1] = captured.read()
        output[2] = value.read()
        output[3] = read_counter(_CONSTANT)
        output[4] = read_counter(captured)
        output[5] = read_counter(value)
        output[6] = make_counter(31).read()

    wp.set_module_options({"extra_build_options": _OPTIONS}, module=kernel.module)
    output = wp.empty(7, dtype=int, device=device)
    wp.launch(kernel, dim=1, inputs=[runtime], outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [19, 23, 29, 19, 23, 29, 31])


def test_host_attribute_precedence(test, device):
    """Bypass host properties and static methods when binding native value methods."""
    captured = Counter(23)
    test.assertEqual(_CONSTANT.read_static(), -1000)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(value: Counter, output: wp.array[int]):
        """Invoke registered methods without evaluating same-named host attributes."""
        output[0] = _CONSTANT.read_property()
        output[1] = _CONSTANT.read_static()
        output[2] = captured.read_property()
        output[3] = captured.read_static()
        output[4] = value.read_property()
        output[5] = value.read_static()

    wp.set_module_options({"extra_build_options": _OPTIONS}, module=kernel.module)
    output = wp.empty(6, dtype=int, device=device)
    wp.launch(kernel, dim=1, inputs=[Counter(29)], outputs=[output], device=device)
    np.testing.assert_array_equal(output.numpy(), [19, 19, 23, 23, 29, 29])


class TestExternalMethods(unittest.TestCase):
    """Verify native method registration, receiver constraints, and cache identity."""

    @staticmethod
    def build(kernel):
        """Build a kernel with the native counter definitions."""
        wp.set_module_options({"extra_build_options": _OPTIONS}, module=kernel.module)
        return wp.load_module(module=kernel.module, device="cpu")

    def test_registration_contract(self):
        """Allow identical registrations and reject conflicting method contracts."""
        duplicate = wp.experimental.build.add_method(Counter, "read", value_type=int, native_name="warp_methods::read")
        self.assertIs(duplicate, read_counter)
        self.assertEqual(len(duplicate.overloads), 1)
        for kwargs in (
            {"native_name": "warp_methods::read_other"},
            {"native_name": "warp_methods::read", "mutates_self": True},
        ):
            with self.assertRaisesRegex(RuntimeError, "conflicting external builtin"):
                wp.experimental.build.add_method(Counter, "read", value_type=int, **kwargs)
        self.assertIs(Counter._wp_native_type_.methods["read"], read_counter)

    def test_registration_validation(self):
        """Reject invalid owners, field collisions, receiver names, and mutability flags."""
        with self.assertRaisesRegex(TypeError, "registered native value"):
            wp.experimental.build.add_method(ctypes.Structure, "read", native_name="external::read")
        with self.assertRaisesRegex(ValueError, "shadow a ctypes field"):
            wp.experimental.build.add_method(Counter, "value", native_name="external::read")
        with self.assertRaisesRegex(ValueError, "reserved receiver"):
            wp.experimental.build.add_method(Counter, "write", {"self": int}, native_name="external::write")
        with self.assertRaisesRegex(TypeError, "mutates_self must be a bool"):
            wp.experimental.build.add_method(Counter, "write", native_name="external::write", mutates_self="yes")

    def test_mutating_temporary_is_rejected(self):
        """Reject mutation of a temporary native receiver."""

        @wp.kernel(module="unique", enable_backward=False)
        def invalid():
            """Attempt to mutate a temporary returned by an external function."""
            make_counter(1).add(2)

        with self.assertRaisesRegex(wp.WarpCodegenError, "requires an addressable expression"):
            self.build(invalid)

    def test_mutating_capture_is_rejected(self):
        """Keep captured native values immutable through method calls."""

        @wp.kernel(module="unique", enable_backward=False)
        def invalid():
            """Attempt to mutate a captured native constant."""
            _CONSTANT.add(2)

        with self.assertRaisesRegex(wp.WarpCodegenError, "mutable reference to constant"):
            self.build(invalid)

    def test_static_method_call_is_rejected(self):
        """Require a native value receiver when invoking a registered method."""

        @wp.kernel(module="unique", enable_backward=False)
        def invalid():
            """Attempt to invoke an instance method on the native type."""
            Counter.read()

        with self.assertRaisesRegex(wp.WarpCodegenAttributeError, "has no static method"):
            self.build(invalid)

    def test_bound_method_value_is_rejected(self):
        """Reject storing a bound native method as a callable value."""

        @wp.kernel(module="unique", enable_backward=False)
        def invalid(value: Counter):
            """Attempt to store and invoke a bound native method."""
            operation = value.read
            operation()

        with self.assertRaisesRegex(wp.WarpCodegenError, "Bound native methods cannot be stored"):
            self.build(invalid)

    def test_static_method_cache_invalidation(self):
        """Recompile changed methods and deferred callee values on each device's first launch."""
        with tempfile.TemporaryDirectory(prefix="warp-external-methods-") as directory:
            for device in get_test_devices():
                env = os.environ | {"WARP_CACHE_PATH": os.path.join(directory, device.alias.replace(":", "_"))}
                records = []
                cases = (("read", 19), ("read_other", 19), ("read_other", 29), ("read_other", 29))
                for implementation, value in cases:
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "warp.tests.aux_test_external_method_cache",
                            implementation,
                            str(value),
                            str(device),
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                    result = next(
                        line.removeprefix("RESULTS:")
                        for line in process.stdout.splitlines()
                        if line.startswith("RESULTS:")
                    )
                    record = json.loads(result)
                    records.append(record)
                    expected = value + (100 if implementation == "read_other" else 0)
                    for name, details in record.items():
                        with self.subTest(device=device, implementation=implementation, value=value, kernel=name):
                            values = [expected, value] if name == "deferred_callee" else [expected]
                            self.assertEqual(details["values"], values)
                for (previous_case, current_case), (previous, current) in zip(
                    itertools.pairwise(cases), itertools.pairwise(records), strict=True
                ):
                    self.assertEqual(previous.keys(), current.keys())
                    for name in previous:
                        with self.subTest(device=device, kernel=name):
                            if previous_case == current_case or (
                                name == "equivalent_argument" and previous_case[0] == current_case[0]
                            ):
                                self.assertEqual(previous[name]["hash"], current[name]["hash"])
                            else:
                                self.assertNotEqual(previous[name]["hash"], current[name]["hash"])

    def test_registration_order_cache_identity(self):
        """Refresh cached variants after registration and preserve idempotent warm launches."""
        with tempfile.TemporaryDirectory(prefix="warp-registration-") as directory:
            for device in get_test_devices():
                env = os.environ | {"WARP_CACHE_PATH": os.path.join(directory, device.alias.replace(":", "_"))}
                records = []
                for implementation, order in (
                    ("read", "late"),
                    ("read_alt", "late"),
                    ("read_alt", "late"),
                    ("read_alt", "early"),
                ):
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "warp.tests.aux_test_external_registration",
                            implementation,
                            str(device),
                            order,
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                    record = json.loads(
                        next(line[8:] for line in process.stdout.splitlines() if line.startswith("RESULTS:"))
                    )
                    records.append(record)
                    offset = 100 if implementation == "read_alt" else 0
                    expected = {
                        "direct": [19 + offset],
                        "alias": [21 + offset],
                        "shared": [19 + offset, 2 + offset],
                        "core_builtin": [12 + offset, 13 + offset],
                        "first_builtin": [12 + offset, 13 + offset],
                        "first_native_type": [19 + offset],
                        "captured_native_type": [19 + offset],
                    }
                    for name, details in record.items():
                        with self.subTest(device=device, implementation=implementation, order=order, kernel=name):
                            for values in details["values"]:
                                self.assertEqual(values, expected[name])
                            deferred = order == "late" and name in (
                                "first_builtin",
                                "first_native_type",
                                "captured_native_type",
                            )
                            if deferred:
                                self.assertIsNone(details["before"])
                            else:
                                for before, after in zip(details["before"], details["hashes"], strict=True):
                                    if order == "late":
                                        self.assertNotEqual(before, after)
                                    else:
                                        self.assertEqual(before, after)
                for name in records[0]:
                    self.assertNotEqual(records[0][name]["hashes"], records[1][name]["hashes"])
                    self.assertEqual(records[1][name]["hashes"], records[2][name]["hashes"])
                    self.assertEqual(records[2][name]["hashes"], records[3][name]["hashes"])


add_function_test(TestExternalMethods, "test_method_execution", test_method_execution, devices=get_test_devices())
add_function_test(
    TestExternalMethods, "test_equivalent_adapter_methods", test_equivalent_adapter_methods, devices=get_test_devices()
)


add_function_test(
    TestExternalMethods, "test_host_method_precedence", test_host_method_precedence, devices=get_test_devices()
)
add_function_test(
    TestExternalMethods, "test_host_attribute_precedence", test_host_attribute_precedence, devices=get_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
