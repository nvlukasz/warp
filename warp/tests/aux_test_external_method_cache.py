# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute native methods selected by static expressions with a shared disk cache."""

import ctypes
import json
import sys
from typing import Any

import warp as wp
import warp.experimental.build


class Counter(ctypes.Structure):
    """Represent a receiver whose wrapper changes between processes."""

    _fields_ = [("value", ctypes.c_int32)]


class Container(ctypes.Structure):
    """Expose a nested native receiver to the method-contract traversal."""

    _fields_ = [("counter", Counter)]


wp.experimental.build.add_native_type(
    Counter, native_name="warp_static_methods::Counter", fields={"value": wp.int32}, initializer="aggregate"
)
wp.experimental.build.add_native_type(
    Container, native_name="warp_static_methods::Container", fields={"counter": Counter}, initializer="aggregate"
)


class EquivalentCounter(ctypes.Structure):
    """Represent the same native receiver through an independent addon."""

    _fields_ = [("value", ctypes.c_int32)]


class EquivalentContainer(ctypes.Structure):
    """Expose the equivalent receiver while sharing the canonical outer schema."""

    _fields_ = [("counter", EquivalentCounter)]


wp.experimental.build.add_native_type(
    EquivalentCounter, native_name="warp_static_methods::Counter", fields="auto", initializer="aggregate"
)
wp.experimental.build.add_native_type(
    EquivalentContainer, native_name="warp_static_methods::Container", fields="auto", initializer="aggregate"
)
wp.experimental.build.add_method(
    EquivalentCounter, "read", value_type=int, native_name=f"warp_static_methods::{sys.argv[1]}"
)
make_counter = wp.experimental.build.add_builtin(
    "make", {"value": int}, Counter, native_name="warp_static_methods::make", scope=__name__
)


_VALUE = int(sys.argv[2])
_CAPTURE = [Counter(_VALUE)]
_NESTED_CAPTURE = [EquivalentContainer(EquivalentCounter(_VALUE))]
_SCALARS = [_VALUE]
_FACTORIES = [make_counter]
_PREAMBLE = """
namespace warp_static_methods {
struct Counter { int value; };
struct Container { Counter counter; };
CUDA_CALLABLE inline int read(Counter self) { return self.value; }
CUDA_CALLABLE inline int read_other(Counter self) { return self.value + 100; }
CUDA_CALLABLE inline Counter make(int value) { return Counter{value}; }
}
"""


@wp.kernel(module="unique", enable_backward=False)
def resolved_receiver(output: wp.array[int]):
    """Read a receiver resolved at kernel declaration time."""
    value = wp.static(_CAPTURE[0])
    output[0] = value.read()


@wp.kernel(module="unique", enable_backward=False)
def resolved_native_field(output: wp.array[int]):
    """Read a receiver nested inside a statically captured native value."""
    value = wp.static(_NESTED_CAPTURE[0])
    output[0] = value.counter.read()


@wp.kernel(module="unique", enable_backward=False)
def equivalent_argument(value: EquivalentContainer, output: wp.array[int]):
    """Hash nested method dispatch independently of the adapter's Python class."""
    output[0] = value.counter.read()


@wp.kernel(module="unique", enable_backward=False)
def resolved_factory(output: wp.array[int]):
    """Read a receiver returned by a statically selected external function."""
    value = wp.static(_FACTORIES[0])(_VALUE)
    output[0] = value.read()


@wp.kernel(module="unique", enable_backward=False)
def deferred_receiver(output: wp.array[int]):
    """Read a receiver selected during static loop unrolling."""
    for i in range(1):
        value = wp.static(_CAPTURE[i])
        output[0] = value.read()


@wp.kernel(module="unique", enable_backward=False)
def deferred_factory(output: wp.array[int]):
    """Read a receiver returned by a function selected during static loop unrolling."""
    for i in range(1):
        value = wp.static(_FACTORIES[i])(_VALUE)
        output[0] = value.read()


@wp.func
def deferred_callee_value(selector: Any):
    """Return a native receiver resolved only in a generated generic specialization."""
    for i in range(1):
        value = wp.static(_CAPTURE[i])
    return value


@wp.func
def read_generic(value: Any):
    """Resolve a method whose native receiver type comes from its caller."""
    return value.read()


@wp.func
def deferred_callee_scalar():
    """Return an ordinary scalar resolved while building a called function."""
    for i in range(1):
        value = wp.static(_SCALARS[i])
    return value


@wp.kernel(module="unique", enable_backward=False)
def deferred_callee(output: wp.array[int]):
    """Read deferred native and scalar values across Warp function boundaries."""
    output[0] = read_generic(deferred_callee_value(0))
    output[1] = deferred_callee_scalar()


def main():
    """Report numerical results and module identities for each static receiver path."""
    options = wp.ModuleBuildOptions(extra_cpu_preamble=_PREAMBLE, extra_cuda_preamble=_PREAMBLE)
    results = {}
    for kernel in (
        deferred_callee,
        resolved_receiver,
        resolved_native_field,
        equivalent_argument,
        resolved_factory,
        deferred_receiver,
        deferred_factory,
    ):
        wp.set_module_options({"extra_build_options": options}, module=kernel.module)
        device = wp.get_device(sys.argv[3])
        output = wp.empty(2 if kernel is deferred_callee else 1, dtype=int, device=device)
        inputs = [_NESTED_CAPTURE[0]] if kernel is equivalent_argument else []
        wp.launch(kernel, dim=1, inputs=inputs, outputs=[output], device=device)
        block_dim = 1 if device.is_cpu else kernel.module.options["block_dim"]
        results[kernel.key] = {
            "hash": kernel.module.get_module_hash(block_dim).hex(),
            "values": output.numpy().tolist(),
        }
    print("RESULTS:" + json.dumps(results))


if __name__ == "__main__":
    main()
