# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise registration ordering against cached native compilation variants."""

import ctypes
import json
import sys
from typing import Any
from unittest.mock import patch

import warp as wp
import warp.experimental.build

wp.init()
_DEVICE = wp.get_device(sys.argv[2])
_IMPLEMENTATION = sys.argv[1]
_ORDER = sys.argv[3]
_BLOCK_DIM = 1 if _DEVICE.is_cpu else 256


class Counter(ctypes.Structure):
    """Represent a receiver with methods registered after kernel decoration."""

    _fields_ = [("value", ctypes.c_int32)]


class LateValue(ctypes.Structure):
    """Represent a native class first registered after its constructor is referenced."""

    _fields_ = [("value", ctypes.c_int32)]


class CapturedValue(ctypes.Structure):
    """Hold a native instance captured before its class is registered."""

    _fields_ = [("value", ctypes.c_int32)]


_CAPTURED = CapturedValue(19)


wp.experimental.build.add_native_type(
    Counter, native_name="registration::Counter", fields={"value": int}, initializer="aggregate"
)
read_amount = wp.experimental.build.add_method(
    Counter, "read_amount", {"amount": int}, int, native_name="registration::read_amount"
)
scoped = wp.experimental.build.add_builtin(
    "read", {"amount": int}, int, native_name="registration::scalar", scope=__name__
)
make_counter = wp.experimental.build.add_builtin(
    "make", {"value": int}, Counter, native_name="registration::make", scope=__name__
)
_PREAMBLE = """
namespace registration {
struct Counter { int value; };
struct CapturedValue { int value; };
CUDA_CALLABLE inline int captured_read(CapturedValue c) { return c.value; }
CUDA_CALLABLE inline int captured_read_alt(CapturedValue c) { return c.value + 100; }
struct LateValue { int value; };
struct LateValueAlt {
    int value;
    CUDA_CALLABLE LateValueAlt() = default;
    CUDA_CALLABLE LateValueAlt(int x) : value(x + 100) {}
};
CUDA_CALLABLE inline int read(Counter c) { return c.value; }
CUDA_CALLABLE inline int read_alt(Counter c) { return c.value + 100; }
CUDA_CALLABLE inline int read_amount(Counter c, int amount) { return c.value + amount; }
CUDA_CALLABLE inline int read_float(Counter c, float amount) { return c.value + int(amount); }
CUDA_CALLABLE inline int read_float_alt(Counter c, float amount) { return c.value + int(amount) + 100; }
CUDA_CALLABLE inline int scalar(int amount) { return amount; }
CUDA_CALLABLE inline int scalar_float(float amount) { return int(amount); }
CUDA_CALLABLE inline int scalar_float_alt(float amount) { return int(amount) + 100; }
CUDA_CALLABLE inline Counter make(int value) { return Counter{value}; }
CUDA_CALLABLE inline int sine(int value) { return value + 10; }
CUDA_CALLABLE inline int sine_alt(int value) { return value + 110; }
}
"""
_OPTIONS = {
    "extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=_PREAMBLE, extra_cuda_preamble=_PREAMBLE),
    "block_dim": _BLOCK_DIM,
}


def register():
    """Publish a first method and overloads through both public registration APIs."""
    suffix = "_alt" if _IMPLEMENTATION == "read_alt" else ""
    wp.experimental.build.add_native_type(CapturedValue, native_name="registration::CapturedValue", initializer="bytes")
    wp.experimental.build.add_method(
        CapturedValue, "read", value_type=int, native_name=f"registration::captured_read{suffix}"
    )
    native_type = "LateValueAlt" if suffix else "LateValue"
    wp.experimental.build.add_native_type(
        LateValue, native_name=f"registration::{native_type}", fields={"value": int}, initializer="aggregate"
    )
    wp.experimental.build.add_method(Counter, "read", value_type=int, native_name=f"registration::{_IMPLEMENTATION}")
    wp.experimental.build.add_method(
        Counter, "read_amount", {"amount": float}, int, native_name=f"registration::read_float{suffix}"
    )
    wp.experimental.build.add_builtin(
        "read", {"amount": float}, int, native_name=f"registration::scalar_float{suffix}", scope=__name__
    )
    wp.experimental.build.add_builtin("sin", {"value": int}, int, native_name=f"registration::sine{suffix}")
    wp.experimental.build.add_builtin(
        "_registration_first", {"value": int}, int, native_name=f"registration::sine{suffix}"
    )


if _ORDER == "early":
    register()


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def direct(value: Counter, output: wp.array[int]):
    """Call the first method on a native kernel argument."""
    output[0] = value.read()


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def alias(value: Counter, output: wp.array[int]):
    """Resolve a new overload through an existing canonical function handle."""
    output[0] = read_amount(value, 2.0)


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def core_builtin(output: wp.array[int]):
    """Resolve the first external overload added to a core builtin handle."""
    sine = wp.sin
    output[0] = sine(2)
    output[1] = wp.sin(3)


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def first_builtin(output: wp.array[int]):
    """Resolve the first publication of a Warp global builtin after decoration."""
    output[0] = wp._registration_first(2)
    output[1] = wp._registration_first(3)


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def first_native_type(output: wp.array[int]):
    """Construct a native class whose schema is first registered after decoration."""
    value = LateValue(19)
    output[0] = value.value


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def captured_native_type(output: wp.array[int]):
    """Read a captured ctypes instance whose native class is registered later."""
    output[0] = _CAPTURED.read()


@wp.func
def read_generic(value: Any):
    """Dispatch a native method in a generated generic helper."""
    return value.read()


@wp.func
def read_returned():
    """Reach a native receiver only through an external return signature."""
    return read_generic(make_counter(19))


@wp.kernel(module="registration_shared", enable_backward=False)
def shared(output: wp.array[int]):
    """Call nested helpers and an independently scoped external overload."""
    output[0] = read_returned()
    output[1] = scoped(2.0)


wp.set_module_options(_OPTIONS, module=shared.module)
_KERNELS = (direct, alias, shared, core_builtin, first_builtin, first_native_type, captured_native_type)
_VARIANTS = (_BLOCK_DIM, 64)
_DEFERRED = (first_builtin, first_native_type, captured_native_type) if _ORDER == "late" else ()
_BEFORE = {}
for kernel in _KERNELS:
    if kernel in _DEFERRED:
        # A missing first registration is not a compilation identity. The
        # declaration must remain separate and must not publish cache variants.
        assert not kernel.module.hashers
        _BEFORE[kernel.key] = None
    else:
        # Existing handles/types can already be hashed. Registering a new
        # method or overload must invalidate every cached block-size variant.
        _BEFORE[kernel.key] = [kernel.module.get_module_hash(block).hex() for block in _VARIANTS]


@wp.kernel(module="unique", enable_backward=False)
def unrelated(output: wp.array[int]):
    """Keep an unrelated loaded module available throughout registration."""
    output[0] = 42


_UNRELATED_OUTPUT = wp.empty(1, dtype=int, device=_DEVICE)
wp.launch(unrelated, dim=1, outputs=[_UNRELATED_OUTPUT], device=_DEVICE)
assert _UNRELATED_OUTPUT.numpy().tolist() == [42]
_UNRELATED_HASHERS = unrelated.module.hashers.copy()
_UNRELATED_EXECS = unrelated.module.execs.copy()

if _ORDER == "late":
    register()

assert unrelated.module.hashers == _UNRELATED_HASHERS
assert unrelated.module.execs == _UNRELATED_EXECS

# Resolve both invalidated variants before launching either one.
for kernel in _KERNELS:
    for block in _VARIANTS:
        kernel.module.get_module_hash(block)


def main():
    """Report numerical results, variant identities, and cache-preservation checks."""
    results = {}
    outputs = {}
    for kernel in _KERNELS:
        output = wp.empty(2 if kernel in (shared, core_builtin, first_builtin) else 1, dtype=int, device=_DEVICE)
        outputs[kernel] = output
        variants = (_BLOCK_DIM,) if _DEVICE.is_cpu else (_BLOCK_DIM, 64, _BLOCK_DIM)
        values = []
        for block in variants:
            wp.launch(
                kernel,
                dim=1,
                inputs=[Counter(19)] if kernel in (direct, alias) else [],
                outputs=[output],
                device=_DEVICE,
                block_dim=block,
            )
            values.append(output.numpy().tolist())
        hashes = [kernel.module.get_module_hash(block).hex() for block in _VARIANTS]
        results[kernel.key] = {"hashes": hashes, "before": _BEFORE[kernel.key], "values": values}

    hashers = {kernel: kernel.module.hashers.copy() for kernel in _KERNELS}
    executables = {kernel: kernel.module.execs.copy() for kernel in _KERNELS}
    register()
    wp.experimental.build.add_native_type(
        Counter, native_name="registration::Counter", fields={"value": int}, initializer="aggregate"
    )
    wp.experimental.build.add_builtin(
        "unrelated", {"amount": int}, int, native_name="registration::scalar", scope=__name__
    )
    for registration, args, kwargs in (
        (
            wp.experimental.build.add_method,
            (Counter, "read"),
            {"value_type": int, "native_name": "registration::conflicting"},
        ),
        (
            wp.experimental.build.add_builtin,
            ("sin", {"value": int}, int),
            {"native_name": "registration::conflicting"},
        ),
        (wp.experimental.build.add_native_type, (Counter,), {"native_name": "registration::Conflicting"}),
    ):
        try:
            registration(*args, **kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Conflicting registration succeeded")
    for kernel in _KERNELS:
        assert kernel.module.hashers == hashers[kernel]
        assert kernel.module.execs == executables[kernel]

    with (
        patch.object(
            wp._src.context.Module, "_compute_module_hasher", side_effect=AssertionError("Warm launch rehashed")
        ),
        patch.object(wp._src.context.ModuleBuilder, "build_kernel", side_effect=AssertionError("Warm launch rebuilt")),
    ):
        for _ in range(3):
            for kernel in _KERNELS:
                wp.launch(
                    kernel,
                    dim=1,
                    inputs=[Counter(19)] if kernel in (direct, alias) else [],
                    outputs=[outputs[kernel]],
                    device=_DEVICE,
                    block_dim=_BLOCK_DIM,
                )
        for output in outputs.values():
            output.numpy()
    print("RESULTS:" + json.dumps(results))


if __name__ == "__main__":
    main()
