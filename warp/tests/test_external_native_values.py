# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Literal

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


class Descriptor(ctypes.Structure):
    """Match an opaque descriptor whose pointer remains owned by the caller."""

    _fields_ = [("data", ctypes.c_void_p), ("bias", ctypes.c_int32)]


wp.experimental.build.add_native_type(Descriptor, native_name="native_snapshot::Descriptor", initializer="bytes")
snapshot_read = wp.experimental.build.add_builtin(
    "snapshot_read", {"descriptor": Descriptor}, wp.int32, native_name="native_snapshot::read"
)

PREAMBLE = """
namespace native_snapshot {
struct Descriptor { const int* data; int bias; };
CUDA_CALLABLE inline int read(Descriptor value) { return value.data[0] + value.bias; }
}
"""


def make_snapshot_kernel(captured):
    """Build a kernel that copies and reads one captured native descriptor."""

    @wp.kernel(module="unique", enable_backward=False)
    def read(out: wp.array[wp.int32]):
        """Read a local copy without modifying the captured descriptor."""
        local = Descriptor(captured)
        out[0] = snapshot_read(local)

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
        """Force native ABI checks by passing a descriptor to an external function."""
        out[0] = snapshot_read(value)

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


class FieldDescriptor(ctypes.Structure):
    """Transport a pointer and scalar configuration, not a C++ object."""

    _fields_ = [("data", ctypes.c_void_p), ("bias", ctypes.c_float)]


wp.experimental.build.add_native_type(
    FieldDescriptor,
    native_name="external_framework::FieldDescriptor",
    fields={"bias": wp.float32},
    initializer="bytes",
)
read_field = wp.experimental.build.add_builtin(
    "read_field",
    {"descriptor": FieldDescriptor, "index": wp.int32},
    wp.float32,
    native_name="external_framework::read_field",
)

FIELD_FACTORY_PREAMBLE = """
namespace external_framework {
struct FieldDescriptor { const float* data; float bias; };
class Field {
    const float* data_;
    float bias_;
public:
    CUDA_CALLABLE explicit Field(FieldDescriptor d) : data_(d.data), bias_(d.bias) {}
    CUDA_CALLABLE ~Field() {}  // Intentionally nontrivial: this type stays in C++.
    CUDA_CALLABLE float read(int i) const { return data_[i] + bias_; }
};
CUDA_CALLABLE inline Field make_field(FieldDescriptor d) { return Field(d); }
CUDA_CALLABLE inline float read_field(FieldDescriptor d, int i) {
    auto field = make_field(d);
    return field.read(i);
}
}
"""


def test_native_descriptor_factory(test, device):
    """Reconstruct a nontrivial native object without bypassing transport ABI checks."""
    data = wp.array([2.0, 5.0], dtype=wp.float32, device=device)
    descriptor = FieldDescriptor(data.ptr, 1.0)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(out: wp.array[wp.float32]):
        i = wp.tid()
        local = FieldDescriptor(descriptor)
        local.bias += 2.0
        out[2 * i] = read_field(local, i)
        out[2 * i + 1] = read_field(descriptor, i)

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=FIELD_FACTORY_PREAMBLE, extra_cuda_preamble=FIELD_FACTORY_PREAMBLE
            )
        },
        module=sample.module,
    )
    output = wp.empty(4, dtype=wp.float32, device=device)
    wp.launch(sample, dim=2, outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [5.0, 3.0, 8.0, 6.0])
    test.assertEqual(descriptor.bias, 1.0)
    # The snapshot retains the address; data changes remain visible through it.
    data.fill_(9.0)
    wp.launch(sample, dim=2, outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [12.0, 10.0, 12.0, 10.0])


class PlainValue(ctypes.Structure):
    """Represent a native value without process-local resources."""

    _fields_ = [("value", ctypes.c_int32)]


wp.experimental.build.add_native_type(PlainValue, native_name="native_snapshot::PlainValue", initializer="bytes")
snapshot_plain_read = wp.experimental.build.add_builtin(
    "snapshot_plain_read", {"value": PlainValue}, wp.int32, native_name="native_snapshot::plain_read"
)


class SnapshotContainer(ctypes.Structure):
    """Expose a nested descriptor for recursive snapshot detection."""

    _fields_ = [("descriptor", Descriptor)]


wp.experimental.build.add_native_type(
    SnapshotContainer,
    native_name="native_snapshot::SnapshotContainer",
    fields={"descriptor": Descriptor},
    initializer="aggregate",
)


def make_indirect_snapshot_kernel(captured, nested):
    """Capture a descriptor through a callee or an exposed native aggregate."""
    if nested:
        container = SnapshotContainer()
        container.descriptor = captured

        @wp.func
        def consume(value: SnapshotContainer):
            """Read the descriptor embedded in the native aggregate."""
            return snapshot_read(value.descriptor)

        @wp.kernel(module="unique", enable_backward=False)
        def read(out: wp.array[wp.int32]):
            """Pass a nested captured descriptor through a Warp function."""
            out[0] = consume(container)

    else:

        @wp.func
        def consume():
            """Read a descriptor captured only by the called function."""
            return snapshot_read(captured)

        @wp.kernel(module="unique", enable_backward=False)
        def read(out: wp.array[wp.int32]):
            """Reach a captured descriptor indirectly through a Warp function."""
            out[0] = consume()

    preamble = PREAMBLE + "\nnamespace native_snapshot { struct SnapshotContainer { Descriptor descriptor; }; }\n"
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)},
        module=read.module,
    )
    return read


def test_snapshot_graph_export_rejected(test, device):
    """Reject snapshot export while preserving live graph replay and AOT compilation."""
    data = wp.array([2], dtype=wp.int32, device=device)
    captured = Descriptor(data.ptr, 5)
    output = wp.zeros(1, dtype=wp.int32, device=device)
    for kind in ("direct", "callee", "nested"):
        with test.subTest(kind=kind):
            kernel = (
                make_snapshot_kernel(captured)
                if kind == "direct"
                else make_indirect_snapshot_kernel(captured, kind == "nested")
            )
            wp.load_module(module=kernel.module, device=device)
            with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
                wp.launch(kernel, dim=1, outputs=[output], device=device)
            # Live replay remains valid while the addon retains the allocation.
            wp.capture_launch(capture.graph)
            test.assertEqual(int(output.numpy()[0]), 7)
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / "snapshot")
                for source_fallback in (False, True):
                    with test.assertRaisesRegex(RuntimeError, "captured native byte snapshots"):
                        wp.capture_save(capture.graph, path, outputs={"out": output}, source_fallback=source_fallback)
                    test.assertFalse(Path(path + ".wrp").exists())
                    test.assertFalse(Path(path + "_modules").exists())
                # AOT artifacts can still serve an explicitly same-process runtime.
                artifacts = wp.compile_aot_module(kernel.module, device=device, module_dir=directory)
                test.assertTrue(all(Path(artifact).is_file() for artifact in artifacts))


def make_plain_value_kernel():
    """Build a native argument kernel without embedding a captured snapshot."""

    @wp.kernel(module="unique", enable_backward=False)
    def read(value: PlainValue, out: wp.array[wp.int32]):
        """Read an explicit local copy of a value-only native argument."""
        local = PlainValue(value)
        out[0] = snapshot_plain_read(local)

    preamble = """
namespace native_snapshot {
struct PlainValue { int value; };
CUDA_CALLABLE int plain_read(PlainValue x) { return x.value; }
}
"""
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)},
        module=read.module,
    )
    return read


def test_byte_initialized_type_argument_is_portable(test, device):
    """Round-trip graph arguments whose native type also permits byte snapshots."""
    read = make_plain_value_kernel()
    output = wp.zeros(1, dtype=wp.int32, device=device)
    wp.load_module(module=read.module, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(read, dim=1, inputs=[PlainValue(17)], outputs=[output], device=device)
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "ordinary_argument")
        wp.capture_save(
            capture.graph, path, outputs={"out": output}, source_fallback=device.is_cuda and not wp.config.llvm_cuda
        )
        loaded = wp.capture_load(path, device=device)
        wp.capture_launch(loaded)
        loaded.get_param("out", output)
        test.assertEqual(int(output.numpy()[0]), 17)


class ReadOnlyValue(ctypes.Structure):
    """Match a copy-constructible native descriptor with a const member."""

    _fields_ = [("value", ctypes.c_int32), ("bias", ctypes.c_int32)]


wp.experimental.build.add_native_type(ReadOnlyValue, native_name="native_snapshot::ReadOnlyValue", initializer="bytes")
read_readonly_value = wp.experimental.build.add_builtin(
    "_snapshot_readonly_read", {"value": ReadOnlyValue}, wp.int32, native_name="native_snapshot::readonly_read"
)
bump_readonly_value = wp.experimental.build.add_builtin(
    "_snapshot_readonly_bump", {"value": wp.ref[ReadOnlyValue]}, None, native_name="native_snapshot::readonly_bump"
)
advance_readonly_value = wp.experimental.build.add_builtin(
    "_snapshot_readonly_advance",
    {"value": ReadOnlyValue},
    ReadOnlyValue,
    native_name="native_snapshot::readonly_advance",
)

READONLY_PREAMBLE = """
namespace native_snapshot {
struct ReadOnlyValue {
    const int value;
    int bias;
    CUDA_CALLABLE ReadOnlyValue() : value(-1), bias(0) {}
    CUDA_CALLABLE ReadOnlyValue(int v) : value(v), bias(3) {}
};
CUDA_CALLABLE int readonly_read(ReadOnlyValue x) { return x.value + x.bias; }
CUDA_CALLABLE void readonly_bump(ReadOnlyValue& x) { ++x.bias; }
CUDA_CALLABLE ReadOnlyValue readonly_advance(ReadOnlyValue x) { readonly_bump(x); return x; }
CUDA_CALLABLE ReadOnlyValue readonly_make(int value, int& calls) { ++calls; return ReadOnlyValue(value); }
struct ReadOnlyBox { ReadOnlyValue payload; int tag; };
}
"""


class ReadOnlyBox(ctypes.Structure):
    """Expose a native aggregate containing a nonassignable value."""

    _fields_ = [("payload", ReadOnlyValue), ("tag", ctypes.c_int32)]


wp.experimental.build.add_native_type(
    ReadOnlyBox,
    native_name="native_snapshot::ReadOnlyBox",
    fields={"payload": ReadOnlyValue, "tag": wp.int32},
    initializer="aggregate",
)
make_readonly_value = wp.experimental.build.add_builtin(
    "_snapshot_readonly_make",
    {"value": wp.int32, "calls": wp.ref[wp.int32]},
    ReadOnlyValue,
    native_name="native_snapshot::readonly_make",
)


@wp.struct
class ReadOnlyHolder:
    """Keep a differentiable field beside an opaque native value."""

    payload: ReadOnlyValue
    weight: float


@wp.struct
class ReadOnlyOuter:
    """Nest native storage inside two Warp struct layers."""

    inner: ReadOnlyHolder
    tag: int


def make_readonly_copy_kernel(captured):
    """Exercise argument, captured, and referenced copies through dynamic control flow."""

    @wp.func
    def read_reference(value: wp.ref[ReadOnlyValue]):
        """Copy a referenced descriptor without copying through an assignment temporary."""
        copied = ReadOnlyValue(value)
        bump_readonly_value(copied)
        return read_readonly_value(copied)

    @wp.kernel(module="unique", enable_backward=False)
    def copy_values(value: ReadOnlyValue, values: wp.array[ReadOnlyValue], count: int, out: wp.array[wp.int32]):
        """Preserve copy isolation and repeat construction at its original execution point."""
        copied = ReadOnlyValue(value)
        bump_readonly_value(copied)
        out[0] = read_readonly_value(copied)
        out[1] = read_readonly_value(value)
        snapshot = ReadOnlyValue(captured)
        bump_readonly_value(snapshot)
        out[2] = read_readonly_value(snapshot)
        out[3] = read_readonly_value(captured)
        out[4] = read_reference(value)
        for i in range(count):
            element = ReadOnlyValue(values[i])
            bump_readonly_value(element)
            if i % 2 == 0:
                branch_copy = ReadOnlyValue(element)
                bump_readonly_value(branch_copy)
                out[5 + i] = read_readonly_value(branch_copy)
            else:
                other_copy = ReadOnlyValue(values[i])
                out[5 + i] = read_readonly_value(other_copy)
            out[5 + count + i] = read_reference(values[i])

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=copy_values.module,
    )
    return copy_values


def test_native_copy_nonassignable(test, device):
    """Copy const-member native values without requiring a C++ assignment operator."""
    captured = ReadOnlyValue(41, 3)
    kernel = make_readonly_copy_kernel(captured)
    values = wp.array([ReadOnlyValue(11, 2), ReadOnlyValue(29, 4)], dtype=ReadOnlyValue, device=device)
    output = wp.empty(9, dtype=wp.int32, device=device)
    wp.launch(kernel, dim=1, inputs=[ReadOnlyValue(37, 5), values, 2], outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [43, 42, 45, 44, 43, 15, 33, 14, 34])
    test.assertEqual(bytes(captured), bytes(ReadOnlyValue(41, 3)))
    test.assertEqual(values.numpy().tobytes(), bytes(ReadOnlyValue(11, 2)) + bytes(ReadOnlyValue(29, 4)))


@wp.func
def advance_readonly(value: ReadOnlyValue):
    """Return an independently mutable native copy from a Warp function."""
    copied = ReadOnlyValue(value)
    # A by-value native wrapper confines mutation to its own copy. Automatic
    # replay cannot assume that an arbitrary external wp.ref operation is local.
    return advance_readonly_value(copied)


@wp.func
def pair_readonly(first: ReadOnlyValue, second: ReadOnlyValue):
    """Return native values through separate output parameters."""
    return ReadOnlyValue(first), ReadOnlyValue(second)


def test_native_value_transfers(test, device):
    """Compose native copies with control flow, calls, tuples, and default construction."""

    @wp.kernel(module="unique", enable_backward=False)
    def transfer(first: ReadOnlyValue, second: ReadOnlyValue, flag: int, count: int, out: wp.array[int]):
        """Read the same native type after each value-transfer boundary."""
        local = ReadOnlyValue(first)
        out[0] = read_readonly_value(local)
        if flag > 0:
            selected = ReadOnlyValue(first)
        else:
            selected = ReadOnlyValue(second)
        out[1] = read_readonly_value(selected)
        for _i in range(count):
            selected = advance_readonly(selected)
        out[2] = read_readonly_value(selected)
        left, right = pair_readonly(selected, second)
        packed = (left, right)
        out[3] = read_readonly_value(packed[0])
        out[4] = read_readonly_value(packed[1])
        calls = int(0)
        made = make_readonly_value(flag, calls)
        out[5] = read_readonly_value(made)
        out[6] = calls
        default = ReadOnlyValue()
        out[7] = read_readonly_value(default)
        out[8] = read_readonly_value(first)

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=transfer.module,
    )
    output = wp.empty(9, dtype=int, device=device)
    for flag, count in ((0, 0), (1, 3)):
        with test.subTest(flag=flag, count=count):
            wp.launch(
                transfer, dim=1, inputs=[ReadOnlyValue(11, 2), ReadOnlyValue(29, 4), flag, count, output], device=device
            )
            selected = 13 if flag else 33
            test.assertEqual(
                output.numpy().tolist(), [13, selected, selected + count, selected + count, 33, flag + 3, 1, -1, 13]
            )


def test_native_value_storage(test, device):
    """Preserve native values, aliases, and ABI through arrays and nested aggregates."""

    @wp.func
    def replace(target: wp.ref[ReadOnlyValue], alias: wp.ref[ReadOnlyValue], source: ReadOnlyValue):
        """Retain an alias across replacement and tolerate self-copying."""
        target = source
        target = alias
        bump_readonly_value(alias)

    @wp.kernel(module="unique", enable_backward=False)
    def store(
        values: wp.array[ReadOnlyValue],
        boxes: wp.array[ReadOnlyBox],
        holders: wp.array[ReadOnlyOuter],
        out: wp.array[int],
    ):
        """Copy and overwrite native payloads without losing the enclosing fields."""
        saved = ReadOnlyValue(values[0])
        replace(values[0], values[0], values[1])
        values[1] = values[1]
        box = ReadOnlyBox(values[0], 7)
        box.payload = values[1]
        boxes[0] = box
        boxes[0].payload = values[0]
        local = ReadOnlyOuter(ReadOnlyHolder(values[0], 2.5), 11)
        copied = local
        copied.inner.payload = values[1]
        holders[0] = local
        holders[1] = holders[0]
        holders[1].inner.payload = copied.inner.payload
        out[0] = read_readonly_value(saved)
        out[1] = read_readonly_value(values[0])
        out[2] = read_readonly_value(values[1])
        out[3] = read_readonly_value(boxes[0].payload)
        out[4] = read_readonly_value(holders[0].inner.payload)
        out[5] = read_readonly_value(holders[1].inner.payload)
        out[6] = int(holders[1].inner.weight * 10.0)
        out[7] = holders[1].tag

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=store.module,
    )
    values = wp.array([ReadOnlyValue(11, 2), ReadOnlyValue(29, 4)], dtype=ReadOnlyValue, device=device)
    boxes = wp.zeros(1, dtype=ReadOnlyBox, device=device)
    holders = wp.zeros(2, dtype=ReadOnlyOuter, device=device)
    output = wp.empty(8, dtype=int, device=device)
    wp.launch(store, dim=1, inputs=[values, boxes, holders, output], device=device)
    test.assertEqual(output.numpy().tolist(), [13, 34, 33, 34, 34, 33, 25, 11])
    test.assertEqual(values.numpy().tobytes(), bytes(ReadOnlyValue(29, 5)) + bytes(ReadOnlyValue(29, 4)))
    test.assertEqual(boxes.numpy().tobytes(), bytes(ReadOnlyBox(ReadOnlyValue(29, 5), 7)))
    test.assertEqual(holders.numpy()["inner"]["weight"].tolist(), [2.5, 2.5])


def test_native_value_indexed_storage(test, device):
    """Preserve multidimensional indexed-array addressing and descriptor aliases."""

    @wp.kernel(module="unique", enable_backward=False)
    def store(value: ReadOnlyValue, values: wp.indexedarray[ReadOnlyValue, Literal[2]], calls: wp.array[int]):
        """Evaluate a destination index once and copy through the indexed view."""
        alias = values
        row = wp.atomic_add(calls, 0, 1)
        alias[row, 0] = value
        alias[1, 1] = alias[0, 0]

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=store.module,
    )
    values = wp.zeros((3, 4), dtype=ReadOnlyValue, device=device)
    rows = wp.array([2, 0], dtype=int, device=device)
    columns = wp.array([3, 1], dtype=int, device=device)
    view = wp.indexedarray2d(values, [rows, columns])
    calls = wp.zeros(1, dtype=int, device=device)
    wp.launch(store, dim=1, inputs=[ReadOnlyValue(31, 6), view, calls], device=device)
    expected = bytearray(12 * ctypes.sizeof(ReadOnlyValue))
    for index in (11, 1):
        offset = index * ctypes.sizeof(ReadOnlyValue)
        expected[offset : offset + ctypes.sizeof(ReadOnlyValue)] = bytes(ReadOnlyValue(31, 6))
    test.assertEqual(values.numpy().tobytes(), expected)
    test.assertEqual(calls.numpy().tolist(), [1])


def test_native_value_counter_storage(test, device):
    """Apply the same native transfer rule to deterministic counter-phase writes."""

    @wp.kernel(
        module="unique", enable_backward=False, module_options={"deterministic": wp.DeterministicMode.RUN_TO_RUN}
    )
    def store(
        value: ReadOnlyValue, values: wp.array[ReadOnlyValue], holders: wp.array[ReadOnlyHolder], count: wp.array[int]
    ):
        """Store a native result and a nested native field in an assigned slot."""
        slot = wp.atomic_add(count, 0, 1)
        values[slot] = value
        holders[slot].payload = value

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=store.module,
    )
    values = wp.zeros(2, dtype=ReadOnlyValue, device=device)
    holders = wp.zeros(2, dtype=ReadOnlyHolder, device=device)
    count = wp.zeros(1, dtype=int, device=device)
    wp.launch(store, dim=2, inputs=[ReadOnlyValue(19, 4), values, holders, count], device=device)
    test.assertEqual(count.numpy().tolist(), [2])
    test.assertEqual(values.numpy().tobytes(), bytes(ReadOnlyValue(19, 4)) * 2)
    test.assertEqual(holders.numpy()["payload"].tobytes(), bytes(ReadOnlyValue(19, 4)) * 2)


@wp.func
def loop_readonly(value: ReadOnlyValue, count: int):
    """Return a loop-carried native value for replay as a complete function call."""
    local = ReadOnlyValue(value)
    for _i in range(count):
        local = advance_readonly(local)
    return local


@wp.func
def copy_readonly_holder(value: ReadOnlyOuter):
    """Return a native-containing struct while preserving its float-field adjoint."""
    copied = value
    return copied


def test_native_copy_nonassignable_replay(test, device):
    """Replay nonassignable native copies while differentiating ordinary array values."""

    @wp.kernel(module="unique")
    def scale(
        value: ReadOnlyValue, count: int, x: wp.array[float], storage: wp.array[ReadOnlyOuter], out: wp.array[float]
    ):
        """Replay control flow and preserve gradients through native-containing structs."""
        if count > 0:
            local = ReadOnlyValue(value)
        else:
            local = ReadOnlyValue()
        local = loop_readonly(local, count)
        holder = ReadOnlyHolder(local, x[0])
        nested = ReadOnlyOuter(holder, 9)
        copied = copy_readonly_holder(nested)
        storage[0] = copied
        storage[0].inner.weight = storage[0].inner.weight * 2.0
        out[0] = storage[0].inner.weight * float(read_readonly_value(storage[0].inner.payload))

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=scale.module,
    )
    for count, coefficient in ((0, -1.0), (2, 19.0)):
        with test.subTest(count=count):
            value = wp.array([2.0], dtype=float, device=device, requires_grad=True)
            output = wp.empty(1, dtype=float, device=device, requires_grad=True)
            storage = wp.zeros(1, dtype=ReadOnlyOuter, device=device, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(
                    scale, dim=1, inputs=[ReadOnlyValue(13, 4), count, value, storage], outputs=[output], device=device
                )
            tape.backward(loss=output)
            test.assertEqual(output.numpy().tolist(), [4.0 * coefficient])
            test.assertEqual(value.grad.numpy().tolist(), [2.0 * coefficient])


def test_native_value_gradient_tuple(test, device):
    """Return explicit gradients containing a nonassignable struct and a scalar."""

    @wp.func
    def multiply(value: ReadOnlyHolder, scale: float):
        """Differentiate the float field beside the native payload."""
        return value.weight * scale

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(value: ReadOnlyHolder, scale: float, out: wp.array[float]):
        """Unpack both gradients without requiring C++ tuple assignment."""
        dvalue, dscale = wp.grad(multiply)(value, scale)
        out[0] = dvalue.weight
        out[1] = dscale

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=evaluate.module,
    )
    value = ReadOnlyHolder()
    value.payload = ReadOnlyValue(7, 2)
    value.weight = 3.0
    output = wp.empty(2, dtype=float, device=device)
    wp.launch(evaluate, dim=1, inputs=[value, 5.0], outputs=[output], device=device)
    test.assertEqual(output.numpy().tolist(), [5.0, 3.0])


def test_native_value_custom_adjoint(test, device):
    """Assign a native-containing custom adjoint while retaining its float gradient."""

    @wp.func
    def double_weight(value: ReadOnlyHolder):
        """Double the differentiable field beside the native payload."""
        return value.weight * 2.0

    @wp.func_grad(double_weight)
    def adj_double_weight(value: ReadOnlyHolder, adj_ret: float):
        """Replace the struct adjoint with a value carrying the float derivative."""
        wp.adjoint[value] = ReadOnlyHolder(value.payload, adj_ret * 2.0)

    @wp.kernel(module="unique")
    def evaluate(x: wp.array[float], out: wp.array[float]):
        """Carry the custom struct derivative back to an ordinary float array."""
        value = ReadOnlyHolder(ReadOnlyValue(), x[0])
        out[0] = double_weight(value)

    wp.set_module_options(
        {
            "extra_build_options": wp.ModuleBuildOptions(
                extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE
            )
        },
        module=evaluate.module,
    )
    value = wp.array([3.0], dtype=float, device=device, requires_grad=True)
    output = wp.empty(1, dtype=float, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(evaluate, dim=1, inputs=[value], outputs=[output], device=device)
    tape.backward(loss=output)
    test.assertEqual(output.numpy().tolist(), [6.0])
    test.assertEqual(value.grad.numpy().tolist(), [2.0])


@wp.struct
class PlainHolder:
    """Keep an ordinary assignable native tag beside a reducible float."""

    payload: PlainValue
    weight: float


def test_native_struct_tile_sum(test, device):
    """Preserve native-containing struct storage across reduction block sizes."""

    @wp.kernel(module="unique", enable_backward=False)
    def reduce_values(values: wp.array[PlainHolder], out: wp.array[PlainHolder]):
        """Reduce through both register-only and shared-storage paths."""
        tile = wp.tile_load(values, shape=64)
        wp.tile_store(out, wp.tile_sum(tile))

    preamble = "namespace native_snapshot { struct PlainValue { int value; }; }"
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)},
        module=reduce_values.module,
    )
    rows = []
    for i in range(64):
        row = PlainHolder()
        row.payload = PlainValue(7)
        row.weight = float(i + 1)
        rows.append(row)
    values = wp.array(rows, dtype=PlainHolder, device=device)
    for block_dim in (32, 64):
        with test.subTest(block_dim=block_dim):
            output = wp.zeros(1, dtype=PlainHolder, device=device)
            wp.launch_tiled(reduce_values, dim=1, inputs=[values], outputs=[output], block_dim=block_dim, device=device)
            test.assertEqual(output.numpy()["weight"].tolist(), [2080.0])


def test_nonassignable_tile_transfer(test, device):
    """Load, update, and store tile elements containing a C++ const member."""

    @wp.kernel(module="unique", enable_backward=False)
    def transfer(src: wp.array[ReadOnlyHolder], replacement: ReadOnlyHolder, out: wp.array[ReadOnlyHolder]):
        tile = wp.tile_load(src, shape=4, storage="shared")
        tile[0] = replacement
        wp.tile_store(out, tile)

    options = wp.ModuleBuildOptions(extra_cpu_preamble=READONLY_PREAMBLE, extra_cuda_preamble=READONLY_PREAMBLE)
    wp.set_module_options({"extra_build_options": options}, module=transfer.module)
    row = ReadOnlyHolder()
    row.payload, row.weight = ReadOnlyValue(2, 0), 2.0
    replacement = ReadOnlyHolder()
    replacement.payload, replacement.weight = ReadOnlyValue(8, 1), 8.0
    source = wp.array([row] * 4, dtype=ReadOnlyHolder, device=device)
    result = wp.empty_like(source)
    wp.launch_tiled(transfer, dim=1, inputs=[source, replacement], outputs=[result], device=device, block_dim=32)
    test.assertEqual(result.numpy()["weight"].tolist(), [8.0, 2.0, 2.0, 2.0])


def test_captured_native_scalar_fields(test, device):
    """Preserve scalar types and values through direct capture and local copies."""

    class Scalars(ctypes.Structure):
        _fields_ = [("number", ctypes.c_double), ("index", ctypes.c_int64), ("handle", ctypes.c_uint64)]

    wp.experimental.build.add_native_type(
        Scalars,
        native_name="native_capture::Scalars",
        fields={"number": wp.float64, "index": wp.int64, "handle": wp.handle},
        initializer="aggregate",
    )
    for dtype in (wp.float32, wp.float64, wp.int32, wp.int64, wp.uint64):
        kind = wp.experimental.build.add_builtin(
            "captured_scalar_kind", {"value": dtype}, int, native_name="native_capture::kind"
        )
    captured = Scalars(1.0000000000001, (1 << 40) + 3, (1 << 63) + 7)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(
        value: Scalars,
        kinds: wp.array[int],
        numbers: wp.array[wp.float64],
        indices: wp.array[wp.int64],
        handles: wp.array[wp.uint64],
    ):
        local = captured
        kinds[0] = kind(value.number)
        kinds[1] = kind(captured.number)
        kinds[2] = kind(local.number)
        kinds[3] = kind(value.index)
        kinds[4] = kind(captured.index)
        kinds[5] = kind(local.index)
        kinds[6] = kind(value.handle)
        kinds[7] = kind(captured.handle)
        kinds[8] = kind(local.handle)
        handles[0] = value.handle
        handles[1] = captured.handle
        handles[2] = local.handle
        numbers[0] = value.number
        numbers[1] = captured.number
        numbers[2] = local.number
        indices[0] = value.index
        indices[1] = captured.index
        indices[2] = local.index

    preamble = """
namespace native_capture {
struct Scalars { double number; wp::int64 index; wp::uint64 handle; };
CUDA_CALLABLE inline int kind(float value) { return 32; }
CUDA_CALLABLE inline int kind(double value) { return 64; }
CUDA_CALLABLE inline int kind(wp::int32 value) { return -32; }
CUDA_CALLABLE inline int kind(wp::int64 value) { return -64; }
CUDA_CALLABLE inline int kind(wp::uint64 value) { return 164; }
}
"""
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)},
        module=sample.module,
    )
    kinds = wp.empty(9, dtype=int, device=device)
    numbers = wp.empty(3, dtype=wp.float64, device=device)
    indices = wp.empty(3, dtype=wp.int64, device=device)
    handles = wp.empty(3, dtype=wp.uint64, device=device)
    wp.launch(sample, dim=1, inputs=[captured], outputs=[kinds, numbers, indices, handles], device=device)
    test.assertEqual(kinds.numpy().tolist(), [64, 64, 64, -64, -64, -64, 164, 164, 164])
    test.assertEqual(numbers.numpy().tolist(), [captured.number] * 3)
    test.assertEqual(indices.numpy().tolist(), [captured.index] * 3)
    test.assertEqual(handles.numpy().tolist(), [captured.handle] * 3)


def test_equivalent_native_adapters(test, device):
    """Compose independently declared wrappers through dispatch and host packing."""

    class First(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    class Second(ctypes.Structure):
        _fields_ = [("value", ctypes.c_int32)]

    class FirstOuter(ctypes.Structure):
        _fields_ = [("inner", First)]

    class SecondOuter(ctypes.Structure):
        _fields_ = [("inner", Second)]

    for dtype, native_name in (
        (First, "equivalent_adapters::Value"),
        (Second, "equivalent_adapters::Value"),
        (FirstOuter, "equivalent_adapters::Outer"),
        (SecondOuter, "equivalent_adapters::Outer"),
    ):
        wp.experimental.build.add_native_type(dtype, native_name=native_name, fields="auto", initializer="aggregate")

    read = wp.experimental.build.add_builtin("read", {"value": First}, int, native_name="equivalent_adapters::read")
    test.assertIs(
        read,
        wp.experimental.build.add_builtin("read", {"value": Second}, int, native_name="equivalent_adapters::read"),
    )

    @wp.struct
    class Holder:
        inner: First

    @wp.func
    def read_second(value: Second):
        return read(value)

    @wp.kernel(module="unique", enable_backward=False)
    def sample(value: First, values: wp.array[First], outer: FirstOuter, holder: Holder, out: wp.array[int]):
        local = Second(value)
        out[0] = read_second(local)
        out[1] = read_second(values[0])
        out[2] = read_second(outer.inner)
        out[3] = read_second(holder.inner)

    preamble = """
namespace equivalent_adapters {
struct Value { int value; };
struct Outer { Value inner; };
CUDA_CALLABLE inline int read(Value value) { return value.value; }
}
"""
    wp.set_module_options(
        {"extra_build_options": wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)},
        module=sample.module,
    )
    holder = Holder()
    holder.inner = Second(41)
    # Construction, fill, kernel packing, and overload matching use the same identity.
    values = wp.array([First(21)], dtype=Second, device=device)
    values.fill_(First(22))
    out = wp.empty(4, dtype=int, device=device)
    wp.launch(
        sample,
        dim=1,
        inputs=[Second(11), values, SecondOuter(Second(31)), holder],
        outputs=[out],
        device=device,
    )
    test.assertEqual(out.numpy().tolist(), [11, 22, 31, 41])
    test.assertIs(type(holder.inner), First)


class TestExternalNativeValues(unittest.TestCase):
    """Verify native local values and captured snapshot portability."""

    def test_native_fill_preserves_numeric_comparison(self):
        """A native value that compares equal to zero still carries its payload."""

        class Value(ctypes.Structure):
            _fields_ = [("code", ctypes.c_int32), ("payload", ctypes.c_int32)]

            def __eq__(self, other):
                return self.code == other

        wp.experimental.build.add_native_type(Value, native_name="equivalent_adapters::NumericValue", fields="auto")
        values = wp.empty(1, dtype=Value, device="cpu")
        values.fill_(Value(0, 17))
        self.assertEqual(values.list()[0].payload, 17)
        values.fill_(0)
        self.assertEqual(values.list()[0].payload, 0)

    def test_equivalent_native_adapter_ownership(self):
        """Retain ctypes owners when a Warp struct stores an equivalent wrapper."""

        class First(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        class Second(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        class Unrelated(ctypes.Structure):
            _fields_ = [("data", ctypes.POINTER(ctypes.c_int32))]

        for dtype, name in ((First, "Pointer"), (Second, "Pointer"), (Unrelated, "Unrelated")):
            wp.experimental.build.add_native_type(dtype, native_name=f"equivalent_adapters::{name}")

        @wp.struct
        class Holder:
            value: First

        backing = ctypes.c_int32(17)
        owner = weakref.ref(backing)
        source = Second(ctypes.pointer(backing))
        holder = Holder()
        holder.value = source
        del source, backing
        gc.collect()
        self.assertIsNotNone(owner())
        self.assertEqual(holder.value.data.contents.value, 17)
        with self.assertRaisesRegex(TypeError, "Expected native type First, got Unrelated"):
            holder.value = Unrelated()


add_function_test(TestExternalNativeValues, "test_native_snapshot", test_native_snapshot, devices=get_test_devices())
add_function_test(
    TestExternalNativeValues,
    "test_native_snapshot_rejects_nontrivial_type",
    test_native_snapshot_rejects_nontrivial_type,
    devices=get_test_devices(),
)

add_function_test(
    TestExternalNativeValues,
    "test_snapshot_graph_export_rejected",
    test_snapshot_graph_export_rejected,
    devices=get_test_devices(),
)
add_function_test(
    TestExternalNativeValues,
    "test_byte_initialized_type_argument_is_portable",
    test_byte_initialized_type_argument_is_portable,
    devices=get_test_devices(),
)


add_function_test(
    TestExternalNativeValues,
    "test_native_copy_nonassignable",
    test_native_copy_nonassignable,
    devices=get_test_devices(),
)
add_function_test(
    TestExternalNativeValues,
    "test_native_copy_nonassignable_replay",
    test_native_copy_nonassignable_replay,
    devices=get_test_devices(),
)

for test_function in (
    test_captured_native_scalar_fields,
    test_equivalent_native_adapters,
    test_native_descriptor_factory,
    test_native_value_gradient_tuple,
    test_native_value_custom_adjoint,
    test_native_struct_tile_sum,
    test_nonassignable_tile_transfer,
    test_native_value_transfers,
    test_native_value_storage,
    test_native_value_indexed_storage,
    test_native_value_counter_storage,
):
    add_function_test(TestExternalNativeValues, test_function.__name__, test_function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
