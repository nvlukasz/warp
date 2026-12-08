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
def addon_value(x: int) -> int:
    """Call the operation supplied by the consuming module headers."""
    ...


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
    """Configure separate CPU code and a CUDA header facade with the requested value."""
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
    def test_header_include_validation(self):
        """Reject malformed include directives and copy caller-owned header lists."""
        for option in ("headers", "cpu_headers", "cuda_headers"):
            for headers in ("addon.h", b"addon.h", {"addon.h": "source"}, [Path("addon.h")]):
                with self.subTest(option=option, headers=headers), self.assertRaises(TypeError):
                    wp.ModuleBuildOptions(**{option: headers})
            for name in (
                "",
                "/addon.h",
                "../addon.h",
                "a/./b",
                "a//b",
                "C:/x",
                "a\\b",
                'a"b',
                "a\nb",
                "a\0b",
                "a\rb",
                "a\tb",
                "<addon.h>",
            ):
                with self.subTest(option=option, name=name), self.assertRaises(ValueError):
                    wp.ModuleBuildOptions(**{option: [name]})
            headers = ["addon.h"]
            options = wp.ModuleBuildOptions(**{option: headers})
            headers.append("other.h")
            self.assertEqual(getattr(options, option), ["addon.h"])
        for directories in ("/tmp", Path("/tmp")):
            with self.subTest(directories=directories), self.assertRaises(TypeError):
                wp.ModuleBuildOptions(include_dirs=directories)
        with self.assertRaises(TypeError):
            wp.ModuleBuildOptions(preamble=None)

    def test_validation(self):
        """Validate virtual names and sources while isolating the supplied mapping."""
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
        """Merge identical virtual headers and reject conflicting definitions."""
        first = wp.ModuleBuildOptions(extra_cuda_headers={"a.h": "a", "shared.h": "same"})
        second = wp.ModuleBuildOptions(extra_cuda_headers={"b.h": "b", "shared.h": "same"})

        @wp.kernel(module="unique")
        def empty():
            return

        combined = first.merged(second)
        wp.set_module_options({"extra_build_options": combined}, module=empty.module)
        resolved = empty.module.resolve_options(wp.config)
        self.assertEqual(dict(resolved["extra_cuda_headers"]), {"a.h": "a", "b.h": "b", "shared.h": "same"})
        self.assertEqual(combined.extra_cuda_headers, first.extra_cuda_headers)
        self.assertEqual(first.extra_cuda_headers, {"a.h": "a", "shared.h": "same"})
        second.extra_cuda_headers["shared.h"] = "different"
        with self.assertRaisesRegex(ValueError, "shared.h"):
            first.merged(second)

    def test_edit_merged_options(self):
        """Keep the initial option set editable and snapshot appended option sets."""
        first = wp.ModuleBuildOptions(headers=["first.h"])
        second = wp.ModuleBuildOptions(headers=["second.h"], preamble="#define SECOND 1")
        combined = first.merged(second)
        self.assertEqual(combined.headers, ["first.h"])
        combined.headers = ["replacement.h"]
        second.headers.append("later.h")
        self.assertEqual(first.headers, ["first.h"])

        @wp.kernel(module="unique")
        def empty():
            return

        for options in (combined, combined.merged()):
            wp.set_module_options({"extra_build_options": options}, module=empty.module)
            resolved = empty.module.resolve_options(wp.config)
            self.assertEqual(
                resolved["extra_cpu_preamble"],
                '#include "replacement.h"\n#define SECOND 1\n#include "second.h"\n',
            )

    def test_named_contribution_validation(self):
        """Reject invalid or conflicting contributions before modifying the module."""

        @wp.kernel(module="unique")
        def empty():
            return

        options = wp.ModuleBuildOptions(extra_cuda_headers={"shared.h": "original"})
        for key, error in ((None, TypeError), (1, TypeError), ("", ValueError)):
            with self.subTest(key=key), self.assertRaises(error):
                wp.set_module_build_options(options, key=key, module=empty.module)
        with self.assertRaisesRegex(TypeError, "ModuleBuildOptions"):
            wp.set_module_build_options({}, key="addon", module=empty.module)
        wp.set_module_build_options(options, key="addon", module=empty.module)
        configured = wp.get_module_options(empty.module)["extra_build_options"]
        options.extra_cuda_headers["shared.h"] = "changed"
        self.assertEqual(dict(empty.module.resolve_options(wp.config)["extra_cuda_headers"]), {"shared.h": "original"})
        with self.assertRaisesRegex(ValueError, "shared.h"):
            wp.set_module_build_options(options, key="other", module=empty.module)
        self.assertIs(wp.get_module_options(empty.module)["extra_build_options"], configured)
        wp.set_module_build_options(options, key="addon", module=empty.module)
        self.assertEqual(dict(empty.module.resolve_options(wp.config)["extra_cuda_headers"]), {"shared.h": "changed"})
        wp.set_module_options({"extra_build_options": None}, module=empty.module)
        wp.set_module_build_options(options, key="other", module=empty.module)
        self.assertEqual(dict(empty.module.resolve_options(wp.config)["extra_cuda_headers"]), {"shared.h": "changed"})


def test_header_include_composition(test, device):
    """Compile common and backend headers with each addon's own macro ordering."""

    @wp.kernel(module="unique", enable_backward=False)
    def composed(out: wp.array[int]):
        out[0] = addon_value(2)

    @wp.kernel(module="unique", enable_backward=False)
    def isolated(out: wp.array[int]):
        out[0] = addon_value(2)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        common = root / "common"
        cpu = root / "cpu"
        cuda = root / "cuda"
        for include in (common, cpu, cuda):
            include.mkdir()
        (common / "first.h").write_text(
            "CUDA_CALLABLE int addon_first(int x) { return x * ADDON_SCALE; }\n", encoding="utf-8"
        )
        (common / "second.h").write_text(
            "CUDA_CALLABLE int addon_second(int x) { return x * ADDON_SCALE; }\n", encoding="utf-8"
        )
        # Unguarded instantiation headers must be included again after changing
        # configuration, even when the include filename repeats.
        (common / "configure_left.h").write_text("#define ADDON_INSTANCE addon_left\n", encoding="utf-8")
        (common / "configure_right.h").write_text(
            "#undef ADDON_INSTANCE\n#define ADDON_INSTANCE addon_right\n", encoding="utf-8"
        )
        (common / "instantiate.h").write_text("CUDA_CALLABLE int ADDON_INSTANCE() { return 1; }\n", encoding="utf-8")
        body = (
            "CUDA_CALLABLE int addon_value(int x) { return addon_first(x) + addon_second(x)"
            " + ADDON_OFFSET + addon_left() - addon_right(); }\n"
        )
        (cpu / "cpu.h").write_text(body, encoding="utf-8")
        (cuda / "cuda.h").write_text(body, encoding="utf-8")
        first_headers = ["first.h", "configure_left.h", "instantiate.h", "configure_right.h", "instantiate.h"]
        first = wp.ModuleBuildOptions(include_dirs=[common], headers=first_headers, preamble="#define ADDON_SCALE 3")
        second = wp.ModuleBuildOptions(
            include_dirs=[common],
            headers=["second.h"],
            cpu_headers=["cpu.h"],
            cuda_headers=["cuda.h"],
            preamble="#undef ADDON_SCALE\n#define ADDON_SCALE 5",
            extra_cpu_include_dirs=[cpu],
            extra_cuda_include_dirs=[cuda],
            extra_cpu_preamble="#define ADDON_OFFSET 7",
            extra_cuda_preamble="#define ADDON_OFFSET 11",
        )
        combined = first.merged(second)
        test.assertEqual(combined.include_dirs, [common])
        test.assertEqual(first.headers, first_headers)
        output = wp.empty(1, dtype=int, device=device)
        for options in (combined, combined.merged()):
            wp.set_module_build_options(options, key="composed_addon", module=composed.module)
            resolved = composed.module.resolve_options(wp.config)
            test.assertEqual(resolved["extra_cpu_include_dirs"], (str(common), str(cpu)))
            test.assertEqual(resolved["extra_cuda_include_dirs"], (str(common), str(cuda)))
            wp.launch(composed, dim=1, outputs=[output], device=device)
            np.testing.assert_array_equal(output.numpy(), [16 + (11 if device.is_cuda else 7)])
        wp.set_module_options(
            {
                "extra_build_options": wp.ModuleBuildOptions(
                    preamble="CUDA_CALLABLE int addon_value(int x) { return x; }"
                )
            },
            module=isolated.module,
        )
        wp.launch(isolated, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [2])


def test_repeatable_configuration(test, device):
    """Refresh each addon's inputs without repeating headers or discarding neighbors."""

    @wp.kernel(module="unique", enable_backward=False)
    def configured(out: wp.array[int]):
        out[0] = addon_value(2)

    @wp.kernel(module="unique", enable_backward=False)
    def isolated(out: wp.array[int]):
        out[0] = addon_value(2)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        first_header = root / "first.h"
        first_header.write_text("CUDA_CALLABLE int addon_first(int x) { return x * 3; }\n", encoding="utf-8")
        second_header = root / "second.h"
        second_header.write_text(
            "CUDA_CALLABLE int addon_value(int x) { return addon_first(x) + ADDON_OFFSET; }\n", encoding="utf-8"
        )
        first = wp.ModuleBuildOptions(include_dirs=[root], headers=["first.h"], extra_build_dependencies=[first_header])
        second = wp.ModuleBuildOptions(
            include_dirs=[root], headers=["second.h"], extra_build_dependencies=[second_header]
        )
        base_header = root / "base.h"
        base_header.write_text("#define ADDON_OFFSET 1\n", encoding="utf-8")
        wp.set_module_options(
            {
                "extra_build_options": wp.ModuleBuildOptions(
                    include_dirs=[root], headers=["base.h"], extra_build_dependencies=[base_header]
                )
            },
            module=configured.module,
        )
        wp.set_module_build_options(first, key="first_addon", module=configured.module)
        wp.set_module_build_options(second, key="second_addon", module=configured.module)
        output = wp.empty(1, dtype=int, device=device)
        wp.launch(configured, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [7])
        original_hash = configured.module.hash_module()
        wp.set_module_build_options(first, key="first_addon", module=configured.module)
        wp.set_module_build_options(second, key="second_addon", module=configured.module)
        test.assertEqual(configured.module.hash_module(), original_hash)
        with (
            mock.patch("warp._src.build.build_cpu", side_effect=AssertionError("Unchanged inputs must reuse CPU code")),
            mock.patch(
                "warp._src.build.build_cuda", side_effect=AssertionError("Unchanged inputs must reuse CUDA code")
            ),
        ):
            wp.launch(configured, dim=1, outputs=[output], device=device)
            np.testing.assert_array_equal(output.numpy(), [7])

        first_header.write_text("CUDA_CALLABLE int addon_first(int x) { return x * 4; }\n", encoding="utf-8")
        wp.set_module_build_options(first, key="first_addon", module=configured.module)
        test.assertNotEqual(configured.module.hash_module(), original_hash)
        wp.launch(configured, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [9])

        # Reapplying a child contribution refreshes the base inputs as well.
        base_header.write_text("#define ADDON_OFFSET 2\n", encoding="utf-8")
        wp.set_module_build_options(first, key="first_addon", module=configured.module)
        wp.launch(configured, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [10])

        replacement = root / "replacement.h"
        replacement.write_text("CUDA_CALLABLE int addon_first(int x) { return x * 5; }\n", encoding="utf-8")
        updated = first.merged()
        updated.headers = ["replacement.h"]
        updated.extra_build_dependencies = [replacement]
        wp.set_module_build_options(updated, key="first_addon", module=configured.module)
        wp.launch(configured, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [12])
        test.assertEqual(first.headers, ["first.h"])

        # The same addon key is independent in another module.
        wp.set_module_build_options(
            wp.ModuleBuildOptions(preamble="CUDA_CALLABLE int addon_value(int x) { return x; }"),
            key="first_addon",
            module=isolated.module,
        )
        wp.launch(isolated, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [2])


def test_mixed_headers(test, device):
    """Invalidate compiled code after virtual-header changes with or without PCH."""

    @wp.kernel(module="unique", enable_backward=False)
    def mixed(out: wp.array[int]):
        """Call a device operation from the mixed framework header facade."""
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
    """Prefer virtual headers without leaking them into another module."""

    @wp.kernel(module="unique", enable_backward=False)
    def with_headers(out: wp.array[int]):
        """Call the operation defined by the virtual header."""
        out[0] = addon_value(2)

    @wp.kernel(module="unique", enable_backward=False)
    def without_headers(out: wp.array[int]):
        """Call the operation defined by the physical header."""
        out[0] = addon_value(2)

    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "addon.h").write_text("int addon_value(int x) { return x + 100; }", encoding="utf-8")
        virtual = wp.ModuleBuildOptions(
            extra_cuda_headers={"addon.h": "int addon_value(int x) { return x + 200; }"},
            include_dirs=[directory],
            cuda_headers=["addon.h"],
        )
        physical = wp.ModuleBuildOptions(include_dirs=[directory], cuda_headers=["addon.h"])
        wp.set_module_options({"extra_build_options": virtual}, module=with_headers.module)
        wp.set_module_options({"extra_build_options": physical}, module=without_headers.module)
        output = wp.empty(1, dtype=int, device=device)
        wp.launch(with_headers, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [202])
        wp.launch(without_headers, dim=1, outputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), [102])


def test_aot_headers(test, device):
    """Execute the AOT artifact without compiling another module variant."""

    @wp.kernel(module="unique", enable_backward=False)
    def exported(out: wp.array[int]):
        """Call the header-defined operation from the exported kernel."""
        out[0] = addon_value(4)

    wp.set_module_options(
        {"extra_build_options": _header_options(3), "cpu_compiler_flags": "", "block_dim": 1}, module=exported.module
    )
    with tempfile.TemporaryDirectory() as directory:
        artifacts = wp.compile_aot_module(exported.module, device=device, module_dir=directory)
        test.assertEqual(len(artifacts), 1)
        test.assertTrue(Path(artifacts[0]).is_file())
        output = wp.empty(1, dtype=int, device=device)
        with (
            mock.patch(
                "warp._src.build.build_cpu", side_effect=AssertionError("AOT execution must not compile CPU code")
            ),
            mock.patch(
                "warp._src.build.build_cuda", side_effect=AssertionError("AOT execution must not compile CUDA code")
            ),
        ):
            wp.load_aot_module(exported.module, device=device, module_dir=directory)
            wp.launch(exported, dim=1, outputs=[output], device=device, block_dim=1)
            np.testing.assert_array_equal(output.numpy(), [11])


def test_portable_source_rejected(test, device):
    """Reject virtual headers in source replay while permitting binary export."""

    @wp.kernel(module="unique", enable_backward=False)
    def captured(out: wp.array[int]):
        """Call the virtual-header operation inside the captured graph."""
        out[0] = addon_value(7)

    wp.set_module_options({"extra_build_options": _header_options(3)}, module=captured.module)
    output = wp.empty(1, dtype=int, device=device)
    wp.load_module(module=captured.module, device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(captured, dim=1, outputs=[output], device=device)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "capture")
        with test.assertRaisesRegex(RuntimeError, "virtual CUDA headers"):
            wp.capture_save(capture.graph, path, source_fallback=True)
        wp.capture_save(capture.graph, path, source_fallback=False, outputs={"out": output})


devices = get_test_devices()
cuda_devices = [device for device in devices if device.is_cuda]
add_function_test(
    TestExternalHeaders, "test_header_include_composition", test_header_include_composition, devices=devices
)
add_function_test(TestExternalHeaders, "test_repeatable_configuration", test_repeatable_configuration, devices=devices)
add_function_test(TestExternalHeaders, "test_mixed_headers", test_mixed_headers, devices=devices)
add_function_test(TestExternalHeaders, "test_aot_headers", test_aot_headers, devices=devices)
add_function_test(
    TestExternalHeaders, "test_header_scope_and_precedence", test_header_scope_and_precedence, devices=cuda_devices
)
add_function_test(
    TestExternalHeaders, "test_portable_source_rejected", test_portable_source_rejected, devices=cuda_devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
