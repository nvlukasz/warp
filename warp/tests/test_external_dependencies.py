# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import warp as wp
import warp.experimental.build
from warp.tests.unittest_utils import add_function_test, get_test_devices


@wp.func_native("return addon_a(x) + addon_b(x);")
def combined_addons(x: int) -> int:
    """Combine the operations supplied by two independent addon headers."""
    ...


class TestExternalDependencies(unittest.TestCase):
    def test_missing_dependency(self):
        """Report a declared dependency that does not exist."""

        @wp.kernel(module="unique", enable_backward=False)
        def empty():
            """Provide a kernel whose declared dependency cannot be resolved."""
            return

        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.h"
            wp.set_module_options(
                {"extra_build_options": wp.ModuleBuildOptions(extra_build_dependencies=[missing])}, module=empty.module
            )
            with self.assertRaisesRegex(ValueError, "extra_build_dependencies.*missing.h"):
                wp.load_module(module=empty.module, device="cpu")


def test_transitive_dependency_update(test, device):
    """Recompile changed transitive dependencies even when file metadata is unchanged."""

    @wp.kernel(module="unique", enable_backward=False)
    def consume(out: wp.array[int]):
        """Execute both addon operations with nonzero input."""
        out[0] = combined_addons(4)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        addon_a = root / "a"
        addon_b = root / "b"
        addon_a.mkdir()
        addon_b.mkdir()
        nested = addon_a / "value.h"
        nested.write_text("#define ADDON_VALUE 3\n", encoding="utf-8")
        (addon_a / "a.h").write_text(
            '#include "value.h"\nCUDA_CALLABLE int addon_a(int x) { return x + ADDON_VALUE; }\n', encoding="utf-8"
        )
        (addon_b / "b.h").write_text("CUDA_CALLABLE int addon_b(int x) { return x * 2; }\n", encoding="utf-8")
        first = wp.ModuleBuildOptions(
            extra_cpu_include_dirs=[addon_a],
            extra_cuda_include_dirs=[addon_a],
            extra_cpu_preamble='#include "a.h"',
            extra_cuda_preamble='#include "a.h"',
            extra_build_dependencies=[addon_a / "a.h", nested],
        )
        second = wp.ModuleBuildOptions(
            extra_cpu_include_dirs=[addon_b],
            extra_cuda_include_dirs=[addon_b],
            extra_cpu_preamble='#include "b.h"',
            extra_cuda_preamble='#include "b.h"',
            extra_build_dependencies=[addon_b / "b.h"],
        )
        options = first.merged(second)
        original_times = nested.stat()
        output = wp.empty(1, dtype=int, device=device)
        for precompiled in (False, True):
            with mock.patch.object(wp.config, "use_precompiled_headers", precompiled):
                previous_hash = None
                for value in (3, 9):
                    nested.write_text(f"#define ADDON_VALUE {value}\n", encoding="utf-8")
                    # Same path, size, and timestamp: identity must come from bytes.
                    os.utime(nested, ns=(original_times.st_atime_ns, original_times.st_mtime_ns))
                    wp.set_module_options({"extra_build_options": options}, module=consume.module)
                    current_hash = consume.module.hash_module()
                    test.assertNotEqual(previous_hash, current_hash)
                    previous_hash = current_hash
                    wp.launch(consume, dim=1, outputs=[output], device=device)
                    np.testing.assert_array_equal(output.numpy(), [12 + value])
        test.assertEqual(first.extra_build_dependencies, [addon_a / "a.h", nested])


def test_dependency_update_in_new_process(test, device):
    """Invalidate disk artifacts when a new process observes changed header contents."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        header = root / "value.h"
        script = root / "consumer.py"
        script.write_text(
            textwrap.dedent(
                """
                import sys
                from pathlib import Path
                import warp as wp
                import warp.experimental.build

                value = wp.experimental.build.add_builtin(
                    "_test_dependency_process_value", {}, wp.int32, native_name="addon_value"
                )

                @wp.kernel(enable_backward=False)
                def consume(output: wp.array[wp.int32]):
                    '''Execute the header operation in this independent process.'''
                    output[0] = value()

                root = Path(__file__).resolve().parent
                options = wp.ModuleBuildOptions(
                    extra_cpu_include_dirs=[root], extra_cuda_include_dirs=[root],
                    extra_cpu_preamble='#include "value.h"', extra_cuda_preamble='#include "value.h"',
                    extra_build_dependencies=[root / "value.h"],
                )
                wp.set_module_options({"extra_build_options": options}, module=consume.module)
                output = wp.empty(1, dtype=wp.int32, device=sys.argv[1])
                wp.launch(consume, dim=1, outputs=[output], device=sys.argv[1])
                print("RESULT", int(output.numpy()[0]))
                """
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["WARP_CACHE_PATH"] = str(root / "cache")
        env["PYTHONPATH"] = str(Path(wp.__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
        for value in (3, 9):
            header.write_text(f"CUDA_CALLABLE int addon_value() {{ return {value}; }}\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(script), str(device)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            test.assertIn(f"RESULT {value}", result.stdout)


devices = get_test_devices()
add_function_test(
    TestExternalDependencies, "test_transitive_dependency_update", test_transitive_dependency_update, devices=devices
)
add_function_test(
    TestExternalDependencies,
    "test_dependency_update_in_new_process",
    test_dependency_update_in_new_process,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
