# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and test an installed external-addon workflow in a CUDA-free Linux image.

Run with ``uv run tools/ci/test_cpu_external_addon.py`` after installing a C++
compiler, Git, curl, and CA certificates. This deliberately fails on hosts with
CUDA installed: selecting ``device='cpu'`` alone is not this workflow's test.
"""

import argparse
import ctypes
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def require_no_cuda():
    """Reject environments that could conceal an accidental CUDA dependency."""
    if sys.platform != "linux":
        raise RuntimeError("The CUDA-free external addon smoke requires a Linux container")
    if shutil.which("nvcc") or list(Path("/usr/local").glob("cuda*")) or list(Path("/dev").glob("nvidia*")):
        raise RuntimeError("Run this smoke without CUDA toolkits or NVIDIA GPU devices")
    for library in ("libcuda.so.1", "libcudart.so", "libnvrtc.so"):
        try:
            ctypes.CDLL(library)
        except OSError:
            continue
        raise RuntimeError(f"Run this smoke without installed CUDA libraries: found {library}")


class TestInstalledCpuAddon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Import addon bindings before initializing the CPU-only Warp runtime."""
        cls.wp = importlib.import_module("warp")
        # Importing an addon must only declare its bindings and build inputs.
        with mock.patch.object(cls.wp, "init", side_effect=AssertionError("Addon import must not initialize Warp")):
            cls.example = importlib.import_module("warp.examples.interop.example_external_addon")
        cls.wp.init()

    def test_cpu_only_runtime(self):
        """Verify the installed runtime exposes only the CPU device."""
        self.assertTrue(self.wp.is_cpu_available())
        self.assertFalse(self.wp.is_cuda_available())
        self.assertEqual([str(device) for device in self.wp.get_devices()], ["cpu"])
        with self.assertRaisesRegex(RuntimeError, "[Cc][Uu][Dd][Aa]"):
            self.example.run(device="cuda")

    def test_packaged_headers_and_execution(self):
        """Execute the CPU addon using the headers installed with its wheel."""
        options = self.example.build_options()
        self.assertNotEqual(options.cpu_headers, options.cuda_headers)
        for header in options.extra_build_dependencies:
            self.assertTrue(Path(header).is_file(), f"Missing packaged external header: {header}")
        result = self.example.run(device="cpu")
        self.assertEqual(result.tolist(), [1.0, 3.0, 5.0, 7.0])

    def test_addon_owned_host_library(self):
        """Use a compiled host runtime to configure the installed addon."""
        source = Path(self.example.__file__).parent / "external_addon" / "runtime.cpp"
        self.assertTrue(source.is_file(), f"Missing packaged host runtime example: {source}")
        with tempfile.TemporaryDirectory(prefix="warp-addon-host-") as directory:
            library = Path(directory) / "libexample_addon.so"
            subprocess.run(["c++", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
            result = self.example.run(device="cpu", host_library=library)
            self.assertEqual(result.tolist(), [1.0, 4.0, 7.0, 10.0])


def build_and_test(skip_build):
    """Build a CPU-only wheel and validate its isolated installation.

    Args:
        skip_build: Reuse existing CPU-only native libraries instead of rebuilding them.
    """
    root = Path(__file__).resolve().parents[2]
    require_no_cuda()
    with tempfile.TemporaryDirectory(prefix="warp-cpu-external-") as directory:
        work = Path(directory)
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["WARP_CACHE_PATH"] = str(work / "cache")

        def run(*arguments, cwd=root):
            """Run a build or test command with the isolated cache and import environment."""
            subprocess.run(arguments, cwd=cwd, env=environment, check=True)

        if not skip_build:
            run("uv", "run", "build_lib.py", "--no-cuda", "--no-use-libmathdx")
        run("uv", "build", "--wheel", "--out-dir", str(work / "wheels"))
        wheels = list((work / "wheels").glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one CPU smoke wheel, found {wheels}")
        run("uv", "venv", "--python", sys.executable, str(work / "venv"))
        interpreter = work / "venv" / "bin" / "python"
        run("uv", "pip", "install", "--python", str(interpreter), str(wheels[0]))
        # Run outside the source checkout, without an editable install or source
        # PYTHONPATH. The addon headers/runtime must come from the installed wheel.
        run(
            "uv",
            "run",
            "--no-project",
            "--python",
            str(interpreter),
            "python",
            str(Path(__file__).resolve()),
            "--installed",
            cwd=work,
        )
        run(
            "uv",
            "run",
            "--no-project",
            "--python",
            str(interpreter),
            "python",
            "-m",
            "unittest",
            "warp.tests.test_external_build",
            "warp.tests.test_external_dependencies",
            "-v",
            cwd=work,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-build", action="store_true", help="Use existing CPU-only native libraries")
    arguments = parser.parse_args()
    if arguments.installed:
        require_no_cuda()
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        build_and_test(arguments.skip_build)
