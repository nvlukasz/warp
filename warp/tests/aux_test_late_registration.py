# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise first registration after decoration against a shared persistent cache."""

import json
import sys
import types

import warp as wp
import warp.experimental.build

wp.init()
addon = types.ModuleType("late_registration_addon")
preamble = """
namespace late_registration {
CUDA_CALLABLE int read_a(int x) { return x + 10; }
CUDA_CALLABLE int read_b(int x) { return x + 20; }
}
"""
options = wp.ModuleBuildOptions(extra_cpu_preamble=preamble, extra_cuda_preamble=preamble)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": options})
def read(output: wp.array[int]):
    """Call the addon operation registered after this kernel declaration."""
    output[0] = addon.read(1)


addon.read = wp.experimental.build.add_builtin(
    "read", {"x": int}, int, scope=addon, native_name=f"late_registration::read_{sys.argv[1]}"
)
device = wp.get_device(sys.argv[2])
output = wp.empty(1, dtype=int, device=device)
wp.launch(read, dim=1, outputs=[output], device=device)
print("RESULT", json.dumps({"value": int(output.numpy()[0]), "identity": read.module.get_module_identifier()}))
