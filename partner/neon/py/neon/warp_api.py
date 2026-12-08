"""Public Warp bindings and module-scoped compilation inputs for Neon.

Descriptors are non-owning snapshots. Containers retain their fields and backend
until all queued work has completed; raw descriptors must not outlive their owner.
"""

from pathlib import Path

import warp as wp
import warp.experimental.build

from . import ops
from ._nvrtc_headers import virtual_headers


def add_type(ctype, *, native_name):
    """Register a checked POD transport value with explicit snapshot semantics."""
    return wp.experimental.build.add_native_type(ctype, native_name=f"neon_warp::{native_name}", initializer="bytes")


def add_builtin(name, *, input_types, value_type, is_differentiable=False, doc=""):
    """Expose a native operation in Neon's ordinary Python binding module."""
    if is_differentiable:
        raise ValueError("Neon external operations do not define Warp adjoints")
    input_types = dict(input_types)
    for parameter, dtype in input_types.items():
        if parameter in ("is_valid", "isValid") or (name == "neon_init" and parameter == "idx"):
            input_types[parameter] = wp.ref[dtype]
    function = wp.experimental.build.add_builtin(
        name,
        input_types,
        value_type,
        native_name=f"neon_warp::{name}",
        module=ops,
        doc=doc,
    )
    setattr(ops, name, function)
    return function


def build_options():
    """Return independent, content-hashed native compilation requirements."""
    root = Path(__file__).resolve().parent
    headers = (
        "counter.h",
        "Index_3d.h",
        "dDataView.h",
        "ngh_idx.h",
        "dense/dSpan.h",
        "dense/dPartition.h",
        "dense/dIndex.h",
        "block/bSpan.h",
        "block/bPartition.h",
        "block/bIndex.h",
        "multires/mPartition.h",
    )
    preamble = "#define NEON_WARP_COMPILATION\n" + "\n".join(f'#include "{root / header}"' for header in headers)
    # Symlinked source distributions and wheels both expose Neon headers here.
    dependencies = [str(root / header) for header in headers]
    for tree in ("core", "domain", "sys", "set"):
        dependencies.extend(str(p) for p in sorted((root / "Neon" / tree).rglob("*.h")))
    return wp.ModuleBuildOptions(
        extra_cuda_include_dirs=[str(root)],
        extra_cuda_preamble=preamble,
        extra_cuda_headers=virtual_headers(),
        extra_build_dependencies=dependencies,
    )


def configure(module):
    """Apply or refresh Neon build requirements in a participating Warp module."""
    wp.set_module_build_options(build_options(), key=__name__, module=module)
    wp.set_module_options({"enable_backward": False}, module=module)
