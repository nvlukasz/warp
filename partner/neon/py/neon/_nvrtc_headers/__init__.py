"""Neon's opt-in NVRTC declaration compatibility headers.

Derived from NVIDIA Jitify (BSD-3-Clause); see LICENSE.txt and README.md.
"""

from pathlib import Path

_NAMES = (
    "algorithm",
    "assert.h",
    "cassert",
    "cfloat",
    "climits",
    "cmath",
    "complex",
    "cstddef",
    "cstdint",
    "cstdio",
    "cstdlib",
    "cstring",
    "ctime",
    "float.h",
    "iostream",
    "istream",
    "iterator",
    "limits",
    "limits.h",
    "math.h",
    "memory.h",
    "mutex",
    "ostream",
    "sstream",
    "stddef.h",
    "stdexcept",
    "stdint.h",
    "stdio.h",
    "stdlib.h",
    "string",
    "string.h",
    "time.h",
    "tuple",
    "type_traits",
    "utility",
    "vector",
)


def virtual_headers():
    """Return the supported declaration subset for Neon device compilation."""
    root = Path(__file__).resolve().parent
    return {name: (root / (name + ".h")).read_text(encoding="utf-8") for name in _NAMES}
