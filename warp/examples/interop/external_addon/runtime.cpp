// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional host runtime, loaded by the Python addon rather than linked into
// generated Warp kernels. Export a C ABI so ctypes does not depend on C++ ABI.
#ifdef _WIN32
#define ADDON_EXPORT __declspec(dllexport)
#else
#define ADDON_EXPORT __attribute__((visibility("default")))
#endif

extern "C" ADDON_EXPORT float example_addon_default_scale() { return 3.0f; }
