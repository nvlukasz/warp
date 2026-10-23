// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef __CUDACC__
#error "External addon CUDA implementation requires CUDA; use operations_cpu.h for CPU kernels"
#endif

#include "config.h"

namespace example_addon {

__device__ inline float transform(Config config, float value) { return __fmaf_rn(config.scale, value, config.offset); }

}  // namespace example_addon
