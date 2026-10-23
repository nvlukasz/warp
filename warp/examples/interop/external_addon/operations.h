// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "config.h"

namespace example_addon {

CUDA_CALLABLE inline float transform(Config config, float value) { return config.scale * value + config.offset; }

}  // namespace example_addon
