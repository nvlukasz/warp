#pragma once
#include "builtin.h"

namespace neon_warp {
struct Int32Counter
{
    int32_t* value;
};

CUDA_CALLABLE inline void neon_increment(const Int32Counter& counter)
{
    wp::atomic_add(counter.value, int32_t(1));
}
}  // namespace neon_warp
