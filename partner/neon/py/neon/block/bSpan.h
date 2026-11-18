#pragma once

#include <cstdio>

#include "Neon/domain/details/bGrid/bSpan.h"
//#include "Neon/domain/details/dGrid/dSpan.h"

#include "../Index_3d.h"
#include "./bIndex.h"

namespace neon_warp
{
using NeonBlockSpan = ::Neon::domain::details::bGrid::bSpan<Neon::domain::details::bGrid::BlockDefault>;

CUDA_CALLABLE inline auto neon_set(const NeonBlockSpan& span, bool& is_valid)
 -> NeonBlockIdx
{
    NeonBlockIdx index;
    using DummyType = int;
    is_valid = span.setAndValidateGPUDevice(index);

    return index;
}

//CUDA_CALLABLE inline auto neon_set(const NeonBlockSpan& span, int x, int y, int z)
// -> NeonBlockIdx
//{
//    NeonBlockIdx index;
//    span.setAndValidate_warp(index, x,y,z);
//    return index;
//}
}
