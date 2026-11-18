#pragma once

#include <cstdio>

#include "Neon/domain/details/dGrid/dSpan.h"
#include "../Index_3d.h"
#include "./dIndex.h"

namespace neon_warp
{
using NeonDenseSpan = ::Neon::domain::details::dGrid::dSpan;

// print
CUDA_CALLABLE inline auto neon_print(const NeonDenseSpan& a) -> void
{
    Neon::index_3d dim = a.helpGetDim();
//    printf("NeonDenseSpan(%d, %d, %d, {%d, %d, %d})\n",
//        int(a.helpGetDataView()),
//        a.helpGetZHaloRadius(),
//        a.helpGetZBoundaryRadius(),
//        dim.x, dim.y, dim.z);
}

CUDA_CALLABLE inline auto neon_set(const NeonDenseSpan& span, bool& is_valid)
 -> NeonDenseIdx
{
    NeonDenseIdx index;
    using DummyType = int;
    is_valid = span.template setAndValidate_warp<DummyType>(index);

    return index;
}

CUDA_CALLABLE inline auto neon_set(const NeonDenseSpan& span, int x, int y, int z)
 -> NeonDenseIdx
{
    NeonDenseIdx index;
    span.setAndValidate_warp(index, x,y,z);
    return index;
}


}
