#pragma once

#include "Neon/domain/details/bGrid/bIndex.h"

namespace neon_warp
{

// import types into this namespace
using NeonBlockIdx = ::Neon::domain::details::bGrid::bIndex<Neon::domain::details::bGrid::BlockDefault>;

CUDA_CALLABLE inline auto neon_print(const NeonBlockIdx& a) -> void
{
    printf("neon_print - NeonBlockIdx(%d, %d, %d, %d)\n", a.getDataBlockIdx(),a.getInDataBlockIdx().x,   a.getInDataBlockIdx().y, a.getInDataBlockIdx().z);
}
CUDA_CALLABLE inline auto neon_get_x(const NeonBlockIdx& idx) -> int
{
    return idx.getInDataBlockIdx().x;
}
CUDA_CALLABLE inline auto neon_get_y(const NeonBlockIdx& idx) -> int
{
    return idx.getInDataBlockIdx().y;
}
CUDA_CALLABLE inline auto neon_get_z(const NeonBlockIdx& idx) -> int
{
    return idx.getInDataBlockIdx().z;
}
CUDA_CALLABLE inline auto neon_get_block_id(const NeonBlockIdx& idx) -> uint32_t
{
    return idx.getDataBlockIdx();
}
}
