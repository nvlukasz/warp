#include <cassert>
#include <type_traits>

#include "Neon/Neon.h"
#include "Neon/domain/Grids.h"
#include "Neon/core/types/vec/vec4d_integer.timp.h"

// Foreign runtimes transport values, not a C++ object's inheritance layout.
using Block = Neon::domain::details::StaticBlockDefault;
using Partition = Neon::domain::details::mGrid::mPartition<float, 0, Block>;
using Transport = Partition::Transport;
static_assert(std::is_standard_layout_v<Transport>);
static_assert(std::is_trivially_copyable_v<Transport>);
static_assert(!std::is_standard_layout_v<Partition>);
static_assert(std::is_trivially_copyable_v<Neon::index_3d>);
static_assert(std::is_trivially_copyable_v<Neon::size_4d>);
static_assert(std::is_trivially_copyable_v<Neon::domain::details::dGrid::dSpan>);
static_assert(std::is_trivially_copyable_v<Neon::domain::details::dGrid::dPartition<float, 0>>);
static_assert(std::is_trivially_copyable_v<Neon::domain::details::bGrid::bPartition<float, 0, Block>>);

int main()
{
    float values[64]{};
    Neon::int32_3d origin(10, 20, 30);
    int refinement = 2;
    int spacing = 4;
    Transport input{};
    input.mMem = values;
    input.mOrigin = &origin;
    input.mCardinality = 1;
    input.mLevel = 1;
    input.mDomainSize = Neon::index_3d(64, 32, 16);
    input.mSetIdx = 3;
    input.mMultiResDiscreteIdxSpacing = 2;
    input.mRefFactors = &refinement;
    input.mSpacing = &spacing;
    auto partition = input.native();
    auto output = partition.transport();
    assert(output.mMem == values);
    assert(output.mOrigin == &origin);
    assert(output.mCardinality == 1);
    assert(output.mDomainSize == input.mDomainSize);
    assert(output.mSetIdx == 3);
    assert(output.mMultiResDiscreteIdxSpacing == 2);
    assert(partition.getLevel() == 1);
    assert(partition.getRefFactor(0) == 2);
    assert(partition.getSpacing(0) == 4);
    Partition::Idx cell;
    cell.mDataBlockIdx = 0;
    cell.mInDataBlockIdx = Neon::int8_3d(1, 1, 1);
    assert(partition.getGlobalIndex(cell) == Neon::index_3d(14, 24, 34));
    partition(cell, 0) = 19.0f;
    assert(input.native()(cell, 0) == 19.0f);
}
