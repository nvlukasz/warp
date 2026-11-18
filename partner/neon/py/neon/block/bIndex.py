import ctypes
import typing
import neon.index_3d
import warp as wp
from neon import warp_api

class bIndex(ctypes.Structure):
    # bIndex stores an int8 local cell coordinate followed by a uint32 block ID.
    _fields_ = [("mInDataBlockIdx", neon.Ngh_idx), ("mDataBlockIdx", ctypes.c_uint32)]

    def __init__(self, val=None, block=0):
        if val is not None:
            self.mInDataBlockIdx = neon.Ngh_idx(val.x, val.y, val.z)
        self.mDataBlockIdx = block

    @property
    def location(self):
        return neon.Index_3d(self.mInDataBlockIdx.x, self.mInDataBlockIdx.y, self.mInDataBlockIdx.z)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        if index == 0:
            return self.location.x
        if index == 1:
            return self.location.y
        if index == 2:
            return self.location.z
        raise IndexError("Index out of range")

    def __str__(self):
        str = f"({self.location.x}, "
        str += f"{self.location.y}, "
        str += f"{self.location.z})"
        str += "<Index_3d: addr=%ld>" % (ctypes.addressof(self))

        return str

    def __eq__(self, other):
        if not isinstance(other, bIndex):
            return NotImplemented
        return self.location == other.location and self.mDataBlockIdx == other.mDataBlockIdx

    @staticmethod
    def register_builtins():

        # register type
        warp_api.add_type(bIndex, native_name="NeonBlockIdx")

        warp_api.add_builtin(
            "neon_print",
            input_types={"idx":bIndex},
            value_type=None,
            is_differentiable=False,
        )
        for axis in ("x", "y", "z"):
            warp_api.add_builtin(f"neon_get_{axis}", input_types={"idx": bIndex}, value_type=int)
        warp_api.add_builtin("neon_get_block_id", input_types={"idx": bIndex}, value_type=wp.uint32)
