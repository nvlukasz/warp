"""An explicitly borrowed device counter for Warp/Neon interoperability."""

import ctypes

import warp as wp

from . import warp_api


class Int32Counter(ctypes.Structure):
    """Borrow a one-element Warp int32 CUDA allocation for a Neon kernel.

    The descriptor retains its allocation. The caller specifies the launch
    device; a counter must not be shared with kernels on another device.
    """

    _fields_ = [("value", ctypes.c_void_p)]

    def __init__(self, array, *, device):
        target = wp.get_device(device)
        if not isinstance(array, wp.array) or array.dtype != wp.int32:
            raise TypeError("A Neon counter requires a Warp int32 array")
        if array.ndim != 1 or array.shape != (1,) or not array.is_contiguous:
            raise ValueError("A Neon counter requires one contiguous element")
        if not target.is_cuda or array.device != target:
            raise ValueError("A Neon counter must reside on its declared CUDA launch device")
        if not array.ptr:
            raise ValueError("A Neon counter requires an allocated element")
        self.value = array.ptr
        self._owner = array

    @staticmethod
    def register_builtins():
        warp_api.add_type(Int32Counter, native_name="Int32Counter")
        warp_api.add_builtin("neon_increment", input_types={"counter": Int32Counter}, value_type=None)
