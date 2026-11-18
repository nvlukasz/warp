"""Register Neon's isolated public Warp operation handles."""

from .block import bIndex, bPartition, bSpan
from .counter import Int32Counter
from .dataView import DataView
from .dense import dIndex, dPartition, dSpan
from .index_3d import Index_3d
from .multires import mPartition
from .ngh_idx import Ngh_idx


def register_neon_warp_type():

    Index_3d.warp_register_builtins()
    DataView.warp_register_builtins()
    Ngh_idx.warp_register_builtins()
    dIndex.register_builtins()
    dSpan.register_builtins()
    dPartition.register_builtins()
    bIndex.register_builtins()
    bSpan.register_builtins()
    bPartition.register_builtins()
    mPartition.register_builtins()
    Int32Counter.register_builtins()
