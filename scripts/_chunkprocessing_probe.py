"""Access the selected ABI for call counts, pointer checks and direct timings."""

import os

from qim3d.filters import _chunkprocessing


def selected_abi():
    adapter, selected = _chunkprocessing._load(os.getenv("CHUNKPROCESSING_LIB"))
    if getattr(adapter, "API_REVISION", None) == 1:
        return adapter._native, selected._lib
    return adapter, selected
