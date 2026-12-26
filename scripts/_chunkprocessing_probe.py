"""Use public operations and expose the underlying ABI only for instrumentation."""

from qim3d.filters import _chunkprocessing


def selected_abi():
    binding = _chunkprocessing._binding("require", "benchmark")
    return binding, binding._lib
