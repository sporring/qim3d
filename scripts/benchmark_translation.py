"""Time full translation estimates on the same Float32 inputs, including planning."""

import os
import tracemalloc
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from qim3d.filters import _chunkprocessing as cp
from qim3d.processing import estimate_translation

SHAPES = [(7, 65, 97), (32, 64, 64), (64, 96, 128), (128, 128, 128), (128, 256, 256)]


def compare(lib, shape):
    reference = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    moving = np.roll(reference, (2, -5, 6), axis=(0, 1, 2))
    reference.flags.writeable = moving.flags.writeable = False
    expected = (-2, 5, -6)

    def call(mode):
        os.environ["QIM3D_BACKEND"] = mode
        start = perf_counter()
        actual = estimate_translation(reference, moving)
        elapsed = (perf_counter() - start) * 1000
        if actual != expected:
            raise AssertionError((mode, shape, actual, expected))
        return elapsed

    # Check actual FFT entry outside timing. Two forwards and a consuming inverse.
    with patch.object(lib, "cp_v1_fft_execute", wraps=lib.cp_v1_fft_execute) as execute:
        call("require")
        if [c.args[1] for c in execute.call_args_list] != [0, 0, 2]:
            raise AssertionError("Unexpected FFT dispatch")
    call("original")

    timings = {"original": [], "require": []}
    for i in range(12):
        for mode in reversed(timings) if i % 2 else timings:
            timings[mode].append(call(mode))

    for mode, times in timings.items():
        tracemalloc.start()
        try:
            call(mode)
            peak = tracemalloc.get_traced_memory()[1] / 2**20
        finally:
            tracemalloc.stop()
        print(
            f"{shape} {mode} warm-up {times[0]:.3f}, {times[1]:.3f} ms, "
            f"median {median(times[2:]):.3f} ms, traced peak {peak:.2f} MiB"
        )
    print(
        f"Speedup {median(timings['original'][2:]) / median(timings['require'][2:]):.2f}×",
        flush=True,
    )


if __name__ == "__main__":
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    if lib is None or not hasattr(adapter, "fft_plan"):
        raise RuntimeError("Set up the matching FFT adapter and shared library first")
    for shape in SHAPES:
        compare(lib, shape)
