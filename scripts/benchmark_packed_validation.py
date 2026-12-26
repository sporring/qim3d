"""Measure the two-intensity check separately from watershed and local thickness."""

import os
import tracemalloc
from statistics import median
from time import perf_counter_ns

import numpy as np

from qim3d.filters import _chunkprocessing as cp


def measure(a, expected):
    samples = {"original": [], "require": []}
    for i in range(13):
        for mode in samples if i % 2 else reversed(samples):
            os.environ["QIM3D_BACKEND"] = mode
            start = perf_counter_ns()
            actual = cp.has_at_most_two_values(a)
            elapsed = (perf_counter_ns() - start) / 1e6
            assert actual == expected
            if i >= 2:
                samples[mode].append(elapsed)

    peaks = []
    for mode in samples:
        os.environ["QIM3D_BACKEND"] = mode
        tracemalloc.start()
        actual = cp.has_at_most_two_values(a)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert actual == expected
    before, after = map(median, samples.values())
    shape = "x".join(map(str, a.shape))
    print(
        f"{shape},{expected},{before:.5f},{after:.5f},{before / after:.2f},"
        f"{peaks[0]},{peaks[1]}"
    )


if __name__ == "__main__":
    print("shape,binary,original_ms,packed_ms,speedup,original_peak_B,packed_peak_B")
    for shape in (
        (32, 128),
        (64, 128),
        (128, 128),
        (32, 64, 64),
        (64, 96, 128),
        (31, 65, 97),
        (128, 256, 256),
    ):
        src = np.random.default_rng(42).integers(0, 2, shape, dtype="u2") * 65535
        measure(src, True)
        src.flat[-1] = 45
        measure(src, False)
