"""Measure the optional Gaussian propagation policy against original qim3d."""

import os
from statistics import median
from time import perf_counter_ns

import numpy as np

from qim3d import filters
from qim3d.filters import _chunkprocessing as cp


def measure(adapter, lib, src, label):
    src.flags.writeable = False
    out = np.empty_like(src)
    routes = {
        "original": lambda: filters.gaussian(src, 1, output=out),
        "require": lambda: filters.gaussian(src, 1, output=out),
        "standard": lambda: adapter.gaussian_into(lib, src, 1, out),
        "propagate": lambda: adapter.gaussian_into(
            lib, src, 1, out, policy="propagate"
        ),
    }
    os.environ["QIM3D_BACKEND"] = "original"
    expected = routes["original"]().copy()
    tolerance = 1e-6 if src.itemsize == 4 else 1e-10
    times = {key: [] for key in routes}
    for i in range(12):
        for key in reversed(routes) if i % 2 else routes:
            os.environ["QIM3D_BACKEND"] = "original" if key == "original" else "require"
            out.fill(np.nan)
            call = routes[key]
            start = perf_counter_ns()
            actual = call()
            times[key].append((perf_counter_ns() - start) / 1e6)
            assert actual is out
            np.testing.assert_allclose(
                actual, expected, rtol=tolerance, atol=tolerance, strict=True
            )
    control = median(times["original"][2:])
    for key, (first, warm, *samples) in times.items():
        elapsed = median(samples)
        print(
            f"{src.dtype},{label},{key},{first:.3f},{warm:.3f},{elapsed:.3f},{control / elapsed:.2f}"
        )


def main():
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    if not cp._has_buffer_api(adapter):
        raise RuntimeError("The matched whole-array buffer extensions are required")
    print("dtype,input,route,first_ms,warm_ms,median_ms,speedup")
    rng = np.random.default_rng(16)
    for dtype in ("f4", "f8"):
        src = rng.random((64, 96, 128)).astype(dtype)
        measure(adapter, lib, src, "positive")
        measure(adapter, lib, src - 0.5, "mixed-sign")


if __name__ == "__main__":
    main()
