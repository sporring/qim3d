"""Measure the optional Gaussian propagation policy against original qim3d."""

import os
from statistics import median
from time import perf_counter_ns

import numpy as np

from qim3d import filters
from qim3d.filters import _chunkprocessing as cp


def measure(adapter, lib, src, label, *, exceptional=False):
    src.flags.writeable = False
    out = np.empty_like(src)
    routes = {
        "original": lambda: filters.gaussian(src, 1, output=out),
        "require": lambda: filters.gaussian(src, 1, output=out),
        "binding-auto": lambda: adapter.gaussian_into(lib, src, 1, out, policy="auto"),
        "standard": lambda: adapter.gaussian_into(lib, src, 1, out),
        "propagate": lambda: adapter.gaussian_into(
            lib, src, 1, out, policy="propagate"
        ),
    }
    os.environ["QIM3D_BACKEND"] = "original"
    if exceptional:
        # Use the scalar traversal as an exact oracle, including signed zeros.
        del routes["standard"]
        expected = np.empty_like(src)
        adapter.gaussian_into(
            lib,
            src,
            1,
            expected,
            mode=("reflect",) * 3,
            policy="propagate",
            scratch=np.empty(max(src.shape)),
        )
        valid = ~np.isnan(expected)
        if label == "extreme":
            # Pair overflow in the reference implementation is not our target.
            del routes["original"]
    else:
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
            if exceptional and key != "original":
                np.testing.assert_array_equal(np.isnan(actual), ~valid)
                np.testing.assert_array_equal(
                    actual[valid].view("u8"), expected[valid].view("u8")
                )
            else:
                np.testing.assert_allclose(
                    actual, expected, rtol=tolerance, atol=tolerance, strict=True
                )
    control = median(times["original"][2:]) if "original" in times else None
    for key, (first, warm, *samples) in times.items():
        elapsed = median(samples)
        speedup = f"{control / elapsed:.2f}" if control else ""
        print(
            f"{src.dtype},{label},{key},{first:.3f},{warm:.3f},{elapsed:.3f},{speedup}"
        )


def main():
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    if not hasattr(adapter, "_needs_propagation"):
        raise RuntimeError(
            "A matched ChunkProcessing binding with automatic smoothing is required"
        )
    print("dtype,input,route,first_ms,warm_ms,median_ms,speedup")
    rng = np.random.default_rng(16)
    for dtype in ("f4", "f8"):
        src = rng.random((64, 96, 128)).astype(dtype)
        measure(adapter, lib, src, "positive")
        measure(adapter, lib, src - 0.5, "mixed-sign")

    # Match the three upstream Float64 dispatch fixtures.
    normal = np.random.default_rng(42).normal(size=(64, 96, 128))
    measure(adapter, lib, normal, "normal")
    single_nan = normal.copy()
    single_nan[32, 48, 64] = np.nan
    measure(adapter, lib, single_nan, "one_nan", exceptional=True)
    extreme = normal.copy()
    extreme[32, 48, 64] = 0.0
    extreme[20:32, 30:42, 40:52] = np.finfo(np.float64).max
    extreme[32:44, 30:42, 40:52] = -np.finfo(np.float64).max
    measure(adapter, lib, extreme, "extreme", exceptional=True)


if __name__ == "__main__":
    main()
