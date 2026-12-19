"""Opt-in resident CPU experiment. Run as a module from the checkout on macOS/Linux."""

import json
import os
import resource
import subprocess
import sys
import tracemalloc
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

SHAPES = [(32, 64, 64), (64, 96, 128), (31, 65, 97), (128, 256, 256), (256, 512, 512)]
SEED = 20261219
SYMBOLS = {
    "threshold": "cp_v1_threshold",
    "maximum": "cp_v1_maximum_u16",
    "correlate": "cp_v1_convolve",
}


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def measure(operation, backend, reuse, shape):
    start = perf_counter_ns()
    import numpy as np
    from scipy import ndimage

    from qim3d import filters
    from qim3d.filters import _chunkprocessing

    imports = elapsed(start)
    native = backend in ("adapter", "require")
    os.environ["QIM3D_BACKEND"] = "require" if native else "original"
    setup = 0
    if native:
        start = perf_counter_ns()
        cp, lib = _chunkprocessing._load(os.environ["CHUNKPROCESSING_LIB"])
        if lib is None:
            raise RuntimeError("ChunkProcessing unavailable")
        setup = elapsed(start)

    rng = np.random.default_rng(SEED)
    depth = shape[0]
    if operation == "correlate":
        a = rng.uniform(-1, 1, shape).astype(np.float32)
        taps = np.random.default_rng(SEED + 3).uniform(-1, 1, (3, 3, 3))
        weights = (taps / np.abs(taps).sum()).astype(np.float32)
    else:
        a = rng.integers(65536, size=shape, dtype=np.uint16)
        a.flat[:3] = [0, 32767, 65535]
    a.flags.writeable = False
    dtype = np.bool_ if operation == "threshold" else a.dtype
    out = np.empty(shape, dtype=dtype) if reuse else None
    if reuse:
        out.fill(0)
    threshold = filters.Threshold(32767)

    def call():
        if operation == "threshold":
            if backend == "direct":
                return np.greater(a, 32767, out=out)
            if backend == "adapter":
                return cp.threshold(lib, a, 32767, out)
            return threshold(a)
        if operation == "maximum":
            if backend == "direct":
                return ndimage.maximum_filter(a, 3, output=out)
            if backend == "adapter":
                return cp.maximum(lib, a, 3, output=out)
            return filters.maximum(a, 3, output=out)
        if backend == "direct":
            return ndimage.correlate(a, weights, mode="constant", output=out)
        for z in range(depth):
            window = [(i, a[i]) for i in range(max(z - 1, 0), min(z + 2, depth))]
            plane = out[z]
            if (
                cp.convolve_plane_into(lib, depth, z, window, weights, plane)
                is not plane
            ):
                raise RuntimeError("No direct convolution output")
        return out

    baseline = peak_rss()
    times = []
    for _ in range(10):
        start = perf_counter_ns()
        result = call()
        times.append(elapsed(start))
        if result is NotImplemented or (reuse and result is not out):
            raise RuntimeError("Fallback or wrong destination")
        del result
    rss = peak_rss()

    # Separate probes keep allocation tracing, ABI counting and reference
    # storage out of both timing and process high-water measurements.
    tracemalloc.start()
    result = call()
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    calls = 0
    if native:
        symbol = SYMBOLS[operation]
        del result
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            result = call()
            calls = spy.call_count
            if calls != (1 if operation == "threshold" else depth):
                raise RuntimeError(f"Unexpected native call count {calls}")
    if operation == "correlate":
        reference = ndimage.correlate(a, weights, mode="constant", output=np.float64)
        if result.dtype != np.float32:
            raise TypeError(result.dtype)
        np.testing.assert_allclose(
            result, reference, rtol=1e-6, atol=1e-6, equal_nan=False
        )
        error = float(np.max(np.abs(result - reference)))
    else:
        expected = (
            a > 32767 if operation == "threshold" else ndimage.maximum_filter(a, 3)
        )
        np.testing.assert_array_equal(result, expected, strict=True)
        error = 0
    descriptors = None
    if backend == "adapter" and operation == "maximum" and reuse:
        # Diagnostic only. Includes validation, descriptor writes and a
        # Python no-op in place of each ctypes call. No kernel work.
        samples = []
        with patch.object(lib, symbol, lambda *args: 0):
            for _ in range(25):
                start = perf_counter_ns()
                call()
                samples.append(elapsed(start))
        descriptors = median(samples)
    steady = median(times[3:])
    return dict(
        operation=operation,
        backend=backend,
        reuse=reuse,
        shape=shape,
        import_ms=imports,
        load_ms=setup,
        samples_ms=times,
        median_ms=steady,
        mvox_s=a.size / steady / 1000,
        rss_mib=rss,
        rss_before_mib=baseline,
        traced_bytes=traced,
        calls=calls,
        max_error=error,
        descriptors_ms=descriptors,
    )


def cases():
    for shape in SHAPES:
        backends = ("direct", "original", "require", "adapter")
        for backend in backends:
            yield "threshold", backend, False, shape
        for backend in ("direct", "adapter"):
            yield "threshold", backend, True, shape
        for reuse in (False, True):
            for backend in backends:
                yield "maximum", backend, reuse, shape
        if shape == (64, 96, 128):
            for backend in ("direct", "adapter"):
                yield "correlate", backend, True, shape
    # Same voxel count as the first shape but 16 times as many ABI calls.
    for backend in ("direct", "original", "require", "adapter"):
        yield "maximum", backend, True, (512, 16, 16)
    # Check the marginal threshold result with alternating launch order.
    for backend in (
        "require",
        "original",
        "original",
        "require",
        "require",
        "original",
    ):
        yield "threshold", backend, False, (256, 512, 512)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(*json.loads(sys.argv[1]))))
    else:
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[name] = "1"
        for case in cases():
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.benchmark_chunkprocessing",
                    json.dumps(case),
                ],
                check=True,
            )
