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
    "maximum": "cp_v1_maximum_volume_u16",
    "minimum": "cp_v1_minimum_volume_u16",
    "median": "cp_v1_median_volume_u16",
    "gaussian": "cp_v1_gaussian_volume_u16",
    "correlate": "cp_v1_correlate_volume_f32",
}


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def check_filter_result(operation, result, reference):
    """Verify whole results outside timing, including the three-pass Gaussian."""
    import numpy as np

    if operation != "gaussian":
        np.testing.assert_array_equal(result, reference, strict=True)
        return 0
    # UInt16, sigma=1 on all three axes. Widen before subtracting.
    np.testing.assert_allclose(result, reference, rtol=0, atol=3, strict=True)
    return int(np.max(np.abs(np.subtract(result, reference, dtype=np.int32))))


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

    if operation not in ("threshold", "correlate"):
        filtering = getattr(ndimage, operation + "_filter")
        param = 1.0 if operation == "gaussian" else 3

    def call():
        if backend == "direct":
            if operation == "threshold":
                return np.greater(a, 32767, out=out)
            if operation == "correlate":
                return ndimage.correlate(a, weights, mode="constant", output=out)
            return filtering(a, param, output=out)
        if backend == "adapter":
            dst = out if reuse else np.empty(a.shape, dtype=dtype)
            if operation == "threshold":
                return cp.threshold_into(lib, a, 32767, dst)
            if operation == "correlate":
                return cp.correlate_into(lib, a, weights, dst)
            if operation == "gaussian":
                return cp.gaussian_zyx_into(lib, a, param, dst)
            if operation == "median":
                return cp.median_into(lib, a, param // 2, dst, mode="reflect")
            return getattr(cp, operation + "_into")(lib, a, dst)
        if operation == "threshold":
            return threshold(a)
        return getattr(filters, operation)(a, param, output=out)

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
            if calls != 1:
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
        expected = a > 32767 if operation == "threshold" else filtering(a, param)
        error = check_filter_result(operation, result, expected)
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
        if shape in ((32, 64, 64), (64, 96, 128)):
            for operation in ("minimum", "median", "gaussian"):
                for reuse in (False, True):
                    for backend in backends:
                        yield operation, backend, reuse, shape
        if shape == (64, 96, 128):
            for backend in ("direct", "adapter"):
                yield "correlate", backend, True, shape
    # Same voxel count as the first shape but 16 times as many planes.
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
