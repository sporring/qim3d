"""Measure dense maximum and isolate Python call overhead on macOS/Linux."""

import csv
import ctypes
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from timeit import Timer
from unittest.mock import patch

import numpy as np
from benchmarks.maximum_batch import planes

from qim3d import filters
from qim3d.filters import _chunkprocessing
from scripts.benchmark_chunkprocessing import SEED, SHAPES

VOLUME = "cp_v1_maximum_volume_u16"
PLANE = "cp_v1_maximum_u16"

# The same header checks both signatures. PyDLL keeps the GIL as in the adapter.
NOOP = """
#include "chunkprocessing.h"
int32_t cp_v1_maximum_volume_u16(uint64_t d, uint64_t h, uint64_t w,
    const uint16_t *src, uint64_t n, uint16_t *dst, uint64_t m) { return CP_OK; }
int32_t cp_v1_maximum_u16(uint64_t d, uint64_t h, uint64_t w, uint64_t z,
    const cp_plane_u16 *planes, uint64_t n, uint16_t *dst, uint64_t m) { return CP_OK; }
"""


def build_noop(cp, lib, directory):
    include = (
        Path(cp.__file__).resolve().parents[2] / "crates/chunkprocessing-ffi/include"
    )
    path = Path(directory) / "noop.so"
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        ["cc", "-O2", link, "-fPIC", "-I", include, "-o", path, "-xc", "-"],
        input=NOOP,
        text=True,
        check=True,
    )
    noop = ctypes.PyDLL(str(path))
    for name in (VOLUME, PLANE):
        fn = getattr(noop, name)
        fn.argtypes = getattr(lib, name).argtypes
        fn.restype = getattr(lib, name).restype
    return noop


def sample(routes):
    # Alternate order within the same process, excluding two warm-up rounds.
    timers = [(name, Timer(call), count) for name, call, count in routes]
    times = {name: [] for name, _, _ in routes}
    for i in range(12):
        for name, timer, count in timers[:: (-1 if i % 2 else 1)]:
            times[name].append(timer.timeit(count) * 1e6 / count)
    return times


def measure(shape, original, cp, lib, noop):
    a = np.random.default_rng(SEED).integers(65536, size=shape, dtype=np.uint16)
    a.flat[:3] = [0, 32767, 65535]
    a.flags.writeable = False
    dst = np.zeros_like(a)

    def verify():
        expected = original(a, 3)
        np.testing.assert_array_equal(filters.maximum(a, 3), expected, strict=True)
        for call in (
            lambda: planes(lib, a, dst),
            lambda: filters.maximum(a, 3, output=dst),
        ):
            dst.fill(0)
            call()
            np.testing.assert_array_equal(dst, expected, strict=True)

    with (
        patch.object(lib, VOLUME, wraps=getattr(lib, VOLUME)) as batch,
        patch.object(lib, PLANE, wraps=getattr(lib, PLANE)) as single,
    ):
        verify()
        if batch.call_count != 2 or single.call_count != len(a):
            raise RuntimeError("Unexpected maximum dispatch")

    real = [
        ("original", lambda: original(a, 3), 1),
        ("batch", lambda: filters.maximum(a, 3), 1),
        ("planes_out", lambda: planes(lib, a, dst), 1),
        ("batch_out", lambda: filters.maximum(a, 3, output=dst), 1),
    ]
    times = sample(real)
    verify()

    # Precompute addresses for the ctypes-only control. No mocked timing calls.
    args = (*shape, a.ctypes.data, a.size, dst.ctypes.data, dst.size)
    with (
        patch.object(lib, VOLUME, getattr(noop, VOLUME)) as raw,
        patch.object(lib, PLANE, getattr(noop, PLANE)),
    ):
        controls = [
            ("ctypes_noop", lambda: raw(*args), 2000),
            ("adapter_noop", lambda: cp.maximum(lib, a, 3, output=dst), 1000),
            ("qim3d_noop", lambda: filters.maximum(a, 3, output=dst), 1000),
            ("planes_noop", lambda: planes(lib, a, dst), max(1, 2000 // len(a))),
        ]
        times.update(sample(controls))
    for name, _, count in real + controls:
        values = times[name]
        yield ["x".join(map(str, shape)), name, count, median(values[2:]), *values]


if __name__ == "__main__":
    os.environ["QIM3D_BACKEND"] = "require"
    original = runpy.run_path(sys.argv[1])["maximum"]
    cp, lib = _chunkprocessing._load(os.environ["CHUNKPROCESSING_LIB"])
    if not hasattr(lib, VOLUME):
        raise RuntimeError("Expected the matching batched ChunkProcessing release")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "shape",
            "route",
            "calls_per_round",
            "median_us",
            "warm1_us",
            "warm2_us",
            *[f"run{i + 1}_us" for i in range(10)],
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        noop = build_noop(cp, lib, directory)
        for shape in [*SHAPES, (512, 16, 16)]:
            writer.writerows(measure(shape, original, cp, lib, noop))
            sys.stdout.flush()
