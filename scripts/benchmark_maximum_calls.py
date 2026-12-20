"""Measure maximum call overhead or compare all five filters with original qim3d."""

import argparse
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

from qim3d import filters
from qim3d.filters import _chunkprocessing
from scripts.benchmark_chunkprocessing import SEED, SHAPES, SYMBOLS, check_filter_result

VOLUME = "cp_v1_maximum_volume_u16"

# Compile against the current header and release the GIL as in the binding.
NOOP = """
#include "chunkprocessing.h"
int32_t cp_v1_maximum_volume_u16(uint64_t d, uint64_t h, uint64_t w,
    const uint16_t *src, uint64_t n, uint16_t *dst, uint64_t m) { return CP_OK; }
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
    fn = getattr(ctypes.CDLL(str(path)), VOLUME)
    fn.argtypes = getattr(lib, VOLUME).argtypes
    fn.restype = getattr(lib, VOLUME).restype
    return fn


def sample(routes):
    # Alternate order within the same process, excluding two warm-up rounds.
    timers = [(name, Timer(call), count) for name, call, count in routes]
    times = {name: [] for name, _, _ in routes}
    for i in range(12):
        for name, timer, count in timers[:: (-1 if i % 2 else 1)]:
            times[name].append(timer.timeit(count) * 1e6 / count)
    return times


def compare_filters(original, lib):
    a = np.random.default_rng(SEED).integers(65536, size=(64, 96, 128), dtype=np.uint16)
    a.flat[:3] = [0, 32767, 65535]
    a.flags.writeable = False

    def route(fn, name):
        if name == "threshold":
            op = fn(32767)
            return lambda: op(a)
        param = 1.0 if name == "gaussian" else 3
        return lambda: fn(a, param)

    for name in ("threshold", "maximum", "minimum", "median", "gaussian"):
        key = "Threshold" if name == "threshold" else name
        control = route(original[key], name)
        native = route(getattr(filters, key), name)
        symbol = SYMBOLS[name]
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            error = check_filter_result(name, native(), control())
            spy.assert_called_once()
        count = 50 if name == "threshold" else 1
        times = sample([("original", control, count), ("require", native, count)])
        error = max(error, check_filter_result(name, native(), control()))
        if error:
            print(f"{name} maximum absolute difference {error}", file=sys.stderr)
        for backend, values in times.items():
            yield [name, backend, count, median(values[2:]), *values]


def measure(shape, original, cp, lib, noop):
    a = np.random.default_rng(SEED).integers(65536, size=shape, dtype=np.uint16)
    a.flat[:3] = [0, 32767, 65535]
    a.flags.writeable = False
    dst = np.zeros_like(a)

    def verify():
        expected = original(a, 3)
        np.testing.assert_array_equal(filters.maximum(a, 3), expected, strict=True)
        for call in (
            lambda: cp.maximum_into(lib, a, dst),
            lambda: filters.maximum(a, 3, output=dst),
        ):
            dst.fill(0)
            if call() is not dst:
                raise RuntimeError("Unexpected destination")
            np.testing.assert_array_equal(dst, expected, strict=True)

    with patch.object(lib, VOLUME, wraps=getattr(lib, VOLUME)) as batch:
        verify()
        if batch.call_count != 3:
            raise RuntimeError("Unexpected maximum dispatch")

    real = [
        ("original", lambda: original(a, 3), 1),
        ("batch", lambda: filters.maximum(a, 3), 1),
        ("adapter_out", lambda: cp.maximum_into(lib, a, dst), 1),
        ("batch_out", lambda: filters.maximum(a, 3, output=dst), 1),
    ]
    times = sample(real)
    verify()

    # Precompute addresses for the ctypes-only control. No mocked timing calls.
    args = (*shape, a.ctypes.data, a.size, dst.ctypes.data, dst.size)
    with patch.object(lib, VOLUME, noop) as raw:
        controls = [
            ("ctypes_noop", lambda: raw(*args), 2000),
            ("adapter_noop", lambda: cp.maximum_into(lib, a, dst), 1000),
            ("qim3d_noop", lambda: filters.maximum(a, 3, output=dst), 1000),
        ]
        times.update(sample(controls))
    for name, _, count in real + controls:
        values = times[name]
        yield ["x".join(map(str, shape)), name, count, median(values[2:]), *values]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", help="Path to the unmodified filter module")
    parser.add_argument(
        "--filters", action="store_true", help="Compare all five filters"
    )
    args = parser.parse_args()
    os.environ["QIM3D_BACKEND"] = "require"
    original = runpy.run_path(args.original)
    cp, lib = _chunkprocessing._load(os.environ["CHUNKPROCESSING_LIB"])
    if not hasattr(lib, VOLUME):
        raise RuntimeError("Expected the matching batched ChunkProcessing release")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "operation" if args.filters else "shape",
            "backend" if args.filters else "route",
            "calls_per_round",
            "median_us",
            "warm1_us",
            "warm2_us",
            *[f"run{i + 1}_us" for i in range(10)],
        ]
    )
    if args.filters:
        writer.writerows(compare_filters(original, lib))
    else:
        with tempfile.TemporaryDirectory() as directory:
            noop = build_noop(cp, lib, directory)
            for shape in [*SHAPES, (512, 16, 16)]:
                writer.writerows(measure(shape, original["maximum"], cp, lib, noop))
                sys.stdout.flush()
