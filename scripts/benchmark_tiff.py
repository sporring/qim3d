"""Time public TIFF I/O against original qim3d on a warm local filesystem."""

import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tifffile

import qim3d
from qim3d.io import _storage


def measure(case, data, source=None, *, stack=False, compression=False):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        options = dict(compression=compression, basename="slice" if stack else None)
        if source is None:
            source = root / ("input" if stack else "input.tif")
            os.environ["QIM3D_BACKEND"] = "original"
            qim3d.io.save(source, data, **options)
        for task in ("read",) if case == "PackBits" else ("read", "write"):
            times = {"original": [], "require": []}
            for i in range(9):
                for mode in reversed(times) if i % 2 else times:
                    os.environ["QIM3D_BACKEND"] = mode
                    path = root / (f"{mode}-{i}" + ("" if stack else ".tif"))
                    start = perf_counter()
                    if task == "read":
                        result = qim3d.io.load(source, contains=options["basename"])
                    else:
                        qim3d.io.save(path, data, **options)
                    times[mode].append(1000 * (perf_counter() - start))
                    if task == "write":
                        result = tifffile.imread(
                            sorted(path.glob("*.tif")) if stack else path
                        )
                    np.testing.assert_array_equal(result, data, strict=True)
                    del result
            original, native = times.values()
            a, b = median(original[2:]), median(native[2:])
            print(
                f"{case} {task} | {original[1]:.2f} / {native[1]:.2f} | {a:.2f} / {b:.2f} | {a / b:.2f}×",
                flush=True,
            )


if __name__ == "__main__":
    os.environ["QIM3D_BACKEND"] = "require"
    if not _storage._binding("TIFF")[1]:
        raise SystemExit("Install chunkprocessing-tiff or set CHUNKPROCESSING_TIFF_LIB")
    examples = Path(qim3d.__file__).parent / "examples"
    fly = examples / "fly_150x256x256.tif"
    fibers = examples / "fibers_150x150x150.tif"
    volume = tifffile.imread(fly)
    print("Workload | Warm-up ms | Median ms | Speedup")
    measure("Fly", volume, fly)
    measure("PackBits", tifffile.imread(fibers), fibers)
    measure("Directory", volume[:32], stack=True)
    measure("Deflate", volume, compression=True)
    for name, shape in (
        ("Plane", (2048, 2048)),
        ("Volume", (64, 256, 256)),
        ("Large", (24, 1024, 1024)),
    ):
        measure(name, np.arange(np.prod(shape), dtype=np.uint16).reshape(shape))
