"""Public qim3d eager I/O on local stores, comparing original with required native."""

import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
import tifffile
import zarr

import qim3d
from qim3d.io import _storage


def measure(label, data, extension, compression=False, *, raw=False):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / f"source.{extension}"
        os.environ["QIM3D_BACKEND"] = "original"
        if raw:
            # qim3d creates compressed stores by default. Use Python Zarr for raw input.
            a = zarr.create_array(
                source,
                shape=data.shape,
                dtype=data.dtype,
                compressors=None,
                zarr_format=3,
            )
            a[:] = data
        else:
            qim3d.io.save(source, data, compression=compression)
        for task in ("read",) if raw else ("read", "write"):
            times = {"original": [], "require": []}
            for i in range(7):
                for mode in reversed(times) if i % 2 else times:
                    os.environ["QIM3D_BACKEND"] = mode
                    path = root / f"{mode}-{i}.{extension}"
                    start = perf_counter()
                    if task == "read":
                        result = qim3d.io.load(source)
                    else:
                        qim3d.io.save(path, data, compression=compression)
                    times[mode].append(1000 * (perf_counter() - start))
                    if task == "write":
                        if extension == "h5":
                            with h5py.File(path) as f:
                                result = f["dataset"][()]
                        else:
                            result = zarr.load(path)
                    np.testing.assert_array_equal(result, data, strict=True)
                    del result
            original, native = times.values()
            a, b = median(original[2:]), median(native[2:])
            print(
                f"| {label} {task} | {original[1]:.2f} / {native[1]:.2f} | {a:.2f} / {b:.2f} | {a / b:.2f}× |",
                flush=True,
            )


if __name__ == "__main__":
    os.environ["QIM3D_BACKEND"] = "require"
    for name in ("HDF5", "ZARR"):
        if not _storage._binding(name)[1]:
            raise SystemExit(
                f"Install chunkprocessing-{name.lower()} or set CHUNKPROCESSING_{name}_LIB"
            )
    fly = tifffile.imread(
        Path(qim3d.__file__).parent / "examples" / "fly_150x256x256.tif"
    )
    for label, data in (
        ("UInt16", np.arange(64 * 96 * 128, dtype="u2").reshape(64, 96, 128)),
        ("Fly", fly),
    ):
        measure(f"{label} HDF5", data, "h5")
        measure(f"{label} gzip", data, "h5", True)
        measure(f"{label} Zarr", data, "zarr")
        measure(f"{label} raw Zarr", data, "zarr", raw=True)
