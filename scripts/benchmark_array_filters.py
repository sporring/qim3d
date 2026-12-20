"""Compare the whole-array integration with public functions from original qim3d."""

import argparse
import csv
import os
import runpy
import sys
from functools import partial
from statistics import median
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from qim3d import filters, morphology
from qim3d.filters import _chunkprocessing
from scripts.benchmark_maximum_calls import sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_filters")
    parser.add_argument("original_morphology")
    args = parser.parse_args()
    original = {
        filters: runpy.run_path(args.original_filters),
        morphology: runpy.run_path(args.original_morphology),
    }
    os.environ["QIM3D_BACKEND"] = "require"
    _, lib = _chunkprocessing._load(os.getenv("CHUNKPROCESSING_LIB"))
    if lib is None:
        raise RuntimeError("Matching ChunkProcessing adapter and library required")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["operation", "route", "warm1_us", "warm2_us"]
        + [f"sample{i}_us" for i in range(1, 11)]
    )

    rng = np.random.default_rng(20261220)
    a = rng.integers(65536, size=(64, 96, 128), dtype="u2")
    f = rng.standard_normal(a.shape, dtype="f4")
    a.flags.writeable = f.flags.writeable = False
    cross = ndimage.generate_binary_structure(3, 1)

    def compare(label, module, name, symbol="neighborhood_volume_u16", src=a, **kwargs):
        control = partial(original[module][name], src, **kwargs)
        native = partial(getattr(module, name), src, **kwargs)
        expected = control()
        symbol = "cp_v1_" + symbol
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            got = native()
            spy.assert_called_once()
        np.testing.assert_array_equal(got, expected, strict=True)
        times = sample([("original", control, 1), ("require", native, 1)])
        for route, values in times.items():
            writer.writerow([label, route, *[round(x, 3) for x in values]])
        speedup = median(times["original"][2:]) / median(times["require"][2:])
        print(f"{label} {speedup:.2f}×", file=sys.stderr)

    compare("median-2", filters, "median", size=2)
    compare("maximum-cross", filters, "maximum", footprint=cross)
    compare("opening-cross", morphology, "opening", kernel=cross)
    for mode in ("reflect", "nearest", "constant", "mirror", "wrap"):
        op = "gaussian" if mode == "reflect" else "gaussian_mode"
        compare(
            f"gaussian-{mode}",
            filters,
            "gaussian",
            op + "_volume_u16",
            sigma=1,
            mode=mode,
        )
    compare("sobel", filters, "sobel", "sobel_volume_f32", f)
    for side in (5, 6, 7, 9):
        compare(f"maximum-{side}", filters, "maximum", size=side)
    for side in (3, 7):
        compare(f"opening-{side}", morphology, "opening", kernel=side)
    compare("background-3", filters, "tophat", radius=3)


if __name__ == "__main__":
    main()
