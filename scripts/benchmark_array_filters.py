"""Compare the whole-array integration with public functions from original qim3d."""

import argparse
import csv
import io
import os
import runpy
import sys
import tracemalloc
from contextlib import redirect_stdout
from functools import partial
from statistics import median
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from qim3d import filters, morphology
from qim3d.filters import _chunkprocessing
from scripts._chunkprocessing_probe import selected_abi
from scripts.benchmark_maximum_calls import sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_filters")
    parser.add_argument("original_morphology")
    parser.add_argument("--original-tensor")
    parser.add_argument(
        "--mixed", action="store_true", help="Require mixed Gaussian kernels"
    )
    args = parser.parse_args()
    original = {
        filters: runpy.run_path(args.original_filters),
        morphology: runpy.run_path(args.original_morphology),
    }
    os.environ["QIM3D_BACKEND"] = "require"
    adapter, lib = selected_abi()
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

    def measure(label, control, native, symbol, *, tensor=False):
        expected = control()
        symbol = "cp_v1_" + symbol
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            got = native()
            spy.assert_called_once()
        if tensor:
            np.testing.assert_allclose(
                got[0], expected[0], atol=1e-10, rtol=1e-10, strict=True
            )
            dots = np.sum(got[1] * expected[1], axis=0)
            np.testing.assert_allclose(np.abs(dots), 1, atol=1e-7, rtol=0)
        elif label.startswith("gaussian-u16-"):
            tol = 1e-6 if got.dtype == np.float32 else 1e-10
            np.testing.assert_allclose(got, expected, atol=tol, rtol=tol, strict=True)
        else:
            np.testing.assert_array_equal(got, expected, strict=True)
        del expected, got
        times = sample([("original", control, 1), ("require", native, 1)])
        for route, values in times.items():
            writer.writerow([label, route, *[round(x, 3) for x in values]])
        speedup = median(times["original"][2:]) / median(times["require"][2:])
        print(f"{label} {speedup:.2f}×", file=sys.stderr)
        if tensor:
            for fn in (control, native):
                tracemalloc.start()
                try:
                    fn()
                    print(
                        f"{tracemalloc.get_traced_memory()[1] / 2**20:.2f} MiB peak",
                        file=sys.stderr,
                    )
                finally:
                    tracemalloc.stop()

    def compare(label, module, name, symbol="neighborhood_volume_u16", src=a, **kwargs):
        control = partial(original[module][name], src, **kwargs)
        native = partial(getattr(module, name), src, **kwargs)
        measure(label, control, native, symbol)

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
    if args.mixed:
        for dtype, kind in [(np.float32, "f32"), (np.float64, "f64")]:
            compare(
                f"gaussian-u16-{kind}",
                filters,
                "gaussian",
                f"gaussian_lines_u16_{kind}",
                sigma=1,
                output=dtype,
            )
    compare("sobel", filters, "sobel", "sobel_volume_f32", f)
    if _chunkprocessing._has_round_two(adapter):
        # Keep the reference sum of squares in range for the widened profile.
        compare("sobel-u16-wide", filters, "sobel", "sobel_wide_volume_u16", a % 8)
    else:
        compare("sobel-u16", filters, "sobel", "sobel_volume_u16")
    for side in (5, 6, 7, 9):
        compare(
            f"maximum-{side}", filters, "maximum", "rectangle_volume_u16", size=side
        )
    for side in (3, 7):
        symbol = "rectangle_volume_u16" if side > 3 else "neighborhood_volume_u16"
        compare(f"opening-{side}", morphology, "opening", symbol, kernel=side)
    compare("background-3", filters, "tophat", radius=3)

    if args.original_tensor:
        from qim3d.processing import structure_tensor

        original_tensor = runpy.run_path(args.original_tensor)["structure_tensor"]
        volume = rng.standard_normal((48, 64, 96))
        volume.flags.writeable = False
        # Both wrappers print progress. Keep stdout reserved for the CSV.
        with redirect_stdout(io.StringIO()):
            measure(
                "tensor",
                partial(original_tensor, volume),
                partial(structure_tensor, volume),
                "analysis_volume_f64",
                tensor=True,
            )


if __name__ == "__main__":
    main()
