"""Measure public qim3d calls relative to the original source files."""

import argparse
import os
import runpy
import tracemalloc
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from qim3d import filters, morphology, operations, segmentation
from qim3d.filters import _chunkprocessing as cp
from qim3d.utils._misc import downscale_img
from scripts.benchmark_maximum_calls import sample


def peak(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "original", type=Path, help="directory with original qim3d modules"
    )
    parser.add_argument(
        "--extensions",
        action="store_true",
        help="Benchmark the matched extensions only",
    )
    parser.add_argument(
        "--round-two", action="store_true", help="Benchmark whole-array revision 2"
    )
    parser.add_argument(
        "--integer64", action="store_true", help="Benchmark exact 64-bit pixel paths"
    )
    args = parser.parse_args()

    def original(module, name):
        return runpy.run_path(str(args.original / f"_{module}.py"))[name]

    os.environ["QIM3D_BACKEND"] = "require"
    _, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    rng = np.random.default_rng(20261220)
    a = rng.integers(65536, size=(64, 96, 128), dtype="u2")
    f = rng.random(a.shape, dtype="f4")
    mask = np.zeros(a.shape, bool)
    for z in range(2, 60, 10):
        for y in range(2, 92, 12):
            for x in range(2, 124, 12):
                mask[z : z + 5, y : y + 7, x : x + 7] = True
    mask.flags.writeable = a.flags.writeable = f.flags.writeable = False

    def compare(label, control, native, *symbols, tol=0):
        expected = control()
        with ExitStack() as stack:
            for name in symbols:
                symbol = "cp_v1_" + name
                spy = stack.enter_context(
                    patch.object(lib, symbol, wraps=getattr(lib, symbol))
                )
                stack.callback(spy.assert_called_once)
            actual = native()
        if isinstance(expected, list):
            assert actual == expected
        else:
            if isinstance(expected, tuple):
                assert actual[1] == expected[1]
                actual, expected = actual[0], expected[0]
            if tol:
                np.testing.assert_allclose(
                    actual, expected, rtol=tol, atol=tol, strict=True
                )
            else:
                np.testing.assert_array_equal(actual, expected, strict=True)
        timings = sample([("original", control, 1), ("native", native, 1)])
        old, new = timings["original"], timings["native"]
        speedup = median(old[2:]) / median(new[2:])
        print(
            f"{label} {speedup:.2f}×  peak MiB {peak(control):.2f}/{peak(native):.2f}  "
            f"warm-up ratios {old[0] / new[0]:.2f}/{old[1] / new[1]:.2f}",
            flush=True,
        )

    if args.integer64:
        # Use values also representable by the historical floating intermediates.
        old_threshold = original("common_filter_methods", "Threshold")(32768)
        new_threshold = filters.Threshold(32768)
        old_slice = original("slicing_operations", "get_random_slice")
        old_cc = original("connected_components", "connected_components")
        for dtype, kind in [(np.int64, "i64"), (np.uint64, "u64")]:
            src = a.astype(dtype)
            objects = mask.astype(dtype)
            src.flags.writeable = objects.flags.writeable = False
            compare(
                f"threshold {kind}",
                lambda: old_threshold(src),
                lambda: new_threshold(src),
                f"threshold_array_{kind}",
            )
            for name in ("minimum", "maximum", "median"):
                old = original("common_filter_methods", name)
                new = getattr(filters, name)
                compare(
                    f"{name} {kind}",
                    lambda: old(src, 3),
                    lambda: new(src, 3),
                    f"{name}_volume_{kind}",
                )
            compare(
                f"label {kind}",
                lambda: old_cc(objects).labels,
                lambda: segmentation.connected_components(objects).labels,
                f"label_{kind}",
            )
            compare(
                f"slice {kind}",
                lambda: old_slice(src, 96, 128, seed=42),
                lambda: operations.get_random_slice(src, 96, 128, seed=42),
                f"sample_{kind}",
            )
        return

    if args.round_two:
        u32 = rng.integers(2**32, size=a.shape, dtype="u4")
        ramp = a % 8  # Squared gradients fit UInt16 in the original implementation.
        u32.flags.writeable = ramp.flags.writeable = False
        for name, src, options, kernel, tol in [
            (
                "maximum",
                u32,
                dict(size=3, output=np.float32),
                "extrema_volume_u32_f32",
                0,
            ),
            (
                "minimum",
                a,
                dict(size=(4, 3), axes=(2, 0), mode=("wrap", "constant"), cval=7),
                "rectangle_volume_u16",
                0,
            ),
            ("median", a, dict(size=3, output=np.float32), "median_volume_u16_f32", 0),
            (
                "gaussian",
                u32,
                dict(sigma=1, output=np.float32),
                "gaussian_lines_u32_f32",
                2e-5,
            ),
            (
                "gaussian",
                a,
                dict(sigma=1, order=(0, 0, 1), output=np.float64),
                "derivative_volume_u16_f64",
                1e-10,
            ),
            (
                "gaussian",
                f,
                dict(sigma=1, order=(0, 0, 6)),
                "derivative_volume_f32",
                2e-5,
            ),
            ("sobel", ramp, {}, "sobel_wide_volume_u16", 0),
        ]:
            old = original("common_filter_methods", name)
            new = getattr(filters, name)
            compare(
                kernel,
                lambda: old(src, **options),
                lambda: new(src, **options),
                kernel,
                tol=tol,
            )
        stretch = original("volume_operations", "stretch")
        compare(
            "cubic stretch",
            lambda: stretch(a, x_stretch=4, order=3),
            lambda: operations.stretch(a, x_stretch=4, order=3),
            "spline_u16",
        )
        watershed = original("common_segmentation_methods", "watershed")
        compare(
            "YX watershed",
            lambda: watershed(mask[3], 1),
            lambda: segmentation.watershed(mask[3], 1),
            "edt_u8",
            "label_u8",
        )
        return

    if args.extensions:
        shear = original("volume_operations", "shear3d")
        compare(
            "shear3d",
            lambda: shear(a, x_shift_z=4),
            lambda: operations.shear3d(a, x_shift_z=4),
            "sample_u16",
        )
        gaussian = original("common_filter_methods", "gaussian")
        for order in [(0, 1, 1), (0, 0, 2)]:
            compare(
                f"Gaussian {order}",
                lambda: gaussian(f, 1, order=order),
                lambda: filters.gaussian(f, 1, order=order),
                "derivative_volume_f32",
                tol=2e-5,
            )
        heights = np.arange(27).reshape(3, 3, 3) / 32
        for name in ("erode", "opening"):
            old = original("common_morphologies", name)
            new = getattr(morphology, name)
            compare(
                f"non-flat {name}",
                lambda: old(f, 3, structure=heights),
                lambda: new(f, 3, structure=heights),
                "structured_volume_f32",
                tol=2e-5,
            )
        for name, kwargs in [
            ("stretch", dict(x_stretch=4)),
            ("curve_warp", dict(x_amp=3, y_amp=2)),
        ]:
            old = original("volume_operations", name)
            new = getattr(operations, name)
            compare(
                f"cubic {name}",
                lambda: old(f, order=3, **kwargs),
                lambda: new(f, order=3, **kwargs),
                "spline_f32",
                tol=2e-5,
            )
        return

    old_cc = original("connected_components", "connected_components")
    for conn in (1, 2, 3):
        compare(
            f"connectivity {conn}",
            lambda: old_cc(mask, conn).labels,
            lambda: segmentation.connected_components(mask, conn).labels,
            "label_u8",
        )
    before = old_cc(mask)
    after = segmentation.connected_components(mask)
    compare("all boxes", before.get_bounding_box, after.get_bounding_box, "boxes_i32")
    compare(
        "one box",
        lambda: before.get_bounding_box(5),
        lambda: after.get_bounding_box(5),
        "boxes_i32",
    )
    watershed = original("common_segmentation_methods", "watershed")
    compare(
        "watershed",
        lambda: watershed(mask),
        lambda: segmentation.watershed(mask),
        "edt_u8",
        "label_u8",
    )
    downscale = original("misc", "downscale_img")
    compare(
        "downscale",
        lambda: downscale(a, a.size // 8),
        lambda: downscale_img(a, a.size // 8),
        "sample_u16",
    )
    for name, kwargs in [
        ("stretch", dict(x_stretch=4)),
        ("shear3d", dict(x_shift_z=4)),
        ("curve_warp", dict(x_amp=3, y_amp=2)),
        ("center_twist", dict(rotation_angle=30)),
    ]:
        old = original("volume_operations", name)
        new = getattr(operations, name)
        compare(name, lambda: old(a, **kwargs), lambda: new(a, **kwargs), "sample_u16")
    gaussian = original("common_filter_methods", "gaussian")
    compare(
        "Gaussian partial",
        lambda: gaussian(f, 1, order=(1, 0, 0)),
        lambda: filters.gaussian(f, 1, order=(1, 0, 0)),
        "gaussian_partial_f32",
        tol=2e-5,
    )


if __name__ == "__main__":
    main()
