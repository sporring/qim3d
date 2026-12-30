"""Warm YX operations using the selected numerical package, with verified outputs."""

import os
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy import ndimage

from qim3d import _spatial, filters
from qim3d.filters import _chunkprocessing as cp


def measure(name, call, expected, scratch, *, compare=False):
    """Report three batches of seven warmed calls, alternating the first backend."""
    modes = ["original", "require"] if compare else ["require"]
    samples = {mode: [] for mode in modes}
    for batch in range(3):
        for mode in modes if batch % 2 == 0 else reversed(modes):
            os.environ["QIM3D_BACKEND"] = mode
            timings = []
            for i in range(9):
                start = perf_counter_ns()
                actual = call()
                elapsed = (perf_counter_ns() - start) / 1000
                if i >= 2:
                    timings.append(elapsed)
                if isinstance(expected, tuple):
                    assert len(actual) == len(expected)
                    pairs = zip(actual, expected, strict=True)
                else:
                    pairs = [(actual, expected)]
                for result, ref in pairs:
                    if np.asarray(ref).dtype.kind in "fc":
                        tol = 1e-12 if ref.dtype == np.float64 else 2e-5
                        np.testing.assert_allclose(result, ref, rtol=tol, atol=tol)
                    else:
                        np.testing.assert_array_equal(result, ref)
                del actual
            samples[mode].append(median(timings))
    for mode, times in samples.items():
        print(
            f"{name},{mode},{median(times):.2f},{min(times):.2f},{max(times):.2f},"
            f"{scratch if mode == 'require' else ''}",
            flush=True,
        )


def main():
    b = cp._binding("require", "planar benchmark")
    print("operation,backend,median_us,min_us,max_us,native_scratch_bytes")
    rng = np.random.default_rng(763)
    shape = (96, 128)
    src = rng.standard_normal(shape, dtype="f4")
    src.flags.writeable = False
    out = np.empty_like(src)
    measure(
        "maximum",
        lambda: filters.maximum(src, 3, output=out),
        ndimage.maximum_filter(src, 3),
        0,
        compare=True,
    )
    measure(
        "median",
        lambda: filters.median(src, 3, output=out),
        ndimage.median_filter(src, 3),
        9 * src.itemsize,
        compare=True,
    )
    measure(
        "gaussian",
        lambda: filters.gaussian(src, 1, output=out),
        ndimage.gaussian_filter(src, 1),
        src.nbytes,
        compare=True,
    )
    measure(
        "sobel",
        lambda: filters.sobel(src),
        np.hypot(*(ndimage.sobel(src, i) for i in (0, 1))),
        0,
        compare=True,
    )
    mask = (src > 0).astype("u1")
    mask.flags.writeable = False
    measure(
        "edt",
        lambda: _spatial.distance_transform_edt(mask),
        ndimage.distance_transform_edt(mask),
        24 * max(shape),
        compare=True,
    )
    coords = np.indices(shape, dtype="f8") + 0.25
    measure(
        "sample",
        lambda: _spatial.map_coordinates(src, coords, 1, out=out),
        ndimage.map_coordinates(src, coords, order=1),
        0,
        compare=True,
    )

    def label(name, image):
        parents = b.label_workspace_len(image.shape, 1)
        measure(
            name,
            lambda: _spatial.label(image),
            ndimage.label(image),
            4 * parents,
            compare=True,
        )

    label("label_random", mask)
    for value in (0, 1):
        for size in (8, 32, 128):
            label(
                f"label_{size}x{size}_all_{value}", np.full((size, size), value, "u1")
            )

    # Remaining rows are standalone binding calls with caller-owned destinations.
    fields = tuple(np.empty_like(src) for _ in range(3))

    def diff(a, axis, taps=(-0.5, 0, 0.5)):
        return ndimage.correlate1d(a, taps, axis, mode="constant")

    dx, dy = diff(src, 1), diff(src, 0)
    pair = fields[:2]
    measure("gradient2", lambda: b.gradient2_into(src, pair), (dx, dy), 0)
    measure(
        "hessian2",
        lambda: b.hessian2_into(src, fields),
        (diff(src, 1, (1, -2, 1)), diff(dx, 0), diff(src, 0, (1, -2, 1))),
        0,
    )
    measure(
        "sobel2",
        lambda: b.sobel2_into(src, out),
        np.hypot(*(ndimage.sobel(src, i, mode="constant") / 4 for i in (0, 1))),
        0,
    )
    scale = (1.0, 3)

    def smooth(a):
        return ndimage.gaussian_filter(a, scale[0], radius=scale[1], mode="constant")

    smoothed = smooth(src)
    dx, dy = diff(smoothed, 1), diff(smoothed, 0)
    n = b.structure_tensor_workspace_len(shape, 0, shape[0], scale, scale)
    work = np.empty(n, "f4")
    measure(
        "tensor2",
        lambda: b.structure_tensor_into(src, scale, scale, work, fields),
        (smooth(dx * dx), smooth(dx * dy), smooth(dy * dy)),
        work.nbytes,
    )
    n = b.label_workspace_len(shape, 1)
    buffers = np.empty(mask.size, "u4"), np.empty(n, "u4"), np.empty(n, "u8")
    labels, _ = ndimage.label(mask)
    edited = (np.bincount(labels.ravel())[labels] > 4) & (mask != 0)
    dst = np.empty_like(mask)
    measure(
        "edit",
        lambda: b.edit_into(mask, 4, *buffers, dst),
        edited.astype("u1"),
        sum(a.nbytes for a in buffers),
    )
    field, line = (np.empty(n) for n in b.signed_distance_workspace(shape, shape[0], 4))
    signed = ndimage.distance_transform_edt(mask == 0) - ndimage.distance_transform_edt(
        mask
    )
    signed[abs(signed) >= 4] = np.nan
    measure(
        "signed",
        lambda: b.signed_distance_into(mask, 4, field, line, out),
        signed.astype("f4"),
        field.nbytes + line.nbytes,
    )
    with b.fft_plan(shape) as plan:
        spectrum = np.empty((shape[0], shape[1] // 2 + 1), "c8")
        work = np.empty(max(plan.workspace_len(), plan.workspace_len(True)), "f4")
        measure(
            "fft",
            lambda: plan.forward_into(src, spectrum, work),
            np.fft.rfft2(src.astype(float)),
            4 * plan.workspace_len(),
        )
        measure(
            "inverse",
            lambda: plan.inverse_into(spectrum, out, work),
            src,
            4 * plan.workspace_len(True),
        )


if __name__ == "__main__":
    main()
