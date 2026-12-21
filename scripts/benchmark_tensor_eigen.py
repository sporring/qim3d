"""Measure the Float32 batched solver separately and inside the tensor calculation."""

import argparse
import io
import os
import runpy
import tracemalloc
from contextlib import redirect_stdout
from functools import partial
from statistics import median
from unittest.mock import patch

import numpy as np
import structure_tensor as st

from qim3d.filters import _chunkprocessing as cp
from qim3d.processing import structure_tensor
from scripts.benchmark_maximum_calls import sample


def batched(adapter, lib, fields, full):
    # structure-tensor stores XX, YY, ZZ, XY, XZ, YZ. Pass borrowed views.
    src = tuple(fields[i] for i in (0, 3, 4, 1, 5, 2))
    values = np.empty((3, *fields.shape[1:]), dtype=np.float32)
    vectors = np.empty((3, *values.shape) if full else values.shape, dtype=np.float32)
    descending = tuple(values[::-1])
    if full:
        out = (*descending, *(component for row in vectors[::-1] for component in row))
        adapter.symmetric_eigensystem3_into(lib, src, out)
    else:
        adapter.symmetric_eigenvalues3_into(lib, src, descending)
        adapter.symmetric_eigenvector3_into(lib, src, 2, vectors)
    return values, vectors


def verify(fields, values, vectors, *, fused=False):
    # LAPACK in XYZ, ascending. Check all samples outside timing.
    matrix = fields[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]].astype(float)
    matrix = np.moveaxis(matrix, (0, 1), (-2, -1))
    expected, basis = np.linalg.eigh(matrix)
    scale = np.abs(matrix).max(axis=(-2, -1))
    limit = 3e-6 * scale + 4 * np.finfo(np.float32).smallest_subnormal
    assert np.all(abs(expected - np.moveaxis(values, 0, -1)) <= limit[..., None])
    rows = vectors if vectors.ndim == 5 else vectors[None]
    q = np.moveaxis(rows, (0, 1), (-2, -1)).astype(float)
    residual = q @ matrix - q * np.moveaxis(values[: len(rows)], 0, -1)[..., None]
    assert np.all(abs(residual) <= limit[..., None, None])
    assert abs(q @ q.swapaxes(-1, -2) - np.eye(len(rows))).max() <= 2e-6
    # Fused integration rounds its own Float32 products and sums. Follow
    # test_tensor's gap rule there. Batched solves the exact same matrix.
    gap = 0.01 * expected[..., -1] if fused else 1e-5 * scale
    separated = np.diff(expected).min(axis=-1) > gap
    ref = basis.swapaxes(-1, -2)[..., : len(rows), :]
    error = np.minimum(
        np.linalg.norm(q - ref, axis=-1), np.linalg.norm(q + ref, axis=-1)
    )
    assert error[separated].max() <= 3e-5


def measure(label, routes):
    with redirect_stdout(io.StringIO()):
        times = sample([(name, fn, 1) for name, fn in routes.items()])
    for name, fn in routes.items():
        with redirect_stdout(io.StringIO()):
            tracemalloc.start()
            try:
                fn()
                peak = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                tracemalloc.stop()
        t = times[name]
        ms = median(t[2:]) / 1000
        speedup = median(times["original"][2:]) / 1000 / ms
        print(
            f"{label},{name},{t[0] / 1000:.2f},{t[1] / 1000:.2f},{ms:.2f},{speedup:.3f},{peak:.2f}",
            flush=True,
        )


def compare(adapter, lib, baseline, volume, full, noise):
    kwargs = dict(smallest=not full, base_noise=noise)
    routes = {
        "original": partial(baseline, volume, **kwargs),
        "require": partial(structure_tensor, volume, **kwargs),
    }
    label = "default" if noise else ("full" if full else "smallest")
    symbol = "cp_v1_analysis_volume_f64" if noise else "cp_v1_analysis_volume_f32"
    with (
        redirect_stdout(io.StringIO()),
        patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy,
    ):
        original = routes["original"]()
        fused = routes["require"]()
        spy.assert_called_once()
    tol = 1e-10 if noise else 2e-5
    np.testing.assert_allclose(fused[0], original[0], atol=tol, rtol=tol, strict=True)
    if noise:
        dots = (original[1] * fused[1]).sum(axis=0)
        np.testing.assert_allclose(abs(dots), 1, atol=1e-7, rtol=0)
    else:
        fields = st.structure_tensor_3d(volume, 1.0, 6.0)
        fields.flags.writeable = False
        solve = partial(batched, adapter, lib, fields, full)
        verify(fields, *solve())
        verify(fields, *fused, fused=True)
        measure(
            label + "-solver",
            {
                "original": partial(
                    st.eig_special_3d, fields, full=full, eigenvalue_order="asc"
                ),
                "batched": solve,
            },
        )
        del fields, solve
        routes["batched"] = lambda: batched(
            adapter, lib, st.structure_tensor_3d(volume, 1.0, 6.0), full
        )
    del original, fused
    measure(label, routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_tensor", help="Original qim3d _structure_tensor.py")
    parser.add_argument("--shape", nargs=3, type=int, default=(48, 64, 96))
    args = parser.parse_args()
    baseline = runpy.run_path(args.original_tensor)["structure_tensor"]
    os.environ["QIM3D_BACKEND"] = "require"
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    if lib is None or not hasattr(adapter, "symmetric_eigensystem3_into"):
        raise RuntimeError("The matched batched eigensolver release is required")
    a = np.random.default_rng(42).standard_normal(args.shape, dtype="f4")
    a.flags.writeable = False
    print("case,route,warm1_ms,warm2_ms,median_ms,speedup,traced_MiB")
    for full, noise in [(False, False), (True, False), (False, True)]:
        compare(adapter, lib, baseline, a, full, noise)
