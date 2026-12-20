"""Opt-in ABI checks. An explicitly requested run must fail if native code is missing."""

import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import filters

pytestmark = pytest.mark.skipif(
    os.getenv("QIM3D_TEST_NATIVE") != "1",
    reason="set QIM3D_TEST_NATIVE=1 for ABI tests",
)


@pytest.fixture
def native(monkeypatch):
    from qim3d.filters import _chunkprocessing

    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, lib = _chunkprocessing._load(os.environ["CHUNKPROCESSING_LIB"])
    assert lib is not None
    return adapter, lib


@pytest.mark.parametrize("shape", [(0,), (6,), (2, 3), (3, 5, 7), (2, 1, 3, 4)])
def test_threshold_pointers(native, shape):
    _, lib = native
    a = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    before = a.copy()
    a.flags.writeable = False
    with patch.object(lib, "cp_v1_threshold", wraps=lib.cp_v1_threshold) as call:
        result = filters.Threshold(2)(a)
        call.assert_called_once_with(
            a.ctypes.data, a.size, 2, 0, result.ctypes.data, a.size
        )
    np.testing.assert_array_equal(result, before > 2, strict=True)
    np.testing.assert_array_equal(
        result.view(np.uint8), (before > 2).astype(np.uint8), strict=True
    )
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("width", [7, 8, 9, 63, 64, 65])
def test_offset_input_and_vector_tails(native, width):
    # One UInt16 past the allocation start, with a different row alignment
    # on each successive odd-width row. Include equality in the last lane.
    storage = np.random.default_rng(42).integers(
        65536, size=3 * 5 * width + 2, dtype=np.uint16
    )
    a = storage[1:-1].reshape(3, 5, width)
    a[0, 0, :4] = [0, 32767, 32768, 65535]
    a[-1, -1, -1] = 32767
    before = storage.copy()
    a.flags.writeable = False
    for level in (0, 32767, 65535):
        mask = filters.Threshold(level)(a)
        assert mask.dtype == np.bool_
        np.testing.assert_array_equal(
            mask.view(np.uint8), (a > level).astype(np.uint8), strict=True
        )
    np.testing.assert_array_equal(
        filters.maximum(a, 3), ndimage.maximum_filter(a, 3), strict=True
    )
    np.testing.assert_array_equal(storage, before)


@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (1, 5, 7), (3, 1, 5), (7, 5, 1), (7, 9, 13)]
)
def test_maximum_borrows_volume(native, shape):
    _, lib = native
    a = np.random.default_rng(42).integers(65536, size=shape, dtype=np.uint16)
    before = a.copy()
    a.flags.writeable = False
    guard = np.full(a.size + 2, 47, dtype=a.dtype)
    out = guard[1:-1].reshape(shape)
    with (
        patch.object(
            lib, "cp_v1_maximum_volume_u16", wraps=lib.cp_v1_maximum_volume_u16
        ) as batch,
        patch.object(
            lib,
            "cp_v1_maximum_u16",
            create=True,
            side_effect=AssertionError("per-plane call"),
        ),
    ):
        assert filters.maximum(a, 3, mode="reflect", origin=0, output=out) is out
        batch.assert_called_once_with(
            *shape, a.ctypes.data, a.size, out.ctypes.data, out.size
        )
    assert guard[0] == guard[-1] == 47
    np.testing.assert_array_equal(out, ndimage.maximum_filter(before, 3), strict=True)
    np.testing.assert_array_equal(a, before)


def test_shared_fixtures(native):
    adapter, _ = native
    fixtures = Path(adapter.__file__).resolve().parents[2] / "tests" / "fixtures"
    case = json.loads((fixtures / "threshold-u16.json").read_text())
    a = np.array(case["input"], dtype=np.uint16).reshape(case["shape_zyx"])
    expected = np.array(case["qim3d_bool"]).reshape(a.shape)
    np.testing.assert_array_equal(
        filters.Threshold(case["threshold"])(a), expected, strict=True
    )
    for case in json.loads((fixtures / "gaussian-singletons.json").read_text()):
        expected_values = case.get("fused", case["expected"])
        for value, expected in zip((1, 7, 255, 65535), expected_values, strict=True):
            voxel = np.full((1, 1, 1), value, dtype=np.uint16)
            out = filters.gaussian(voxel, case["sigma"])
            assert out.item() == expected
            np.testing.assert_allclose(
                out,
                ndimage.gaussian_filter(voxel, case["sigma"]),
                atol=3,
                rtol=0,
                strict=True,
            )
    for case in json.loads((fixtures / "maximum.json").read_text()):
        shape = case["shape_zyx"]
        if "input" in case:
            a = np.array(case["input"], dtype=np.uint16).reshape(shape)
            expected = np.array(case["expected"], dtype=a.dtype).reshape(shape)
        else:
            a = np.zeros(shape, dtype=np.uint16)
            a[tuple(case["impulse_zyx"])] = case["value"]
            expected = np.zeros_like(a)
            lo, hi = case["expected_box_zyx"]
            expected[tuple(map(slice, lo, hi))] = case["value"]
        np.testing.assert_array_equal(filters.Maximum(3)(a), expected, strict=True)


@pytest.mark.parametrize(
    "options,boundary",
    [
        ({}, "reflect"),
        ({"mode": "reflect"}, "reflect"),
        ({"mode": "constant"}, "zero"),
        ({"mode": "constant", "cval": 0.0}, "zero"),
    ],
)
def test_median_boundary(native, options, boundary):
    adapter, lib = native
    src = np.arange(1, 28, dtype=np.uint16).reshape(3, 3, 3)
    src.flags.writeable = False
    expected = ndimage.median_filter(src, 3, **options)
    out = np.empty_like(src)
    with patch.object(adapter, "median_into", wraps=adapter.median_into) as call:
        assert filters.Median(3, output=out, **options)(src) is out
        call.assert_called_once_with(lib, src, 1, out, mode=boundary)
    np.testing.assert_array_equal(out, expected, strict=True)
    assert (out[0, 0, 0] == 0) == (boundary == "zero")


def test_auto_pipeline(native, monkeypatch):
    _, lib = native
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    pipeline = filters.Pipeline(
        filters.Maximum(3, save_output=True), filters.Threshold(42, save_output=True)
    )
    with (
        patch.object(lib, "cp_v1_threshold", wraps=lib.cp_v1_threshold) as threshold,
        patch.object(
            lib, "cp_v1_maximum_volume_u16", wraps=lib.cp_v1_maximum_volume_u16
        ) as maximum,
    ):
        for i in range(2):
            a = np.arange(105, dtype=np.uint16).reshape(3, 5, 7) + i
            result = pipeline(a)
            intermediate, saved = pipeline.saved_outputs
            assert result is saved
            assert (
                maximum.call_args.args[5]
                == threshold.call_args.args[0]
                == intermediate.ctypes.data
            )
            expected = ndimage.maximum_filter(a, 3)
            np.testing.assert_array_equal(intermediate, expected, strict=True)
            np.testing.assert_array_equal(result, expected > 42, strict=True)
        assert threshold.call_count == maximum.call_count == 2


def test_native_pipeline_without_scipy(native, monkeypatch):
    # A fresh interpreter avoids cached imports from the SciPy test oracle.
    monkeypatch.delenv("QIM3D_BACKEND")
    script = """
import sys
import numpy as np
sys.modules["scipy"] = None
from qim3d import filters

pipeline = filters.Pipeline(
    filters.Gaussian(1), filters.Median(3), filters.Maximum(3),
    filters.Minimum(3), filters.Threshold(0),
)
mask = pipeline(np.ones((5, 7), dtype=np.float32))
assert mask.shape == (5, 7) and mask.dtype == bool and mask.all()
assert "scipy.ndimage" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_no_extra_pixel_buffer(native, dtype):
    a = np.ones((16, 128, 128), dtype=dtype)
    a[0, 0, 0] = 0
    dst = np.empty_like(a)
    for call, payload in (
        (filters.Threshold(1), a.size),
        (filters.Maximum(3), a.nbytes),
        (filters.Maximum(3, output=dst), 0),
        (filters.Minimum(3), a.nbytes),
        (filters.Median(3, output=dst), 0),
        (filters.Gaussian(1, output=dst), 2 * a[0].nbytes),
    ):
        call(a)
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            start = tracemalloc.get_traced_memory()[0]
            result = call(a)
            peak = tracemalloc.get_traced_memory()[1] - start
        finally:
            if not tracing:
                tracemalloc.stop()
        assert result.shape == a.shape
        assert peak < payload + 65536


@pytest.mark.parametrize(
    "dtype,kind",
    [
        ("u1", "u8"),
        ("u2", "u16"),
        ("u4", "u32"),
        ("i1", "i8"),
        ("i2", "i16"),
        ("i4", "i32"),
        ("?", "mask"),
    ],
)
@pytest.mark.parametrize("shape", [(7, 9), (5, 7, 9)])
def test_generic_integer_dispatch(native, dtype, kind, shape):
    _, lib = native
    t = np.dtype(dtype)
    rng = np.random.default_rng(42)
    limits = (0, 1) if t.kind == "b" else (np.iinfo(t).min, np.iinfo(t).max)
    a = rng.integers(*limits, size=shape, dtype=t, endpoint=True)
    a.flat[:3] = [*limits, 0]
    before = a.copy()
    a.flags.writeable = False
    level = False if kind == "mask" else 0.0
    threshold = filters.Threshold(level)
    symbol = (
        "cp_v1_threshold"
        if kind == "u16"
        else "cp_v1_threshold_array_" + ("u8" if kind == "mask" else kind)
    )
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
        mask = threshold(a)
        spy.assert_called_once_with(
            a.ctypes.data, a.size, 0, 0, mask.ctypes.data, a.size
        )
    assert threshold.threshold is level
    np.testing.assert_array_equal(mask.view("u1"), (a > level).astype("u1"))
    for bound in limits:
        np.testing.assert_array_equal(
            filters.Threshold(bound)(a), a > bound, strict=True
        )
    check_spatial_dispatch(lib, a, kind)
    np.testing.assert_array_equal(a, before, strict=True)


@pytest.mark.parametrize("dtype,kind", [("f4", "f32"), ("f8", "f64")])
@pytest.mark.parametrize("shape", [(1, 7), (9, 5), (3, 5, 7), (2, 1, 65)])
def test_float_spatial_dispatch(native, dtype, kind, shape):
    _, lib = native
    a = np.random.default_rng(42).uniform(-1, 1, shape).astype(dtype)
    a.flat[0] = 0
    a.flags.writeable = False
    before = a.copy()
    check_spatial_dispatch(lib, a, kind)
    np.testing.assert_array_equal(a, before, strict=True)


def check_spatial_dispatch(lib, a, kind):
    for op, param in [
        ("maximum", 3),
        ("minimum", 3),
        ("median", 5),
        ("gaussian", 1.25),
    ]:
        if op == "gaussian" and kind == "mask":
            continue
        name = f"cp_v1_{op}_volume_{kind}"
        expected = getattr(ndimage, op + "_filter")(a, param)
        out = np.empty_like(a)
        with patch.object(lib, name, wraps=getattr(lib, name)) as spy:
            assert getattr(filters, op)(a, param, output=out) is out
            spy.assert_called_once()
            args = spy.call_args.args
            shape = (1, *a.shape) if a.ndim == 2 else a.shape
            assert args[:5] == (*shape, a.ctypes.data, a.size)
            pos = 7 if op in ("gaussian", "median") else 5
            assert args[pos : pos + 2] == (out.ctypes.data, out.size)
        if op == "gaussian" and a.dtype.kind == "f":
            tol = 1e-6 if kind == "f32" else 1e-10
            np.testing.assert_allclose(out, expected, atol=tol, rtol=tol, strict=True)
        else:
            np.testing.assert_array_equal(out, expected, strict=True)
        np.testing.assert_array_equal(
            getattr(filters, op.title())(param)(a), out, strict=True
        )


def test_2d_axes_and_padding(native):
    adapter, _ = native
    a = np.full((5, 7), 255, dtype=np.uint16)
    a[0, 0] = 7
    with patch.object(
        adapter, "gaussian_zyx_into", wraps=adapter.gaussian_zyx_into
    ) as call:
        result = filters.gaussian(a, (0.5, 1.5), radius=(1, 3))
        assert call.call_args.args[2] == (0, 0.5, 1.5)
        assert call.call_args.kwargs["radius"] == (0, 1, 3)
    expected = ndimage.gaussian_filter(a, (0.5, 1.5), radius=(1, 3))
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(
        filters.gaussian(a, 1, radius=2),
        ndimage.gaussian_filter(a, 1, radius=2),
        strict=True,
    )
    np.testing.assert_array_equal(
        filters.median(a, 3, mode="constant"),
        ndimage.median_filter(a, 3, mode="constant"),
        strict=True,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_threshold(native, dtype):
    a = np.array([-np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan], dtype=dtype)
    _, lib = native
    name = f"cp_v1_threshold_array_f{a.itemsize * 8}"
    for level in (-1, 0.0, 1.0 - 2**-30):
        with patch.object(lib, name, wraps=getattr(lib, name)) as spy:
            result = filters.Threshold(level)(a)
            spy.assert_called_once_with(
                a.ctypes.data, a.size, level, 0, result.ctypes.data, a.size
            )
        np.testing.assert_array_equal(result, a > level, strict=True)
        np.testing.assert_array_equal(result.view("u1"), (a > level).astype("u1"))


@pytest.mark.parametrize(
    "sigma,radius",
    [
        (0, None),
        (1e-15, None),
        (2.5, None),
        (2.63, None),
        ((0.0, 1.5, 2.0), (3, 0, 2)),
        ((1.0, 0.0, 1.0), 1),
    ],
)
def test_gaussian_rounding_and_identity(native, sigma, radius):
    for shape in [(1, 1, 1), (3, 1, 5), (2, 5, 129)]:
        a = np.full(shape, 7, np.uint16)
        a.flat[1:4] = 65535
        expected = ndimage.gaussian_filter(a, sigma, radius=radius)
        result = filters.gaussian(a, sigma, radius=radius, order=0, mode="reflect")
        assert not np.shares_memory(a, result)
        # Combining the three passes must match the native passes exactly.
        staged = a
        sigmas = np.broadcast_to(sigma, (3,))
        radii = (
            np.floor(4 * sigmas + 0.5)
            if radius is None
            else np.broadcast_to(radius, (3,))
        )
        budget = 0
        for axis, s in enumerate(sigmas.tolist()):
            one_axis = [0, 0, 0]
            one_axis[axis] = s
            reference = ndimage.gaussian_filter(staged, one_axis, radius=radius)
            staged = filters.gaussian(staged, one_axis, radius=radius)
            tolerance = int(s > 1e-15 and radii[axis] > 0)
            np.testing.assert_allclose(
                staged, reference, atol=tolerance, rtol=0, strict=True
            )
            budget += tolerance
        np.testing.assert_array_equal(result, staged, strict=True)
        np.testing.assert_allclose(result, expected, atol=budget, rtol=0, strict=True)


def test_bool_and_integer_pipeline(native):
    a = np.arange(105, dtype=np.int16).reshape(3, 5, 7) - 50
    pipeline = filters.Pipeline(
        filters.Gaussian(1),
        filters.Threshold(0.0, save_output=True),
        filters.Minimum(3),
        filters.Median(3),
    )
    result = pipeline(a)
    mask = ndimage.gaussian_filter(a, 1) > 0
    np.testing.assert_array_equal(pipeline.saved_outputs[0], mask, strict=True)
    np.testing.assert_array_equal(
        result, ndimage.median_filter(ndimage.minimum_filter(mask, 3), 3), strict=True
    )


def test_noncanonical_mask(native):
    raw = np.array([2, 0, 255, 1, 1, 1, 1, 0, 0], dtype=np.uint8)
    a = raw.reshape(1, 1, -1).view(bool)
    before = raw.copy()
    for level in (False, True):
        result = filters.Threshold(level)(a)
        np.testing.assert_array_equal(result.view("u1"), (a > level).astype("u1"))
    for name in ("maximum", "minimum", "median"):
        expected = getattr(ndimage, name + "_filter")(a, 3)
        result = getattr(filters, name)(a, 3)
        np.testing.assert_array_equal(result.view("u1"), expected.astype("u1"))
    np.testing.assert_array_equal(raw, before)


def test_integral_float_level(native):
    a = np.array([0, 13774, 13775, 13776, 65535], dtype=np.uint16)
    for level in (0.0, 13775.0, 65535.0):
        op = filters.Threshold(level)
        np.testing.assert_array_equal(op(a), a > level, strict=True)
        assert op.threshold is level


def test_incomplete_v1_library(native, monkeypatch, tmp_path):
    adapter, _ = native

    monkeypatch.setattr(
        adapter, "load", lambda path: SimpleNamespace(cp_v1_threshold=object())
    )
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(tmp_path / "old-library"))
    a = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    out = np.zeros_like(a)
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.minimum(a, 3, output=out)
    assert not out.any()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert filters.minimum(a, 3, output=out) is out
    np.testing.assert_array_equal(out, ndimage.minimum_filter(a, 3), strict=True)
