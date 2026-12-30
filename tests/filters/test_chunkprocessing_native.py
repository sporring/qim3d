"""Opt-in ABI checks. An explicitly requested run must fail if native code is missing."""

import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import filters

pytestmark = pytest.mark.skipif(
    os.getenv("QIM3D_TEST_NATIVE") != "1",
    reason="set QIM3D_TEST_NATIVE=1 for ABI tests",
)


@pytest.fixture
def native(native_abi):
    return native_abi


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
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "chunkprocessing"
    case = json.loads((fixtures / "array-filters.json").read_text())
    cube = np.array(case["cube"], dtype=np.uint16).reshape(2, 2, 2)
    np.testing.assert_array_equal(filters.median(cube, 2).ravel(), case["median2"])
    row = np.array([4, 7, 9], dtype=np.uint16).reshape(1, 1, 3)
    np.testing.assert_array_equal(
        filters.median(row, 3, mode="constant").ravel(),
        case["constant_singleton_median"],
    )
    for ndim in (2, 3):
        ramp = np.array(case["ramp3"], dtype=np.float32).reshape(
            (1,) * (ndim - 1) + (3,)
        )
        np.testing.assert_array_equal(filters.sobel(ramp).ravel(), case[f"sobel{ndim}"])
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
    adapter, _ = native
    src = np.arange(1, 28, dtype=np.uint16).reshape(3, 3, 3)
    src.flags.writeable = False
    expected = ndimage.median_filter(src, 3, **options)
    out = np.empty_like(src)
    with patch.object(type(adapter), "median_into", wraps=adapter.median_into) as call:
        assert filters.Median(3, output=out, **options)(src) is out
        call.assert_called_once_with(src, 1, out, boundary=boundary)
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
from qim3d import filters, morphology

pipeline = filters.Pipeline(
    filters.Gaussian(1), filters.Median(3), filters.Maximum(3),
    filters.Minimum(3), filters.Threshold(0),
)
mask = pipeline(np.ones((5, 7), dtype=np.float32))
assert mask.shape == (5, 7) and mask.dtype == bool and mask.all()
a = np.arange(105, dtype=np.float32).reshape(3, 5, 7)
b = filters.sobel(filters.gaussian(filters.median(a, 2), 1, mode="nearest"))
assert b.shape == a.shape
assert morphology.white_tophat(a, 2).shape == a.shape
assert filters.tophat(a, radius=1).shape == a.shape
assert filters.sobel(a.astype(np.uint16)).dtype == np.float32
assert filters.sobel(a.astype(np.uint32)).dtype == np.float64
from qim3d import _spatial, segmentation
cc = segmentation.connected_components(a)
assert len(cc) == 1 and len(cc.get_bounding_box()) == 1
assert _spatial.distance_transform_edt(a)[0, 0, 1] == 1
assert _spatial.zoom(a, 2, order=1).shape == (6, 10, 14)
assert filters.gaussian(a, 1, order=(1, 0, 0)).shape == a.shape
assert filters.gaussian(a, 1, order=(1, 0, 1)).shape == a.shape
assert morphology.erode(a, 3, structure=np.ones((3, 3, 3))).shape == a.shape
assert _spatial.zoom(a, 2, order=3).shape == (6, 10, 14)
u = a.astype(np.uint32)
assert filters.maximum(u, 3, output=np.float32).dtype == np.float32
assert filters.minimum(u, 3, axes=(2,0), mode=("nearest","wrap")).shape == u.shape
assert filters.gaussian(u, 1, axes=-1, order=6, output=np.float64).dtype == np.float64
assert _spatial.zoom(u, 2, order=3).shape == (6, 10, 14)
assert _spatial.label(u[0], 2)[1] == 1
assert "scipy.ndimage" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_no_extra_pixel_buffer(native, dtype):
    from qim3d import morphology

    a = np.ones((16, 128, 128), dtype=dtype)
    a[0, 0, 0] = 0
    dst = np.empty_like(a)
    mixed = np.empty(a.shape, np.float32) if a.dtype.kind == "u" else dst
    for call, payload in (
        (filters.Maximum(3, output=mixed), 0),
        (
            filters.Gaussian(1, axes=-1, order=6, output=mixed),
            max(a.shape) * mixed.itemsize,
        ),
        (filters.Threshold(1), a.size),
        (filters.Median(2, output=dst), 8 * a.itemsize),
        (lambda x: morphology.opening(x, 3, output=dst), 3 * a[0].nbytes),
        (filters.Tophat(radius=1), a.nbytes + 3 * a[0].nbytes),
        (filters.Maximum(3), a.nbytes),
        (filters.Maximum(3, output=dst), 0),
        (filters.Maximum(9, output=dst), 6 * max(a.shape) * a.itemsize),
        (
            lambda x: morphology.opening(x, 15, output=dst),
            6 * max(a.shape) * a.itemsize,
        ),
        (filters.Sobel(), a.size * np.sqrt.resolve_dtypes((a.dtype, None))[1].itemsize),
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
        if a.dtype.kind == "f" and op != "gaussian":
            name += "_propagate"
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


def test_2d_axes_and_boundary(native):
    adapter, _ = native
    a = np.full((5, 7), 255, dtype=np.uint16)
    a[0, 0] = 7
    with patch.object(
        type(adapter), "gaussian_zyx_into", wraps=adapter.gaussian_zyx_into
    ) as call:
        result = filters.gaussian(a, (0.5, 1.5), radius=(1, 3))
        assert call.call_args.args[0] is a
        assert call.call_args.args[1] == (0.5, 1.5)
        assert call.call_args.args[2] is result
        assert call.call_args.kwargs["boundary"] == "reflect"
        assert call.call_args.kwargs["radius"] == (1, 3)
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


def test_incomplete_native_library(native, monkeypatch, tmp_path):
    # Exercise the real package export check with a valid ABI but missing symbols.
    lib = SimpleNamespace(
        cp_v1_abi=Mock(return_value=3),
        cp_v1_api_revision=Mock(return_value=11),
        cp_v1_threshold=Mock(),
    )
    loader = Mock(return_value=lib)
    monkeypatch.setattr("ctypes.CDLL", loader)
    path = tmp_path / "old-library"
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(path))
    a = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    out = np.zeros_like(a)
    with pytest.raises(
        RuntimeError, match="unavailable.*Missing required native export"
    ):
        filters.minimum(a, 3, output=out)
    loader.assert_called_once_with(str(path.resolve()))
    lib.cp_v1_abi.assert_called_once()
    lib.cp_v1_api_revision.assert_called_once()
    lib.cp_v1_threshold.assert_not_called()
    assert not out.any()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert filters.minimum(a, 3, output=out) is out
    np.testing.assert_array_equal(out, ndimage.minimum_filter(a, 3), strict=True)


MODES = ("reflect", "nearest", "constant", "mirror", "wrap")
GREY = {
    "erode": "grey_erosion",
    "dilate": "grey_dilation",
    "opening": "grey_opening",
    "closing": "grey_closing",
    "black_tophat": "black_tophat",
    "white_tophat": "white_tophat",
}


@pytest.mark.parametrize("shape", [(5, 7), (1, 1, 3), (3, 5, 7)])
@pytest.mark.parametrize("mode", MODES)
def test_general_neighborhoods(native, shape, mode):
    _, lib = native
    src = np.random.default_rng(42).integers(65536, size=shape, dtype=np.uint16)
    src.flags.writeable = False
    out = np.empty_like(src)
    sizes = (2, 3, 4)[-src.ndim :]
    origin = (-1, 1, -2)[-src.ndim :]
    fp = np.arange(np.prod(sizes)).reshape(sizes) % 3 == 0
    opts = dict(mode=mode, cval=7)
    for name in ("maximum", "minimum", "median"):
        for support in [
            dict(size=2),
            dict(size=sizes, origin=origin),
            dict(footprint=fp, origin=origin),
        ]:
            fn = getattr(filters, name.title())(output=out, **support, **opts)
            ref = getattr(ndimage, name + "_filter")
            expected = ref(src, **support, **opts)
            symbol = (
                "cp_v1_rectangle_volume_u16"
                if name != "median" and support.get("size") == sizes
                else "cp_v1_neighborhood_volume_u16"
            )
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
                assert fn(src) is out
                call.assert_called_once()
                args = call.call_args.args
                assert args[3] == src.ctypes.data and args[10] == out.ctypes.data
            np.testing.assert_array_equal(out, expected, strict=True)
    np.testing.assert_array_equal(
        filters.median(src, 3, **opts),
        ndimage.median_filter(src, 3, **opts),
        strict=True,
    )


@pytest.mark.parametrize("mode", MODES)
def test_grey_operations(native, mode):
    from qim3d import morphology

    _, lib = native
    rng = np.random.default_rng(19)
    fp = rng.random((2, 3, 4)) > 0.6
    for dtype in ("?", "u1", "i2", "f4", "f8"):
        a = (
            rng.integers(0, 200, (3, 5, 7)).astype(dtype)
            if dtype != "?"
            else rng.random((3, 5, 7)) > 0.5
        )
        a.flags.writeable = False
        before = a.copy()
        dst = np.empty_like(a)
        opts = dict(origin=(-1, 1, -1), mode=mode, cval=1)
        for public, ref in GREY.items():
            expected = getattr(ndimage, ref)(a, footprint=fp, **opts)
            fn = getattr(morphology, public)
            assert fn(a, fp, output=dst, **opts) is dst
            np.testing.assert_array_equal(dst, expected, strict=True)
        np.testing.assert_array_equal(a, before)
    a = np.arange(105, dtype=np.uint16).reshape(3, 5, 7)
    with patch.object(
        lib, "cp_v1_rectangle_volume_u16", wraps=lib.cp_v1_rectangle_volume_u16
    ) as call:
        result = morphology.opening(a, (2, 3, 4), mode=mode)
        call.assert_called_once()
    np.testing.assert_array_equal(
        result, ndimage.grey_opening(a, size=(2, 3, 4), mode=mode)
    )


def test_mutable_footprint_and_partial_failure(native, monkeypatch):
    _, lib = native
    a = np.arange(105, dtype=np.int16).reshape(3, 5, 7)
    fp = np.zeros((3, 3, 3), bool)
    fn = filters.Maximum(footprint=fp)
    for idx in (0, -1):
        fp.fill(False)
        fp.flat[idx] = True
        np.testing.assert_array_equal(fn(a), ndimage.maximum_filter(a, footprint=fp))
    out = np.zeros_like(a)

    def fail(*args):
        out[0] = 42
        return 3

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(lib, "cp_v1_neighborhood_volume_i16", side_effect=fail) as call:
        with pytest.raises(RuntimeError, match="Native execution"):
            filters.minimum(a, 2, output=out)
        call.assert_called_once()
    assert (out[0] == 42).all() and not out[1:].any()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(5, 7), (2, 5, 7)])
def test_gaussian_modes(native, mode, shape):
    _, lib = native
    rng = np.random.default_rng(42)
    for dtype in ("u2", "f4", "f8"):
        src = rng.uniform(0, 100, shape).astype(dtype)
        dst = np.empty_like(src)
        for options in [
            dict(truncate=2.5),
            dict(radius=(3, 1, 2)[-src.ndim :]),
            dict(axes=(0, -1)),
        ]:
            kw = dict(mode=mode, cval=7, **options)
            expected = ndimage.gaussian_filter(src, 1.25, **kw)
            assert filters.Gaussian(1.25, output=dst, **kw)(src) is dst
            tol = {"u2": 0, "f4": 1e-6, "f8": 1e-10}[dtype]
            np.testing.assert_allclose(dst, expected, rtol=tol, atol=tol, strict=True)
    if mode != "reflect":
        with patch.object(
            lib,
            "cp_v1_gaussian_mode_volume_f64",
            wraps=lib.cp_v1_gaussian_mode_volume_f64,
        ) as call:
            filters.gaussian(src, 1, mode=mode)
            call.assert_called_once()


@pytest.mark.parametrize("dtype,kind,tol", [("f4", "f32", 1e-5), ("f8", "f64", 1e-10)])
@pytest.mark.parametrize("shape", [(3, 5), (3, 4, 7), (1, 3, 1)])
def test_sobel_magnitude(native, dtype, kind, tol, shape):
    _, lib = native
    name = "cp_v1_sobel_volume_" + kind
    a = np.random.default_rng(42).standard_normal(shape).astype(dtype)
    a.flags.writeable = False
    expected = np.sqrt(sum(ndimage.sobel(a, i) ** 2 for i in range(a.ndim)))
    with patch.object(lib, name, wraps=getattr(lib, name)) as call:
        out = filters.Sobel()(a)
        call.assert_called_once()
        assert call.call_args.args[3:7] == (
            a.ctypes.data,
            a.size,
            a.ndim,
            out.ctypes.data,
        )
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol, strict=True)
    ramp = np.indices((3,) * len(shape), dtype=dtype)[-1]
    result = filters.sobel(ramp)
    assert result.flat[result.size // 2] == (8 if len(shape) == 2 else 32)


@pytest.mark.parametrize(
    "dtype,background",
    [("u2", "bright"), ("i2", "bright"), ("u1", "dark"), ("f4", "dark")],
)
def test_background_pipeline(native, dtype, background):
    from skimage import morphology

    from qim3d.operations import remove_background

    src = np.random.default_rng(42).integers(-1000, 1000, (5, 7, 9)).astype(dtype)
    filtered = ndimage.median_filter(src, 2)
    a = np.invert(filtered) if background == "bright" else filtered
    expected = a - morphology.white_tophat(a, morphology.ball(2))
    if background == "bright":
        expected = np.invert(expected)
    out = remove_background(src, min_object_radius=2, background=background)
    np.testing.assert_array_equal(out, expected, strict=True)


def test_large_rectangles_and_sparse_footprints(native, monkeypatch):
    _, lib = native
    a = np.arange(105, dtype=np.uint16).reshape(3, 5, 7)
    np.testing.assert_array_equal(filters.maximum(a, 7), ndimage.maximum_filter(a, 7))
    fp = np.zeros((7, 7, 7), bool)
    fp.flat[::30] = True
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        lib, "cp_v1_neighborhood_volume_u16", wraps=lib.cp_v1_neighborhood_volume_u16
    ) as call:
        np.testing.assert_array_equal(
            filters.maximum(a, footprint=fp), ndimage.maximum_filter(a, footprint=fp)
        )
        call.assert_called_once()


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4"])
@pytest.mark.parametrize("shape", [(2, 1), (7, 9), (4, 5, 7)])
def test_integer_sobel(native, dtype, shape, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    _, lib = native
    info = np.iinfo(dtype)
    a = np.random.default_rng(42).integers(
        info.min, info.max, shape, dtype=dtype, endpoint=True
    )
    a.flags.writeable = False
    before = a.copy()
    # Reference directions fit in Int64. Square as Python integers so even
    # the sum of three full-range UInt32 directions cannot overflow.
    squares = sum(
        ndimage.sobel(a, i, output=np.int64).astype(object) ** 2 for i in range(a.ndim)
    )
    expected = np.sqrt(squares.astype(np.float64)).astype(np.sqrt(a[:0]).dtype)
    symbol = f"cp_v1_sobel_wide_volume_{dtype[0]}{info.bits}"
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
        out = filters.Sobel()(a)
        call.assert_called_once()
    assert call.call_args.args[3:7] == (a.ctypes.data, a.size, a.ndim, out.ctypes.data)
    np.testing.assert_array_equal(out, expected, strict=True)
    np.testing.assert_array_equal(a, before)


def test_signed_sobel_errstate(native, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    src = np.array([[0, 3]], dtype=np.int8)
    with np.errstate(invalid="raise"):
        np.testing.assert_array_equal(
            filters.sobel(src), np.full(src.shape, 12, np.float16), strict=True
        )
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        filters.sobel(src)
    with pytest.warns(RuntimeWarning, match="sqrt"):
        assert np.isnan(filters.sobel(src)).all()


@pytest.mark.parametrize("output", [np.uint16, np.dtype("u2"), "uint16"])
def test_dtype_specification(native, output):
    from qim3d import morphology

    a = np.arange(105, dtype="u2").reshape(3, 5, 7)
    for fn, ref in [
        (filters.maximum, ndimage.maximum_filter),
        (filters.minimum, ndimage.minimum_filter),
        (filters.median, ndimage.median_filter),
        (filters.gaussian, ndimage.gaussian_filter),
        (morphology.opening, ndimage.grey_opening),
    ]:
        result = fn(a, 2, output=output)
        assert not np.shares_memory(a, result)
        np.testing.assert_array_equal(result, ref(a, 2, output=output), strict=True)


@pytest.mark.parametrize("mode", MODES)
def test_auto_rectangles(native, monkeypatch, mode):
    from qim3d import morphology
    from qim3d.morphology import _common_morphologies

    _, lib = native
    monkeypatch.delenv("QIM3D_BACKEND")
    a = np.random.default_rng(17).integers(65536, size=(5, 7, 11), dtype="u2")
    out = np.empty_like(a)
    shape = (6, 9, 7)
    kw = dict(origin=(-1, 2, 1), mode=mode, cval=7)
    for name, ref in {
        "maximum": "maximum_filter",
        "minimum": "minimum_filter",
        **GREY,
    }.items():
        fn = getattr(morphology if name in GREY else filters, name)
        expected = getattr(ndimage, ref)(a, size=shape, **kw)
        with (
            patch.object(
                lib, "cp_v1_rectangle_volume_u16", wraps=lib.cp_v1_rectangle_volume_u16
            ) as call,
            patch.object(
                _common_morphologies,
                "_create_kernel",
                side_effect=AssertionError("allocated a dense footprint"),
            ),
        ):
            assert fn(a, shape, output=out, **kw) is out
            call.assert_called_once()
            assert call.call_args.args[-1] <= 6 * max(a.shape)
        np.testing.assert_array_equal(out, expected, strict=True)


@pytest.mark.parametrize("shape", [(7, 9), (3, 7, 9)])
@pytest.mark.parametrize("src_type", ["u1", "u2"])
@pytest.mark.parametrize("dst_type,tol", [("f4", 1e-6), ("f8", 1e-10)])
def test_mixed_gaussian(native, shape, src_type, dst_type, tol):
    _, lib = native
    src = np.zeros(shape, src_type)
    src.flat[src.size // 2] = 1
    dst = np.empty(shape, dst_type)
    symbol = f"cp_v1_gaussian_lines_u{src.itemsize * 8}_f{dst.itemsize * 8}"
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
        assert filters.Gaussian(1, output=dst)(src) is dst
        call.assert_called_once()
        args = call.call_args.args
        assert args[3] == src.ctypes.data and args[-4] == dst.ctypes.data
        assert args[-1] == max(shape)
    assert 0 < dst.max() < 1
    np.testing.assert_allclose(
        dst,
        ndimage.gaussian_filter(src, 1, output=dst_type),
        atol=tol,
        rtol=tol,
        strict=True,
    )
    src[:] = np.random.default_rng(42).integers(256, size=shape)
    src.flags.writeable = False
    for mode in MODES:
        kw = dict(
            axes=(0, -1), radius=(3, 2), mode=mode, cval=-0.25, output=dst.dtype.type
        )
        np.testing.assert_allclose(
            filters.gaussian(src, (1, 0.8), **kw),
            ndimage.gaussian_filter(src, (1, 0.8), **kw),
            atol=tol,
            rtol=tol,
            strict=True,
        )
    with pytest.raises(NotImplementedError):
        filters.gaussian(src, 0, output=dst)


@pytest.mark.parametrize("dtype,tol", [("f4", 2e-5), ("f8", 1e-10)])
def test_spatial_gaussian(native, dtype, tol):
    _, lib = native
    for shape in [(5, 7), (3, 5, 7)]:
        src = np.random.default_rng(42).random(shape).astype(dtype)
        dst = np.empty_like(src)
        for kw in [
            dict(axes=(0, -1), order=(0, 1), mode="nearest"),
            dict(axes=(0, -1), order=(1, 0), mode="reflect"),
            dict(axes=(-1, 0), mode=("constant", "nearest"), cval=2.5),
            dict(axes=(-1, 0), mode="wrap"),
        ]:
            kind = f"f{src.itemsize * 8}"
            kernel = f"partial_{kind}" if "order" in kw else f"lines_{kind}_{kind}"
            symbol = f"cp_v1_gaussian_{kernel}"
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
                assert (
                    filters.Gaussian((1.1, 0.7), radius=(3, 2), output=dst, **kw)(src)
                    is dst
                )
                spy.assert_called_once()
            expected = ndimage.gaussian_filter(src, (1.1, 0.7), radius=(3, 2), **kw)
            np.testing.assert_allclose(dst, expected, rtol=tol, atol=tol, strict=True)


def test_selected_rank_axes(native):
    src = np.random.default_rng(42).integers(256, size=(5, 8, 11), dtype="u2")
    for kind in ("maximum", "minimum", "median"):
        for kw in [
            dict(size=3, axes=(0, 2)),
            dict(size=(4, 3), axes=(-1, 0), origin=(1, -1)),
            dict(
                footprint=np.array([[True, False, True], [False, True, True]]),
                axes=(-1, 0),
            ),
            dict(
                footprint=np.array([[True, False, True], [False, True, True]]),
                axes=(0, 2),
            ),
        ]:
            expected = getattr(ndimage, kind + "_filter")(src, **kw)
            np.testing.assert_array_equal(
                getattr(filters, kind)(src, **kw), expected, strict=True
            )


def test_auto_mixed_spatial_gaussian(native, monkeypatch):
    _, lib = native
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.empty(src.shape, "f8")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        lib, "cp_v1_gaussian_lines_u16_f64", wraps=lib.cp_v1_gaussian_lines_u16_f64
    ) as spy:
        assert filters.gaussian(src, 1, output=dst) is dst
        spy.assert_called_once()
    np.testing.assert_allclose(
        dst, ndimage.gaussian_filter(src, 1, output=np.float64), rtol=2e-12, atol=2e-12
    )


def test_matched_loader(native_selection):
    from qim3d.filters import _chunkprocessing as cp

    package, _ = native_selection
    with patch.object(
        package, "open_backend", side_effect=package.BackendUnavailableError("missing")
    ) as loader:
        assert cp._load("incomplete") == (None, None)
        loader.assert_called_once_with("incomplete")


@pytest.mark.parametrize("dtype,tol", [("f4", 2e-5), ("f8", 1e-10)])
def test_extended_derivatives(native, dtype, tol):
    _, lib = native
    for shape in ((5, 7), (3, 5, 7)):
        src = np.random.default_rng(42).random(shape).astype(dtype)
        src.flags.writeable = False
        out = np.empty_like(src)
        for kw in [
            dict(order=1),
            dict(order=(0, 2), axes=(-1, 0), mode=("mirror", "constant"), cval=0.25),
            dict(order=(1, 1), axes=(0, -1), mode="nearest", radius=(2, 4)),
            dict(order=1, axes=-1, mode="wrap"),
            *[dict(order=i, axes=0) for i in (3, 4, 5, 6)],
        ]:
            symbol = f"cp_v1_derivative_volume_f{src.itemsize * 8}"
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
                assert filters.Gaussian(1.2, output=out, **kw)(src) is out
                spy.assert_called_once()
                args = spy.call_args.args
                assert args[3] == src.ctypes.data and args[-4] == out.ctypes.data
                assert args[-1] == max(shape)
            expected = ndimage.gaussian_filter(src, 1.2, **kw)
            np.testing.assert_allclose(out, expected, rtol=tol, atol=tol, strict=True)


@pytest.mark.parametrize("dtype", ["u1", "i2", "f4", "f8"])
def test_structured_morphology(native, dtype, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    from qim3d import morphology

    _, lib = native
    rng = np.random.default_rng(19)
    src = rng.integers(30, 180, size=(3, 5, 7)).astype(dtype)
    src.flags.writeable = False
    out = np.empty_like(src)
    prefix = "structured" if src.dtype.kind == "f" else "structured_wide"
    symbol = f"cp_v1_{prefix}_volume_{dtype[0]}{src.itemsize * 8}"
    for kernel in [3, rng.random((2, 3, 4)) > 0.4]:
        fp = np.ones((3, 3, 3), bool) if isinstance(kernel, int) else kernel
        heights = rng.integers(-4, 5, size=fp.shape)
        if src.dtype.kind == "f":
            heights = heights * 0.125
        heights.flags.writeable = False
        opts = dict(structure=heights, mode="constant", cval=48)
        for public, ref in GREY.items():
            expected = getattr(ndimage, ref)(src, footprint=fp, **opts)
            if src.dtype.kind in "iu":
                # Top-hat subtraction can be negative at a constant border.
                with monkeypatch.context() as legacy:
                    legacy.setenv("QIM3D_BACKEND", "original")
                    np.testing.assert_array_equal(
                        getattr(morphology, public)(src, kernel, **opts),
                        expected,
                        strict=True,
                    )
                limits = np.iinfo(src.dtype)
                wide = getattr(ndimage, ref)(src.astype(np.int64), footprint=fp, **opts)
                expected = wide.clip(limits.min, limits.max).astype(src.dtype)
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
                assert (
                    getattr(morphology, public)(src, kernel, output=out, **opts) is out
                )
                spy.assert_called_once()
            np.testing.assert_array_equal(out, expected, strict=True)


def test_extension_limits(native, monkeypatch):
    from qim3d import morphology

    a = np.arange(3, dtype="u1").reshape(1, 1, 3)
    h = np.array([[[0, 4, 0]]])
    # The center vote wins everywhere. Subtract in wide arithmetic and saturate.
    for src in (a, a.astype("u4") + 100):
        expected = np.maximum(0, src.astype("i8") - 4).astype(src.dtype)
        for mode in ("require", "auto"):
            monkeypatch.setenv("QIM3D_BACKEND", mode)
            np.testing.assert_array_equal(
                morphology.erode(src, h.shape, structure=h), expected, strict=True
            )
    mask = a.astype(bool)
    np.testing.assert_array_equal(
        morphology.erode(mask, h.shape, structure=h),
        ndimage.grey_erosion(mask, footprint=np.ones(h.shape, bool), structure=h),
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        morphology.erode(mask, h.shape, structure=h)
    for src, order in [(a, 2), (a.astype(float), 6)]:
        np.testing.assert_allclose(
            filters.gaussian(src, 1, order=order),
            ndimage.gaussian_filter(src, 1, order=order),
            atol=1e-10,
            rtol=1e-10,
            strict=True,
        )
    with pytest.raises(NotImplementedError):
        filters.gaussian(np.full(a.shape, np.inf), 1, order=3)


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4"])
def test_wide_sobel(native, dtype):
    _, lib = native
    info = np.iinfo(dtype)
    symbol = f"cp_v1_sobel_wide_volume_{dtype[0]}{info.bits}"
    for shape in [(1, 2), (1, 1, 2)]:
        expected = 4 ** (len(shape) - 1) * (info.max - info.min)
        for step in [(info.min, info.max), (info.max, info.min)]:
            src = np.array(step, dtype).reshape(shape)
            src.flags.writeable = False
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
                out = filters.Sobel()(src)
                spy.assert_called_once()
            np.testing.assert_array_equal(
                out,
                np.full(shape, expected, np.sqrt(np.zeros(1, dtype)).dtype),
                strict=True,
            )


def test_wide_heights(native):
    from qim3d import morphology

    _, lib = native
    h = np.array([[[0, 4, 0]]])
    a = np.arange(3, dtype="u1").reshape(h.shape)
    out = np.empty_like(a)
    with patch.object(
        lib,
        "cp_v1_structured_wide_volume_u8",
        wraps=lib.cp_v1_structured_wide_volume_u8,
    ) as spy:
        assert morphology.erode(a, h.shape, structure=h, output=out) is out
        spy.assert_called_once()
    np.testing.assert_array_equal(out, np.zeros_like(a))
    b = a.astype("u4") + 100
    np.testing.assert_array_equal(
        morphology.erode(b, h.shape, structure=h), b - 4, strict=True
    )
    # A single active height cancels across passes, even below zero.
    height = np.array([[[256]]])
    np.testing.assert_array_equal(
        morphology.opening(a, height.shape, structure=height), a, strict=True
    )
    for bad in (h + 0.25, h + 2**32):
        with pytest.raises(NotImplementedError):
            morphology.erode(a, h.shape, structure=bad)


@pytest.mark.parametrize("dst", ["f4", "f8"])
def test_mixed_neighborhoods(native, dst):
    _, lib = native
    a = np.random.default_rng(42).integers(2**32, size=(3, 5, 7), dtype="u4")
    a.flags.writeable = False
    out = np.empty(a.shape, dtype=dst)
    for name, options, kernel in [
        ("maximum", {}, "extrema"),
        ("median", {}, "median"),
        ("minimum", dict(axes=(-1, 0), mode=("constant", "wrap"), cval=7), "rectangle"),
    ]:
        symbol = f"cp_v1_{kernel}_volume_u32_f{out.itemsize * 8}"
        ref = getattr(ndimage, name + "_filter")(a, 3, **options)
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            assert getattr(filters, name.title())(3, output=out, **options)(a) is out
            spy.assert_called_once()
            assert spy.call_args.args[3] == a.ctypes.data
        np.testing.assert_array_equal(out, ref.astype(dst), strict=True)
    opts = dict(axes=(2, 0), mode=["wrap", "nearest"], origin=(-1, 1))
    np.testing.assert_array_equal(
        filters.maximum(a, (4, 3), **opts),
        ndimage.maximum_filter(a, (4, 3), **opts),
        strict=True,
    )
    with pytest.raises(NotImplementedError):
        filters.minimum(a[0], footprint=np.eye(3, dtype=bool), mode=("mirror", "wrap"))


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4"])
@pytest.mark.parametrize("dst,tol", [("f4", 2e-5), ("f8", 1e-10)])
def test_integer_gaussian_float_output(native, dtype, dst, tol):
    _, lib = native
    src = np.broadcast_to(np.arange(8, -1, -1), (3, 5, 9)).astype(dtype).copy()
    src.flags.writeable = False
    out = np.empty(src.shape, dst)
    for order in [(0, 0), (1, 0), (6, 0), (1, 2)]:
        kw = dict(order=order, axes=(-1, 0), mode=("reflect", "wrap"), radius=(4, 2))
        kernel = "derivative_volume" if any(order) else "gaussian_lines"
        symbol = f"cp_v1_{kernel}_{dtype[0]}{src.itemsize * 8}_f{out.itemsize * 8}"
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            assert filters.Gaussian(1, output=out, **kw)(src) is out
            spy.assert_called_once()
            assert spy.call_args.args[3] == src.ctypes.data
        if order == (1, 0):
            assert out.max() < 0
        np.testing.assert_allclose(
            out,
            ndimage.gaussian_filter(src, 1, output=dst, **kw),
            atol=tol,
            rtol=tol,
            strict=True,
        )
    np.testing.assert_array_equal(
        filters.gaussian(src, 0, order=1, output=dst), src.astype(dst), strict=True
    )


def test_derivative_limits(native):
    src = np.arange(12, dtype="i2").reshape(3, 4)
    dst = np.empty_like(src)
    assert filters.gaussian(src, 1, output=dst, order=1) is dst
    np.testing.assert_array_equal(dst, np.zeros_like(src))
    for output, order in [(np.float32, 7), (np.float16, 1)]:
        with pytest.raises(NotImplementedError):
            filters.gaussian(src, 1, output=output, order=order)
    with pytest.raises(NotImplementedError):
        filters.gaussian(src, 1e-12, axes=0, order=6, output=np.float32)
    with pytest.raises(NotImplementedError):
        filters.minimum(src, 3, mode=("wrap",))


@pytest.mark.parametrize("dtype,kind", [(np.int64, "i64"), (np.uint64, "u64")])
@pytest.mark.parametrize("shape", [(1, 5), (1, 1, 5)])
def test_exact_integer64_selection(native, dtype, kind, shape):
    _, lib = native
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    b = 2**53
    src = np.array([lo, b + 1, b, hi, hi - 1], dtype).reshape(shape)
    src.flags.writeable = False
    before = src.copy()
    symbol = "cp_v1_threshold_array_" + kind
    for level in (lo, b, dtype(b + 1), dtype(hi - 1), hi):
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            mask = filters.Threshold(level)(src)
            spy.assert_called_once_with(
                src.ctypes.data, src.size, int(level), 0, mask.ctypes.data, src.size
            )
        np.testing.assert_array_equal(mask, src > level, strict=True)
        assert mask.view("u1").max() <= 1

    # Exact rank expectations, independent of SciPy's floating conversions.
    for op, expected in [
        ("minimum", [lo, lo, b, b, hi - 1]),
        ("maximum", [b + 1, b + 1, hi, hi, hi]),
        ("median", [lo, b, b + 1, hi - 1, hi - 1]),
    ]:
        out = np.empty_like(src)
        symbol = f"cp_v1_{op}_volume_{kind}"
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            assert getattr(filters, op.title())(3, output=out)(src) is out
            spy.assert_called_once()
            assert spy.call_args.args[3] == src.ctypes.data
            assert spy.call_args.args[7 if op == "median" else 5] == out.ctypes.data
        assert out.ravel().tolist() == expected
    np.testing.assert_array_equal(src, before, strict=True)
