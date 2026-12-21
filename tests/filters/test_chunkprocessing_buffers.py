"""Whole-array integration for ChunkProcessing issues 4–6 and limits of issue 9."""

import os
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import _spatial, filters, morphology, operations
from qim3d.filters import _chunkprocessing as cp


@pytest.fixture
def native(monkeypatch, no_direct_scipy):
    if os.getenv("QIM3D_TEST_NATIVE") != "1":
        pytest.skip("set QIM3D_TEST_NATIVE=1 for ABI tests")
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    assert lib is not None
    return adapter, lib


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4"])
def test_integer_derivative(native, dtype):
    adapter, lib = native
    src = np.random.default_rng(16).integers(0, 120, (3, 5, 7), dtype=dtype)
    src.flags.writeable = False
    out = np.empty_like(src)
    opts = dict(
        axes=(2, 0, 1),
        order=(1, 0, 2),
        radius=(1, 2, 3),
        mode=("nearest", "constant", "mirror"),
    )
    size = adapter.gaussian_derivative_workspace_bytes(lib, src.shape, dtype, 1, **opts)
    # Force signed partials, even for an unsigned destination.
    expected = ndimage.gaussian_filter(src, 1, output=float, cval=-4, **opts)
    limits = np.iinfo(dtype)
    expected = np.rint(expected).clip(limits.min, limits.max).astype(dtype)
    symbol = f"cp_v1_derivative_volume_{dtype[0]}{limits.bits}"
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
        assert filters.Gaussian(1, output=out, cval=-4, **opts)(src) is out
        call.assert_called_once()
        args = call.call_args.args
        assert args[3] == src.ctypes.data and args[-4] == out.ctypes.data
        assert args[-1] * 8 == size
    np.testing.assert_array_equal(out, expected, strict=True)


def test_derivative_rounding(native, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    src = np.array([[-10, -6, -2, 2, 6, 10]], np.int16)
    # At zero radius the second derivative is -x / sigma**2.
    actual = filters.gaussian(src, (0, 2), order=(1, 2), radius=0)
    np.testing.assert_array_equal(
        actual, np.array([[2, 2, 0, 0, -2, -2]], np.int16), strict=True
    )
    src = np.array([[255, 0]], np.uint8)
    np.testing.assert_array_equal(
        filters.gaussian(src, 0.5, axes=1, order=2, radius=0), np.zeros_like(src)
    )
    a = np.array([[0, 40, 80, 120], [120, 80, 40, 0]], np.uint16)
    result = filters.gaussian(a, 1, axes=(1, 0), order=(1, 0), radius=1, mode="nearest")
    np.testing.assert_array_equal(result, [[5, 10, 10, 5], [0, 0, 0, 0]])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_propagating_rank(native, dtype):
    a = np.array([[[1, -np.nan, 2]]], dtype)
    fp = np.array([[[1, 0, 1]]], bool)
    for fn in (filters.minimum, filters.maximum, filters.median):
        assert np.isnan(fn(a, 3)).all()
        assert np.isnan(fn(a, (1, 1, 5))).all()
        sparse = fn(a, footprint=fp)
        assert np.isnan(sparse[0, 0, [0, 2]]).all()
        assert sparse[0, 0, 1] == (1 if fn is filters.minimum else 2)
    for fn in (
        morphology.erode,
        morphology.dilate,
        morphology.opening,
        morphology.closing,
    ):
        assert np.isnan(fn(a, 3)).all()
    z = np.array([[-0.0, 0.0]], dtype)
    assert np.signbit(filters.minimum(z, 3)).all()
    assert not np.signbit(filters.maximum(z, 3)).any()
    assert not np.signbit(filters.median(z, (1, 2))[0, 1])
    assert np.signbit(
        filters.minimum(np.zeros_like(z), 3, mode="constant", cval=-0.0)
    ).all()


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_propagating_smoothing(native, dtype, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    a = np.array([[np.inf, 2, -np.inf, 4, np.nan]], dtype)
    out = np.empty_like(a)
    assert filters.gaussian(a, 1, axes=1, radius=1, output=out) is out
    np.testing.assert_array_equal(
        out, np.array([[np.inf, np.nan, -np.inf, np.nan, np.nan]], dtype), strict=True
    )
    np.testing.assert_array_equal(filters.gaussian(a, 0.001, radius=2), a, strict=True)
    for value in (np.finfo(dtype).max, -0.0):
        x = np.full((2, 65), value, dtype)
        y = filters.gaussian(x, 1, axes=(1, 0), mode=("mirror", "nearest"))
        np.testing.assert_array_equal(y, x, strict=True)
        np.testing.assert_array_equal(np.signbit(y), np.signbit(x))


@pytest.mark.parametrize("dtype,order", [("u2", 1), ("f4", 3), ("i8", 0), ("u8", 1)])
def test_sampling_views(native, dtype, order):
    _, lib = native
    data = np.arange(6 * 7 * 9 * 3).reshape(6, 7, 9, 3).astype(dtype)
    if data.itemsize == 8:
        data += 2**53
    before = data.copy()
    data.flags.writeable = False
    kind = dtype[0] + str(data.itemsize * 8)
    symbol = "cp_v1_" + ("spline" if order > 1 else "sample") + "_strided_" + kind
    channel = data[..., 1]
    for view in (
        channel,
        channel[1::2, :, ::2],
        channel.T,
        np.asfortranarray(channel),
        channel[0],
    ):
        coords = np.indices(view.shape, dtype=float) + 0.25
        expected = _spatial.map_coordinates(view.copy(), coords, order)
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
            actual = _spatial.map_coordinates(view, coords, order)
            call.assert_called_once()
            assert call.call_args.args[3] == view.ctypes.data
            assert call.call_args.args[8] == actual.ctypes.data
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(data, before)


def test_sampling_plans(native):
    src = np.arange(7 * 8 * 10, dtype="u2").reshape(7, 8, 10)[::2, :, 1::2]
    for run in (
        lambda x: _spatial.zoom(x, 1.25, 3),
        lambda x: _spatial.rotate(x, 25, (0, 1), 1),
        lambda x: _spatial.stretch(x, (5, 6, 7), 1),
        lambda x: operations.shear3d(x, 2, -3, 1, 2, -1, 3),
    ):
        np.testing.assert_array_equal(run(src), run(src.copy()), strict=True)


def test_rgb_planes(native, monkeypatch):
    _, lib = native
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    rgb = np.arange(7 * 9 * 11 * 3, dtype="u2").reshape(7, 9, 11, 3)
    with patch.object(
        lib, "cp_v1_sample_strided_u16", wraps=lib.cp_v1_sample_strided_u16
    ) as call:
        out = operations.get_random_slice(rgb, 5, 7, seed=42)
        assert call.call_count == 3
        for i, args in enumerate(call.call_args_list):
            assert args.args[3] == rgb[..., i].ctypes.data
            assert args.args[8] == out[..., i].ctypes.data
    for i in range(3):
        expected = operations.get_random_slice(rgb[..., i].copy(), 5, 7, seed=42)
        np.testing.assert_array_equal(out[..., i], expected, strict=True)


def test_layout_limits(native):
    src = np.arange(48, dtype="u2").reshape(6, 8)
    coords = np.zeros((2, 2))
    for view in (
        src[::-1],
        np.broadcast_to(src[:1], src.shape),
        np.lib.stride_tricks.as_strided(src, (2, 2), (16, 2)),
    ):
        with pytest.raises(NotImplementedError):
            _spatial.map_coordinates(view, coords, 1)
    dst = np.full((6, 8, 2), 42, dtype=src.dtype)
    for fn in (filters.maximum, filters.gaussian):
        with pytest.raises(NotImplementedError):
            fn(src.T, 3)
        with pytest.raises(NotImplementedError):
            fn(src, 3, output=dst[..., 0])
    assert (dst == 42).all()


@pytest.mark.parametrize("selection", ["auto", "require"])
def test_float64_gaussian_dispatch(native, monkeypatch, selection):
    adapter, lib = native
    monkeypatch.setenv("QIM3D_BACKEND", selection)
    src = np.random.default_rng(42).normal(size=(5, 7, 73))
    dst = np.empty_like(src)
    regular = "cp_v1_gaussian_volume_f64"
    with patch.object(lib, regular, wraps=getattr(lib, regular)) as call:
        assert filters.gaussian(src, 1, output=dst) is dst
        call.assert_called_once()
    np.testing.assert_allclose(
        dst, ndimage.gaussian_filter(src, 1), atol=1e-12, rtol=1e-12
    )

    # A mode tuple with one line of scratch forces the scalar reference.
    limit = np.finfo(np.float64).max
    expected = np.empty_like(src)
    symbol = "cp_v1_gaussian_propagate_f64"
    for value, mode, cval in (
        (np.nan, "reflect", 0),
        (-0.0, "reflect", 0),
        (limit, "reflect", 0),
        (1.0, "constant", -0.0),
        (1.0, "constant", limit),
        (1.0, ("mirror", "constant", "nearest"), -limit),
    ):
        src[2, 3, 64] = value
        modes = (mode,) * src.ndim if isinstance(mode, str) else mode
        adapter.gaussian_into(
            lib,
            src,
            1,
            expected,
            mode=modes,
            cval=cval,
            policy="propagate",
            scratch=np.empty(max(src.shape)),
        )
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as call:
            assert filters.Gaussian(1, mode=mode, cval=cval, output=dst)(src) is dst
            call.assert_called_once()
        valid = ~np.isnan(expected)
        np.testing.assert_array_equal(np.isnan(dst), ~valid)
        np.testing.assert_array_equal(dst[valid].view("u8"), expected[valid].view("u8"))


@pytest.mark.parametrize("dtype,kind", [("f4", "f32"), ("f8", "f64")])
def test_gaussian_auto_policy(native, monkeypatch, dtype, kind):
    adapter, lib = native
    src = np.linspace(-1, 1, 5 * 67, dtype=dtype).reshape(5, 67)
    out = np.empty_like(src)
    scan = "cp_v1_float_bounds_" + kind

    def unexpected(*args):
        pytest.fail("qim3d pre-scanned a floating smoothing request")

    monkeypatch.setattr(cp, "_compatible_values", unexpected)
    monkeypatch.setattr(cp, "_negative_zero", unexpected)
    for sigma, opts, scans in [
        (1, {}, 1),
        (0, {}, 0),
        (1, dict(mode="constant", cval=-0.0), 0),
        (1, dict(axes=(1, 0), mode=("mirror", "nearest"), cval=-0.0), 1),
        (1, dict(axes=(1, 0), mode=("mirror", "constant"), cval=2), 1),
    ]:
        name = "gaussian_into" if "mode" in opts else "gaussian_zyx_into"
        with (
            patch.object(lib, scan, wraps=getattr(lib, scan)) as bounds,
            patch.object(adapter, name, wraps=getattr(adapter, name)) as call,
        ):
            assert filters.gaussian(src, sigma, output=out, **opts) is out
            call.assert_called_once()
            assert call.call_args.kwargs["policy"] == "auto"
            assert bounds.call_count == scans
            if scans:
                assert bounds.call_args.args[:2] == (src.ctypes.data, src.size)
        np.testing.assert_allclose(
            out, ndimage.gaussian_filter(src, sigma, **opts), atol=1e-6, rtol=1e-6
        )

    # Even on the exceptional Float32 path there must be no second scan.
    src[2, 33] = np.nan
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(lib, scan, wraps=getattr(lib, scan)) as bounds:
        assert filters.Gaussian(1, output=out)(src) is out
        bounds.assert_called_once()
    np.testing.assert_allclose(
        out, ndimage.gaussian_filter(src, 1), atol=1e-6, rtol=1e-6
    )


def test_gaussian_derivatives_retain_eligibility(native):
    _, lib = native
    src = np.arange(35, dtype="f8").reshape(5, 7)
    with patch.object(
        lib, "cp_v1_float_bounds_f64", wraps=lib.cp_v1_float_bounds_f64
    ) as scan:
        for order in (1, 2):
            expected = ndimage.gaussian_filter(src, 1, axes=1, order=order)
            np.testing.assert_allclose(
                filters.gaussian(src, 1, axes=1, order=order), expected, atol=1e-12
            )
            with pytest.raises(NotImplementedError):
                filters.gaussian(np.full_like(src, np.nan), 1, axes=1, order=order)
        scan.assert_not_called()
