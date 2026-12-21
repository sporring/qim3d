"""Public calls that must not import SciPy directly, even on warm runs."""

import os

import dask.array as da
import numpy as np
import pytest
from scipy import ndimage

from qim3d import _spatial, filters, morphology, operations

pytestmark = pytest.mark.usefixtures("no_direct_scipy")


@pytest.fixture
def a(monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    return np.random.default_rng(42).integers(0, 256, (5, 6, 8), dtype=np.uint16)


@pytest.fixture
def native():
    if os.getenv("QIM3D_TEST_NATIVE") != "1":
        pytest.skip("set QIM3D_TEST_NATIVE=1 for ABI tests")


def test_local_outputs(a, monkeypatch):
    from qim3d.filters import _chunkprocessing as cp

    monkeypatch.setattr(cp, "_load", lambda path: pytest.fail("unnecessary probe"))
    out = np.empty(a.shape, np.float32)
    assert filters.gaussian(a, (0, 1e-16), axes=(0, 2), output=out) is out
    np.testing.assert_array_equal(out, a.astype("f4"), strict=True)
    other = filters.gaussian(a, 0, output="float64")
    np.testing.assert_array_equal(other, a.astype("f8"), strict=True)
    np.testing.assert_array_equal(
        _spatial.zoom(a, (1, 0.01, 2), 1), np.empty((5, 0, 16), a.dtype), strict=True
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        filters.gaussian(a, 0, output=out)
    with pytest.raises(NotImplementedError):
        _spatial.zoom(a, 0.01, 1)


def test_validation(a):
    for fn in (filters.gaussian, filters.maximum, filters.minimum, filters.median):
        with pytest.raises(ValueError, match="unique"):
            fn(a, 1, axes=(np.int64(1), -2))
        with pytest.raises(RuntimeError):
            fn(a, 1, output=a[0])
        with pytest.raises(TypeError):
            fn(a, 1, unknown=True)
        with pytest.raises(RuntimeError):
            fn(a, (1, 2))
    with pytest.raises(ValueError):
        filters.minimum(a, 3, origin=-2)
    with pytest.raises(ValueError):
        filters.gaussian(a, 1, radius=-1)
    with pytest.raises(RuntimeError):
        filters.median(a, footprint=np.ones((3, 3)))
    out = np.empty_like(a)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        filters.maximum(a, 3, output=out)


@pytest.mark.parametrize("shape", [(7, 9), (5, 6, 8)])
def test_dask_sobel(a, shape):
    image = np.zeros(shape, np.float32)
    image.flat[0] = 3
    image[(slice(2, 4),) * len(shape)] = 8
    expected = np.sqrt(
        sum(ndimage.sobel(image, axis) ** 2 for axis in range(image.ndim))
    )
    for src in (image, da.from_array(image, chunks=3)):
        for out in (
            filters.sobel(src, dask=True),
            filters.Sobel(dask=True, chunks=3)(src),
        ):
            assert type(out) is np.ndarray
            np.testing.assert_allclose(out, expected, strict=True)


@pytest.mark.parametrize("mode", ["grid-mirror", "grid-constant", "grid-wrap"])
def test_filter_aliases(a, native, mode, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    kw = dict(axes=np.int64(-1), mode=mode, radius=np.int32(2), order=np.uint8(0))
    np.testing.assert_array_equal(
        filters.gaussian(a, 1, **kw), ndimage.gaussian_filter(a, 1, **kw), strict=True
    )
    fp = np.array([[0, -2, 0], [1, 0, 4]], np.int16)
    for name in ("maximum", "minimum", "median"):
        fn = getattr(filters, name)
        ref = getattr(ndimage, name + "_filter")
        opts = dict(axes=(np.int32(0), np.int64(-1)), footprint=fp, mode=mode)
        np.testing.assert_array_equal(fn(a, **opts), ref(a, **opts), strict=True)
    modes = (mode, "grid-mirror")
    opts = dict(axes=(0, 2), mode=modes, origin=np.int32(1))
    np.testing.assert_array_equal(
        filters.maximum(a, np.int32(3), **opts),
        ndimage.maximum_filter(a, 3, **opts),
        strict=True,
    )


def test_footprint_precedence(a, native):
    fp = np.eye(3, dtype="u1")[None]
    for name in ("maximum", "minimum", "median"):
        with pytest.warns(UserWarning, match="ignoring size") as warnings:
            actual = getattr(filters, name)(a, 2, footprint=fp)
        assert len(warnings) == 1
        expected = getattr(ndimage, name + "_filter")(a, footprint=fp)
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_auto_wide_arithmetic(a, native):
    step = np.array([[0, 2**32 - 1]], np.uint32)
    np.testing.assert_array_equal(
        filters.sobel(step), np.full(step.shape, 4.0 * (2**32 - 1)), strict=True
    )
    heights = np.array([[[0, 4, 0]]])
    src = np.arange(3, dtype=np.uint8).reshape(heights.shape)
    np.testing.assert_array_equal(
        morphology.erode(src, heights.shape, structure=heights),
        np.zeros_like(src),
        strict=True,
    )


def test_singleton_coordinates(a, native):
    with np.errstate(divide="raise", invalid="raise"):
        for i, axis in enumerate("zyx"):
            src = a.take([0], axis=i)
            out = operations.center_twist(src, axis=axis, rotation_angle=60, order=1)
            np.testing.assert_array_equal(out, src, strict=True)
        np.testing.assert_array_equal(
            operations.curve_warp(a[:1], x_amp=2, order=1), a[:1], strict=True
        )
