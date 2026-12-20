"""Selection and compatibility without a Rust installation."""

import logging
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
from scipy import ndimage

from qim3d import filters


@pytest.fixture
def volume():
    return np.arange(105, dtype=np.uint16).reshape(3, 5, 7)


@pytest.fixture
def fallback(monkeypatch):
    from qim3d.filters import _chunkprocessing

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setattr(
        _chunkprocessing, "_load", lambda path: pytest.fail("native probe")
    )


def test_default_and_invalid_mode(fallback, volume, monkeypatch):
    monkeypatch.delenv("QIM3D_BACKEND")
    np.testing.assert_array_equal(filters.Threshold(5)(volume), volume > 5)
    np.testing.assert_array_equal(
        filters.maximum(volume, 3), ndimage.maximum_filter(volume, 3)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "typo")
    with pytest.raises(ValueError, match="QIM3D_BACKEND"):
        filters.maximum(volume, 3)


def test_missing_library(volume, monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(tmp_path / "missing"))
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with caplog.at_level(logging.DEBUG):
        np.testing.assert_array_equal(filters.Threshold(5)(volume), volume > 5)
    assert "unavailable" in caplog.text
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.maximum(volume, 3)
    with pytest.raises(NotImplementedError):
        filters.Threshold(1.5)(volume)


def test_native_failure_is_final(volume, monkeypatch):
    from qim3d.filters import _chunkprocessing

    def fail(lib, volume, output):
        output[0] = 123
        raise RuntimeError("partial write")

    monkeypatch.setattr(
        _chunkprocessing,
        "_load",
        lambda path: (SimpleNamespace(maximum_into=fail), object()),
    )
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    out = np.zeros_like(volume)
    with pytest.raises(RuntimeError, match="partial write"):
        filters.Maximum(3, output=out)(volume)
    assert np.all(out[0] == 123) and not out[1:].any()


@pytest.mark.parametrize(
    "level", [1.5, -1, 65536, True, np.uint16(2), np.arange(7), np.nan, np.inf]
)
def test_threshold_fallback(fallback, volume, level):
    threshold = filters.Threshold(level)
    assert threshold.threshold is level
    np.testing.assert_array_equal(threshold(volume), volume > level, strict=True)


def test_layouts(fallback, volume, tmp_path):
    unaligned = np.ndarray(
        volume.shape, volume.dtype, bytearray(volume.nbytes + 1), offset=1
    )
    mapped = np.memmap(
        tmp_path / "a", mode="w+", shape=volume.shape, dtype=volume.dtype
    )
    for a in (unaligned, mapped):
        a[:] = volume
    for a in (
        unaligned,
        mapped,
        np.asfortranarray(volume),
        volume[:, :, ::2],
        volume[::-1],
        volume.T,
        volume.astype(volume.dtype.newbyteorder("S")),
        volume.astype(np.uint64),
        volume.astype(np.int64),
        volume.view(np.recarray),
        volume[None, None],
    ):
        before = a.copy()
        np.testing.assert_array_equal(filters.Threshold(42)(a), a > 42, strict=True)
        np.testing.assert_array_equal(
            filters.maximum(a, 3), ndimage.maximum_filter(a, 3), strict=True
        )
        np.testing.assert_array_equal(a, before)
    with pytest.raises(TypeError):
        filters.maximum(volume.astype(np.complex64), 3)
    for a in (volume[:0], volume[0], volume[None]):
        np.testing.assert_array_equal(
            filters.maximum(a, 3), ndimage.maximum_filter(a, 3), strict=True
        )


@pytest.mark.parametrize(
    "options",
    [
        {"size": 2},
        {"size": (3, 3, 3)},
        {"size": 3, "mode": "wrap"},
        {"size": 3, "origin": 1},
        {"size": 3, "axes": (0, 2)},
        {"footprint": np.eye(3, dtype=bool)[None]},
        {"size": 3, "output": np.float32},
    ],
)
def test_maximum_options(fallback, volume, options):
    np.testing.assert_array_equal(
        filters.Maximum(**options)(volume),
        ndimage.maximum_filter(volume, **options),
        strict=True,
    )


def test_validation_and_outputs(fallback, volume):
    with pytest.raises(RuntimeError, match="no footprint"):
        filters.maximum(volume)
    with pytest.raises(ValueError, match="footprint"):
        filters.Maximum()
    with pytest.raises(TypeError):
        filters.maximum(volume, 3, unsupported=True)
    with pytest.raises(RuntimeError):
        filters.maximum(volume, 3, output=volume[0])
    out = np.empty_like(volume)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        filters.maximum(volume, 3, output=out)
    for dest in (
        np.empty_like(volume, order="F"),
        np.empty_like(volume, dtype=float),
        volume,
    ):
        expected = ndimage.maximum_filter(volume, 3)
        assert filters.maximum(volume, 3, output=dest) is dest
        np.testing.assert_array_equal(dest, expected)
    # SciPy owns the behavior of overlapping slices, including any input mutation.
    a = volume.copy()
    b = a.copy()
    ndimage.maximum_filter(b[:-1], 3, output=b[1:])
    filters.maximum(a[:-1], 3, output=a[1:])
    np.testing.assert_array_equal(a, b)


def test_dask(fallback, volume):
    volume[1, 2, 3] = 65535
    chunks = (2, 3, 4)
    lazy = da.from_array(volume, chunks=chunks)
    mask = filters.Threshold(42)(lazy)
    assert isinstance(mask, da.Array)
    np.testing.assert_array_equal(mask.compute(), volume > 42)
    for src in (volume, lazy):
        for name, param in (
            ("maximum", 3),
            ("minimum", 3),
            ("median", 3),
            ("gaussian", 0.25),
        ):
            op = getattr(filters, name.title())(param, dask=True, chunks=chunks)
            out = op(src)
            assert type(out) is np.ndarray
            expected = getattr(ndimage, name + "_filter")(volume, param)
            np.testing.assert_array_equal(out, expected, strict=True)


def test_maximum_dtype_metadata(volume, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    tagged = volume.view(np.dtype("u2", metadata={"units": "counts"}))
    expected = ndimage.maximum_filter(tagged, 3)
    result = filters.maximum(tagged, 3)
    assert result.dtype.metadata == expected.dtype.metadata
    np.testing.assert_array_equal(result, expected, strict=True)


def test_plane_only_adapter_declined(monkeypatch, volume):
    from qim3d.filters import _chunkprocessing

    legacy = SimpleNamespace(maximum=lambda *args, **kwargs: pytest.fail("plane loop"))
    monkeypatch.setattr(_chunkprocessing, "_load", lambda path: (legacy, object()))
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(
        filters.maximum(volume, 3), ndimage.maximum_filter(volume, 3)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        filters.maximum(volume, 3)


def test_float_promotion_and_special_values(fallback, monkeypatch):
    x = np.ones((1, 1, 3), dtype=np.float32)
    level = np.float64(1 - 2**-30)
    assert filters.Threshold(level)(x).all()
    for dtype in (np.float32, np.float64):
        for row in ([1, np.nan, 2], [0.0, -0.0, 0.0]):
            a = np.array(row, dtype=dtype).reshape(1, 1, 3)
            for name in ("maximum", "minimum", "median", "gaussian"):
                result = getattr(filters, name)(a, 3)
                expected = getattr(ndimage, name + "_filter")(a, 3)
                assert result.tobytes() == expected.tobytes()
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        filters.Threshold(level)(x)
    for fn in (filters.minimum, filters.maximum, filters.gaussian, filters.median):
        with pytest.raises(NotImplementedError):
            fn(x, 3)


@pytest.mark.parametrize("name", ["minimum", "median", "gaussian"])
def test_spatial_fallback(fallback, monkeypatch, volume, name):
    fn = getattr(filters, name)
    reference = getattr(ndimage, name + "_filter")
    for a in (
        volume[:, :, ::-1],
        volume[0],
        volume[:0],
        volume.astype(volume.dtype.newbyteorder("S")),
    ):
        np.testing.assert_array_equal(fn(a, 3), reference(a, 3), strict=True)
    for options in (dict(mode="nearest"), dict(output=np.float64)):
        np.testing.assert_array_equal(
            fn(volume, 3, **options), reference(volume, 3, **options), strict=True
        )
    with pytest.raises(TypeError):
        fn(volume, 3, unsupported=True)
    if name != "gaussian":
        with pytest.raises(RuntimeError):
            fn(volume)
        with pytest.raises(ValueError):
            getattr(filters, name.title())()
        np.testing.assert_array_equal(fn(volume, 2), reference(volume, 2), strict=True)
    a = volume.copy()
    expected = reference(a, 3)
    assert fn(a, 3, output=a) is a
    np.testing.assert_array_equal(a, expected)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        fn(volume, 3, output=np.empty(volume.shape, np.uint8))


def test_gaussian_options(fallback, volume):
    for options in (
        dict(order=1),
        dict(axes=(2, 0)),
        dict(truncate=2),
        dict(mode="constant"),
    ):
        np.testing.assert_array_equal(
            filters.gaussian(volume, 1, **options),
            ndimage.gaussian_filter(volume, 1, **options),
        )
    with pytest.raises(ValueError):
        filters.gaussian(volume, 1, radius=-1)
    with pytest.raises(RuntimeError):
        filters.gaussian(volume, (1, 1))
    mask = volume > 30
    np.testing.assert_array_equal(
        filters.gaussian(mask, 1), ndimage.gaussian_filter(mask, 1)
    )


def test_median_constant_fallback(fallback, volume):
    for src, options in (
        (volume[:1], {"cval": 0}),
        (volume[:1, :1], {}),
        (volume, {"cval": 7}),
    ):
        np.testing.assert_array_equal(
            filters.median(src, 3, mode="constant", **options),
            ndimage.median_filter(src, 3, mode="constant", **options),
            strict=True,
        )
