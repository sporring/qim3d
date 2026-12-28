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


def test_original_and_invalid_mode(fallback, volume, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    np.testing.assert_array_equal(filters.Threshold(5)(volume), volume > 5)
    np.testing.assert_array_equal(
        filters.maximum(volume, 3), ndimage.maximum_filter(volume, 3)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "typo")
    with pytest.raises(ValueError, match="QIM3D_BACKEND"):
        filters.maximum(volume, 3)


def test_default_prefers_native(volume, monkeypatch):
    from qim3d.filters import _chunkprocessing

    calls = []

    def maximum_into(src, out):
        calls.append(src)
        return ndimage.maximum_filter(src, 3, output=out)

    monkeypatch.delenv("QIM3D_BACKEND", raising=False)
    monkeypatch.setattr(
        _chunkprocessing,
        "_load",
        lambda path, *, required: (None, SimpleNamespace(maximum_into=maximum_into)),
    )
    np.testing.assert_array_equal(
        filters.maximum(volume, 3), ndimage.maximum_filter(volume, 3)
    )
    assert len(calls) == 1 and calls[0] is volume


def test_missing_library(volume, monkeypatch, tmp_path, caplog):
    from qim3d.filters import _chunkprocessing

    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(tmp_path / "missing"))
    monkeypatch.delenv("QIM3D_BACKEND", raising=False)
    monkeypatch.setattr(
        _chunkprocessing,
        "_compatible_values",
        lambda *args: pytest.fail("unnecessary scan"),
    )
    with caplog.at_level(logging.DEBUG):
        np.testing.assert_array_equal(filters.Threshold(5)(volume), volume > 5)
        image = volume[0].astype(np.float32)
        np.testing.assert_array_equal(
            filters.maximum(image, 3), ndimage.maximum_filter(image, 3), strict=True
        )
    assert "unavailable" in caplog.text
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.maximum(volume, 3)
    with pytest.raises(NotImplementedError):
        filters.Threshold(1.5)(volume)


def test_native_failure_is_final(volume, monkeypatch):
    from qim3d.filters import _chunkprocessing

    def fail(volume, output):
        output[0] = 123
        raise RuntimeError("partial write")

    monkeypatch.setattr(
        _chunkprocessing,
        "_load",
        lambda path, *, required: (None, SimpleNamespace(maximum_into=fail)),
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
        volume.astype(np.uint64).T,
        volume.astype(np.int64)[::-1],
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
    for a in (volume[:0], volume.ravel(), volume[None]):
        np.testing.assert_array_equal(
            filters.maximum(a, 3), ndimage.maximum_filter(a, 3), strict=True
        )


@pytest.mark.parametrize(
    "options",
    [
        {"size": 3, "axes": (0, 2), "mode": ("nearest", "grid-wrap")},
        {"size": 3, "mode": "grid-wrap"},
        {"footprint": np.eye(3, dtype=np.uint8)[None]},
        {"size": 3, "output": np.int32},
    ],
)
def test_maximum_options(monkeypatch, volume, options):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setenv("CHUNKPROCESSING_LIB", "")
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
        np.empty_like(volume, dtype=np.int32),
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
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: legacy)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(
        filters.maximum(volume, 3), ndimage.maximum_filter(volume, 3)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.maximum(volume, 3)


def test_float_promotion_and_special_values(monkeypatch):
    from qim3d.filters import _chunkprocessing

    def fail(*args, **kwargs):
        pytest.fail("native call on exceptional data")

    adapter = SimpleNamespace(
        maximum_into=fail,
        minimum_into=fail,
        median_into=fail,
        gaussian_zyx_into=fail,
        threshold_into=fail,
    )
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: adapter)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    x = np.ones((1, 1, 3), dtype=np.float32)
    level = np.float64(1 - 2**-30)
    assert filters.Threshold(level)(x).all()
    for dtype in (np.float32, np.float64):
        for row in (
            [1, np.nan, 2],
            [1, np.inf, 2],
            [1, -np.inf, 2],
            [0.0, -0.0, 0.0],
            [-1, -0.0, 1],
        ):
            a = np.array(row, dtype=dtype).reshape(1, 1, 3)
            for name in ("maximum", "minimum", "median", "gaussian"):
                result = getattr(filters, name)(a, 3)
                expected = getattr(ndimage, name + "_filter")(a, 3)
                assert result.tobytes() == expected.tobytes()
                with monkeypatch.context() as strict:
                    strict.setenv("QIM3D_BACKEND", "require")
                    with pytest.raises(RuntimeError, match="unavailable"):
                        getattr(filters, name)(a, 3)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        filters.Threshold(level)(x)
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.gaussian(np.full((3, 5), np.finfo(np.float64).max), 1)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer64_legacy_binding(volume, monkeypatch, dtype):
    from qim3d import _spatial
    from qim3d.filters import _chunkprocessing as cp

    # Revision 2 predates the operation-specific 64-bit pixel support.
    older = SimpleNamespace(ARRAY_FILTER_REVISION=2, load_matched=None, label_into=None)
    monkeypatch.setattr(cp, "_package", lambda development: older)
    a = volume.astype(dtype)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.Threshold(42)(a), a > 42, strict=True)
    for src in (a, a[0]):
        for name in ("maximum", "minimum", "median", "gaussian"):
            expected = getattr(ndimage, name + "_filter")(src, 3)
            np.testing.assert_array_equal(
                getattr(filters, name)(src, 3), expected, strict=True
            )
        np.testing.assert_array_equal(_spatial.label(src)[0], ndimage.label(src)[0])
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    for fn in (filters.Threshold(42), filters.Maximum(3), _spatial.label):
        with pytest.raises(RuntimeError, match="unavailable"):
            fn(a)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer64_unsupported(fallback, volume, monkeypatch, dtype):
    from qim3d import _spatial

    a = volume.astype(dtype)
    for level in (True, 1.0, 0.5, np.iinfo(dtype).max + 1):
        np.testing.assert_array_equal(
            filters.Threshold(level)(a), a > level, strict=True
        )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    for fn in (
        filters.Threshold(1.0),
        filters.Threshold(True),
        filters.Gaussian(1),
        filters.Maximum(5),
        filters.Minimum(3, mode="wrap"),
        filters.Median(2),
        filters.Maximum(3, output=np.float64),
        filters.Median(3, origin=1),
        lambda x: _spatial.map_coordinates(x, np.zeros((3, 1)), 3),
        lambda x: _spatial.zoom(x, 2, order=1),
    ):
        with pytest.raises(NotImplementedError):
            fn(a)


def test_unsupported_integer_sobel(volume, monkeypatch):
    volume = volume.astype(np.int64)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    expected = np.sqrt(sum(ndimage.sobel(volume, i) ** 2 for i in range(3)))
    np.testing.assert_array_equal(filters.Sobel()(volume), expected)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError, match="sobel"):
        filters.sobel(volume)


def test_2d_fallback(fallback, volume):
    image = volume[0]
    for src in (image.T, image[::-1], image[:, ::2], image.astype(np.int64).T):
        for name in ("maximum", "minimum", "median", "gaussian"):
            expected = getattr(ndimage, name + "_filter")(src, 3)
            np.testing.assert_array_equal(
                getattr(filters, name)(src, 3), expected, strict=True
            )
    with pytest.raises(RuntimeError):
        filters.gaussian(image, (0, 1, 1))
    with pytest.raises(RuntimeError):
        filters.gaussian(image, 1, radius=(0, 1, 1))
    with pytest.raises(RuntimeError):
        filters.maximum(image, 3, output=image[None])
    expected = ndimage.gaussian_filter(image, 1)
    assert filters.gaussian(image, 1, output=image) is image
    np.testing.assert_array_equal(image, expected, strict=True)


@pytest.mark.parametrize("name", ["minimum", "median", "gaussian"])
def test_spatial_fallback(fallback, monkeypatch, volume, name):
    fn = getattr(filters, name)
    reference = getattr(ndimage, name + "_filter")
    for a in (
        volume[:, :, ::-1],
        volume.ravel(),
        volume[:0],
        volume.astype(volume.dtype.newbyteorder("S")),
    ):
        np.testing.assert_array_equal(fn(a, 3), reference(a, 3), strict=True)
    for options in (dict(mode="grid-wrap", output=np.int32), dict(output=np.int32)):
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
        with pytest.raises(ValueError):
            fn(volume, 2, origin=1)
    a = volume.copy()
    expected = reference(a, 3)
    assert fn(a, 3, output=a) is a
    np.testing.assert_array_equal(a, expected)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        fn(volume, 3, output=np.empty(volume.shape, np.uint8))


def test_gaussian_options(monkeypatch, volume):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setenv("CHUNKPROCESSING_LIB", "")
    for options in (
        dict(order=1),
        dict(axes=(2, 0), order=(1, 0)),
        dict(mode="constant", cval=-1),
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
        (volume[:1], {"cval": -1}),
        (volume[:1, :1], {"cval": 1.5}),
        (volume, {"cval": 65536}),
    ):
        np.testing.assert_array_equal(
            filters.median(src, 3, mode="constant", **options),
            ndimage.median_filter(src, 3, mode="constant", **options),
            strict=True,
        )


def test_plan_fallback_and_validation(monkeypatch, volume):
    from qim3d import morphology

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with pytest.warns(UserWarning, match="ignoring size"):
        filters.median(volume, 2, footprint=np.ones((3, 3, 3), bool))
    with pytest.raises(ValueError):
        filters.minimum(volume, 3, origin=2)
    with pytest.raises(RuntimeError):
        filters.maximum(volume, (2, 3))
    with pytest.raises(RuntimeError):
        filters.median(volume, footprint=np.ones((3, 3), bool))
    with pytest.raises(ValueError, match="Unknown method"):
        morphology.dilate(volume, 3, method="unknown")
    with pytest.raises(AssertionError, match="three-dimensional"):
        morphology.opening(volume[0], 3)
    with pytest.raises(ValueError):
        morphology.erode(volume, (2, 3))
    with pytest.raises(TypeError):
        filters.tophat(volume.astype(float), background="bright")
    with pytest.raises(TypeError):
        filters.tophat(volume > 10)
    expected = ndimage.grey_opening(volume, size=3, output=np.float64)
    np.testing.assert_array_equal(
        morphology.opening(volume, 3, output=np.float64), expected, strict=True
    )
    with pytest.raises(TypeError):
        morphology.closing(volume, 3, unsupported=True)
    orig = volume.copy()
    ndimage.grey_opening(orig, size=3, output=orig)
    assert morphology.opening(volume, 3, output=volume) is volume
    np.testing.assert_array_equal(volume, orig)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        morphology.opening(volume, 3, output=volume)


def test_auto_dense_and_subclass_fallback(volume, monkeypatch):
    from qim3d import morphology
    from qim3d.filters import _chunkprocessing

    # A matched older adapter would enumerate all offsets.
    legacy = SimpleNamespace(grey_plan=lambda *a, **k: pytest.fail("dense plan"))
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: legacy)

    np.testing.assert_array_equal(
        filters.maximum(volume, 6), ndimage.maximum_filter(volume, 6)
    )
    np.testing.assert_array_equal(
        morphology.opening(volume, 7), ndimage.grey_opening(volume, size=7)
    )
    np.testing.assert_array_equal(
        morphology.erode(volume.view(np.recarray), 2),
        ndimage.grey_erosion(volume, size=2),
    )


def test_legacy_adapter_fallback(monkeypatch, volume):
    from qim3d.filters import _chunkprocessing

    # A partial adapter must be declined before any calls.
    adapter = SimpleNamespace(gaussian_zyx_into=lambda *a, **k: pytest.fail("mode"))
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: adapter)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(
        filters.gaussian(volume, 1, mode="wrap"),
        ndimage.gaussian_filter(volume, 1, mode="wrap"),
    )
    np.testing.assert_array_equal(
        filters.median(volume, 2), ndimage.median_filter(volume, 2)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.median(volume, 2)


def test_negative_zero_exterior(monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setenv("CHUNKPROCESSING_LIB", "")
    a = np.zeros((2, 2, 3), dtype=np.float32)
    for name in ("median", "minimum", "maximum"):
        for size, cval in ((2, -1e-80), (2, -0.0), (3, -0.0)):
            kw = dict(mode="constant", cval=cval)
            ref = getattr(ndimage, name + "_filter")(a, size, **kw)
            out = getattr(filters, name)(a, size, **kw)
            assert out.tobytes() == ref.tobytes()


def test_expanded_options_without_library(monkeypatch, volume):
    monkeypatch.setenv("CHUNKPROCESSING_LIB", "")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    for name in ("minimum", "median", "gaussian"):
        fn = getattr(filters, name)
        ref = getattr(ndimage, name + "_filter")
        np.testing.assert_array_equal(
            fn(volume, 3, mode="grid-wrap"),
            ref(volume, 3, mode="grid-wrap"),
            strict=True,
        )
    for opts in (
        {"size": 2},
        {"size": (3, 3, 3)},
        {"size": 3, "mode": "wrap"},
        {"size": 3, "origin": 1},
        {"footprint": np.eye(3, dtype=bool)[None]},
    ):
        np.testing.assert_array_equal(
            filters.Maximum(**opts)(volume),
            ndimage.maximum_filter(volume, **opts),
            strict=True,
        )
    for name in ("minimum", "median", "gaussian"):
        fn = getattr(filters, name)
        ref = getattr(ndimage, name + "_filter")
        np.testing.assert_array_equal(
            fn(volume, 2, mode="nearest"), ref(volume, 2, mode="nearest"), strict=True
        )
    for a in (volume[:1], volume[:1, :1], volume):
        for cval in (0, 7):
            options = dict(mode="constant", cval=cval)
            np.testing.assert_array_equal(
                filters.median(a, 3, **options),
                ndimage.median_filter(a, 3, **options),
                strict=True,
            )
    np.testing.assert_array_equal(
        filters.gaussian(volume, 1, truncate=2, mode="constant"),
        ndimage.gaussian_filter(volume, 1, truncate=2, mode="constant"),
        strict=True,
    )


def test_output_precision_and_single_derivative(monkeypatch):
    from qim3d.filters import _chunkprocessing

    # No mixed Gaussian kernel in the older analysis release.
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    legacy = SimpleNamespace(
        gaussian_zyx_into=lambda *a, **k: pytest.fail("integer intermediate")
    )
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: legacy)
    src = np.zeros((9, 9, 9), np.uint16)
    src[4, 4, 4] = 1
    dst = np.empty(src.shape, np.float32)
    assert filters.gaussian(src, 1, output=dst) is dst
    assert 0.063 < dst[4, 4, 4] < 0.064
    mask = src > 0
    with pytest.raises(RuntimeError):
        filters.minimum(mask, 3, output="bool")
    a = src.astype(float)
    options = dict(mode="nearest", order=(1, 0, 0))
    np.testing.assert_array_equal(
        filters.gaussian(a, 1, **options), ndimage.gaussian_filter(a, 1, **options)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.gaussian(a, 1, **options)
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.gaussian(src, 1, output="float32")


@pytest.mark.parametrize("kind", ["u4", "i4"])
def test_legacy_integer_sobel(monkeypatch, kind):
    from qim3d.filters import _chunkprocessing as cp

    def unexpected(*args, **kwargs):
        pytest.fail("the older solver would wrap integer intermediates")

    adapter = SimpleNamespace(tensor_plan=unexpected, sobel_magnitude_into=unexpected)
    monkeypatch.setattr(cp, "_package", lambda development: adapter)
    step = np.array([[0, 2**30 + 1]], dtype=kind)
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    expected = filters.sobel(step)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.sobel(step), expected, strict=True)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.sobel(step)


def test_float64_invalid_destinations(fallback):
    a = np.arange(105, dtype=np.float64).reshape(3, 5, 7)
    expected = ndimage.maximum_filter(a, 7)
    assert filters.maximum(a, 7, output=a) is a
    np.testing.assert_array_equal(a, expected)
    with pytest.raises(RuntimeError):
        filters.gaussian(a, 1, output=a[0])


def test_auto_mixed_gaussian_legacy_fallback(monkeypatch, volume):
    from qim3d.filters import _chunkprocessing

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    legacy = SimpleNamespace(
        gaussian_zyx_into=lambda *a, **k: pytest.fail("legacy mixed kernel")
    )
    monkeypatch.setattr(_chunkprocessing, "_package", lambda development: legacy)
    out = np.empty(volume.shape, dtype=np.float64)
    assert filters.gaussian(volume, 1, output=out) is out
    np.testing.assert_array_equal(
        out, ndimage.gaussian_filter(volume, 1, output=np.float64)
    )


def test_prior_matched_binding(monkeypatch, volume):
    from qim3d.filters import _chunkprocessing as cp

    def unexpected(*args, **kwargs):
        pytest.fail("passed a revision 2 request to the older binding")

    legacy = SimpleNamespace(
        load_matched=unexpected,
        label_into=unexpected,
        grey_plan=unexpected,
        median_plan=unexpected,
        gaussian_derivative_into=unexpected,
        gaussian_zyx_into=unexpected,
    )
    monkeypatch.setattr(cp, "_package", lambda development: legacy)
    for name, options in [
        ("maximum", dict(axes=(0, 2), mode=("nearest", "wrap"))),
        ("maximum", dict(output=np.float32)),
        ("median", dict(output=np.float64)),
        ("minimum", dict(output=np.float64)),
        ("gaussian", dict(order=1, output=np.float64)),
    ]:
        fn = getattr(filters, name)
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        expected = getattr(ndimage, name + "_filter")(volume, 3, **options)
        np.testing.assert_array_equal(fn(volume, 3, **options), expected, strict=True)
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with pytest.raises(RuntimeError, match="unavailable"):
            fn(volume, 3, **options)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    out = np.empty_like(volume, dtype=float)
    assert filters.Maximum(3, output=out)(volume) is out
    np.testing.assert_array_equal(out, ndimage.maximum_filter(volume, 3))
