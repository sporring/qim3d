"""Planar consumer contracts, including kernels without a public qim3d equivalent."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import _spatial, filters
from qim3d.processing._translation import _phase_correlation


@pytest.fixture
def backend(native_selection):
    package, selected = native_selection
    assert package.API_REVISION >= 11
    return selected


@pytest.mark.parametrize("shape", [(5, 9), (1, 7), (7, 1), (1, 1), (1, 5, 9)])
@pytest.mark.parametrize("selection", ["require", "auto"])
def test_filter_rank(backend, monkeypatch, shape, selection):
    monkeypatch.setenv("QIM3D_BACKEND", selection)
    src = np.arange(np.prod(shape), dtype="f4").reshape(shape)
    src.flat[0] = 43
    before = src.copy()
    src.flags.writeable = False
    for name in ("maximum", "minimum", "median", "gaussian", "sobel"):
        symbol = (
            "sobel_magnitude_into"
            if name == "sobel"
            else ("gaussian_zyx_into" if name == "gaussian" else name + "_into")
        )
        with patch.object(type(backend), symbol, wraps=getattr(backend, symbol)) as spy:
            if name == "sobel":
                actual = filters.sobel(src)
                expected = np.sqrt(
                    sum(ndimage.sobel(src, i) ** 2 for i in range(src.ndim))
                )
            else:
                dst = np.full_like(src, np.nan)
                scale = 0.8 if name == "gaussian" else 3
                actual = getattr(filters, name)(src, scale, output=dst)
                assert actual is dst
                expected = getattr(ndimage, name + "_filter")(src, scale)
            spy.assert_called_once()
            assert spy.call_args.args[0] is src
            assert spy.call_args.args[-1] is actual
            np.testing.assert_allclose(
                actual, expected, rtol=2e-5, atol=2e-5, strict=True
            )
            np.testing.assert_array_equal(src, before)


def test_planar_analysis(backend):
    y, x = np.indices((6, 11), dtype="f4")
    src = 3 * x * x - x * y + y * y
    before = src.copy()
    src.flags.writeable = False
    fields = tuple(np.full_like(src, np.nan) for _ in range(3))
    # Zero exterior including all four corners, independent of library stencils.
    p = np.pad(src, 1)
    dx = (p[1:-1, 2:] - p[1:-1, :-2]) / 2
    dy = (p[2:, 1:-1] - p[:-2, 1:-1]) / 2
    xx = p[1:-1, 2:] - 2 * src + p[1:-1, :-2]
    xy = (p[2:, 2:] - p[2:, :-2] - p[:-2, 2:] + p[:-2, :-2]) / 4
    yy = p[2:, 1:-1] - 2 * src + p[:-2, 1:-1]
    pair = fields[:2]
    assert backend.gradient2_into(src, pair) is pair
    np.testing.assert_array_equal(pair, (dx, dy))
    assert backend.hessian2_into(src, fields) is fields
    np.testing.assert_array_equal(fields, (xx, xy, yy))
    assert backend.sobel2_into(src, fields[0]) is fields[0]
    expected = np.hypot(*(ndimage.sobel(src, i, mode="constant") / 4 for i in (0, 1)))
    np.testing.assert_allclose(fields[0], expected, rtol=2e-5, atol=2e-5)
    scale = (0.0, 0)
    n = backend.structure_tensor_workspace_len(src.shape, 0, len(src), scale, scale)
    work = np.empty(n, "f4")
    assert backend.structure_tensor_into(src, scale, scale, work, fields) is fields
    np.testing.assert_array_equal(fields, (dx * dx, dx * dy, dy * dy))
    np.testing.assert_array_equal(src, before)


def test_stationary_xy(backend):
    y, x = np.indices((8, 12))
    src = 3 * (x - 6.25) ** 2 + (y - 2.75) ** 2
    src.flags.writeable = False
    points = np.empty(4, backend.critical_point_dtype(2))
    assert backend.extrema_into(src, points) == (1, None)
    np.testing.assert_allclose(points["position"][0], [6.25, 2.75], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(points["eigenvalues"][0], [6, 2])
    assert points["kind"][0] == 2  # Minimum


def test_disk_and_packed_anchors(backend):
    src = np.ones((7, 67), dtype="u1")
    src[2, 63] = 0
    src.flags.writeable = False
    out = np.empty_like(src)
    y, x = np.ogrid[-2:3, -2:3]
    disk = x * x + y * y <= 4
    assert backend.disk_into(src, "minimum", 2, out) is out
    np.testing.assert_array_equal(
        out, ndimage.minimum_filter(src, footprint=disk, mode="constant")
    )
    reflected = filters.minimum(src, footprint=disk)
    np.testing.assert_array_equal(
        reflected, ndimage.minimum_filter(src, footprint=disk)
    )
    assert out[0, 0] == 0 and reflected[0, 0] == 1
    packed, result, work = (backend.PackedMask.empty(src.shape) for _ in range(3))
    backend.pack_mask_into(src.view(bool), packed)
    backend.packed_zonohedral_into(packed, "erode", 1, result, scratch=work)
    backend.unpack_mask_into(result, out.view(bool))
    expected = np.zeros_like(src)
    expected[:-1, 1:] = src[:-1, 1:] & src[1:, 1:] & src[:-1, :-1] & src[1:, :-1]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("value", [0, 7])
def test_uniform_labels(backend, value):
    src = np.full((8, 13), value, "u1")
    src.flags.writeable = False
    with patch.object(type(backend), "label_into", wraps=backend.label_into) as call:
        labels, count = _spatial.label(src)
        call.assert_called_once()
        image, conn, dst, parents = call.call_args.args
        assert image is src and conn == 1 and dst is labels
        assert parents.size == (src.size + 1) // 2 + 1
    assert count == int(value != 0)
    np.testing.assert_array_equal(labels, np.full(src.shape, count, "i4"), strict=True)
    assert (src == value).all()


@pytest.mark.parametrize("volume", [False, True])
def test_border_edit_and_distances(backend, volume):
    src = np.full((5, 9), 7, "u1")
    src[0, :2] = 0
    src[2, 5:8] = 0
    if volume:
        src = src[None]
    before = src.copy()
    src.flags.writeable = False
    n = backend.label_workspace_len(src.shape, 1)
    scratch = np.empty(src.size, "u4"), np.empty(n, "u4"), np.empty(n, "u8")
    out = np.empty_like(src)
    assert backend.edit_into(src, 2, *scratch, out, fill=9) is out
    expected = src.copy()
    if not volume:
        expected[0, :2] = 9
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_allclose(
        _spatial.distance_transform_edt(src),
        ndimage.distance_transform_edt(src),
        rtol=0,
        atol=1e-12,
    )
    for mask in (src, np.ones_like(src)):
        radius = 3
        work = [
            np.empty(n)
            for n in backend.signed_distance_workspace(src.shape, len(src), radius)
        ]
        dst = np.empty(src.shape, "f4")
        assert backend.signed_distance_into(mask, radius, *work, dst) is dst
        inside = (
            ndimage.distance_transform_edt(mask)
            if not mask.all()
            else np.full(mask.shape, np.inf)
        )
        if volume:
            inside = np.minimum(inside, 1)
        signed = np.where(mask, -inside, ndimage.distance_transform_edt(mask == 0))
        signed[abs(signed) >= radius] = np.nan
        np.testing.assert_array_equal(dst, signed.astype("f4"), strict=True)
    np.testing.assert_array_equal(src, before)


def test_yx_sampling_and_layouts(backend, monkeypatch):
    src = np.arange(70, dtype="f4").reshape(5, 14)[:, ::2]
    src.flags.writeable = False
    coords = np.array([[0, 1.5, 4, -1], [6, 2.25, 0, 1]], dtype="f8")
    out = np.empty(4, "f4")
    with patch.object(type(backend), "sample_into", wraps=backend.sample_into) as call:
        assert _spatial.map_coordinates(src, coords, 1, out=out) is out
        assert call.call_args.args[0] is src and call.call_args.args[1] is coords
    np.testing.assert_array_equal(out, [12, 25.5, 56, 0])
    with pytest.raises(NotImplementedError):
        filters.gaussian(src, 1)
    with pytest.raises(NotImplementedError):
        _spatial.label(src.copy(), 3)
    with pytest.raises(NotImplementedError):
        _spatial.map_coordinates(src, coords[:1], 1)
    with pytest.raises(ValueError):
        _phase_correlation(src, src[None])
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_allclose(
        filters.gaussian(src, 1), ndimage.gaussian_filter(src, 1)
    )


def test_rejection_before_write(backend):
    src = np.arange(35, dtype="f4").reshape(5, 7)
    before = src.copy()
    dst = np.full_like(src, 42)
    other = np.full_like(src, 43)
    for action in (
        lambda: backend.gradient2_into(src, (dst, dst)),
        lambda: backend.gradient2_into(src, (dst, src)),
        lambda: backend.gradient2_into(src[None], (dst[None], other[None])),
        lambda: backend.gradient2_into(src[:, ::-1], (dst, other)),
        lambda: backend.maximum_into(src, dst[None]),
    ):
        with pytest.raises(ValueError):
            action()
        np.testing.assert_array_equal(src, before)
        assert np.all(dst == 42)
        assert np.all(other == 43)
    with pytest.raises(NotImplementedError):
        filters.maximum(src, 3, output=src)
    np.testing.assert_array_equal(src, before)


@pytest.mark.parametrize("shape", [(3, 8), (5, 7), (1, 5), (7, 1)])
def test_fft_yx(backend, shape):
    src = np.random.default_rng(42).standard_normal(shape, dtype="f4")
    before = src.copy()
    src.flags.writeable = False
    spectrum = np.empty((shape[0], shape[1] // 2 + 1), "c8")
    dst = np.empty_like(src)
    with backend.fft_plan(shape) as plan:
        work = np.empty(max(plan.workspace_len(), plan.workspace_len(True)), "f4")
        assert plan.forward_into(src, spectrum, work) is spectrum
        expected = np.fft.rfft2(src.astype("f8"))
        np.testing.assert_allclose(spectrum, expected, rtol=0, atol=2e-5)
        saved = spectrum.copy()
        assert plan.inverse_into(spectrum, dst, work) is dst
        np.testing.assert_array_equal(spectrum, saved)
        np.testing.assert_allclose(dst, src, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(src, before)
