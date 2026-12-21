"""Whole-volume compatibility and opt-in checks against the spatial ABI."""

import os
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import operations, segmentation
from qim3d.filters import _chunkprocessing as cp
from qim3d.operations._slicing_operations import _Slicer


@pytest.fixture
def native(monkeypatch):
    if os.getenv("QIM3D_TEST_NATIVE") != "1":
        pytest.skip("set QIM3D_TEST_NATIVE=1 for ABI tests")
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    assert lib is not None
    return adapter, lib


@pytest.fixture
def volume():
    a = np.random.default_rng(42).integers(0, 65536, (5, 6, 9), dtype="u2")
    a.flags.writeable = False
    return a


def test_spatial_fallback(monkeypatch, volume):
    from qim3d import _spatial

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.delenv("CHUNKPROCESSING_LIB", raising=False)
    mask = volume > 40000
    np.testing.assert_array_equal(
        segmentation.connected_components(mask).labels, ndimage.label(mask)[0]
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        segmentation.connected_components(mask)
    monkeypatch.setattr(cp, "_load", lambda path: (object(), object()))
    with pytest.raises(NotImplementedError):
        _spatial.zoom(volume, 2, order=1)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(
        _spatial.zoom(volume, 2, order=1), ndimage.zoom(volume, 2, order=1)
    )
    legacy = SimpleNamespace(label_into=None, load_matched=None)
    monkeypatch.setattr(cp, "_load", lambda path: (legacy, object()))
    np.testing.assert_array_equal(
        _spatial.zoom(volume, 2, order=3), ndimage.zoom(volume, 2, order=3)
    )
    np.testing.assert_array_equal(
        _spatial.distance_transform_edt(mask[0]),
        ndimage.distance_transform_edt(mask[0]),
    )
    # A matched older adapter must still defer transposed sources.
    np.testing.assert_array_equal(
        _spatial.zoom(volume.T, 2, order=0), ndimage.zoom(volume.T, 2, order=0)
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(NotImplementedError):
        _spatial.zoom(volume.T, 2, order=0)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    monkeypatch.setattr(
        cp, "_load", lambda path: pytest.fail("unexpected native probe")
    )
    for src, factor, order in [
        (volume[::-1], 2, 1),
        (mask, 2, 3),
        (volume, 0.01, 1),
        (mask, 2, 1),
        (volume.astype(">u2"), 1, 0),
    ]:
        np.testing.assert_array_equal(
            _spatial.zoom(src, factor, order=order),
            ndimage.zoom(src, factor, order=order),
        )
    with pytest.raises(RuntimeError):
        segmentation.connected_components(mask[0])
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    segmentation.connected_components(mask)


@pytest.mark.parametrize("connectivity", [1, 2, 3])
def test_components(native, connectivity):
    _, lib = native
    src = np.zeros((4, 5, 11), "f4")
    src[0, 0, 0] = np.nan
    src[0, 1, 1] = -1
    src[1, 2, 2] = src[-1, -1, -1] = 1
    src.flags.writeable = False
    labels, count = ndimage.label(
        src, ndimage.generate_binary_structure(3, connectivity)
    )
    with patch.object(lib, "cp_v1_label_f32", wraps=lib.cp_v1_label_f32) as call:
        cc = segmentation.connected_components(src, connectivity)
        call.assert_called_once()
        assert call.call_args.args[3] == src.ctypes.data
    np.testing.assert_array_equal(cc.labels, labels, strict=True)
    assert len(cc) == count
    with patch.object(lib, "cp_v1_boxes_i32", wraps=lib.cp_v1_boxes_i32) as call:
        assert cc.get_bounding_box() == ndimage.find_objects(labels)
        call.assert_called_once()
    assert cc.get_bounding_box(count) == [ndimage.find_objects(labels)[-1]]
    np.testing.assert_array_equal(cc.get_cc(count, crop=True), np.ones((1, 1, 1), bool))
    cc.labels[cc.labels == 1] = 0
    assert cc.get_bounding_box() == ndimage.find_objects(cc.labels)
    assert cc.get_bounding_box(1) == []
    cc.labels.fill(0)
    assert cc.get_bounding_box() == []


def test_distance_and_watershed(native, volume, monkeypatch):
    from qim3d import _spatial

    _, lib = native
    for src in (volume > 36000, np.ones((2, 1, 3), bool), np.zeros((1, 3, 5), "u1")):
        np.testing.assert_array_equal(
            _spatial.distance_transform_edt(src),
            ndimage.distance_transform_edt(src),
            strict=True,
        )
    mask = volume > 40000
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    labels, n = segmentation.watershed(mask, 1)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with (
        patch.object(lib, "cp_v1_edt_u8", wraps=lib.cp_v1_edt_u8) as edt,
        patch.object(lib, "cp_v1_label_u8", wraps=lib.cp_v1_label_u8) as label,
    ):
        actual, count = segmentation.watershed(mask, 1)
        edt.assert_called_once()
        label.assert_called_once()
    assert n == count
    np.testing.assert_array_equal(actual, labels, strict=True)


@pytest.mark.parametrize("order", [0, 1])
def test_resampling(native, volume, order):
    from qim3d import _spatial

    _, lib = native
    for src in [
        volume,
        volume[0],
        volume[:1].astype("f8"),
        volume.astype("i2"),
        volume > 30000,
    ]:
        if src.dtype == bool and order:
            continue
        for grid in (False, True):
            kw = dict(
                grid_mode=grid,
                mode="grid-constant" if grid else "constant",
                order=order,
            )
            factors = np.array([1.5, 0.5, 1.25][-src.ndim :])
            expected = ndimage.zoom(src, factors, **kw)
            actual = _spatial.zoom(src, factors, **kw)
            tol = 2e-12 if src.dtype.kind == "f" else 0
            np.testing.assert_allclose(
                actual, expected, rtol=tol, atol=tol, strict=True
            )
    coords = np.array([[0, -0.5, 4, 4.1], [1, 1, 2, 1], [2.5, 3, 8, 3]])
    for mode in ("constant", "nearest"):
        kw = dict(order=order, mode=mode)
        with patch.object(lib, "cp_v1_sample_u16", wraps=lib.cp_v1_sample_u16) as call:
            result = _spatial.map_coordinates(volume, coords, **kw)
            call.assert_called_once()
            assert call.call_args.args[3] == volume.ctypes.data
            assert call.call_args.args[8] == result.ctypes.data
        np.testing.assert_array_equal(
            result, ndimage.map_coordinates(volume, coords, **kw), strict=True
        )


@pytest.mark.parametrize("angle", [17.25, 30, 45, 90, -180])
def test_rotation(native, volume, angle):
    from qim3d import _spatial

    axes = np.array([2, 0])
    np.testing.assert_array_equal(
        _spatial.rotate(volume, angle, axes, order=1),
        ndimage.rotate(volume, angle, axes, order=1),
        strict=True,
    )


@pytest.mark.parametrize("order", [0, 1])
def test_warps(native, monkeypatch, volume, order):
    _, lib = native
    slicer = _Slicer(volume.shape)
    slicer.update_orientation_vectors(np.array([1.0, 2.0, 3.0]))
    calls = [
        lambda: operations.stretch(volume, 3, -1, 1, order=order),
        lambda: operations.shear3d(volume, 2, -3, 1, 2, -1, 3, order=order),
        lambda: operations.shear3d(volume, x_shift_z=1, order=order),
        lambda: operations.curve_warp(volume, 1.25, -2.5, order=order),
    ]
    calls += [
        lambda axis=axis: operations.center_twist(volume, 37, axis, order)
        for axis in "xyz"
    ]
    calls += [
        lambda axis=axis: slicer.get_slice(volume, 7, 11, axis, order)
        for axis in range(3)
    ]
    for fn in calls:
        monkeypatch.setenv("QIM3D_BACKEND", "original")
        expected = fn()
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with patch.object(lib, "cp_v1_sample_u16", wraps=lib.cp_v1_sample_u16) as call:
            actual = fn()
            call.assert_called_once()
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_no_grids_or_retry(native, monkeypatch, volume):
    _, lib = native
    monkeypatch.setattr(np, "meshgrid", lambda *a, **kw: pytest.fail("dense grid"))
    operations.stretch(volume, 1)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(lib, "cp_v1_sample_u16", return_value=3) as call:
        with pytest.raises(RuntimeError, match="Native execution"):
            operations.stretch(volume, 1)
        call.assert_called_once()


def test_ome_zoom_stays_lazy(native, monkeypatch):
    import dask.array as da

    from qim3d.io._ome_zarr import OMEScaler

    _, lib = native
    src = np.arange(8 * 12 * 16, dtype="u2").reshape(8, 12, 16)
    blocks = da.from_array(src, chunks=(4, 6, 8)).map_blocks(
        np.ascontiguousarray, dtype=src.dtype
    )
    scaler = OMEScaler(order=1, max_layer=1)
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    reference = scaler.scaleZYXdask(blocks)[-1]
    expected = reference.compute(scheduler="synchronous")
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with patch.object(lib, "cp_v1_sample_u16", wraps=lib.cp_v1_sample_u16) as call:
        result = scaler.scaleZYXdask(blocks)[-1]
        assert result.chunks == reference.chunks
        call.assert_not_called()
        np.testing.assert_array_equal(
            result.compute(scheduler="synchronous"), expected, strict=True
        )
        assert call.call_count == 8
    np.testing.assert_array_equal(
        scaler.scaleZYX(src)[-1], ndimage.zoom(src, 0.5, order=1), strict=True
    )


def test_sampling_borrowed_coordinates(native, monkeypatch, volume):
    from qim3d import _spatial

    coords = np.array([[5.1], [4.5], [-0.6]])
    coords.flags.writeable = False
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    actual = _spatial.map_coordinates(volume, coords, 1, "nearest")
    np.testing.assert_array_equal(
        actual, ndimage.map_coordinates(volume, coords, order=1, mode="nearest")
    )
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    _, lib = native
    with patch.object(lib, "cp_v1_sample_u16", wraps=lib.cp_v1_sample_u16) as call:
        assert _spatial.map_coordinates(volume, coords, 1, "nearest")[0] == 27735
        call.assert_called_once()
    np.testing.assert_array_equal(coords, [[5.1], [4.5], [-0.6]])
    # Older bindings need the host correction and cannot modify borrowed fields.
    with patch.object(
        cp, "_load", return_value=(SimpleNamespace(label_into=True), lib)
    ):
        with pytest.raises(NotImplementedError):
            _spatial.map_coordinates(volume, coords, 1, "nearest")
    with pytest.raises(NotImplementedError):
        _spatial.map_coordinates(volume, np.full((3, 1), np.nan), 0)


def test_direct_shear(native, monkeypatch, volume):
    adapter, lib = native
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    expected = operations.shear3d(volume, 2, -3, 1, 2, -1, 3)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    monkeypatch.setattr(
        np, "linspace", lambda *args: pytest.fail("explicit coordinates")
    )
    with (
        patch.object(adapter, "shear_plan", wraps=adapter.shear_plan) as plan,
        patch.object(lib, "cp_v1_sample_u16", wraps=lib.cp_v1_sample_u16) as call,
    ):
        result = operations.shear3d(volume, 2, -3, 1, 2, -1, 3)
        call.assert_called_once()
        plan.assert_called_once()
    np.testing.assert_array_equal(result, expected, strict=True)
    assert result[4, 3, 2] == 27735


@pytest.mark.parametrize("dtype,tol", [("f4", 2e-5), ("f8", 1e-10)])
@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_splines(native, volume, monkeypatch, dtype, tol, order):
    from qim3d import _spatial

    _, lib = native
    src = volume.astype(dtype) / 65536.0
    src.flags.writeable = False
    symbol = f"cp_v1_spline_f{src.itemsize * 8}"
    coords = np.array([[0, -0.5, 4, 4.1], [1, 1, 2, 1], [2.5, 3, 8, 3]])
    for fn in [
        lambda: _spatial.zoom(src[0], 1.25, order=order),
        lambda: _spatial.zoom(
            src[:1], 1.5, order=order, mode="grid-constant", grid_mode=True
        ),
        lambda: _spatial.map_coordinates(src, coords, order, "nearest"),
        lambda: operations.stretch(src, 1, order=order),
        lambda: operations.shear3d(src, x_shift_z=1, order=order),
        lambda: _spatial.rotate(src[0], 31, (0, 1), order),
    ]:
        monkeypatch.setenv("QIM3D_BACKEND", "original")
        expected = fn()
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            actual = fn()
            spy.assert_called_once()
            args = spy.call_args.args
            assert args[3] == src.ctypes.data and args[8] == actual.ctypes.data
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, strict=True)
    with pytest.raises(NotImplementedError):
        _spatial.zoom(src, 2, order=order, prefilter=False)
    with pytest.raises(NotImplementedError):
        _spatial.zoom(volume.astype(bool), 2, order=order)


@pytest.mark.parametrize("grid", [False, True])
def test_spline_workspace_and_failure(native, monkeypatch, volume, grid):
    from qim3d import _spatial

    _, lib = native
    src = volume.astype(np.float32)
    kw = dict(order=3, grid_mode=grid, mode="grid-constant" if grid else "constant")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(lib, "cp_v1_spline_f32", wraps=lib.cp_v1_spline_f32) as spy:
        _spatial.zoom(src, 0.75, **kw)
        spy.assert_called_once()
        assert spy.call_args.args[-1] == np.prod(
            np.array(src.shape) + (24 if grid else 0)
        )
    with patch.object(lib, "cp_v1_spline_f32", return_value=3) as spy:
        with pytest.raises(RuntimeError, match="Native execution"):
            _spatial.zoom(src, 0.75, **kw)
        spy.assert_called_once()


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_integer_spline(native, volume, order):
    from qim3d import _spatial

    _, lib = native
    with patch.object(lib, "cp_v1_spline_u16", wraps=lib.cp_v1_spline_u16) as spy:
        actual = _spatial.zoom(volume, 1.25, order=order)
        spy.assert_called_once()
        assert spy.call_args.args[3] == volume.ctypes.data
        assert spy.call_args.args[8] == actual.ctypes.data
    np.testing.assert_array_equal(
        actual, ndimage.zoom(volume, 1.25, order=order), strict=True
    )
    src = np.array([[0, 0, 255, 255]], dtype="u1")
    coords = np.array([[0, 0, 0, 0], [0, 0.5, 2.5, 3]])
    np.testing.assert_array_equal(
        _spatial.map_coordinates(src, coords, order, "nearest"), src[0], strict=True
    )
    with pytest.raises(NotImplementedError):
        _spatial.rotate(volume, 20, (1, 2), order)


def test_yx_objects(native, monkeypatch):
    from qim3d import _spatial

    _, lib = native
    a = np.eye(4, 5, dtype=bool)
    a.flags.writeable = False
    for connectivity, count in [(1, 4), (2, 1)]:
        labels, n = _spatial.label(a, connectivity)
        assert count == n
        np.testing.assert_array_equal(
            labels,
            ndimage.label(a, ndimage.generate_binary_structure(2, connectivity))[0],
        )
    labels[3, 3] = 3
    with patch.object(lib, "cp_v1_boxes_yx_i32", wraps=lib.cp_v1_boxes_yx_i32) as spy:
        assert _spatial.boxes(labels, None) == [
            (slice(0, 3), slice(0, 3)),
            None,
            (slice(3, 4), slice(3, 4)),
        ]
        spy.assert_called_once()
    np.testing.assert_array_equal(
        _spatial.distance_transform_edt(np.ones((2, 2), bool)),
        np.sqrt([[1, 2], [4, 5]]),
    )
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    expected = segmentation.watershed(a, 1)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with (
        patch.object(lib, "cp_v1_label_u8", wraps=lib.cp_v1_label_u8) as label,
        patch.object(lib, "cp_v1_edt_u8", wraps=lib.cp_v1_edt_u8) as edt,
    ):
        actual, n = segmentation.watershed(a, 1)
        label.assert_called_once()
        edt.assert_called_once()
    assert n == expected[1]
    np.testing.assert_array_equal(actual, expected[0], strict=True)


def test_integer_spline_half_tie(native):
    from qim3d import _spatial

    # Quadratic interpolation at y=1.5 gives (c1+c2)/2. Solving the
    # mirror-boundary coefficient equations gives c1+c2 = 45 exactly.
    src = np.array([[63], [5], [49], [36]], dtype="i1")
    for sign in (-1, 1):
        assert _spatial.zoom(sign * src, 1.3, 2)[2, 0] == sign * 23


@pytest.mark.parametrize("dtype,kind", [(np.int64, "i64"), (np.uint64, "u64")])
@pytest.mark.parametrize("rank", [2, 3])
def test_integer64_objects(native, dtype, kind, rank):
    from qim3d import _spatial

    _, lib = native
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    src = np.array([[low or high, 0, high, 0, 0], [1, 2**53 + 1, 1, 0, high]], dtype)
    if rank == 3:
        src = src[None]
    src.flags.writeable = False
    for conn in range(1, rank + 1):
        symbol = "cp_v1_label_" + kind
        with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
            labels, count = _spatial.label(src, conn)
            spy.assert_called_once()
            assert spy.call_args.args[3] == src.ctypes.data
        assert count == 2
        expected = np.array([[1, 0, 1, 0, 0], [1, 1, 1, 0, 2]], np.int32).reshape(
            src.shape
        )
        np.testing.assert_array_equal(labels, expected, strict=True)
    symbol = "cp_v1_edt_" + kind
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
        distances = _spatial.distance_transform_edt(src)
        spy.assert_called_once()
        assert spy.call_args.args[3] == src.ctypes.data
    np.testing.assert_array_equal(
        distances, ndimage.distance_transform_edt(src != 0), strict=True
    )


@pytest.mark.parametrize("dtype,kind", [(np.int64, "i64"), (np.uint64, "u64")])
def test_integer64_sampling(native, dtype, kind):
    from qim3d import _spatial

    _, lib = native
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    src = np.array([[high - 1, high], [low, high]], dtype)
    src.flags.writeable = False
    coords = np.array(
        [[0, 0, 0, 0, 1, 1], [-0.01, np.nextafter(0.5, 0), 0.5, 1, 0.5, 2]]
    )
    coords.flags.writeable = False
    symbol = "cp_v1_sample_" + kind
    for order in (0, 1):
        # The signed midpoint is -0.5. The unsigned one is 2**63 - 0.5.
        middle = high if order == 0 else (-1 if low else 2**63)
        for mode in ("constant", "nearest"):
            with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
                out = _spatial.map_coordinates(src, coords, order, mode)
                spy.assert_called_once()
                args = spy.call_args.args
                assert args[3] == src.ctypes.data and args[8] == out.ctypes.data
                assert args[-2:] == tuple(row.ctypes.data for row in coords)
            edges = (0, 0) if mode == "constant" else (high - 1, high)
            assert out.dtype == dtype
            assert out.tolist() == [edges[0], high - 1, high, high, middle, edges[1]]
    vol = np.broadcast_to(src, (3, 2, 2)).copy()
    np.testing.assert_array_equal(operations.stretch(vol, order=1), vol, strict=True)
    np.testing.assert_array_equal(operations.shear3d(vol, order=0), vol, strict=True)


@pytest.mark.parametrize("dtype,offset", [(np.int64, -(2**60)), (np.uint64, 2**63)])
def test_integer64_oblique_slice(native, monkeypatch, dtype, offset):
    from qim3d import _spatial

    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    src = np.arange(1000, dtype=dtype).reshape(10, 10, 10) + offset
    src.flags.writeable = False
    with patch.object(
        _spatial, "map_coordinates", wraps=_spatial.map_coordinates
    ) as sample:
        result = operations.get_random_slice(src, width=5, length=8, seed=0)
    sample.assert_called_once()
    assert sample.call_args.args[0] is src
    coords = sample.call_args.args[1]
    # Linear interpolation of this affine ramp has a closed form. Evaluate
    # the exact binary coordinates and round only after summing all axes.
    expected = np.zeros((5, 8), dtype)
    for i, j in np.ndindex(expected.shape):
        z, y, x = map(Fraction.from_float, coords[:, i, j])
        if all(0 <= c <= 9 for c in (z, y, x)):
            value = offset + 100 * z + 10 * y + x
            expected[i, j] = int(
                value + (Fraction(1, 2) if value >= 0 else Fraction(-1, 2))
            )
    assert expected.any()
    np.testing.assert_array_equal(result, expected, strict=True)


def test_channel_last_slice(monkeypatch, volume):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    for invalid in (volume[0], volume[..., None, None], volume[..., None][..., :0]):
        with pytest.raises(ValueError, match="ZYX"):
            operations.get_random_slice(invalid, 3, 5, seed=42)
    rgb = np.stack((volume, volume // 2, volume // 4), axis=-1)
    actual = operations.get_random_slice(rgb, 3, 5, seed=42)
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    expected = np.stack(
        [operations.get_random_slice(rgb[..., i], 3, 5, seed=42) for i in range(3)],
        axis=-1,
    )
    np.testing.assert_array_equal(actual, expected, strict=True)
    swapped = rgb.astype(rgb.dtype.newbyteorder("S"))
    np.testing.assert_array_equal(
        operations.get_random_slice(swapped, 3, 5, seed=42), expected, strict=True
    )
