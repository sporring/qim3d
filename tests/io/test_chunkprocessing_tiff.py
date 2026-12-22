"""Public TIFF I/O, with the separate native library explicitly selected."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

import qim3d


@pytest.fixture
def native(monkeypatch):
    if os.getenv("QIM3D_TEST_TIFF") != "1":
        pytest.skip("Set QIM3D_TEST_TIFF=1 with the matched TIFF binding")
    from qim3d.io import _storage

    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, required = _storage._binding("TIFF")
    assert required
    return adapter._library()


def assert_pixels(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_optional_tiff_library(tmp_path, monkeypatch):
    path = tmp_path / "image.tiff"
    data = np.arange(35, dtype=np.uint16).reshape(5, 7)
    monkeypatch.delenv("CHUNKPROCESSING_TIFF_LIB", raising=False)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    qim3d.io.save(path, data)
    assert_pixels(qim3d.io.load(path), data)
    monkeypatch.setenv("CHUNKPROCESSING_TIFF_LIB", str(tmp_path / "absent"))
    with pytest.raises(RuntimeError, match="TIFF"):
        qim3d.io.load(path)
    for mode in ("original", "auto"):
        monkeypatch.setenv("QIM3D_BACKEND", mode)
        assert_pixels(qim3d.io.load(path), data)


@pytest.mark.parametrize("shape", [(7, 9), (1, 7, 9), (5, 7, 9)])
@pytest.mark.parametrize("dtype", ["u1", "i2", "u8", "i8", "f4", "f8"])
def test_borrowed_pixels(native, tmp_path, shape, dtype):
    data = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    if data.dtype.kind == "f":
        data.flat[:4] = [-0.0, np.nan, np.inf, -np.inf]
    else:
        data.flat[:2] = [np.iinfo(dtype).min, np.iinfo(dtype).max]
    data.flags.writeable = False
    path = tmp_path / "søm.tif"
    planes = (data,) if data.ndim == 2 else data
    with patch.object(
        native, "cp_tiff_v1_write", wraps=native.cp_tiff_v1_write
    ) as write:
        assert qim3d.io.save(path, data) is None
        assert [c.args[2] for c in write.call_args_list] == [
            p.ctypes.data for p in planes
        ]
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].axes == ("YX" if data.ndim == 2 else "QYX")
        assert tif.pages[0].resolutionunit == 1
        assert_pixels(tif.asarray(), data)
    assert_pixels(tifffile.memmap(path), data)
    with patch.object(native, "cp_tiff_v1_read", wraps=native.cp_tiff_v1_read) as read:
        result = qim3d.io.load(path)
        assert_pixels(result, data)
        out = (result,) if result.ndim == 2 else result
        assert [c.args[3] for c in read.call_args_list] == [p.ctypes.data for p in out]


def test_examples(native):
    for path in sorted((Path(qim3d.__file__).parent / "examples").glob("*.tif")):
        expected = tifffile.imread(path)
        with patch.object(
            native, "cp_tiff_v1_read", wraps=native.cp_tiff_v1_read
        ) as read:
            assert_pixels(qim3d.io.load(path), expected)
            assert read.call_count == len(expected)


def test_big_endian_bigtiff(native, tmp_path, monkeypatch):
    path = tmp_path / "big.tif"
    data = np.arange(150, dtype="u2").reshape(5, 6, 5)
    tifffile.imwrite(path, data, byteorder=">", bigtiff=True, rowsperstrip=2)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(tifffile, "imread", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(path), data)


@pytest.mark.parametrize("depth", [1, 12])
def test_directory(native, tmp_path, depth):
    data = np.arange(depth * 35, dtype="i4").reshape(depth, 5, 7)
    with patch.object(
        native, "cp_tiff_v1_write", wraps=native.cp_tiff_v1_write
    ) as write:
        qim3d.io.save(tmp_path, data, basename="slice")
        assert write.call_count == depth
    for i, plane in enumerate(data):
        assert_pixels(
            tifffile.imread(tmp_path / f"slice{str(i).zfill(len(str(depth)))}.tif"),
            plane,
        )
    tifffile.imwrite(tmp_path / "other.tif", data[0])
    with patch.object(native, "cp_tiff_v1_read", wraps=native.cp_tiff_v1_read) as read:
        result = qim3d.io.load(tmp_path, contains="slice")
        assert type(result) is np.ndarray
        assert_pixels(result, data[0] if depth == 1 else data)
        assert read.call_count == depth


def test_deflate(native, tmp_path, monkeypatch):
    data = np.arange(350, dtype="u2").reshape(2, 7, 25)
    for mode, calls in (("auto", 0), ("require", 2)):
        monkeypatch.setenv("QIM3D_BACKEND", mode)
        path = tmp_path / f"{mode}.tif"
        with patch.object(
            native, "cp_tiff_v1_write", wraps=native.cp_tiff_v1_write
        ) as write:
            qim3d.io.save(path, data, compression=True)
            assert write.call_count == calls
        with tifffile.TiffFile(path) as tif:
            assert tif.pages[0].compression in (8, 32946)
            assert_pixels(tif.asarray(), data)
        with patch.object(
            native, "cp_tiff_v1_read", wraps=native.cp_tiff_v1_read
        ) as read:
            assert_pixels(qim3d.io.load(path), data)
            assert read.call_count == calls


def test_fallbacks(native, tmp_path, monkeypatch):
    data = np.arange(5 * 16 * 16, dtype="u1").reshape(5, 16, 16)
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, data)
    tiled = tmp_path / "tiles.tif"
    tifffile.imwrite(tiled, data, tile=(16, 16))
    requests = [
        lambda: qim3d.io.load(path, virtual_stack=True),
        lambda: qim3d.io.load(tiled),
        lambda: qim3d.io.save(path, data, replace=True),
        lambda: qim3d.io.save(tmp_path / "view.tif", data[:, :, ::2]),
        lambda: qim3d.io.save(tmp_path / "rgb.tif", data[:3]),
        lambda: qim3d.io.save(tmp_path / "image.ome.tif", data),
        lambda: qim3d.io.save(tmp_path, data, basename="cut", sliced_dim=1),
    ]
    for request in requests:
        with pytest.raises(NotImplementedError):
            request()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with (
        patch.object(native, "cp_tiff_v1_read", side_effect=AssertionError),
        patch.object(native, "cp_tiff_v1_write", side_effect=AssertionError),
    ):
        assert isinstance(requests[0](), np.memmap)
        assert_pixels(requests[1](), data)
        for request in requests[2:]:
            request()
        assert_pixels(tifffile.imread(tmp_path / "view.tif"), data[:, :, ::2])
        assert_pixels(qim3d.io.load(tmp_path / "rgb.tif"), data[:3])
        assert_pixels(tifffile.imread(tmp_path / "cut01.tif"), data[:, 1, :])


def test_directory_checks_late_unsupported_page(native, tmp_path, monkeypatch):
    data = np.arange(512, dtype="u2").reshape(2, 16, 16)
    tifffile.imwrite(tmp_path / "a0.tif", data[0])
    tifffile.imwrite(tmp_path / "a1.tif", data[1], tile=(16, 16))
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(native, "cp_tiff_v1_read", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(tmp_path, contains="a"), data)


def test_no_retry_after_failure(native, tmp_path, monkeypatch):
    data = np.arange(70, dtype="u2").reshape(2, 5, 7)
    path = tmp_path / "failed.tif"
    with patch.object(
        native, "cp_tiff_v1_write", side_effect=[0, OSError("write failed")]
    ):
        with pytest.raises(OSError, match="write failed"):
            qim3d.io.save(path, data)
    assert not list(tmp_path.iterdir())
    # PackBits exercises the automatic read path even for a multipage series.
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    tifffile.imwrite(path, data, compression="packbits")
    with patch.object(
        native, "cp_tiff_v1_read", side_effect=[0, OSError("read failed")]
    ):
        with pytest.raises(OSError, match="read failed"):
            qim3d.io.load(path)


def test_auto_selection(native, tmp_path, monkeypatch):
    data = np.arange(70, dtype="u2").reshape(2, 5, 7)
    path = tmp_path / "volume.tif"
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with (
        patch.object(native, "cp_tiff_v1_write", side_effect=AssertionError),
        patch.object(native, "cp_tiff_v1_read", side_effect=AssertionError),
    ):
        qim3d.io.save(path, data)
        assert_pixels(qim3d.io.load(path), data)
        qim3d.io.save(tmp_path, data, basename="slice")
    with patch.object(tifffile, "imread", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(tmp_path, contains="slice"), data)
        assert_pixels(qim3d.io.load(tmp_path / "slice0.tif"), data[0])


@pytest.mark.parametrize("dtype", ["?", "f2", "c8"])
def test_unsupported_scalar_inputs(native, tmp_path, monkeypatch, dtype):
    data = np.eye(7, dtype=dtype)
    path = tmp_path / "a0.tif"
    tifffile.imwrite(path, data)
    with pytest.raises(NotImplementedError):
        qim3d.io.load(path)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert_pixels(qim3d.io.load(path), data)
    assert_pixels(qim3d.io.load(tmp_path, contains="a"), data)


def test_late_existing_destination(native, tmp_path):
    data = np.arange(70, dtype="u2").reshape(2, 5, 7)
    existing = tmp_path / "slice1.tif"
    tifffile.imwrite(existing, data[0])
    with pytest.raises(NotImplementedError):
        qim3d.io.save(tmp_path, data, basename="slice")
    assert not (tmp_path / "slice0.tif").exists()
    assert_pixels(tifffile.imread(existing), data[0])


def test_geotiff_pixel_io(native, tmp_path):
    source = tmp_path / "georeferenced.tif"
    dest = tmp_path / "pixels.tif"
    data = np.arange(63, dtype="u2").reshape(7, 9)
    tifffile.imwrite(
        source,
        data,
        extratags=[
            (33550, "d", 3, (2.0, 2.0, 0.0), False),  # ModelPixelScale
            (33922, "d", 6, (0.0, 0.0, 0.0, 100.0, 200.0, 0.0), False),  # ModelTiepoint
            (34735, "H", 8, (1, 1, 0, 1, 1024, 0, 1, 1), False),  # GeoKeyDirectory
        ],
    )
    with tifffile.TiffFile(source) as tif:
        assert tif.is_geotiff
    with patch.object(tifffile, "imread", side_effect=AssertionError):
        pixels = qim3d.io.load(source, return_metadata=True)
    assert_pixels(pixels, data)
    qim3d.io.save(dest, pixels)
    with tifffile.TiffFile(dest) as tif:
        assert not tif.is_geotiff
        assert_pixels(tif.asarray(), data)
