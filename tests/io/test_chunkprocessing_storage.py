"""Public local storage integration tests. Native libraries are optional."""

import os
from importlib import import_module
from unittest.mock import patch

import dask.array as da
import h5py
import numpy as np
import pytest
import zarr

import qim3d


def assert_pixels(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def native(format_name, monkeypatch):
    if os.getenv(f"QIM3D_TEST_{format_name.upper()}") != "1":
        pytest.skip(f"Set QIM3D_TEST_{format_name.upper()}=1 for native storage tests")
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    try:
        adapter = import_module("bindings.python.chunkprocessing_" + format_name)
    except ImportError:
        adapter = import_module("chunkprocessing_" + format_name)
    return adapter._library()


@pytest.fixture
def hdf(monkeypatch):
    return native("hdf5", monkeypatch)


@pytest.fixture
def store(monkeypatch):
    return native("zarr", monkeypatch)


@pytest.mark.parametrize(("extension", "name"), [("h5", "HDF5"), ("zarr", "ZARR")])
def test_optional_storage(tmp_path, monkeypatch, extension, name):
    key = f"CHUNKPROCESSING_{name}_LIB"
    path = tmp_path / f"data.{extension}"
    data = np.arange(35, dtype=np.uint16).reshape(5, 7)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    monkeypatch.delenv(key, raising=False)
    qim3d.io.save(path, data)
    assert_pixels(qim3d.io.load(path), data)
    monkeypatch.setenv(key, str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match=name):
        qim3d.io.load(path)
    for mode in ("original", "auto"):
        monkeypatch.setenv("QIM3D_BACKEND", mode)
        assert_pixels(qim3d.io.load(path), data)


@pytest.mark.parametrize("compression", [True, False])
@pytest.mark.parametrize("dtype", ["u8", "i8", "f4", "f8"])
def test_hdf_regions(hdf, tmp_path, compression, dtype):
    path = tmp_path / "vol.h5"
    data = np.arange(5 * 67 * 75, dtype=dtype).reshape(5, 67, 75)
    if data.dtype.kind == "f":
        data.flat[:4] = [-0.0, np.inf, -np.inf, np.nan]
    else:
        data.flat[:2] = [np.iinfo(dtype).min, np.iinfo(dtype).max]
    data.flags.writeable = False
    with patch.object(hdf, "cp_hdf5_v1_write", wraps=hdf.cp_hdf5_v1_write) as write:
        assert qim3d.io.save(path, data, compression=compression) is None
        assert [c.args[2] for c in write.call_args_list] == [data.ctypes.data]
    with h5py.File(path) as f:
        d = f["dataset"]
        assert d.compression == ("gzip" if compression else None)
        assert d.compression_opts == (4 if compression else None)
        assert_pixels(d[()], data)
    with patch.object(hdf, "cp_hdf5_v1_read", wraps=hdf.cp_hdf5_v1_read) as read:
        result = qim3d.io.load(path)
        assert_pixels(result, data)
        assert [c.args[2] for c in read.call_args_list] == [result.ctypes.data]


def test_hdf_selection(hdf, tmp_path, monkeypatch):
    data = np.arange(315, dtype="u2").reshape(5, 7, 9)
    path = tmp_path / "series.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "entry/data",
            data=data,
            chunks=(2, 4, 5),
            compression="gzip",
            shuffle=True,
            fletcher32=True,
        )
        d.attrs["unit"] = "mm"
        f.create_dataset("other", data=data[0])
        f.create_dataset("extra", data=7).attrs["name"] = "test"
    with pytest.raises(ValueError, match="multiple datasets"):
        qim3d.io.load(path)
    with pytest.raises(ValueError, match="Did you mean"):
        qim3d.io.load(path, dataset_name="entry/dato")
    result, metadata = qim3d.io.load(
        path, dataset_name="entry/data", return_metadata=True
    )
    assert_pixels(result, data)
    assert metadata["entry/data"]["unit"] == "mm"
    assert metadata["extra"]["value"] == 7
    assert not np.shares_memory(metadata["entry/data"]["value"], result)
    assert_pixels(metadata["entry/data"]["value"], data)
    with patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(path, dataset_name="entry/data"), data)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(hdf, "cp_hdf5_v1_read", side_effect=AssertionError):
        lazy = qim3d.io.load(path, dataset_name="entry/data", virtual_stack=True)
        assert isinstance(lazy, h5py.Dataset)
        assert_pixels(lazy[()], data)
        lazy.file.close()


@pytest.mark.parametrize("dtype", [">u2", "?", "c8"])
def test_hdf_fallbacks(hdf, tmp_path, monkeypatch, dtype):
    path = tmp_path / "test.h5"
    data = np.eye(9, dtype=dtype)
    with h5py.File(path, "w") as f:
        f.create_dataset("image", data=data)
    with pytest.raises(NotImplementedError):
        qim3d.io.load(path)
    with pytest.raises(NotImplementedError):
        qim3d.io.save(path, data, replace=True)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert_pixels(qim3d.io.load(path), data)
    qim3d.io.save(path, data[::-1], replace=True)
    assert_pixels(qim3d.io.load(path), data[::-1])


@pytest.mark.parametrize("chunks", [(1, 7, 9), (2, 4, 5)])
@pytest.mark.parametrize("dtype", ["u8", "i2", "f8", "c8"])
def test_zarr_chunks(store, tmp_path, chunks, dtype):
    path = tmp_path / "volume.zarr"
    a = zarr.create_array(
        path, shape=(5, 7, 9), chunks=chunks, dtype=dtype, fill_value=7, zarr_format=3
    )
    data = np.arange(4 * 7 * 9, dtype=dtype).reshape(4, 7, 9)
    if data.dtype.kind in "fc":
        data.flat[:4] = [-0.0, np.inf, -np.inf, np.nan]
    else:
        data.flat[0] = np.iinfo(dtype).max
    a[:4] = data
    with patch.object(store, "cp_zarr_v1_read", wraps=store.cp_zarr_v1_read) as read:
        result = qim3d.io.load(path)
        assert_pixels(result, a[:])
        pointers = [c.args[3] for c in read.call_args_list]
        assert len(pointers) == a.nchunks
        if chunks[0] == 1:
            assert pointers == [plane.ctypes.data for plane in result]
        else:
            assert len(set(pointers)) == 1


@pytest.mark.parametrize("shape", [(7, 9), (65, 97, 129)])
def test_zarr_save(store, tmp_path, shape):
    path = tmp_path / "volume.zarr"
    data = np.arange(np.prod(shape), dtype="u2").reshape(shape)
    data.flags.writeable = False
    with patch.object(store, "cp_zarr_v1_write", wraps=store.cp_zarr_v1_write) as write:
        assert qim3d.io.save(path, data) is None
        stored = zarr.open_array(path, mode="r")
        assert_pixels(stored[:], data)
        assert write.call_count == stored.nchunks
        pointers = [c.args[3] for c in write.call_args_list]
        if len(shape) == 2:
            assert pointers == [data.ctypes.data]
        else:
            assert len(set(pointers)) == 1
    empty = tmp_path / "zeros.zarr"
    qim3d.io.save(empty, np.zeros_like(data))
    assert zarr.open_array(empty, mode="r").nchunks_initialized == 0


def test_zarr_fallbacks(store, tmp_path, monkeypatch):
    path = tmp_path / "v2.zarr"
    data = np.arange(315, dtype="u2").reshape(5, 7, 9)
    zarr.save(path, data, zarr_format=2)
    with pytest.raises(NotImplementedError):
        qim3d.io.load(path)
    with pytest.raises(NotImplementedError):
        qim3d.io.save(tmp_path / "bad.zarr", data[:, :, ::2])
    assert not (tmp_path / "bad.zarr").exists()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(store, "cp_zarr_v1_read", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(path), data)
        lazy = qim3d.io.load(path, virtual_stack=True)
        assert isinstance(lazy, zarr.Array)
        assert_pixels(lazy[:], data)
    qim3d.io.save(tmp_path / "dask.zarr", da.from_array(data, chunks=(1, 7, 9)))
    assert_pixels(zarr.load(tmp_path / "dask.zarr"), data)


@pytest.mark.parametrize("extension", ["h5", "zarr"])
def test_storage_failures(tmp_path, monkeypatch, extension):
    name = "hdf5" if extension == "h5" else "zarr"
    lib = native(name, monkeypatch)
    path = tmp_path / f"img.{extension}"
    data = np.arange(315, dtype="u2").reshape(5, 7, 9)
    with patch.object(lib, f"cp_{name}_v1_write", side_effect=OSError("write failed")):
        with pytest.raises(OSError, match="write failed"):
            qim3d.io.save(path, data, compression=True)
    if extension == "h5":
        assert not path.exists()
    other = tmp_path / f"input.{extension}"
    qim3d.io.save(other, data, compression=True)
    with patch.object(lib, f"cp_{name}_v1_read", side_effect=OSError("read failed")):
        with pytest.raises(OSError, match="read failed"):
            qim3d.io.load(other)


def test_hdf_auto(hdf, tmp_path, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    data = np.arange(315, dtype="u2").reshape(5, 7, 9)
    for compressed in (True, False):
        path = tmp_path / f"{compressed}.h5"
        with patch.object(hdf, "cp_hdf5_v1_write", wraps=hdf.cp_hdf5_v1_write) as write:
            qim3d.io.save(path, data, compression=compressed)
            assert write.call_count == int(compressed)
        with patch.object(hdf, "cp_hdf5_v1_read", wraps=hdf.cp_hdf5_v1_read) as read:
            assert_pixels(qim3d.io.load(path), data)
            assert read.call_count == int(compressed)
    with patch.object(hdf, "cp_hdf5_v1_read", side_effect=OSError("read failed")):
        with pytest.raises(OSError, match="read failed"):
            qim3d.io.load(tmp_path / "True.h5")


def test_zarr_auto(store, tmp_path, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    data = np.arange(315, dtype="u2").reshape(5, 7, 9)
    path = tmp_path / "raw.zarr"
    a = zarr.create_array(
        path,
        shape=data.shape,
        chunks=(2, 4, 5),
        dtype=data.dtype,
        compressors=None,
        zarr_format=3,
    )
    a[:] = data
    with patch.object(store, "cp_zarr_v1_read", wraps=store.cp_zarr_v1_read) as read:
        assert_pixels(qim3d.io.load(path), data)
        assert read.call_count == a.nchunks
    with patch.object(store, "cp_zarr_v1_read", side_effect=OSError("read failed")):
        with pytest.raises(OSError, match="read failed"):
            qim3d.io.load(path)
    default = tmp_path / "default.zarr"
    with (
        patch.object(store, "cp_zarr_v1_write", side_effect=AssertionError),
        patch.object(store, "cp_zarr_v1_read", side_effect=AssertionError),
    ):
        qim3d.io.save(default, data)
        assert_pixels(qim3d.io.load(default), data)


def test_zarr_oversized_chunk(store, tmp_path, monkeypatch):
    path = tmp_path / "oversized.zarr"
    a = zarr.create_array(
        path,
        shape=(5, 7),
        chunks=(20, 30),
        dtype="u2",
        fill_value=42,
        compressors=None,
        zarr_format=3,
    )
    with pytest.raises(NotImplementedError):
        qim3d.io.load(path)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(store, "cp_zarr_v1_read", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(path), a[:])


def test_zarr_member_and_big_endian_codec(store, tmp_path, monkeypatch):
    group = zarr.open_group(tmp_path / "members.zarr", mode="w", zarr_format=3)
    data = np.arange(5 * 7 * 9, dtype="u2").reshape(5, 7, 9)
    a = group.create_array(
        "0",
        shape=data.shape,
        chunks=(2, 4, 5),
        dtype=data.dtype,
        serializer=zarr.codecs.BytesCodec(endian="big"),
        compressors=[zarr.codecs.BloscCodec(cname="lz4")],
    )
    a[:] = data
    path = tmp_path / "members.zarr" / "0"
    with patch.object(zarr, "load", side_effect=AssertionError):
        assert_pixels(qim3d.io.load(path), data)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with zarr.config.set({"array.order": "F"}):
        result = qim3d.io.load(path)
        assert_pixels(result, data)
        assert result.flags.f_contiguous


def test_hdf_fill_and_host_layout(hdf, tmp_path, monkeypatch):
    source = tmp_path / "fill.h5"
    with h5py.File(source, "w") as f:
        d = f.create_dataset(
            "dataset",
            shape=(5, 7, 9),
            chunks=(2, 4, 5),
            compression="gzip",
            fillvalue=17,
            dtype="i4",
        )
        d[0] = 33
        expected = d[()]
    assert_pixels(qim3d.io.load(source), expected)
    target = tmp_path / "view.h5"
    with pytest.raises(NotImplementedError):
        qim3d.io.save(target, expected[..., ::2], compression=True)
    assert not target.exists()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(hdf, "cp_hdf5_v1_write", side_effect=AssertionError):
        qim3d.io.save(target, expected[..., ::2], compression=True)
    with h5py.File(target) as f:
        assert_pixels(f["dataset"][()], expected[..., ::2])


@pytest.mark.parametrize("bits", [0x80000000, 0x7F800001])
def test_zarr_sparse_float_bits(store, tmp_path, bits):
    path = tmp_path / "bits.zarr"
    data = np.zeros((5, 7), dtype="f4")
    data.view("u4")[0, 0] = bits
    with np.errstate(invalid="raise"):
        qim3d.io.save(path, data)
    assert_pixels(zarr.load(path), data)
