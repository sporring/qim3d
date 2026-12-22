"""Private adapters for ChunkProcessing's independent local storage libraries."""

import os
from importlib import import_module
from math import prod

import numpy as np
import zarr

_REAL = tuple(
    map(np.dtype, ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"))
)
_ZARR = _REAL + (np.dtype("c8"), np.dtype("c16"))


def _adapter(module, path):
    if path:
        # Keep paired source bindings available for explicit development builds.
        try:
            return import_module("bindings.python." + module)
        except ImportError:
            return import_module(module)

    try:
        adapter = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            return None
        raise
    # Standalone source modules have no bundled library.
    return adapter if adapter.__package__ == module else None


def _binding(name, *, prefer=True):
    """Select one optional format independently of the numerical library."""
    from qim3d.filters._chunkprocessing import backend

    mode = backend()
    path = os.getenv(f"CHUNKPROCESSING_{name}_LIB")
    if mode == "original" or (mode == "auto" and not prefer) or path == "":
        return None, False
    module = "chunkprocessing_" + name.lower()
    try:
        adapter = _adapter(module, path)
        if adapter is None:
            return None, False
        if path is None:
            path = import_module(module + "._asset").LIBRARY
        # Each binding caches a single library for the lifetime of the process.
        if adapter._library()._name != path:
            raise OSError("Native library path changed after initialization")
    except (ImportError, OSError, AttributeError) as exc:
        if mode == "require":
            raise RuntimeError(f"ChunkProcessing {name} binding unavailable") from exc
        return None, False
    return adapter, mode == "require"


def _unsupported(required, name):
    if required:
        raise NotImplementedError(f"Unsupported ChunkProcessing {name} request")
    return NotImplemented


def _source(data, types):
    if (
        type(data) is not np.ndarray
        or not 1 <= data.ndim <= 5
        or not data.size
        or not data.flags.c_contiguous
        or not data.flags.aligned
        or data.dtype.metadata is not None
        or data.dtype not in types
    ):
        return False
    owner = data
    while type(owner.base) is np.ndarray:
        owner = owner.base
    return (
        owner.flags.owndata
        and 0 <= data.ctypes.data - owner.ctypes.data <= owner.nbytes - data.nbytes
    )


def read_hdf5(path, dataset):
    cp, required = _binding("HDF5")
    if cp is None:
        return NotImplemented
    if (
        not 2 <= dataset.ndim <= 5
        or not dataset.size
        or dataset.dtype not in _REAL
        or dataset.dtype.metadata is not None
        or dataset.is_virtual
        or dataset.external
    ):
        return _unsupported(required, "HDF5")
    if not required and dataset.compression != "gzip":
        return NotImplemented
    try:
        reader = cp.Hdf5Reader(path, dataset.name)
    except OSError:
        # The binding reports unsupported filters and layouts at open.
        if required:
            raise
        return NotImplemented
    with reader:
        if reader.shape != dataset.shape or reader.dtype != dataset.dtype:
            return _unsupported(required, "HDF5")
        result = np.empty(reader.shape, dtype=reader.dtype)
        return reader.read_into((0,) * result.ndim, result)


def write_hdf5(path, data, compression):
    cp, required = _binding("HDF5", prefer=compression)
    if cp is None:
        return NotImplemented
    if os.path.lexists(path) or not _source(data, _REAL):
        return _unsupported(required, "HDF5")
    chunks = None
    if compression:
        # Match create_dataset(compression="gzip") without creating a dummy file.
        from h5py._hl.filters import guess_chunk

        chunks = guess_chunk(data.shape, None, data.itemsize)
    with cp.Hdf5Writer(
        path,
        "/dataset",
        data.shape,
        data.dtype,
        chunks=chunks,
        deflate=4 if compression else 0,
    ) as writer:
        writer.write((0,) * data.ndim, data)


def _zarr_config():
    # Keep custom output order, device buffers and missing-key behavior in Python.
    return (
        zarr.config.get("array.order", "C") == "C"
        and zarr.config.get("ndbuffer", "zarr.buffer.cpu.NDBuffer")
        == "zarr.buffer.cpu.NDBuffer"
        and zarr.config.get("array.read_missing_chunks", True)
    )


def _transfer(array, volume, *, writing):
    """Borrow complete packed chunks. Reuse a single block for all other keys."""
    grid = tuple((n + c - 1) // c for n, c in zip(array.shape, array.chunks))
    scratch = None
    sparse = writing and not zarr.config.get("array.write_empty_chunks", False)
    for index in np.ndindex(grid):
        region = tuple(slice(i * c, (i + 1) * c) for i, c in zip(index, array.chunks))
        view = volume[region]
        # Fresh arrays have all-zero fill bytes. A numerical test would lose
        # negative zero and can raise on a signaling NaN.
        if sparse and not np.any(view.view(np.uint8)):
            continue
        if view.shape == array.chunks and view.flags.c_contiguous:
            if writing:
                array.write_chunk(index, view)
            else:
                array.read_chunk_into(index, view)
            continue
        if scratch is None:
            scratch = np.empty(array.chunks, dtype=array.dtype)
        active = scratch[tuple(slice(n) for n in view.shape)]
        if writing:
            if view.shape != array.chunks:
                scratch.fill(array.fill)
            active[...] = view
            array.write_chunk(index, scratch)
        else:
            array.read_chunk_into(index, scratch)
            view[...] = active


def read_zarr(path):
    cp, required = _binding("ZARR")
    if cp is None:
        return NotImplemented
    if not _zarr_config() or not os.path.isfile(os.path.join(path, "zarr.json")):
        return _unsupported(required, "Zarr")
    try:
        reader = cp.ZarrArray(path)
    except OSError:
        if required:
            raise
        return NotImplemented
    with reader:
        if not required and not reader.direct:
            return NotImplemented
        if reader.chunks != reader.shape and prod(reader.chunks) >= prod(reader.shape):
            return _unsupported(required, "Zarr")
        volume = np.empty(reader.shape, dtype=reader.dtype)
        _transfer(reader, volume, writing=False)
        return volume


def write_zarr(path, data):
    cp, required = _binding("ZARR", prefer=False)
    if cp is None:
        return NotImplemented
    if os.path.lexists(path) or not _source(data, _ZARR) or not _zarr_config():
        return _unsupported(required, "Zarr")
    # Python Zarr owns dataset creation, default codecs, chunks and attributes.
    zarr.create_array(path, shape=data.shape, dtype=data.dtype, zarr_format=3)
    with cp.ZarrArray(path, access="close") as writer:
        if writer.shape != data.shape or writer.dtype != data.dtype or writer.fill != 0:
            raise RuntimeError("Unexpected Zarr output metadata")
        _transfer(writer, data, writing=True)
