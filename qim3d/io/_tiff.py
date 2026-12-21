"""Optional whole-image TIFF I/O. Only preflight may select tifffile."""

import json
import os
from contextlib import nullcontext

import numpy as np


def _adapter():
    try:
        from bindings.python import chunkprocessing_tiff
    except ImportError:
        # The standalone TIFF build puts bindings/python directly on PYTHONPATH.
        import chunkprocessing_tiff
    return chunkprocessing_tiff


def _binding(*, writing=False):
    path = os.getenv("CHUNKPROCESSING_TIFF_LIB")
    if not path:
        return None, False

    from qim3d.filters._chunkprocessing import backend

    mode = backend()
    if mode == "original" or (writing and mode == "auto"):
        return None, False
    try:
        tif = _adapter()

        # The binding caches one CDLL per process, independently of the CPU library.
        if tif._library()._name != path:
            raise OSError("TIFF library path changed after initialization")
    except (ImportError, OSError, AttributeError) as exc:
        if mode == "require":
            raise RuntimeError("ChunkProcessing TIFF binding unavailable") from exc
        return None, False
    return tif, mode == "require"


def _unsupported(required):
    if required:
        raise NotImplementedError("Unsupported ChunkProcessing TIFF request")
    return NotImplemented


def _reader(tif, path):
    try:
        return tif.TiffReader(path)
    except (NotImplementedError, UnicodeError):
        return nullcontext(None)


def _page(reader, index, required):
    try:
        page = reader.page_info(index)
    except (NotImplementedError, UnicodeError):
        # Some formats (e.g. complex) have no representation in PageInfo.
        return None
    # Exclude reduced images and SubIFDs. Keep Deflate opt-in pending codec work.
    if (
        page.status == 0
        and page.layout.channels == 1
        and not page.flags & 48
        and (required or page.compression not in (8, 32946))
    ):
        return page
    return None


def read(path, metadata, virtual):
    tif, required = _binding()
    if tif is None:
        return NotImplemented
    if virtual or metadata.is_ome or len(metadata.series) != 1:
        return _unsupported(required)
    series = metadata.series[0]
    if (
        series.kind not in ("uniform", "generic", "shaped", "imagej")
        or series.axes not in ("YX", "IYX", "QYX", "ZYX")
        or len(series.levels) != 1
    ):
        return _unsupported(required)
    shape = series.shape
    depth = 1 if len(shape) == 2 else shape[0]
    # tifffile can load a native contiguous volume in one bulk read.
    if not required and (
        series.keyframe.compression in (8, 32946)
        or (
            depth > 1
            and series.dataoffset is not None
            and series.dtype.newbyteorder(metadata.byteorder).isnative
        )
    ):
        return NotImplemented
    with _reader(tif, path) as reader:
        if reader is None or reader.page_count != depth:
            return _unsupported(required)
        for i in range(depth):
            page = _page(reader, i, required)
            if page is None or page.shape != shape[-2:] or page.dtype != series.dtype:
                return _unsupported(required)
        result = np.empty(shape, dtype=series.dtype)
        for i in range(depth):
            reader.read_page_into(i, result if len(shape) == 2 else result[i])
    return result


def read_stack(paths, virtual):
    tif, required = _binding()
    if tif is None:
        return NotImplemented
    if virtual or not paths:
        return _unsupported(required)
    # Check even the last file before decoding the first. Keep only one file open.
    layout = None
    for path in paths:
        with _reader(tif, path) as reader:
            if reader is None or reader.page_count != 1:
                return _unsupported(required)
            page = _page(reader, 0, required)
            if page is None:
                return _unsupported(required)
            if page.description and page.description != json.dumps(
                {"shape": page.shape}
            ):
                return _unsupported(required)
            if layout is not None and layout != (page.shape, page.dtype):
                return _unsupported(required)
            layout = page.shape, page.dtype
    result = tif.read_stack(paths)
    return result[0] if len(paths) == 1 else result


def write(paths, data, compression, *, sliced_dim=None):
    tif, required = _binding(writing=True)
    if tif is None:
        return NotImplemented
    paths = list(paths)
    stack = sliced_dim is not None
    if (
        type(compression) is not bool
        or (stack and (data.ndim != 3 or sliced_dim not in (0, -3)))
        or type(data) not in (np.ndarray, np.memmap)
        or data.ndim not in (2, 3)
        # tifffile treats some three-dimensional shapes as RGB or a single page.
        or (
            not stack
            and data.ndim == 3
            and (data.shape[0] in (3, 4) or data.shape[-1] in (1, 3, 4))
        )
        or any(
            os.path.lexists(p)
            or os.fspath(p).lower().endswith((".ome.tif", ".ome.tiff"))
            for p in paths
        )
    ):
        return _unsupported(required)
    try:
        tif._validate(data)
    except ValueError:
        return _unsupported(required)

    for path, image in zip(paths, data if stack else (data,), strict=True):
        description = json.dumps({"shape": image.shape})
        with tif.TiffWriter(
            path, compression=compression, resolution=(1, 1, 1)
        ) as writer:
            for plane in (image,) if image.ndim == 2 else image:
                writer.write_page(plane, description=description)
                description = ""
