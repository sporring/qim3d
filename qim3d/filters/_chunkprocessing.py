"""Private, opt-in adapter for the experimental ChunkProcessing CPU binding."""

import logging
import os
from functools import lru_cache

import numpy as np

_logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load(path):
    if not path:
        return None, None
    try:
        from bindings.python import _native
    except ImportError:
        return None, None
    return _native, _native.load(path)


def _dense(a):
    return (
        type(a) is np.ndarray
        and a.dtype == np.uint16
        and a.dtype.metadata is None
        and a.flags.aligned
        and a.flags.c_contiguous
        and min(a.strides, default=0) >= 0
    )


def _dispatch(mode, operation, supported, *args, **kwargs):
    if mode not in ("auto", "require"):
        raise ValueError("QIM3D_BACKEND must be original, auto or require")

    if supported:
        adapter, lib = _load(os.getenv("CHUNKPROCESSING_LIB"))
        if lib is None:
            if mode == "require":
                raise RuntimeError("ChunkProcessing binding or library unavailable")
            _logger.debug("%s fallback: ChunkProcessing unavailable", operation)
            return NotImplemented

        # Older ABI v1 adapters expose maximum() but run a Python plane loop.
        # The batched wrapper checks the library symbol before allocating.
        if operation == "maximum" and not hasattr(adapter, "maximum_u16_into"):
            result = NotImplemented
        else:
            # A native exception can mean a partial write and must escape.
            result = getattr(adapter, operation)(lib, *args, **kwargs)
        if result is not NotImplemented:
            _logger.debug("%s executed by ChunkProcessing", operation)
            return result

    if mode == "require":
        raise NotImplementedError(
            f"Unsupported ChunkProcessing request for {operation}"
        )
    _logger.debug("%s fallback: unsupported request", operation)
    return NotImplemented


def threshold(a, level):
    mode = os.getenv("QIM3D_BACKEND", "original")
    if mode == "original":
        return NotImplemented
    supported = (
        type(level) is int and 0 <= level <= 65535 and _dense(a) and 1 <= a.ndim <= 4
    )
    return _dispatch(mode, "threshold", supported, a, level)


def maximum(a, size, footprint, dask, kwargs):
    mode = os.getenv("QIM3D_BACKEND", "original")
    if mode == "original":
        return NotImplemented
    boundary = kwargs.get("mode", "reflect")
    origin = kwargs.get("origin", 0)
    out = kwargs.get("output")
    supported = (
        dask is False
        and footprint is None
        and type(size) is int
        and size == 3
        and kwargs.keys() <= {"mode", "origin", "output"}
        and type(boundary) is str
        and boundary == "reflect"
        and type(origin) is int
        and origin == 0
        and _dense(a)
        and a.ndim == 3
        and a.size > 0
        and (
            out is None
            or (
                _dense(out)
                and out.shape == a.shape
                and out.flags.writeable
                and not np.shares_memory(a, out)
            )
        )
    )
    return _dispatch(mode, "maximum", supported, a, size, output=out)
