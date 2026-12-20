"""Private adapter for the optional ChunkProcessing CPU binding."""

import logging
import os
from functools import lru_cache

import numpy as np

_logger = logging.getLogger(__name__)


def backend():
    mode = os.getenv("QIM3D_BACKEND", "auto")
    if mode not in ("auto", "original", "require"):
        raise ValueError("QIM3D_BACKEND must be original, auto or require")
    return mode


@lru_cache(maxsize=1)
def _load(path):
    if not path:
        return None, None
    try:
        from bindings.python import _native
    except ImportError:
        return None, None
    lib = _native.load(path)
    # Older v1 libraries may load successfully but lack the scalar exports.
    # Check the matching set once. The binding selects the kernel at call time.
    if lib is None or not all(
        hasattr(_native, name)
        for name in ("threshold_into", "_TYPES", "_threshold_name")
    ):
        return None, None
    for kind in _native._TYPES.values():
        for op in ("maximum", "minimum", "median", "gaussian"):
            if kind == "mask" and op == "gaussian":
                continue
            if not hasattr(lib, f"cp_v1_{op}_volume_{kind}"):
                return None, None
        if kind != "mask" and not hasattr(
            lib, "cp_v1_" + _native._threshold_name(kind)
        ):
            return None, None
    return _native, lib


def _dense(a):
    return (
        type(a) is np.ndarray
        and a.dtype.isnative
        and a.dtype.metadata is None
        and a.flags.aligned
        and a.flags.c_contiguous
        and min(a.strides, default=0) >= 0
    )


def _compatible_values(src, operation):
    if operation == "threshold" or src.dtype.kind != "f":
        return True
    # Native rank filters use total ordering. Gaussian assumes finite samples
    # and adds symmetric pairs in float64. Reduce without a full-image mask.
    low, high = src.min(), src.max()
    if not (np.isfinite(low) and np.isfinite(high)):
        return False
    if operation == "gaussian" and src.dtype == np.float64:
        if max(-low, high) > np.finfo(np.float64).max / 4:
            return False
    if low <= 0 <= high:
        # IEEE negative zero is the minimum signed integer bit pattern.
        bits = src.view(np.int32 if src.itemsize == 4 else np.int64)
        if bits.min() == np.iinfo(bits.dtype).min:
            return False
    return True


def _dispatch(backend, operation, supported, src, *args, out=None, **kwargs):
    if supported:
        adapter, lib = _load(os.getenv("CHUNKPROCESSING_LIB"))
        if lib is None:
            if backend == "require":
                raise RuntimeError("ChunkProcessing binding or library unavailable")
            _logger.debug("%s fallback: ChunkProcessing unavailable", operation)
            return NotImplemented

        name = "gaussian_zyx" if operation == "gaussian" else operation
        call = getattr(adapter, name + "_into", None)
        if call is not None and _compatible_values(src, operation):
            if out is None:
                dtype = np.bool_ if operation == "threshold" else src.dtype
                out = np.empty(src.shape, dtype=dtype)
            # Borrow 2D spatial arrays as one plane. Keep the public result
            # object separate from its temporary 3D view.
            dst = out
            if operation != "threshold" and src.ndim == 2:
                src, dst = src[None], out[None]
            # Errors can indicate a partial write. Never retry a native call.
            result = call(lib, src, *args, dst, **kwargs)
            if result is not dst:
                raise RuntimeError("ChunkProcessing returned an unexpected destination")
            _logger.debug("%s executed by ChunkProcessing", operation)
            return out

    if backend == "require":
        raise NotImplementedError(
            f"Unsupported ChunkProcessing request for {operation}"
        )
    _logger.debug("%s fallback: unsupported request", operation)
    return NotImplemented


def _threshold_level(dtype, level):
    if dtype.kind == "b":
        if type(level) in (bool, int) and level in (0, 1):
            return level
    elif dtype.kind in "iu" and dtype.itemsize <= 4:
        # Integer histogram estimators return Python floats. Keep the public
        # parameter intact and convert only an exactly integral level.
        if type(level) is float and level.is_integer():
            level = int(level)
        if type(level) is int:
            limits = np.iinfo(dtype)
            if limits.min <= level <= limits.max:
                return level
    elif dtype in (np.float32, np.float64):
        # A NumPy scalar can promote the comparison beyond the image precision.
        limits = np.finfo(dtype)
        if type(level) is float and abs(level) <= float(limits.max):
            return level
        if type(level) is int and abs(level) <= 2 ** (limits.nmant + 1):
            return level
    return None


def threshold(a, level):
    mode = backend()
    if mode == "original":
        return NotImplemented
    if _dense(a) and 1 <= a.ndim <= 4:
        level = _threshold_level(a.dtype, level)
    else:
        level = None
    return _dispatch(mode, "threshold", level is not None, a, level)


def _volume(a, dask, kwargs, *, zero=False):
    boundary = kwargs.get("mode", "reflect")
    out = kwargs.get("output")
    return (
        dask is False
        and type(boundary) is str
        and boundary == ("constant" if zero else "reflect")
        and _dense(a)
        and a.ndim in (2, 3)
        and a.size > 0
        # Native median drops singleton axes. Zero padding would lose votes.
        and (not zero or min(a.shape) > 1)
        and (
            (a.dtype.kind in "biu" and a.itemsize <= 4)
            or a.dtype in (np.float32, np.float64)
        )
        and (
            out is None
            or (
                _dense(out)
                and out.dtype == a.dtype
                and out.shape == a.shape
                and out.flags.writeable
                and not np.shares_memory(a, out)
            )
        )
    )


def neighborhood(operation, a, size, footprint, dask, kwargs):
    selection = backend()
    if selection == "original":
        return NotImplemented
    origin = kwargs.get("origin", 0)
    median = operation == "median"
    boundary = kwargs.get("mode", "reflect")
    zero = median and type(boundary) is str and boundary == "constant"
    cval = kwargs.get("cval", 0)
    allowed = {"mode", "origin", "output"}
    if zero and type(cval) in (int, float) and cval == 0:
        allowed.add("cval")
    supported = (
        footprint is None
        and type(size) is int
        and (1 <= size <= 63 and size % 2 == 1 if median else size == 3)
        and kwargs.keys() <= allowed
        and type(origin) is int
        and origin == 0
        and _volume(a, dask, kwargs, zero=zero)
    )
    out = kwargs.get("output")
    if supported and median:
        # Select the qim3d boundary explicitly across binding defaults.
        return _dispatch(
            selection,
            operation,
            supported,
            a,
            size // 2,
            out=out,
            mode="zero" if zero else "reflect",
        )
    return _dispatch(selection, operation, supported, a, out=out)


def _axes(value, ndim):
    return tuple(value) if type(value) in (list, tuple) else (value,) * ndim


def gaussian(a, sigma, dask, kwargs):
    mode = backend()
    if mode == "original":
        return NotImplemented
    order = kwargs.get("order", 0)
    truncate = kwargs.get("truncate", 4.0)
    radius = kwargs.get("radius")
    if not _volume(a, dask, kwargs) or a.dtype.kind == "b":
        return _dispatch(mode, "gaussian", False, a)
    sigmas = _axes(sigma, a.ndim)
    if radius is not None:
        radius = _axes(radius, a.ndim)
    supported = (
        kwargs.keys() <= {"mode", "output", "order", "truncate", "radius"}
        and type(order) is int
        and order == 0
        and type(truncate) in (int, float)
        and truncate == 4
        and len(sigmas) == a.ndim
        # Leave room for both sides of the default 4*sigma kernel in a signed index.
        and all(type(s) in (int, float) and 0 <= s < 2**60 for s in sigmas)
        and (
            radius is None
            or (
                len(radius) == a.ndim
                and all(type(r) is int and 0 <= r < 2**63 for r in radius)
            )
        )
    )
    if supported:
        # SciPy omits axes below this cutoff. Rust skips exactly zero.
        sigma = tuple(s if s > 1e-15 else 0 for s in sigmas)
        if a.ndim == 2:
            sigma = (0, *sigma)
            if radius is not None:
                radius = (0, *radius)
    return _dispatch(
        mode, "gaussian", supported, a, sigma, out=kwargs.get("output"), radius=radius
    )
