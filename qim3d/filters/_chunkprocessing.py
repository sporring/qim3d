"""Private adapter for the optional ChunkProcessing CPU binding."""

import logging
import math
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
        ops = ["maximum", "minimum", "median"]
        if kind != "mask":
            ops.append("gaussian")
        if hasattr(_native, "grey_plan"):
            ops.append("neighborhood")
            if kind != "mask":
                ops.append("gaussian_mode")
            if kind in ("f32", "f64"):
                ops.append("sobel")
        for op in ops:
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


def _unsupported(selection, operation):
    if selection == "require":
        raise NotImplementedError(
            f"Unsupported ChunkProcessing request for {operation}"
        )
    _logger.debug("%s fallback: unsupported request", operation)
    return NotImplemented


def _dispatch(selection, operation, src, *args, out=None, plan=None, **kwargs):
    adapter, lib = _load(os.getenv("CHUNKPROCESSING_LIB"))
    if lib is None:
        if selection == "require":
            raise RuntimeError("ChunkProcessing binding or library unavailable")
        _logger.debug("%s fallback: ChunkProcessing unavailable", operation)
        return NotImplemented

    if plan is not None:
        name = "median_plan" if operation == "median" else "grey_plan"
    elif operation == "gaussian":
        # The older explicit-handle adapter supports reflection only.
        name = "gaussian_into" if "mode" in kwargs else "gaussian_zyx_into"
    elif operation == "sobel":
        name = "sobel_magnitude_into"
    else:
        name = operation + "_into"
    call = getattr(adapter, name, None)
    if call is None or not _compatible_values(src, operation):
        return _unsupported(selection, operation)

    if plan is not None:
        params = (src.dtype,) if operation == "median" else (operation, src.dtype)
        try:
            prepared = call(lib, *params, **plan)
        except ValueError:
            # Only argument validation here. Let SciPy handle invalid requests
            # with its own exception types. No image has been passed yet.
            return _unsupported(selection, operation)

    if out is None:
        out = np.empty(
            src.shape, dtype=np.bool_ if operation == "threshold" else src.dtype
        )
    dst = out
    # General plans and Sobel need the true rank. Legacy fast paths use ZYX.
    if plan is None and operation not in ("threshold", "sobel") and src.ndim == 2:
        src, dst = src[None], out[None]
    # Errors can indicate a partial write. Never retry a native call.
    if plan is not None:
        result = prepared.apply_into(src, dst)
    else:
        result = call(lib, src, *args, dst, **kwargs)
    if result is not dst:
        raise RuntimeError("ChunkProcessing returned an unexpected destination")
    _logger.debug("%s executed by ChunkProcessing", operation)
    return out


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
    if level is None:
        return _unsupported(mode, "threshold")
    return _dispatch(mode, "threshold", a, level)


def _volume(a, dask, kwargs):
    boundary = kwargs.get("mode", "reflect")
    out = kwargs.get("output")
    return (
        dask is False
        and type(boundary) is str
        and boundary in ("reflect", "nearest", "constant", "mirror", "wrap")
        and _dense(a)
        and a.ndim in (2, 3)
        and a.size > 0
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


def _axes(value, ndim):
    return tuple(value) if type(value) in (list, tuple) else (value,) * ndim


def _rank_constant(dtype, value):
    if not isinstance(value, (int, float, np.integer, np.floating, np.bool_)):
        return False
    if dtype.kind == "f":
        limit = float(np.finfo(dtype).max)
        if not -limit <= value <= limit:
            return False
        # A negative zero in the exterior has the same total-order issue
        # as one in the input, including underflow when stored as Float32.
        with np.errstate(under="ignore"):
            typed = dtype.type(value)
        return typed != 0 or not np.signbit(typed)
    if dtype.kind == "b":
        return value in (0, 1)
    limits = np.iinfo(dtype)
    return limits.min <= value <= limits.max and float(value).is_integer()


def neighborhood(operation, a, size, footprint, dask, kwargs):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not (
        kwargs.keys() <= {"mode", "origin", "output", "cval"}
        and _volume(a, dask, kwargs)
        and (size is None) != (footprint is None)
    ):
        return _unsupported(selection, operation)

    origin = kwargs.get("origin", 0)
    boundary = kwargs.get("mode", "reflect")
    out = kwargs.get("output")
    cval = kwargs.get("cval", 0)
    if "cval" in kwargs and not _rank_constant(a.dtype, cval):
        return _unsupported(selection, operation)
    centered = type(size) is int and type(origin) is int and origin == 0
    if (
        centered
        and operation in ("maximum", "minimum")
        and size == 3
        and boundary == "reflect"
        and "cval" not in kwargs
    ):
        return _dispatch(selection, operation, a, out=out)
    if (
        centered
        and operation == "median"
        and 1 <= size <= 63
        and size % 2
        and type(cval) in (int, float)
        and cval == 0
    ):
        # The fast zero-exterior median omits singleton axes.
        if boundary == "reflect" or (boundary == "constant" and min(a.shape) > 1):
            return _dispatch(
                selection,
                operation,
                a,
                size // 2,
                out=out,
                mode="zero" if boundary == "constant" else "reflect",
            )

    if footprint is not None:
        if not (
            type(footprint) is np.ndarray
            and footprint.dtype == np.bool_
            and footprint.ndim == a.ndim
        ):
            return _unsupported(selection, operation)
        shape = footprint.shape
    else:
        shape = size = _axes(size, a.ndim)
    origin = _axes(origin, a.ndim)
    if not (
        len(shape) == len(origin) == a.ndim
        and all(isinstance(i, (int, np.integer)) for i in (*shape, *origin))
        and all(0 <= int(n) // 2 + int(o) < int(n) for n, o in zip(shape, origin))
    ):
        return _unsupported(selection, operation)

    # Large full rectangles are separable in SciPy. General native plans
    # currently materialize and visit every offset (see the paired timings).
    if (
        selection == "auto"
        and operation != "median"
        and math.prod(map(int, shape)) > 125
        and (footprint is None or footprint.all())
    ):
        _logger.debug("%s fallback: large dense neighborhood", operation)
        return NotImplemented

    plan = dict(size=size, footprint=footprint, origin=origin, mode=boundary, cval=cval)
    return _dispatch(selection, operation, a, out=out, plan=plan)


def tophat(volume, radius, background, dask):
    selection = backend()
    if selection == "original" or (
        selection == "auto" and not os.getenv("CHUNKPROCESSING_LIB")
    ):
        return NotImplemented
    if not (
        _volume(volume, dask, {})
        and volume.ndim == 3
        and type(radius) is int
        and radius >= 0
        and (
            volume.dtype.kind in "iu"
            or (volume.dtype.kind == "f" and background != "bright")
        )
    ):
        return _unsupported(selection, "tophat")

    # The integer ball is symmetric, so complementing an opening gives
    # a closing. Integer subtraction cancels modulo the dtype.
    squared = np.arange(-radius, radius + 1) ** 2
    ball = (squared[:, None, None] + squared[None, :, None] + squared) <= radius**2
    kind = "closing" if background == "bright" else "opening"
    if volume.dtype.kind == "f":
        kind = "white_tophat"
    result = neighborhood(kind, volume, None, ball, dask, {})
    if result is not NotImplemented and kind == "white_tophat":
        # Preserve the original floating subtraction and its rounding.
        np.subtract(volume, result, out=result)
    return result


def sobel(a, dask):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not _volume(a, dask, {}) or a.dtype.kind != "f":
        return _unsupported(selection, "sobel")
    return _dispatch(selection, "sobel", a)


def _gaussian_axes(ndim, axes):
    if axes is None:
        return tuple(range(ndim))
    axes = tuple(axes) if type(axes) in (tuple, list) else (axes,)
    if not all(type(i) is int and -ndim <= i < ndim for i in axes):
        return None
    axes = tuple(i % ndim for i in axes)
    # Pass order changes rounding when the destination is typed.
    return axes if axes == tuple(sorted(set(axes))) else None


def gaussian(a, sigma, dask, kwargs):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not (
        kwargs.keys()
        <= {"mode", "output", "order", "truncate", "radius", "cval", "axes"}
        and _volume(a, dask, kwargs)
        and a.dtype.kind != "b"
    ):
        return _unsupported(selection, "gaussian")

    axes = _gaussian_axes(a.ndim, kwargs.get("axes"))
    if axes is None:
        return _unsupported(selection, "gaussian")
    n = len(axes)
    sigmas = _axes(sigma, n)
    orders = _axes(kwargs.get("order", 0), n)
    truncate = kwargs.get("truncate", 4.0)
    radius = kwargs.get("radius")
    cval = kwargs.get("cval", 0)
    boundary = kwargs.get("mode", "reflect")
    if not (
        len(orders) == len(sigmas) == n
        and all(type(o) is int and o == 0 for o in orders)
        and all(type(s) in (int, float) and 0 <= s < 2**60 for s in sigmas)
        and type(truncate) in (int, float)
        and 0 <= truncate < 2**60
        and isinstance(cval, (float, int, np.floating, np.integer))
        and -np.finfo(np.float64).max / 4 <= cval <= np.finfo(np.float64).max / 4
    ):
        return _unsupported(selection, "gaussian")
    if boundary == "constant":
        # Rust saturates integer stores. SciPy may wrap an out-of-range constant.
        limits = np.iinfo(a.dtype) if a.dtype.kind in "iu" else np.finfo(a.dtype)
        if not limits.min <= cval <= limits.max:
            return _unsupported(selection, "gaussian")
    if radius is not None:
        radius = _axes(radius, n)
    elif truncate != 4:
        radius = tuple(int(truncate * s + 0.5) for s in sigmas)
    if radius is not None and (
        len(radius) != n or not all(type(r) is int and 0 <= r < 2**63 for r in radius)
    ):
        return _unsupported(selection, "gaussian")

    # Omit unselected axes, the synthetic Z of a 2D image and tiny sigmas.
    values = [0, 0, 0]
    radii = [0, 0, 0]
    for i, axis in enumerate(axes):
        j = axis + 3 - a.ndim
        values[j] = sigmas[i] if sigmas[i] > 1e-15 else 0
        if radius is not None:
            radii[j] = radius[i]
    options = {} if boundary == "reflect" else dict(mode=boundary, cval=cval)
    return _dispatch(
        selection,
        "gaussian",
        a,
        tuple(values),
        out=kwargs.get("output"),
        radius=None if radius is None else tuple(radii),
        **options,
    )
