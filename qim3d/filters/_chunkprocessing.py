"""Private adapter for the optional ChunkProcessing CPU binding."""

import logging
import math
import os
from functools import lru_cache

import numpy as np

_logger = logging.getLogger(__name__)

_MIN_API_REVISION = 2

# Guard derivatives and constants that require headroom for accumulation.
_GAUSSIAN_LIMIT = np.finfo(np.float64).max / 4


def backend():
    mode = os.getenv("QIM3D_BACKEND", "auto")
    if mode not in ("auto", "original", "require"):
        raise ValueError("QIM3D_BACKEND must be original, auto or require")
    return mode


def _integer64(dtype):
    return dtype in (np.int64, np.uint64)


@lru_cache(maxsize=2)
def _package(development):
    if development:
        try:
            from bindings.python import chunkprocessing
        except ModuleNotFoundError as exc:
            if exc.name not in ("bindings", "bindings.python"):
                return None
        except ImportError:
            return None
        else:
            return chunkprocessing
    try:
        import chunkprocessing
    except ImportError:
        return None
    return chunkprocessing


def _load(path, *, required=False):
    package = _package(path is not None)
    revision = getattr(package, "API_REVISION", 0)
    if revision < _MIN_API_REVISION:
        if required and package is not None:
            raise RuntimeError(
                f"ChunkProcessing unavailable: Python API revision {revision}, "
                f"need >= {_MIN_API_REVISION}"
            )
        return None, None
    # ChunkProcessing validates the native contract once per cached selection.
    try:
        return package, package.open_backend(path)
    except package.BackendUnavailableError as exc:
        if required:
            raise RuntimeError(f"ChunkProcessing unavailable: {exc}") from exc
        return None, None


def _dense(a):
    return (
        type(a) is np.ndarray
        and a.dtype.isnative
        and a.dtype.metadata is None
        and a.flags.aligned
        and a.flags.c_contiguous
        and min(a.strides, default=0) >= 0
    )


def _compatible_values(src, operation, limit=None):
    if operation == "threshold" or src.dtype.kind != "f":
        return True
    # Keep derivative and non-flat morphology checks free of image-sized masks.
    low, high = src.min(), src.max()
    if not (np.isfinite(low) and np.isfinite(high)):
        return False
    if limit is not None and max(-low, high) > limit:
        return False
    if operation == "gaussian" and src.dtype == np.float64:
        if max(-low, high) > _GAUSSIAN_LIMIT:
            return False
    if operation in ("gradient", "hessian", "structure_tensor"):
        # Allow room for derivative taps, and for products in the tensor.
        bound = float(np.finfo(src.dtype).max)
        if operation == "structure_tensor":
            bound = math.sqrt(bound)
        return max(-low, high) <= bound / 16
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


def _binding(selection, operation):
    _, selected = _load(
        os.getenv("CHUNKPROCESSING_LIB"), required=selection == "require"
    )
    if selected is None:
        if selection == "require":
            raise RuntimeError("ChunkProcessing binding or library unavailable")
        _logger.debug("%s fallback: ChunkProcessing unavailable", operation)
        return None
    return selected


def _dispatch(
    selection,
    operation,
    src,
    *args,
    out=None,
    plan=None,
    dtype=None,
    limit=None,
    **kwargs,
):
    binding = _binding(selection, operation)
    if binding is None:
        return NotImplemented
    if plan is not None:
        name = "median_plan" if operation == "median" else "grey_plan"
    elif operation == "gaussian":
        name = "gaussian_zyx_into"
    elif operation == "sobel":
        name = "sobel_magnitude_into"
    else:
        name = operation + "_into"
    call = getattr(binding, name)

    if src.dtype.kind == "f" and operation != "threshold":
        options = plan if plan is not None else kwargs
        flat = plan is not None and "structure" not in plan
        cval = options.get("cval")
        smoothing = operation == "gaussian" and not any(kwargs.get("order", ()))
        if smoothing:
            # Let the binding select the policy with at most one bounds scan.
            kwargs["policy"] = "auto"
        elif flat or operation in ("maximum", "minimum", "median"):
            # One rank call, including NaNs and signed zeros, without a scan.
            options["policy"] = "propagate"
        elif (
            (cval is not None and _negative_zero(src.dtype, cval))
            or (
                operation == "gaussian"
                and cval is not None
                and abs(float(cval)) > _GAUSSIAN_LIMIT
            )
            or not _compatible_values(src, operation, limit)
        ):
            return _unsupported(selection, operation)

    if plan is not None:
        if "structure" in plan:
            if src.dtype.kind in "iu":
                plan["arithmetic"] = "wide"
            elif not _safe_heights(src, plan):
                return _unsupported(selection, operation)
        params = (src.dtype,) if operation == "median" else (operation, src.dtype)
        try:
            prepared = call(*params, **plan)
            if "axes" in plan:
                prepared.workspace(src.shape)  # Resolve rank-dependent validation.
        except ValueError:
            # Only argument validation here. Let SciPy handle invalid requests
            # with its own exception types. No image has been passed yet.
            return _unsupported(selection, operation)

    if dtype is None:
        dtype = np.bool_ if operation == "threshold" else src.dtype
    if operation == "sobel" and src.dtype.kind in "iu":
        dtype = np.sqrt.resolve_dtypes((src.dtype, None))[1]
        kwargs["directional"] = "wide"
    # Allocate only after confirming the requested dtype pair is supported.
    if not isinstance(out, np.ndarray):
        out = np.empty(src.shape, dtype=dtype)
    dst = out
    # General plans and Sobel need the true rank. Volume fast paths use ZYX.
    if (
        plan is None
        and operation not in ("threshold", "sobel")
        and src.ndim == 2
        and "axes" not in kwargs
    ):
        src, dst = src[None], out[None]
    # Errors can indicate a partial write. Never retry a native call.
    if plan is not None:
        result = prepared.apply_into(src, dst)
    else:
        result = call(src, *args, dst, **kwargs)
    if result is not dst:
        raise RuntimeError("ChunkProcessing returned an unexpected destination")
    _logger.debug("%s executed by ChunkProcessing", operation)
    return out


def _threshold_level(dtype, level):
    if dtype.kind == "b":
        if type(level) in (bool, int) and level in (0, 1):
            return level
    elif _integer64(dtype):
        # A floating level changes NumPy comparison semantics above 2**53.
        if type(level) is int or (
            isinstance(level, np.integer) and level.dtype.kind in "iu"
        ):
            limits = np.iinfo(dtype)
            if limits.min <= int(level) <= limits.max:
                return int(level)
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


def threshold_packed(a, level, *, out=None):
    """Produce a packed UInt16 predicate for private whole-array mask chains."""
    mode = backend()
    if mode == "original":
        return NotImplemented
    if not (_dense(a) and a.dtype == np.uint16 and 1 <= a.ndim <= 4 and a.size):
        return _unsupported(mode, "threshold_packed")
    level = _threshold_level(a.dtype, level)
    if level is None:
        return _unsupported(mode, "threshold_packed")
    binding = _binding(mode, "threshold_packed")
    if binding is None:
        return NotImplemented
    if out is None:
        out = binding.PackedMask.empty(a.shape)
    elif (
        type(out) is not binding.PackedMask
        or out.shape != a.shape
        or not out.words.flags.writeable
        or np.shares_memory(a, out.words)
    ):
        return _unsupported(mode, "threshold_packed")
    return _threshold_packed_into(binding, a, level, out)


def _threshold_packed_into(binding, a, level, out):
    if binding.threshold_packed_into(a, level, out) is not out:
        raise RuntimeError("ChunkProcessing returned an unexpected destination")
    return out


def has_at_most_two_values(a):
    """Validate a binary input without assuming that either level is zero."""
    if type(a) is np.ndarray and a.dtype == np.bool_:
        return True

    mode = backend()
    if (
        mode != "original"
        and _dense(a)
        and a.dtype == np.uint16
        and a.ndim in (2, 3)
        and a.size
        and (mode == "require" or a.size >= 8192)
    ):
        binding = _binding(mode, "binary validation")
        if binding is not None:
            low, high = int(a.min()), int(a.max())
            if high - low <= 1:
                return True

            # Only the global count matters. Borrow one row, padding once.
            pixels = a.reshape(-1)
            mask = binding.PackedMask.empty(pixels.shape)
            _threshold_packed_into(binding, pixels, low, mask)
            above_low = binding.packed_count(mask)
            # The maximum set is contained in the first set. Equal counts
            # exclude every intermediate intensity, even a single voxel.
            _threshold_packed_into(binding, pixels, high - 1, mask)
            return above_low == binding.packed_count(mask)

    return np.unique(a).size <= 2


def _output_dtype(a, out):
    """Resolve eligible dtype requests without allocating or coercing images."""
    if out is None:
        return a.dtype
    if isinstance(out, (np.dtype, type, str)):
        try:
            dtype = np.dtype(out)
        except (TypeError, ValueError):
            return None
        # SciPy rejects Boolean strings even though it accepts np.bool_.
        if dtype.metadata is not None or (isinstance(out, str) and dtype.kind == "b"):
            return None
        return dtype
    if type(out) is np.ndarray:
        if out.shape != a.shape:
            raise RuntimeError("output shape not correct")
        if not out.flags.writeable:
            raise ValueError("output array is read-only")
    if _dense(out) and not np.shares_memory(a, out):
        return out.dtype
    return None


_MODES = ("reflect", "nearest", "constant", "mirror", "wrap")


_FILTER_ALIASES = {
    "grid-mirror": "reflect",
    "grid-wrap": "wrap",
    "grid-constant": "constant",
}


def _filter_mode(mode):
    # These synonyms apply to filters only. Interpolation has distinct grid modes.
    if type(mode) in (tuple, list):
        return tuple(_FILTER_ALIASES.get(m, m) if type(m) is str else m for m in mode)
    return _FILTER_ALIASES.get(mode, mode) if type(mode) is str else mode


def _integer(value):
    return (
        int(value)
        if isinstance(value, np.integer) and value.dtype.kind in "iu"
        else value
    )


def _check_keywords(kwargs, supported):
    for name in kwargs:
        if name not in supported:
            raise TypeError(f"Unexpected keyword argument '{name}'")


def _volume(a, dask, *, integer64=False):
    return dask is False and _dense(a) and _scalar_image(a, integer64=integer64)


def _scalar_image(a, *, integer64=False):
    """Check shape and dtype only. Each caller must validate storage separately."""
    return (
        type(a) is np.ndarray
        and a.ndim in (2, 3)
        and a.size > 0
        and (
            (a.dtype.kind in "biu" and a.itemsize <= 4)
            or (integer64 and _integer64(a.dtype))
            or a.dtype in (np.float32, np.float64)
        )
    )


def _axes(value, ndim):
    if type(value) in (list, tuple):
        return tuple(map(_integer, value))
    return (_integer(value),) * ndim


def _negative_zero(dtype, value):
    if dtype.kind != "f" or value > 0 or value < -np.finfo(dtype).tiny:
        return False
    with np.errstate(under="ignore"):
        typed = dtype.type(value)
    return typed == 0 and np.signbit(typed)


def _rank_constant(dtype, value):
    if not isinstance(value, (int, float, np.integer, np.floating, np.bool_)):
        return False
    if dtype.kind == "f":
        limit = float(np.finfo(dtype).max)
        return -limit <= value <= limit
    if dtype.kind == "b":
        return value in (0, 1)
    limits = np.iinfo(dtype)
    return limits.min <= value <= limits.max and float(value).is_integer()


def _safe_heights(src, plan):
    """Leave floating-point headroom for two passes and the top-hat difference."""
    heights = plan["structure"]
    if plan["footprint"] is not None:
        heights = heights[plan["footprint"]]
    if not heights.size:
        return False
    hmin, hmax = float(heights.min()), float(heights.max())
    if not (math.isfinite(hmin) and math.isfinite(hmax)):
        return False
    return max(abs(hmin), abs(hmax)) <= np.finfo(src.dtype).max / 8


def neighborhood(operation, a, size, footprint, dask, kwargs):
    selection = backend()
    if selection == "original":
        return NotImplemented
    boundary = _filter_mode(kwargs.get("mode", "reflect"))
    per_axis = type(boundary) in (tuple, list)
    grey = operation in (
        "erosion",
        "dilation",
        "opening",
        "closing",
        "black_tophat",
        "white_tophat",
    )
    if not (
        _volume(a, dask, integer64=not grey) and (size is None) != (footprint is None)
    ):
        return _unsupported(selection, operation)
    supported = {"mode", "origin", "output", "cval", "axes"}
    if grey:
        supported.add("structure")
    _check_keywords(kwargs, supported)

    out = kwargs.get("output")
    dtype = _output_dtype(a, out)
    # np.dtype("float64") compares equal to None.
    mixed = dtype != a.dtype
    if dtype is None or (
        mixed
        and (grey or a.dtype.kind not in "iu" or dtype not in (np.float32, np.float64))
    ):
        return _unsupported(selection, operation)
    axes = _selected_axes(a.ndim, kwargs.get("axes"))
    if not axes or (
        footprint is not None
        and operation not in ("minimum", "maximum", "median", "erosion")
        and axes != tuple(sorted(axes))
    ):
        return _unsupported(selection, operation)
    rank = len(axes)
    size = _integer(size)
    origin = _integer(kwargs.get("origin", 0))
    if per_axis:
        if not (
            operation in ("minimum", "maximum")
            and len(boundary) == rank
            and all(type(m) is str and m in _MODES for m in boundary)
        ):
            return _unsupported(selection, operation)
    elif type(boundary) is not str or boundary not in _MODES:
        return _unsupported(selection, operation)
    cval = kwargs.get("cval", 0)
    if "cval" in kwargs and not _rank_constant(a.dtype, cval):
        return _unsupported(selection, operation)
    centered = (
        not mixed
        and not per_axis
        and kwargs.get("axes") is None
        and type(size) is int
        and type(origin) is int
        and origin == 0
    )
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
        and not (boundary == "constant" and _negative_zero(a.dtype, cval))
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

    # Only the centered, same-dtype volume calls above accept 64-bit pixels.
    if _integer64(a.dtype):
        return _unsupported(selection, operation)
    if footprint is not None:
        if type(footprint) is not np.ndarray or footprint.dtype.kind not in "biuf":
            return _unsupported(selection, operation)
        if footprint.ndim != rank:
            raise RuntimeError("footprint rank must match the number of axes")
        footprint = footprint.astype(bool, copy=False)
        shape = footprint.shape
    else:
        shape = size = _axes(size, rank)
    origin = _axes(origin, rank)
    # ndimage expands nonseparable footprints in array order. It only
    # permutes origins when some axes are omitted. Median constructs a
    # footprint even for a rectangular size. Dense extrema are separable.
    if axes != tuple(sorted(axes)) and (
        operation == "median" or (footprint is not None and not footprint.all())
    ):
        if rank < a.ndim and len(origin) == rank:
            origin = tuple(value for _, value in sorted(zip(axes, origin)))
        axes = tuple(sorted(axes))
    if len(shape) != rank or len(origin) != rank:
        raise RuntimeError("sequence argument must have length equal to input rank")
    if not all(type(i) is int for i in (*shape, *origin)) or min(shape) <= 0:
        return _unsupported(selection, operation)
    if any(not 0 <= n // 2 + o < n for n, o in zip(shape, origin)):
        # Separable extrema skip size-one axes, including their origins.
        if operation in ("minimum", "maximum") and 1 in shape:
            return _unsupported(selection, operation)
        raise ValueError("invalid origin")

    plan = dict(size=size, footprint=footprint, origin=origin, mode=boundary, cval=cval)
    if kwargs.get("axes") is not None:
        plan["axes"] = axes
    structure = kwargs.get("structure")
    limit = None
    if structure is not None:
        if not (
            type(structure) is np.ndarray
            and structure.shape == shape
            and structure.dtype.kind in "iuf"
            and a.dtype != np.bool_
            and axes == tuple(sorted(axes))
        ):
            return _unsupported(selection, operation)
        if a.dtype.kind == "f":
            limit = float(np.finfo(a.dtype).max) / 8
            if boundary == "constant" and abs(float(cval)) > limit:
                return _unsupported(selection, operation)
        # With a dense kernel the structure itself defines the support.
        plan.update(size=None, structure=structure)
    return _dispatch(
        selection,
        operation,
        a,
        out=out,
        plan=plan,
        limit=limit,
        dtype=dtype,
    )


def tophat(volume, radius, background, dask):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not (
        _volume(volume, dask)
        and volume.ndim == 3
        and type(radius) is int
        and radius >= 0
        and (
            volume.dtype.kind in "iu"
            or (volume.dtype.kind == "f" and background != "bright")
        )
    ):
        return _unsupported(selection, "tophat")

    # Avoid constructing the ball when the original implementation will run.
    if selection == "auto" and _binding(selection, "tophat") is None:
        return NotImplemented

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
    if not _volume(a, dask) or a.dtype.kind == "b":
        return _unsupported(selection, "sobel")
    return _dispatch(selection, "sobel", a)


def _selected_axes(ndim, axes):
    if axes is None:
        return tuple(range(ndim))
    axes = (
        tuple(map(_integer, axes)) if type(axes) in (tuple, list) else (_integer(axes),)
    )
    if not all(type(i) is int and -ndim <= i < ndim for i in axes):
        return None
    axes = tuple(i % ndim for i in axes)
    if len(axes) != len(set(axes)):
        raise ValueError("axes must be unique")
    return axes


def gaussian(a, sigma, dask, kwargs):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not _volume(a, dask) or a.dtype.kind == "b":
        return _unsupported(selection, "gaussian")
    _check_keywords(
        kwargs, {"mode", "output", "order", "truncate", "radius", "cval", "axes"}
    )

    axes = _selected_axes(a.ndim, kwargs.get("axes"))
    if not axes:
        return _unsupported(selection, "gaussian")
    n = len(axes)
    sigmas = _axes(sigma, n)
    orders = _axes(kwargs.get("order", 0), n)
    truncate = kwargs.get("truncate", 4.0)
    radius = kwargs.get("radius")
    cval = kwargs.get("cval", 0)
    boundary = _filter_mode(kwargs.get("mode", "reflect"))
    modes = _axes(boundary, n)
    if not len(orders) == len(sigmas) == len(modes) == n:
        raise RuntimeError("sequence argument must have length equal to input rank")
    if not (
        all(type(m) is str and m in _MODES for m in modes)
        and all(type(o) is int and 0 <= o <= 6 for o in orders)
        and all(type(s) in (int, float) and 0 <= s < 2**60 for s in sigmas)
        and type(truncate) in (int, float)
        and 0 <= truncate < 2**60
        and isinstance(cval, (float, int, np.floating, np.integer))
        and -np.finfo(np.float64).max <= cval <= np.finfo(np.float64).max
    ):
        return _unsupported(selection, "gaussian")
    if "constant" not in modes:
        cval = 0
    elif (a.dtype != np.float64 or any(orders)) and abs(float(cval)) > _GAUSSIAN_LIMIT:
        return _unsupported(selection, "gaussian")
    if radius is not None:
        radius = _axes(radius, n)
        if len(radius) != n:
            raise RuntimeError("sequence argument must have length equal to input rank")
        if any(s > 1e-15 and type(r) is int and r < 0 for s, r in zip(sigmas, radius)):
            raise ValueError("Radius must be a nonnegative integer.")
    out = kwargs.get("output")
    dtype = _output_dtype(a, out)
    if (
        selection == "auto"
        and max(sigmas) <= 1e-15
        and dtype is not None
        and dtype.kind in "biuf"
    ):
        # SciPy skips every pass, including derivatives at inactive scales.
        if type(out) is np.ndarray:
            np.copyto(out, a, casting="unsafe")
            return out
        return a.astype(dtype, copy=True)
    if dtype is None or (
        dtype != a.dtype
        and not (
            a.dtype.kind in "iu"
            and dtype in (np.float32, np.float64)
            and (any(orders) or any(s > 1e-15 for s in sigmas))
        )
    ):
        return _unsupported(selection, "gaussian")
    ordered = axes == tuple(sorted(axes))
    operation = "gaussian"
    limit = None
    if any(orders):
        if not (
            dtype.kind == "f"
            and dtype == a.dtype
            and sum(orders) == 1
            and ordered
            and boundary in ("reflect", "nearest")
        ):
            operation = "gaussian_derivative"
            # Reserve room for derivative gain at small scales and repeated
            # typed stores. Zero scales are skipped, as in ndimage.
            # Integer destinations retain signed Float64 partials and only
            # round and saturate on the final store.
            precision = np.float64 if dtype.kind in "iu" else dtype
            limit = float(np.finfo(precision).max) / 4
            for scale, order in zip(sigmas, orders):
                if order and scale > 1e-15:
                    limit *= (min(1.0, scale) / 4) ** order
            if a.dtype.kind in "iu" and 2 ** (8 * a.itemsize) > limit:
                return _unsupported(selection, operation)
            if "constant" in modes and abs(float(cval)) > limit:
                return _unsupported(selection, operation)
    if "constant" in modes and not (any(orders) and dtype.kind in "iu"):
        # Rust saturates integer stores. SciPy may wrap an out-of-range constant.
        limits = np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)
        if not limits.min <= cval <= limits.max:
            return _unsupported(selection, "gaussian")
    if radius is None and truncate != 4:
        radius = tuple(int(truncate * s + 0.5) for s in sigmas)
    if radius is not None and (
        len(radius) != n or not all(type(r) is int and 0 <= r < 2**63 for r in radius)
    ):
        return _unsupported(selection, "gaussian")

    if any(orders) or not ordered or type(boundary) is not str:
        # Preserve pass order and per-axis parameters at the true image rank.
        return _dispatch(
            selection,
            operation,
            a,
            tuple(s if s > 1e-15 else 0 for s in sigmas),
            limit=limit,
            dtype=dtype,
            out=kwargs.get("output"),
            radius=radius,
            axes=axes,
            order=orders,
            mode=boundary,
            cval=cval,
        )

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
        dtype=dtype,
        out=kwargs.get("output"),
        radius=None if radius is None else tuple(radii),
        **options,
    )


def _analysis_binding(a, sigma, method, operation):
    selection = backend()
    if selection == "original":
        return NotImplemented
    if not (
        _dense(a)
        and a.ndim == 3
        and a.size
        and a.dtype in (np.float32, np.float64)
        and type(sigma) in (float, int)
        and 0 <= sigma < 2**60
        and method in ("gaussian", "centered", "centered4")
        and (method != "gaussian" or sigma > 1e-15)
    ):
        return _unsupported(selection, operation)
    binding = _binding(selection, operation)
    if binding is None:
        return NotImplemented
    if not _compatible_values(a, operation):
        return _unsupported(selection, operation)
    return binding


def _derivatives(a, sigma, out, *, method, operation):
    binding = _analysis_binding(a, sigma, method, operation)
    if binding is NotImplemented:
        return NotImplemented
    components = 3 if operation == "gradient" else 6
    if not (
        _dense(out)
        and out.shape == (components, *a.shape)
        and out.dtype == a.dtype
        and out.flags.writeable
        and not np.shares_memory(a, out)
    ):
        return _unsupported(backend(), operation)
    if operation == "gradient":
        result = binding.gradient_into(a, sigma, out, method=method, mode="nearest")
    else:
        result = binding.hessian_into(a, sigma, out, mode="nearest")
    if result is not out:
        raise RuntimeError("ChunkProcessing returned an unexpected destination")
    return out


def gradient(a, sigma, out, *, method):
    """Write all three ZYX components with sampled or centered derivatives."""
    return _derivatives(a, sigma, out, method=method, operation="gradient")


def hessian(a, sigma, out):
    """Write ZZ, ZY, ZX, YY, YX and XX after shared Gaussian smoothing."""
    return _derivatives(a, sigma, out, method="centered", operation="hessian")


def tensor(a, sigma, rho, *, full, method):
    """Compute eigenpairs directly from one borrowed ZYX image."""
    binding = _analysis_binding(a, sigma, method, "structure_tensor")
    if binding is NotImplemented:
        return NotImplemented
    if not (type(rho) in (int, float) and 0 <= rho < 2**60 and type(full) is bool):
        return _unsupported(backend(), "structure_tensor")
    plan = binding.tensor_plan(a.dtype, sigma, rho, full=full, method=method)
    values = np.empty((3, *a.shape), dtype=a.dtype)
    vectors = np.empty((3, *values.shape) if full else values.shape, dtype=a.dtype)
    val, vec = plan.apply_into(a, values, vectors)
    if val is not values or vec is not vectors:
        raise RuntimeError("ChunkProcessing returned unexpected tensor destinations")
    _logger.debug("structure_tensor executed by ChunkProcessing (%s)", method)
    return values, vectors
