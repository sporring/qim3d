"""Private whole-array segmentation and sampling adapters."""

import logging
from math import gcd

import numpy as np

from qim3d.filters import _chunkprocessing as cp

_logger = logging.getLogger(__name__)


def _binding(operation, src, *, valid=True, order=None):
    selection = cp.backend()
    if selection == "original":
        return None
    wide_pixels = False
    if operation == "boxes":
        eligible = (
            cp._dense(src)
            and src.size
            and src.ndim in (2, 3)
            and src.dtype in (np.int32, np.intp)
        )
    else:
        eligible = cp._scalar_image(src, integer64=True) and (
            cp._dense(src)
            or (
                order is not None
                and src.flags.aligned
                and src.dtype.isnative
                and src.dtype.metadata is None
                and min(src.strides) > 0
            )
        )
        if eligible and cp._integer64(src.dtype):
            wide_pixels = True
            eligible = operation in ("label", "distance_transform_edt") or (
                operation in ("map_coordinates", "stretch", "shear3d")
                and type(order) is int
                and order in (0, 1)
            )
    if order is not None and eligible:
        eligible = type(order) is int and (
            order == 0 or (1 <= order <= 5 and src.dtype.kind != "b")
        )
    if not valid or not eligible:
        cp._unsupported(selection, operation)
        return None
    binding = cp._binding(selection, operation)
    if binding is None:
        return None
    spline = order is not None and order > 1
    legacy = isinstance(binding, cp._LegacyBackend)
    if legacy:
        adapter = binding.adapter
        revision2 = (order is None and src.ndim == 2) or (
            spline and src.dtype.kind in "iu"
        )
        if (
            not hasattr(adapter, "label_into")
            or (wide_pixels and not cp._has_integer64(adapter, src.dtype))
            or (spline and not cp._has_extensions(adapter))
            or (revision2 and not cp._has_round_two(adapter))
        ):
            cp._unsupported(selection, operation)
            return None
    if order is not None:
        # Validate ownership and reachable bytes before even a float reduction.
        try:
            if not legacy:
                if binding.validate_sampling_source(src) is not src:
                    raise RuntimeError("ChunkProcessing replaced the sampling source")
            elif not cp._dense(src):
                if not hasattr(adapter, "_sampling_storage"):
                    cp._unsupported(selection, operation)
                    return None
                adapter._sampling_storage(src, src.dtype, src.shape)
        except ValueError:
            cp._unsupported(selection, operation)
            return None
    if wide_pixels and operation in ("stretch", "shear3d"):
        # Skip the direct geometry plan. Both callers already construct
        # explicit coordinates for map_coordinates when no plan is used.
        return None
    if order is not None and src.dtype.kind == "f":
        # Conservative headroom for coefficient recursion and spline overshoot.
        limit = float(np.finfo(src.dtype).max) / (4096 if spline else 1)
        if not (src.min() >= -limit and src.max() <= limit):
            cp._unsupported(selection, operation)
            return None
    return binding


def _prefilter(order):
    # Older bindings do not take this keyword, even for linear sampling.
    return {"prefilter": True} if order > 1 else {}


def _result(operation, result, out):
    if result is not out:
        raise RuntimeError("ChunkProcessing returned an unexpected destination")
    _logger.debug("%s executed by ChunkProcessing", operation)
    return out


def label(src, connectivity=...):
    # Only watershed omits the structure. Explicit None in the public
    # connected_components API must still go through SciPy validation.
    conn = 1 if connectivity is ... else connectivity
    rank = getattr(src, "ndim", 3)
    binding = _binding(
        "label", src, valid=isinstance(conn, (int, np.integer)) and 1 <= conn <= rank
    )
    if binding is None:
        from scipy import ndimage

        structure = (
            None
            if connectivity is ...
            else ndimage.generate_binary_structure(rank, connectivity)
        )
        return ndimage.label(src, structure=structure)
    small = src.size < 2**31 - 2
    labels = np.empty(src.shape, np.int32 if small else np.intp)
    parents = np.empty(
        binding.label_workspace_len(src.shape, int(conn)),
        np.uint32 if small else np.uintp,
    )
    count = binding.label_into(src, int(conn), labels, parents)
    _logger.debug("label executed by ChunkProcessing")
    return labels, count


def boxes(labels, index):
    binding = _binding(
        "boxes", labels, valid=index is None or isinstance(index, (int, np.integer))
    )
    if binding is None:
        from scipy.ndimage import find_objects

        return find_objects((labels == index).astype(int) if index else labels)
    # Public labels can change after construction, including gaps in the IDs.
    n = int(index) if index else max(0, int(labels.max()))
    starts = np.empty((n, labels.ndim), np.intp)
    stops = np.empty_like(starts)
    present = np.empty(n, bool)
    binding.boxes_into(labels, n, starts, stops, present)
    _logger.debug("boxes executed by ChunkProcessing")
    if index:
        if not present[-1]:
            return []
        starts, stops, present = starts[-1:], stops[-1:], present[-1:]
    return [
        tuple(map(slice, start, stop)) if found else None
        for start, stop, found in zip(starts.tolist(), stops.tolist(), present)
    ]


def distance_transform_edt(mask):
    binding = _binding("distance_transform_edt", mask)
    if binding is None:
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(mask)
    out = np.empty(mask.shape, np.float64)
    return _result("distance_transform_edt", binding.edt_into(mask, out), out)


def _apply(operation, src, plan):
    out = np.empty(plan.output_shape, src.dtype)
    return _result(operation, plan.apply_into(src, out), out)


def _zoom_shape(src, zoom):
    if type(src) is not np.ndarray or src.ndim not in (2, 3):
        return None
    if isinstance(zoom, (int, float, np.integer, np.floating)):
        zoom = (zoom,) * src.ndim
    if not (
        isinstance(zoom, (list, tuple)) or (type(zoom) is np.ndarray and zoom.ndim == 1)
    ):
        return None
    if len(zoom) != src.ndim or not all(
        isinstance(f, (int, float, np.integer, np.floating)) and 0 < f < 2**63
        for f in zoom
    ):
        return None
    return tuple(int(round(n * f)) for n, f in zip(src.shape, zoom))


def zoom(input, zoom, order, mode="constant", grid_mode=False, prefilter=True):
    selection = cp.backend()
    shape = None if selection == "original" else _zoom_shape(input, zoom)
    valid = (
        shape is not None
        and type(order) is int
        and 0 <= order <= 5
        and (order < 2 or prefilter is True)
        and (mode, grid_mode) in (("constant", False), ("grid-constant", True))
    )
    if selection == "auto" and valid and min(shape) == 0 and cp._volume(input, False):
        return np.empty(shape, dtype=input.dtype)
    binding = _binding(
        "zoom",
        input,
        order=order,
        valid=valid and min(shape) > 0,
    )
    if binding is not None:
        plan = binding.zoom_plan(
            input.shape,
            shape,
            input.dtype,
            order,
            mode,
            0,
            grid_mode,
            **_prefilter(order),
        )
        return _apply("zoom", input, plan)
    from scipy import ndimage

    return ndimage.zoom(
        input, zoom, order=order, mode=mode, grid_mode=grid_mode, prefilter=prefilter
    )


def rotate(src, angle, axes, order):
    # SciPy filters 3D rotations one plane at a time. Avoid introducing a
    # volume-sized coefficient field for a higher-order rotation.
    binding = _binding(
        "rotate",
        src,
        order=order,
        valid=type(order) is int and (order <= 1 or getattr(src, "ndim", None) == 2),
    )
    if binding is not None:
        try:
            plan = binding.rotate_plan(
                src.shape,
                src.dtype,
                angle,
                axes=axes,
                order=order,
                **_prefilter(order),
            )
        except ValueError:
            cp._unsupported(cp.backend(), "rotate")
        else:
            return _apply("rotate", src, plan)
    from scipy import ndimage

    return ndimage.rotate(src, angle, axes, order=order)


def _coordinates_supported(binding, src, coords, order, mode, owned):
    if not (
        cp._dense(coords)
        and coords.dtype == np.float64
        and coords.size
        and 2 <= coords.ndim <= 4
        and len(coords) == src.ndim
        and np.isfinite(coords.min())
        and np.isfinite(coords.max())
    ):
        return False
    if (
        not isinstance(binding, cp._LegacyBackend)
        or cp._has_extensions(binding.adapter)
        or order != 1
        or mode != "nearest"
        or src.dtype.kind not in "iu"
    ):
        return True
    # The earlier spatial ABI clamps linear coordinates to [-1, n]. Outside this
    # range SciPy repeats the edge taps but retains their fractional weights.
    # Shift by whole pixels into the adjacent exterior interval to preserve
    # integer half ties. Only touch private coordinate fields, in bounded blocks.
    for field, n in zip(coords, src.shape):
        if field.min() >= -1 and field.max() <= n:
            continue
        if not owned:
            return False
        with np.nditer(
            field,
            flags=["external_loop", "buffered"],
            op_flags=["readwrite"],
            buffersize=32768,
        ) as blocks:
            for block in blocks:
                base = np.floor(block)
                block -= base - np.clip(base, -1, n - 1)
    return True


def map_coordinates(src, coords, order, mode="constant", *, owned=False, out=None):
    binding = _binding(
        "map_coordinates", src, order=order, valid=mode in ("constant", "nearest")
    )
    if binding is not None:
        if _coordinates_supported(binding, src, coords, order, mode, owned):
            if out is None:
                out = np.empty(coords.shape[1:], src.dtype)
            result = binding.sample_into(
                src, coords, order, mode, 0, out, **_prefilter(order)
            )
            return _result("map_coordinates", result, out)
        cp._unsupported(cp.backend(), "map_coordinates")
    from scipy import ndimage

    return ndimage.map_coordinates(src, coords, order=order, mode=mode, output=out)


def stretch(src, shape, order):
    binding = _binding("stretch", src, order=order, valid=min(shape) > 0)
    # linspace sets the last sample exactly. A rounded-down endpoint can
    # otherwise flip a half-integer interpolated along a different axis.
    if binding is not None and all(
        m == 1 or ((n - 1) / (m - 1)) * (m - 1) == n - 1
        for n, m in zip(src.shape, shape)
    ):
        plan = binding.zoom_plan(
            src.shape, shape, src.dtype, order, "nearest", **_prefilter(order)
        )
        return _apply("stretch", src, plan)
    coords = np.empty((3, *shape), np.float64)
    for axis, (n, m) in enumerate(zip(src.shape, shape)):
        coords[axis] = np.linspace(0, n - 1, m).reshape((m,) + (1,) * (2 - axis))
    return map_coordinates(src, coords, order, "nearest")


def shear(src, shifts, order):
    """Use the exact shear descriptor or the older binary-step affine subset."""
    if type(order) is not int or order not in (0, 1):
        return NotImplemented
    binding = _binding("shear3d", src, order=order)
    if binding is None:
        return NotImplemented
    if not isinstance(binding, cp._LegacyBackend) or cp._has_extensions(
        binding.adapter
    ):
        if any(abs(s) > 2**52 for row in shifts for s in row):
            return NotImplemented
        plan = binding.shear_plan(src.shape, src.dtype, shifts, order, "nearest")
        return _apply("shear3d", src, plan)

    # The integer bound keeps intermediate sums exactly representable even
    # when the binary step denominator is as large as the longest dimension.
    if max(*src.shape, *(abs(s) for row in shifts for s in row)) >= 2**24:
        return NotImplemented
    spans = tuple(max(1, n - 1) for n in src.shape)
    for row in shifts:
        for shift, span in zip(row, spans):
            denominator = span // gcd(2 * shift, span)
            if denominator & (denominator - 1):  # Not a power of two.
                return NotImplemented
    shifts = np.asarray(shifts, np.float64)
    matrix = np.eye(3) + 2 * shifts / spans
    plan = binding.affine_plan(
        src.shape,
        src.shape,
        src.dtype,
        matrix,
        -shifts.sum(axis=1),
        order,
        "nearest",
    )
    return _apply("shear3d", src, plan)
