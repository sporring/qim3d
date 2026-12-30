"""Whole-volume integer translation by phase correlation."""

import logging

import numpy as np

from qim3d.filters import _chunkprocessing as cp

_logger = logging.getLogger(__name__)


def _validate_layout(volume):
    if type(volume) not in (np.ndarray, np.memmap) or (
        volume.dtype.kind not in "biuf" or volume.itemsize > 8
    ):
        raise TypeError("Expected a real numeric NumPy array")
    if volume.ndim != 3 or not volume.size:
        raise ValueError("Expected a nonempty 3D volume")


def _validate_values(volume):
    low, high = volume.min(), volume.max()
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError("Translation requires finite voxel values")
    if low == high:
        raise ValueError("Translation is undefined for constant volumes")
    if volume.dtype.kind in "iu" and (int(low) < -(2**53) or int(high) > 2**53):
        raise ValueError("Integer intensities must be within ±2**53")


def _cross_power(left, right):
    """Normalize the product, overwriting both private spectra."""
    left.flat[0] = right.flat[0] = 0
    np.conjugate(right, out=right)
    # Keep the more precise spectrum for mixed NumPy inputs.
    if left.itemsize < right.itemsize:
        left, right = right, left
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        np.multiply(left, right, out=left)
        # With mixed precision a Complex64 slot holds one Float64 magnitude.
        magnitude = right.real if left.dtype == right.dtype else right.view(np.float64)
        np.absolute(left, out=magnitude)
        peak = magnitude.max()
        if not np.isfinite(peak) or peak == 0:
            raise ValueError(
                "No usable shared frequencies. Check contrast and intensity scale."
            )
        info = np.finfo(magnitude.dtype)
        np.maximum(magnitude, max(8 * info.eps * peak, info.tiny), out=magnitude)
        np.reciprocal(magnitude, out=magnitude)
        np.multiply(left, magnitude, out=left)
    return left


def _native_correlation(reference, moving, selection):
    if max(reference.shape) > 2**31 - 1 or not all(
        cp._dense(a) and a.dtype == np.float32 for a in (reference, moving)
    ):
        return cp._unsupported(selection, "estimate_translation")
    binding = cp._binding(selection, "estimate_translation")
    if binding is None:
        return NotImplemented

    with binding.fft_plan(reference.shape, real=True) as plan:
        length = max(plan.workspace_len(), plan.workspace_len(True, consume=True))
        work = np.empty(length, np.float32)
        left = np.empty(
            (*reference.shape[:-1], reference.shape[-1] // 2 + 1), np.complex64
        )
        right = np.empty_like(left)
        for src, dst in ((reference, left), (moving, right)):
            if plan.forward_into(src, dst, work) is not dst:
                raise RuntimeError("Unexpected FFT destination")
        _cross_power(left, right)
        # The second packed spectrum has at least reference.size real slots.
        # Neither the correlation nor the consuming inverse aliases an input.
        out = (
            right.view(np.float32)
            .reshape(-1)[: reference.size]
            .reshape(reference.shape)
        )
        if plan.inverse_consume(left, out, work) is not out:
            raise RuntimeError("Unexpected inverse FFT destination")
        _logger.debug("estimate_translation executed by ChunkProcessing")
        return out


def _phase_correlation(reference, moving):
    if reference.ndim not in (2, 3) or reference.shape != moving.shape:
        raise ValueError("Phase correlation requires matching YX or ZYX arrays")
    selection = cp.backend()
    if selection != "original":
        result = _native_correlation(reference, moving, selection)
        if result is not NotImplemented:
            return result
    spectrum = _cross_power(np.fft.rfftn(reference), np.fft.rfftn(moving))
    return np.fft.irfftn(spectrum, s=reference.shape, axes=tuple(range(reference.ndim)))


def estimate_translation(
    reference: np.ndarray, moving: np.ndarray
) -> tuple[int, int, int]:
    """Estimate the integer shift that aligns a moving volume to a reference.

    Phase correlation compares two scans sampled on the same grid. The
    returned shift uses NumPy axis order (Z, Y, X) and periodic boundaries.
    For example, an object that moved three voxels towards increasing X
    needs a shift of −3 in X. At exactly half an even axis length the
    negative shift is returned. Singleton axes contribute zero.

    Use this for translations with similar contrast and substantial overlap.
    A unique peak alone cannot establish that two scans are related.
    Cropping, rotation and strong boundary discontinuities can bias the
    estimate. Applying the shift with `np.roll` wraps voxels across edges.
    The optional ChunkProcessing backend accepts dense C-order Float32
    inputs. Automatic selection uses NumPy for other supported arrays.

    Args:
        reference: Nonempty 3D real NumPy array on the target grid.
        moving: 3D real NumPy array of the same shape. Both inputs must
            be finite and nonconstant. Supported intensities are Boolean,
            integers within ±2⁵³ and Float16, Float32 or Float64.

    Returns:
        The signed (Z, Y, X) shift to apply to `moving`, in voxels.

    Raises:
        TypeError: An input is not a supported real NumPy array.
        ValueError: Inputs have incompatible shapes or intensities, or
            the correlation has no unique usable peak.

    Example:
        ```python
        import numpy as np
        import qim3d

        reference = np.zeros((9, 15, 17), dtype=np.float32)
        reference[3:6, 4:8, 6:11] = 1
        moving = np.roll(reference, (1, -2, 3), axis=(0, 1, 2))
        shift = qim3d.processing.estimate_translation(reference, moving)
        assert shift == (-1, 2, -3)
        aligned = np.roll(moving, shift, axis=(0, 1, 2))
        np.testing.assert_array_equal(aligned, reference)
        ```
    """
    _validate_layout(reference)
    _validate_layout(moving)
    if reference.shape != moving.shape:
        raise ValueError("The two volumes must have identical shapes")
    _validate_values(reference)
    _validate_values(moving)
    correlation = _phase_correlation(reference, moving)
    index = np.argmax(correlation)
    peak = correlation.flat[index]
    # The field is private. Exclude its maximum without a volume-sized mask.
    correlation.flat[index] = -np.inf
    if not np.isfinite(peak) or peak <= 0 or correlation.max() >= peak * (1 - 1e-5):
        raise ValueError("Translation is ambiguous. Expected one distinct peak.")
    position = np.unravel_index(index, reference.shape)
    return tuple(
        int(i) if 2 * i < n else int(i) - n for i, n in zip(position, reference.shape)
    )
