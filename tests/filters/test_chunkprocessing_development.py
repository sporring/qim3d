"""Contract checks for the development Python API and paired Rust library."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from qim3d import filters
from qim3d.filters import _chunkprocessing as cp


@pytest.mark.parametrize("features", [{}, {"PackedMask": object}])
@pytest.mark.parametrize("revision", [1, 2, 3, 4, 10])
def test_stale_revision_is_unavailable(monkeypatch, features, revision):
    module = SimpleNamespace(
        API_REVISION=revision,
        open_backend=lambda path: pytest.fail("opened old package"),
        **features,
    )
    monkeypatch.setattr(cp, "_package", lambda development: module)
    src = np.arange(65, dtype="u2")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.Threshold(7)(src), src > 7)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(
        RuntimeError, match=rf"unavailable.*API revision {revision}.*11"
    ):
        filters.Threshold(7)(src)


@pytest.mark.parametrize("revision", [11, 12])
def test_cumulative_revision_selection(monkeypatch, revision):
    # No operation-specific attribute is needed to select the package.
    selected = object()
    module = SimpleNamespace(
        API_REVISION=revision, open_backend=Mock(return_value=selected)
    )
    monkeypatch.setattr(cp, "_package", lambda development: module)
    monkeypatch.setenv("CHUNKPROCESSING_LIB", "explicit")
    assert cp._binding("require", "threshold") is selected
    module.open_backend.assert_called_once_with("explicit")


def test_packed_preflight(monkeypatch):
    monkeypatch.setattr(cp, "_load", lambda path: pytest.fail("unexpected probe"))
    src = np.arange(65, dtype="u2")
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    assert cp.threshold_packed(src, 0) is NotImplemented
    for a, level in [(src[::2], 0), (src[:0], 0), (src, 1.5), (src.astype("u4"), 0)]:
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert cp.threshold_packed(a, level) is NotImplemented
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with pytest.raises(NotImplementedError):
            cp.threshold_packed(a, level)


@pytest.mark.parametrize("shape", [(1,), (2, 63), (2, 3, 64), (1, 2, 3, 65), (3, 1025)])
def test_packed_threshold(native_selection, shape):
    _, backend = native_selection
    src = np.arange(np.prod(shape), dtype="u2").reshape(shape) % 17
    src.flags.writeable = False
    expected = src > 8
    words = np.full((*shape[:-1], (shape[-1] + 63) // 64), 2**64 - 1, dtype="u8")
    dst = backend.PackedMask(words, shape[-1])
    lib = backend._lib
    with (
        patch.object(
            lib, "cp_v1_threshold_packed_u16", wraps=lib.cp_v1_threshold_packed_u16
        ) as call,
        patch.object(np, "empty", side_effect=AssertionError("temporary mask")),
    ):
        assert cp.threshold_packed(src, 8.0, out=dst) is dst
        call.assert_called_once_with(
            src.ctypes.data, src.size, 8, 0, shape[-1], words.ctypes.data, words.size
        )
    assert backend.packed_count(dst) == expected.sum()
    if shape[-1] % 64:
        assert not np.any(words[..., -1] >> (shape[-1] % 64))
    unpacked = np.empty(shape, bool)
    assert backend.unpack_mask_into(dst, unpacked) is unpacked
    np.testing.assert_array_equal(
        unpacked.view("u1"), expected.astype("u1"), strict=True
    )
    other = cp.threshold_packed(src, 12)
    assert other.words.nbytes == words.nbytes
    result = backend.PackedMask.empty(shape)
    backend.packed_logic_into(dst, other, "difference", result)
    assert backend.packed_count(result) == np.count_nonzero(expected & (src <= 12))
    with patch.object(lib, "cp_v1_threshold_packed_u16", side_effect=AssertionError):
        np.testing.assert_array_equal(filters.Threshold(8)(src), expected, strict=True)


def test_packed_output_validation(native_selection, monkeypatch):
    _, backend = native_selection
    src = np.arange(64, dtype="u2")
    dst = backend.PackedMask.empty(src.shape)
    dst.words.flags.writeable = False
    for bad in (
        dst,
        backend.PackedMask.empty((63,)),
        backend.PackedMask(src[:4].view("u8"), 64),
    ):
        with pytest.raises(NotImplementedError):
            cp.threshold_packed(src, 7, out=bad)
    np.testing.assert_array_equal(src, np.arange(64))
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        backend._lib,
        "cp_v1_threshold_packed_u16",
        side_effect=RuntimeError("partial write"),
    ) as call:
        with pytest.raises(RuntimeError, match="partial write"):
            cp.threshold_packed(src, 7)
        call.assert_called_once()


def test_correlation_orientation(native_selection):
    _, backend = native_selection
    a = np.arange(3 * 5 * 67, dtype="f4").reshape(3, 5, 67)
    weights = np.zeros((3, 3, 3), dtype="f4")
    weights[0, 1, 2] = 1
    expected = np.zeros_like(a)
    expected[1:, :, :-1] = a[:-1, :, 1:]
    out = np.empty_like(a)
    assert backend.correlate_into(a, weights, out) is out
    np.testing.assert_array_equal(out, expected, strict=True)
    expected.fill(0)
    expected[:-1, :, 1:] = a[1:, :, :-1]
    assert backend.convolve_into(a, weights, out) is out
    np.testing.assert_array_equal(out, expected, strict=True)


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2"])
def test_integer_kernel_tie(native_selection, dtype):
    _, backend = native_selection
    src = np.full((2, 3, 5), 5, dtype)
    weights = np.full((1, 1, 1), 0.1, "f4")
    for operation in (backend.correlate_into, backend.convolve_into):
        out = np.empty_like(src)
        assert operation(src, weights, out) is out
        np.testing.assert_array_equal(out, np.zeros_like(src), strict=True)


def test_binary_validation_host_paths(monkeypatch):
    a = np.arange(128 * 129, dtype="u2").reshape(128, 129)
    monkeypatch.setattr(cp, "_load", lambda path: pytest.fail("unexpected probe"))
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    assert not cp.has_at_most_two_values(a)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    for src in (a[:2], a.T, a[:, ::-1], a.astype(">u2"), a.astype("f4")):
        assert not cp.has_at_most_two_values(src)
    assert cp.has_at_most_two_values(a[:0])
    assert cp.has_at_most_two_values(a > 0)

    monkeypatch.setattr(cp, "_load", lambda path, *, required: (None, None))
    assert not cp.has_at_most_two_values(a)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        cp.has_at_most_two_values(a)


@pytest.mark.parametrize("shape", [(1, 63), (2, 32), (1, 1, 65), (3, 5, 1025)])
def test_binary_validation_reuses_one_mask(native_selection, shape):
    _, backend = native_selection
    lib = backend._lib
    a = np.full(shape, 65535, dtype="u2")
    a.flat[0] = 7
    a.flags.writeable = False
    with (
        patch.object(np, "unique", side_effect=AssertionError("sorted input")),
        patch.object(np, "empty", wraps=np.empty) as allocate,
        patch.object(
            lib, "cp_v1_threshold_packed_u16", wraps=lib.cp_v1_threshold_packed_u16
        ) as threshold,
        patch.object(lib, "cp_v1_packed_count", wraps=lib.cp_v1_packed_count) as count,
    ):
        assert cp.has_at_most_two_values(a)
        allocate.assert_called_once_with(((a.size + 63) // 64,), np.uint64)
        assert count.call_count == threshold.call_count == 2
        words = threshold.call_args_list[0].args[-2]
        for call, level in zip(threshold.call_args_list, (7, 65534), strict=True):
            assert call.args == (
                a.ctypes.data,
                a.size,
                level,
                0,
                a.size,
                words,
                (a.size + 63) // 64,
            )
    assert a.flat[0] == 7 and (a.ravel()[1:] == 65535).all()
    three = a.copy()
    three.flat[-1] = 8
    assert not cp.has_at_most_two_values(three)
    for value in (0, 65535):
        assert cp.has_at_most_two_values(np.full(shape, value, dtype="u2"))
    assert cp.has_at_most_two_values(three % 2)


def test_packed_validation_failure_is_final(native_selection, monkeypatch):
    _, backend = native_selection
    a = np.arange(8192, dtype="u2").reshape(64, 128)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with (
        patch.object(
            backend._lib, "cp_v1_packed_count", side_effect=RuntimeError("count failed")
        ) as count,
        pytest.raises(RuntimeError, match="count failed"),
    ):
        cp.has_at_most_two_values(a)
    count.assert_called_once()


def test_packed_watershed(native_selection, monkeypatch):
    from qim3d import segmentation

    _, backend = native_selection
    a = np.zeros((8, 16, 65), "u2")
    a[2:5, 2:6, 62:] = 3
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    expected, n = segmentation.watershed(a, 1)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        backend._lib, "cp_v1_packed_count", wraps=backend._lib.cp_v1_packed_count
    ) as count:
        labels, actual = segmentation.watershed(a, 1)
        assert count.call_count == 2
        np.testing.assert_array_equal(labels, expected, strict=True)
        assert actual == n
        a.flat[-1] = 2
        with pytest.raises(ValueError, match="max 2 unique values"):
            segmentation.watershed(a, 1)
        assert count.call_count == 4


def test_packed_local_thickness(native_selection):
    from qim3d import processing

    _, backend = native_selection
    a = np.full((32, 65), 17, dtype="u2")
    a[5:20, 10:25] = 99
    with (
        patch(
            "localthickness.local_thickness", side_effect=lambda image, **kwargs: image
        ),
        patch("qim3d.operations.threshold", return_value=17) as otsu,
        patch.object(
            backend._lib, "cp_v1_packed_count", wraps=backend._lib.cp_v1_packed_count
        ) as count,
    ):
        assert processing.local_thickness(a) is a
        otsu.assert_not_called()
        a.flat[-1] = 18
        np.testing.assert_array_equal(
            processing.local_thickness(a), a > 17, strict=True
        )
        otsu.assert_called_once_with(a, method="otsu")
        assert count.call_count == 4


def test_packed_morphology_revalidates_borrowed_tail(native_selection):
    _, backend = native_selection
    a = np.zeros((3, 3, 65), dtype="u2")
    a[1, 1, 64] = 2
    src = cp.threshold_packed(a, 1)
    out = backend.PackedMask.empty(a.shape)
    work = backend.PackedMask.empty(a.shape)
    assert backend.packed_zonohedral_into(src, "dilate", 1, out, scratch=work) is out
    expected = np.zeros_like(a, bool)
    expected[:2, 1:, 63:] = True
    np.testing.assert_array_equal(
        backend.unpack_mask_into(out, np.empty_like(expected)), expected
    )
    src.words[-1, -1, -1] = 2
    out.words.fill(123)
    work.words.fill(456)
    with pytest.raises(ValueError):
        backend.packed_zonohedral_into(src, "dilate", 1, out, scratch=work)
    assert (out.words == 123).all() and (work.words == 456).all()


@pytest.mark.parametrize("shape", [(0,), (3,), (19, 13, 65)])
def test_whole_threshold(native_selection, shape):
    _, backend = native_selection
    src = np.resize(np.array([4, 5, 6], dtype="u2"), shape)
    expected = src > 5
    src.flags.writeable = False
    before = src.copy()
    guard = np.full(src.size + 2, 73, dtype="u1")
    out = guard[1:-1].view(bool).reshape(shape)
    with patch.object(
        type(backend), "threshold_into", wraps=backend.threshold_into
    ) as call:
        result = filters.Threshold(5)(src)
        call.assert_called_once_with(src, 5, result)
        assert call.call_args.args[0] is src
        assert call.call_args.args[2] is result
    np.testing.assert_array_equal(result, expected, strict=True)
    assert backend.threshold_into(src, 5, out) is out
    np.testing.assert_array_equal(out.view("u1"), expected.astype("u1"), strict=True)
    assert guard[0] == guard[-1] == 73
    if src.size:
        shared = before.view(bool).reshape(-1)[: src.size].reshape(shape)
        with pytest.raises(ValueError, match="overlap"):
            backend.threshold_into(before, 5, shared)
    np.testing.assert_array_equal(src, before, strict=True)


def test_reflected_zyx_volume(native_selection):
    from scipy import ndimage

    _, backend = native_selection
    a = np.zeros((5, 7, 11), dtype="f8")
    a[0, 0, -1] = 1
    a.flags.writeable = False
    sigma = (0.5, 1.0, 1.5)
    dst = np.empty_like(a)
    with patch.object(
        type(backend), "gaussian_zyx_into", wraps=backend.gaussian_zyx_into
    ) as call:
        assert filters.Gaussian(sigma, output=dst)(a) is dst
        call.assert_called_once()
        src, scales, out = call.call_args.args
        assert src is a and out is dst and scales == sigma
        assert call.call_args.kwargs["policy"] == "auto"
    np.testing.assert_allclose(
        dst, ndimage.gaussian_filter(a, sigma, mode="reflect"), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("operation", ["median", "edt"])
def test_equal_length_workspace(native_selection, operation):
    """A swapped output and scratch can pass both dtype and length checks."""
    from scipy import ndimage

    _, backend = native_selection
    # A radius-one cube and a distance line of length nine each need 27 slots.
    shape = (3, 3, 3) if operation == "median" else (3, 9)
    src = (np.arange(27).reshape(shape) % 5).astype("f8")
    src.flags.writeable = False
    result = np.full(29, -11.0)
    scratch = np.full(29, -22.0)
    out = result[1:-1].reshape(shape)
    work = scratch[1:-1]
    if operation == "median":
        expected = ndimage.median_filter(src, 3, mode="reflect")
        actual = backend.median_into(src, 1, out, boundary="reflect", scratch=work)
    else:
        expected = ndimage.distance_transform_edt(src)
        actual = backend.edt_into(src, out, work)
    assert actual is out
    np.testing.assert_array_equal(out, expected, strict=True)
    assert result[0] == result[-1] == -11
    assert scratch[0] == scratch[-1] == -22


def test_int32_unit_kernel(native_selection):
    _, backend = native_selection
    a = np.array([16777217, -16777217], "i4").reshape(1, 1, 2)
    weights = np.ones((1, 1, 1), "f4")
    for operation in (backend.correlate_into, backend.convolve_into):
        out = np.empty_like(a)
        assert operation(a, weights, out) is out
        np.testing.assert_array_equal(out, a, strict=True)


def test_packed_reflected_erosion(native_selection):
    _, backend = native_selection
    src = cp.threshold_packed(np.ones((3, 3, 3), "u2"), 0)
    out = backend.PackedMask.empty(src.shape)
    work = backend.PackedMask.empty(src.shape)
    assert backend.packed_zonohedral_into(src, "erode", 1, out, scratch=work) is out
    expected = np.zeros(src.shape, bool)
    expected[1:, :2, 1:] = True
    np.testing.assert_array_equal(
        backend.unpack_mask_into(out, np.empty_like(expected)), expected, strict=True
    )

    a = np.zeros((9, 9, 71), "u2")
    a[2:7, 2:7, 62:67] = 1
    src = cp.threshold_packed(a, 0)
    out = backend.PackedMask.empty(src.shape)
    work = backend.PackedMask.empty(src.shape)
    for op in ("open", "close"):
        assert backend.packed_zonohedral_into(src, op, 1, out, scratch=work) is out
        np.testing.assert_array_equal(out.words, src.words, strict=True)
