"""Contract checks for the development Python API and paired Rust library."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from qim3d import filters
from qim3d.filters import _chunkprocessing as cp


def test_released_module_is_unavailable(monkeypatch):
    module = SimpleNamespace(
        API_REVISION=1, open_backend=lambda path: pytest.fail("opened old package")
    )
    monkeypatch.setattr(cp, "_package", lambda development: module)
    src = np.arange(65, dtype="u2")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.Threshold(7)(src), src > 7)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    with pytest.raises(RuntimeError, match="unavailable"):
        filters.Threshold(7)(src)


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
