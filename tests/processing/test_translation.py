"""Translation checks with the optional native ABI and the NumPy reference."""

import os
import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest

from qim3d import processing
from qim3d.filters import _chunkprocessing as cp


@pytest.fixture
def native(monkeypatch):
    if os.getenv("QIM3D_TEST_NATIVE") != "1":
        pytest.skip("set QIM3D_TEST_NATIVE=1 for ABI tests")
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, lib = cp._load(os.environ["CHUNKPROCESSING_LIB"])
    assert lib is not None and hasattr(adapter, "fft_plan")
    return lib


@pytest.fixture(params=["original", "require"])
def mode(request, monkeypatch):
    if request.param == "require":
        request.getfixturevalue("native")
    monkeypatch.setenv("QIM3D_BACKEND", request.param)
    return request.param


@pytest.mark.parametrize(
    "shape,delta,expected",
    [
        ((3, 5, 7), (1, -2, 3), (-1, 2, -3)),
        ((4, 6, 8), (2, -3, 4), (-2, -3, -4)),
        ((1, 7, 11), (0, 3, 9), (0, -3, 2)),
        ((5, 1, 1), (-2, 0, 0), (2, 0, 0)),
    ],
)
def test_translation(mode, shape, delta, expected):
    src = np.random.default_rng(42).standard_normal(shape, dtype="f4")
    moved = np.roll(src, delta, axis=(0, 1, 2)) * 2 + 5
    src.flags.writeable = moved.flags.writeable = False
    before = src.copy(), moved.copy()
    shift = processing.estimate_translation(src, moved)
    assert shift == expected and all(type(x) is int for x in shift)
    assert processing.estimate_translation(src, src) == (0, 0, 0)
    np.testing.assert_array_equal(src, before[0])
    np.testing.assert_array_equal(moved, before[1])


def test_cropped_translation_with_noise(mode):
    rng = np.random.default_rng(42)
    a = rng.standard_normal((15, 23, 31), dtype="f4")
    moved = rng.standard_normal(a.shape, dtype="f4") * 0.1
    moved[2:, :-3, 4:] += a[:-2, 3:, :-4]
    assert processing.estimate_translation(a, moved) == (-2, 3, -4)


def test_mixed_precision(monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    a = np.random.default_rng(42).integers(0, 4096, (7, 9, 11), dtype="u2")
    moved = np.roll(a, 2, axis=1).astype("f4")
    assert processing.estimate_translation(a, moved) == (0, -2, 0)
    assert processing.estimate_translation(moved, a) == (0, 2, 0)


def test_correlation_field(mode):
    from qim3d.processing._translation import _phase_correlation

    # Full double-precision spectrum with unrelated images, including phase.
    a, b = np.random.default_rng(9).random((2, 5, 4, 7), dtype="f4")
    cross = np.fft.fftn(a.astype(float)) * np.conj(np.fft.fftn(b.astype(float)))
    cross[0, 0, 0] = 0
    expected = np.fft.ifftn(cross / np.maximum(np.abs(cross), 1e-12)).real
    actual = _phase_correlation(a, b)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_ambiguous(mode):
    a = np.zeros((3, 4, 6), np.float32)
    a[1, 1, ::3] = 1
    with pytest.raises(ValueError, match="ambiguous"):
        processing.estimate_translation(a, a)


def test_disjoint_frequencies(mode):
    a = np.ones((4, 4, 4), dtype="f4")
    a[::2] = -1
    with pytest.raises(ValueError, match="shared frequencies"):
        processing.estimate_translation(a, a.swapaxes(0, 1).copy())


def test_invalid(monkeypatch):
    monkeypatch.setattr(cp, "_load", lambda path: pytest.fail("native probe"))
    a = np.arange(60, dtype="f4").reshape(3, 4, 5)
    for bad in (a[0], a[..., :0], a[:2], np.zeros_like(a), a.astype("i8") + 2**54):
        with pytest.raises(ValueError):
            processing.estimate_translation(a, bad)
    for value in (np.nan, np.inf, -np.inf):
        bad = a.copy()
        bad.flat[0] = value
        with pytest.raises(ValueError):
            processing.estimate_translation(bad, a)
    for bad in (a.astype("c8"), a.tolist(), np.ma.array(a)):
        with pytest.raises(TypeError):
            processing.estimate_translation(bad, a)


def test_fallback(monkeypatch):
    monkeypatch.setattr(cp, "_load", lambda path: pytest.fail("native probe"))
    a = np.zeros((3, 5, 7), np.float32)
    a[1, 2, 3] = 1
    for src in (
        a.T,
        a[:, :, ::-1],
        a.astype("u2"),
        a.astype("f8"),
        a.astype(">f4"),
        a.astype(bool),
    ):
        moved = np.roll(src, 1, axis=2)
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert processing.estimate_translation(src, moved) == (0, 0, -1)
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with pytest.raises(NotImplementedError):
            processing.estimate_translation(src, moved)
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    assert processing.estimate_translation(a, a) == (0, 0, 0)
    for pair, error in [
        ((None, None), RuntimeError),
        ((object(), object()), NotImplementedError),
    ]:
        monkeypatch.setattr(cp, "_load", lambda path: pair)
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert processing.estimate_translation(a, a) == (0, 0, 0)
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        with pytest.raises(error):
            processing.estimate_translation(a, a)


def test_native_plan_and_buffers(native, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    a, b = np.random.default_rng(42).random((2, 7, 9, 11), dtype="f4")
    with (
        patch.object(native, "cp_v1_fft_plan", wraps=native.cp_v1_fft_plan) as plan,
        patch.object(
            native, "cp_v1_fft_execute", wraps=native.cp_v1_fft_execute
        ) as execute,
        patch.object(native, "cp_v1_fft_free", wraps=native.cp_v1_fft_free) as free,
    ):
        processing.estimate_translation(a, b)
        plan.assert_called_once()
        free.assert_called_once()
        first, second, inverse = [call.args for call in execute.call_args_list]
    assert [first[1], second[1], inverse[1]] == [0, 0, 2]
    assert (first[2], second[2]) == (a.ctypes.data, b.ctypes.data)
    assert first[4] == inverse[2] and second[4] == inverse[4]
    assert first[6] == second[6] == inverse[6]


def test_native_failure(native, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    a = np.random.default_rng(42).random((5, 7, 9), dtype="f4")
    with (
        patch.object(native, "cp_v1_fft_execute", return_value=3) as execute,
        patch.object(native, "cp_v1_fft_free", wraps=native.cp_v1_fft_free) as free,
        pytest.raises(RuntimeError, match="Native execution"),
    ):
        processing.estimate_translation(a, a)
    execute.assert_called_once()
    free.assert_called_once()


def test_native_peak(native):
    a = np.random.default_rng(42).random((32, 96, 128), dtype="f4")
    processing.estimate_translation(a, a)
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        processing.estimate_translation(a, a)
        allocated = tracemalloc.get_traced_memory()[1] - start
    finally:
        if not tracing:
            tracemalloc.stop()
    # Two packed spectra, line work and a small allowance for ufunc buffers.
    assert allocated < 16 * 32 * 96 * 65 + 256 * 1024
