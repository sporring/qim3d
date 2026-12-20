"""Opt-in ABI checks. An explicitly requested run must fail if native code is missing."""

import json
import os
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d import filters

pytestmark = pytest.mark.skipif(
    os.getenv("QIM3D_TEST_NATIVE") != "1",
    reason="set QIM3D_TEST_NATIVE=1 for ABI tests",
)


@pytest.fixture
def native(monkeypatch):
    from qim3d.filters import _chunkprocessing

    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, lib = _chunkprocessing._load(os.environ["CHUNKPROCESSING_LIB"])
    assert lib is not None
    return adapter, lib


@pytest.mark.parametrize("shape", [(0,), (6,), (2, 3), (3, 5, 7), (2, 1, 3, 4)])
def test_threshold_pointers(native, shape):
    _, lib = native
    a = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    before = a.copy()
    a.flags.writeable = False
    with patch.object(lib, "cp_v1_threshold", wraps=lib.cp_v1_threshold) as call:
        result = filters.Threshold(2)(a)
        call.assert_called_once_with(
            a.ctypes.data, a.size, 2, 0, result.ctypes.data, a.size
        )
    np.testing.assert_array_equal(result, before > 2, strict=True)
    np.testing.assert_array_equal(
        result.view(np.uint8), (before > 2).astype(np.uint8), strict=True
    )
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("width", [7, 8, 9, 63, 64, 65])
def test_offset_input_and_vector_tails(native, width):
    # One UInt16 past the allocation start, with a different row alignment
    # on each successive odd-width row. Include equality in the last lane.
    storage = np.random.default_rng(42).integers(
        65536, size=3 * 5 * width + 2, dtype=np.uint16
    )
    a = storage[1:-1].reshape(3, 5, width)
    a[0, 0, :4] = [0, 32767, 32768, 65535]
    a[-1, -1, -1] = 32767
    before = storage.copy()
    a.flags.writeable = False
    for level in (0, 32767, 65535):
        mask = filters.Threshold(level)(a)
        assert mask.dtype == np.bool_
        np.testing.assert_array_equal(
            mask.view(np.uint8), (a > level).astype(np.uint8), strict=True
        )
    np.testing.assert_array_equal(
        filters.maximum(a, 3), ndimage.maximum_filter(a, 3), strict=True
    )
    np.testing.assert_array_equal(storage, before)


@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (1, 5, 7), (3, 1, 5), (7, 5, 1), (7, 9, 13)]
)
def test_maximum_borrows_volume(native, shape):
    _, lib = native
    a = np.random.default_rng(42).integers(65536, size=shape, dtype=np.uint16)
    before = a.copy()
    a.flags.writeable = False
    guard = np.full(a.size + 2, 47, dtype=a.dtype)
    out = guard[1:-1].reshape(shape)
    with (
        patch.object(
            lib, "cp_v1_maximum_volume_u16", wraps=lib.cp_v1_maximum_volume_u16
        ) as batch,
        patch.object(
            lib, "cp_v1_maximum_u16", side_effect=AssertionError("per-plane call")
        ),
    ):
        assert filters.maximum(a, 3, mode="reflect", origin=0, output=out) is out
        batch.assert_called_once_with(
            *shape, a.ctypes.data, a.size, out.ctypes.data, out.size
        )
    assert guard[0] == guard[-1] == 47
    np.testing.assert_array_equal(out, ndimage.maximum_filter(before, 3), strict=True)
    np.testing.assert_array_equal(a, before)


def test_shared_fixtures(native):
    adapter, _ = native
    fixtures = Path(adapter.__file__).resolve().parents[2] / "tests" / "fixtures"
    case = json.loads((fixtures / "threshold-u16.json").read_text())
    a = np.array(case["input"], dtype=np.uint16).reshape(case["shape_zyx"])
    expected = np.array(case["qim3d_bool"]).reshape(a.shape)
    np.testing.assert_array_equal(
        filters.Threshold(case["threshold"])(a), expected, strict=True
    )
    for case in json.loads((fixtures / "maximum.json").read_text()):
        shape = case["shape_zyx"]
        if "input" in case:
            a = np.array(case["input"], dtype=np.uint16).reshape(shape)
            expected = np.array(case["expected"], dtype=a.dtype).reshape(shape)
        else:
            a = np.zeros(shape, dtype=np.uint16)
            a[tuple(case["impulse_zyx"])] = case["value"]
            expected = np.zeros_like(a)
            lo, hi = case["expected_box_zyx"]
            expected[tuple(map(slice, lo, hi))] = case["value"]
        np.testing.assert_array_equal(filters.Maximum(3)(a), expected, strict=True)


def test_auto_pipeline(native, monkeypatch):
    _, lib = native
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    pipeline = filters.Pipeline(
        filters.Maximum(3, save_output=True), filters.Threshold(42, save_output=True)
    )
    with (
        patch.object(lib, "cp_v1_threshold", wraps=lib.cp_v1_threshold) as threshold,
        patch.object(
            lib, "cp_v1_maximum_volume_u16", wraps=lib.cp_v1_maximum_volume_u16
        ) as maximum,
    ):
        for i in range(2):
            a = np.arange(105, dtype=np.uint16).reshape(3, 5, 7) + i
            result = pipeline(a)
            intermediate, saved = pipeline.saved_outputs
            assert result is saved
            assert (
                maximum.call_args.args[5]
                == threshold.call_args.args[0]
                == intermediate.ctypes.data
            )
            expected = ndimage.maximum_filter(a, 3)
            np.testing.assert_array_equal(intermediate, expected, strict=True)
            np.testing.assert_array_equal(result, expected > 42, strict=True)
        assert threshold.call_count == maximum.call_count == 2


def test_no_extra_pixel_buffer(native):
    a = np.ones((16, 128, 128), dtype=np.uint16)
    dst = np.empty_like(a)
    for call, payload in (
        (filters.Threshold(1), a.size),
        (filters.Maximum(3), a.nbytes),
        (filters.Maximum(3, output=dst), 0),
    ):
        call(a)
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            start = tracemalloc.get_traced_memory()[0]
            result = call(a)
            peak = tracemalloc.get_traced_memory()[1] - start
        finally:
            if not tracing:
                tracemalloc.stop()
        assert result.shape == a.shape
        assert peak < payload + 65536


def test_adapter_decline_and_abi_error(native, monkeypatch, caplog):
    _, lib = native
    a = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with monkeypatch.context() as missing:
        # Simulate the older ABI with a working threshold but no maximum.
        from qim3d.filters import _chunkprocessing

        missing.setattr(_chunkprocessing, "_load", lambda path: (native[0], object()))
        with caplog.at_level("DEBUG"):
            np.testing.assert_array_equal(
                filters.maximum(a, 3), ndimage.maximum_filter(a, 3)
            )
        assert "unsupported" in caplog.text
        missing.setenv("QIM3D_BACKEND", "require")
        with pytest.raises(NotImplementedError):
            filters.maximum(a, 3)

    out = np.zeros_like(a)

    def fail_after_one_plane(d, h, w, src, count, dst, length):
        assert dst == out.ctypes.data
        # Simulate a failed batch after writing the first plane with its real halo.
        native[0].maximum_u16_slabs_into(lib, a.shape, [(0, a[:2])], 0, out[:1])
        return 3

    monkeypatch.setattr(lib, "cp_v1_maximum_volume_u16", fail_after_one_plane)
    with pytest.raises(RuntimeError, match="Native execution failed"):
        filters.maximum(a, 3, output=out)
    np.testing.assert_array_equal(out[0], ndimage.maximum_filter(a, 3)[0])
    assert not out[1:].any()


def test_batched_slab_halos(native, monkeypatch):
    adapter, lib = native
    a = np.arange(11 * 3 * 5, dtype=np.uint16).reshape(11, 3, 5)
    a[4, 1, 2] = 65535
    slabs = [(lo, a[lo:hi].copy()) for lo, hi in [(0, 3), (3, 4), (4, 9), (9, 11)]]
    for _, slab in slabs:
        slab.flags.writeable = False
    out = np.zeros_like(a)
    original = lib.cp_v1_maximum_slabs_u16
    seen = []

    def spy(d, h, w, z, table, count, dst, length):
        assert (d, h, w) == a.shape
        assert dst == out[z].ctypes.data
        assert length == out[z : z + 4].size
        assert [(table[i].z, table[i].data, table[i].length) for i in range(count)] == [
            (start, src.ctypes.data, src.size) for start, src in group
        ]
        seen.append(z)
        return original(d, h, w, z, table, count, dst, length)

    with monkeypatch.context() as m:
        m.setattr(lib, "cp_v1_maximum_slabs_u16", spy)
        for z in range(0, len(a), 4):
            group = [(i, s) for i, s in slabs if i < z + 5 and i + len(s) > z - 1]
            dest = out[z : z + 4]
            assert adapter.maximum_u16_slabs_into(lib, a.shape, group, z, dest) is dest
    assert seen == [0, 4, 8]
    np.testing.assert_array_equal(out, ndimage.maximum_filter(a, 3), strict=True)
    for start, src in slabs:
        np.testing.assert_array_equal(src, a[start : start + len(src)])
    out.fill(42)
    with pytest.raises(ValueError):
        adapter.maximum_u16_slabs_into(lib, a.shape, slabs[2:], 4, out[4:8])
    assert np.all(out == 42)
