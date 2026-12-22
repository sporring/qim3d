"""Installed numerical package acceptance. Run without a source checkout."""

import os
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from qim3d import filters
from qim3d.filters import _chunkprocessing as backend

pytestmark = pytest.mark.skipif(
    os.getenv("QIM3D_TEST_WHEEL") != "1", reason="requires the numerical wheel"
)


@pytest.fixture
def package(monkeypatch):
    import chunkprocessing as cp

    dist = distribution("chunkprocessing")
    assert cp.__version__ == dist.version
    assert (
        Path(cp.__file__).resolve()
        == dist.locate_file("chunkprocessing/__init__.py").resolve()
    )
    assert "CHUNKPROCESSING_LIB" not in os.environ
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    backend._load.cache_clear()
    yield cp
    backend._load.cache_clear()


def test_bundled_dispatch(package, monkeypatch):
    adapter, lib = backend._load(None)
    assert adapter is package._native
    assert Path(lib._name).parent == Path(package.__file__).resolve().parent
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    src.flags.writeable = False
    dst = np.empty_like(src)
    expected = package.maximum_into(src, np.empty_like(src))
    symbol = "cp_v1_maximum_volume_u16"
    with patch.object(lib, symbol, wraps=getattr(lib, symbol)) as spy:
        assert filters.maximum(src, 3, output=dst) is dst
        spy.assert_called_once()
        np.testing.assert_array_equal(dst, expected, strict=True)
        monkeypatch.delenv("QIM3D_BACKEND")
        np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)
        assert spy.call_count == 2
        monkeypatch.setenv("QIM3D_BACKEND", "original")
        np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)
        assert spy.call_count == 2


def test_bundled_tophat(package, monkeypatch):
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    with patch.object(
        package._native, "grey_plan", wraps=package._native.grey_plan
    ) as plan:
        filters.tophat(src, radius=1)
        plan.assert_called_once()


def test_bad_override_after_discovery(package, monkeypatch, tmp_path):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    expected = filters.maximum(src, 3)
    dst = np.full_like(src, 65535)
    for path in ("", str(tmp_path / "absent")):
        monkeypatch.setenv("CHUNKPROCESSING_LIB", path)
        with pytest.raises(RuntimeError, match="unavailable"):
            filters.maximum(src, 3, output=dst)
        assert (dst == 65535).all()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)
    monkeypatch.setenv("CHUNKPROCESSING_LIB", package._library()._name)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)


def test_missing_bundle(package, monkeypatch):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    with patch.object(package, "_library", side_effect=RuntimeError("missing")):
        with pytest.raises(RuntimeError, match="unavailable"):
            filters.maximum(src, 3, output=dst)
        assert (dst == 65535).all()
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert filters.maximum(src, 3, output=dst) is dst
    np.testing.assert_array_equal(
        dst, package.maximum_into(src, np.empty_like(src)), strict=True
    )


@pytest.mark.parametrize("abi", [1, 99])
def test_bad_exports_before_write(package, monkeypatch, tmp_path, abi):
    # Exercise the actual wheel's ABI and complete export checks without a compiler.
    from types import SimpleNamespace
    from unittest.mock import Mock

    bad = SimpleNamespace(cp_v1_abi=Mock(return_value=abi), cp_v1_threshold=Mock())
    path = tmp_path / "incompatible"
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(path))
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    with patch("ctypes.CDLL", return_value=bad):
        with pytest.raises(RuntimeError, match="unavailable"):
            filters.maximum(src, 3, output=dst)
        bad.cp_v1_abi.assert_called_once()
        bad.cp_v1_threshold.assert_not_called()
        assert (dst == 65535).all()
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert filters.maximum(src, 3, output=dst) is dst
    np.testing.assert_array_equal(
        dst, package.maximum_into(src, np.empty_like(src)), strict=True
    )


def test_incompatible_package(package, monkeypatch):
    monkeypatch.setattr(package, "__version__", "1.0.0")
    with patch.object(package, "_library", side_effect=AssertionError):
        assert backend._load(None) == (None, None)


def test_previously_cached_external_library(package, tmp_path):
    # A previous direct call to the package may have cached an override.
    with patch.object(package, "_library") as loader:
        loader.return_value._name = str(tmp_path / "external")
        assert backend._load(None) == (None, None)
