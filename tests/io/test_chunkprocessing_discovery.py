"""Storage discovery must also work without any ChunkProcessing wheels installed."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qim3d.io import _storage, _tiff


@pytest.fixture(autouse=True)
def clean_selection(monkeypatch):
    for name in ("TIFF", "HDF5", "ZARR"):
        monkeypatch.delenv(f"CHUNKPROCESSING_{name}_LIB", raising=False)
    monkeypatch.setenv("QIM3D_BACKEND", "require")


def test_independent_formats(monkeypatch):
    adapter = SimpleNamespace(
        __package__="chunkprocessing_hdf5",
        _library=lambda: SimpleNamespace(_name="bundled"),
    )

    def load(name):
        if name == "chunkprocessing_hdf5":
            return adapter
        if name == "chunkprocessing_hdf5._asset":
            return SimpleNamespace(LIBRARY="bundled")
        if name == "chunkprocessing_zarr":
            return SimpleNamespace(__package__="")  # standalone source module
        if name == "chunkprocessing_tiff":
            raise ModuleNotFoundError(name=name)
        pytest.fail(f"Unexpected import of {name}")

    monkeypatch.setattr(_storage, "import_module", load)
    assert _storage._binding("HDF5") == (adapter, True)
    assert _storage._binding("ZARR") == (None, False)
    assert _tiff._binding() == (None, False)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert _storage._binding("HDF5") == (adapter, False)


def test_bypass_discovery(monkeypatch):
    load = Mock(side_effect=AssertionError)
    monkeypatch.setattr(_storage, "import_module", load)
    monkeypatch.setenv("QIM3D_BACKEND", "original")
    assert _tiff._binding() == (None, False)
    assert _storage._binding("HDF5") == (None, False)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert _tiff._binding(writing=True) == (None, False)
    assert _storage._binding("ZARR", prefer=False) == (None, False)
    monkeypatch.setenv("CHUNKPROCESSING_TIFF_LIB", "")
    assert _tiff._binding() == (None, False)
    load.assert_not_called()


@pytest.mark.parametrize("error", [ModuleNotFoundError(name="dependency"), OSError()])
def test_broken_installation(monkeypatch, error):
    monkeypatch.setattr(_storage, "import_module", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="TIFF") as exc:
        _tiff._binding()
    assert exc.value.__cause__ is error
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert _tiff._binding() == (None, False)


def test_cached_override_is_not_the_bundle(monkeypatch):
    adapter = SimpleNamespace(
        __package__="chunkprocessing_zarr",
        _library=lambda: SimpleNamespace(_name="development"),
    )

    def load(name):
        if name == "bindings.python.chunkprocessing_zarr":
            raise ModuleNotFoundError(name="bindings")
        if name == "chunkprocessing_zarr":
            return adapter
        assert name == "chunkprocessing_zarr._asset"
        return SimpleNamespace(LIBRARY="bundled")

    monkeypatch.setattr(_storage, "import_module", load)
    monkeypatch.setenv("CHUNKPROCESSING_ZARR_LIB", "development")
    assert _storage._binding("ZARR") == (adapter, True)
    monkeypatch.delenv("CHUNKPROCESSING_ZARR_LIB")
    with pytest.raises(RuntimeError, match="ZARR"):
        _storage._binding("ZARR")
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    assert _storage._binding("ZARR") == (None, False)
