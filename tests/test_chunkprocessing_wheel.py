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
    backend._legacy_load.cache_clear()
    yield cp
    backend._legacy_load.cache_clear()


def test_bundled_dispatch(package, monkeypatch):
    adapter, lib = backend._load(None)
    if hasattr(package, "API_REVISION"):
        assert adapter is package
        assert lib is package.open_backend()
        lib = lib._lib  # Instrument the actual ABI entry point.
    else:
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
    bundle = backend._load(None)[1]
    expected = filters.maximum(src, 3)
    dst = np.full_like(src, 65535)
    for path in ("", str(tmp_path / "absent")):
        monkeypatch.setenv("CHUNKPROCESSING_LIB", path)
        with pytest.raises(RuntimeError, match="unavailable"):
            filters.maximum(src, 3, output=dst)
        assert (dst == 65535).all()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)
    monkeypatch.setenv("CHUNKPROCESSING_LIB", getattr(bundle, "_lib", bundle)._name)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)


def test_missing_bundle(package, monkeypatch):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    if hasattr(package, "API_REVISION"):
        name, error = "open_backend", package.BackendUnavailableError
    else:
        name, error = "_library", RuntimeError
    with patch.object(package, name, side_effect=error("missing")):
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
    if hasattr(package, "API_REVISION"):
        monkeypatch.setattr(package, "API_REVISION", 2)
        with patch.object(package, "open_backend", side_effect=AssertionError):
            assert backend._load(None) == (None, None)
        return
    monkeypatch.setattr(package, "__version__", "1.0.0")
    with patch.object(package, "_library", side_effect=AssertionError):
        assert backend._load(None) == (None, None)


def test_previously_cached_external_library(package, tmp_path):
    # A previous direct call to the package may have cached an override.
    with patch.object(package, "_library") as loader:
        loader.return_value._name = str(tmp_path / "external")
        if hasattr(package, "API_REVISION"):
            assert backend._load(None) == (package, package.open_backend())
            loader.assert_not_called()
        else:
            assert backend._load(None) == (None, None)


@pytest.fixture
def api(package):
    if not hasattr(package, "API_REVISION"):
        pytest.skip("pre-revision wheel")
    assert package.API_REVISION == 1
    return package


def test_public_selection_recovery(api, monkeypatch):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    selected = api.open_backend()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        api,
        "open_backend",
        side_effect=[
            api.BackendUnavailableError("missing"),
            selected,
            RuntimeError("unexpected"),
        ],
    ) as select:
        first = filters.maximum(src, 3)
        monkeypatch.setenv("QIM3D_BACKEND", "require")
        np.testing.assert_array_equal(filters.maximum(src, 3), first, strict=True)
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        with pytest.raises(RuntimeError, match="unexpected"):
            filters.maximum(src, 3)
        assert select.call_count == 3


def test_execution_failure_never_retried(api, monkeypatch):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with patch.object(
        type(api.open_backend()),
        "maximum_into",
        side_effect=api.BackendUnavailableError("after dispatch"),
    ) as call:
        with pytest.raises(api.BackendUnavailableError, match="after dispatch"):
            filters.maximum(src, 3, output=dst)
        call.assert_called_once()
        assert call.call_args.args[0] is src
        assert call.call_args.args[1] is dst
        assert (dst == 65535).all()


@pytest.mark.parametrize("step", [1, 2])
def test_public_sampling_preflight(api, step):
    from qim3d import _spatial

    src = np.arange(120, dtype="f4").reshape(3, 5, 8)[:, :, ::step]
    src.flags.writeable = False
    coords = np.array([[1.0], [2.0], [3.0]])
    selected = api.open_backend()
    with patch.object(
        type(selected),
        "validate_sampling_source",
        wraps=selected.validate_sampling_source,
    ) as validate:
        result = _spatial.map_coordinates(src, coords, 1)
        validate.assert_called_once()
        assert validate.call_args.args[0] is src
        assert result[0] == src[1, 2, 3]
        validate.side_effect = ValueError("unsafe storage")
        with pytest.raises(NotImplementedError):
            _spatial.map_coordinates(src, coords, 1)


def test_relative_override_is_independent(api, tmp_path, monkeypatch):
    # The module's default may already be bound to the bundle. Each new
    # selection must still resolve a relative path against the current cwd.
    import shutil

    bundled = api.open_backend()
    path = Path(bundled._lib._name)
    shutil.copyfile(path, tmp_path / path.name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHUNKPROCESSING_LIB", path.name)
    explicit = api.open_backend()
    assert explicit is not bundled
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    symbol = "cp_v1_maximum_volume_u16"
    with (
        patch.object(
            explicit._lib, symbol, wraps=getattr(explicit._lib, symbol)
        ) as ext,
        patch.object(
            bundled._lib, symbol, wraps=getattr(bundled._lib, symbol)
        ) as default,
    ):
        expected = filters.maximum(src, 3)
        ext.assert_called_once()
        default.assert_not_called()
        monkeypatch.chdir(tmp_path.parent)
        with pytest.raises(RuntimeError, match="unavailable"):
            filters.maximum(src, 3)
        monkeypatch.delenv("CHUNKPROCESSING_LIB")
        np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)
        default.assert_called_once()
        ext.assert_called_once()
