"""Installed numerical package acceptance. Run without a source checkout."""

import os
import shutil
import subprocess
import sys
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
    assert cp.API_REVISION >= 11
    assert cp.PackedMask is cp.open_backend().PackedMask
    return cp


def test_bundled_dispatch(package, monkeypatch):
    adapter, lib = backend._load(None)
    assert adapter is package
    assert lib is package.open_backend()
    lib = lib._lib  # Instrument the actual ABI entry point.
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
    selected = package.open_backend()
    with patch.object(type(selected), "grey_plan", wraps=selected.grey_plan) as plan:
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
    monkeypatch.setenv("CHUNKPROCESSING_LIB", bundle._lib._name)
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    np.testing.assert_array_equal(filters.maximum(src, 3), expected, strict=True)


def test_missing_bundle(package, monkeypatch):
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    with patch.object(
        package, "open_backend", side_effect=package.BackendUnavailableError("missing")
    ):
        with pytest.raises(RuntimeError, match="unavailable.*missing") as exc:
            filters.maximum(src, 3, output=dst)
        assert isinstance(exc.value.__cause__, package.BackendUnavailableError)
        assert (dst == 65535).all()
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert filters.maximum(src, 3, output=dst) is dst
    np.testing.assert_array_equal(
        dst, package.maximum_into(src, np.empty_like(src)), strict=True
    )


@pytest.mark.parametrize(
    "abi,revision,reason",
    [
        (99, 11, "Native ABI 99"),
        (1, 2, "Native ABI 1"),
        (2, 4, "Native ABI 2"),
        (3, None, "Missing cp_v1_api_revision"),
        (3, 1, "Native API revision 1"),
        (3, 3, "Native API revision 3"),
        (3, 10, "Native API revision 10"),
        (3, 11, "Missing required native export"),
    ],
)
def test_bad_exports_before_write(
    package, monkeypatch, tmp_path, abi, revision, reason
):
    # Exercise the actual wheel's ABI and complete export checks without a compiler.
    from types import SimpleNamespace
    from unittest.mock import Mock

    bad = SimpleNamespace(cp_v1_abi=Mock(return_value=abi), cp_v1_threshold=Mock())
    if revision is not None:
        bad.cp_v1_api_revision = Mock(return_value=revision)
    path = tmp_path / "incompatible"
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(path))
    src = np.arange(105, dtype="u2").reshape(3, 5, 7)
    dst = np.full_like(src, 65535)
    with patch("ctypes.CDLL", return_value=bad):
        with pytest.raises(RuntimeError, match=reason) as exc:
            filters.maximum(src, 3, output=dst)
        assert isinstance(exc.value.__cause__, package.BackendUnavailableError)
        bad.cp_v1_abi.assert_called_once()
        bad.cp_v1_threshold.assert_not_called()
        assert (dst == 65535).all()
        monkeypatch.setenv("QIM3D_BACKEND", "auto")
        assert filters.maximum(src, 3, output=dst) is dst
    np.testing.assert_array_equal(
        dst, package.maximum_into(src, np.empty_like(src)), strict=True
    )


def test_incompatible_package(package, monkeypatch):
    monkeypatch.setattr(package, "API_REVISION", 1)
    with patch.object(package, "open_backend", side_effect=AssertionError):
        assert backend._load(None) == (None, None)


def test_previously_cached_external_library(package, tmp_path):
    # Start with a fresh module cache and warm it through a real public call.
    bundled = Path(package.open_backend()._lib._name)
    external = shutil.copyfile(bundled, tmp_path / bundled.name)
    script = """
import os
import numpy as np
import chunkprocessing as cp
from qim3d.filters import _chunkprocessing as backend

src = np.array([4, 5, 6], dtype='u2')
external = cp.open_backend()
out = cp.threshold_into(src, 5, np.empty(src.shape, bool))
np.testing.assert_array_equal(out, [False, False, True])
del os.environ['CHUNKPROCESSING_LIB']
package, selected = backend._load(None)
assert package is cp and selected is cp.open_backend()
assert selected is not external
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        env={**os.environ, "CHUNKPROCESSING_LIB": str(external)},
        check=True,
    )


@pytest.fixture
def api(package):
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
