"""Fixtures shared across the test suite"""

import builtins
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def native_selection(monkeypatch):
    """Select the same numerical implementation as qim3d for ABI checks."""
    if os.getenv("QIM3D_TEST_NATIVE") != "1":
        pytest.skip("set QIM3D_TEST_NATIVE=1 for ABI tests")
    from qim3d.filters import _chunkprocessing as cp

    monkeypatch.setenv("QIM3D_BACKEND", "require")
    adapter, selected = cp._load(os.getenv("CHUNKPROCESSING_LIB"))
    assert adapter is not None and selected is not None
    return adapter, selected


@pytest.fixture
def public_api(native_selection):
    return getattr(native_selection[0], "API_REVISION", None) == 1


@pytest.fixture
def native_abi(native_selection, public_api):
    # Only instrumentation reaches through the public object to spy on ctypes.
    adapter, selected = native_selection
    if public_api:
        return adapter._native, selected._lib
    return adapter, selected


def pytest_addoption(parser):
    parser.addoption(
        "--no-direct-scipy",
        action="store_true",
        help="Fail on direct SciPy imports from qim3d, including cached imports.",
    )


def _block_direct_scipy(monkeypatch):
    original = builtins.__import__

    def checked(name, globals=None, locals=None, fromlist=(), level=0):
        caller = (globals or {}).get("__name__", "")
        if (
            not level
            and (name == "scipy" or name.startswith("scipy."))
            and (caller == "qim3d" or caller.startswith("qim3d."))
        ):
            pytest.fail(f"{caller} imported {name}")
        return original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", checked)


def pytest_configure(config):
    if config.getoption("--no-direct-scipy"):
        patch = pytest.MonkeyPatch()
        config.add_cleanup(patch.undo)
        _block_direct_scipy(patch)


@pytest.fixture
def no_direct_scipy(monkeypatch, request):
    if not request.config.getoption("--no-direct-scipy"):
        _block_direct_scipy(monkeypatch)


@pytest.fixture
def make_dataset(tmp_path):
    """
    Factory fixture that creates a temporary dataset for testing deep learning tools.

    Creates two folders, 'train' and 'test', who each also have two subfolders 'images' and 'labels'.
    n random images are then added to all four subfolders.
    The dataset is placed in a temporary directory that pytest removes after the test.

    Args:
        folder (str or Path, optional): Where to create the dataset. Defaults to the test's `tmp_path`.
        n (int, optional): Number of random images and labels in the temporary dataset.
        img_shape (tuple, optional): Tuple with the depth, height and width of the images and labels.

    Returns:
        Path: The folder containing the dataset.

    Example:
        >>> def test_something(make_dataset):
        ...     folder = make_dataset(n=10, img_shape=(16, 16, 16))

    """

    from qim3d.io import save

    def _make(folder=None, n=3, img_shape=(32, 32, 32)):
        folder = tmp_path if folder is None else Path(folder)

        # Random image
        img = np.random.randint(2, size=img_shape, dtype=np.uint8)

        for split in ["train", "test"]:
            for sub_folder in ["images", "labels"]:
                path = folder / split / sub_folder
                path.mkdir(parents=True)
                for i in range(n):
                    save(
                        str(path / f"img_{split}{i}.nii.gz"),
                        img,
                        compression=True,
                        replace=True,
                    )

        return folder

    return _make
