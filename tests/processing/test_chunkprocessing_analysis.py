"""Whole-volume analysis checks against independent derivatives and tensor fields."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy import ndimage

from qim3d.filters import _chunkprocessing as cp


@pytest.fixture
def native(native_abi):
    return native_abi[1]


@pytest.mark.parametrize("dtype,tol", [("f4", 2e-5), ("f8", 1e-10)])
def test_derivatives(native, dtype, tol):
    a = np.random.default_rng(42).standard_normal((6, 7, 9)).astype(dtype)
    a.flags.writeable = False
    out = np.empty((3, *a.shape), dtype)
    symbol = "cp_v1_analysis_volume_f" + str(a.itemsize * 8)
    smooth = ndimage.gaussian_filter(a, 1, mode="nearest")
    extended = ndimage.gaussian_filter(np.pad(a, 2, mode="edge"), 1, mode="nearest")
    first = [-0.5, 0, 0.5]
    for method in ("gaussian", "centered", "centered4"):
        with patch.object(native, symbol, wraps=getattr(native, symbol)) as call:
            assert cp.gradient(a, 1, out, method=method) is out
            call.assert_called_once()
            assert call.call_args.args[3] == a.ctypes.data
        for axis in range(3):
            if method == "gaussian":
                expected = ndimage.gaussian_filter(
                    a, 1, order=np.eye(3, dtype=int)[axis], mode="nearest"
                )
            elif method == "centered":
                expected = ndimage.correlate1d(smooth, first, axis, mode="nearest")
            else:
                expected = ndimage.correlate1d(
                    extended, np.array([1, -8, 0, 8, -1]) / 12, axis
                )[2:-2, 2:-2, 2:-2]
            np.testing.assert_allclose(
                out[axis], expected, atol=tol, rtol=tol, strict=True
            )
    h = np.empty((6, *a.shape), dtype)
    assert cp.hessian(a, 1, h) is h
    for component, (i, j) in zip(h, zip(*np.triu_indices(3)), strict=True):
        if i == j:
            expected = ndimage.correlate1d(smooth, [1, -2, 1], i, mode="nearest")
        else:
            d = ndimage.correlate1d(smooth, first, i, mode="nearest")
            expected = ndimage.correlate1d(d, first, j, mode="nearest")
        np.testing.assert_allclose(component, expected, atol=tol, rtol=tol, strict=True)


def test_hessian_eigensystem(native_abi):
    """Map centered ZYX Hessian components to upper-triangular XYZ fields."""
    adapter, _ = native_abi
    a = np.random.default_rng(42).standard_normal((13, 19, 23), dtype="f4")
    h = np.empty((6, *a.shape), np.float32)
    cp.hessian(a, 1, h)
    h.flags.writeable = False
    fields = tuple(h[i] for i in (5, 4, 2, 3, 1, 0))
    out = np.empty((12, *a.shape), np.float32)
    assert adapter.symmetric_eigensystem3_into(fields, out) is out

    # Solve independently in ZYX coordinates. Reverse the components of
    # each XYZ vector to check its direction in the original coordinates.
    matrix = h[[[0, 1, 2], [1, 3, 4], [2, 4, 5]]].astype(np.float64)
    expected = np.linalg.eigvalsh(np.moveaxis(matrix, (0, 1), (-2, -1)))
    values = out[2::-1]
    vectors = out[3:].reshape(3, 3, *a.shape)[::-1, ::-1]
    residual = (
        np.einsum("ij...,kj...->ki...", matrix, vectors) - values[:, None] * vectors
    )
    bound = 3e-6 * np.max(np.abs(h), axis=0)
    assert np.all(np.abs(values - np.moveaxis(expected, -1, 0)) <= bound)
    assert np.all(np.abs(residual) <= bound)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)


@pytest.mark.parametrize("full", [False, True])
def test_tensor_destinations(full):
    src = np.zeros((2, 4, 5))
    binding = Mock()
    plan = binding.tensor_plan.return_value
    plan.apply_into.side_effect = lambda a, values, vectors: (values, vectors)
    with patch.object(cp, "_analysis_binding", return_value=binding):
        values, vectors = cp.tensor(src, 1, 2, full=full, method="gaussian")
    binding.tensor_plan.assert_called_once_with(
        src.dtype, 1, 2, vectors="full" if full else "smallest", method="gaussian"
    )
    source, value_dst, vector_dst = plan.apply_into.call_args.args
    assert source is src
    assert values.flags.c_contiguous and values.flags.owndata
    assert vectors.flags.c_contiguous and vectors.flags.owndata
    assert value_dst.base is values and value_dst.strides == values[::-1].strides
    if full:
        assert (
            vector_dst.base is vectors and vector_dst.strides == vectors[::-1].strides
        )
    else:
        assert vector_dst is vectors


def test_tensor_fiber_direction(native):
    from qim3d.processing import structure_tensor

    # A fiber along Z has the least variation in the last XYZ component.
    _, y, x = np.indices((17, 21, 25), dtype=float)
    src = np.exp(-((y - 10) ** 2 / 5 + (x - 12) ** 2 / 12))
    values, direction = structure_tensor(src, 1, 2, base_noise=False)
    spectrum, basis = structure_tensor(src, 1, 2, base_noise=False, smallest=False)
    assert direction.shape == (3, *src.shape)
    assert basis.shape == (3, 3, *src.shape)
    np.testing.assert_allclose(spectrum, values)
    assert np.all(np.diff(values[:, 8, 10, 12]) > 0)
    for vector in (direction, basis[0]):
        np.testing.assert_allclose(abs(vector[:, 8, 10, 12]), [0, 0, 1], atol=1e-10)


@pytest.mark.parametrize("smallest", [True, False])
@pytest.mark.parametrize("dtype,noise", [("f4", False), ("f8", False), ("u2", True)])
def test_tensor(native, monkeypatch, smallest, dtype, noise):
    from qim3d.processing import structure_tensor

    a = np.random.default_rng(21).uniform(0, 5, (8, 9, 10)).astype(dtype)
    a.flags.writeable = False
    kwargs = dict(sigma=1.0, rho=1.75, base_noise=noise, smallest=smallest)
    with monkeypatch.context() as m:
        m.setenv("QIM3D_BACKEND", "original")
        ev, vec = structure_tensor(a, **kwargs)
    symbol = "cp_v1_analysis_volume_f" + str(ev.itemsize * 8)
    with patch.object(native, symbol, wraps=getattr(native, symbol)) as call:
        values, vectors = structure_tensor(a, **kwargs)
        call.assert_called_once()
        args = call.call_args.args
        assert args[5:7] == (6 if smallest else 7, 1)
        # Check the addresses that actually reached Rust, in descending order.
        directions = vectors[None] if smallest else vectors[::-1]
        fields = list(values[::-1])
        fields.extend(component for direction in directions for component in direction)
        assert list(args[9]) == [field.ctypes.data for field in fields]
        assert args[-1] == 5 * a.shape[1] * a.shape[2]
        if not noise:
            assert args[3] == a.ctypes.data
    tol = 2e-5 if ev.dtype == np.float32 else 1e-10
    np.testing.assert_allclose(values, ev, rtol=tol, atol=tol, strict=True)
    assert vectors.shape == vec.shape and vectors.dtype == vec.dtype
    # Compare eigenvectors of separated eigenvalues up to sign.
    dirs = vectors[None] if smallest else vectors
    refs = vec[None] if smallest else vec
    valid = np.diff(ev, axis=0).min(axis=0) > 0.01 * ev[-1]
    assert valid.any()
    dots = (dirs * refs).sum(axis=1)[:, valid]
    np.testing.assert_allclose(
        abs(dots), 1, atol=2e-4 if ev.dtype == np.float32 else 1e-9
    )
    if ev.dtype == np.float64:
        np.testing.assert_allclose(dirs[:, :, valid], refs[:, :, valid], atol=1e-7)
    if not smallest:
        gram = np.einsum("ic...,jc...->ij...", dirs, dirs)
        np.testing.assert_allclose(
            gram,
            np.broadcast_to(np.eye(3)[:, :, None, None, None], gram.shape),
            atol=tol,
        )


def test_tensor_alternative_and_degeneracy(native, monkeypatch):
    from qim3d.processing import structure_tensor

    z, y, x = np.indices((17, 21, 25), dtype=float)
    a = np.exp(-((y - 0.4 * z - 7) ** 2 + (x - 0.7 * z - 6) ** 2) / 10) + 0.03 * np.sin(
        0.31 * y + 0.09 * x
    )
    ev, vec = structure_tensor(a, 1, 3, base_noise=False)
    vals, dirs = cp.tensor(a, 1, 3, full=False, method="centered4")
    assert np.linalg.norm(vals - ev) / np.linalg.norm(ev) < 0.007
    dot = np.abs((dirs * vec).sum(axis=0))
    assert np.percentile(np.degrees(np.arccos(dot.clip(0, 1))), 95) < 0.15
    a = np.zeros((3, 4, 5))
    ev, vec = structure_tensor(a, base_noise=False)
    assert not ev.any() and np.isfinite(vec).all()
    monkeypatch.setenv("QIM3D_BACKEND", "auto")
    with np.errstate(invalid="ignore"):
        _, original = structure_tensor(a, base_noise=False)
    assert np.isnan(original).all()


def test_analysis_validation_and_failure(native):
    from qim3d.processing import structure_tensor

    a = np.ones((3, 5, 7))
    with pytest.raises(NotImplementedError):
        structure_tensor(a.T)
    with pytest.raises(NotImplementedError):
        cp.gradient(a, 1, np.broadcast_to(a, (3, *a.shape)), method="gaussian")
    with patch.object(native, "cp_v1_analysis_volume_f64", return_value=3) as call:
        with pytest.raises(RuntimeError, match="Native execution"):
            structure_tensor(a, base_noise=False)
        call.assert_called_once()


def test_tensor_residual_and_seed(native):
    import structure_tensor as st

    from qim3d.processing import structure_tensor

    a = np.random.default_rng(42).standard_normal((6, 7, 9)).astype(np.float32)
    before = a.copy()
    # Make the seeded noise visible and check the promoted source precision.
    a *= 1e-10
    source = a + np.random.default_rng(0).uniform(0, 1e-10, a.shape)
    val, vec = structure_tensor(a, 1, 2, smallest=False)
    assert val.dtype == vec.dtype == np.float64
    fields = st.structure_tensor_3d(source, 1, 2)
    matrix = fields[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    residual = np.einsum("ij...,kj...->ki...", matrix, vec) - val[:, None] * vec
    assert np.abs(residual).max() < np.abs(fields).max() * 1e-10
    np.testing.assert_array_equal(a, before * 1e-10)


def test_unavailable_or_unsupported_tensor(monkeypatch, tmp_path):
    from qim3d.processing import structure_tensor

    a = np.ones((3, 4, 5))
    monkeypatch.setenv("QIM3D_BACKEND", "require")
    monkeypatch.setenv("CHUNKPROCESSING_LIB", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="unavailable"):
        structure_tensor(a, base_noise=False)
    with pytest.raises(NotImplementedError):
        structure_tensor(a, sigma=0)
