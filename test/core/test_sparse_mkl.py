"""Tests for the optional oneMKL sparse product path."""

import importlib.util
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import pyRadPlan
from pyRadPlan._settings import PyRadPlanSettings, SparseMklSettings
from pyRadPlan.core import sparse_mkl
from pyRadPlan.dij import Dij
from pyRadPlan.quantities import Dose


def _mkl_usable() -> bool:
    if importlib.util.find_spec("sparse_dot_mkl") is None:
        return False
    sparse_mkl._reset_state()
    try:
        return sparse_mkl._load() is not None
    finally:
        sparse_mkl._reset_state()


mkl_only = pytest.mark.skipif(not _mkl_usable(), reason="sparse-dot-mkl or oneMKL not available")


@pytest.fixture(autouse=True)
def reset_state():
    sparse_mkl._reset_state()
    old = pyRadPlan.settings.sparse_mkl.enabled
    pyRadPlan.settings.sparse_mkl.enabled = True
    yield
    pyRadPlan.settings.sparse_mkl.enabled = old
    sparse_mkl._reset_state()


@pytest.fixture
def matrix():
    rng = np.random.default_rng(7)
    dense = rng.random((60, 9))
    dense[dense < 0.7] = 0.0
    return sp.csc_matrix(dense)


def _counting_loader(monkeypatch):
    calls = []
    real = sparse_mkl._load

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(sparse_mkl, "_load", counting)
    return calls


def test_default_setting_is_enabled():
    assert PyRadPlanSettings(_env_file=None).sparse_mkl.enabled is True


def test_env_var_disables(monkeypatch):
    monkeypatch.setenv("PYRADPLAN_USE_SPARSE_MKL", "false")
    assert PyRadPlanSettings(_env_file=None).sparse_mkl.enabled is False


def test_dot_env_disables(tmp_path, monkeypatch):
    monkeypatch.delenv("PYRADPLAN_USE_SPARSE_MKL", raising=False)
    env = tmp_path / ".env"
    env.write_text("PYRADPLAN_USE_SPARSE_MKL=false\n")
    monkeypatch.chdir(tmp_path)  # the nested settings read the .env of the working directory
    assert PyRadPlanSettings().sparse_mkl.enabled is False


@pytest.fixture
def sparse_mkl_env(monkeypatch):
    """Start without any variable the ``sparse_mkl.enabled`` setting is read from."""
    for name in ("PYRADPLAN_USE_SPARSE_MKL", "PYRADPLAN_SPARSE_MKL_ENABLED", "ENABLED"):
        monkeypatch.delenv(name, raising=False)


def test_prefixed_env_var_disables(sparse_mkl_env, monkeypatch):
    monkeypatch.setenv("PYRADPLAN_SPARSE_MKL_ENABLED", "false")
    assert PyRadPlanSettings(_env_file=None).sparse_mkl.enabled is False


def test_documented_env_var_wins_over_prefixed_one(sparse_mkl_env, monkeypatch):
    monkeypatch.setenv("PYRADPLAN_USE_SPARSE_MKL", "true")
    monkeypatch.setenv("PYRADPLAN_SPARSE_MKL_ENABLED", "false")
    assert PyRadPlanSettings(_env_file=None).sparse_mkl.enabled is True


def test_keyword_construction_still_works(sparse_mkl_env):
    assert SparseMklSettings(_env_file=None, enabled=False).enabled is False
    assert PyRadPlanSettings(_env_file=None, sparse_mkl={"enabled": False}).sparse_mkl.enabled is (
        False
    )


@pytest.mark.parametrize("value", [False, True])
def test_settings_editor_round_trip(sparse_mkl_env, value):
    """The settings editors write the prefixed name; freshly built settings must read it."""
    import os

    from pyRadPlan.app._settings import apply_settings_values

    target = SparseMklSettings(_env_file=None)
    target.enabled = not value
    os.environ["PYRADPLAN_USE_SPARSE_MKL"] = str(not value)
    try:
        apply_settings_values(SparseMklSettings, target, {"enabled": value})
        assert target.enabled is value
        assert os.environ["PYRADPLAN_SPARSE_MKL_ENABLED"] == str(value)
        # the documented switch is cleared so it cannot override the editor's choice
        assert "PYRADPLAN_USE_SPARSE_MKL" not in os.environ
        assert SparseMklSettings(_env_file=None).enabled is value
        assert PyRadPlanSettings(_env_file=None).sparse_mkl.enabled is value
    finally:
        os.environ.pop("PYRADPLAN_SPARSE_MKL_ENABLED", None)
        os.environ.pop("PYRADPLAN_USE_SPARSE_MKL", None)


def test_off_switch_skips_loading(monkeypatch, matrix):
    calls = _counting_loader(monkeypatch)
    pyRadPlan.settings.sparse_mkl.enabled = False
    w = np.ones(matrix.shape[1])
    g = np.ones(matrix.shape[0])
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w), matrix @ w)
    np.testing.assert_array_equal(sparse_mkl.sparse_vecmat(g, matrix), g @ matrix)
    assert sparse_mkl.try_sparse_vecmat(g, matrix) is None
    assert calls == []


def test_missing_package_falls_back(monkeypatch, matrix):
    real_import = sparse_mkl.importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "sparse_dot_mkl":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(sparse_mkl.importlib, "import_module", fake_import)
    w = np.arange(matrix.shape[1], dtype=np.float64)
    g = np.arange(matrix.shape[0], dtype=np.float64)
    assert sparse_mkl.sparse_mkl_available() is False
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w), matrix @ w)
    np.testing.assert_array_equal(sparse_mkl.sparse_vecmat(g, matrix), g @ matrix)


def test_missing_runtime_falls_back(monkeypatch, matrix):
    def broken_import(name, *args, **kwargs):
        raise ImportError("Unable to load the MKL libraries through libmkl_rt")

    monkeypatch.setattr(sparse_mkl.importlib, "import_module", broken_import)
    monkeypatch.setattr(sparse_mkl.importlib.util, "find_spec", lambda name: object())
    w = np.ones(matrix.shape[1])
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w), matrix @ w)


def test_non_numpy_or_other_dtype_not_dispatched(monkeypatch, matrix):
    calls = _counting_loader(monkeypatch)
    w32 = np.ones(matrix.shape[1], dtype=np.float32)  # dtype differs from float64 matrix
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w32), matrix @ w32)
    dense = matrix.toarray()
    w = np.ones(matrix.shape[1])
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(dense, w), dense @ w)
    sub = np.ma.array(w)
    assert sparse_mkl._module_for(matrix, sub) is None
    assert calls == []


def test_product_failure_falls_back_and_disables(monkeypatch, matrix):
    class Failing:
        @staticmethod
        def dot_product_mkl(*args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(sparse_mkl, "sparse_mkl_available", lambda: True)
    monkeypatch.setattr(sparse_mkl, "_sdm", Failing)
    w = np.ones(matrix.shape[1])
    g = np.ones(matrix.shape[0])
    np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w), matrix @ w)
    assert sparse_mkl._runtime_failed is True
    np.testing.assert_array_equal(sparse_mkl.sparse_vecmat(g, matrix), g @ matrix)


def test_openmp_clash_skips_mkl(monkeypatch):
    from pyRadPlan.util import openmp

    monkeypatch.setattr(sparse_mkl, "loaded_mkl_runtimes", list)
    monkeypatch.setattr(openmp, "duplicate_runtimes_allowed", lambda: False)
    monkeypatch.setattr(openmp, "loaded_runtimes", lambda: {"libiomp5": {"/other/libiomp5.so"}})
    monkeypatch.setattr(openmp, "blocked_by_openmp", lambda package: None)
    assert sparse_mkl._openmp_clash() is not None
    assert sparse_mkl.sparse_mkl_available() is False


def test_preload_candidates_include_prefix():
    paths = sparse_mkl._candidate_mkl_paths()
    assert any(p.startswith(os.path.join(sys.prefix)) for p in paths)


@mkl_only
class TestWithMKL:
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("fmt", ["csc", "csr"])
    def test_products_match_scipy(self, matrix, dtype, fmt):
        m = matrix.asformat(fmt).astype(dtype)
        rng = np.random.default_rng(1)
        w = rng.random(m.shape[1]).astype(dtype)
        g = rng.random(m.shape[0]).astype(dtype)
        assert sparse_mkl.sparse_mkl_available()
        sparse_mkl._load().dot_product_mkl(m, w)  # raises if the MKL path is broken
        out = sparse_mkl.sparse_matvec(m, w)
        assert out.dtype == dtype and out.shape == (m.shape[0],)
        np.testing.assert_allclose(out, m @ w, rtol=1e-5 if dtype == np.float32 else 1e-12)
        back = sparse_mkl.sparse_vecmat(g, m)
        assert back.shape == (m.shape[1],)
        np.testing.assert_allclose(back, g @ m, rtol=1e-5 if dtype == np.float32 else 1e-12)
        g2 = rng.random((3, m.shape[0])).astype(dtype)
        back2 = sparse_mkl.try_sparse_vecmat(g2, m)
        assert back2.shape == (3, m.shape[1])
        np.testing.assert_allclose(back2, g2 @ m, rtol=1e-5 if dtype == np.float32 else 1e-12)

    def test_off_switch_uses_stock(self, monkeypatch, matrix):
        pyRadPlan.settings.sparse_mkl.enabled = False
        calls = []
        monkeypatch.setattr(sparse_mkl._load(), "dot_product_mkl", lambda *a, **k: calls.append(1))
        w = np.ones(matrix.shape[1])
        np.testing.assert_array_equal(sparse_mkl.sparse_matvec(matrix, w), matrix @ w)
        assert calls == []

    def test_dose_quantity_matches_scipy(self, matrix, monkeypatch):
        dij_dict = {
            "ct_grid": {
                "resolution": {"x": 1.5, "y": 1.5, "z": 1.5},
                "dimensions": (10, 10, 10),
                "num_of_voxels": 1000,
            },
            "dose_grid": {
                "resolution": {"x": 3.0, "y": 3.0, "z": 3.0},
                "dimensions": (5, 4, 3),
                "num_of_voxels": 60,
            },
            "num_of_beams": 1,
            "total_num_of_bixels": 9,
            "physical_dose": np.empty((1, 1, 1), dtype=object),
            "bixel_num": np.arange(9),
            "ray_num": np.arange(9),
            "beam_num": np.zeros((9,), dtype=np.int64),
        }
        dij_dict["physical_dose"].flat[0] = matrix
        monkeypatch.setattr(pyRadPlan.settings.xp, "prefer_gpu", False)
        monkeypatch.setattr(pyRadPlan.settings.xp, "preferred_cpu_array_backend", "numpy")
        dij = Dij.model_validate(dij_dict)
        fluence = np.linspace(0.1, 0.9, 9)

        used = []
        module = sparse_mkl._load()
        real = module.dot_product_mkl

        def spy(*args, **kwargs):
            used.append(1)
            return real(*args, **kwargs)

        module.dot_product_mkl = spy
        try:
            dose = Dose(dij)
            on = np.asarray(dose.compute(fluence).flat[0])
            grad_on = np.asarray(dose.compute_chain_derivative(np.ones(60), fluence).flat[0])
            assert len(used) >= 2
            pyRadPlan.settings.sparse_mkl.enabled = False
            dose = Dose(dij)
            off = np.asarray(dose.compute(fluence).flat[0])
            grad_off = np.asarray(dose.compute_chain_derivative(np.ones(60), fluence).flat[0])
        finally:
            module.dot_product_mkl = real
        np.testing.assert_allclose(on, off, rtol=1e-12)
        np.testing.assert_allclose(grad_on, grad_off, rtol=1e-12)
        np.testing.assert_allclose(off, matrix @ fluence, rtol=1e-12)


class _ThreadRecorder:
    """Fake sparse_dot_mkl that records the local thread settings it receives."""

    def __init__(self):
        self.local = []
        self.calls = 0

    def mkl_set_num_threads_local(self, n):
        self.local.append(n)
        return 0

    def dot_product_mkl(self, a, b):
        self.calls += 1
        return a @ b if sp.issparse(a) else b.__rmatmul__(a)


def _call_from_fake_scipy_optimize(fn, *args):
    namespace = {"__name__": "scipy.optimize._fake", "fn": fn, "args": args}
    return eval("fn(*args)", namespace)  # noqa: S307 - test helper


def test_scipy_optimize_caller_uses_single_mkl_thread(matrix, monkeypatch):
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    rec = _ThreadRecorder()
    w = np.ones(matrix.shape[1])
    out = _call_from_fake_scipy_optimize(sparse_mkl._dot, rec, matrix, w)
    np.testing.assert_array_equal(out, matrix @ w)
    assert rec.local == [1, 0]


def test_other_callers_keep_default_mkl_threads(matrix, monkeypatch):
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    rec = _ThreadRecorder()
    w = np.ones(matrix.shape[1])
    large = _with_nnz(matrix, sparse_mkl.SMALL_MATRIX_NNZ)
    sparse_mkl._dot(rec, large, w)
    assert rec.local == []
    assert rec.calls == 1


def test_user_thread_setting_is_kept(matrix, monkeypatch):
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    rec = _ThreadRecorder()
    _call_from_fake_scipy_optimize(sparse_mkl._dot, rec, matrix, np.ones(matrix.shape[1]))
    assert rec.local == []


def _with_nnz(matrix, nnz):
    """Return a copy of matrix whose stored-entry count is reported as nnz."""
    m = matrix.copy()

    class _Counted(type(m)):
        @property
        def nnz(self):
            return nnz

    m.__class__ = _Counted
    return m


def test_small_matrix_uses_single_mkl_thread(matrix, monkeypatch):
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    rec = _ThreadRecorder()
    small = _with_nnz(matrix, sparse_mkl.SMALL_MATRIX_NNZ - 1)
    w = np.ones(matrix.shape[1])
    sparse_mkl._dot(rec, small, w)
    assert rec.local == [1, 0]
    rec = _ThreadRecorder()
    g = np.ones(matrix.shape[0])
    sparse_mkl._dot(rec, g, small)  # back-projection: sparse operand second
    assert rec.local == [1, 0]


def test_large_matrix_keeps_default_mkl_threads(matrix, monkeypatch):
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    rec = _ThreadRecorder()
    large = _with_nnz(matrix, sparse_mkl.SMALL_MATRIX_NNZ)
    sparse_mkl._dot(rec, large, np.ones(matrix.shape[1]))
    assert rec.local == []


def test_small_matrix_keeps_user_thread_setting(matrix, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    rec = _ThreadRecorder()
    small = _with_nnz(matrix, 10)
    sparse_mkl._dot(rec, small, np.ones(matrix.shape[1]))
    assert rec.local == []
