import ctypes
import importlib.util
import platform
import numpy as np
import pytest
import pymatreader
import sys
import os
import SimpleITK as sitk

if sys.version_info < (3, 10):
    import importlib_resources as resources  # Backport for older versions
else:
    from importlib import resources  # Standard from Python 3.9+
from pyRadPlan.dose.engines._fredmc import read_sparse_dij_bin_v21

from pyRadPlan import settings

settings.xp.preferred_gpu_array_backend = "array_api_strict"
# Hermetic by default: tests that exercise the hub mock it and switch this off themselves.
settings.ai.modelhub_offline = True


collect_ignore_glob = [] if importlib.util.find_spec("PySide6") is not None else ["gui/**/*.py"]


@pytest.fixture(autouse=True)
def _no_downloadable_cases():
    """List no downloadable example cases, which depend on what the developer downloaded."""
    # Not the monkeypatch fixture: requested here, it would be undone after the fixtures of the
    # test modules instead of before them.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("pyRadPlan.datasets._registry._DATASETS", {})
        yield


def pytest_sessionfinish(session, exitstatus):
    session.config._pyradplan_exitstatus = int(exitstatus)


# PySide6/pyqtgraph objects destroyed during interpreter shutdown segfault on some Python
# versions (GC order is not deterministic), turning a green run into exit code 139. All
# reports (junit, coverage) are written by now, so skip the teardown, as pyqtgraph.exit()
# recommends.
#
# On Windows, os._exit still runs the DLLs' detach handlers (ExitProcess), in which PySide6
# faults with the QApplication alive; deleting the application first occasionally hangs instead.
# TerminateProcess runs neither.
#
# Runs first, as pytest's own hook collects the garbage, which faults in the same way.
@pytest.hookimpl(tryfirst=True)
def pytest_unconfigure(config):
    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    if qt_widgets is None or qt_widgets.QApplication.instance() is None:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    status = getattr(config, "_pyradplan_exitstatus", 0)
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), status)
    os._exit(status)


def _assert_resampled_like_sitk(actual, expected, source, target, indices, *, rtol, atol):
    """Compare flat resampling results at target voxels with a SimpleITK reference.

    Where a target voxel maps to a source index within 1e-9 voxel of an integer, the
    interpolation weight of a neighbor is 0 or a few ulp depending on rounding, and a
    weighted NaN neighbor propagates. SimpleITK's rounding there differs between
    architectures (e.g. FMA contraction on arm64), so the NaN footprint at those voxels
    is only compared on x86-64, where the backend resampler matches SimpleITK exactly.
    """
    actual, expected = np.asarray(actual), np.asarray(expected)
    if platform.machine().lower() in ("x86_64", "amd64"):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
        return
    nx, ny, _ = target.dimensions
    indices = np.asarray(indices)
    voxel = np.stack((indices % nx, indices // nx % ny, indices // (nx * ny)))
    points = (target.direction * target.resolution_vector) @ voxel + target.origin[:, None]
    source_matrix = source.direction * source.resolution_vector
    continuous = np.linalg.solve(source_matrix, points - source.origin[:, None])
    exact = np.any(np.abs(continuous - np.round(continuous)) < 1e-9, axis=0)
    np.testing.assert_array_equal(np.isnan(actual[~exact]), np.isnan(expected[~exact]))
    finite = np.isfinite(actual) & np.isfinite(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=rtol, atol=atol)


@pytest.fixture
def set_result_grid():
    """Switch the ``result_grid`` setting for the test, restoring it afterwards."""
    saved = settings.result_grid

    def switch(mode):
        settings.result_grid = mode

    yield switch
    settings.result_grid = saved


@pytest.fixture
def assert_resampled_like_sitk():
    """Compare backend and SimpleITK resampling, tolerating platform-dependent boundaries."""
    return _assert_resampled_like_sitk


@pytest.fixture
def tg119_raw():
    phantom_data_str = resources.files("pyRadPlan.data.phantoms").joinpath("TG119.mat")
    phantom_data = pymatreader.read_mat(phantom_data_str)
    return phantom_data["ct"], phantom_data["cst"]


@pytest.fixture
def test_data_photons_raw():
    path = "test/data/photons_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_engel_seq_raw():
    path = "test/data/engel_seq_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_xia_seq_raw():
    path = "test/data/xia_seq_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_siochi_seq_raw():
    path = "test/data/siochi_seq_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_protons_raw():
    path = "test/data/protons_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_helium_raw():
    path = "test/data/helium_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_carbon_raw():
    path = "test/data/carbon_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_oxygen_raw():
    path = "test/data/oxygen_testData.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_stf_one_beam_raw():
    path = "test/data/stf/stf_test_data_one_beam.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_stf_n_beams_raw():
    path = "test/data/stf/stf_test_data_n_beams.mat"
    tmp = pymatreader.read_mat(path)
    return tmp


@pytest.fixture
def test_data_fred_inp():
    path = "test/data/mc_fred/inp/"
    with open(path + "fred.inp", "r") as file:
        inp = file.read()
    with open(path + "plan/plan.inp", "r") as file:
        plan = file.read()
    with open(path + "plan/planDelivery.inp", "r") as file:
        planDelivery = file.read()
    with open(path + "regions/regions.inp", "r") as file:
        regions = file.read()
    with open(path + "regions/hLut.inp", "r") as file:
        hLut = file.read()
    with open(path + "regions/CTpatient.mhd", "r") as file:
        ct_patient = file.read()
    with open(path + "regions/CTpatient.raw", "rb") as file:
        ct_patient_raw = file.read()
    return {
        "inp": inp,
        "plan": plan,
        "planDelivery": planDelivery,
        "regions": regions,
        "hLut": hLut,
        "CTpatient.mhd": ct_patient,
        "CTpatient.raw": ct_patient_raw,
    }


@pytest.fixture
def test_data_fred_out():
    path = "test/data/mc_fred/out/"
    phantom_dose = sitk.GetArrayFromImage(sitk.ReadImage(path + "score/Phantom.Dose.mhd"))
    phantom_dij = read_sparse_dij_bin_v21(path + "scoreij/Phantom.Dose.bin")

    return phantom_dose, phantom_dij
