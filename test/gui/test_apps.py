from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk
from PySide6.QtWidgets import QApplication

from pyRadPlan.gui import apps
from pyRadPlan.gui.apps import _voi_colors, analysis_viewer, gui, main


@pytest.fixture
def no_event_loop():
    """Keep analysis_viewer from blocking on the Qt event loop."""
    with patch.object(QApplication, "exec", lambda self: 0):
        yield


@pytest.fixture
def dose(test_data_photons):
    _, cst, result = test_data_photons
    shape = sitk.GetArrayFromImage(cst.vois[0].mask).shape
    return np.reshape(np.asarray(result["physicalDose"]).ravel()[: np.prod(shape)], shape)


def test_analysis_viewer_with_result_dict(qapp, no_event_loop, test_data_photons, dose):
    _, cst, _ = test_data_photons
    analysis_viewer(cst=cst, result={"physical_dose": dose})


def test_analysis_viewer_with_raw_array(qapp, no_event_loop, test_data_photons, dose):
    """A bare array is wrapped into a single-quantity result."""
    _, cst, _ = test_data_photons
    analysis_viewer(cst=cst, result=dose)


def test_analysis_viewer_with_sitk_image(qapp, no_event_loop, test_data_photons, dose):
    _, cst, _ = test_data_photons
    analysis_viewer(cst=cst, result={"physical_dose": sitk.GetImageFromArray(dose)})


def test_analysis_viewer_requires_cst(qapp, no_event_loop, dose):
    with pytest.raises(ValueError, match="structure set"):
        analysis_viewer(cst=None, result={"physical_dose": dose})


def test_analysis_viewer_requires_result(qapp, no_event_loop, test_data_photons):
    _, cst, _ = test_data_photons
    with pytest.raises(ValueError, match="result"):
        analysis_viewer(cst=cst, result=None)


def test_analysis_viewer_rejects_result_without_3d_quantity(
    qapp, no_event_loop, test_data_photons
):
    """Non-3D entries (e.g. the fluence vector 'w') are not analyzable."""
    _, cst, _ = test_data_photons
    with pytest.raises(ValueError, match="no 3D quantity"):
        analysis_viewer(cst=cst, result={"w": np.ones(10)})


def test_analysis_viewer_reads_workspace(qapp, no_event_loop, test_data_photons, dose):
    """With no arguments, cst and result come from the shared workspace."""
    from pyRadPlan.gui.workspace import WorkspaceManager

    _, cst, _ = test_data_photons
    workspace = WorkspaceManager.instance()
    try:
        workspace.set_many(cst=cst, result={"physical_dose": dose})
        analysis_viewer()
    finally:
        workspace.clear()


def test_voi_colors_use_voi_color(test_data_photons):
    """Every VOI gets its color, whether set explicitly or left at its type default."""
    _, cst, _ = test_data_photons
    first = cst.vois[0].model_copy(update={"color": (1, 2, 3)})
    cst = cst.model_copy(update={"vois": [first, *cst.vois[1:]]})

    colors = _voi_colors(cst)

    assert set(colors) == {voi.name for voi in cst.vois}
    assert colors[first.name] == (1, 2, 3)
    for voi in cst.vois:
        assert colors[voi.name] == tuple(voi.color)


def test_analysis_viewer_passes_voi_colors(qapp, no_event_loop, test_data_photons, dose):
    """The viewer hands the resolved VOI colors to the analysis window."""
    _, cst, _ = test_data_photons
    captured = {}

    def fake_show_analysis(**kwargs):
        captured.update(kwargs)
        return object()

    with patch("pyRadPlan.gui.windows._analysis_win.show_analysis", fake_show_analysis):
        analysis_viewer(cst=cst, result={"physical_dose": dose})

    assert captured["overlay"]["voi_colors"] == _voi_colors(cst)
    assert set(captured["overlay"]["voi_colors"]) == {voi.name for voi in cst.vois}


@pytest.fixture
def captured_main_window(monkeypatch):
    """Replace the main-window launcher and hand back the workspace it received."""
    import pyRadPlan.gui.windows._main_win as main_win
    from pyRadPlan.gui.workspace import WorkspaceManager

    launched = {}
    monkeypatch.setattr(
        main_win,
        "launch_main_window",
        lambda ws, splash=None: launched.update(ws=ws, splash=splash),
    )
    try:
        yield launched
    finally:
        WorkspaceManager.instance().clear()


def test_gui_resolves_bundled_phantom_name(captured_main_window):
    """`pyRadPlanGUI TG119` loads the bundled phantom instead of failing on the path."""
    gui("TG119")

    workspace = captured_main_window["ws"]
    assert workspace.has("ct", "cst")
    assert len(workspace.cst.vois) > 0


def test_gui_unknown_patient_names_phantoms(captured_main_window):
    with pytest.raises(FileNotFoundError, match="TG119"):
        gui("no_such_patient")
    assert "ws" not in captured_main_window


def test_gui_gives_a_windowed_process_standard_streams(captured_main_window, monkeypatch):
    """Without a console (pythonw, the desktop bundle) sys.stdout/sys.stderr are None."""
    import sys

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    gui()

    for stream in (sys.stdout, sys.stderr):
        assert stream is not None
        stream.write("discarded\n")
        stream.close()


def test_main_passes_patient_to_gui(monkeypatch):
    import signal

    received = []
    monkeypatch.setattr(apps, "gui", received.append)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    main(["TG119"])
    main([])
    assert received == ["TG119", None]


def test_main_lets_ctrl_c_stop_the_gui(monkeypatch):
    import signal

    installed = {}
    monkeypatch.setattr(apps, "gui", lambda patient: None)
    monkeypatch.setattr(signal, "signal", installed.__setitem__)
    main([])
    assert installed == {signal.SIGINT: signal.SIG_DFL}


def test_analysis_viewer_starts_on_rbe_weighted_dose(qapp, no_event_loop, test_data_photons, dose):
    _, cst, _ = test_data_photons
    captured = {}

    def fake_show_analysis(**kwargs):
        captured.update(kwargs)
        return object()

    with patch("pyRadPlan.gui.windows._analysis_win.show_analysis", fake_show_analysis):
        analysis_viewer(cst=cst, result={"physical_dose": dose, "rbe_x_dose": 1.1 * dose})

    assert captured["initial_quantity"] == "rbe_x_dose"


@pytest.mark.parametrize("resolution", [{"x": 2.0, "y": 3.0, "z": 4.0}, (2.0, 3.0, 4.0)])
def test_analysis_viewer_passes_resolution_for_numpy_input(
    qapp, no_event_loop, test_data_photons, dose, resolution
):
    from pyRadPlan.gui.windows import _analysis_win  # noqa: PLC0415 - circular at import time

    _, cst, _ = test_data_photons
    shown = []
    original = _analysis_win.show_analysis

    def capture(**kwargs):
        shown.append((kwargs, original(**kwargs)))
        return shown[-1][1]

    with patch.object(_analysis_win, "show_analysis", capture):
        analysis_viewer(cst=cst, result=dose, resolution=resolution)
    kwargs, window = shown[0]
    assert kwargs["ct_geometry"]["spacing"] == (2.0, 3.0, 4.0)
    # Viewer (z, x, y) order.
    assert window.widget.gamma_widget._resolution == (4.0, 2.0, 3.0)
    window.close()


def test_analysis_viewer_opens_on_precomputed_gamma(qapp, no_event_loop, test_data_photons, dose):
    from pyRadPlan.analysis import gamma_index  # noqa: PLC0415
    from pyRadPlan.gui.windows import _analysis_win  # noqa: PLC0415 - circular at import time

    _, cst, _ = test_data_photons
    reference, evaluated = sitk.GetImageFromArray(dose), sitk.GetImageFromArray(1.05 * dose)
    for image in (reference, evaluated):
        image.SetSpacing((3.0, 3.0, 3.0))
    doses = {"Reference": reference, "Evaluated": evaluated}
    gamma = gamma_index(dose, 1.05 * dose, (3.0, 3.0, 3.0))
    windows = []
    original = _analysis_win.show_analysis

    def capture(**kwargs):
        windows.append(original(**kwargs))
        return windows[-1]

    with patch.object(_analysis_win, "show_analysis", capture):
        analysis_viewer(cst=cst, result=doses, gamma=gamma)
    widget = windows[0].widget
    assert widget.tabs.currentWidget() is widget.gamma_widget
    assert widget.gamma_widget._result_keys == tuple(doses)
    assert widget.gamma_widget.result.pass_rate() == gamma.pass_rate()
    windows[0].close()

    with pytest.raises(ValueError, match="gamma_quantities"):
        analysis_viewer(cst=cst, result=doses, gamma=gamma, gamma_quantities=["dose"])


def test_analysis_viewer_rejects_invalid_resolution(qapp, no_event_loop, test_data_photons, dose):
    _, cst, _ = test_data_photons
    with pytest.raises(ValueError, match="resolution"):
        analysis_viewer(cst=cst, result=dose, resolution=(1.0, 0.0, 1.0))


def test_analysis_viewer_resamples_dose_grid_images(qapp, no_event_loop, test_data_photons, dose):
    """An image on a dose grid is brought onto the CT grid the structure masks are taken on."""
    _, cst, _ = test_data_photons
    reference = cst.ct_image.cube_hu
    on_ct = sitk.GetImageFromArray(dose.astype(np.float32))
    on_ct.CopyInformation(reference)
    coarse = sitk.Resample(
        on_ct,
        [max(1, n // 2) for n in reference.GetSize()],
        sitk.Transform(),
        sitk.sitkLinear,
        reference.GetOrigin(),
        [2 * s for s in reference.GetSpacing()],
        reference.GetDirection(),
        0.0,
    )
    captured = {}

    def fake_show_analysis(**kwargs):
        captured.update(kwargs)
        return object()

    with patch("pyRadPlan.gui.windows._analysis_win.show_analysis", fake_show_analysis):
        analysis_viewer(cst=cst, result={"physical_dose": coarse})

    quantity = captured["quantities"]["physical_dose"]
    mask_shape = sitk.GetArrayViewFromImage(reference).shape[-3:]
    assert quantity.shape == mask_shape
    assert np.asarray(captured["ct_geometry"]["spacing"]) == pytest.approx(reference.GetSpacing())
