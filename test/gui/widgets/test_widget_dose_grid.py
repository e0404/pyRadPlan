"""The viewer and the analysis window with results stored on the dose grid."""

import numpy as np
import pytest
import SimpleITK as sitk

pytest.importorskip("PySide6")

from pyRadPlan import load_tg119
from pyRadPlan.analysis import DVH, DVHCollection, QICollection
from pyRadPlan.core import same_grid
from pyRadPlan.gui.widgets._result_widget import ViewingWidget
from pyRadPlan.gui.widgets.result._display_arrays import DisplayArrays, DisplayCache
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.result import PlanResult


@pytest.fixture(scope="module")
def case():
    """TG119 with a coarse (6 mm) dose grid result of two quantities, scenarios and beams."""
    ct, cst = load_tg119()
    grid = ct.grid.resample({"x": 6.0, "y": 6.0, "z": 6.0})
    x, y, z = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    centre = np.asarray(ct.cube_hu.GetOrigin()) + 0.5 * np.asarray(ct.cube_hu.GetSize()) * (
        np.asarray(ct.cube_hu.GetSpacing())
    )
    r2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2
    values = np.transpose(60.0 * np.exp(-r2 / (2 * 40.0**2)), (2, 1, 0)).astype(np.float32)

    def image(scale=1.0):
        img = sitk.GetImageFromArray(values * scale)
        img.SetSpacing(tuple(grid.resolution_vector))
        img.SetOrigin(tuple(grid.origin))
        return img

    dose = image()
    result = PlanResult.model_validate(
        {
            "physical_dose": dose,
            "rbe_x_dose": image(1.1),
            "physical_dose_scenario": [image(1.0), image(1.1), image(0.9)],
            "physical_dose_beam": [image(0.4), image(0.6)],
        }
    )
    result.ct_grid = ct.grid
    return ct, cst, grid, dose, result


@pytest.fixture
def viewer(qapp, case):
    ct, cst, _, _, result = case
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst, result=result)
    widget = ViewingWidget(ws)
    yield widget
    widget.close()


def _expected(image, ct, interpolator):
    """The stored image on the CT grid in the viewer's (z, x, y) order."""
    on_ct = sitk.Resample(image, ct.cube_hu, sitk.Transform(), interpolator, 0.0)
    return np.transpose(sitk.GetArrayFromImage(on_ct), (0, 2, 1))


# ----------------------------------------------------------------------------------------------
# Converting only what is shown
# ----------------------------------------------------------------------------------------------


def test_only_the_shown_component_is_converted(viewer, case):
    arrays = viewer.quantity_widget._quantities
    assert isinstance(arrays, DisplayArrays)
    assert len(arrays) == 2 + 3 + 2  # whole volumes, scenarios, beams
    # the default quantity, RBE-weighted dose, is on screen; nothing else was converted
    assert viewer.quantity_widget._active_quantity_name == "rbe_x_dose"
    assert [key for key in arrays if arrays.is_loaded(key)] == ["rbe_x_dose"]
    assert viewer._display_cache.conversions == 1


def test_selecting_a_component_converts_it_alone(viewer):
    arrays = viewer.quantity_widget._quantities
    assert viewer.vis_widget.quantity_selector.set_current_key("physical_dose_scenario 1")
    assert viewer.quantity_widget._active_quantity_name == "physical_dose_scenario 1"
    assert {key for key in arrays if arrays.is_loaded(key)} == {
        "rbe_x_dose",
        "physical_dose_scenario 1",
    }
    # back to the first one: nothing converted again
    assert viewer.vis_widget.quantity_selector.set_current_key("rbe_x_dose")
    assert viewer._display_cache.conversions == 2


def test_a_workspace_change_keeps_the_converted_arrays(viewer, case):
    _, _, _, _, result = case
    shown = viewer.quantity_widget._quantities["rbe_x_dose"]
    viewer.workspace.refresh()  # everything is announced as changed, the images are the same
    assert viewer.quantity_widget._quantities["rbe_x_dose"] is shown
    assert viewer._display_cache.conversions == 1
    # a snapshot shares the images of its result, so it adds nothing to convert
    viewer.workspace.add_result("saved", result.model_copy())
    assert viewer.quantity_widget._quantities["saved/rbe_x_dose"] is shown
    assert viewer._display_cache.conversions == 1


def test_quantity_arrays_stay_float32(viewer, case):
    ct, *_ = case
    arrays = viewer.quantity_widget._quantities
    assert arrays["rbe_x_dose"].dtype == np.float32
    # the CT is not converted to float64 either
    assert viewer.quantity_widget._ct.dtype == sitk.GetArrayFromImage(ct.cube_hu).dtype


def test_plain_arrays_of_the_quantity_widget_are_not_copied_to_float64(qapp):
    from pyRadPlan.gui.widgets.result.quantity_widget import QuantityWidget

    widget = QuantityWidget()
    array = np.zeros((4, 4, 4), dtype=np.float32)
    ints = np.ones((4, 4, 4), dtype=np.int16)
    processed = widget._process_dict_quantity({"a": array, "b": [array], "c": ints})
    assert processed["a"] is array and processed["b 0"] is array
    assert processed["c"].dtype == np.float64
    ct = np.zeros((4, 4, 4), dtype=np.float32)
    widget.set_data(ct, array)
    assert widget._ct is ct and widget._quantities["Physical quantity"] is array


def test_the_ct_grid_values_are_those_of_the_result(viewer, case):
    ct, _, _, dose, result = case
    shown = viewer.quantity_widget._quantities["physical_dose"]
    expected = result.ct_quantity("physical_dose").values
    np.testing.assert_allclose(
        shown, np.transpose(sitk.GetArrayFromImage(expected), (0, 2, 1)), rtol=1e-6
    )
    np.testing.assert_allclose(shown, _expected(dose, ct, sitk.sitkLinear), rtol=1e-5, atol=1e-5)


def test_the_cursor_reads_unconverted_quantities_without_converting_them(viewer):
    qw = viewer.quantity_widget
    arrays = qw._quantities
    index = tuple(int(n) // 2 for n in arrays.shape)
    before = viewer._display_cache.conversions
    assert not arrays.is_loaded("physical_dose")

    text = qw._format_cursor_info(index)

    assert viewer._display_cache.conversions == before
    assert not arrays.is_loaded("physical_dose")
    # the whole volumes are listed, beams and scenarios are not, as before
    readings = [line for line in text.splitlines() if line.endswith(" Gy") or "(RBE)" in line]
    assert len(readings) == 2
    assert "beam" not in text and "scenario" not in text
    for key, line in zip(("physical_dose", "rbe_x_dose"), readings):
        shown = float(line.split(":")[1].split()[0])
        # converting the component afterwards gives the value the cursor showed
        assert shown == pytest.approx(float(arrays[key][index]), rel=1e-3)


# ----------------------------------------------------------------------------------------------
# The "Dose grid" switch
# ----------------------------------------------------------------------------------------------


def test_the_switch_is_available_for_a_dose_grid_result(viewer):
    box = viewer.vis_widget.dose_grid_checkbox
    assert box.isEnabled() and not box.isChecked()
    assert "dose grid" in box.toolTip().lower()


def test_the_switch_shows_blocks_of_dose_grid_voxels(viewer, case):
    ct, _, _, dose, _ = case
    qw = viewer.quantity_widget
    viewer.vis_widget.quantity_selector.set_current_key("physical_dose")
    linear = qw._quantities["physical_dose"]

    viewer.vis_widget.dose_grid_checkbox.setChecked(True)

    blocks = qw._quantities["physical_dose"]
    assert qw._active_quantity_name == "physical_dose"
    # the stored values themselves, not a copy resampled onto the CT grid
    np.testing.assert_array_equal(blocks, np.transpose(sitk.GetArrayFromImage(dose), (0, 2, 1)))
    assert linear.shape == qw._ct.shape

    viewer.vis_widget.dose_grid_checkbox.setChecked(False)
    assert qw._quantities["physical_dose"] is linear


@pytest.mark.parametrize("plane", ["Axial", "Sagittal", "Coronal"])
def test_the_switch_places_the_stored_slice_exactly(viewer, case, plane):
    ct, _, _, dose, _ = case
    qw = viewer.quantity_widget
    viewer.vis_widget.quantity_selector.set_current_key("physical_dose")
    linear_item = qw._quantity_item
    assert linear_item.transform().isIdentity()
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    qw.set_plane(plane)
    axis = qw._PLANE_MAP[plane]
    index = qw.slice_slider.maximum() // 2
    qw.slice_slider.setValue(index)

    # the slice of the stored image that holds the center of the CT slice
    to_xyz = [2, 0, 1]  # viewer axis (z, x, y) -> image axis
    voxel = [0, 0, 0]
    voxel[to_xyz[axis]] = index
    point = np.asarray(ct.cube_hu.TransformIndexToPhysicalPoint(voxel))
    own = (point - dose.GetOrigin())[to_xyz[axis]] / dose.GetSpacing()[to_xyz[axis]]
    stored = np.transpose(sitk.GetArrayFromImage(dose), (0, 2, 1))
    expected = np.take(stored, int(np.floor(own + 0.5)), axis=axis).astype(float)
    expected[expected == 0] = np.nan
    np.testing.assert_allclose(np.asarray(qw._quantity_item.image), expected, equal_nan=True)

    # its corners lie where the edges of the outermost voxels do, in CT voxels
    h, v = (to_xyz[a] for a in qw._plane_axes())
    rect = qw._quantity_item.mapRectToParent(qw._quantity_item.boundingRect())
    for image_axis, low, high in ((h, rect.left(), rect.right()), (v, rect.top(), rect.bottom())):
        first = dose.GetOrigin()[image_axis] - 0.5 * dose.GetSpacing()[image_axis]
        extent = dose.GetSize()[image_axis] * dose.GetSpacing()[image_axis]
        start = (first - ct.cube_hu.GetOrigin()[image_axis]) / ct.cube_hu.GetSpacing()[image_axis]
        assert low == pytest.approx(start + 0.5)
        assert high == pytest.approx(start + 0.5 + extent / ct.cube_hu.GetSpacing()[image_axis])

    viewer.vis_widget.dose_grid_checkbox.setChecked(False)
    assert qw._quantity_item.transform().isIdentity()


def test_the_isolines_follow_the_placed_slice(viewer):
    qw = viewer.quantity_widget
    qw.on_isolines_toggled(True)
    interpolated = [item.path().boundingRect() for item in qw._iso_items]
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    placed = [item.path().boundingRect() for item in qw._iso_items]
    assert placed and len(placed) == len(interpolated)
    for a, b in zip(placed, interpolated):  # the same places, to within a CT voxel
        assert a.center().x() == pytest.approx(b.center().x(), abs=1.0)
        assert a.center().y() == pytest.approx(b.center().y(), abs=1.0)
        assert a.width() == pytest.approx(b.width(), abs=2.0)


def test_slices_beyond_the_dose_grid_show_nothing(qapp, case):
    ct, cst, _, dose, _ = case
    size = dose.GetSize()
    cropped = PlanResult.model_validate({"physical_dose": dose[:, :, 3 : size[2] - 3]})
    cropped.ct_grid = ct.grid
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst, result=cropped)
    viewer = ViewingWidget(ws)
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    qw = viewer.quantity_widget
    qw.set_plane(next(plane for plane, axis in qw._PLANE_MAP.items() if axis == 0))
    qw.slice_slider.setValue(0)
    assert np.isnan(qw._quantity_item.image).all()
    assert qw._quantities.value_at("physical_dose", (0, 80, 80)) == 0.0
    viewer.close()


def test_a_rotated_dose_is_resampled_for_the_blocks(case):
    ct, _, _, dose, _ = case
    rotated = sitk.Image(dose)
    c, s = np.cos(0.1), np.sin(0.1)
    rotated.SetDirection((c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0))
    arrays = DisplayArrays({"dose": rotated}, ct.cube_hu, nearest=True)
    assert arrays.placement("dose") is None
    assert arrays["dose"].shape == arrays.shape


def test_the_cursor_reads_the_ct_voxel_with_the_switch(viewer, case):
    ct, _, _, dose, _ = case
    qw = viewer.quantity_widget
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    blocks = _expected(dose, ct, sitk.sitkNearestNeighbor)
    voxel = (60, 70, 80)
    assert f"{float(blocks[voxel]):.4g}" in qw._format_cursor_info(voxel)


def test_the_cursor_follows_the_switch_without_converting(viewer, case):
    ct, _, _, dose, _ = case
    qw = viewer.quantity_widget
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    blocks = _expected(dose, ct, sitk.sitkNearestNeighbor)
    arrays = qw._quantities
    assert arrays.nearest and not arrays.is_loaded("physical_dose")
    for index in ((60, 70, 80), (10, 90, 40), (30, 30, 30)):
        assert arrays.value_at("physical_dose", index) == pytest.approx(
            float(blocks[index]), rel=1e-6
        )
    assert not arrays.is_loaded("physical_dose")


def test_the_choice_survives_a_workspace_change(viewer, case):
    _, cst, _, _, _ = case
    viewer.vis_widget.dose_grid_checkbox.setChecked(True)
    viewer.workspace.add_result("again", case[4].model_copy())
    assert viewer.quantity_widget._quantities.nearest
    assert viewer.vis_widget.dose_grid_checkbox.isChecked()


def test_the_switch_is_disabled_for_a_result_on_the_ct_grid(qapp, case):
    ct, cst, _, _, result = case
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst, result=result.to_grid())
    viewer = ViewingWidget(ws)
    box = viewer.vis_widget.dose_grid_checkbox
    assert not box.isEnabled()
    assert "CT grid" in box.toolTip()

    # nothing to show: switching does not change the arrays, nor convert anything again
    arrays = viewer.quantity_widget._quantities
    shown = arrays["rbe_x_dose"]
    conversions = viewer._display_cache.conversions
    box.setChecked(True)
    assert viewer.quantity_widget._quantities["rbe_x_dose"] is shown
    assert viewer._display_cache.conversions == conversions
    viewer.close()


def test_the_switch_follows_the_displayed_result(qapp, case):
    ct, cst, _, _, result = case
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst, result=result)
    ws.add_result("imported", result.to_grid())
    viewer = ViewingWidget(ws)
    box = viewer.vis_widget.dose_grid_checkbox
    selector = viewer.vis_widget.quantity_selector
    assert box.isEnabled()

    assert selector.set_current_key("imported/physical_dose")
    assert not box.isEnabled()
    assert selector.set_current_key("physical_dose")
    assert box.isEnabled()
    viewer.close()


def test_no_result_no_switch(qapp, case):
    ct, cst, *_ = case
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst)
    viewer = ViewingWidget(ws)
    assert not viewer.vis_widget.dose_grid_checkbox.isEnabled()
    viewer.close()


# ----------------------------------------------------------------------------------------------
# The cache
# ----------------------------------------------------------------------------------------------


def test_the_display_cache_drops_the_least_recently_read_beyond_its_limit(case):
    ct, _, _, dose, _ = case
    images = [dose * float(i) for i in range(1, 4)]
    nbytes = int(np.prod(ct.cube_hu.GetSize())) * 4
    cache = DisplayCache(limit_bytes=2 * nbytes + 1)

    first = cache.array(images[0], ct.cube_hu)
    cache.array(images[1], ct.cube_hu)
    assert cache.array(images[0], ct.cube_hu) is first  # read again: now the newest
    cache.array(images[2], ct.cube_hu)

    assert cache.is_loaded(images[0], ct.cube_hu)
    assert not cache.is_loaded(images[1], ct.cube_hu)
    assert cache.is_loaded(images[2], ct.cube_hu)
    # the array read last is kept even if it alone exceeds the limit
    tiny = DisplayCache(limit_bytes=1)
    array = tiny.array(images[0], ct.cube_hu)
    assert tiny.array(images[0], ct.cube_hu) is array

    cache.retain([images[2]], ct.cube_hu)
    assert len(cache) == 1 and cache.is_loaded(images[2], ct.cube_hu)
    cache.retain([images[2]], dose)  # another reference grid: nothing stays valid
    assert len(cache) == 0


def test_images_on_the_reference_grid_are_converted_once_for_both_displays(case):
    ct, *_ = case
    cache = DisplayCache()
    image = sitk.Cast(ct.cube_hu, sitk.sitkFloat32)
    assert same_grid(image, ct.cube_hu)
    linear = cache.array(image, ct.cube_hu, nearest=False)
    assert cache.array(image, ct.cube_hu, nearest=True) is linear
    assert cache.conversions == 1


# ----------------------------------------------------------------------------------------------
# The analysis window
# ----------------------------------------------------------------------------------------------


@pytest.fixture
def analysis(viewer):
    viewer._on_show_analysis()
    window = viewer._analysis_window
    yield window.widget
    window.close()


def _metrics(collection):
    return {
        name: {key: qi.value for key, qi in collection[name].items()}
        for name in collection.structures
    }


def test_opening_the_analysis_converts_only_what_is_shown(viewer):
    before = viewer._display_cache.conversions
    viewer._on_show_analysis()
    try:
        assert viewer._display_cache.conversions == before
        assert viewer.quantity_widget._quantities.is_loaded("rbe_x_dose")
    finally:
        viewer._analysis_window.close()


def test_the_analysis_defaults_to_the_ct_grid(analysis, case):
    ct, cst, _, _, result = case
    assert analysis.dose_grid_checkbox.isVisibleTo(analysis)
    assert not analysis.dose_grid_checkbox.isChecked()
    assert analysis.analysis_grid("physical_dose") == "ct"

    on_ct = result.ct_quantity("physical_dose").values
    for voi in cst.vois:
        expected = DVH.compute(quantity=on_ct, mask=voi.mask, name=voi.name)
        dvh = analysis._dvh_for("physical_dose", voi.name)
        np.testing.assert_allclose(dvh.cum_volume, expected.cum_volume, rtol=1e-6)
    assert not analysis._dose_dvh_cache
    assert analysis._dose_grid_data == {}
    assert analysis.grid_label.isHidden()


def test_the_dose_grid_option_analyses_the_stored_dose_with_the_full_structures(analysis, case):
    ct, cst, grid, dose, _ = case

    analysis.dose_grid_checkbox.setChecked(True)

    assert analysis.analysis_grid("physical_dose") == "dose"
    expected = DVHCollection.from_structure_set(cst, dose, grid="dose")
    for dvh in expected.dvhs:
        shown = analysis._dvh_for("physical_dose", dvh.name)
        np.testing.assert_array_equal(shown.cum_volume, dvh.cum_volume)
        np.testing.assert_array_equal(shown.bins, dvh.bins)
    # the structures are the full ones, not those cut by the overlap priorities of the dose grid
    full = cst.on_grid(grid, apply_overlap=False)
    cut = cst.on_grid(grid, apply_overlap=True)
    body = next(i for i, voi in enumerate(cst.vois) if voi.name == "BODY")
    assert sitk.GetArrayFromImage(cut.vois[body].mask).sum() < (
        sitk.GetArrayFromImage(full.vois[body].mask).sum()
    )
    masks = analysis._grid_arrays("physical_dose").masks
    np.testing.assert_array_equal(
        masks["BODY"], sitk.GetArrayFromImage(full.vois[body].mask).astype(bool)
    )


def test_the_dose_grid_option_computes_the_quality_indicators_there(analysis, case):
    _, cst, _, _, result = case
    analysis.dose_grid_checkbox.setChecked(True)

    ref_vols, ref_doses = analysis._qi_params()
    expected = QICollection.from_structure_set(
        cst, result.rbe_x_dose, ref_vols=ref_vols, ref_doses=ref_doses, grid="dose"
    )

    shown = analysis._qi_collection
    assert _metrics(shown) == _metrics(expected)
    # and not the CT grid's
    analysis.dose_grid_checkbox.setChecked(False)
    on_ct = analysis._qi_collection
    assert _metrics(on_ct) != _metrics(shown)
    analysis.dose_grid_checkbox.setChecked(True)
    assert analysis._qi_collection is shown  # cached per grid


def test_the_plot_follows_the_grid(analysis, case):
    _, cst, _, dose, _ = case
    analysis.dose_grid_checkbox.setChecked(True)
    on_dose = [curve.y.copy() for curve, _ in analysis.dvh_widget.curve_items]
    analysis.dose_grid_checkbox.setChecked(False)
    on_ct = [curve.y.copy() for curve, _ in analysis.dvh_widget.curve_items]
    assert len(on_dose) == len(on_ct) == len(cst.vois)
    assert any(not np.array_equal(a, b) for a, b in zip(on_dose, on_ct))


def test_both_grids_are_cached(analysis, case, monkeypatch):
    _, cst, *_ = case
    calls = []
    original = DVH.compute

    def counting(*args, **kwargs):
        calls.append(kwargs.get("name"))
        return original(*args, **kwargs)

    monkeypatch.setattr(DVH, "compute", staticmethod(counting))
    for checked in (True, False, True, False):
        analysis.dose_grid_checkbox.setChecked(checked)
    # the CT-grid curves were computed when the window opened: the dose-grid ones once
    assert sorted(calls) == sorted(voi.name for voi in cst.vois)


def test_a_quantity_on_the_ct_grid_stays_there(qapp, case):
    ct, cst, _, _, result = case
    ws = WorkspaceManager()
    ws.set_many(ct=ct, cst=cst, result=result)
    ws.add_result("imported", result.to_grid())
    viewer = ViewingWidget(ws)
    viewer._on_show_analysis()
    analysis = viewer._analysis_window.widget
    try:
        analysis.dose_grid_checkbox.setChecked(True)
        assert analysis.analysis_grid("physical_dose") == "dose"
        assert analysis.analysis_grid("imported/physical_dose") == "ct"
        # compared with a quantity on the CT grid: each stays on its own grid
        analysis.secondary_selector.set_current_key("imported/physical_dose")
        analysis._replot()
        text = analysis.grid_label.text()
        assert analysis.grid_label.isVisibleTo(analysis)
        assert "Primary: dose grid (6 x 6 x 6 mm)" in text
        assert "Compare: CT grid (the quantity is stored there)" in text
        expected = DVH.compute(
            quantity=sitk.GetArrayFromImage(result.to_grid().physical_dose.values),
            mask=cst.vois[0].mask,
            name=cst.vois[0].name,
        )
        np.testing.assert_array_equal(
            analysis._dvh_for("imported/physical_dose", cst.vois[0].name).cum_volume,
            expected.cum_volume,
        )
    finally:
        viewer._analysis_window.close()
        viewer.close()


def test_the_window_keeps_the_results_it_was_opened_with(viewer, case):
    ct, cst, _, dose, result = case
    viewer._on_show_analysis()
    analysis = viewer._analysis_window.widget
    try:
        viewer.workspace.clear(["result"])
        analysis.dose_grid_checkbox.setChecked(True)
        assert analysis.analysis_grid("physical_dose") == "dose"
        assert analysis._dvh_for("physical_dose", "BODY") is not None
    finally:
        viewer._analysis_window.close()


def test_without_a_provider_the_option_is_hidden(qapp):
    from pyRadPlan.gui.windows._analysis_win import show_analysis

    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    window = show_analysis(quantities={"Dose": np.ones((4, 4, 4))}, masks={"Target": mask})
    try:
        assert window.widget.dose_grid_checkbox.isHidden()
        assert window.widget.analysis_grid("Dose") == "ct"
    finally:
        window.close()
