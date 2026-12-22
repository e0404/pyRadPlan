"""The grid of exported and imported doses, and the dose grid a plan takes from an import."""

import io
import logging
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from pyRadPlan import load_tg119, save_data
from pyRadPlan.app import Session
from pyRadPlan.app._export import export_options, selection_defaults
from pyRadPlan.app._io import ADOPT_DOSE_GRID_HINT, OWN_GRID_HINT
from pyRadPlan.app._plan import DEFAULT_PLAN
from pyRadPlan.app._stages import ADOPT_DOSE_GRID_KEY
from pyRadPlan.core import Grid, grid_of_image
from pyRadPlan.plan import is_full_grid, plan_dose_grid

# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline(tg119_pipeline):
    client, _, _ = tg119_pipeline
    return client, client.manager.get(client.session)


def _kind(session, kind):
    return next(k for k in export_options(session)["kinds"] if k["kind"] == kind)


def _export(session, tmp_path, kind, name="out", **options):
    selection = selection_defaults(_kind(session, kind))
    selection["options"].update(options)
    target = tmp_path / name
    session.execute(session.prepare("export_path", selection=selection, path=target))
    return target


def _copy_with_result(source, result):
    session = Session(auto_plan=False)
    ws = source.workspace
    session.workspace.set_many(ct=ws.ct, cst=ws.cst, pln=ws.pln, stf=ws.stf, result=result)
    return session


def _spacing(path):
    return [float(v) for v in pydicom.dcmread(path, stop_before_pixels=True).PixelSpacing]


def test_the_dose_grid_option_is_offered_and_on_by_default(pipeline):
    _, session = pipeline
    for kind in ("dicom", "binary"):
        spec = _kind(session, kind)
        (option,) = [o for o in spec["options"] if o["id"] == "dose_grid"]
        assert option["type"] == "bool" and option["value"] is True
        assert option["label"] == "Export doses on the dose grid"
        assert "CT grid" in option["tooltip"]
        assert selection_defaults(spec)["options"]["dose_grid"] is True
    assert _kind(session, "workspace")["options"][0]["id"] != "dose_grid"


def test_dicom_doses_are_on_the_dose_grid_by_default(pipeline, tmp_path):
    _, session = pipeline
    result = session.workspace.result
    assert not result.is_on_ct_grid
    folder = _export(session, tmp_path, "dicom")
    resolution = [result.grid.resolution[axis] for axis in "yx"]
    assert _spacing(folder / "RTDOSE_physical_dose.dcm") == pytest.approx(resolution)


def test_dicom_doses_can_be_written_on_the_ct_grid(pipeline, tmp_path):
    _, session = pipeline
    folder = _export(session, tmp_path, "dicom", dose_grid=False)
    ct_spacing = session.workspace.ct.cube_hu.GetSpacing()
    assert _spacing(folder / "RTDOSE_physical_dose.dcm") == pytest.approx(list(ct_spacing[1::-1]))


def test_binary_doses_follow_the_option(pipeline, tmp_path):
    _, session = pipeline
    ct = session.workspace.ct.cube_hu
    result = session.workspace.result
    stored = result["physical_dose"].values

    folder = _export(session, tmp_path, "binary", name="dose_grid", format="nrrd")
    dose = sitk.ReadImage(str(folder / "doses" / "physical_dose.nrrd"))
    assert dose.GetSize() == stored.GetSize()
    np.testing.assert_allclose(dose.GetSpacing(), stored.GetSpacing())
    np.testing.assert_allclose(sitk.GetArrayFromImage(dose), sitk.GetArrayFromImage(stored))

    folder = _export(session, tmp_path, "binary", name="ct_grid", format="nrrd", dose_grid=False)
    dose = sitk.ReadImage(str(folder / "doses" / "physical_dose.nrrd"))
    expected = result.ct_quantity("physical_dose").values
    assert dose.GetSize() == ct.GetSize()
    np.testing.assert_allclose(dose.GetSpacing(), ct.GetSpacing())
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(dose), sitk.GetArrayFromImage(expected), atol=1e-6
    )


def test_a_result_on_the_ct_grid_is_exported_there_either_way(pipeline, tmp_path):
    _, source = pipeline
    ct_grid = grid_of_image(source.workspace.ct.cube_hu)
    session = _copy_with_result(source, source.workspace.result.to_grid(ct_grid))
    for option in (True, False):
        folder = _export(session, tmp_path, "binary", name=f"b{option}", dose_grid=option)
        dose = sitk.ReadImage(str(folder / "doses" / "physical_dose.nii.gz"))
        assert dose.GetSize() == source.workspace.ct.cube_hu.GetSize()


def test_a_result_with_both_grids_picks_the_matching_copy(pipeline, tmp_path):
    _, source = pipeline
    result = source.workspace.result
    copy = result.ct_quantity("physical_dose")
    both = result.model_copy(update={"ct_quantities": {"physical_dose": copy}})
    assert both.grid_mode == "both"
    session = _copy_with_result(source, both)
    stored = _export(session, tmp_path, "binary", name="stored")
    on_ct = _export(session, tmp_path, "binary", name="ct", dose_grid=False)
    assert sitk.ReadImage(str(stored / "doses" / "physical_dose.nii.gz")).GetSize() == (
        result["physical_dose"].values.GetSize()
    )
    assert sitk.ReadImage(str(on_ct / "doses" / "physical_dose.nii.gz")).GetSize() == (
        copy.values.GetSize()
    )


def _save(client, params):
    response = client.ok("export.save", params)
    result = response["result"]
    return result, bytes(response["buffers"][result["data"]["$array"]])


@pytest.mark.parametrize("fmt", ["nifti", "nrrd", "meta", "npz"])
def test_save_result_follows_dose_grid(pipeline, tmp_path, fmt):
    client, session = pipeline
    stored = session.workspace.result["physical_dose"].values
    ct = session.workspace.ct.cube_hu

    saved, data = _save(client, {"object": "result", "format": fmt})
    path = tmp_path / f"stored_{saved['filename']}"
    path.write_bytes(data)
    on_stored = _read_dose(path, fmt)
    assert on_stored.GetSize() == stored.GetSize()

    saved, data = _save(client, {"object": "result", "format": fmt, "dose_grid": False})
    path = tmp_path / f"ct_{saved['filename']}"
    path.write_bytes(data)
    assert _read_dose(path, fmt).GetSize() == ct.GetSize()


def _read_dose(path, fmt):
    if fmt == "npz":
        from pyRadPlan.io.npz import NpzImporter

        return NpzImporter(path).load_dose()
    return sitk.ReadImage(str(path))


def test_save_result_dicom_follows_dose_grid(pipeline, tmp_path):
    client, session = pipeline
    result = session.workspace.result

    def spacing(params):
        _, data = _save(client, {"object": "result", "format": "dcm", **params})
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            (member,) = [n for n in archive.namelist() if n.endswith("RTDOSE_physical_dose.dcm")]
            dataset = pydicom.dcmread(archive.open(member), stop_before_pixels=True)
        return [float(v) for v in dataset.PixelSpacing]

    assert spacing({}) == pytest.approx([result.grid.resolution[a] for a in "yx"])
    assert spacing({"dose_grid": False}) == pytest.approx(
        list(session.workspace.ct.cube_hu.GetSpacing()[1::-1])
    )


def test_save_result_matrad_cubes_are_always_on_the_ct_grid(pipeline, tmp_path):
    from pyRadPlan.io.matlab import _matfile

    client, session = pipeline
    shape = tuple(session.workspace.ct.cube_hu.GetSize())
    for params in ({}, {"dose_grid": False}):
        saved, data = _save(client, {"object": "result", "format": "mat", **params})
        path = tmp_path / saved["filename"]
        path.write_bytes(data)
        assert _matfile.load(path)["resultGUI"]["physicalDose"].shape == shape


# --------------------------------------------------------------------------
# Import: DICOM
# --------------------------------------------------------------------------


def _files(folder):
    return [(f"patient/{p.name}", p.read_bytes()) for p in sorted(Path(folder).iterdir())]


def _write_dicom(folder, dose):
    ct, cst = load_tg119()
    save_data(file_name=folder, format="dcm", ct=ct, cst=cst, dose=dose)
    return _files(folder)


def _like_ct(values):
    ct, _ = load_tg119()
    dose = sitk.GetImageFromArray(values)
    dose.CopyInformation(ct.cube_hu)
    return dose


@pytest.fixture(scope="module")
def ct_geometry():
    return load_tg119()[0].cube_hu


@pytest.fixture(scope="module")
def cropped_files(tmp_path_factory, ct_geometry):
    """A TG119 export whose RTDOSE is a box of the CT grid."""
    values = np.zeros(sitk.GetArrayViewFromImage(ct_geometry).shape, np.float32)
    values[60:70, 70:90, 70:90] = 2.0
    return _write_dicom(tmp_path_factory.mktemp("cropped"), _like_ct(values))


@pytest.fixture(scope="module")
def covering_files(tmp_path_factory, ct_geometry):
    """A TG119 export whose RTDOSE is coarser than the CT and covers all of it."""
    dose = sitk.Image([(n + 1) // 2 for n in ct_geometry.GetSize()], sitk.sitkFloat32) + 1.0
    dose.SetSpacing(tuple(2 * s for s in ct_geometry.GetSpacing()))
    dose.SetOrigin(ct_geometry.GetOrigin())
    return _write_dicom(tmp_path_factory.mktemp("covering"), dose)


@pytest.fixture(scope="module")
def oblique_files(tmp_path_factory, ct_geometry):
    """A TG119 export whose RTDOSE has axes rotated by 10 degrees against the CT."""
    angle = np.deg2rad(10.0)
    cos, sin = np.cos(angle), np.sin(angle)
    dose = sitk.Image([30, 30, 20], sitk.sitkFloat32) + 1.0
    dose.SetSpacing((4.0, 4.0, 4.0))
    dose.SetDirection((cos, sin, 0.0, -sin, cos, 0.0, 0.0, 0.0, 1.0))
    dose.SetOrigin((-60.0, -40.0, -40.0))
    return _write_dicom(tmp_path_factory.mktemp("oblique"), dose)


def _import_dicom(client, files, **selection):
    params = {"files": [{"name": n, "data": {"$array": i}} for i, (n, _) in enumerate(files)]}
    catalog = client.ok("data.scan_dicom", params, buffers=[d for _, d in files])["result"]
    return client.ok(
        "data.import_dicom",
        {
            "series_uid": catalog["series"][0]["series_uid"],
            "struct_file": "RTSTRUCT.dcm",
            "load_dose": True,
            "dose_file": None,
            **selection,
        },
    )["result"]


def _imported(client):
    return client.manager.get(client.session).workspace.results["imported"]


def test_a_dicom_dose_stays_on_its_own_grid_by_default(client, cropped_files, ct_geometry):
    _import_dicom(client, cropped_files)
    result = _imported(client)
    stored = result["physical_dose"].values
    assert stored.GetSize() < ct_geometry.GetSize() and not result.is_on_ct_grid
    assert result.ct_grid == grid_of_image(ct_geometry)
    assert result.ct_quantity("physical_dose").values.GetSize() == ct_geometry.GetSize()
    assert float(sitk.GetArrayFromImage(stored).max()) == pytest.approx(2.0, abs=1e-3)


def test_a_dicom_dose_can_be_resampled_onto_the_ct_grid(client, cropped_files, ct_geometry):
    _import_dicom(client, cropped_files, own_grid=False)
    result = _imported(client)
    assert result.is_on_ct_grid
    assert result["physical_dose"].values.GetSize() == ct_geometry.GetSize()


def test_both_ways_agree_on_the_ct_grid(client, client_factory, cropped_files):
    _import_dicom(client, cropped_files)
    own = _imported(client).ct_quantity("physical_dose").values

    other = client_factory()
    other.session = other.ok("session.create", session=False)["result"]["session"]
    _import_dicom(other, cropped_files, own_grid=False)
    resampled = _imported(other)["physical_dose"].values
    other.manager.close_all()
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(own), sitk.GetArrayFromImage(resampled), atol=1e-4
    )


def test_a_rotated_dicom_dose_is_resampled_onto_the_ct_grid(
    client, oblique_files, ct_geometry, caplog
):
    with caplog.at_level(logging.INFO):
        _import_dicom(client, oblique_files)
    result = _imported(client)
    assert result.is_on_ct_grid
    assert result["physical_dose"].values.GetSize() == ct_geometry.GetSize()
    assert any("rotated against the CT" in record.getMessage() for record in caplog.records)


def test_viewer_and_analysis_work_on_an_own_grid_dose(client, cropped_files, ct_geometry):
    state = _import_dicom(client, cropped_files)
    assert state["results"]["names"] == ["imported"]
    key = "imported/physical_dose"

    on_ct = client.ok("view.volume", {"name": key})["result"]
    assert on_ct["grid"]["shape"] == list(ct_geometry.GetSize()[::-1])
    stored = client.ok("view.volume", {"name": key, "grid": "stored"})["result"]
    own_size = _imported(client)["physical_dose"].values.GetSize()
    assert stored["grid"]["shape"] == list(own_size[::-1])

    for grid in ("ct", "dose"):
        dvh = client.ok(
            "analysis.dvh", {"keys": [key], "names": ["BODY"], "grid": grid, "num_points": 100}
        )["result"]
        (curve,) = dvh["sets"][0]["curves"]
        assert curve["stats"]["max"] == pytest.approx(2.0, abs=1e-2)


def test_the_dose_grid_of_the_plan_is_left_alone_by_default(client, cropped_files):
    state = _import_dicom(client, cropped_files)
    session = client.manager.get(client.session)
    assert not is_full_grid(session.workspace.pln.prop_dose_calc["dose_grid"])
    assert state["plan"]["dose_grid_resolution"] == DEFAULT_PLAN["dose_grid_resolution"]


def test_a_cropped_dose_grid_that_covers_the_structures_is_adopted(client, cropped_files):
    state = _import_dicom(client, cropped_files, adopt_dose_grid=True)
    pln = client.manager.get(client.session).workspace.pln
    grid = pln.prop_dose_calc["dose_grid"]
    assert is_full_grid(grid) and grid == _imported(client).grid
    assert state["plan"]["dose_grid_resolution"] == [3.0, 3.0, 2.5]
    messages = [e["message"] for e in client.events_of("log") if e["level"] == "warning"]
    assert any("grid of the imported dose" in m for m in messages)
    assert any("BODY" in m and "not calculated" in m for m in messages)


def test_a_coarse_dose_grid_is_adopted_whole(client, covering_files, ct_geometry):
    state = _import_dicom(client, covering_files, adopt_dose_grid=True)
    pln = client.manager.get(client.session).workspace.pln
    assert pln.prop_dose_calc["dose_grid"] == _imported(client).grid
    spacing = ct_geometry.GetSpacing()
    assert state["plan"]["dose_grid_resolution"] == pytest.approx([2 * s for s in spacing])


def test_adoption_needs_the_dose_on_its_own_grid(client, cropped_files):
    state = _import_dicom(client, cropped_files, own_grid=False, adopt_dose_grid=True)
    pln = client.manager.get(client.session).workspace.pln
    assert not is_full_grid(pln.prop_dose_calc["dose_grid"])
    assert state["plan"]["dose_grid_resolution"] == DEFAULT_PLAN["dose_grid_resolution"]
    messages = [e["message"] for e in client.events_of("log")]
    assert any("lies on the CT grid" in m for m in messages)


def test_the_hints_say_what_the_options_do():
    assert "CT grid" in OWN_GRID_HINT and "rotated" in OWN_GRID_HINT
    assert "voxel size" in ADOPT_DOSE_GRID_HINT and "outdates" in ADOPT_DOSE_GRID_HINT


# --------------------------------------------------------------------------
# The plan of a session that takes a dose grid
# --------------------------------------------------------------------------


@pytest.fixture
def planned(pipeline):
    """A session of its own with the plan, steering and dose influence matrix of the pipeline."""
    _, source = pipeline
    session = Session(auto_plan=False)
    ws = source.workspace
    session.workspace.set_many(
        ct=ws.ct, cst=ws.cst, pln=ws.pln, stf=ws.stf, dij=ws.dij, result=ws.result
    )
    return session


def _choice(session, dose):
    return plan_dose_grid(dose, session.workspace.ct, session.workspace.cst, mode="resolution")


def _coarse_dose(session):
    ct = session.workspace.ct.cube_hu
    dose = sitk.Image([(n + 1) // 2 for n in ct.GetSize()], sitk.sitkFloat32)
    dose.SetSpacing(tuple(2 * s for s in ct.GetSpacing()))
    dose.SetOrigin(ct.GetOrigin())
    return dose


def test_adopting_a_grid_outdates_the_dose_influence_matrix(planned):
    assert planned.state()["stages"]["dij"] == "done"
    dose = _coarse_dose(planned)
    choice = plan_dose_grid(dose, planned.workspace.ct, None)
    assert choice.kind == "grid"

    messages = planned.merge_loaded({"dose": dose, ADOPT_DOSE_GRID_KEY: choice})

    assert planned.workspace.pln.prop_dose_calc["dose_grid"] == grid_of_image(dose)
    assert planned.workspace.dij is not None
    assert planned.state()["stages"]["dij"] == "stale"
    assert planned.state()["stages"]["optimization"] == "stale"
    assert any("dose influence matrix is outdated" in m for m in messages)
    assert list(planned.workspace.results) == ["current", "imported"]
    assert planned.workspace.results["imported"].ct_grid == grid_of_image(
        planned.workspace.ct.cube_hu
    )


def test_adopting_only_the_resolution_keeps_a_derived_grid(planned):
    dose = _coarse_dose(planned)
    planned.merge_loaded({"dose": dose, ADOPT_DOSE_GRID_KEY: _choice(planned, dose)})
    assert planned.workspace.pln.prop_dose_calc["dose_grid"] == {
        "resolution": {"x": 6.0, "y": 6.0, "z": 5.0}
    }
    assert planned.state()["stages"]["dij"] == "stale"


def test_without_the_option_the_plan_stays_as_it_is(planned):
    before = planned.workspace.pln
    dose = _coarse_dose(planned)
    planned.merge_loaded({"dose": dose})
    assert planned.workspace.pln is before
    assert planned.state()["stages"]["dij"] == "done"


def test_there_is_nothing_to_adopt_without_a_plan():
    session = Session(auto_plan=False)
    ct, cst = load_tg119()
    session.workspace.set_many(ct=ct, cst=cst)
    dose = sitk.Image([10, 10, 10], sitk.sitkFloat32)
    dose.SetSpacing((6.0, 6.0, 6.0))
    dose.SetOrigin(ct.cube_hu.GetOrigin())
    messages = session.merge_loaded(
        {"dose": dose, ADOPT_DOSE_GRID_KEY: plan_dose_grid(dose, ct, cst)}
    )
    assert any("there is no plan" in m for m in messages)
    assert not session.workspace.has("pln")


def test_a_plan_form_keeps_an_adopted_grid_despite_its_two_decimals():
    from pyRadPlan.app._plan import build_plan

    grid = Grid(
        resolution={"x": 2.5390625, "y": 2.5390625, "z": 3.0},
        dimensions=(40, 30, 20),
        origin=np.array([-50.0, -40.0, -30.0]),
    )
    plan = build_plan(None, {"radiation_mode": "photons", "machine": "Generic"})
    plan = plan.model_copy(update={"prop_dose_calc": {"dose_grid": grid}})

    shown = [2.54, 2.54, 3.0]  # both plan forms send the resolution with every edit
    edited = build_plan(plan, {"num_of_fractions": 20, "dose_grid_resolution": shown})
    assert edited.num_of_fractions == 20
    assert edited.prop_dose_calc["dose_grid"] == grid

    edited = build_plan(plan, {"dose_grid_resolution": [2.55, 2.54, 3.0]})
    assert edited.prop_dose_calc["dose_grid"] == {"resolution": {"x": 2.55, "y": 2.54, "z": 3.0}}


def test_a_plan_edit_keeps_an_adopted_grid_until_its_resolution_changes(planned):
    dose = _coarse_dose(planned)
    planned.merge_loaded(
        {"dose": dose, ADOPT_DOSE_GRID_KEY: plan_dose_grid(dose, planned.workspace.ct, None)}
    )
    adopted = grid_of_image(dose)
    resolution = [2 * s for s in planned.workspace.ct.cube_hu.GetSpacing()]

    planned.set_plan({"num_of_fractions": 20})
    assert planned.workspace.pln.prop_dose_calc["dose_grid"] == adopted
    planned.set_plan({"num_of_fractions": 20, "dose_grid_resolution": resolution})
    assert planned.workspace.pln.prop_dose_calc["dose_grid"] == adopted
    assert planned.state()["plan"]["dose_grid_resolution"] == pytest.approx(resolution)

    planned.set_plan({"dose_grid_resolution": [7.0, 7.0, 7.0]})
    assert planned.workspace.pln.prop_dose_calc["dose_grid"] == {
        "resolution": {"x": 7.0, "y": 7.0, "z": 7.0}
    }


def test_a_recalculation_lands_on_the_imported_grid(client, covering_files, coarse_plan):
    _import_dicom(client, covering_files, adopt_dose_grid=True)
    client.ok("plan.set", {"gantry_angles": [0.0, 180.0], "bixel_width": 20.0})
    session = client.manager.get(client.session)
    grid = _imported(client).grid
    assert session.workspace.pln.prop_dose_calc["dose_grid"] == grid

    client.ok("workflow.generate_stf", {})
    client.ok("workflow.calc_dose_influence", {})
    assert session.workspace.dij.dose_grid == grid
