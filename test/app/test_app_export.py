"""GUI export (``pyRadPlan.app._export``): DICOM, binary images and workspace."""

import io
import os
import zipfile

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from pyRadPlan.app import PreconditionError
from pyRadPlan.app._export import export_options, selection_defaults
from pyRadPlan.app._io import binary_folder_files


@pytest.fixture(scope="module")
def pipeline(tg119_pipeline):
    client, _, _ = tg119_pipeline
    return client, client.manager.get(client.session)


def _kind(session, kind):
    return next(k for k in export_options(session)["kinds"] if k["kind"] == kind)


def _export(session, tmp_path, selection, name="out", **kwargs):
    target = tmp_path / name
    written = session.execute(
        session.prepare("export_path", selection=selection, path=target, **kwargs)
    )
    return target, written


def _modalities(folder):
    return sorted(
        {str(pydicom.dcmread(p, stop_before_pixels=True).Modality) for p in folder.glob("*.dcm")}
    )


def test_options_describe_every_kind(pipeline):
    _, session = pipeline
    kinds = {k["kind"]: k for k in export_options(session)["kinds"]}
    assert list(kinds) == ["dicom", "binary", "workspace"]
    assert all(k["available"] for k in kinds.values())
    dicom = kinds["dicom"]
    assert [p["id"] for p in dicom["parts"]] == ["ct", "cst", "plan", "doses"]
    assert all(p["available"] and p["default"] for p in dicom["parts"])
    assert [d["key"] for d in dicom["doses"]] == ["physical_dose"]
    assert {o["id"] for o in dicom["options"]} == {"structure_format", "dvh", "anonymize"}
    assert [p["id"] for p in kinds["binary"]["parts"]] == ["ct", "cst", "doses"]
    workspace = kinds["workspace"]
    assert next(p for p in workspace["parts"] if p["id"] == "ct")["locked"]
    formats = workspace["options"][0]["choices"]
    assert [c["value"] for c in formats] == ["hdf5", "pickle"]


def test_full_dicom_export_reimports(pipeline, tmp_path):
    from pyRadPlan import load_data

    _, session = pipeline
    selection = selection_defaults(_kind(session, "dicom"))
    selection["options"]["dvh"] = True
    target, written = _export(session, tmp_path, selection)
    assert written == [str(target)]
    assert _modalities(target) == ["CT", "RTDOSE", "RTPLAN", "RTSTRUCT"]
    dose_file = next(target.glob("RTDOSE*.dcm"))
    dose = pydicom.dcmread(dose_file)
    plan = pydicom.dcmread(target / "RTPLAN.dcm", stop_before_pixels=True)
    assert dose.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID == plan.SOPInstanceUID
    assert "DVHSequence" in dose
    data = load_data(target)
    assert {"ct", "cst", "dose"} <= set(data)
    ct = session.workspace.ct.cube_hu
    # DICOM CT stores integer HU; TG119 has fractional values.
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(data["ct"].cube_hu), sitk.GetArrayFromImage(ct), atol=0.5
    )
    assert sorted(v.name for v in data["cst"].vois) == sorted(
        v.name for v in session.workspace.cst.vois
    )


def test_dicom_parts_and_seg(pipeline, tmp_path):
    _, session = pipeline
    target, _ = _export(
        session,
        tmp_path,
        {"kind": "dicom", "parts": ["ct", "cst"], "options": {"structure_format": "seg"}},
    )
    assert _modalities(target) == ["CT", "SEG"]

    # Without the CT the doses keep the CT's frame of reference.
    target, _ = _export(session, tmp_path, {"kind": "dicom", "parts": ["doses"]}, name="doses")
    assert _modalities(target) == ["RTDOSE"]


def test_structures_without_the_ct_write_no_ct(pipeline, tmp_path):
    from pyRadPlan.app import Session

    _, session = pipeline
    for fmt in ("rtstruct", "seg"):
        target, _ = _export(
            session,
            tmp_path,
            {"kind": "dicom", "parts": ["cst"], "options": {"structure_format": fmt}},
            name=fmt,
        )
        assert _modalities(target) == [fmt.upper()]

    # An imported patient: the structures reference the CT series it came from.
    full, _ = _export(session, tmp_path, {"kind": "dicom", "parts": ["ct", "cst"]}, name="full")
    imported = Session(auto_plan=False)
    imported.load_path(full)
    target, _ = _export(imported, tmp_path, {"kind": "dicom", "parts": ["cst"]}, name="again")
    assert _modalities(target) == ["RTSTRUCT"]
    ct_series = pydicom.dcmread(next(full.glob("CT*.dcm")), stop_before_pixels=True)
    ref = pydicom.dcmread(target / "RTSTRUCT.dcm").ReferencedFrameOfReferenceSequence[0]
    assert ref.FrameOfReferenceUID == ct_series.FrameOfReferenceUID
    series = ref.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0]
    assert series.SeriesInstanceUID == ct_series.SeriesInstanceUID


def test_ion_plan_needs_spot_weights(client):
    session = client.manager.get(client.session)
    client.ok("data.load_phantom", {"name": "TG119"})
    client.ok(
        "plan.set",
        {
            "radiation_mode": "protons",
            "machine": "Generic",
            "gantry_angles": [0.0],
            "bixel_width": 10.0,
        },
    )
    client.ok("workflow.generate_stf")
    plan = next(p for p in _kind(session, "dicom")["parts"] if p["id"] == "plan")
    assert not plan["available"] and "spot weights" in plan["reason"]
    with pytest.raises(PreconditionError, match="spot weights"):
        session.prepare("export_path", selection={"kind": "dicom", "parts": ["plan"]}, path=".")


def test_dicom_doses_of_another_result_go_to_a_subfolder(client_factory, coarse_plan, tmp_path):
    client = client_factory()
    client.session = client.ok("session.create", session=False)["result"]["session"]
    for method, params in (
        ("data.load_phantom", {"name": "TG119"}),
        ("plan.set", coarse_plan),
        ("workflow.generate_stf", {}),
        ("workflow.calc_dose_influence", {}),
        ("workflow.optimize", {"solver": "scipy", "max_iter": 5}),
        ("workflow.snapshot", {"tag": "first"}),
    ):
        client.ok(method, params)
    session = client.manager.get(client.session)
    spec = _kind(session, "dicom")
    keys = [d["key"] for d in spec["doses"]]
    assert keys == ["physical_dose", "first/physical_dose"]
    target, written = _export(session, tmp_path, selection_defaults(spec))
    assert written == [str(target), str(target / "first")]
    assert _modalities(target / "first") == ["CT", "RTDOSE"]
    client.manager.close_all()


def test_binary_export_round_trips_through_binary_import(pipeline, tmp_path):
    _, session = pipeline
    selection = selection_defaults(_kind(session, "binary"))
    selection["options"]["format"] = "nrrd"
    target, written = _export(session, tmp_path, selection)
    vois = session.workspace.cst.vois
    assert sorted(os.path.relpath(p, target) for p in written) == sorted(
        ["ct.nrrd", os.path.join("doses", "physical_dose.nrrd")]
        + [os.path.join("masks", f"{v.name}.nrrd") for v in vois]
    )
    ct_file, masks = binary_folder_files(target)
    assert os.path.basename(ct_file) == "ct.nrrd"
    assert sorted(os.path.basename(m) for m in masks) == sorted(f"{v.name}.nrrd" for v in vois)

    from pyRadPlan.app import Session

    other = Session(auto_plan=False)
    rows = [{"path": m, "name": os.path.basename(m)[:-5], "voi_type": "OAR"} for m in masks]
    other.execute(other.prepare("import_binary", ct_file=ct_file, selections=rows))
    for voi in vois:
        imported = next(v for v in other.workspace.cst.vois if v.name == voi.name)
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(imported.mask), sitk.GetArrayFromImage(voi.mask)
        )


def test_workspace_export_of_chosen_parts(pipeline, tmp_path):
    from pyRadPlan import load_data

    _, session = pipeline
    target, written = _export(
        session, tmp_path, {"kind": "workspace", "parts": ["cst", "pln"]}, name="ws"
    )
    assert written == [str(target) + ".h5"]
    data = load_data(written[0])
    assert {"ct", "cst", "pln"} <= set(data)
    assert not {"stf", "dij", "result"} & set(data)


def test_existing_files_need_overwrite(pipeline, tmp_path):
    _, session = pipeline
    selection = {"kind": "binary", "parts": ["ct"]}
    target, _ = _export(session, tmp_path, selection)
    with pytest.raises(PreconditionError) as err:
        session.prepare("export_path", selection=selection, path=target)
    assert err.value.code == "exists" and err.value.data["files"]
    _export(session, tmp_path, selection, overwrite=True)

    selection = {"kind": "dicom", "parts": ["ct"]}
    target, _ = _export(session, tmp_path, selection, name="dcm")
    with pytest.raises(PreconditionError) as err:
        session.prepare("export_path", selection=selection, path=target)
    assert err.value.code == "exists"
    _export(session, tmp_path, selection, name="dcm", overwrite=True)


def test_selection_is_validated(pipeline, tmp_path):
    _, session = pipeline
    with pytest.raises(ValueError, match="Unknown export kind"):
        session.prepare("export_path", selection={"kind": "png"}, path=tmp_path)
    with pytest.raises(ValueError, match="Unknown parts"):
        session.prepare(
            "export_path", selection={"kind": "dicom", "parts": ["dij"]}, path=tmp_path
        )
    with pytest.raises(PreconditionError, match="at least one part"):
        session.prepare("export_path", selection={"kind": "dicom", "parts": []}, path=tmp_path)
    with pytest.raises(ValueError, match="No dose"):
        session.prepare(
            "export_path",
            selection={"kind": "dicom", "parts": ["doses"], "doses": ["let"]},
            path=tmp_path,
        )
    with pytest.raises(ValueError, match="structure_format must be"):
        session.prepare(
            "export_path",
            selection={"kind": "dicom", "parts": ["ct"], "options": {"structure_format": "x"}},
            path=tmp_path,
        )


def test_unavailable_parts_without_data(client):
    session = client.manager.get(client.session)
    kinds = {k["kind"]: k for k in export_options(session)["kinds"]}
    assert not any(k["available"] for k in kinds.values())
    assert kinds["dicom"]["reason"] == "Load a CT first"
    client.ok("data.load_phantom", {"name": "TG119"})
    dicom = _kind(session, "dicom")
    parts = {p["id"]: p for p in dicom["parts"]}
    assert parts["ct"]["available"] and parts["cst"]["available"]
    assert not parts["plan"]["available"] and not parts["doses"]["available"]
    with pytest.raises(PreconditionError, match="RT plan"):
        session.prepare("export_path", selection={"kind": "dicom", "parts": ["plan"]}, path=".")


def test_bundle_through_the_protocol(pipeline):
    client, _ = pipeline
    options = client.ok("export.options")["result"]
    assert [k["kind"] for k in options["kinds"]] == ["dicom", "binary", "workspace"]
    response = client.ok(
        "export.bundle", {"kind": "dicom", "parts": ["ct", "cst"], "basename": "tg119"}
    )
    result = response["result"]
    assert result["filename"] == "tg119.zip"
    data = response["buffers"][result["data"]["$array"]]
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as archive:
        names = archive.namelist()
    assert "RTSTRUCT.dcm" in names and any(n.startswith("CT") for n in names)
    response = client.ok("export.bundle", {"kind": "workspace", "parts": ["cst"]})
    assert response["result"]["filename"] == "workspace.h5"
    response = client.call("export.bundle", {"kind": "binary", "parts": []})
    assert response["error"]["code"] == "no_data"
