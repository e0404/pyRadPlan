"""GUI export (``pyRadPlan.app._export``): DICOM, binary images and workspace."""

import io
import os
import zipfile

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from scipy.io import loadmat

from pyRadPlan import validate_ct
from pyRadPlan.app import PreconditionError, Session
from pyRadPlan.app._export import (
    binary_files,
    export_bundle,
    export_options,
    selection_defaults,
)
from pyRadPlan.cst import validate_cst
from pyRadPlan.ct._dicom_info import DicomInfo
from pyRadPlan.app._io import (
    EXPORT_FORMATS,
    _dicom_plan,
    _result_folders,
    _write_result,
    binary_folder_files,
)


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
    assert [o["id"] for o in dicom["options"]] == [
        "structure_format",
        "dose_grid",
        "dvh",
        "anonymize",
    ]
    assert [p["id"] for p in kinds["binary"]["parts"]] == ["ct", "cst", "doses"]
    assert [o["id"] for o in kinds["binary"]["options"]] == ["format", "dose_grid"]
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


def _copy_session(source, others=("first",), plain_ct=False):
    """A session of its own with the objects of *source*, its result also under *others*."""
    ws = source.workspace
    session = Session(auto_plan=False)
    ct, cst = ws.ct, ws.cst
    if plain_ct:
        ct = validate_ct(cube_hu=ct.cube_hu)
        cst = validate_cst(cst, ct)
        assert cst.ct_image is ct and ct.dicom_info is None
    session.workspace.set_many(ct=ct, cst=cst, pln=ws.pln, stf=ws.stf, result=ws.result)
    for name in others:
        session.workspace.add_result(name, ws.result)
    return session


def _read(path, **kwargs):
    return pydicom.dcmread(path, stop_before_pixels=True, **kwargs)


def _by_name(folder):
    return {p.name: _read(p) for p in sorted(folder.glob("*.dcm"))}


def _plan_references(dataset):
    return [item.ReferencedSOPInstanceUID for item in dataset.get("ReferencedRTPlanSequence", [])]


def _export_to(session, folder, selection, overwrite=False):
    return session.execute(
        session.prepare("export_path", selection=selection, path=folder, overwrite=overwrite)
    )


def _files_in_error(session, folder, selection):
    with pytest.raises(PreconditionError) as err:
        session.prepare("export_path", selection=selection, path=folder)
    assert err.value.code == "exists"
    return sorted(os.path.basename(p) for p in err.value.data["files"])


def test_dicom_doses_of_all_results_go_to_one_folder(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source)
    spec = _kind(session, "dicom")
    assert [d["key"] for d in spec["doses"]] == ["physical_dose", "first/physical_dose"]
    selection = selection_defaults(spec)
    selection["options"]["dvh"] = True
    target, written = _export(session, tmp_path, selection)
    assert written == [str(target)]
    assert not [p for p in target.iterdir() if p.is_dir()]
    files = _by_name(target)
    assert sorted(n for n in files if n.startswith("CT")) == [
        f"CT_{i + 1:04d}.dcm" for i in range(session.workspace.ct.size[2])
    ]
    assert {n for n in files if not n.startswith("CT")} == {
        "RTPLAN.dcm",
        "RTSTRUCT.dcm",
        "RTDOSE_physical_dose.dcm",
        "RTDOSE_first_physical_dose.dcm",
    }
    assert len({ds.SeriesInstanceUID for n, ds in files.items() if n.startswith("CT")}) == 1
    assert len({(ds.StudyInstanceUID, ds.FrameOfReferenceUID) for ds in files.values()}) == 1

    plan = files["RTPLAN.dcm"].SOPInstanceUID
    assert _plan_references(files["RTDOSE_physical_dose.dcm"]) == [plan]
    assert _plan_references(files["RTDOSE_first_physical_dose.dcm"]) == []
    dose_paths = [target / "RTDOSE_physical_dose.dcm", target / "RTDOSE_first_physical_dose.dcm"]
    for path in dose_paths:
        dose = pydicom.dcmread(path)
        assert len(dose.DVHSequence) == len(session.workspace.cst.vois)


def test_a_ct_without_dicom_info_gets_the_exported_study_and_frame(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    ct = session.workspace.ct
    target, _ = _export(session, tmp_path, {"kind": "dicom", "parts": ["ct", "cst"]})
    ds = _read(next(target.glob("CT*.dcm")))
    assert ct.dicom_info.study_instance_uid == ds.StudyInstanceUID
    assert ct.dicom_info.frame_of_reference_uid == ds.FrameOfReferenceUID
    assert ct.dicom_info.series_instance_uid is None

    again, _ = _export(session, tmp_path, {"kind": "dicom", "parts": ["ct"]}, name="again")
    again_ds = _read(next(again.glob("CT*.dcm")))
    assert again_ds.StudyInstanceUID == ds.StudyInstanceUID
    assert again_ds.FrameOfReferenceUID == ds.FrameOfReferenceUID
    assert again_ds.SeriesInstanceUID != ds.SeriesInstanceUID


def test_existing_study_and_frame_are_kept(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source)
    info = session.workspace.ct.dicom_info.model_copy()
    target, _ = _export(session, tmp_path, selection_defaults(_kind(session, "dicom")))
    assert session.workspace.ct.dicom_info == info
    assert {ds.StudyInstanceUID for ds in _by_name(target).values()} == {info.study_instance_uid}

    partial = _copy_session(source, plain_ct=True)
    partial.workspace.ct.fill_dicom_uids("1.2.3", "")
    target, _ = _export(partial, tmp_path, {"kind": "dicom", "parts": ["ct"]}, name="partial")
    new_info = partial.workspace.ct.dicom_info
    assert new_info.study_instance_uid == "1.2.3"
    assert (
        new_info.frame_of_reference_uid == _read(next(target.glob("CT*.dcm"))).FrameOfReferenceUID
    )


def test_later_exports_add_to_the_folder_and_link_to_the_earlier_ones(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    folder = tmp_path / "a"
    everything = selection_defaults(_kind(session, "dicom"))
    _export_to(session, folder, everything)
    first = _by_name(folder)
    series = {ds.SeriesInstanceUID for n, ds in first.items() if n.startswith("CT")}

    # Only doses: the files of the same names are replaced, the rest stays.
    doses = {"kind": "dicom", "parts": ["doses"]}
    assert _files_in_error(session, folder, doses) == [
        "RTDOSE_first_physical_dose.dcm",
        "RTDOSE_physical_dose.dcm",
    ]
    _export_to(session, folder, doses, overwrite=True)
    second = _by_name(folder)
    assert set(second) == set(first)
    for name in first:
        same = name.startswith(("CT", "RTSTRUCT", "RTPLAN"))
        assert (second[name].SOPInstanceUID == first[name].SOPInstanceUID) is same
        assert second[name].StudyInstanceUID == first[name].StudyInstanceUID
        assert second[name].FrameOfReferenceUID == first[name].FrameOfReferenceUID

    # With the plan, the new RTPLAN references the RTSTRUCT of the first export.
    with_plan = {"kind": "dicom", "parts": ["plan", "doses"]}
    _export_to(session, folder, with_plan, overwrite=True)
    third = _by_name(folder)
    plan = third["RTPLAN.dcm"]
    struct_uid = first["RTSTRUCT.dcm"].SOPInstanceUID
    assert [i.ReferencedSOPInstanceUID for i in plan.ReferencedStructureSetSequence] == [
        struct_uid
    ]
    assert plan.SOPInstanceUID != first["RTPLAN.dcm"].SOPInstanceUID
    assert _plan_references(third["RTDOSE_physical_dose.dcm"]) == [plan.SOPInstanceUID]
    assert third["RTSTRUCT.dcm"].SOPInstanceUID == struct_uid

    # A new plan with the doses of another result only: the active dose still references the
    # plan that is replaced, so it goes with it.
    other_doses = {**with_plan, "doses": ["first/physical_dose"]}
    assert _files_in_error(session, folder, other_doses) == [
        "RTDOSE_first_physical_dose.dcm",
        "RTDOSE_physical_dose.dcm",
        "RTPLAN.dcm",
    ]
    _export_to(session, folder, other_doses, overwrite=True)
    final = _by_name(folder)
    assert set(final) == set(first) - {"RTDOSE_physical_dose.dcm"}
    assert final["RTPLAN.dcm"].SOPInstanceUID != plan.SOPInstanceUID
    assert {ds.SeriesInstanceUID for n, ds in final.items() if n.startswith("CT")} == series


def test_another_folder_references_the_ct_series_written_before(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    folder_a = tmp_path / "a"
    _export_to(session, folder_a, {"kind": "dicom", "parts": ["ct"]})
    ct_files = sorted(folder_a.glob("CT*.dcm"))
    ct_series = _read(ct_files[0]).SeriesInstanceUID
    ct_sops = [_read(p).SOPInstanceUID for p in ct_files]

    folder_b = tmp_path / "b"
    _export_to(session, folder_b, {"kind": "dicom", "parts": ["cst"]})
    assert sorted(p.name for p in folder_b.glob("*.dcm")) == ["RTSTRUCT.dcm"]
    struct = pydicom.dcmread(folder_b / "RTSTRUCT.dcm")
    ref = struct.ReferencedFrameOfReferenceSequence[0]
    series = ref.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0]
    assert series.SeriesInstanceUID == ct_series
    assert [i.ReferencedSOPInstanceUID for i in series.ContourImageSequence] == ct_sops
    assert struct.StudyInstanceUID == _read(ct_files[0]).StudyInstanceUID


@pytest.mark.parametrize(
    "parts, anonymize",
    [
        # The structures as SEG without the CT replace the RTSTRUCT of the folder.
        (["cst"], False),
        # An anonymized export records nothing, but its fresh folder removes the RTSTRUCT too.
        (["ct", "cst"], True),
    ],
)
def test_a_removed_rtstruct_is_no_longer_referenced(pipeline, tmp_path, parts, anonymize):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    folder = tmp_path / "a"
    _export_to(session, folder, {"kind": "dicom", "parts": ["ct", "cst"]})
    struct_uid = _by_name(folder)["RTSTRUCT.dcm"].SOPInstanceUID

    options = {"structure_format": "seg", "anonymize": anonymize}
    _export_to(session, folder, {"kind": "dicom", "parts": parts, "options": options}, True)
    assert "RTSTRUCT.dcm" not in _by_name(folder)

    plan_folder = tmp_path / "plan"
    _export_to(session, plan_folder, {"kind": "dicom", "parts": ["plan"]})
    plan = _by_name(plan_folder)["RTPLAN.dcm"]
    sequence = plan.get("ReferencedStructureSetSequence", [])
    assert struct_uid not in [item.ReferencedSOPInstanceUID for item in sequence]


def test_anonymized_exports_stay_self_contained(pipeline, tmp_path):
    _, source = pipeline
    for plain_ct in (False, True):
        session = _copy_session(source, plain_ct=plain_ct)
        info = session.workspace.ct.dicom_info
        before = None if info is None else info.model_copy(deep=True)
        selection = selection_defaults(_kind(session, "dicom"))
        selection["options"]["anonymize"] = True
        target, _ = _export(session, tmp_path, selection, name=f"anon{plain_ct}")
        files = _by_name(target)
        assert len({(ds.StudyInstanceUID, ds.FrameOfReferenceUID) for ds in files.values()}) == 1
        assert {ds.PatientID for ds in files.values()} == {"ANON"}
        assert session.workspace.ct.dicom_info == before
        assert len(session.dicom_records) == 0
        if before is not None:
            assert files["RTSTRUCT.dcm"].StudyInstanceUID != before.study_instance_uid

        # A second export of the session does not pick the anonymous identifiers up.
        later, _ = _export(
            session, tmp_path, {"kind": "dicom", "parts": ["cst"]}, name=f"later{plain_ct}"
        )
        ref = pydicom.dcmread(later / "RTSTRUCT.dcm").ReferencedFrameOfReferenceSequence[0]
        assert "RTReferencedStudySequence" not in ref
        assert (
            _read(later / "RTSTRUCT.dcm").StudyInstanceUID
            != files["RTSTRUCT.dcm"].StudyInstanceUID
        )


def test_adding_to_a_folder_of_another_study_is_refused(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    folder = tmp_path / "a"
    _export_to(session, folder, selection_defaults(_kind(session, "dicom")))
    before = _by_name(folder)

    # The same patient in a new session has new study identifiers: another study.
    other = _copy_session(source, plain_ct=True)
    for overwrite in (False, True):
        with pytest.raises(PreconditionError, match="another study") as err:
            other.prepare(
                "export_path",
                selection={"kind": "dicom", "parts": ["doses"]},
                path=folder,
                overwrite=overwrite,
            )
        assert err.value.code == "foreign_folder"
        assert len(err.value.data["files"]) == len(before)
    assert _by_name(folder).keys() == before.keys()

    # With the CT the folder is replaced as a whole.
    selection = {"kind": "dicom", "parts": ["ct", "doses"]}
    assert _files_in_error(other, folder, selection) == sorted(before)
    _export_to(other, folder, selection, overwrite=True)
    after = _by_name(folder)
    assert not {"RTPLAN.dcm", "RTSTRUCT.dcm"} & set(after)
    assert len({(ds.StudyInstanceUID, ds.FrameOfReferenceUID) for ds in after.values()}) == 1
    assert after["RTDOSE_physical_dose.dcm"].StudyInstanceUID != (
        before["RTDOSE_physical_dose.dcm"].StudyInstanceUID
    )

    # The structures alone keep the CT series they reference and replace the rest.
    ct_files = sorted(name for name, ds in after.items() if ds.Modality == "CT")
    _export_to(other, folder, {"kind": "dicom", "parts": ["cst"]}, overwrite=True)
    final = _by_name(folder)
    assert sorted(final) == sorted([*ct_files, "RTSTRUCT.dcm"])
    assert all(final[name].SOPInstanceUID == after[name].SOPInstanceUID for name in ct_files)
    struct = pydicom.dcmread(folder / "RTSTRUCT.dcm")
    study = struct.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
    assert study.RTReferencedSeriesSequence[0].SeriesInstanceUID == (
        after[ct_files[0]].SeriesInstanceUID
    )


def test_a_dicom_ct_adds_to_its_own_folder_in_a_later_session(pipeline, tmp_path):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)
    folder = tmp_path / "a"
    _export_to(session, folder, {"kind": "dicom", "parts": ["ct", "cst"]})

    reloaded = Session(auto_plan=False)
    reloaded.load_path(folder)
    reloaded.workspace.set_many(pln=source.workspace.pln, stf=source.workspace.stf)
    reloaded.workspace.set("result", source.workspace.result)
    _export_to(reloaded, folder, {"kind": "dicom", "parts": ["plan", "doses"]})
    assert {"RTPLAN.dcm", "RTDOSE_physical_dose.dcm"} <= set(_by_name(folder))


def test_records_follow_the_lifetime_of_the_objects():
    import gc

    from pyRadPlan.app._export_records import DicomExportRecords
    from pyRadPlan.io.dicom import DicomReferences

    records = DicomExportRecords()
    img = sitk.GetImageFromArray(np.zeros((3, 4, 5), dtype=np.float32))
    ct = validate_ct(cube_hu=img)
    cst = validate_cst([], ct=ct)
    written = DicomReferences(
        study_uid="1.1",
        frame_of_reference_uid="1.2",
        ct_series_uid="1.3",
        ct_sop_uids=("1.4", "1.5", "1.6"),
        structure_set_sop_uid="1.7",
        structure_set_ct_series_uid="1.3",
        plan_sop_uid="1.8",
    )
    records.record(ct, cst, written)
    assert len(records) == 2
    refs = records.references(ct, cst)
    assert (refs.ct_series_uid, refs.structure_set_sop_uid) == ("1.3", "1.7")
    assert refs.plan_sop_uid is None
    only_ct = records.references(ct, None)
    assert only_ct.ct_series_uid == "1.3" and only_ct.structure_set_sop_uid is None

    # An edited CT is a new object, so there is no record of it.
    assert records.references(validate_ct(cube_hu=img), None) is None
    assert records.references(None, None) is None

    del cst
    gc.collect()
    assert len(records) == 1
    del ct
    gc.collect()
    assert len(records) == 0


def test_bundles_of_a_session_link_to_each_other(pipeline):
    _, source = pipeline
    session = _copy_session(source, plain_ct=True)

    def bundle(parts):
        result = export_bundle(session, {"kind": "dicom", "parts": parts})
        with zipfile.ZipFile(io.BytesIO(bytes(result["data"]))) as archive:
            return {
                n: pydicom.dcmread(io.BytesIO(archive.read(n)), stop_before_pixels=True)
                for n in archive.namelist()
            }

    first = bundle(["ct", "cst"])
    second = bundle(["plan", "doses"])
    assert not [n for n in first if "/" in n] and not [n for n in second if "/" in n]
    assert not any(n.startswith("CT") for n in second)
    plan = second["RTPLAN.dcm"]
    assert [i.ReferencedSOPInstanceUID for i in plan.ReferencedStructureSetSequence] == [
        first["RTSTRUCT.dcm"].SOPInstanceUID
    ]
    assert {ds.StudyInstanceUID for ds in (*first.values(), *second.values())} == {
        session.workspace.ct.dicom_info.study_instance_uid
    }
    assert set(second) == {
        "RTPLAN.dcm",
        "RTDOSE_physical_dose.dcm",
        "RTDOSE_first_physical_dose.dcm",
    }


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


def test_binary_export_keeps_doses_whose_names_give_the_same_file(tmp_path):
    image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
    doses = {f"{name}/physical_dose": image + i for i, name in enumerate(["a:1", "a_1", "A_1"])}
    choice = {"parts": ["doses"], "options": {"format": "nrrd"}}
    files = binary_files(choice, {"doses": doses}, str(tmp_path))
    assert [os.path.basename(path) for path in files] == [
        "a_1_physical_dose.nrrd",
        "a_1_physical_dose_2.nrrd",
        "A_1_physical_dose_3.nrrd",
    ]
    assert list(files.values()) == list(doses.values())


def test_save_result_keeps_doses_whose_names_give_the_same_file(tmp_path):
    images = {}
    for i, name in enumerate(["a:1", "a_1"]):
        images[f"{name}/physical_dose"] = sitk.Image(2, 2, 2, sitk.sitkFloat32) + i
    formats = {e.format: e for e in EXPORT_FORMATS if e.object == "result"}

    written = _write_result(formats["nrrd"], images, str(tmp_path / "nrrd"))
    assert [sitk.GetArrayFromImage(sitk.ReadImage(p)).max() for p in written] == [0, 1]

    _write_result(formats["mat"], images, str(tmp_path / "doses.mat"))
    result_gui = loadmat(tmp_path / "doses.mat", simplify_cells=True)["resultGUI"]
    assert sorted(np.max(cube) for cube in result_gui.values()) == [0, 1]

    folders = _result_folders(str(tmp_path), ["a:1", "a_1"], None)
    assert len(set(folders.values())) == 2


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


def test_rt_plan_is_left_out_for_other_patient_positions(pipeline, tmp_path, monkeypatch):
    _, session = pipeline
    ct = session.workspace.ct
    info = (ct.dicom_info or DicomInfo()).model_copy(update={"patient_position": "HFP"})
    monkeypatch.setitem(ct.__dict__, "dicom_info", info)

    plan = next(p for p in _kind(session, "dicom")["parts"] if p["id"] == "plan")
    assert not plan["available"] and "HFP" in plan["reason"]
    target, _ = _export(session, tmp_path, selection_defaults(_kind(session, "dicom")))
    assert not (target / "RTPLAN.dcm").exists()
    with pytest.warns(UserWarning, match="leaves out the RT plan"):
        assert "stf" not in _dicom_plan(session.workspace)
