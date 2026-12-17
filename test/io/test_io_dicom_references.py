"""DICOM export of several results into one folder, references between exports, adding to folders."""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from pyRadPlan import PhotonPlan, generate_stf, load_tg119
from pyRadPlan.ct import validate_ct
from pyRadPlan.io import save_data
from pyRadPlan.io.dicom import DicomExporter, DicomReferences, ForeignDicomFolderError


@pytest.fixture(scope="module")
def patient():
    """TG119 with a two-beam photon steering information and a plan."""
    ct, cst = load_tg119()
    pln = PhotonPlan(machine="Generic", num_of_fractions=5)
    pln.prop_stf = {"gantry_angles": [0, 120], "couch_angles": [0, 0], "bixel_width": 20}
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 6.0, "y": 6.0, "z": 6.0}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stf = generate_stf(ct, cst, pln)
    return pln, ct, cst, stf


@pytest.fixture
def plain_ct(patient):
    """A copy of the CT without DICOM information (a phantom, a Voxelplan or NIfTI import)."""
    ct = validate_ct(cube_hu=patient[1].cube_hu)
    assert ct.dicom_info is None
    return ct


def _dose(scale=1.0):
    image = sitk.GetImageFromArray(np.full((3, 4, 5), scale, dtype=np.float32))
    image.SetSpacing((2.0, 2.0, 3.0))
    image.SetOrigin((-10.0, -8.0, 4.0))
    return image


def _result(scale=1.0, beams=False):
    result = {"physical_dose": _dose(scale)}
    if beams:
        result["physical_dose_beam"] = [_dose(scale), _dose(scale)]
    return result


def _read(path):
    return pydicom.dcmread(path, stop_before_pixels=True)


def _files(folder):
    return {p.name: _read(p) for p in sorted(Path(folder).glob("*.dcm"))}


def _plan_references(dataset):
    return [item.ReferencedSOPInstanceUID for item in dataset.get("ReferencedRTPlanSequence", [])]


def _save(folder, objects, **options):
    exporter = DicomExporter(folder, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exporter.save(**objects)
    return exporter


def test_results_are_written_beside_the_result(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    exporter = _save(
        out,
        {
            "ct": plain_ct,
            "cst": cst,
            "pln": pln,
            "stf": stf,
            "result": _result(beams=True),
            "results": {"other run": _result(2.0, beams=True)},
        },
        per_beam_doses=True,
    )
    files = _files(out)
    doses = {n for n in files if n.startswith("RTDOSE")}
    assert doses == {
        "RTDOSE_physical_dose.dcm",
        "RTDOSE_physical_dose_beam1.dcm",
        "RTDOSE_physical_dose_beam2.dcm",
        "RTDOSE_other_run_physical_dose.dcm",
        "RTDOSE_other_run_physical_dose_beam1.dcm",
        "RTDOSE_other_run_physical_dose_beam2.dcm",
    }
    assert not [p for p in out.iterdir() if p.is_dir()]
    assert len({(ds.StudyInstanceUID, ds.FrameOfReferenceUID) for ds in files.values()}) == 1
    assert exporter.exported.study_uid == files["RTPLAN.dcm"].StudyInstanceUID

    plan_uid = files["RTPLAN.dcm"].SOPInstanceUID
    for name in doses:
        references = _plan_references(files[name])
        assert references == ([] if "other_run" in name else [plan_uid])
    other = files["RTDOSE_other_run_physical_dose.dcm"]
    assert other.DoseComment == "physical_dose (other_run)"
    assert files["RTDOSE_other_run_physical_dose_beam2.dcm"].DoseSummationType == "BEAM"
    assert len({files[n].SeriesInstanceUID for n in doses}) == len(doses)
    series_numbers = [int(files[n].SeriesNumber) for n in sorted(doses)]
    assert len(set(series_numbers)) == len(series_numbers)


def test_result_names_are_made_safe_and_distinct(plain_ct, tmp_path):
    out = tmp_path / "out"
    results = {"a b": _result(), "a_b": _result(), "../x": _result(), "!!!": _result()}
    _save(out, {"ct": plain_ct, "results": results})
    doses = sorted(p.name for p in out.glob("RTDOSE*.dcm"))
    assert doses == [
        "RTDOSE_a_b_2_physical_dose.dcm",
        "RTDOSE_a_b_physical_dose.dcm",
        "RTDOSE_unnamed_physical_dose.dcm",
        "RTDOSE_x_physical_dose.dcm",
    ]


def test_results_alone_are_enough_and_empty_ones_raise(plain_ct, tmp_path):
    out = tmp_path / "out"
    _save(out, {"results": {"x": _result()}}, export_ct=False)
    assert sorted(p.name for p in out.glob("*.dcm")) == ["RTDOSE_x_physical_dose.dcm"]
    with pytest.warns(UserWarning, match="skips non-dose"):
        with pytest.raises(ValueError, match="no dose quantity"):
            DicomExporter(tmp_path / "none").save(results={"x": {"let": _dose()}})


def test_save_data_writes_results(plain_ct, tmp_path):
    out = tmp_path / "out"
    save_data(
        file_name=out,
        format="dcm",
        ct=plain_ct,
        result=_result(),
        results={"second": _result(3.0)},
    )
    assert {p.name for p in out.glob("RTDOSE*.dcm")} == {
        "RTDOSE_physical_dose.dcm",
        "RTDOSE_second_physical_dose.dcm",
    }


def test_exported_reports_what_was_written(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    assert DicomExporter(out).exported is None
    exporter = _save(out, {"ct": plain_ct, "cst": cst, "pln": pln, "stf": stf})
    files = _files(out)
    ct_files = [files[n] for n in sorted(files) if n.startswith("CT")]
    exported = exporter.exported
    assert exported.study_uid == ct_files[0].StudyInstanceUID
    assert exported.frame_of_reference_uid == ct_files[0].FrameOfReferenceUID
    assert exported.ct_series_uid == ct_files[0].SeriesInstanceUID
    assert list(exported.ct_sop_uids) == [ds.SOPInstanceUID for ds in ct_files]
    assert exported.structure_set_sop_uid == files["RTSTRUCT.dcm"].SOPInstanceUID
    assert exported.structure_set_ct_series_uid == exported.ct_series_uid
    assert exported.plan_sop_uid == files["RTPLAN.dcm"].SOPInstanceUID

    other = _save(tmp_path / "doses", {"ct": plain_ct, "result": _result()}, export_ct=False)
    assert other.exported.ct_series_uid is None and other.exported.ct_sop_uids == ()
    assert other.exported.structure_set_sop_uid is None and other.exported.plan_sop_uid is None
    assert other.exported.study_uid != exported.study_uid

    seg = _save(tmp_path / "seg", {"ct": plain_ct, "cst": cst}, structure_format="seg")
    assert seg.exported.ct_series_uid and seg.exported.structure_set_sop_uid is None

    failing = DicomExporter(out)
    failing.exported = exported
    with pytest.raises(FileExistsError):
        failing.save(ct=plain_ct)
    assert failing.exported is None


def test_references_link_unexported_objects_to_the_earlier_export(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    first = _save(tmp_path / "a", {"ct": plain_ct, "cst": cst})
    written = first.exported
    plain_ct.fill_dicom_uids(written.study_uid, written.frame_of_reference_uid)
    ct_files = sorted((tmp_path / "a").glob("CT*.dcm"))

    # Structures without the CT reference the CT series written before ...
    second = _save(
        tmp_path / "b", {"ct": plain_ct, "cst": cst}, export_ct=False, references=written
    )
    struct = pydicom.dcmread(tmp_path / "b" / "RTSTRUCT.dcm")
    series = struct.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
    series = series.RTReferencedSeriesSequence[0]
    assert series.SeriesInstanceUID == written.ct_series_uid
    assert [i.ReferencedSOPInstanceUID for i in series.ContourImageSequence] == [
        _read(p).SOPInstanceUID for p in ct_files
    ]
    assert struct.StudyInstanceUID == written.study_uid
    assert second.exported.ct_series_uid is None
    assert second.exported.structure_set_ct_series_uid == written.ct_series_uid

    # ... and a plan without the structures the RTSTRUCT written before.
    options = {"export_ct": False, "references": written}
    _save(tmp_path / "c", {"ct": plain_ct, "pln": pln, "stf": stf}, **options)
    plan = _read(tmp_path / "c" / "RTPLAN.dcm")
    assert [i.ReferencedSOPInstanceUID for i in plan.ReferencedStructureSetSequence] == [
        written.structure_set_sop_uid
    ]
    assert plan.RTPlanGeometry == "PATIENT"


def test_references_take_precedence_over_the_imported_series(tmp_path):
    ct, cst = load_patient_with_series()
    info = ct.dicom_info
    out = tmp_path / "ct"
    written = _save(out, {"ct": ct, "cst": cst}).exported
    assert written.study_uid == info.study_instance_uid

    _save(tmp_path / "plain", {"ct": ct, "cst": cst}, export_ct=False)
    imported = _series_of(tmp_path / "plain" / "RTSTRUCT.dcm")
    assert imported == info.series_instance_uid

    _save(tmp_path / "ref", {"ct": ct, "cst": cst}, export_ct=False, references=written)
    assert _series_of(tmp_path / "ref" / "RTSTRUCT.dcm") == written.ct_series_uid


def load_patient_with_series():
    from pyRadPlan.io import load_patient

    ct, cst = load_patient(Path(__file__).parent.parent / "data" / "dicom")
    assert ct.dicom_info.series_instance_uid and ct.dicom_info.sop_instance_uids
    return ct, cst


def _series_of(path):
    ref = pydicom.dcmread(path).ReferencedFrameOfReferenceSequence[0]
    return ref.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID


def test_references_of_another_study_or_series_are_not_used(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    written = _save(tmp_path / "a", {"ct": plain_ct, "cst": cst}).exported
    plain_ct.fill_dicom_uids(written.study_uid, written.frame_of_reference_uid)

    def plan_geometry(name, references, **options):
        out = tmp_path / name
        _save(
            out,
            {"ct": plain_ct, "pln": pln, "stf": stf},
            export_ct=False,
            references=references,
            **options,
        )
        return _read(out / "RTPLAN.dcm")

    assert plan_geometry("ok", written).RTPlanGeometry == "PATIENT"
    other_series = replace(written, structure_set_ct_series_uid="9.9.9")
    assert plan_geometry("series", other_series).RTPlanGeometry == "TREATMENT_DEVICE"
    other_study = replace(written, study_uid="9.9.9")
    assert plan_geometry("study", other_study).RTPlanGeometry == "TREATMENT_DEVICE"
    other_frame = replace(written, frame_of_reference_uid="9.9.9")
    assert plan_geometry("frame", other_frame).RTPlanGeometry == "TREATMENT_DEVICE"
    anonymous = plan_geometry("anon", written, anonymize=True)
    assert anonymous.RTPlanGeometry == "TREATMENT_DEVICE"
    assert anonymous.StudyInstanceUID != written.study_uid

    only_struct = DicomReferences(
        study_uid=written.study_uid, frame_of_reference_uid=written.frame_of_reference_uid
    )
    _save(
        tmp_path / "bare",
        {"ct": plain_ct, "cst": cst},
        export_ct=False,
        references=only_struct,
    )
    assert (
        "RTReferencedStudySequence"
        not in (
            pydicom.dcmread(tmp_path / "bare" / "RTSTRUCT.dcm").ReferencedFrameOfReferenceSequence[
                0
            ]
        )
    )


# --------------------------------------------------------------------------
# Adding to folders
# --------------------------------------------------------------------------


def _full_export(patient, ct, folder):
    pln, _, cst, stf = patient
    objects = {
        "ct": ct,
        "cst": cst,
        "pln": pln,
        "stf": stf,
        "result": _result(),
        "results": {"x": _result(2.0)},
    }
    exporter = _save(folder, objects)
    ct.fill_dicom_uids(exporter.exported.study_uid, exporter.exported.frame_of_reference_uid)
    return exporter.exported


def test_an_export_of_the_ct_replaces_the_folder(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    _full_export(patient, plain_ct, out)
    junk = out / "note.txt"
    junk.write_text("keep")
    everything = sorted(p.name for p in out.glob("*.dcm"))

    for objects in ({"ct": plain_ct}, {"cst": cst}, {"ct": plain_ct, "result": _result()}):
        exporter = DicomExporter(out)
        listed = exporter.replaced_files(**objects)
        assert sorted(Path(p).name for p in listed) == everything
        with pytest.raises(FileExistsError, match=f"{len(everything)} DICOM file"):
            exporter.save(**objects)
    assert junk.read_text() == "keep"


def test_structures_without_the_ct_keep_the_ct_series(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    written = _full_export(patient, plain_ct, out)
    before = _files(out)
    ct_files = sorted(name for name, ds in before.items() if ds.Modality == "CT")
    assert ct_files

    refs = DicomReferences(
        study_uid=written.study_uid,
        frame_of_reference_uid=written.frame_of_reference_uid,
        ct_series_uid=written.ct_series_uid,
        ct_sop_uids=written.ct_sop_uids,
    )
    exporter = DicomExporter(out, export_ct=False, references=refs)
    listed = sorted(Path(p).name for p in exporter.replaced_files(ct=plain_ct, cst=cst))
    assert listed == sorted(set(before) - set(ct_files))
    with pytest.raises(FileExistsError):
        exporter.save(ct=plain_ct, cst=cst)
    DicomExporter(out, export_ct=False, references=refs, overwrite=True).save(ct=plain_ct, cst=cst)
    after = _files(out)
    assert sorted(after) == sorted([*ct_files, "RTSTRUCT.dcm"])
    for name in ct_files:
        assert after[name].SOPInstanceUID == before[name].SOPInstanceUID
    struct = pydicom.dcmread(out / "RTSTRUCT.dcm")
    series = struct.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
    assert series.RTReferencedSeriesSequence[0].SeriesInstanceUID == written.ct_series_uid

    stranger = validate_ct(cube_hu=plain_ct.cube_hu)
    with pytest.raises(ForeignDicomFolderError):
        DicomExporter(out, export_ct=False, overwrite=True).save(ct=stranger, cst=cst)


def test_plan_and_doses_are_added_to_a_folder(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    _full_export(patient, plain_ct, out)
    before = _files(out)

    # A quantity that is not in the folder yet does not replace anything.
    rbe = {"rbe_x_dose": _dose(1.1)}
    exporter = DicomExporter(out, export_ct=False)
    assert exporter.replaced_files(ct=plain_ct, result=rbe) == []
    exporter.save(ct=plain_ct, result=rbe)
    after = _files(out)
    assert set(after) == set(before) | {"RTDOSE_rbe_x_dose.dcm"}
    for name, ds in before.items():
        assert after[name].SOPInstanceUID == ds.SOPInstanceUID
    assert after["RTDOSE_rbe_x_dose.dcm"].StudyInstanceUID == before["RTPLAN.dcm"].StudyInstanceUID

    # Replacing a file needs overwrite=True.
    again = DicomExporter(out, export_ct=False)
    listed = again.replaced_files(ct=plain_ct, result=rbe)
    assert [Path(p).name for p in listed] == ["RTDOSE_rbe_x_dose.dcm"]
    with pytest.raises(FileExistsError, match="1 DICOM file"):
        again.save(ct=plain_ct, result=rbe)
    old = after["RTDOSE_rbe_x_dose.dcm"].SOPInstanceUID
    DicomExporter(out, export_ct=False, overwrite=True).save(ct=plain_ct, result=rbe)
    assert _read(out / "RTDOSE_rbe_x_dose.dcm").SOPInstanceUID != old


def test_doses_of_a_replaced_plan_are_removed_with_it(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    _full_export(patient, plain_ct, out)
    before = _files(out)
    old_plan = before["RTPLAN.dcm"].SOPInstanceUID
    assert _plan_references(before["RTDOSE_physical_dose.dcm"]) == [old_plan]
    junk = out / "unreadable.dcm"
    junk.write_bytes(b"not dicom")

    objects = {"ct": plain_ct, "pln": pln, "stf": stf, "results": {"x": _result(3.0)}}
    exporter = DicomExporter(out, export_ct=False)
    listed = sorted(Path(p).name for p in exporter.replaced_files(**objects))
    assert listed == ["RTDOSE_physical_dose.dcm", "RTDOSE_x_physical_dose.dcm", "RTPLAN.dcm"]
    with pytest.raises(FileExistsError, match="3 DICOM file"):
        exporter.save(**objects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        DicomExporter(out, export_ct=False, overwrite=True).save(**objects)
    names = {p.name for p in out.glob("*.dcm")}
    assert names == (set(before) - {"RTDOSE_physical_dose.dcm"}) | {"unreadable.dcm"}
    assert _read(out / "RTPLAN.dcm").SOPInstanceUID != old_plan
    assert junk.read_bytes() == b"not dicom"


def test_the_frame_of_reference_of_an_rtstruct_is_checked(patient, plain_ct, tmp_path):
    out = tmp_path / "out"
    _full_export(patient, plain_ct, out)
    struct_path = out / "RTSTRUCT.dcm"
    struct = pydicom.dcmread(struct_path)
    # As written elsewhere: the frame of reference only in the referenced sequence.
    del struct.FrameOfReferenceUID
    struct.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID = "1.2.3.4"
    struct.save_as(struct_path)

    exporter = DicomExporter(out, export_ct=False, overwrite=True)
    with pytest.raises(ForeignDicomFolderError) as err:
        exporter.save(ct=plain_ct, result=_result())
    assert [Path(p).name for p in err.value.files] == ["RTSTRUCT.dcm"]


def test_removed_instances_are_reported(patient, plain_ct, tmp_path):
    out = tmp_path / "out"
    _full_export(patient, plain_ct, out)
    before = _files(out)
    exporter = DicomExporter(out, export_ct=False, overwrite=True)
    exporter.save(ct=plain_ct, result=_result(3.0))
    assert exporter.exported.removed_sop_uids == (
        before["RTDOSE_physical_dose.dcm"].SOPInstanceUID,
    )
    DicomExporter(out, overwrite=True).save(ct=plain_ct)
    assert exporter.exported.removed_sop_uids  # unchanged report of the earlier save
    fresh = DicomExporter(out, overwrite=True)
    fresh.save(ct=plain_ct)
    assert before["CT_0001.dcm"].SOPInstanceUID not in fresh.exported.removed_sop_uids
    assert len(fresh.exported.removed_sop_uids) == len(list(out.glob("*.dcm")))


def test_adding_to_a_folder_of_another_study_is_refused(patient, plain_ct, tmp_path):
    pln, _, cst, stf = patient
    out = tmp_path / "out"
    written = _full_export(patient, plain_ct, out)
    names = sorted(p.name for p in out.glob("*.dcm"))

    stranger = validate_ct(cube_hu=plain_ct.cube_hu)
    for overwrite in (False, True):
        exporter = DicomExporter(out, export_ct=False, overwrite=overwrite)
        with pytest.raises(ForeignDicomFolderError, match="another study") as err:
            exporter.save(ct=stranger, result=_result())
        assert sorted(Path(p).name for p in err.value.files) == names
        with pytest.raises(ForeignDicomFolderError):
            exporter.replaced_files(ct=stranger, result=_result())
    assert sorted(p.name for p in out.glob("*.dcm")) == names

    # Only the frame of reference differs.
    metadata = {
        "study_instance_uid": written.study_uid,
        "frame_of_reference_uid": "1.2.3.4",
    }
    with pytest.raises(ForeignDicomFolderError):
        DicomExporter(out, export_ct=False, metadata=metadata).save(ct=stranger, result=_result())

    # The same study is fine, and a folder without DICOM files accepts anything.
    DicomExporter(out, export_ct=False, overwrite=True).save(ct=plain_ct, result=_result())
    DicomExporter(tmp_path / "empty", export_ct=False).save(ct=stranger, result=_result())
