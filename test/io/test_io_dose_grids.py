"""The grid of the doses an export writes and an import keeps."""

import logging
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from pyRadPlan.core import grid_of_image, resample_image
from pyRadPlan.ct import validate_ct
from pyRadPlan.io import save_data
from pyRadPlan.io.base import EXPORT_GRIDS, check_export_grid
from pyRadPlan.io.dicom import DicomExporter, DicomImporter
from pyRadPlan.io.dicom._import_dose import import_dose
from pyRadPlan.io.npz import NpzImporter
from pyRadPlan.io.dicom._importer import _axis_aligned, _place_dose
from pyRadPlan.result import validate_result

CT_SIZE = (14, 12, 10)  # (x, y, z)
CT_SPACING = (3.0, 3.0, 3.0)
CT_ORIGIN = (-20.0, -18.0, -15.0)
DOSE_SIZE = (6, 6, 5)
DOSE_SPACING = (6.0, 6.0, 6.0)
DOSE_ORIGIN = (-14.0, -12.0, -9.0)


@pytest.fixture(scope="module")
def ct():
    image = sitk.Image(list(CT_SIZE), sitk.sitkFloat32)
    image.SetSpacing(CT_SPACING)
    image.SetOrigin(CT_ORIGIN)
    return validate_ct(cube_hu=image)


def _dose_image(seed=0, scale=1.0):
    values = (np.random.default_rng(seed).random(DOSE_SIZE[::-1]) + 0.2) * scale
    image = sitk.GetImageFromArray(values.astype(np.float32))
    image.SetSpacing(DOSE_SPACING)
    image.SetOrigin(DOSE_ORIGIN)
    return image


@pytest.fixture(scope="module")
def cropped(ct):
    """A result on a dose grid that is coarser and smaller than the CT grid."""
    quantities = {
        "physical_dose": _dose_image(0),
        "physical_dose_beam": [_dose_image(1), _dose_image(2)],
        "rbe_x_dose": _dose_image(3, 1.1),
    }
    return validate_result({**quantities, "ct_grid": grid_of_image(ct.cube_hu)})


@pytest.fixture(scope="module")
def on_ct(ct, cropped):
    """The same result stored on the CT grid."""
    return cropped.to_grid(grid_of_image(ct.cube_hu))


def _read(path):
    return import_dose(path)


def _on(image, reference):
    return resample_image(
        image, interpolator=sitk.sitkNearestNeighbor, target_image=reference, extrapolate=0
    )


def _same_geometry(a, b):
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing())
        and np.allclose(a.GetOrigin(), b.GetOrigin())
    )


def test_the_grids_of_an_export():
    assert EXPORT_GRIDS == ("dose", "ct")
    assert check_export_grid("ct") == "ct"
    with pytest.raises(ValueError, match="grid must be one of"):
        check_export_grid("both")


def test_the_result_fixture_is_on_the_dose_grid(cropped, on_ct, ct):
    assert not cropped.is_on_ct_grid and cropped.grid_mode == "dose_grid"
    assert on_ct.is_on_ct_grid and _same_geometry(on_ct["physical_dose"].values, ct.cube_hu)


# --------------------------------------------------------------------------
# DICOM
# --------------------------------------------------------------------------


def test_dicom_writes_the_dose_grid_by_default(cropped, tmp_path):
    DicomExporter(tmp_path / "out").save(result=cropped)
    dose = _read(tmp_path / "out" / "RTDOSE_physical_dose.dcm")
    stored = cropped["physical_dose"].values
    assert _same_geometry(dose, stored)
    values = sitk.GetArrayFromImage(stored)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(dose), values, rtol=0, atol=values.max() / 65535
    )


def test_dicom_writes_the_ct_grid_on_request(cropped, ct, tmp_path):
    out = tmp_path / "out"
    DicomExporter(out, grid="ct").save(result=cropped)
    dose = _read(out / "RTDOSE_physical_dose.dcm")
    assert np.allclose(dose.GetSpacing(), CT_SPACING)

    expected = cropped.ct_quantity("physical_dose").values
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(_on(dose, expected)),
        sitk.GetArrayFromImage(expected),
        rtol=0,
        atol=float(sitk.GetArrayFromImage(expected).max()) / 65535,
    )


def test_dicom_per_beam_doses_follow_the_grid(cropped, tmp_path):
    for grid, spacing in (("dose", DOSE_SPACING), ("ct", CT_SPACING)):
        out = tmp_path / grid
        DicomExporter(out, grid=grid, per_beam_doses=True).save(result=cropped)
        for beam in (1, 2):
            dose = _read(out / f"RTDOSE_physical_dose_beam{beam}.dcm")
            assert np.allclose(dose.GetSpacing(), spacing)
    expected = cropped.ct_quantity("physical_dose", beam=1).values
    dose = _read(tmp_path / "ct" / "RTDOSE_physical_dose_beam2.dcm")
    reference = sitk.GetArrayFromImage(_on(dose, expected))
    assert reference.max() > 0
    assert not np.allclose(reference, sitk.GetArrayFromImage(expected))


def test_dicom_result_on_the_ct_grid_is_written_there_either_way(on_ct, ct, tmp_path):
    for grid in ("dose", "ct"):
        out = tmp_path / grid
        DicomExporter(out, grid=grid).save(result=on_ct)
        dose = _read(out / "RTDOSE_physical_dose.dcm")
        assert np.allclose(dose.GetSpacing(), CT_SPACING)


def test_dicom_both_picks_the_matching_copy(cropped, ct, tmp_path):
    copy = cropped.ct_quantity("physical_dose")
    marked = copy.model_copy(update={"values": copy.values * 2.0})
    both = cropped.model_copy(update={"ct_quantities": {"physical_dose": marked}})
    assert both.grid_mode == "both"

    for grid, spacing in (("dose", DOSE_SPACING), ("ct", CT_SPACING)):
        out = tmp_path / grid
        DicomExporter(out, grid=grid).save(result=both)
        assert np.allclose(_read(out / "RTDOSE_physical_dose.dcm").GetSpacing(), spacing)

    ct_file = _read(tmp_path / "ct" / "RTDOSE_physical_dose.dcm")
    peak = float(sitk.GetArrayFromImage(marked.values).max())
    assert float(sitk.GetArrayFromImage(ct_file).max()) == pytest.approx(peak, rel=1e-3)


def test_dicom_rejects_an_unknown_grid(tmp_path):
    with pytest.raises(ValueError, match="grid must be one of"):
        DicomExporter(tmp_path / "out", grid="both")


def test_dicom_through_save_data(cropped, tmp_path):
    save_data(
        file_name=str(tmp_path / "ct"),
        format="dicom",
        result=cropped,
        exporter_options={"grid": "ct"},
    )
    save_data(file_name=str(tmp_path / "dose"), format="dicom", result=cropped)
    assert np.allclose(
        _read(tmp_path / "ct" / "RTDOSE_physical_dose.dcm").GetSpacing(), CT_SPACING
    )
    assert np.allclose(
        _read(tmp_path / "dose" / "RTDOSE_physical_dose.dcm").GetSpacing(), DOSE_SPACING
    )


def test_a_dose_image_is_written_as_it_is(cropped, tmp_path):
    image = cropped["physical_dose"].values
    DicomExporter(tmp_path / "out", grid="ct").save(dose=image)
    assert _same_geometry(_read(tmp_path / "out" / "RTDOSE.dcm"), image)


def test_dvh_follows_the_exported_grid(ct, cropped, tmp_path):
    from pyRadPlan.cst import validate_cst, validate_voi

    mask = np.zeros(CT_SIZE[::-1], dtype=np.uint8)
    mask[3:8, 3:9, 4:10] = 1
    cst = validate_cst([validate_voi(name="PTV", voi_type="TARGET", mask=mask, ct_image=ct)], ct)
    for grid, spacing in (("dose", DOSE_SPACING), ("ct", CT_SPACING)):
        out = tmp_path / grid
        DicomExporter(out, grid=grid, dvh=True).save(ct=ct, cst=cst, result=cropped)
        ds = pydicom.dcmread(out / "RTDOSE_physical_dose.dcm")
        assert len(ds.DVHSequence) == 1
        total = float(ds.DVHSequence[0].DVHData[1])
        voxels = total / (np.prod(spacing) / 1000.0)
        assert voxels > 0 and voxels == pytest.approx(round(voxels), abs=1e-3)


# --------------------------------------------------------------------------
# NIfTI, NRRD, MetaImage, NumPy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("extension", [".nii.gz", ".nrrd", ".mha"])
def test_image_formats_write_the_dose_grid_by_default(cropped, tmp_path, extension):
    path = tmp_path / f"dose{extension}"
    save_data(file_name=str(path), result=cropped)
    dose = sitk.ReadImage(str(path))
    stored = cropped["physical_dose"].values
    assert _same_geometry(dose, stored)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(dose), sitk.GetArrayFromImage(stored), rtol=1e-6
    )


@pytest.mark.parametrize("extension", [".nii.gz", ".nrrd", ".mha"])
def test_image_formats_write_the_ct_grid_on_request(cropped, ct, tmp_path, extension):
    path = tmp_path / f"dose{extension}"
    save_data(file_name=str(path), result=cropped, exporter_options={"grid": "ct"})
    dose = sitk.ReadImage(str(path))
    expected = cropped.ct_quantity("physical_dose").values
    assert _same_geometry(dose, ct.cube_hu)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(dose), sitk.GetArrayFromImage(expected), rtol=1e-6, atol=1e-7
    )
    assert float(sitk.GetArrayFromImage(dose).min()) == 0.0


def test_image_formats_write_a_ct_grid_result_as_it_is(on_ct, ct, tmp_path):
    for grid in ("dose", "ct"):
        path = tmp_path / f"{grid}.nii.gz"
        save_data(file_name=str(path), result=on_ct, exporter_options={"grid": grid})
        assert _same_geometry(sitk.ReadImage(str(path)), ct.cube_hu)


def test_image_directory_export_takes_the_grid(cropped, ct, tmp_path):
    save_data(
        file_name=str(tmp_path / "patient"),
        format="nrrd",
        ct=ct,
        result=cropped,
        exporter_options={"grid": "ct"},
    )
    assert _same_geometry(sitk.ReadImage(str(tmp_path / "patient" / "dose.nrrd")), ct.cube_hu)
    save_data(file_name=str(tmp_path / "other"), format="nrrd", ct=ct, result=cropped)
    assert _same_geometry(
        sitk.ReadImage(str(tmp_path / "other" / "dose.nrrd")), cropped["physical_dose"].values
    )


@pytest.mark.parametrize("extension", [".nii.gz", ".nrrd", ".mha", ".npz"])
def test_the_grid_is_checked(cropped, tmp_path, extension):
    with pytest.raises(ValueError, match="grid must be one of"):
        save_data(
            file_name=str(tmp_path / f"dose{extension}"),
            result=cropped,
            exporter_options={"grid": "both"},
        )


def test_npz_writes_the_dose_grid_by_default_and_the_ct_grid_on_request(cropped, ct, tmp_path):
    save_data(file_name=str(tmp_path / "dose.npz"), result=cropped)
    save_data(file_name=str(tmp_path / "ct.npz"), result=cropped, exporter_options={"grid": "ct"})
    dose = NpzImporter(tmp_path / "dose.npz").load_dose()
    on_ct_grid = NpzImporter(tmp_path / "ct.npz").load_dose()
    assert _same_geometry(dose, cropped["physical_dose"].values)
    assert _same_geometry(on_ct_grid, ct.cube_hu)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(on_ct_grid),
        sitk.GetArrayFromImage(cropped.ct_quantity("physical_dose").values),
        atol=1e-6,
    )


# --------------------------------------------------------------------------
# Import: the grid of a dose
# --------------------------------------------------------------------------


def _aligned(spacing=(6.0, 6.0, 6.0), origin=(-14.0, -12.0, -9.0), size=DOSE_SIZE):
    image = sitk.Image(list(size), sitk.sitkFloat32)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image + 1.0


def test_an_aligned_dose_keeps_its_own_grid(ct):
    dose = _aligned()
    placed = _place_dose(dose, ct, "own")
    assert placed is dose


def test_an_aligned_dose_can_be_placed_on_the_ct_grid(ct):
    placed = _place_dose(_aligned(), ct, "ct")
    assert _same_geometry(placed, ct.cube_hu)
    inside = sitk.GetArrayFromImage(placed)
    assert inside.min() == 0.0 and inside.max() == pytest.approx(1.0)


def test_the_default_places_the_dose_on_the_ct_grid(ct):
    assert _same_geometry(_place_dose(_aligned(), ct), ct.cube_hu)


def test_an_unknown_import_grid_is_refused(ct):
    with pytest.raises(ValueError, match="grid must be one of"):
        _place_dose(_aligned(), ct, "dose")


def test_a_dose_on_the_ct_grid_stays_there_either_way(ct):
    dose = sitk.Image(ct.cube_hu) + 1.0
    assert _same_geometry(_place_dose(dose, ct, "own"), ct.cube_hu)
    assert _same_geometry(_place_dose(dose, ct, "ct"), ct.cube_hu)


def test_a_flipped_dose_keeps_every_voxel_in_place(ct):
    values = np.random.default_rng(5).random(DOSE_SIZE[::-1]).astype(np.float32)
    dose = sitk.GetImageFromArray(values)
    dose.SetSpacing(DOSE_SPACING)
    dose.SetOrigin(DOSE_ORIGIN)
    flipped_origin = dose.TransformIndexToPhysicalPoint((0, 0, DOSE_SIZE[2] - 1))
    flipped = sitk.GetImageFromArray(values[::-1].copy())
    flipped.SetSpacing(DOSE_SPACING)
    flipped.SetOrigin(flipped_origin)
    flipped.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, -1))

    placed = _place_dose(flipped, ct, "own")
    assert placed.GetDirection() == ct.cube_hu.GetDirection()
    for index in [(0, 0, 0), (3, 2, 4), (5, 5, 1)]:
        point = placed.TransformIndexToPhysicalPoint(index)
        assert placed[index] == pytest.approx(
            flipped[flipped.TransformPhysicalPointToIndex(point)]
        )
    assert _same_geometry(placed, dose)


def test_a_rotated_dose_is_resampled_onto_the_ct_grid(ct, caplog):
    dose = _aligned()
    dose.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    assert _axis_aligned(dose, ct.cube_hu) is None
    with caplog.at_level(logging.INFO, logger="pyRadPlan.io.dicom._importer"):
        placed = _place_dose(dose, ct, "own")
    assert _same_geometry(placed, ct.cube_hu)
    assert any("rotated against the CT" in record.getMessage() for record in caplog.records)


def test_a_slightly_oblique_dose_is_resampled_onto_the_ct_grid(ct):
    dose = _aligned()
    angle = np.deg2rad(5.0)
    dose.SetDirection(
        (np.cos(angle), np.sin(angle), 0.0, -np.sin(angle), np.cos(angle), 0.0, 0.0, 0.0, 1.0)
    )
    assert _same_geometry(_place_dose(dose, ct, "own"), ct.cube_hu)


# --------------------------------------------------------------------------
# Import: an RTDOSE file
# --------------------------------------------------------------------------


@pytest.fixture
def rtdose(cropped, tmp_path):
    """An RTDOSE file on a coarse, cropped grid (as written by a planning system)."""
    DicomExporter(tmp_path / "rtdose").save(result=cropped)
    return str(tmp_path / "rtdose" / "RTDOSE_physical_dose.dcm")


def test_an_rtdose_is_kept_on_its_own_grid(rtdose, ct):
    importer = DicomImporter(Path(rtdose).parent)
    own = importer.load_dose(rtdose, ct=ct, grid="own")
    on_ct_grid = importer.load_dose(rtdose, ct=ct, grid="ct")
    raw = import_dose(rtdose)
    assert _same_geometry(own, raw) and own.GetSize() != tuple(CT_SIZE)
    assert _same_geometry(on_ct_grid, ct.cube_hu)
    assert float(sitk.GetArrayFromImage(own).max()) == float(sitk.GetArrayFromImage(raw).max())


def test_an_rtdose_is_placed_on_the_ct_grid_by_default(rtdose, ct):
    importer = DicomImporter(Path(rtdose).parent)
    assert _same_geometry(importer.load_dose(rtdose, ct=ct), ct.cube_hu)


def test_an_unknown_dicom_grid_is_refused(rtdose, ct):
    with pytest.raises(ValueError, match="grid must be one of"):
        DicomImporter(Path(rtdose).parent).load_dose(rtdose, ct=ct, grid="dose")
