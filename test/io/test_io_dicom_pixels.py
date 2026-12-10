"""The pydicom pixel reader of the DICOM import against SimpleITK's GDCM reader."""

from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLosslessSV1, RLELossless, generate_uid

from pyRadPlan.io.dicom._pixels import read_dose, read_series, sort_slices

DICOM_DIR = Path(__file__).resolve().parents[1] / "data" / "dicom"
ANGLE = np.deg2rad(10.0)
DIRECTION = (np.cos(ANGLE), -np.sin(ANGLE), 0.0, np.sin(ANGLE), np.cos(ANGLE), 0.0, 0, 0, 1)


def _write_series(folder: Path, slope=None, intercept=None, z_positions=None) -> list[Path]:
    """Write an oblique int16 CT series with SimpleITK, files named in shuffled order."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 3000, size=(6, 10, 12), dtype=np.int16)
    z_positions = z_positions if z_positions is not None else [2.5 * z for z in range(6)]
    series_uid = generate_uid()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    order = rng.permutation(len(z_positions))
    paths = []
    for z, dz in enumerate(z_positions):
        img = sitk.GetImageFromArray(arr[z : z + 1])
        img.SetSpacing((1.5, 1.2, 2.5))
        img.SetDirection(DIRECTION)
        origin = np.array((-20.0, 15.0, -7.5)) + dz * np.array(DIRECTION[2::3])
        img.SetOrigin(tuple(origin))
        tags = {
            "0008|0060": "CT",
            "0008|0018": generate_uid(),
            "0020|000e": series_uid,
            "0020|0013": str(z + 1),
            "0020|0032": "\\".join(f"{v:.6f}" for v in origin),
            "0020|0037": "\\".join(f"{v:.6f}" for v in DIRECTION[0:7:3] + DIRECTION[1:8:3]),
            "0028|1052": "-1024",
            "0028|1053": "1",
        }
        for key, value in tags.items():
            img.SetMetaData(key, value)
        path = folder / f"slice_{order[z]:02d}.dcm"
        writer.SetFileName(str(path))
        writer.Execute(img)
        if slope is not None:
            # SimpleITK writes integer rescale values only.
            ds = pydicom.dcmread(path)
            ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
            ds.save_as(path)
        paths.append(path)
    return paths


def _sitk_series(files) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(f) for f in files])
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def _assert_same(expected: sitk.Image, actual: sitk.Image) -> None:
    assert actual.GetSize() == expected.GetSize()
    np.testing.assert_allclose(actual.GetOrigin(), expected.GetOrigin(), atol=1e-4)
    np.testing.assert_allclose(actual.GetSpacing(), expected.GetSpacing(), atol=1e-6)
    np.testing.assert_allclose(actual.GetDirection(), expected.GetDirection(), atol=1e-6)
    assert actual.GetPixelID() == sitk.sitkFloat32
    np.testing.assert_array_equal(sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected))


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    return _write_series(tmp_path_factory.mktemp("ct"))


def test_sort_slices_matches_gdcm(series):
    files = [str(f) for f in series]
    expected = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(Path(files[0]).parent))
    assert tuple(sort_slices(sorted(files))) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_read_series_matches_simpleitk(series, reverse):
    files = sort_slices([str(f) for f in series])
    if reverse:
        files.reverse()
    seen = []
    image = read_series(files, on_slice=seen.append)
    assert seen == list(range(1, len(files) + 1))
    _assert_same(_sitk_series(files), image)


def test_read_series_with_fractional_rescale(tmp_path):
    files = sort_slices([str(f) for f in _write_series(tmp_path, "0.5", "-1000.25")])
    _assert_same(_sitk_series(files), read_series(files))


def test_read_rle_compressed_series(series, tmp_path):
    files = sort_slices([str(f) for f in series])
    compressed = []
    for i, path in enumerate(files):
        ds = pydicom.dcmread(path)
        ds.compress(RLELossless)
        target = tmp_path / f"rle_{i}.dcm"
        ds.save_as(target)
        compressed.append(str(target))
    _assert_same(read_series(files), read_series(compressed))


def test_uneven_spacing_warns_and_uses_the_mean(tmp_path):
    files = sort_slices(
        [str(f) for f in _write_series(tmp_path, z_positions=[0, 2.5, 5, 7.5, 10, 13])]
    )
    with pytest.warns(UserWarning, match="Uneven slice spacing"):
        image = read_series(files)
    assert image.GetSpacing()[2] == pytest.approx(13 / 5)


@pytest.mark.parametrize("path", sorted(DICOM_DIR.glob("RTDose_*.dcm")), ids=lambda p: p.name)
def test_read_dose_matches_simpleitk(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    expected = sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)
    scaling = float(getattr(ds, "DoseGridScaling", 1.0))
    if scaling != 1.0:
        expected = expected * scaling
    _assert_same(expected, read_dose(str(path)))


def test_compressed_data_without_decoder_names_the_way_out(series, tmp_path):
    ds = pydicom.dcmread(series[0])
    ds.file_meta.TransferSyntaxUID = JPEGLosslessSV1
    ds.PixelData = encapsulate([b"\xff\xd8\xff\xc3 not a JPEG \xff\xd9"])
    ds["PixelData"].VR = "OB"
    target = tmp_path / "jpeg.dcm"
    ds.save_as(target)
    with pytest.raises(RuntimeError, match="gdcmconv --raw"):
        read_series([str(target)])


def test_multiframe_ct_is_refused(series, tmp_path):
    ds = pydicom.dcmread(series[0])
    ds.NumberOfFrames = 2
    target = tmp_path / "multi.dcm"
    ds.save_as(target)
    with pytest.raises(NotImplementedError, match="multi-frame"):
        read_series([str(target)])
