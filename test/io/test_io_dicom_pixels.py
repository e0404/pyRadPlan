"""The pydicom pixel reader of the DICOM import against SimpleITK's GDCM reader."""

import os
import sys
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLosslessSV1, RLELossless, generate_uid

from pyRadPlan.io.dicom import DicomDecoderMissingError
from pyRadPlan.io.dicom._pixels import (
    even_slice_positions,
    read_dose,
    read_series,
    sort_slices,
)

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
    # GDCM joins folder and file with "/" on Windows too; compare the files, not the spelling.
    normalized = [os.path.normpath(f) for f in expected]
    assert [os.path.normpath(f) for f in sort_slices(sorted(files))] == normalized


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


@pytest.mark.parametrize("reverse", [False, True])
def test_uneven_slices_are_interpolated(tmp_path, reverse):
    old = np.array([0, 2.5, 5, 10, 15, 20])
    files = sort_slices([str(f) for f in _write_series(tmp_path, z_positions=old)])
    slices = np.stack([sitk.GetArrayFromImage(read_series([f]))[0] for f in files])
    if reverse:
        files.reverse()
    with pytest.warns(UserWarning, match="Uneven slice spacing.*to 9 every 2.5 mm"):
        image = read_series(files)

    assert image.GetSpacing()[2] == pytest.approx(2.5)
    values = sitk.GetArrayFromImage(image)
    normal = np.array(DIRECTION[2::3])
    for k in range(9):
        # Where a voxel is in space decides its value, whatever the order of the slices
        z = np.dot(np.array(image.TransformIndexToPhysicalPoint((0, 0, k))), normal) + 7.5
        upper = max(int(np.searchsorted(old, z - 1e-4)), 1)
        w = (z - old[upper - 1]) / (old[upper] - old[upper - 1])
        expected = (1 - w) * slices[upper - 1] + w * slices[upper]
        np.testing.assert_allclose(values[k], expected, atol=5e-2)


@pytest.mark.parametrize(
    ("positions", "expected"),
    [
        ([0, 3, 6, 9], None),
        ([0, 1.2, 2.5, 3.7, 5.0], None),  # rounded to 0.1 mm
        ([0, 3], None),
        ([0, 5, 10, 13, 16, 19, 24, 29], np.arange(1, 29, 3)),
        ([0, 3, 6, 12, 15, 18], np.arange(0, 19, 3)),  # a slice is missing
        ([0, 3, 6, 6.5, 9, 12, 15, 18, 21, 24, 27, 30], np.arange(0, 31, 3)),  # an extra one
        ([0, 3, 3, 6, 9], np.arange(0, 10, 3)),  # a slice twice
        ([0, 0.1, 0.2, 0.3, 0.5], np.arange(6) / 10),
    ],
)
def test_even_slice_positions(positions, expected):
    even = even_slice_positions(np.array(positions, dtype=float))
    if expected is None:
        assert even is None
    else:
        np.testing.assert_allclose(even, expected, atol=1e-6)


def test_uneven_dose_frames_are_interpolated(tmp_path):
    ds = pydicom.dcmread(sorted(DICOM_DIR.glob("RTDose_*.dcm"))[0])
    frames = ds.pixel_array[:4]
    ds.PixelData = frames.tobytes()
    ds.NumberOfFrames = 4
    ds.GridFrameOffsetVector = [0, 2, 4, 8]
    path = tmp_path / "dose.dcm"
    ds.save_as(path)
    with pytest.warns(UserWarning, match="Uneven dose frame spacing"):
        dose = read_dose(str(path))
    assert dose.GetSize()[2] == 5 and dose.GetSpacing()[2] == pytest.approx(2)
    values = sitk.GetArrayFromImage(dose)
    scaled = frames * float(ds.DoseGridScaling)
    np.testing.assert_allclose(values[[0, 1, 2, 4]], scaled, rtol=1e-5)
    np.testing.assert_allclose(values[3], scaled[2:].mean(axis=0), rtol=1e-5)


@pytest.mark.parametrize("path", sorted(DICOM_DIR.glob("RTDose_*.dcm")), ids=lambda p: p.name)
def test_read_dose_matches_simpleitk(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    expected = sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)
    scaling = float(getattr(ds, "DoseGridScaling", 1.0))
    if scaling != 1.0:
        expected = expected * scaling
    _assert_same(expected, read_dose(str(path)))


def _fake_jpeg(source, target) -> str:
    """Copy *source* with JPEG Lossless syntax and undecodable pixel data."""
    ds = pydicom.dcmread(source)
    ds.file_meta.TransferSyntaxUID = JPEGLosslessSV1
    ds.PixelData = encapsulate([b"\xff\xd8\xff\xc3 not a JPEG \xff\xd9"])
    ds["PixelData"].VR = "OB"
    ds.save_as(target)
    return str(target)


class _NoDecoder:
    is_available = False


@pytest.fixture
def no_decoder(monkeypatch):
    """Pretend no pixel data plugin is installed (as without the 'dicom-codecs' extra)."""
    import pydicom.pixels

    original = pydicom.pixels.get_decoder

    def get_decoder(uid):
        needs_plugin = uid.is_compressed and uid != RLELossless
        return _NoDecoder() if needs_plugin else original(uid)

    monkeypatch.setattr(pydicom.pixels, "get_decoder", get_decoder)


def test_missing_decoder_names_the_extra(series, tmp_path, no_decoder):
    path = _fake_jpeg(series[0], tmp_path / "jpeg.dcm")
    with pytest.raises(
        DicomDecoderMissingError, match=r"pyRadPlan\[dicom-codecs\].*gdcmconv --raw"
    ):
        read_series([path])


def test_missing_decoder_in_the_browser_points_to_the_desktop(
    series, tmp_path, no_decoder, monkeypatch
):
    path = _fake_jpeg(series[0], tmp_path / "jpeg.dcm")
    monkeypatch.setattr(sys, "platform", "emscripten")
    with pytest.raises(DicomDecoderMissingError, match="web version.*desktop version") as err:
        read_series([path])
    assert "pip install" not in str(err.value)


def test_uncompressed_and_rle_need_no_decoder(series, tmp_path, no_decoder):
    files = sort_slices([str(f) for f in series])
    ds = pydicom.dcmread(files[0])
    ds.compress(RLELossless)
    ds.save_as(tmp_path / "rle.dcm")
    read_series(files)
    read_series([str(tmp_path / "rle.dcm")])


@pytest.mark.parametrize(
    "syntax", ["JPEGLosslessProcess14_1", "JPEGLSLossless", "JPEG2000Lossless"]
)
def test_compressed_series_with_gdcm(series, tmp_path, syntax):
    """With the 'dicom-codecs' extra (python-gdcm), compressed series read like uncompressed ones."""
    gdcm = pytest.importorskip("gdcm")
    files = sort_slices([str(f) for f in series])
    compressed = []
    for i, path in enumerate(files):
        reader = gdcm.ImageReader()
        reader.SetFileName(path)
        assert reader.Read()
        change = gdcm.ImageChangeTransferSyntax()
        change.SetTransferSyntax(gdcm.TransferSyntax(getattr(gdcm.TransferSyntax, syntax)))
        change.SetInput(reader.GetImage())
        assert change.Change()
        writer = gdcm.ImageWriter()
        writer.SetFile(reader.GetFile())
        writer.SetImage(change.GetOutput())
        target = tmp_path / f"{i}.dcm"
        writer.SetFileName(str(target))
        assert writer.Write()
        compressed.append(str(target))
    assert pydicom.dcmread(compressed[0]).file_meta.TransferSyntaxUID.is_compressed
    _assert_same(read_series(files), read_series(compressed))


def test_multiframe_ct_is_refused(series, tmp_path):
    ds = pydicom.dcmread(series[0])
    ds.NumberOfFrames = 2
    target = tmp_path / "multi.dcm"
    ds.save_as(target)
    with pytest.raises(NotImplementedError, match="multi-frame"):
        read_series([str(target)])
