"""The browser's DICOM folder upload: ``data.scan_dicom`` / ``data.import_dicom``."""

import io
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from pyRadPlan import load_tg119, save_data


@pytest.fixture(scope="module")
def dicom_files(tmp_path_factory):
    """A TG119 export (CT, RTSTRUCT, RTDOSE) as ``(relative name, bytes)`` pairs."""
    ct, cst = load_tg119()
    dose = sitk.Cast(sitk.Image(ct.cube_hu.GetSize(), sitk.sitkFloat32), sitk.sitkFloat32)
    dose.CopyInformation(ct.cube_hu)
    arr = np.zeros(sitk.GetArrayViewFromImage(dose).shape, np.float32)
    arr[60:70, 70:90, 70:90] = 2.0
    dose = sitk.GetImageFromArray(arr)
    dose.CopyInformation(ct.cube_hu)
    folder = tmp_path_factory.mktemp("dicom")
    save_data(file_name=folder, format="dcm", ct=ct, cst=cst, dose=dose)
    files = [(f"patient/{p.name}", p.read_bytes()) for p in sorted(Path(folder).iterdir())]
    files.append(("patient/README.txt", b"not DICOM"))
    return files, [v.name for v in cst.vois]


def _upload(files):
    params = {
        "files": [{"name": name, "data": {"$array": i}} for i, (name, _) in enumerate(files)]
    }
    return params, [data for _, data in files]


def test_scan_then_import(client, dicom_files):
    files, names = dicom_files
    params, buffers = _upload(files)
    catalog = client.ok("data.scan_dicom", params, buffers=buffers)["result"]
    assert [s["num_slices"] for s in catalog["series"]] == [129]
    assert [s["file"] for s in catalog["structs"]] == ["RTSTRUCT.dcm"]
    assert sorted(catalog["structs"][0]["structure_names"]) == sorted(names)
    assert [d["file"] for d in catalog["doses"]] == ["RTDOSE.dcm"]
    upload = client.manager.get(client.session)._dicom_upload
    assert upload is not None
    state = client.ok(
        "data.import_dicom",
        {
            "series_uid": catalog["series"][0]["series_uid"],
            "struct_file": "RTSTRUCT.dcm",
            "load_dose": True,
            "dose_file": None,
        },
    )["result"]
    assert state["has"]["ct"] and state["has"]["cst"]
    assert state["results"]["names"] == ["imported"]
    assert state["ct"]["shape"] == [129, 167, 167]
    assert sorted(s["name"] for s in state["structures"]) == sorted(names)
    assert not Path(upload.directory).exists()
    assert client.manager.get(client.session)._dicom_upload is None


def test_import_ct_only(client, dicom_files):
    params, buffers = _upload(dicom_files[0])
    client.ok("data.scan_dicom", params, buffers=buffers)
    state = client.ok("data.import_dicom", {"struct_file": None, "load_dose": False})["result"]
    assert state["has"]["ct"] and not state["has"]["cst"]
    assert not state["results"]["names"]


def test_discard_and_close_delete_the_upload(client, dicom_files):
    params, buffers = _upload(dicom_files[0])
    client.ok("data.scan_dicom", params, buffers=buffers)
    upload = client.manager.get(client.session)._dicom_upload
    client.ok("data.discard_dicom")
    assert not Path(upload.directory).exists()
    response = client.call("data.import_dicom", {})
    assert response["error"]["code"] == "no_dicom_upload"

    client.ok("data.scan_dicom", params, buffers=buffers)
    upload = client.manager.get(client.session)._dicom_upload
    client.ok("session.close")
    assert not Path(upload.directory).exists()


def test_scan_without_dicom_and_unknown_files(client, dicom_files):
    params, buffers = _upload([("notes.txt", b"hello")])
    response = client.call("data.scan_dicom", params, buffers=buffers)
    assert response["error"]["code"] == "no_dicom"

    params, buffers = _upload(dicom_files[0])
    client.ok("data.scan_dicom", params, buffers=buffers)
    response = client.call("data.import_dicom", {"struct_file": "../etc/passwd"})
    assert not response["ok"] and response["error"]["type"] == "ValueError"


def test_duplicate_names_are_kept_apart():
    from pyRadPlan.app._io import _upload_file_names

    assert _upload_file_names(["a/x.dcm", "b/x.dcm", "X.dcm", "..", "c\\y.dcm"]) == [
        "x.dcm",
        "x_2.dcm",
        "X_3.dcm",
        "upload",
        "y.dcm",
    ]


def test_compressed_ct_without_decoder_is_a_precondition(client, dicom_files, monkeypatch):
    """Without the 'dicom-codecs' extra a compressed CT gives a warning with what to install."""
    import pydicom.pixels
    from pydicom.encaps import encapsulate
    from pydicom.uid import JPEGLosslessSV1, RLELossless

    files = []
    for name, data in dicom_files[0]:
        if Path(name).name.startswith("CT"):
            ds = pydicom.dcmread(io.BytesIO(data))
            ds.file_meta.TransferSyntaxUID = JPEGLosslessSV1
            ds.PixelData = encapsulate([b"\xff\xd8\xff\xc3 not a JPEG \xff\xd9"])
            ds["PixelData"].VR = "OB"
            buffer = io.BytesIO()
            ds.save_as(buffer)
            data = buffer.getvalue()
        files.append((name, data))
    original = pydicom.pixels.get_decoder

    class NoDecoder:
        is_available = False

    monkeypatch.setattr(
        pydicom.pixels,
        "get_decoder",
        lambda uid: NoDecoder() if uid.is_compressed and uid != RLELossless else original(uid),
    )
    params, buffers = _upload(files)
    client.ok("data.scan_dicom", params, buffers=buffers)
    response = client.call("data.import_dicom", {"struct_file": "RTSTRUCT.dcm"})
    assert response["error"]["code"] == "dicom_decoder_missing"
    assert "pyRadPlan[dicom-codecs]" in response["error"]["message"]
    assert client.manager.get(client.session)._dicom_upload is None
