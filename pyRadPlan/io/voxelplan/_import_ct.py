"""Conversion of Voxelplan image series and plan cubes to pyRadPlan CTs."""

import logging
from typing import Optional

import numpy as np

from pyRadPlan.ct import CT, validate_ct

from . import _geometry as geo
from ._readers import read_cube_attrs, read_cube_h5, read_ct_raw, read_dif, read_raw_cube

logger = logging.getLogger(__name__)


def _validated(image, dicom_info: Optional[dict]) -> CT:
    kwargs = {"cube_hu": image}
    if dicom_info:
        kwargs["dicom_info"] = dicom_info
    return validate_ct(**kwargs)


def dicom_info_from_series(hed: dict, xml: Optional[dict], patient_position: str) -> dict:
    """Patient and series attributes of a series for :class:`~pyRadPlan.ct.DicomInfo`."""
    info: dict = {"patient_position": patient_position}
    patient_name = str(hed.get("patient_name", "")).strip()
    if xml is not None:
        last, first = xml.get("last_name"), xml.get("first_name")
        patient_name = ", ".join(n for n in (last, first) if n) or patient_name
        info.update(
            patient_id=xml.get("patient_id"),
            patient_birth_date=xml.get("birth_date"),
            patient_sex=xml.get("sex"),
            study_id=xml.get("study_id"),
            frame_of_reference_uid=xml.get("frame_of_reference_uid"),
            series_instance_uid=xml.get("dicom_id"),
        )
    info["patient_name"] = patient_name or None
    if hed.get("created_by"):
        info["manufacturer"] = str(hed["created_by"]).strip()
    return {k: v for k, v in info.items() if v is not None}


def ct_from_series(
    ctx_path, hed: dict, offset: np.ndarray, dicom_info: Optional[dict] = None
) -> CT:
    """Build the CT of an image series from its ``.ctx`` (HU) and header."""
    cube = read_raw_cube(ctx_path, hed)
    image = geo.ct_image(cube, hed, offset)
    logger.info("Imported CT %s at %s mm.", image.GetSize(), image.GetSpacing())
    return _validated(image, dicom_info)


def read_plan_cube(files: dict, key: str = "ct_h5") -> tuple[np.ndarray, dict]:
    """Read a plan cube and its geometry attributes (from the h5 file, or ``.ct`` + ``.dif``)."""
    if key == "ct_h5" and not files.get("ct_h5") and files.get("ct") and files.get("dif"):
        dif = read_dif(files["dif"])
        return read_ct_raw(files["ct"], dif), geo.dif_to_attrs(dif)
    if not files.get(key):
        raise FileNotFoundError(f"The plan has no {key} file.")
    return read_cube_h5(files[key])


def plan_cube_attrs(files: dict, key: str = "ct_h5") -> dict:
    """Geometry attributes of a plan cube without reading the cube itself."""
    if key == "ct_h5" and not files.get("ct_h5") and files.get("ct") and files.get("dif"):
        return geo.dif_to_attrs(read_dif(files["dif"]))
    if not files.get(key):
        raise FileNotFoundError(f"The plan has no {key} file.")
    return read_cube_attrs(files[key])


def ct_from_plan_cube(
    files: dict,
    iso_image: Optional[np.ndarray] = None,
    offset: Optional[np.ndarray] = None,
    z_edge0: Optional[float] = None,
    dicom_info: Optional[dict] = None,
) -> CT:
    """Build the CT of a cube-only patient from the plan cube (``_ct.h5`` or ``.ct`` + ``.dif``).

    Parameters
    ----------
    files : dict
        The plan-level files.
    iso_image : np.ndarray, optional
        Isocenter in image coordinates (from the plan); derived from the cube otherwise.
    offset : np.ndarray, optional
        Offset ``world - image``, zero by default.
    z_edge0 : float, optional
        Lower edge of the first CT slice, used to place a cube without plan in z.
    """
    cube, attrs = read_plan_cube(files)
    if iso_image is None:
        iso_image = geo.cube_isocenter_from_attrs(attrs, z_edge0)
    offset = np.zeros(3) if offset is None else offset
    image = geo.plan_cube_image(cube.astype(np.float32), attrs, iso_image, offset)
    return _validated(image, dicom_info)
