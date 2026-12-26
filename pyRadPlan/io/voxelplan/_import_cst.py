"""Conversion of Voxelplan structures (``.vdx``, ``.voi``, ``.voibits``, ``.cst``) to VOIs."""

import logging
import warnings
from types import SimpleNamespace
from typing import Optional

import numpy as np

from pyRadPlan.cst import VOI
from pyRadPlan.ct import CT
from pyRadPlan.optimization.objectives import MaxDVH, SquaredOverdosing, SquaredUnderdosing

from ..dicom._import_cst import _axis_interpolators, _compute_segment_mask, _mask_cube_to_voi
from ..dicom._helpers import determine_structure_type
from . import _geometry as geo

logger = logging.getLogger(__name__)

NO_ORGAN = 127
_VDX_TYPES = {1: "TARGET", 2: "OAR", 10: "EXTERNAL"}


def organ_voi_type(organ: dict) -> str:
    """VOI type of a cst organ: body -> EXTERNAL, TARGET, OAR, anything else HELPER."""
    if organ["is_body"]:
        return "EXTERNAL"
    return {"TARGET": "TARGET", "OAR": "OAR"}.get(organ["organ_class"], "HELPER")


def organ_objectives(organ: dict) -> list:
    """Objectives of a cst organ (see the format notes: penalties > 0 enable the bounds)."""
    if organ["organ_class"] == "IGNORED":
        return []
    objectives: list = []
    if organ["min_penalty"] > 0:
        objectives.append(
            SquaredUnderdosing(d_min=organ["min_dose"], priority=organ["min_penalty"])
        )
    if organ["max_penalty"] > 0:
        objectives.append(
            SquaredOverdosing(d_max=organ["max_dose"], priority=organ["max_penalty"])
        )
    if organ["dvp_used"]:
        if organ["organ_class"] == "OAR":
            objectives.extend(MaxDVH(d=p["dose"], v_max=p["volume"]) for p in organ["dvps"])
        else:
            warnings.warn(
                f"Dose-volume points of the {organ['organ_class']} '{organ['name']}' are not "
                "imported (semantics unverified).",
                stacklevel=2,
            )
    return objectives


def prescribed_dose_of(cst: Optional[dict]) -> Optional[float]:
    """Largest minimum dose of the target organs of a parsed cst, if positive."""
    if cst is None:
        return None
    doses = [o["min_dose"] for o in cst["organs"] if o["organ_class"] == "TARGET"]
    return max(doses) if doses and max(doses) > 0 else None


def vdx_voi_type(vdx_type: Optional[int], name: str) -> str:
    """VOI type from the vdx type (1 target, 2 OAR, 10 external), else from the name."""
    return _VDX_TYPES.get(vdx_type) or determine_structure_type(name)


def _contour_adapter(voi: dict, offset: np.ndarray) -> SimpleNamespace:
    contours = []
    for slice_ in voi["slices"]:
        for contour in slice_["contours"]:
            points = np.asarray(contour["points"], dtype=float).reshape(-1, 3)
            # "internal" contours are construction lines between vertices of the outer
            # contour (KonRad's facet mesh), not holes; KonRad's own masks ignore them.
            if contour["internal"] or len(points) < 3:
                continue
            contours.append(
                SimpleNamespace(
                    ContourGeometricType="CLOSED_PLANAR",
                    ContourData=(points + offset).ravel().tolist(),
                )
            )
    return SimpleNamespace(ContourSequence=contours)


def vdx_masks(vdx: dict, ct: CT, offset: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Rasterize the contours of every vdx VOI onto the CT grid as ``(name, (x, y, z) mask)``.

    Contours are assigned to the CT slice nearest to their z (skipped if more than half a
    slice away) and combined slice-wise with the even-odd rule, so inner contours are holes.
    """
    if not vdx["identity_frame"]:
        warnings.warn("The vdx reference frame is not the identity; it is ignored.", stacklevel=2)
    if vdx["version"] != "2.0":
        warnings.warn(
            f"vdx file version {vdx['version']!r} is not 2.0; trying to read it anyway.",
            stacklevel=2,
        )
    interpolators = _axis_interpolators(ct)
    result = []
    for voi in vdx["vois"]:
        cube = _compute_segment_mask(ct, _contour_adapter(voi, offset), interpolators)
        if cube is None:
            cube = np.zeros(ct.cube_dim, dtype=np.uint8)
        result.append((voi["name"], cube > 0))
    return result


def label_masks(
    labels_zyx: np.ndarray, spacing, origin, ct: CT, indices: Optional[list] = None
) -> dict[int, np.ndarray]:
    """Per-organ-index (x, y, z) masks on the CT grid from a labelmap (127 = no organ)."""
    present = sorted(int(i) for i in np.unique(labels_zyx) if i != NO_ORGAN)
    wanted = present if indices is None else indices
    return {
        i: geo.mask_to_ct_cube(labels_zyx == i, spacing, origin, ct.cube_hu)
        for i in wanted
        if i in present
    }


def bit_masks(masks_zyx: np.ndarray, spacing, origin, ct: CT) -> dict[int, np.ndarray]:
    """Per-bit (x, y, z) masks on the CT grid from the ``(n, z, y, x)`` bit array."""
    return {
        i: geo.mask_to_ct_cube(masks_zyx[i], spacing, origin, ct.cube_hu)
        for i in range(masks_zyx.shape[0])
    }


def build_voi(
    ct: CT,
    name: str,
    cube_xyz: np.ndarray,
    organ: Optional[dict] = None,
    vdx_type: Optional[int] = None,
) -> VOI:
    """Create a VOI from a mask, taking type, color, priority and objectives from the cst organ."""
    if organ is None:
        voi_type = vdx_voi_type(vdx_type, name)
        return _mask_cube_to_voi(cube_xyz, name, ct, None, voi_type)
    voi = _mask_cube_to_voi(cube_xyz, name, ct, organ["color"], organ_voi_type(organ))
    if organ["priority_used"]:
        voi.overlap_priority = organ["overlap_priority"]
    voi.objectives = organ_objectives(organ)
    return voi


def organs_by_name(cst: Optional[dict]) -> dict[str, dict]:
    """Key the organs of a parsed cst by lower-case name."""
    return {} if cst is None else {o["name"].lower(): o for o in cst["organs"]}


def organs_by_index(cst: Optional[dict]) -> dict[int, dict]:
    """Key the organs of a parsed cst by organ index (ConstraintOID suffix)."""
    return {} if cst is None else {o["index"]: o for o in cst["organs"]}
