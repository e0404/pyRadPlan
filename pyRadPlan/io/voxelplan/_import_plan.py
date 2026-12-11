"""Conversion of Voxelplan plans (``.pln``, ``.stf``, ``.bwf``) to pyRadPlan objects.

The steering files (``.stf``) are the source of the beam geometry: their header gives the
angles and each row one spot (particles) or ray (photons) at the position ``(x, y)`` in the
isocenter plane of the IEC gantry system, exactly like the DICOM scan spot position map. The
plan file supplies isocenters and fractions. Without steering file, photon rays are rebuilt
from the beamlet weights (``.bwf``).
"""

import logging
import warnings
from typing import Callable, Optional, Union

import numpy as np
import scipy.sparse as sp
import SimpleITK as sitk

from pyRadPlan.core import Grid
from pyRadPlan.dij import Dij
from pyRadPlan.geometry import lps
from pyRadPlan.machines import Machine
from pyRadPlan.plan import IonPlan, PhotonPlan
from pyRadPlan.result import PlanResult
from pyRadPlan.stf import SteeringInformation
from pyRadPlan.stf._beam import Beam
from pyRadPlan.stf._beamlet import IonSpot
from pyRadPlan.stf._ray import Ray

from ..dicom._import_plan import (
    _equivalent_pyradplan_angles,
    _lateral_spacing,
    _map_energies,
    _resolve_machine,
    iec_beam_frame,
)
from ._isocenter import IsocenterNotDeterminedError, dij_isocenter
from ._readers import read_bwf, read_dij, read_dij_header, read_stf

logger = logging.getLogger(__name__)

PHOTON_ENERGY_LIMIT = 25.0
ANGLE_TOLERANCE = 0.5
POSITION_TOLERANCE = 1e-3
# Allow text/float32 rounding, independently of machine-energy snapping.
RAW_ENERGY_TOLERANCE = 1e-3
ENERGY_WARN_DEVIATION = 0.01
ISOCENTER_TOLERANCE = 2.0
ISOCENTER_MAX_RMS = 3.0
ISOCENTER_MODES = ("auto", "pln", "dij")
_TARGET_POINT = "Target Point (x,y,z)"
_ANGLE_KEYS = {"gantry": "Gantry Angle", "couch": "Patient Support  Angle"}


def _float(value, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return default


def pln_fields(pln: Optional[dict]) -> dict[int, dict]:
    """Return the field blocks of a parsed pln by field number.

    A field with sub groups (a star field) becomes one field per sub group: the field's
    values updated by those of the sub group. With sub groups anywhere in the plan, the
    fields are numbered consecutively (as the ``_<n>.bwf`` / ``.stf`` files are).
    """
    blocks = (pln or {}).get("fields", [])
    if not any(block.get("sub_groups") for block in blocks):
        return {
            int(_float(block.get("Field Number"), position + 1)): block
            for position, block in enumerate(blocks)
        }
    fields: dict[int, dict] = {}
    for block in blocks:
        main = {k: v for k, v in block.items() if k != "sub_groups"}
        for sub in block.get("sub_groups") or [{}]:
            fields[len(fields) + 1] = {**main, **sub}
    return fields


def pln_isocenter(block: dict) -> Optional[np.ndarray]:
    """Target point (isocenter, image coordinates) of a pln field block."""
    values = str(block.get(_TARGET_POINT, "")).split()
    return np.array([float(v) for v in values[:3]]) if len(values) >= 3 else None


def _angle_difference(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _field_geometry(number: int, stf: Optional[dict], bwf: Optional[dict], block) -> dict:
    """Describe one field by its angles and rows (position, energy)."""
    block = block or {}
    pln_gantry = _float(block.get(_ANGLE_KEYS["gantry"]))
    pln_couch = _float(block.get(_ANGLE_KEYS["couch"]), 0.0)
    if stf is not None:
        gantry = stf.get("gantry_angle", pln_gantry)
        couch = stf.get("table_angle", pln_couch)
        if gantry is None:
            raise ValueError(f"Field {number}: no gantry angle in the stf header or the pln.")
        for label, stf_value, pln_value in (
            ("gantry", gantry, pln_gantry),
            ("couch", couch, pln_couch),
        ):
            if pln_value is not None and _angle_difference(stf_value, pln_value) > ANGLE_TOLERANCE:
                warnings.warn(
                    f"Field {number}: the stf {label} angle {stf_value:g} differs from the pln "
                    f"angle {pln_value:g}; the stf is used (it may be stale).",
                    stacklevel=4,
                )
        bixel = stf.get("delta_x")
        return {
            "number": number,
            "source": "stf",
            "gantry": float(gantry),
            "couch": float(couch if couch is not None else 0.0),
            "x": stf["x"],
            "y": stf["y"],
            "energy": stf["energy"],
            "bixel_width": bixel,
            "stf": stf,
        }
    if pln_gantry is None:
        raise ValueError(f"Field {number}: no gantry angle in the pln.")
    energy = _float(block.get("Energy"))
    if energy is None:
        raise ValueError(f"Field {number}: no energy in the pln to rebuild the photon rays.")
    return {
        "number": number,
        "source": "bwf",
        "gantry": pln_gantry,
        "couch": pln_couch,
        "x": bwf["x"],
        "y": bwf["y"],
        "energy": np.full(len(bwf["x"]), energy),
        "bixel_width": None,
        "stf": None,
    }


def _dij_field_geometry(number: int, dij: dict, block) -> dict:
    """Describe a field without stf by the rows and angles of its ``.dij`` header."""
    block = block or {}
    header = dij["header"]
    dij_gantry = float((-header[0]) % 360.0)
    dij_couch = float((-header[1]) % 360.0)
    pln_gantry = _float(block.get(_ANGLE_KEYS["gantry"]))
    pln_couch = _float(block.get(_ANGLE_KEYS["couch"]))
    gantry = dij_gantry if pln_gantry is None else pln_gantry
    if pln_gantry is not None and _angle_difference(dij_gantry, pln_gantry) > ANGLE_TOLERANCE:
        warnings.warn(
            f"Field {number}: the gantry angle of the .dij header ({dij_gantry:g}) differs from "
            f"the pln angle ({pln_gantry:g}); the pln is used.",
            stacklevel=4,
        )
    couch = pln_couch
    if header[1] != 0.0:
        if pln_couch is None:
            couch = dij_couch
            warnings.warn(
                f"Field {number}: the couch angle {dij_couch:g} is taken from the .dij header; "
                "its sign convention is unverified.",
                stacklevel=4,
            )
        elif _angle_difference(dij_couch, pln_couch) > ANGLE_TOLERANCE:
            warnings.warn(
                f"Field {number}: the couch angle of the .dij header ({dij_couch:g}) differs "
                f"from the pln angle ({pln_couch:g}); the pln is used.",
                stacklevel=4,
            )
    return {
        "number": number,
        "source": "dij",
        "gantry": float(gantry),
        "couch": float(couch or 0.0),
        "x": dij["x"],
        "y": dij["y"],
        "energy": dij["energy"],
        "bixel_width": dij["bixel_width"][0] or None,
        "stf": None,
    }


def _check_dij_rows(number: int, bwf: dict, dij_header: Callable, path: str) -> None:
    try:
        dij = dij_header(path)
    except (ValueError, OSError) as exc:
        warnings.warn(f"Field {number}: the .dij cannot be read ({exc}).", stacklevel=4)
        return
    if len(dij["x"]) != len(bwf["x"]) or not (
        np.allclose(dij["x"], bwf["x"], atol=POSITION_TOLERANCE)
        and np.allclose(dij["y"], bwf["y"], atol=POSITION_TOLERANCE)
    ):
        warnings.warn(
            f"Field {number}: the beamlets of the .dij ({len(dij['x'])}) do not match the "
            f"bwf rows ({len(bwf['x'])}); the dose influence matrix cannot be loaded.",
            stacklevel=4,
        )


def _rows_match(stf: Optional[dict], bwf: Optional[dict]) -> bool:
    return (
        stf is not None
        and bwf is not None
        and len(stf["x"]) == len(bwf["x"])
        and np.allclose(stf["x"], bwf["x"], atol=POSITION_TOLERANCE)
        and np.allclose(stf["y"], bwf["y"], atol=POSITION_TOLERANCE)
    )


def _donor_stfs(
    bwfs: dict[int, dict], donors: dict[str, dict[int, str]]
) -> tuple[Optional[str], Optional[dict[int, dict]]]:
    """Return the first plan whose stf files match every bwf exactly, and those stfs."""
    for donor, paths in donors.items():
        if set(paths) != set(bwfs):
            continue
        stfs = {n: read_stf(paths[n]) for n in bwfs}
        if all(_rows_match(stfs[n], bwfs[n]) for n in bwfs):
            return donor, stfs
    return None, None


def _has_shared_positions(bwf: dict) -> bool:
    positions = np.round(np.stack([bwf["x"], bwf["y"]], axis=1), 3)
    return len(np.unique(positions, axis=0)) < len(positions)


def _warn_unknown_columns(number: int, stf: dict) -> None:
    c3 = np.asarray(stf.get("c3", []), dtype=float)
    if c3.size and np.any(c3 != 0.0):
        warnings.warn(
            f"Field {number}: column 4 of the stf holds values from {c3.min():g} to "
            f"{c3.max():g} (machine '{stf.get('machine')}'), whose meaning is unknown (depth or "
            "range shifter?); it is ignored and every spot gets the energy of column 2.",
            stacklevel=4,
        )


def read_fields(
    files: dict,
    pln: Optional[dict],
    radiation_mode: Optional[str],
    donors: Optional[dict[str, dict[int, str]]] = None,
    notes: Optional[list[str]] = None,
    dij_header: Callable[[str], dict] = read_dij_header,
) -> list[dict]:
    """Read the stf (and bwf) files of a plan and describe every field.

    A field without stf takes its rows from the bwf (photons) or, if it has a ``.dij`` and the
    bwf is missing or cannot give the particle energies, from the header of the ``.dij``
    (positions, energies, gantry angle; the weights then come from the bwf, if any).

    If the plan's own stf files are missing or do not match its bwf files, the stf files of
    another plan (*donors*: plan -> field -> stf path) are used when their rows match the
    positions of every bwf exactly; KonRad re-optimizations keep the steering files of the
    plan they were derived from.

    Raises
    ------
    ValueError
        Without steering, weight or ``.dij`` files, or for a particle plan with weights only
        (the beam energies are not known then).
    """
    blocks = pln_fields(pln)
    dij_files = files.get("dij", {})
    numbers = sorted(set(files.get("stf", {})) | set(files.get("bwf", {})) | set(dij_files))
    if not numbers:
        raise ValueError("The plan has neither stf, bwf nor dij files.")
    stfs = {n: read_stf(p) for n, p in files.get("stf", {}).items()}
    bwfs = {n: read_bwf(p) for n, p in files.get("bwf", {}).items()}
    consistent = bool(bwfs) and all(_rows_match(stfs.get(n), bwfs[n]) for n in bwfs)
    if bwfs and not consistent and donors:
        donor, donor_stfs = _donor_stfs(bwfs, donors)
        if donor is not None:
            message = (
                f"The plan's own stf files are missing or do not match its bwf files; the stf "
                f"files of plan {donor} match every beamlet position exactly and are used."
            )
            warnings.warn(message, stacklevel=3)
            if notes is not None:
                notes.append(message)
            stfs = donor_stfs
    fields, from_dij = [], []
    for number in numbers:
        stf, bwf = stfs.get(number), bwfs.get(number)
        dij_path = dij_files.get(number)
        particles = (
            stf is None
            and bwf is not None
            and radiation_mode != "photons"
            and (radiation_mode is not None or _has_shared_positions(bwf))
        )
        if particles and dij_path is None:
            raise ValueError(
                f"Field {number} has beamlet weights but no stf, and several beamlets share "
                "a ray position (a particle plan): the energies are unknown, so its beams "
                "cannot be rebuilt."
            )
        if stf is not None:
            _warn_unknown_columns(number, stf)
        if stf is None and dij_path is not None and (bwf is None or particles):
            field = _dij_field_geometry(number, dij_header(dij_path), blocks.get(number))
            from_dij.append(number)
        else:
            if stf is None and dij_path is not None:
                _check_dij_rows(number, bwf, dij_header, dij_path)
            field = _field_geometry(number, stf, bwf, blocks.get(number))
        field["bwf"] = bwf
        fields.append(field)
    if from_dij:
        message = f"Beamlets and gantry angle of field(s) {from_dij} taken from the .dij header."
        logger.info(message)
        if notes is not None:
            notes.append(message)
    return fields


def _weights_of_field(field: dict) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Beamlet weights in the row order of the field, or ``None`` and the reason."""
    bwf = field["bwf"]
    if bwf is None:
        return None, "no bwf file"
    if field["source"] == "bwf":
        return bwf["weight"], None
    if len(bwf["x"]) != len(field["x"]):
        return None, f"{len(bwf['x'])} weights for {len(field['x'])} stf rows"
    if not (
        np.allclose(bwf["x"], field["x"], atol=POSITION_TOLERANCE)
        and np.allclose(bwf["y"], field["y"], atol=POSITION_TOLERANCE)
    ):
        return None, "the positions of the stf rows differ from the bwf (stale stf)"
    return bwf["weight"], None


def decide_radiation_mode(fields: list[dict], radiation_mode: Optional[str]) -> tuple[str, bool]:
    """Radiation mode and whether it was assumed from the energies (photons <= 25 MV)."""
    if radiation_mode is not None:
        return radiation_mode, False
    energies = np.concatenate([f["energy"] for f in fields])
    if np.all(energies <= PHOTON_ENERGY_LIMIT):
        return "photons", True
    logger.info(
        "Assuming protons: the stf energies (%g to %g) are above 25.",
        energies.min(),
        energies.max(),
    )
    return "protons", True


def _snap_photon_energies(energies: np.ndarray, machine: Machine) -> dict[float, float]:
    machine_energies = np.asarray(machine.energies, dtype=float)
    return {
        float(e): float(machine_energies[int(np.argmin(np.abs(machine_energies - e)))])
        for e in np.unique(energies)
    }


def snap_energies(
    fields: list[dict], machine: Machine, radiation_mode: str, tolerance: float
) -> dict[float, float]:
    """Map the stf energies to machine energies.

    Particle energies must lie within *tolerance* of a machine energy (ValueError otherwise)
    and a warning reports the largest deviation if it exceeds 0.01. Photon energies take the
    closest machine energy, with a warning for any deviation.
    """
    energies = np.concatenate([f["energy"] for f in fields])
    if radiation_mode == "photons":
        mapping = _snap_photon_energies(energies, machine)
    else:
        mapping = _map_energies(energies, machine, 1, tolerance)
    deviation = max(abs(k - v) for k, v in mapping.items())
    if deviation > (ENERGY_WARN_DEVIATION if radiation_mode != "photons" else 0.0):
        warnings.warn(
            f"The stf energies deviate from the energies of machine '{machine.name}' by up to "
            f"{deviation:.3f}; the closest machine energies are used.",
            stacklevel=3,
        )
    return mapping


def _beamlet(energy: float, radiation_mode: str):
    if radiation_mode == "photons":
        return {"energy": energy}
    return IonSpot(energy=energy)


def build_beam(
    field: dict,
    iso_world: np.ndarray,
    machine: Machine,
    patient_position: str,
    radiation_mode: str,
    energy_map: dict[float, float],
) -> tuple[Beam, np.ndarray]:
    """Build the beam of a field and the stf row order of its beamlets.

    Rays are the distinct ``(x, y)`` positions in order of appearance, each holding one
    beamlet per stf row of that position.

    Returns
    -------
    tuple[Beam, np.ndarray]
        The beam and the stf row index of each of its beamlets in the order of rays and
        beamlets, used to reorder weights.
    """
    axes_lps, source_dir = iec_beam_frame(patient_position, field["gantry"], field["couch"])
    py_gantry, py_couch = _equivalent_pyradplan_angles(-source_dir)
    rotation = lps.get_beam_rotation_matrix(py_gantry, py_couch)
    if not np.allclose(rotation @ np.array([0.0, 1.0, 0.0]), -source_dir, atol=1e-8):
        raise RuntimeError("Could not express the beam direction by pyRadPlan angles.")

    rows_of_ray: dict[tuple[float, float], list[int]] = {}
    for row, (x, y) in enumerate(zip(field["x"], field["y"])):
        rows_of_ray.setdefault((round(float(x), 3), round(float(y), 3)), []).append(row)

    sad = float(machine.sad)
    source_bev = np.array([0.0, -sad, 0.0])
    source_world = rotation @ source_bev
    rays, order, positions = [], [], []
    for rows in rows_of_ray.values():
        x, y = float(field["x"][rows[0]]), float(field["y"][rows[0]])
        p_world = axes_lps[:, 0] * x + axes_lps[:, 1] * y
        pos_bev = rotation.T @ p_world
        pos_bev[1] = 0.0
        pos_world = rotation @ pos_bev
        rays.append(
            Ray(
                beamlets=[
                    _beamlet(energy_map[float(field["energy"][r])], radiation_mode) for r in rows
                ],
                ray_pos_bev=pos_bev,
                ray_pos=pos_world,
                target_point_bev=2.0 * (pos_bev - source_bev) + source_bev,
                target_point=2.0 * (pos_world - source_world) + source_world,
            )
        )
        order.extend(rows)
        positions.append((x, y))

    bixel_width = field["bixel_width"] or _lateral_spacing(np.array(positions))
    beam = Beam(
        gantry_angle=py_gantry,
        couch_angle=py_couch,
        bixel_width=float(bixel_width),
        radiation_mode=radiation_mode,
        machine=machine.name,
        SAD=sad,
        iso_center=iso_world,
        ray=rays,
        source_point_bev=source_bev,
        source_point=source_world,
    )
    return beam, np.asarray(order, dtype=int)


def _plan_weights(fields: list[dict], orders: list[np.ndarray], notes: list[str]):
    """Concatenated weights in stf order, or ``None`` with a warning if any field lacks them."""
    parts, problems = [], []
    for field, order in zip(fields, orders):
        weights, reason = _weights_of_field(field)
        if weights is None:
            problems.append((field["number"], reason))
        else:
            parts.append(np.asarray(weights, dtype=float)[order])
    if problems:
        details = "; ".join(f"field {n}: {r}" for n, r in problems)
        notes.append(f"No weights: {details}")
        if any(f["bwf"] is not None for f in fields):
            warnings.warn(
                f"The beamlet weights cannot be attached ({details}); importing the plan "
                "without weights.",
                stacklevel=3,
            )
        return None
    return np.concatenate(parts)


def resolve_isocenters(
    fields: list[dict], pln: Optional[dict], offset: np.ndarray, fallback: Optional[np.ndarray]
) -> list[np.ndarray]:
    """World isocenter of each field (pln target point; *fallback* in image coordinates)."""
    blocks = pln_fields(pln)
    isocenters = []
    for field in fields:
        iso = pln_isocenter(blocks[field["number"]]) if field["number"] in blocks else None
        if iso is None:
            iso = fallback
        if iso is None:
            raise ValueError(
                f"Field {field['number']}: no isocenter; a pln file with a target point is needed."
            )
        isocenters.append(np.asarray(iso, dtype=float) + offset)
    return isocenters


def _format_point(point: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:.1f}" for v in point) + ")"


def _announce(message: str, notes: list[str]) -> None:
    warnings.warn(message, stacklevel=4)
    notes.append(message)


def _auto_isocenters(
    pln_isos: Optional[list[np.ndarray]],
    estimate: np.ndarray,
    rms: float,
    count: int,
    label: str,
    notes: list[str],
) -> tuple[list[np.ndarray], str]:
    if rms > ISOCENTER_MAX_RMS:
        _announce(
            f"The isocenter estimated from the dose influence data (.dij) of {label} is "
            f"uncertain (rms {rms:.1f} mm); "
            + ("using the target point of the .pln." if pln_isos else "using it nonetheless."),
            notes,
        )
        return (pln_isos, "pln") if pln_isos else ([estimate] * count, "dij")
    if pln_isos and all(np.linalg.norm(p - estimate) <= ISOCENTER_TOLERANCE for p in pln_isos):
        return pln_isos, "pln"
    if np.linalg.norm(estimate) <= ISOCENTER_TOLERANCE:
        chosen, source = np.zeros(3), "origin"
    else:
        chosen, source = estimate, "dij"
    distance = max((np.linalg.norm(p - chosen) for p in pln_isos or []), default=0.0)
    message = (
        f"The dose influence data (.dij) of {label} was computed around "
        f"{_format_point(chosen)} mm (world)"
    )
    if distance > ISOCENTER_TOLERANCE:
        _announce(
            f"{message}, {distance:.0f} mm from the target point of the .pln; using it.", notes
        )
    else:
        notes.append(f"{message}; using it (the .pln has no target point).")
    return [chosen] * count, source


def select_isocenters(  # noqa: PLR0913
    fields: list[dict],
    pln: Optional[dict],
    offset: np.ndarray,
    fallback: Optional[np.ndarray],
    isocenter,
    estimate: Optional[Callable[[], tuple[np.ndarray, float]]],
    notes: list[str],
    label: str,
) -> tuple[list[np.ndarray], dict]:
    """World isocenter of each field and a description of how it was chosen.

    *isocenter* is ``"pln"`` (target points of the pln), ``"dij"`` (estimated from the
    ``.dij``, see :func:`dij_isocenter`), ``"auto"`` or a world (LPS, mm) 3-vector. ``"auto"``
    keeps the pln target points if the estimate agrees within 2 mm, else takes the world origin
    if it agrees within 2 mm (KonRad often computes around it), else the estimate; without
    ``.dij`` or with an unreliable estimate (rms above 3 mm) it takes the pln.
    """
    count = len(fields)
    if not isinstance(isocenter, str):
        vector = np.asarray(isocenter, dtype=float)
        if vector.shape != (3,):
            raise ValueError("An explicit isocenter must be a world (x, y, z) vector in mm.")
        return [vector] * count, {"mode": "explicit", "source": "explicit"}
    if isocenter not in ISOCENTER_MODES:
        raise ValueError(
            f"Unknown isocenter {isocenter!r}; use one of {ISOCENTER_MODES} or a vector."
        )
    info: dict = {"mode": isocenter, "source": "pln", "dij_estimate": None, "rms": None}
    if isocenter == "pln" or (isocenter == "auto" and estimate is None):
        return resolve_isocenters(fields, pln, offset, fallback), info
    if estimate is None:
        raise ValueError("The plan has no .dij files to estimate the isocenter from.")
    try:
        found, rms = estimate()
    except (ValueError, OSError) as exc:
        if isocenter == "dij":
            raise
        message = (
            f"The isocenter could not be estimated from the .dij of {label} ({exc}); "
            "using the target point of the .pln."
        )
        if isinstance(exc, IsocenterNotDeterminedError):
            notes.append(message)
        else:
            _announce(message, notes)
        return resolve_isocenters(fields, pln, offset, fallback), info
    info.update(dij_estimate=found.tolist(), rms=rms)
    if isocenter == "dij":
        if rms > ISOCENTER_MAX_RMS:
            _announce(
                f"The isocenter estimated from the .dij of {label} is uncertain "
                f"(rms {rms:.1f} mm).",
                notes,
            )
        info["source"] = "dij"
        return [found] * count, info
    try:
        pln_isos = resolve_isocenters(fields, pln, offset, fallback)
    except ValueError:
        pln_isos = None
    chosen, info["source"] = _auto_isocenters(pln_isos, found, rms, count, label, notes)
    return chosen, info


def import_plan(  # noqa: PLR0913 - mirrors load_plan
    files: dict,
    pln: Optional[dict],
    *,
    offset: np.ndarray,
    patient_position: str = "HFS",
    radiation_mode: Optional[str] = None,
    machine: Union[str, Machine, None] = None,
    energy_tolerance: float = 1.0,
    isocenter_fallback: Optional[np.ndarray] = None,
    prescribed_dose: Optional[float] = None,
    donors: Optional[dict[str, dict[int, str]]] = None,
    isocenter="auto",
    ct_image: Optional[sitk.Image] = None,
    dij_header: Callable[[str], dict] = read_dij_header,
    cache: Optional[dict] = None,
    label: str = "the plan",
) -> dict:
    """Convert the files of a plan into steering information, weights and a plan.

    The plan gets ``dose_convention="total"``: the doses of the ``.cst`` are those of the
    whole course.

    Parameters
    ----------
    files : dict
        The plan-level files of the scan.
    pln : dict, optional
        The parsed ``.pln`` (isocenters, angles of rebuilt photon beams, fractions).
    offset : np.ndarray
        Offset ``world - image`` of the CT the plan refers to.
    patient_position : str
        Patient position of the CT.
    radiation_mode : str, optional
        ``"photons"``, ``"protons"``, ... Assumed from the energies by default.
    machine : str or Machine, optional
        Machine name (``"Generic"`` by default) or object.
    energy_tolerance : float
        Largest accepted difference between a particle energy and a machine energy.
    isocenter_fallback : np.ndarray, optional
        Isocenter in image coordinates for fields the pln has no target point for.
    prescribed_dose : float, optional
        Prescribed dose to set on the plan.
    donors : dict, optional
        Steering files of other plans (plan -> field -> path), used when the plan's own do not
        match its beamlet weights.
    isocenter : {"auto", "pln", "dij"} or array_like
        Where the beams are centered: ``"pln"`` the target points of the pln, ``"dij"`` the
        isocenter estimated from the ``.dij`` files (:func:`dij_isocenter`, needs
        *ct_image*), ``"auto"`` (default) the estimate where it disagrees with the pln (see
        :func:`select_isocenters`), or a world (LPS, mm) 3-vector.
    ct_image : sitk.Image, optional
        The CT, needed to estimate the isocenter from the ``.dij``.
    dij_header : callable
        Reads (and may cache) the header of a ``.dij``.
    cache : dict, optional
        Keeps the (slow) isocenter estimate between calls.
    label : str
        How warnings name the plan.

    Returns
    -------
    dict
        ``stf``, ``pln`` (:class:`PhotonPlan` or :class:`IonPlan`), ``weights`` and ``result``
        (``None`` without usable weights) and ``info`` (the raw ``pln``, notes, the ``isocenter`` choice, the field
        numbers ``fields``, per field the stf/bwf row of each bixel in the order of rays and
        bixels, ``orders``, the ``(x, y)`` of all its rows, ``rows``, and their raw energies,
        ``energies`` (before machine-energy snapping)).
    """
    notes: list[str] = []
    fields = read_fields(
        files, pln, radiation_mode, donors=donors, notes=notes, dij_header=dij_header
    )
    mode, assumed = decide_radiation_mode(fields, radiation_mode)
    if assumed:
        logger.info("Assuming the radiation mode '%s' from the stf energies.", mode)
        notes.append(f"radiation mode '{mode}' assumed from the energies")
    if mode != "photons" and any(f["source"] == "bwf" for f in fields):
        raise ValueError("Fields without stf are only supported for photons.")

    mach = _resolve_machine(machine, mode)
    energy_map = snap_energies(fields, mach, mode, energy_tolerance)
    estimate = None
    dij_fields = {
        f["number"]: (f["gantry"], f["couch"])
        for f in fields
        if f["number"] in files.get("dij", {})
    }
    if dij_fields and ct_image is not None:
        key = (patient_position, tuple(sorted(dij_fields.items())))

        def estimate() -> tuple[np.ndarray, float]:
            store = {} if cache is None else cache
            if key not in store:
                store[key] = dij_isocenter(
                    files["dij"], ct_image, dij_fields, patient_position, dij_header
                )
            return store[key]

    isocenters, iso_info = select_isocenters(
        fields, pln, offset, isocenter_fallback, isocenter, estimate, notes, label
    )

    beams, orders = [], []
    for field, iso in zip(fields, isocenters):
        beam, order = build_beam(field, iso, mach, patient_position, mode, energy_map)
        beams.append(beam)
        orders.append(order)

    weights = _plan_weights(fields, orders, notes)
    pln_object = _make_plan(mode, mach, machine, pln, beams, isocenters, prescribed_dose)
    result = None if weights is None else PlanResult(fluence=weights)
    info = {
        "pln": pln,
        "notes": notes,
        "isocenter": iso_info,
        "radiation_mode_assumed": assumed,
        "fields": [f["number"] for f in fields],
        "stf_machine": [(f["stf"] or {}).get("machine") for f in fields],
        "orders": orders,
        "rows": [(np.asarray(f["x"], float), np.asarray(f["y"], float)) for f in fields],
        "energies": [np.asarray(f["energy"], float) for f in fields],
    }
    return {
        "stf": SteeringInformation(beams=beams),
        "pln": pln_object,
        "weights": weights,
        "result": result,
        "info": info,
    }


def _make_plan(mode, mach, machine, pln, beams, isocenters, prescribed_dose):
    fractions = max(1, int(_float((pln or {}).get("No of Fractions"), 1)))
    kwargs = {
        "radiation_mode": mode,
        "machine": mach if not isinstance(machine, (str, type(None))) else mach.name,
        "num_of_fractions": fractions,
        "dose_convention": "total",
        "prop_stf": {
            "generator": "photonIMRT" if mode == "photons" else "IMPT",
            "gantry_angles": [b.gantry_angle for b in beams],
            "couch_angles": [b.couch_angle for b in beams],
            "iso_center": [iso.tolist() for iso in isocenters],
            "bixel_width": beams[0].bixel_width,
        },
    }
    if prescribed_dose is not None:
        kwargs["prescribed_dose"] = float(prescribed_dose)
    return (PhotonPlan if mode == "photons" else IonPlan)(**kwargs)


def _bixel_numbers(stf: SteeringInformation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beam_num, ray_num, bixel_num = [], [], []
    for b, beam in enumerate(stf.beams):
        for r, ray in enumerate(beam.rays):
            beam_num.extend([b] * len(ray.beamlets))
            ray_num.extend([r] * len(ray.beamlets))
            bixel_num.extend(range(len(ray.beamlets)))
    return np.array(beam_num), np.array(ray_num), np.array(bixel_num)


def _field_dij(
    files: dict, number: int, rows: tuple, energies: np.ndarray, order: np.ndarray, shape: tuple
):
    path = files["dij"][number]
    dij = read_dij(path, files.get("dij_info", {}).get(number))
    where = f"Field {number} ({path})"
    if dij["shape"] != shape:
        raise ValueError(
            f"{where}: the .dij grid {dij['shape']} differs from the CT grid {shape}; "
            "resampling is not supported."
        )
    if dij["n_beamlets"] != len(rows[0]):
        raise ValueError(
            f"{where}: {dij['n_beamlets']} beamlets, but the steering information has "
            f"{len(rows[0])} rows."
        )
    if not (
        np.allclose(dij["x"], rows[0], atol=POSITION_TOLERANCE)
        and np.allclose(dij["y"], rows[1], atol=POSITION_TOLERANCE)
    ):
        raise ValueError(f"{where}: the beamlet positions differ from the steering rows.")
    if not np.allclose(dij["energy"], energies, atol=RAW_ENERGY_TOLERANCE, rtol=0.0):
        raise ValueError(f"{where}: the beamlet energies differ from the steering rows.")
    return dij["matrix"][:, order]


def build_dij(files: dict, imported: dict, ct_grid: Grid) -> Dij:
    """Load the ``.dij`` files of a plan as :class:`Dij` on the CT grid.

    The columns follow the bixel order of ``imported["stf"]``. The values are divided by the
    number of fractions of the plan: the files hold Gy per unit weight for the whole course,
    the :class:`Dij` per fraction.

    Raises
    ------
    ValueError
        If a field has no ``.dij``, or one differs from the CT grid or the steering rows.
    """
    info = imported["info"]
    missing = [n for n in info["fields"] if n not in files.get("dij", {})]
    if missing:
        raise ValueError(f"No .dij file for field(s) {missing}.")
    shape = tuple(int(d) for d in ct_grid.dimensions)
    fractions = np.float32(imported["pln"].num_of_fractions)
    parts = [
        _field_dij(files, n, rows, energies, order, shape)
        for n, rows, energies, order in zip(
            info["fields"], info["rows"], info["energies"], info["orders"]
        )
    ]
    n_voxels = parts[0].shape[0]
    counts = np.concatenate([np.diff(part.indptr) for part in parts])
    indptr = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    indices = np.concatenate([part.indices for part in parts])
    data = np.concatenate([part.data for part in parts])
    del parts
    data /= fractions
    if indptr[-1] <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    matrix = sp.csc_matrix((data, indices, indptr), shape=(n_voxels, len(indptr) - 1))
    container = np.empty((1, 1, 1), dtype=object)
    container.flat[0] = matrix
    beam_num, ray_num, bixel_num = _bixel_numbers(imported["stf"])
    return Dij(
        ct_grid=ct_grid,
        dose_grid=ct_grid,
        physical_dose=container,
        num_of_beams=len(imported["stf"].beams),
        beam_num=beam_num,
        ray_num=ray_num,
        bixel_num=bixel_num,
    )
