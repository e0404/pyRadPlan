"""Conversion of Voxelplan plans (``.pln``, ``.stf``, ``.bwf``) to pyRadPlan objects.

The steering files (``.stf``) are the source of the beam geometry: their header gives the
angles and each row one spot (particles) or ray (photons) at the position ``(x, y)`` in the
isocenter plane of the IEC gantry system, exactly like the DICOM scan spot position map. The
plan file supplies isocenters and fractions. Without steering file, photon rays are rebuilt
from the beamlet weights (``.bwf``).
"""

import logging
import warnings
from typing import Optional, Union

import numpy as np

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
from ._readers import read_bwf, read_stf

logger = logging.getLogger(__name__)

PHOTON_ENERGY_LIMIT = 25.0
ANGLE_TOLERANCE = 0.5
POSITION_TOLERANCE = 1e-3
ENERGY_WARN_DEVIATION = 0.01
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
) -> list[dict]:
    """Read the stf (and bwf) files of a plan and describe every field.

    If the plan's own stf files are missing or do not match its bwf files, the stf files of
    another plan (*donors*: plan -> field -> stf path) are used when their rows match the
    positions of every bwf exactly; KonRad re-optimizations keep the steering files of the
    plan they were derived from.

    Raises
    ------
    ValueError
        Without steering or weight files, or for a particle plan with weights only (the
        beam energies are not known then).
    """
    blocks = pln_fields(pln)
    numbers = sorted(set(files.get("stf", {})) | set(files.get("bwf", {})))
    if not numbers:
        raise ValueError("The plan has neither stf nor bwf files.")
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
    fields = []
    for number in numbers:
        stf, bwf = stfs.get(number), bwfs.get(number)
        if stf is None and radiation_mode != "photons":
            if radiation_mode is not None or _has_shared_positions(bwf):
                raise ValueError(
                    f"Field {number} has beamlet weights but no stf, and several beamlets share "
                    "a ray position (a particle plan): the energies are unknown, so its beams "
                    "cannot be rebuilt."
                )
        if stf is not None:
            _warn_unknown_columns(number, stf)
        field = _field_geometry(number, stf, bwf, blocks.get(number))
        field["bwf"] = bwf
        fields.append(field)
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

    Returns
    -------
    dict
        ``stf``, ``pln`` (:class:`PhotonPlan` or :class:`IonPlan`), ``weights`` and ``result``
        (``None`` without usable weights) and ``info`` (the raw ``pln`` and notes).
    """
    notes: list[str] = []
    fields = read_fields(files, pln, radiation_mode, donors=donors, notes=notes)
    mode, assumed = decide_radiation_mode(fields, radiation_mode)
    if assumed:
        logger.info("Assuming the radiation mode '%s' from the stf energies.", mode)
        notes.append(f"radiation mode '{mode}' assumed from the energies")
    if mode != "photons" and any(f["source"] == "bwf" for f in fields):
        raise ValueError("Fields without stf are only supported for photons.")

    mach = _resolve_machine(machine, mode)
    energy_map = snap_energies(fields, mach, mode, energy_tolerance)
    isocenters = resolve_isocenters(fields, pln, offset, isocenter_fallback)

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
        "radiation_mode_assumed": assumed,
        "fields": [f["number"] for f in fields],
        "stf_machine": [(f["stf"] or {}).get("machine") for f in fields],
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
