"""Isocenter of a KonRad dose influence matrix (``.dij``), estimated from its beamlet lines.

A ``.dij`` stores no isocenter. Every beamlet deposits its dose along a line through the
source: the line of the beamlet at the BEV position ``(x, y)`` passes through ``iso + offset``,
where ``offset`` is the world offset of that position at the angles of the field. Fitting the
line of the central beamlets of every field and solving for ``iso`` by least squares recovers the
isocenter the matrix was computed around, which is not always the target point of the ``.pln``.
"""

import os
from typing import Callable, Mapping, Optional

import numpy as np
import SimpleITK as sitk

from ..dicom._import_plan import iec_beam_frame
from ._readers import _DIJ_BLOCK, _DIJ_ENTRY, _DIJ_HEADER, read_dij_header

CENTRAL_BEAMLETS = 12
DOSE_FRACTION = 0.6
MIN_POINTS = 2
CONDITION_LIMIT = 1e-3


class IsocenterNotDeterminedError(ValueError):
    """The ``.dij`` fields do not fix an isocenter (too few or parallel fields, no entries)."""


def bev_world_offsets(
    patient_position: str, gantry: float, couch: float, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """World (LPS) offsets from the isocenter of the beam axes at the BEV positions ``(x, y)``."""
    axes, source_dir = iec_beam_frame(patient_position, gantry, couch)
    points = np.outer(x, axes[:, 0]) + np.outer(y, axes[:, 1])
    return points - np.outer(points @ source_dir, source_dir)


def _beamlet_line(path, start: int, count: int, shape, image) -> Optional[tuple]:
    with open(path, "rb") as f:
        f.seek(start + _DIJ_BLOCK.itemsize)
        entries = np.frombuffer(f.read(count * _DIJ_ENTRY.itemsize), _DIJ_ENTRY)
    if entries.size == 0:
        return None
    values = entries["value"].astype(float)
    keep = values > DOSE_FRACTION * values.max()
    index = entries["index"][keep].astype(np.int64)
    weights = values[keep]
    if index.size < MIN_POINTS:
        return None
    nx, ny, _ = shape
    z, rest = np.divmod(index, nx * ny)
    y, x = np.divmod(rest, nx)
    spacing = np.asarray(image.GetSpacing())
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    points = np.asarray(image.GetOrigin()) + (np.stack([x, y, z], axis=1) * spacing) @ direction.T
    centre = np.average(points, axis=0, weights=weights)
    _, _, vt = np.linalg.svd((points - centre) * np.sqrt(weights)[:, None], full_matrices=False)
    return centre, vt[0]


def dij_isocenter(
    dij_files: Mapping[int, str],
    ct_image: sitk.Image,
    angles: Mapping[int, tuple[float, float]],
    patient_position: str = "HFS",
    header_reader: Callable[[str], dict] = read_dij_header,
) -> tuple[np.ndarray, float]:
    """Estimate the world isocenter a set of ``.dij`` files was computed around.

    Parameters
    ----------
    dij_files : mapping
        Field number to ``.dij`` path.
    ct_image : sitk.Image
        The CT image the matrices are defined on (same grid).
    angles : mapping
        Field number to ``(gantry, couch)`` angles in degrees (the fields to use).
    patient_position : str
        Patient position of the CT.
    header_reader : callable
        Reads the header of a ``.dij`` (:func:`read_dij_header` by default).

    Returns
    -------
    tuple[np.ndarray, float]
        The isocenter in world (LPS) coordinates in mm and the rms of the distances of the
        fitted beamlet lines from it (mm), a measure of the reliability.

    Raises
    ------
    IsocenterNotDeterminedError
        If the fields do not fix the isocenter (e.g. a single field).
    ValueError
        If a grid differs from the CT.
    """
    if len(angles) < 2:  # noqa: PLR2004
        raise IsocenterNotDeterminedError("At least two fields with a .dij are needed.")
    rows = []
    size = tuple(int(s) for s in ct_image.GetSize())
    for number, gantry_couch in angles.items():
        path = os.fspath(dij_files[number])
        header = header_reader(path)
        if tuple(header["shape"]) != size:
            raise ValueError(
                f"{path}: the .dij grid {header['shape']} differs from the CT {size}."
            )
        x, y, counts = np.asarray(header["x"]), np.asarray(header["y"]), header["counts"]
        sizes = _DIJ_BLOCK.itemsize + _DIJ_ENTRY.itemsize * np.asarray(counts)
        starts = _DIJ_HEADER.itemsize + np.concatenate([[0], np.cumsum(sizes)[:-1]])
        central = [j for j in np.argsort(np.hypot(x, y)) if counts[j] > 0][:CENTRAL_BEAMLETS]
        offsets = bev_world_offsets(patient_position, *gantry_couch, x[central], y[central])
        for j, offset in zip(central, offsets):
            line = _beamlet_line(path, int(starts[j]), int(counts[j]), size, ct_image)
            if line is not None:
                rows.append((*line, offset))
    if not rows:
        raise IsocenterNotDeterminedError(
            "No beamlet of the .dij files has enough entries to fit a line."
        )
    normal = np.zeros((3, 3))
    rhs = np.zeros(3)
    for centre, direction, offset in rows:
        projector = np.eye(3) - np.outer(direction, direction)
        normal += projector
        rhs += projector @ (centre - offset)
    eigenvalues = np.linalg.eigvalsh(normal)
    if eigenvalues[0] < CONDITION_LIMIT * eigenvalues[-1]:
        raise IsocenterNotDeterminedError(
            "The .dij fields are (nearly) parallel and do not fix the isocenter."
        )
    iso = np.linalg.solve(normal, rhs)
    residuals = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (iso + o - c)) for c, d, o in rows]
    return iso, float(np.sqrt(np.mean(np.square(residuals))))
