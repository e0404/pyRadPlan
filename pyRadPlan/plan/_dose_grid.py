"""The dose grid of a plan taken from an imported dose."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import Grid, grid_of_image
from pyRadPlan.core._grids import GRID_TOLERANCE

logger = logging.getLogger(__name__)

#: How far (in voxels) a point may lie beyond the edge of a grid and still count as inside.
_EDGE_TOLERANCE = 1e-3

PLAN_DOSE_GRID_MODES = ("auto", "grid", "resolution")


@dataclass(frozen=True)
class PlanDoseGrid:
    """What an imported dose lets a plan use as its dose grid (see :func:`plan_dose_grid`).

    Attributes
    ----------
    kind : {"grid", "resolution"}
        ``"grid"``: the plan calculates on exactly the grid of the dose. ``"resolution"``:
        only the voxel size of the dose is taken, on a grid derived from the CT grid.
    grid : Grid
        The grid of the dose.
    notes : list of str
        What the user should know: why only the resolution was taken, structures that the grid
        does not cover.
    """

    kind: Literal["grid", "resolution"]
    grid: Grid
    notes: list[str] = field(default_factory=list)

    @property
    def resolution(self) -> dict[str, float]:
        """The voxel size ``{"x", "y", "z"}`` of the dose grid in mm."""
        return {axis: float(self.grid.resolution[axis]) for axis in "xyz"}

    @property
    def dose_grid(self) -> Union[Grid, dict[str, Any]]:
        """The value of ``prop_dose_calc["dose_grid"]``: the grid, or its resolution."""
        if self.kind == "grid":
            return self.grid
        return {"resolution": self.resolution}


@dataclass(frozen=True)
class DoseGridCoverage:
    """How a dose grid lies in a CT and over its structures (see :func:`dose_grid_coverage`).

    Attributes
    ----------
    aligned : bool
        Whether the dose grid has the axes (direction cosines) of the CT.
    within_ct : bool
        Whether all voxel centers of the dose grid lie in the extent of the CT.
    uncovered : list of str
        Structures with objectives that reach beyond the extent of the dose grid.
    body_uncovered : list of str
        External structures (the body) that reach beyond it.
    """

    aligned: bool
    within_ct: bool
    uncovered: list[str] = field(default_factory=list)
    body_uncovered: list[str] = field(default_factory=list)


def _ct_image(ct: Any) -> sitk.Image:
    cube = ct.cube_hu if hasattr(ct, "cube_hu") else ct
    return cube[:, :, :, 0] if cube.GetDimension() == 4 else cube


def _as_grid(dose: Union[Grid, sitk.Image]) -> Grid:
    return dose if isinstance(dose, Grid) else grid_of_image(dose)


def _continuous_index(grid: Grid, points: np.ndarray) -> np.ndarray:
    """Index coordinates of world *points* ``(n, 3)`` in *grid* (voxel centers at integers)."""
    direction = np.asarray(grid.direction, dtype=float)[:3, :3]
    spacing = np.asarray([grid.resolution[axis] for axis in "xyz"], dtype=float)
    origin = np.asarray(grid.origin, dtype=float)[:3]
    return ((points - origin) @ direction) / spacing


def _inside(grid: Grid, points: np.ndarray) -> bool:
    """Whether all *points* lie within the voxel extent of *grid* (edges, not centers)."""
    index = _continuous_index(grid, points)
    size = np.asarray(grid.dimensions[:3], dtype=float)
    return bool(
        np.all(index >= -0.5 - _EDGE_TOLERANCE) and np.all(index <= size - 0.5 + _EDGE_TOLERANCE)
    )


def _corner_centers(grid: Grid) -> np.ndarray:
    """World positions of the eight corner voxel centers of *grid*."""
    direction = np.asarray(grid.direction, dtype=float)[:3, :3]
    spacing = np.asarray([grid.resolution[axis] for axis in "xyz"], dtype=float)
    last = (np.asarray(grid.dimensions[:3], dtype=float) - 1.0) * spacing
    corners = np.array(
        [[x, y, z] for x in (0.0, last[0]) for y in (0.0, last[1]) for z in (0.0, last[2])]
    )
    return np.asarray(grid.origin, dtype=float)[:3] + corners @ direction.T


def _voi_corner_centers(voi: Any, reference: sitk.Image) -> Optional[np.ndarray]:
    """World positions of the corners of the box of voxel centers of a structure."""
    mask = sitk.GetArrayViewFromImage(voi.mask)
    if mask.ndim == 4:  # phases
        mask = mask.any(axis=0)
    spans = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        hits = np.flatnonzero((mask != 0).any(axis=others))
        if hits.size == 0:
            return None
        spans.append((int(hits[0]), int(hits[-1])))
    (z0, z1), (y0, y1), (x0, x1) = spans
    return np.array(
        [
            reference.TransformIndexToPhysicalPoint((int(x), int(y), int(z)))
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ]
    )


def dose_grid_coverage(
    dose: Union[Grid, sitk.Image], ct: Any, cst: Any = None
) -> DoseGridCoverage:
    """
    How a dose grid lies in the CT and over the structures.

    Parameters
    ----------
    dose : Grid or sitk.Image
        The dose grid, or the dose image.
    ct : CT
        The CT, its first phase for a 4D CT.
    cst : StructureSet, optional
        The structures. Those with objectives, and the external structures (``EXTERNAL``), are
        compared with the extent of the dose grid: a structure is covered if the box of its
        voxel centers lies within the voxel edges of the dose grid. Without it, none is.

    Returns
    -------
    DoseGridCoverage
        Whether the axes are those of the CT, whether the dose grid lies in the CT, and the
        structures that reach beyond the dose grid.
    """
    grid = _as_grid(dose)
    reference = _ct_image(ct)
    ct_grid = grid_of_image(reference)
    aligned = bool(
        np.allclose(
            np.asarray(grid.direction, dtype=float)[:3, :3],
            np.asarray(ct_grid.direction, dtype=float)[:3, :3],
            rtol=0.0,
            atol=GRID_TOLERANCE,
        )
    )
    within_ct = _inside(ct_grid, _corner_centers(grid))
    uncovered: list[str] = []
    body_uncovered: list[str] = []
    for voi in getattr(cst, "vois", None) or []:
        external = voi.voi_type == "EXTERNAL"
        if not (voi.objectives or external):
            continue
        corners = _voi_corner_centers(voi, reference)
        if corners is not None and not _inside(grid, corners):
            if voi.objectives:
                uncovered.append(voi.name)
            if external:
                body_uncovered.append(voi.name)
    return DoseGridCoverage(aligned, within_ct, uncovered, body_uncovered)


def _size_text(grid: Grid) -> str:
    size = " x ".join(str(int(n)) for n in grid.dimensions[:3])
    spacing = " x ".join(f"{grid.resolution[axis]:g}" for axis in "xyz")
    return f"{size} voxels of {spacing} mm"


def plan_dose_grid(
    dose: Union[Grid, sitk.Image],
    ct: Any,
    cst: Any = None,
    *,
    mode: Literal["auto", "grid", "resolution"] = "auto",
    require_body: bool = False,
) -> PlanDoseGrid:
    """
    Choose the dose grid a plan takes from an imported dose.

    Dose engines calculate on a grid of their own, by default derived from the CT grid at the
    resolution of the plan. Taking the grid of an imported dose instead makes a recalculation
    land on exactly the voxels of that dose, which can then be compared voxel by voxel.
    Treatment planning systems crop an RTDOSE to the region of the dose, though, so its grid
    may not cover every structure an optimization needs. The voxels beyond the grid are not
    calculated, so with ``mode="auto"`` the grid is only taken if

    - its axes are those of the CT (the dose engines assume the orientation of the CT),
    - its voxel centers lie in the extent of the CT (outside it the CT is unknown), and
    - every structure with objectives lies within it.

    Otherwise only the voxel size is taken (``kind="resolution"``): the dose grid of the plan
    is then derived from the CT grid at that resolution, and ``notes`` say why. The external
    structure (the body) is not required to lie within the grid, as the grid of a dose is
    cropped to the irradiated region on purpose; a ``note`` tells that the dose beyond is not
    calculated, unless ``require_body`` makes it a condition too (it is one already if the body
    has objectives).

    Parameters
    ----------
    dose : Grid or sitk.Image
        The imported dose, or its grid.
    ct : CT
        The CT of the plan.
    cst : StructureSet, optional
        The structures, to check their coverage. Without them none is checked.
    mode : {"auto", "grid", "resolution"}
        ``"auto"`` decides as above. ``"resolution"`` always takes only the voxel size.
        ``"grid"`` takes the grid whatever it covers, and only notes what it does not; it needs
        a grid with the axes of the CT.
    require_body : bool
        Also require the external structures to lie within the grid in ``"auto"`` mode.

    Returns
    -------
    PlanDoseGrid
        What to set as ``prop_dose_calc["dose_grid"]`` of the plan (:attr:`PlanDoseGrid.dose_grid`)
        and what to tell the user.

    Raises
    ------
    ValueError
        For an unknown mode, or ``mode="grid"`` with a dose grid rotated against the CT.
    """
    if mode not in PLAN_DOSE_GRID_MODES:
        raise ValueError(f"mode must be one of {PLAN_DOSE_GRID_MODES}, not {mode!r}.")
    grid = _as_grid(dose)
    resolution = " x ".join(f"{grid.resolution[axis]:g}" for axis in "xyz")
    if mode == "resolution":
        return PlanDoseGrid(
            "resolution", grid, [f"The dose grid of the plan takes the dose's {resolution} mm."]
        )

    coverage = dose_grid_coverage(grid, ct, cst)
    problems: list[str] = []
    if not coverage.aligned:
        if mode == "grid":
            raise ValueError("The dose grid is rotated against the CT grid.")
        problems.append("its axes are rotated against the CT")
    if not coverage.within_ct:
        problems.append("it reaches beyond the CT")
    if coverage.uncovered:
        problems.append(
            f"it does not cover the structures with objectives {', '.join(coverage.uncovered)}"
        )
    if require_body and coverage.body_uncovered:
        problems.append(f"it does not cover {', '.join(coverage.body_uncovered)}")

    notes: list[str] = []
    if problems and mode == "auto":
        notes.append(
            f"Only the voxel size ({resolution} mm) of the imported dose was taken for the dose "
            f"grid of the plan, not its grid ({_size_text(grid)}): {'; '.join(problems)}. "
            "A recalculation does not lie on the voxels of the imported dose."
        )
        return PlanDoseGrid("resolution", grid, notes)

    notes.append(
        f"The dose grid of the plan is the grid of the imported dose ({_size_text(grid)})."
    )
    if problems:
        notes.append(f"Beware: {'; '.join(problems)}.")
    elif coverage.body_uncovered:
        notes.append(
            f"The external structure {', '.join(coverage.body_uncovered)} reaches beyond the "
            "dose grid; the dose beyond it is not calculated."
        )
    return PlanDoseGrid("grid", grid, notes)


def is_full_grid(value: Any) -> bool:
    """Whether a ``prop_dose_calc["dose_grid"]`` value fixes the whole grid, not the resolution.

    A :class:`~pyRadPlan.core.Grid`, or a mapping that has the dimensions as well as the
    resolution (the plan as it comes back from a file).
    """
    if isinstance(value, Grid):
        return True
    return isinstance(value, dict) and "resolution" in value and "dimensions" in value


def dose_grid_resolution(value: Any) -> Optional[list[float]]:
    """Return the voxel size ``[x, y, z]`` of a ``prop_dose_calc["dose_grid"]`` value, if it has one."""
    resolution = value.get("resolution") if isinstance(value, dict) else None
    if resolution is None:
        resolution = getattr(value, "resolution", None)
    try:
        return [float(resolution[axis]) for axis in "xyz"]
    except (KeyError, TypeError, ValueError):
        return None


def set_plan_dose_grid(pln: Any, choice: PlanDoseGrid) -> Any:
    """
    Return a copy of *pln* whose dose calculation uses the dose grid of *choice*.

    The other ``prop_dose_calc`` entries are kept. The copy is a different plan for what is
    computed from it: a dose influence matrix is on the grid of the dose calculation, so one
    computed from *pln* does not belong to the copy.
    """
    prop_dose_calc = deepcopy(dict(pln.prop_dose_calc or {}))
    prop_dose_calc["dose_grid"] = choice.dose_grid
    return pln.model_copy(update={"prop_dose_calc": prop_dose_calc})
