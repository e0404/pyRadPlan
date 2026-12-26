"""Gamma index analysis comparing two dose distributions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import array_api_compat
import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import ComputeCancelledError, checkpoint, grid_of_image, same_grid
from pyRadPlan.core.xp_utils import scatter, to_numpy

#: Default criteria: 3 % / 3 mm, evaluated above 10 % of the reference maximum.
DEFAULT_DTA = 3.0
DEFAULT_DOSE_DIFF = 3.0
DEFAULT_THRESHOLD = 10.0
DEFAULT_MAX_GAMMA = 2.0
#: Search step of DTA / 10, as the default in gamma calculations that
# sets how finely the distance threshold is divided for interpolation
# on the reference gri
DEFAULT_INTERP_FRACTION = 10
#: Elements of the (points x offsets) arrays evaluated at once, bounding memory use.
_CHUNK_ELEMENTS = 1 << 20
#: Up to this many distinct positions of the reference voxels within the evaluated
#: voxels, the search shares the interpolation corners between the points.
_MAX_GROUPS = 64


@dataclass
class GammaResult:
    """Gamma index distribution with the criteria it was computed with.

    Attributes
    ----------
    gamma:
        Gamma index per voxel, NaN where the voxel was not evaluated (below the
        dose threshold). Same array namespace and shape as the input cubes.
    dta:
        Distance-to-agreement criterion in mm.
    dose_diff:
        Dose difference criterion in percent.
    threshold:
        Dose threshold in percent of the normalization dose.
    local:
        Whether the dose difference is relative to the local reference dose
        instead of the reference maximum.
    max_gamma:
        Gamma values up to this one are exact; above it they are upper bounds,
        as the search stops at ``max_gamma * dta``.
    interp_fraction:
        The search step was ``dta / interp_fraction``.
    normalization_dose:
        Dose the global dose difference and the threshold are relative to; the
        reference maximum unless given.
    voi_masks:
        Structure name -> boolean mask on the gamma grid, from the ``cst`` given to
        :func:`gamma_index`; empty without one.
    geometry:
        ``origin``, ``spacing`` and ``direction`` of the reference image the
        result was computed from, used by :meth:`image`; None for arrays.
    """

    gamma: Any
    dta: float
    dose_diff: float
    threshold: float
    local: bool = False
    max_gamma: float = DEFAULT_MAX_GAMMA
    interp_fraction: float = DEFAULT_INTERP_FRACTION
    normalization_dose: Optional[float] = None
    voi_masks: dict[str, np.ndarray] = field(default_factory=dict)
    geometry: Optional[dict[str, tuple]] = None

    @property
    def evaluated(self) -> Any:
        """Boolean mask of the evaluated voxels."""
        xp = array_api_compat.array_namespace(self.gamma)
        return ~xp.isnan(self.gamma)

    def values(self, mask: Optional[Any] = None) -> np.ndarray:
        """Gamma values of the evaluated voxels (within *mask*, if given) as numpy array."""
        gamma = to_numpy(self.gamma)
        selected = ~np.isnan(gamma)
        if mask is not None:
            selected &= np.asarray(mask).astype(bool)
        return gamma[selected]

    def pass_rate(self, mask: Optional[Any] = None) -> float:
        """Percentage of evaluated voxels (within *mask*) with gamma <= 1, NaN if none."""
        values = self.values(mask)
        if values.size == 0:
            return float("nan")
        return 100.0 * float(np.count_nonzero(values <= 1.0)) / values.size

    def voi_values(self) -> dict[str, np.ndarray]:
        """Gamma values of the evaluated voxels of each structure in :attr:`voi_masks`."""
        return {name: self.values(mask) for name, mask in self.voi_masks.items()}

    def voi_pass_rates(self) -> dict[str, float]:
        """Pass rate of each structure in :attr:`voi_masks`, NaN where none is evaluated."""
        return {name: self.pass_rate(mask) for name, mask in self.voi_masks.items()}

    def image(self, reference: Optional[sitk.Image] = None) -> sitk.Image:
        """Return the gamma map as a SimpleITK image, NaN where not evaluated.

        It takes the geometry of *reference*, or else of the reference image the
        result was computed from. The gamma map must be in SimpleITK's (z, y, x)
        array order, as it is when computed from images.

        Raises
        ------
        ValueError
            If the result was computed from arrays and no *reference* is given.
        """
        image = sitk.GetImageFromArray(to_numpy(self.gamma))
        if reference is not None:
            image.CopyInformation(reference)
        elif self.geometry is not None:
            image.SetOrigin(self.geometry["origin"])
            image.SetSpacing(self.geometry["spacing"])
            image.SetDirection(self.geometry["direction"])
        else:
            raise ValueError(
                "The result was computed from arrays and has no geometry; pass the "
                "reference image."
            )
        return image

    def criteria_label(self) -> str:
        """Short label of the criteria, e.g. ``"3 % / 3 mm (global, 10 % threshold)"``."""
        kind = "local" if self.local else "global"
        return f"{self.dose_diff:g} % / {self.dta:g} mm ({kind}, {self.threshold:g} % threshold)"


def _sphere_shells(radius: float, step: float) -> list[tuple[float, np.ndarray]]:
    """Search shifts in mm on spheres *step* apart up to *radius*, nearest first.

    Neighbouring points on a sphere are at most *step* apart, as in the shells of
    Wendling et al. (2007) used by pymedphys.
    """
    shells = [(0.0, np.zeros((1, 3)))]
    for k in range(1, int(math.floor(radius / step + 1e-9)) + 1):
        distance = k * step
        points = []
        for elevation in np.linspace(0.0, math.pi, math.ceil(math.pi * distance / step) + 1):
            ring = distance * math.sin(elevation)
            count = math.ceil(2.0 * math.pi * ring / step) + 1
            azimuth = np.linspace(0.0, 2.0 * math.pi, count + 1)[:-1]
            points.append(
                np.stack(
                    [
                        ring * np.cos(azimuth),
                        ring * np.sin(azimuth),
                        np.full(count, distance * math.cos(elevation)),
                    ],
                    axis=1,
                )
            )
        shells.append((distance, np.unique(np.round(np.vstack(points), 9), axis=0)))
    return shells


@dataclass
class _SearchState:
    """Data of the gamma search, on the array namespace of the doses.

    Per evaluated point, only its reference index, its linear index in the padded
    evaluated dose, its reference dose and its running gamma squared are stored.
    Where a point lies in the evaluated grid depends on each axis alone, so it is
    looked up per chunk from small per-axis tables.
    """

    xp: Any
    #: Flat evaluated dose, zero-padded by the search radius on every side.
    ev_padded: Any
    padded_strides: tuple[int, int, int]
    #: Shape of the unpadded evaluated dose.
    shape: tuple[int, int, int]
    #: Flat index of every point in the reference.
    points: Any
    ref_shape: tuple[int, int, int]
    #: Per axis and reference index: the evaluated voxel at or below it, and the
    #: position within that voxel, in voxels.
    coord_tables: list[Any]
    fraction_tables: list[Any]
    #: Linear index in the padded dose of the evaluated voxel at or below every point.
    padded_index: Any
    #: If the points share few positions within their voxels: these positions and
    #: the one of every point (None when there is a single one).
    group_fractions: Optional[np.ndarray]
    group_of_point: Optional[Any]
    ref_values: Any
    #: Dose tolerance: one value (global) or one per point (local).
    tolerance: Any
    gamma2: Any
    #: Namespace of the lists of searched points (indices into ``points``): numpy for
    #: jax, whose eager operations compile anew for every array shape, so the lists
    #: shrinking from shell to shell stay on the host and reach jax as chunks of a few
    #: sizes; else the namespace of the doses.
    index_xp: Any


def _bucket(count: int) -> int:
    """*count* rounded up to one of four lengths per power of two (at most 25 % more)."""
    step = 1 << max(0, count.bit_length() - 3)
    return -(-count // step) * step


def _device_chunk(state: _SearchState, points: Any, first: int, chunk: int) -> Any:
    """Points ``first`` to ``first + chunk`` of *points* on the device of the doses.

    Host lists are padded to *chunk* points by repeating their last point, which
    leaves the minimum gamma unchanged, so that all chunks of a shell share a shape.
    """
    chunk_points = points[first : min(first + chunk, int(points.shape[0]))]
    if state.index_xp is state.xp:
        return chunk_points
    count = int(chunk_points.shape[0])
    if count < chunk:
        chunk_points = np.pad(chunk_points, (0, chunk - count), mode="edge")
    return state.xp.asarray(chunk_points, device=array_api_compat.device(state.ev_padded))


def _axis_lookup(state: _SearchState, chunk_points: Any, tables: list[Any]) -> list[Any]:
    """Per axis, the table entry of each point of *chunk_points*."""
    xp = state.xp
    flat = xp.take(state.points, chunk_points)
    shape = state.ref_shape
    strides = (shape[1] * shape[2], shape[2], 1)
    return [xp.take(tables[a], (flat // strides[a]) % shape[a]) for a in range(3)]


def _chunk_tolerance(state: _SearchState, chunk_points: Any) -> Any:
    if isinstance(state.tolerance, float):
        return state.tolerance
    return state.xp.take(state.tolerance, chunk_points)[:, None]


def _stop_if_requested() -> None:
    """Pause or stop at a cooperative checkpoint, see :func:`~pyRadPlan.core.checkpoint`."""
    if not checkpoint():
        raise ComputeCancelledError("The gamma index computation was stopped on request.")


def _lower_gamma(
    state: _SearchState, chunk_points: Any, dose_term: Any, distance_term: float
) -> None:
    """Lower ``gamma2`` of *chunk_points* with their smallest squared dose term at a distance."""
    xp = state.xp
    candidate = distance_term + dose_term
    state.gamma2 = scatter(
        state.gamma2, chunk_points, xp.minimum(xp.take(state.gamma2, chunk_points), candidate)
    )


def _outside_to_inf(state: _SearchState, dose_term: Any, positions: Any) -> Any:
    """Set *dose_term* to infinity where the positions (an iterable per axis) leave the grid."""
    xp = state.xp
    valid = None
    for a, position in enumerate(positions):
        inside = (position >= -1e-9) & (position <= state.shape[a] - 1 + 1e-9)
        valid = inside if valid is None else valid & inside
    infinity = xp.asarray(
        float("inf"), dtype=dose_term.dtype, device=array_api_compat.device(dose_term)
    )
    return xp.where(valid, dose_term, infinity)


def _search_cells(
    state: _SearchState,
    points: Any,
    offsets: np.ndarray,
    distance_term: float,
    check_bounds: bool,
) -> None:
    """Lower ``gamma2[points]`` with *offsets* in voxels from the voxels of the points.

    The evaluated dose is trilinearly interpolated. Offsets falling into the same
    voxel cell share its 8 corner doses, gathered once per cell and point, so the
    interpolation of all offsets of a cell is one matrix product of these corner
    doses with the interpolation weights of the offsets.
    """
    xp = state.xp
    device = array_api_compat.device(state.ev_padded)
    base = np.floor(offsets + 1e-9).astype(np.int64)
    frac = np.clip(offsets - base, 0.0, 1.0)
    cells, cell_of_offset = np.unique(base, axis=0, return_inverse=True)
    cell_of_offset = cell_of_offset.ravel()
    n_cells = cells.shape[0]

    # Offsets sorted by cell, each cell padded to the same number of slots by repeating
    # its first offset, which leaves the minimum over a shell of equal distances unchanged.
    counts = np.bincount(cell_of_offset, minlength=n_cells)
    width = int(counts.max())
    order = np.argsort(cell_of_offset, kind="stable")
    starts = np.cumsum(counts) - counts
    slots = np.arange(width)[None, :]
    source = order[starts[:, None] + np.where(slots < counts[:, None], slots, 0)]
    if state.index_xp is not xp:
        # Repeated cells and offsets, so that the shells share a few array shapes.
        source = np.pad(
            source, ((0, _bucket(n_cells) - n_cells), (0, _bucket(width) - width)), mode="edge"
        )
        cells = np.pad(cells, ((0, source.shape[0] - n_cells), (0, 0)), mode="edge")
        n_cells, width = source.shape
    strides = np.asarray(state.padded_strides, dtype=np.int64)
    weights = np.empty((n_cells, 8, width))
    corner_shifts = []
    for j, corner in enumerate(np.ndindex(2, 2, 2)):
        weights[:, j, :] = np.prod(np.where(corner, frac, 1.0 - frac), axis=1)[source]
        shift = (cells + np.asarray(corner, dtype=np.int64)) @ strides
        corner_shifts.append(xp.asarray(shift[None, :], device=device))
    weights = xp.asarray(weights, device=device)
    if check_bounds:
        padded_offsets = [
            xp.asarray(offsets[source, a][:, None, :], device=device) for a in range(3)
        ]

    chunk = max(1, _CHUNK_ELEMENTS // (n_cells * max(width, 8)))
    count = int(points.shape[0])
    for first in range(0, count, chunk):
        _stop_if_requested()
        chunk_points = _device_chunk(state, points, first, chunk)
        index = xp.take(state.padded_index, chunk_points)[:, None]
        ref = xp.take(state.ref_values, chunk_points)[:, None]
        tol = _chunk_tolerance(state, chunk_points)
        # The weights of every offset sum to one, so the dose difference in units of
        # the tolerance interpolates like the dose itself.
        scaled_corners = xp.stack(
            [
                (
                    xp.reshape(
                        xp.take(state.ev_padded, xp.reshape(index + shift, (-1,))),
                        (-1, n_cells),
                    )
                    - ref
                )
                / tol
                for shift in corner_shifts
            ],
            axis=-1,
        )
        # (cells, points, slots)
        dose_term = xp.matmul(xp.permute_dims(scaled_corners, (1, 0, 2)), weights) ** 2
        if check_bounds:
            coords = _axis_lookup(state, chunk_points, state.coord_tables)
            dose_term = _outside_to_inf(
                state,
                dose_term,
                (
                    xp.astype(coords[a], xp.float64)[None, :, None] + padded_offsets[a]
                    for a in range(3)
                ),
            )
        _lower_gamma(state, chunk_points, xp.min(xp.min(dose_term, axis=2), axis=0), distance_term)


def _search_points(
    state: _SearchState,
    points: Any,
    offsets: np.ndarray,
    distance_term: float,
    check_bounds: bool,
) -> None:
    """Lower ``gamma2[points]`` with *offsets* in voxels from the positions of the points.

    The general form of :func:`_search_cells` for points at many different
    positions within their voxels, interpolating every point and offset on its own.
    """
    xp = state.xp
    device = array_api_compat.device(state.ev_padded)
    if state.index_xp is not xp:
        offsets = np.pad(offsets, ((0, _bucket(len(offsets)) - len(offsets)), (0, 0)), mode="edge")
    shifts = [xp.asarray(offsets[None, :, a], device=device) for a in range(3)]
    chunk = max(1, _CHUNK_ELEMENTS // (4 * offsets.shape[0]))
    count = int(points.shape[0])
    for first in range(0, count, chunk):
        _stop_if_requested()
        chunk_points = _device_chunk(state, points, first, chunk)
        fractions = _axis_lookup(state, chunk_points, state.fraction_tables)
        lin = xp.take(state.padded_index, chunk_points)[:, None]
        fracs = []
        for a in range(3):
            position = fractions[a][:, None] + shifts[a]
            base = xp.floor(position + 1e-9)
            fracs.append(xp.clip(position - base, min=0.0, max=1.0))
            lin = lin + xp.astype(base, xp.int64) * state.padded_strides[a]
        value = None
        for corner in np.ndindex(2, 2, 2):
            weight = None
            for a in range(3):
                w = fracs[a] if corner[a] else 1.0 - fracs[a]
                weight = w if weight is None else weight * w
            shift = sum(c * s for c, s in zip(corner, state.padded_strides))
            dose = xp.reshape(xp.take(state.ev_padded, xp.reshape(lin + shift, (-1,))), lin.shape)
            value = weight * dose if value is None else value + weight * dose
        ref = xp.take(state.ref_values, chunk_points)[:, None]
        dose_term = ((value - ref) / _chunk_tolerance(state, chunk_points)) ** 2
        if check_bounds:
            coords = _axis_lookup(state, chunk_points, state.coord_tables)
            dose_term = _outside_to_inf(
                state,
                dose_term,
                (
                    xp.astype(coords[a], xp.float64)[:, None] + fractions[a][:, None] + shifts[a]
                    for a in range(3)
                ),
            )
        _lower_gamma(state, chunk_points, xp.min(dose_term, axis=1), distance_term)


def _search_shell(
    state: _SearchState,
    points: Any,
    offsets: np.ndarray,
    distance_term: float,
    check_bounds: bool,
) -> None:
    """Lower ``gamma2[points]`` with all *offsets* of one shell, in evaluated voxels."""
    if state.group_fractions is None:
        _search_points(state, points, offsets, distance_term, check_bounds)
        return
    for group, fraction in enumerate(state.group_fractions):
        subset = (
            points
            if state.group_of_point is None
            else points[state.index_xp.take(state.group_of_point, points) == group]
        )
        if subset.shape[0]:
            _search_cells(state, subset, offsets + fraction, distance_term, check_bounds)


def _grid_values(name: str, values: Sequence[float], positive: bool) -> list[float]:
    """Check and return three finite (and positive) grid values."""
    values = [float(v) for v in values]
    if len(values) != 3 or not all(math.isfinite(v) and (v > 0 or not positive) for v in values):
        raise ValueError(f"Invalid {name} {values}.")
    return values


def _as_float64(xp: Any, dose: Any) -> Any:
    """*dose* as float64 with NaN set to zero, copying only when either is needed."""
    dose = xp.astype(dose, xp.float64, copy=False)
    nan = xp.isnan(dose)
    if bool(xp.any(nan)):
        dose = xp.where(nan, xp.zeros_like(dose), dose)
    return dose


def _image_inputs(
    reference: Any,
    evaluated: Any,
    resolution: Optional[Sequence[float]],
    evaluated_resolution: Optional[Sequence[float]],
    evaluated_offset: Optional[Sequence[float]],
) -> tuple:
    """Arrays and grids of SimpleITK image inputs, in the images' (z, y, x) array order.

    Returns the reference and evaluated arrays, the reference resolution, the
    evaluated resolution and offset, and the reference geometry (None for arrays).
    """
    ref_image = reference if isinstance(reference, sitk.Image) else None
    ev_image = evaluated if isinstance(evaluated, sitk.Image) else None
    if ref_image is None:
        if ev_image is not None:
            raise ValueError(
                "An evaluated image needs the reference as an image too, to place it."
            )
        return reference, evaluated, resolution, evaluated_resolution, evaluated_offset, None
    if resolution is not None:
        raise ValueError("The voxel size is taken from the reference image; omit resolution.")
    geometry = {
        "origin": ref_image.GetOrigin(),
        "spacing": ref_image.GetSpacing(),
        "direction": ref_image.GetDirection(),
    }
    resolution = ref_image.GetSpacing()[::-1]
    reference = sitk.GetArrayFromImage(ref_image)
    if ev_image is not None:
        if evaluated_resolution is not None or evaluated_offset is not None:
            raise ValueError(
                "The evaluated grid is taken from the evaluated image; omit "
                "evaluated_resolution and evaluated_offset."
            )
        direction = np.reshape(ref_image.GetDirection(), (3, 3))
        if not np.allclose(direction, np.reshape(ev_image.GetDirection(), (3, 3)), atol=1e-6):
            raise ValueError("The reference and evaluated images must have the same direction.")
        # The origin difference along the image axes, which share the direction.
        offset = direction.T @ (
            np.asarray(ev_image.GetOrigin()) - np.asarray(ref_image.GetOrigin())
        )
        same_grid = (
            np.allclose(ev_image.GetSpacing(), ref_image.GetSpacing())
            and np.allclose(offset, 0.0, atol=1e-6)
            and ev_image.GetSize() == ref_image.GetSize()
        )
        if not same_grid:
            evaluated_resolution = ev_image.GetSpacing()[::-1]
            evaluated_offset = tuple(float(o) for o in offset[::-1])
        evaluated = sitk.GetArrayFromImage(ev_image)
    return reference, evaluated, resolution, evaluated_resolution, evaluated_offset, geometry


def _voi_masks(
    cst: Any, shape: tuple[int, ...], reference: Optional[sitk.Image] = None
) -> dict[str, np.ndarray]:
    """Boolean mask per structure of *cst* (a StructureSet or name -> mask), checked on *shape*.

    A structure set on another grid than the *reference* image is resampled onto it first
    (``cst.on_grid(grid, apply_overlap=False)``).
    """
    if cst is None:
        return {}
    if isinstance(cst, Mapping):
        items = list(cst.items())
    else:
        ct_image = getattr(getattr(cst, "ct_image", None), "cube_hu", None)
        if (
            reference is not None
            and reference.GetDimension() == 3
            and ct_image is not None
            and not same_grid(reference, ct_image)
        ):
            cst = cst.on_grid(grid_of_image(reference), apply_overlap=False)
        items = [(voi.name, voi.mask) for voi in getattr(cst, "vois", [])]
    masks = {}
    for name, mask in items:
        array = sitk.GetArrayFromImage(mask) if isinstance(mask, sitk.Image) else to_numpy(mask)
        if array.shape != shape:
            raise ValueError(
                f"The mask of {name!r} has shape {array.shape}, the reference {shape}; "
                "the structures must lie on the reference grid, in its array order."
            )
        masks[str(name)] = array.astype(bool)
    return masks


def gamma_index(  # noqa: PLR0912, PLR0913, PLR0915
    reference: Any,
    evaluated: Any,
    resolution: Optional[Sequence[float]] = None,
    dta: float = DEFAULT_DTA,
    dose_diff: float = DEFAULT_DOSE_DIFF,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    local: bool = False,
    max_gamma: float = DEFAULT_MAX_GAMMA,
    interp_fraction: float = DEFAULT_INTERP_FRACTION,
    normalization_dose: Optional[float] = None,
    evaluated_resolution: Optional[Sequence[float]] = None,
    evaluated_offset: Optional[Sequence[float]] = None,
    cst: Any = None,
) -> GammaResult:
    r"""Compute the 3D gamma index of *evaluated* against *reference*.

    For every reference voxel above the dose threshold, the gamma index is

    .. math:: \gamma = \min_{\vec{s}} \sqrt{|\vec{s}|^2 / \Delta d^2
              + (D_e(\vec{r} + \vec{s}) - D_r(\vec{r}))^2 / \Delta D^2}

    searched over shifts :math:`\vec{s}` up to ``max_gamma * dta``, with the
    evaluated distribution trilinearly interpolated. The shifts lie on spheres
    ``dta / interp_fraction`` apart (Wendling et al. 2007, as in pymedphys),
    searched from the inside out; a voxel drops out once no farther shift can
    lower its gamma.

    The distributions may lie on different grids, given by
    *evaluated_resolution* and *evaluated_offset*, or by the images' geometry.
    Reference voxels outside the evaluated grid are not evaluated.

    Parameters
    ----------
    reference, evaluated:
        3D dose cubes (numpy, cupy, torch, ...) or SimpleITK images. For images,
        the voxel size and the evaluated grid come from their geometry (same
        direction required), the gamma map is in their (z, y, x) array order and
        :meth:`GammaResult.image` returns it as an image. An evaluated image
        needs a reference image.
    resolution:
        Voxel size of *reference* in mm along the three array axes; required for
        arrays, taken from a reference image.
    dta:
        Distance-to-agreement criterion in mm.
    dose_diff:
        Dose difference criterion in percent of the normalization dose (global)
        or of the local reference dose (``local=True``).
    threshold:
        Only reference voxels with at least this percentage of the normalization
        dose are evaluated.
    local:
        Use a local instead of a global dose difference criterion.
    max_gamma:
        Search radius in units of *dta*, at least 1; gamma values above it are upper bounds.
    interp_fraction:
        The search step is ``dta / interp_fraction``.
    normalization_dose:
        Dose that *dose_diff* (global) and *threshold* are relative to, e.g. the
        prescribed dose. Defaults to the reference maximum.
    evaluated_resolution:
        Voxel size of *evaluated* in mm, if it differs from *resolution*.
    evaluated_offset:
        Position of the first evaluated voxel relative to the first reference
        voxel in mm, along the three array axes; zero if not given.
    cst:
        Structures to report the gamma index for, as a
        :class:`~pyRadPlan.cst.StructureSet` (its masks in SimpleITK's (z, y, x)
        array order, as the doses' arrays) or a mapping of name -> mask array on
        the reference grid. A structure set on another grid than the reference image (the CT
        grid, for a reference on the dose grid) is resampled onto it
        (:meth:`~pyRadPlan.cst.StructureSet.on_grid`, full structures, nearest neighbor). The
        result's :meth:`~GammaResult.voi_pass_rates` and
        :meth:`~GammaResult.voi_values` then give the gamma index per structure.

    Returns
    -------
    GammaResult
        The gamma distribution on the reference grid (NaN where not evaluated)
        and the criteria.

    Raises
    ------
    ComputeCancelledError
        If a stop was requested through the active
        :class:`~pyRadPlan.core.ComputeControl` (see
        :func:`~pyRadPlan.core.observe_control`), checked between the chunks of the search.
    """
    reference_image = reference if isinstance(reference, sitk.Image) else None
    reference, evaluated, resolution, evaluated_resolution, evaluated_offset, geometry = (
        _image_inputs(reference, evaluated, resolution, evaluated_resolution, evaluated_offset)
    )
    if resolution is None:
        raise ValueError("resolution is required for arrays; images carry their voxel size.")
    xp = array_api_compat.array_namespace(reference, evaluated)
    is_jax = array_api_compat.is_jax_array(reference)
    if len(reference.shape) != 3 or len(evaluated.shape) != 3:
        raise ValueError(
            f"Gamma analysis needs two 3D cubes, got {reference.shape} and {evaluated.shape}."
        )
    resolution = _grid_values("voxel resolution", resolution, positive=True)
    ev_resolution = (
        resolution
        if evaluated_resolution is None
        else _grid_values("evaluated voxel resolution", evaluated_resolution, positive=True)
    )
    ev_offset = (
        [0.0, 0.0, 0.0]
        if evaluated_offset is None
        else _grid_values("evaluated grid offset", evaluated_offset, positive=False)
    )
    same_grid = evaluated_resolution is None and evaluated_offset is None
    if same_grid and reference.shape != evaluated.shape:
        raise ValueError(
            f"Dose cubes on the same grid need equal shapes, got {reference.shape} and "
            f"{evaluated.shape}; give evaluated_resolution or evaluated_offset otherwise."
        )
    if dta <= 0 or dose_diff <= 0 or interp_fraction <= 0:
        raise ValueError("DTA, dose difference and interp_fraction must be positive.")
    if not max_gamma >= 1:
        # A shorter search misses points that make a voxel pass
        raise ValueError(f"max_gamma must be at least 1, got {max_gamma}.")
    if normalization_dose is not None and not (
        math.isfinite(normalization_dose) and normalization_dose > 0
    ):
        raise ValueError(f"The normalization dose must be positive, got {normalization_dose}.")
    voi_masks = _voi_masks(cst, tuple(int(n) for n in reference.shape), reference_image)

    ref = _as_float64(xp, reference)
    ev = _as_float64(xp, evaluated)
    shape = tuple(int(n) for n in ref.shape)
    ev_shape = tuple(int(n) for n in ev.shape)
    device = array_api_compat.device(ref)

    norm = float(xp.max(ref)) if normalization_dose is None else float(normalization_dose)
    gamma = xp.full(shape, float("nan"), dtype=xp.float64, device=device)
    result = GammaResult(
        gamma=gamma,
        dta=dta,
        dose_diff=dose_diff,
        threshold=threshold,
        local=local,
        max_gamma=max_gamma,
        interp_fraction=interp_fraction,
        normalization_dose=norm,
        voi_masks=voi_masks,
        geometry=geometry,
    )
    if norm <= 0:
        return result

    # Where each reference index lies in the evaluated grid, per axis (in voxels).
    radius = max_gamma * dta
    position = [
        (np.arange(n) * r - o) / e
        for n, r, o, e in zip(shape, resolution, ev_offset, ev_resolution)
    ]
    coord_tables = [np.floor(p + 1e-9).astype(np.int64) for p in position]
    fraction_tables = [np.clip(p - c, 0.0, None) for p, c in zip(position, coord_tables)]
    on_grid_tables = [(p >= -1e-9) & (p <= n - 1 + 1e-9) for p, n in zip(position, ev_shape)]
    interior_tables = [
        (p >= radius / e) & (p <= n - 1 - radius / e)
        for p, n, e in zip(position, ev_shape, ev_resolution)
    ]

    def per_point(points: Any, tables: list[np.ndarray]) -> list[Any]:
        strides = (shape[1] * shape[2], shape[2], 1)
        return [
            xp.take(xp.asarray(tables[a], device=device), (points // strides[a]) % shape[a])
            for a in range(3)
        ]

    ref_flat = xp.reshape(ref, (-1,))
    if is_jax:
        # Built on the host and padded by repeating the last point, see _SearchState.index_xp.
        host = np.nonzero(to_numpy(ref_flat) >= threshold / 100.0 * norm)[0]
        index = np.unravel_index(host, shape)
        host = host[np.logical_and.reduce([t[i] for t, i in zip(on_grid_tables, index)])]
        if host.size:
            host = np.pad(host, (0, _bucket(host.size) - host.size), mode="edge")
        points = xp.asarray(host, device=device)
    else:
        points = xp.nonzero(ref_flat >= threshold / 100.0 * norm)[0]
        on_grid = per_point(points, on_grid_tables)
        points = points[on_grid[0] & on_grid[1] & on_grid[2]]
        del on_grid
    if points.shape[0] == 0:
        return result

    ref_values = xp.take(ref_flat, points)
    if local:
        tolerance = xp.clip(dose_diff / 100.0 * ref_values, min=1e-12)
    else:
        tolerance = dose_diff / 100.0 * norm

    pad = [math.ceil(radius / r) + 2 for r in ev_resolution]
    padded_shape = tuple(n + 2 * w for n, w in zip(ev_shape, pad))
    ev_padded = xp.zeros(padded_shape, dtype=xp.float64, device=device)
    ev_padded = scatter(ev_padded, tuple(slice(w, w + n) for n, w in zip(ev_shape, pad)), ev)
    del ev
    padded_strides = (padded_shape[1] * padded_shape[2], padded_shape[2], 1)
    padded_index = None
    for a, coord in enumerate(per_point(points, coord_tables)):
        term = (coord + pad[a]) * padded_strides[a]
        padded_index = term if padded_index is None else padded_index + term

    # The points fall into groups sharing their position within the evaluated voxels.
    ids, distinct = [], []
    for table in fraction_tables:
        values, inverse = np.unique(np.round(table, 9), return_inverse=True)
        distinct.append(values)
        ids.append(inverse.ravel())
    n_groups = math.prod(len(v) for v in distinct)
    group_fractions = group_of_point = None
    if n_groups <= _MAX_GROUPS:
        group_fractions = np.stack(np.meshgrid(*distinct, indexing="ij"), axis=-1).reshape(-1, 3)
        if n_groups > 1:
            id0, id1, id2 = per_point(points, ids)
            group_of_point = (id0 * len(distinct[1]) + id1) * len(distinct[2]) + id2

    index_xp = array_api_compat.array_namespace(np.empty(0)) if is_jax else xp
    interior = per_point(points, interior_tables)
    interior = interior[0] & interior[1] & interior[2]
    if is_jax:
        interior = to_numpy(interior)
        group_of_point = None if group_of_point is None else to_numpy(group_of_point)

    state = _SearchState(
        xp,
        xp.reshape(ev_padded, (-1,)),
        padded_strides,
        ev_shape,
        points,
        shape,
        [xp.asarray(t, device=device) for t in coord_tables],
        [xp.asarray(t, device=device) for t in fraction_tables],
        padded_index,
        group_fractions,
        group_of_point,
        ref_values,
        tolerance,
        xp.full_like(ref_values, float("inf")),
        index_xp,
    )

    active = index_xp.arange(points.shape[0], device=None if is_jax else device)
    for distance, shifts in _sphere_shells(radius, dta / interp_fraction):
        _stop_if_requested()
        gamma2 = to_numpy(state.gamma2) if is_jax else state.gamma2
        active = active[index_xp.take(gamma2, active) > (distance / dta) ** 2]
        if active.shape[0] == 0:
            break
        offsets = shifts / np.asarray(ev_resolution)
        active_interior = index_xp.take(interior, active)
        for subset, check_bounds in (
            (active[active_interior], False),
            (active[~active_interior], True),
        ):
            if subset.shape[0]:
                _search_shell(state, subset, offsets, (distance / dta) ** 2, check_bounds)

    gamma_flat = xp.reshape(gamma, (-1,))
    gamma_flat = scatter(gamma_flat, points, xp.sqrt(state.gamma2))
    result.gamma = xp.reshape(gamma_flat, shape)
    return result
