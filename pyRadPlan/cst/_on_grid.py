"""Structures resampled onto a grid, kept to be reused."""

import hashlib
import logging
import warnings
from typing import Optional
from typing_extensions import Self

import numpy as np
import SimpleITK as sitk
from pydantic import Field, field_validator

from ..core import Grid, PyRadPlanBaseModel, fingerprint_values
from ..ct import CT
from ._cst import (
    StructureSet,
    _is_cut_by_overlap,
    _takes_part_in_overlap,
    _warn_fully_overlapped,
)
from ._voi import VOI

logger = logging.getLogger(__name__)


def _ct_grid_of(cst: StructureSet) -> Grid:
    """Grid of the CT of ``cst``, with the phases of a 4D CT."""
    return Grid.from_sitk_image(cst.ct_image.cube_hu)


def _mask_digest(mask: sitk.Image) -> str:
    """Content hash of the voxels a mask holds, nonzero values being inside."""
    values = sitk.GetArrayViewFromImage(mask)
    if values.dtype == np.uint8 and values.max(initial=0) <= 1:
        # reading the bytes of a 0/1 mask as booleans saves a pass over the volume
        inside = values.view(np.bool_)
    else:
        inside = values != 0
    # SHA-256 condenses the packed bits several times faster than the BLAKE2b of the fingerprint
    return fingerprint_values(values.shape, hashlib.sha256(np.packbits(inside)).digest())


def _voi_keys(
    cst: StructureSet, grid: Grid, ct_grid: Grid, apply_overlap: bool, num_phases: int
) -> list[str]:
    """
    Geometry key of every structure for its voxels on ``grid``.

    The key hashes everything the voxels depend on: the target grid, the grid of the CT the
    structure set lives on (also its phases), the CT phases of the target, the ``apply_overlap``
    flag and the structure's mask. With overlap priorities it hashes the structure's priority,
    handling and whether it has objectives as well, and, if the structure is cut, the same data
    of every other structure that cuts it: those that take part in the overlap handling and
    have a strictly lower priority number, taking away exactly their voxels (see
    ``StructureSet._overlap_vois``). A structure that is not cut keeps its full mask, so it
    depends on nothing else. Objective parameters never enter the key; the objectives matter
    only as present or absent.
    """
    context = fingerprint_values(grid, ct_grid, apply_overlap, num_phases)
    digests = [_mask_digest(voi.mask) for voi in cst.vois]
    if not apply_overlap:
        return [fingerprint_values(context, digest) for digest in digests]

    tokens = [
        (digest, voi.overlap_priority, voi.overlap_handling, bool(voi.objectives))
        for digest, voi in zip(digests, cst.vois)
    ]
    carving = [
        (token, voi.overlap_priority)
        for token, voi in zip(tokens, cst.vois)
        if _takes_part_in_overlap(voi)
    ]
    keys = []
    for token, voi in zip(tokens, cst.vois):
        cutting = ()
        if _is_cut_by_overlap(voi):
            cutting = tuple(
                sorted(other for other, priority in carving if priority < voi.overlap_priority)
            )
        keys.append(fingerprint_values(context, token, cutting))
    return keys


def _voxels_of(mask: sitk.Image) -> list[np.ndarray]:
    """Linear indices of the voxels of a mask, one array per phase, one if all are alike."""
    values = sitk.GetArrayViewFromImage(mask)
    phases = [values] if values.ndim == 3 else list(values)
    voxels = [np.flatnonzero(phase) for phase in phases]
    if len(voxels) > 1 and all(np.array_equal(voxels[0], other) for other in voxels[1:]):
        voxels = voxels[:1]
    dtype = np.int32 if phases[0].size <= np.iinfo(np.int32).max else np.int64
    return [indices.astype(dtype, copy=False) for indices in voxels]


def _mask_from_voxels(voxels: list[np.ndarray], cube: sitk.Image) -> sitk.Image:
    """Binary mask on the grid of ``cube`` (3D, or 4D with phases) from linear voxel indices."""
    shape = cube.GetSize()[:3][::-1]
    num_phases = cube.GetSize()[3] if cube.GetDimension() == 4 else 1
    if len(voxels) not in {1, num_phases}:
        raise ValueError(f"{len(voxels)} voxel lists for {num_phases} CT phases")
    array = np.zeros((num_phases, *shape), dtype=np.uint8)
    for phase in range(num_phases):
        array[phase].reshape(-1)[voxels[phase if len(voxels) > 1 else 0]] = 1
    mask = sitk.GetImageFromArray(array[0] if cube.GetDimension() == 3 else array, isVector=False)
    mask.CopyInformation(cube)
    return mask


class VOIOnGrid(PyRadPlanBaseModel):
    """
    One structure on a grid.

    Attributes
    ----------
    name : str
        Name of the structure.
    index : int
        Position of the structure in the structure set the record was built from.
    key : str
        Geometry key: hash of everything the voxels depend on (see
        :meth:`StructuresOnGrid.valid_vois`).
    voxels : list[numpy.ndarray]
        Linear indices of the voxels the structure covers on the grid, in C order of the
        ``(z, y, x)`` array of one CT phase, one array per CT phase. A single array holds a
        structure that is the same in all phases, also for a 4D CT.
    fully_overlapped : bool
        Whether overlap priorities took all voxels of the structure, which has objectives, so
        that they cannot be considered in an optimization.
    """

    name: str
    index: int
    key: str
    voxels: list[np.ndarray]
    fully_overlapped: bool = False

    @field_validator("voxels")
    @classmethod
    def _check_voxels(cls, voxels: list[np.ndarray]) -> list[np.ndarray]:
        if not voxels:
            raise ValueError("A structure needs voxel indices of at least one CT phase")
        for indices in voxels:
            if indices.ndim != 1 or indices.dtype.kind not in "iu":
                raise ValueError("Voxel indices must be 1D integer arrays")
        return voxels


class StructuresOnGrid(PyRadPlanBaseModel):
    """
    The structures of a structure set on another grid, e.g. the dose grid, to reuse them.

    Resolving overlap priorities and resampling the structures onto the dose grid is the same
    in every optimization and result analysis of a plan. This record keeps the voxels of every
    structure on the grid together with a key of the geometry they stem from, so that later
    uses take over the structures that are still valid for the structure set at hand and only
    compute the others. The dose engines store it in
    :attr:`~pyRadPlan.dij.Dij.dose_grid_structures`.

    Only the geometry decides whether a structure is valid, see :meth:`valid_vois`:
    changing objectives, their parameters or reference images does not invalidate it. The
    structures are binary: a voxel is inside if its mask is nonzero.

    Attributes
    ----------
    grid : Grid
        The grid the structures were resampled onto.
    ct_grid : Grid
        The grid of the CT of the structure set, with its phases for a 4D CT.
    num_phases : int
        CT phases of the CT on ``grid``.
    apply_overlap : bool
        Whether overlap priorities were applied before resampling.
    vois : list[VOIOnGrid]
        The structures in the order of the structure set.
    """

    grid: Grid
    ct_grid: Grid
    num_phases: int = Field(default=1, ge=1)
    apply_overlap: bool = True
    vois: list[VOIOnGrid]

    @classmethod
    def from_structure_set(
        cls,
        cst: StructureSet,
        grid: Grid,
        *,
        apply_overlap: bool = True,
        ct: Optional[CT] = None,
    ) -> Self:
        """
        Resample the structures of ``cst`` onto ``grid`` and record them.

        The structures are those of :meth:`StructureSet.on_grid`.

        Parameters
        ----------
        cst : StructureSet
            The structure set.
        grid : Grid
            Target grid, e.g. the dose grid.
        apply_overlap : bool, default True
            Whether to apply overlap priorities before resampling.
        ct : CT, optional
            The CT on ``grid``, whose phases the structures follow. Defaults to the CT of
            ``cst`` resampled onto ``grid``.

        Returns
        -------
        StructuresOnGrid
            The record.
        """
        new_ct = cst._ct_on_grid(grid, ct)
        emptied: list[int] = []
        on_grid = cst._vois_on_grid(new_ct, apply_overlap, emptied=emptied)
        ct_grid, num_phases = _ct_grid_of(cst), new_ct.num_of_ct_scen
        keys = _voi_keys(cst, grid, ct_grid, apply_overlap, num_phases)
        return cls(
            grid=grid,
            ct_grid=ct_grid,
            num_phases=num_phases,
            apply_overlap=apply_overlap,
            vois=[
                VOIOnGrid(
                    name=voi.name,
                    index=i,
                    key=keys[i],
                    voxels=_voxels_of(on_grid[i].mask),
                    fully_overlapped=i in emptied,
                )
                for i, voi in enumerate(cst.vois)
            ],
        )

    def valid_vois(
        self,
        cst: StructureSet,
        grid: Optional[Grid] = None,
        *,
        apply_overlap: Optional[bool] = None,
        ct: Optional[CT] = None,
    ) -> list[bool]:
        """
        Which structures of ``cst`` the record holds the voxels of on ``grid``.

        A structure is valid if the record holds a structure of the same geometry key, and
        none is if the grid, the CT grid, the CT phases or ``apply_overlap`` differ. The key
        of a structure hashes its mask and the target grid, the grid of the CT the mask lives
        on and the CT phases of the target. With overlap priorities it hashes its overlap
        priority, handling and whether it has objectives, and, if it is cut, the same of
        every structure that cuts it, i.e. of the structures with objectives that do not
        ignore overlaps and have a strictly lower priority number. The key does not depend on
        names, colors, types, other structures that cannot cut it or objectives and their
        parameters. A changed higher-priority structure thus invalidates the structures it
        cuts and only those.

        Parameters
        ----------
        cst : StructureSet
            The structure set to check.
        grid : Grid, optional
            The target grid. Defaults to the grid of the record.
        apply_overlap : bool, optional
            Whether overlap priorities are applied. Defaults to the setting of the record.
        ct : CT, optional
            The CT on ``grid`` whose phases the structures follow. Defaults to the phases of
            the CT of ``cst``.

        Returns
        -------
        list[bool]
            One entry per structure of ``cst``.
        """
        entries = self._matching_entries(cst, *self._target(cst, grid, apply_overlap, ct))
        return [entry is not None for entry in entries]

    def structure_set(
        self,
        cst: StructureSet,
        grid: Optional[Grid] = None,
        *,
        apply_overlap: Optional[bool] = None,
        ct: Optional[CT] = None,
    ) -> StructureSet:
        """
        Return the structures of ``cst`` on ``grid``, taking the valid ones from the record.

        The result equals ``cst.on_grid(grid, apply_overlap=apply_overlap, ct=ct)``. Neither
        ``cst`` nor the record is modified, and the structures themselves (names, types,
        objectives, ...) are those of ``cst``.

        Parameters
        ----------
        cst : StructureSet
            The structure set.
        grid : Grid, optional
            The target grid. Defaults to the grid of the record.
        apply_overlap : bool, optional
            Whether to apply overlap priorities. Defaults to the setting of the record.
        ct : CT, optional
            The CT on ``grid`` that the returned structure set references. Defaults to the CT of
            ``cst`` resampled onto ``grid``.

        Returns
        -------
        StructureSet
            The structure set on ``grid``.
        """
        grid, apply_overlap, ct_grid, num_phases = self._target(cst, grid, apply_overlap, ct)
        new_ct = cst._ct_on_grid(grid, ct)
        entries = self._matching_entries(cst, grid, apply_overlap, ct_grid, num_phases)
        stale = [i for i, entry in enumerate(entries) if entry is None]
        recomputed = cst._vois_on_grid(new_ct, apply_overlap, only=stale) if stale else {}
        logger.debug(
            "Structures on the grid: %d of %d taken from the record, %d computed",
            len(entries) - len(stale),
            len(entries),
            len(stale),
        )
        vois = [
            recomputed[i] if entry is None else _voi_from_voxels(cst.vois[i], entry, new_ct)
            for i, entry in enumerate(entries)
        ]
        return cst._with_vois(new_ct, vois)

    def _target(
        self,
        cst: StructureSet,
        grid: Optional[Grid],
        apply_overlap: Optional[bool],
        ct: Optional[CT],
    ) -> tuple[Grid, bool, Grid, int]:
        """Target grid, overlap flag, CT grid and CT phases of a use, defaulting to the record's."""
        return (
            self.grid if grid is None else grid,
            self.apply_overlap if apply_overlap is None else bool(apply_overlap),
            _ct_grid_of(cst),
            (cst.ct_image if ct is None else ct).num_of_ct_scen,
        )

    def _matching_entries(
        self,
        cst: StructureSet,
        grid: Grid,
        apply_overlap: bool,
        ct_grid: Grid,
        num_phases: int,
    ) -> list[Optional[VOIOnGrid]]:
        """Return the record's structure of the same key for every structure of ``cst``, or None."""
        if (
            self.apply_overlap != apply_overlap
            or self.num_phases != num_phases
            or self.grid != grid
            or self.ct_grid != ct_grid
        ):
            return [None] * len(cst.vois)
        by_key = {entry.key: entry for entry in self.vois}
        keys = _voi_keys(cst, grid, ct_grid, apply_overlap, num_phases)
        return [by_key.get(key) for key in keys]


def _voi_from_voxels(voi: VOI, entry: VOIOnGrid, new_ct: CT) -> VOI:
    """``voi`` with the voxels of ``entry`` on the grid of ``new_ct``."""
    cube = new_ct.cube_hu
    if entry.fully_overlapped:
        _warn_fully_overlapped(voi.name)
    for indices in entry.voxels:
        if not indices.size:
            warnings.warn("Resampling created an empty structure")
    return voi.model_copy(
        update={
            "mask": _mask_from_voxels(entry.voxels, cube),
            "grid": Grid.from_sitk_image(cube),
        }
    )
