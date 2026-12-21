"""Structure Set Implementation."""

import logging
import warnings
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, Literal, Union, Optional
from typing_extensions import Self
from pydantic import (
    Field,
    model_validator,
    ValidationInfo,
)

import numpy as np
import SimpleITK as sitk

from ..core import PyRadPlanBaseModel, Grid, decode_input
from ..core.resample import resample_array
from ..ct import CT, validate_ct
from . import VOI, ExternalVOI, validate_voi, DEFAULT_VOI_COLORS
from ..biology.tissues._base import TissueProperties

if TYPE_CHECKING:
    from ._on_grid import StructuresOnGrid

logger = logging.getLogger(__name__)


def _warn_overlap_is_applied(overlap_is_applied: Optional[bool]) -> None:
    if overlap_is_applied is not None:
        warnings.warn(
            "overlap_is_applied is deprecated and has no effect: the result is the same with "
            "and without overlap priorities applied.",
            DeprecationWarning,
            stacklevel=3,
        )


def _takes_part_in_overlap(voi: VOI) -> bool:
    """Whether ``voi`` cuts VOIs with a higher priority number in the overlap handling."""
    return bool(voi.objectives) and voi.overlap_handling != "ignore"


def _is_cut_by_overlap(voi: VOI) -> bool:
    """Whether ``voi`` loses voxels to VOIs with a lower priority number."""
    return bool(voi.objectives) and voi.overlap_handling == "cut"


def _warn_fully_overlapped(name: str) -> None:
    logger.warning(
        "%s: objectives defined, but the structure is fully overlapped by structures with "
        "higher overlap priority. Its objectives will not be considered during optimization.",
        name,
    )


class StructureSet(PyRadPlanBaseModel):
    """Class representing a Structure Set for a Patient."""

    vois: list[VOI] = Field(init=False, description="List of VOIs in the Structure Set")
    ct_image: CT = Field(init=False, description="Reference to the CT Image")

    @model_validator(mode="before")
    @classmethod
    def main_validator(cls, data: Any, info: ValidationInfo) -> Any:
        if data.get("vois") is None:
            raise ValueError("No cst provided. Please provide a cst.")

        if "ct_image" not in data and "ctImage" in data:
            data = {**data, "ct_image": data["ctImage"]}
            del data["ctImage"]
        if data.get("ct_image") is None:
            raise ValueError("No reference CT provided. Please provide a CT.")

        # MATLAB cell arrays can arrive as object ndarrays as well as Python lists.
        # Normalize before format detection without mutating the caller's mapping.
        if isinstance(data["vois"], np.ndarray):
            data = {**data, "vois": data["vois"].tolist()}

        # Check input format and return the appropriate context.
        context = cls._get_context(data, info)

        if context["format"] == "dicom":
            return cls._process_dicom_data(data, info)

        elif context["format"] == "matrad":
            return cls._process_matrad_data(data, info)

        elif context["format"] == "native":
            return cls._process_native_data(data, info)

        else:
            raise ValueError(
                f"Context {context['format']} not supported for StructureSet creation."
            )

    @classmethod
    def _get_context(cls, data: dict, info: ValidationInfo) -> dict:
        """Get the context for formatting the inputs."""
        supported_formats = {"dicom", "matrad", "native", "not-set"}

        # Extract context string from validation info
        if not info.context:
            context_str = "not-set"
        elif isinstance(info.context, dict):
            context_str = info.context.get("format", "not-set")
        else:
            context_str = str(info.context)

        # Validate context string
        if context_str not in supported_formats:
            raise ValueError(
                f"Context '{context_str}' not supported. "
                f"Supported contexts are: {', '.join(sorted(supported_formats - {'not-set'}))}."
            )

        # Auto-detect format if not explicitly set
        if context_str == "not-set":
            if not isinstance(data.get("vois"), list):
                context_str = "native"
            else:
                vois = data["vois"]
                if not vois:  # Empty list
                    context_str = "native"
                else:
                    first_voi = vois[0]
                    # Check for matRad format characteristics:
                    # - VOIs are not already VOI instances
                    # - First element is not a dictionary (matRad uses arrays/tuples)
                    if not all(isinstance(v, VOI) for v in vois) and not isinstance(
                        first_voi, dict
                    ):
                        context_str = "matrad"
                    else:
                        # Default to native format
                        context_str = "native"

        context = {"format": context_str}

        return context

    @classmethod
    def _process_dicom_data(cls, data: list, info: ValidationInfo) -> dict:
        """Handle data coming from dicom file handler."""
        voi_list = []
        ct = data["ct_image"]

        data["ct_image"] = validate_ct(data["ct_image"])
        # The current implementation of the DicomFileHandler returns a list:
        for i in range(len(data["vois"])):
            vdata = data["vois"][i]
            objectives = vdata[5] if len(vdata) > 5 else []
            if not isinstance(objectives, list):
                objectives = [objectives]
            # We have to use "validate_voi" so that TARGET, OAR and so on are validated correctly
            # Passing only a list of dict will result in general "VOIs" #TODO: maybe change this in the future
            target_list = ["tv", "target", "gtv", "ctv", "ptv", "boost", "tumor"]

            # Mask has 0 indexing and is already rotated in the dicom loader!
            tmp_mask = np.zeros((ct.size[2], ct.size[1], ct.size[0]), dtype=np.uint8)
            tmp_mask.flat[np.asarray(vdata[3])] = 1
            # tmp_mask = np.swapaxes(tmp_mask, 0, 2)
            mask_image = sitk.GetImageFromArray(tmp_mask)
            mask_image.CopyInformation(ct.cube_hu)
            voi = validate_voi(
                name=str(vdata[1]),
                voi_type="TARGET" if str(vdata[2]).lower() in target_list else str(vdata[2]),
                mask=mask_image,
                grid=Grid.from_sitk_image(ct.cube_hu),
                objectives=objectives,
                **vdata[4],
            )

            voi_list.append(voi)

        return {"vois": voi_list, "ct_image": ct}

    @classmethod
    def _process_matrad_data(cls, data: list, info: ValidationInfo) -> dict:
        """Handle data coming from matRad."""
        # Necessary to handle it here and not in the voi class since we need the ct_image!

        voi_list = []
        cst_data = data["vois"]
        ct = data["ct_image"]

        # A cst with a single structure is a 1xN cell in MATLAB, which the reader squeezes
        # into a flat row of columns. Column 2 is the VOI name, so a string in that position
        # means we got a bare row; wrap it so we always iterate over rows.
        if len(cst_data) > 1 and isinstance(cst_data[1], str):
            cst_data = [cst_data]

        def get_idx_list(vdata_item):
            # Wrap a single array into a list if needed
            arr = vdata_item[3]
            # cst{i,4} is a cell array, which may arrive as an object ndarray
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                arr = arr.ravel().tolist()
            # return only one scenario (3D) else: Multi-Scenario (4D)
            return (
                [np.asarray(arr, dtype=int).ravel()]
                if not isinstance(arr, list)
                else [np.asarray(a, dtype=int).ravel() for a in arr]
            )

        dim = ct.cube_hu.GetDimension()
        ct_3d = ct.cube_hu[:, :, :, 0] if dim == 4 else ct.cube_hu

        def create_mask(idx):
            # Create the ITK mask for a given index list.
            tmp_mask = np.zeros((ct.size[2], ct.size[0], ct.size[1]), dtype=np.uint8)
            tmp_mask.flat[idx - 1] = 1
            tmp_mask = np.swapaxes(tmp_mask, 1, 2)
            mask_image = sitk.GetImageFromArray(tmp_mask)
            mask_image.CopyInformation(ct_3d)
            return mask_image

        for vdata in cst_data:
            idx_list = get_idx_list(vdata)
            masks = [create_mask(idx) for idx in idx_list]

            # For 4D, we need to join the masks. We also check here if the number of masks we could
            # extract matches the number of scenarios in the CT image
            if dim == 4:
                # First check if the mask is the same for all 4D scenarios
                if len(masks) == 1:
                    masks = masks * ct.num_of_ct_scen
                # Now do a sanity check that we don't have an incompatible number of masks
                if len(masks) != ct.cube_hu.GetSize()[3]:
                    raise ValueError("Incompatible number of masks for 4D CT")
                masks = sitk.JoinSeries(*masks)
            # If it is a 3D CT, we just drop the list
            elif dim == 3:
                masks = masks[0]
            else:
                raise ValueError("Sanity Check failed -- unsupported CT dimensionality")

            # Check Objectives
            objectives = vdata[5] if len(vdata) > 5 else []
            if not isinstance(objectives, list):
                objectives = [objectives]

            props = vdata[4] if len(vdata) > 4 and isinstance(vdata[4], dict) else {}
            # matRad colors are always 0..1, but integer-typed triples like [0 0 1] would
            # otherwise be read as 0..255.
            if "visibleColor" in props:
                props = {**props, "visibleColor": np.asarray(props["visibleColor"], dtype=float)}

            voi = validate_voi(
                name=str(vdata[1]),
                voi_type=str(vdata[2]),
                mask=masks,
                grid=Grid.from_sitk_image(ct.cube_hu),
                objectives=objectives,
                **props,
            )
            voi_list.append(voi)
        return {"vois": voi_list, "ct_image": ct}

    @classmethod
    def _process_native_data(cls, data: dict, info: ValidationInfo) -> dict:
        """Handle data coming from native format."""
        data["ct_image"] = validate_ct(data["ct_image"])
        if isinstance(data["vois"], list):
            data["vois"] = [validate_voi(v) if isinstance(v, dict) else v for v in data["vois"]]
        # Handle the case where vois is supplied as a dict.
        if isinstance(data["vois"], dict):
            # Define possible keys and their validation functions
            reference_keys = {
                "ct_image": lambda val: val != data["ct_image"],
                "ctImage": lambda val: val != data["ct_image"],
                "image": lambda val: val != data["ct_image"],
                "grid": lambda val: val != Grid.from_sitk_image(data["ct_image"].cube_hu),
            }

            # Check and validate each reference key
            for key, validator in reference_keys.items():
                if key in data["vois"]:
                    value = data["vois"].pop(key)
                    if value is not None and validator(value):
                        reference_type = "CT" if "image" in key.lower() else "Grid"
                        raise ValueError(
                            f"{reference_type} mismatch between StructureSet VOIs and provided reference"
                        )
        return data

    @model_validator(mode="after")
    def check_cst(self) -> Self:
        """Check if the VOIs are valid and reference the same CT."""

        if isinstance(self.vois, list):
            for voi in self.vois:
                # Check if grids are equivalent by comparing their spatial parameters
                ct_grid = Grid.from_sitk_image(self.ct_image.cube_hu)
                if voi.grid == ct_grid:
                    continue
                elif (
                    voi.grid.resolution != ct_grid.resolution
                    or voi.grid.dimensions != ct_grid.dimensions
                    or not np.allclose(voi.grid.origin, ct_grid.origin)
                    or not np.allclose(voi.grid.direction, ct_grid.direction)
                ):
                    raise ValueError(
                        "All VOIs must reference the same spatial grid as the CT image."
                    )

        self.set_colors()
        return self

    def to_matrad(self, context: str = "mat-file") -> Any:
        """Convert the StructureSet to a matRad writeable format."""

        if context != "mat-file":
            raise ValueError(f"Context {context} not supported")

        export_cell_list = []
        for i, voi in enumerate(self.vois):
            voi_list = voi.to_matrad(context=context)
            voi_list[0] = i
            # Populate the objectives cell (matRad's cst{i,6}) from the VOI's objectives.
            # Passthrough placeholders (e.g. empty dicts from imports) have no to_matrad.
            objectives = []
            for objective in voi.objectives:
                exported = getattr(objective, "to_matrad", None)
                if exported is None:
                    continue
                serialized = exported(context=context)
                if serialized is not None:
                    objectives.append(serialized)
            voi_list[5] = objectives

            export_cell_list.append(voi_list)

        return export_cell_list

    # Additional Properties
    @property
    def voi_types(self) -> list:
        """Return the unique VOI types in the Structure Set."""
        return list({voi.voi_type for voi in self.vois})

    @property
    def num_of_scenarios(self) -> int:
        """
        Number of scenarios stored in the underlying CT.

        ``1`` for a 3D CT, ``cube_hu.GetSize()[3]`` for a 4D CT. The same
        value applies to all VOIs in this StructureSet because grid validation
        forces VOIs and CT to share dimensionality.
        """
        cube = self.ct_image.cube_hu
        if cube.GetDimension() == 4:
            return cube.GetSize()[3]
        return 1

    def _validate_scenario_arg(self, scenario: Union[int, Literal["any", "each"]]) -> None:
        """Raise ``ValueError`` if ``scenario`` is not int, ``"any"`` or ``"each"``."""
        if scenario in {"any", "each"}:
            return
        if isinstance(scenario, bool) or not isinstance(scenario, (int, np.integer)):
            raise ValueError(f'scenario must be an int or one of "any", "each"; got {scenario!r}')
        n = self.num_of_scenarios
        if scenario < 0 or scenario >= n:
            raise ValueError(f"Scenario index {scenario} is out of range [0, {n - 1}]")

    @staticmethod
    def _voi_scenario_mask_3d(voi: VOI, scenario: int) -> sitk.Image:
        """Return a 3D sitk mask for ``scenario`` of ``voi`` (no-op for 3D VOIs)."""
        if voi.mask.GetDimension() == 4:
            return voi.mask[:, :, :, scenario]
        return voi.mask

    @staticmethod
    def _union_3d_masks(masks: list[sitk.Image]) -> sitk.Image:
        """OR-combine a non-empty list of 3D ``sitk.Image`` masks."""
        out = masks[0]
        for m in masks[1:]:
            out = sitk.Or(out, m)
        return out

    def _target_vois(self) -> list[VOI]:
        return [v for v in self.vois if v.voi_type == "TARGET"]

    def optimization_target_vois(self) -> list[VOI]:
        """Targets carrying objectives, or all targets if none has any (matRad's rule)."""
        targets = self._target_vois()
        return [v for v in targets if v.objectives] or targets

    def _patient_contributing_vois(self) -> list[VOI]:
        """VOIs that define the patient outline.

        If any ``ExternalVOI`` exists it takes precedence; otherwise every
        VOI contributes.
        """
        external = [v for v in self.vois if isinstance(v, ExternalVOI)]
        return external if external else list(self.vois)

    def _union_voxels(
        self,
        vois: list[VOI],
        order: str,
        scenario: Union[int, Literal["any", "each"]],
    ) -> Union[np.ndarray, list[np.ndarray]]:
        """Union of the voxel indices of ``vois``; see :meth:`target_union_voxels`."""
        self._validate_scenario_arg(scenario)
        if not vois:
            empty = np.array([], dtype=np.int64)
            if scenario == "each" and self.num_of_scenarios > 1:
                return [empty.copy() for _ in range(self.num_of_scenarios)]
            return empty

        n_scen = self.num_of_scenarios

        if isinstance(scenario, (int, np.integer)) and not isinstance(scenario, bool):
            per_voi = [v.scenario_indices(scenario=int(scenario), order=order) for v in vois]
            return np.unique(np.concatenate(per_voi))

        if scenario == "any":
            per_voi: list[np.ndarray] = []
            for v in vois:
                per_voi.extend(v.scenario_indices(order=order))
            return np.unique(np.concatenate(per_voi))

        # scenario == "each"
        per_scen: list[np.ndarray] = []
        for s in range(n_scen):
            per_voi = [v.scenario_indices(scenario=s, order=order) for v in vois]
            per_scen.append(np.unique(np.concatenate(per_voi)))
        if n_scen == 1:
            return per_scen[0]
        return per_scen

    def _union_mask(
        self,
        vois: list[VOI],
        scenario: Union[int, Literal["any", "each"]],
    ) -> sitk.Image:
        """Union mask of the non-empty ``vois``; see :meth:`target_union_mask`."""
        n_scen = self.num_of_scenarios

        if isinstance(scenario, (int, np.integer)) and not isinstance(scenario, bool):
            return self._union_3d_masks(
                [self._voi_scenario_mask_3d(v, int(scenario)) for v in vois]
            )

        if scenario == "any":
            slices_3d: list[sitk.Image] = []
            for s in range(n_scen):
                slices_3d.extend(self._voi_scenario_mask_3d(v, s) for v in vois)
            return self._union_3d_masks(slices_3d)

        # scenario == "each"
        per_scen = [
            self._union_3d_masks([self._voi_scenario_mask_3d(v, s) for v in vois])
            for s in range(n_scen)
        ]
        if n_scen == 1:
            return per_scen[0]
        return sitk.JoinSeries(per_scen)

    def target_union_voxels(
        self,
        order: str = "sitk",
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> Union[np.ndarray, list[np.ndarray]]:
        """
        Return the union of target VOI voxel indices.

        Indices are always referenced against a 3D scenario sub-cube of size
        ``X * Y * Z``, **not** the full 4D cube.

        Parameters
        ----------
        order : str, optional
            Indexing order, ``"sitk"`` or ``"numpy"``. Defaults to ``"sitk"``.
        scenario : int or {"any", "each"}, default ``"any"``
            - ``"any"`` (default): single ndarray of the OR-union of indices
              across all scenarios. For a 3D CT this is identical to the
              legacy behavior.
            - ``"each"``: per-scenario indices. Single ndarray for a 3D CT,
              ``list[np.ndarray]`` of length :attr:`num_of_scenarios` for 4D.
            - ``int``: single ndarray of indices for that specific scenario.

        Returns
        -------
        np.ndarray
            For ``scenario`` integer or ``"any"``, or ``"each"`` on a 3D CT.
        list[np.ndarray]
            For ``"each"`` on a 4D CT.
        """
        return self._union_voxels(self._target_vois(), order, scenario)

    def target_union_mask(
        self,
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> sitk.Image:
        """
        Return the union mask of all target VOIs.

        Parameters
        ----------
        scenario : int or {"any", "each"}, default ``"any"``
            - ``"any"`` (default): 3D mask collapsing every scenario via
              logical OR.
            - ``"each"``: dim-preserving. 3D mask for a 3D CT; for a 4D CT a
              4D mask whose t-th slice is the union for scenario ``t``.
            - ``int``: 3D mask for that scenario only.

        Returns
        -------
        sitk.Image
            3D mask except when ``scenario == "each"`` and the CT is 4D.
        """
        self._validate_scenario_arg(scenario)
        target_vois = self._target_vois()
        if not target_vois:
            raise ValueError("No TARGET VOI in StructureSet")
        return self._union_mask(target_vois, scenario)

    def optimization_target_voxels(
        self,
        order: str = "sitk",
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> Union[np.ndarray, list[np.ndarray]]:
        """
        Return the voxel indices of the targets used for beam placement.

        Like :meth:`target_union_voxels`, but only targets carrying objectives count,
        or all targets if none has any, as in matRad.
        """
        return self._union_voxels(self.optimization_target_vois(), order, scenario)

    def optimization_target_mask(
        self,
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> sitk.Image:
        """
        Return the mask of the targets used for beam placement.

        Like :meth:`target_union_mask`, but only targets carrying objectives count,
        or all targets if none has any, as in matRad.
        """
        self._validate_scenario_arg(scenario)
        target_vois = self.optimization_target_vois()
        if not target_vois:
            raise ValueError("No TARGET VOI in StructureSet")
        return self._union_mask(target_vois, scenario)

    def patient_voxels(
        self,
        order: str = "sitk",
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> Union[np.ndarray, list[np.ndarray]]:
        """
        Return the union of all patient voxel indices.

        If an :class:`ExternalVOI` is present it is the sole contributor;
        otherwise every VOI contributes. Index semantics and the ``scenario``
        argument mirror :meth:`target_union_voxels`.
        """
        return self._union_voxels(self._patient_contributing_vois(), order, scenario)

    def patient_mask(
        self,
        scenario: Union[int, Literal["any", "each"]] = "any",
    ) -> sitk.Image:
        """
        Return the union mask of all patient contours.

        EXTERNAL precedence and the ``scenario`` argument mirror
        :meth:`target_union_mask`.
        """
        self._validate_scenario_arg(scenario)
        contributing = self._patient_contributing_vois()
        if not contributing:
            raise ValueError("No VOIs in StructureSet")
        return self._union_mask(contributing, scenario)

    def target_center_of_mass(
        self, scenario: int = 0, optimization_targets_only: bool = True
    ) -> np.ndarray:
        """
        Return the center of mass of the targets for one scenario.

        Parameters
        ----------
        scenario : int, optional
            Scenario index in ``[0, num_of_scenarios)``. Defaults to ``0``,
            which preserves the legacy 3D behavior and the prior 4D
            behavior of implicitly using scenario 0.
        optimization_targets_only : bool, optional
            If ``True`` (default), use :meth:`optimization_target_mask`, giving the
            default isocenter as in ``matRad_getIsoCenter``. If ``False``, use
            :meth:`target_union_mask`, i.e. all targets.

        Returns
        -------
        np.ndarray
            World-space coordinates of the center of mass, shape ``(3,)``.
        """
        self._validate_int_scenario(scenario, "target_center_of_mass")
        if optimization_targets_only:
            mask = self.optimization_target_mask(scenario=int(scenario))
        else:
            mask = self.target_union_mask(scenario=int(scenario))
        return self._center_of_mass(mask)

    def _validate_int_scenario(self, scenario: int, method: str) -> None:
        self._validate_scenario_arg(scenario)
        if not isinstance(scenario, (int, np.integer)) or isinstance(scenario, bool):
            raise ValueError(f"{method} requires an int scenario, got {scenario!r}")

    @staticmethod
    def _center_of_mass(mask_image: sitk.Image) -> np.ndarray:
        # The center of mass along an axis only needs the mask projected onto it, which is
        # much faster on large images than ndimage.center_of_mass.
        mask = sitk.GetArrayViewFromImage(mask_image)  # (z, y, x)
        along_z = mask.sum(axis=(1, 2), dtype=np.float64)
        plane = mask.sum(axis=0, dtype=np.float64)
        total = along_z.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            cm_index = tuple(
                float(np.dot(np.arange(p.size), p) / total)
                for p in (plane.sum(axis=0), plane.sum(axis=1), along_z)
            )

        cm = mask_image.TransformContinuousIndexToPhysicalPoint(cm_index)

        return np.array(cm)

    def resample_on_new_ct(self, new_ct: CT) -> Self:
        """
        Resample the StructureSet on a new CT.

        Parameters
        ----------
        new_ct : CT
            The new CT to resample the StructureSet on.

        Returns
        -------
        StructureSet
            The resampled StructureSet.
        """

        return self._with_vois(new_ct, [self._voi_on_ct(voi, new_ct) for voi in self.vois])

    def _with_vois(self, new_ct: CT, vois: list[VOI]) -> Self:
        """Structure set of ``vois`` on ``new_ct`` that keeps the other fields of this one."""
        # No model_dump here: it would evaluate every computed field (voxel indices, shape
        # statistics) of every VOI on the old grid, only to discard them.
        new_model = {name: getattr(self, name) for name in type(self).model_fields}
        new_model["ct_image"] = new_ct
        new_model["vois"] = vois
        return self.model_validate(new_model)

    def on_grid(
        self,
        grid: Grid,
        *,
        apply_overlap: bool = True,
        ct: Optional[CT] = None,
        reuse: Optional["StructuresOnGrid"] = None,
    ) -> Self:
        """
        Structures on another grid, e.g. the dose grid, as the optimization sees them.

        With ``apply_overlap`` the overlap priorities are applied on the grid of this structure
        set (:meth:`apply_overlap_priorities`) before the structures are resampled onto
        ``grid`` (nearest neighbor, phase by phase for a 4D CT, see :meth:`resample_on_new_ct`).
        The structure set itself is not modified.

        Parameters
        ----------
        grid : Grid
            Target grid.
        apply_overlap : bool, default True
            Whether to resolve overlapping structures before resampling.
        ct : CT, optional
            The CT on ``grid`` that the returned structure set references. Defaults to the CT of
            this structure set resampled onto ``grid``.
        reuse : StructuresOnGrid, optional
            Structures of an earlier calculation on this grid, e.g. ``dij.dose_grid_structures``.
            Those of its structures that are still valid for this structure set are taken from
            it, the others are computed again; the result is the same without ``reuse``.

        Returns
        -------
        StructureSet
            The structure set on ``grid``, with ``ct`` (or the resampled CT) as its CT.

        Raises
        ------
        ValueError
            If ``ct`` is not on ``grid``.
        """
        if reuse is not None:
            return reuse.structure_set(self, grid, apply_overlap=apply_overlap, ct=ct)
        new_ct = self._ct_on_grid(grid, ct)
        on_grid = self._vois_on_grid(new_ct, apply_overlap)
        return self._with_vois(new_ct, [on_grid[i] for i in range(len(self.vois))])

    def _ct_on_grid(self, grid: Grid, ct: Optional[CT] = None) -> CT:
        """``ct`` if it is on ``grid``, else this structure set's CT resampled onto it."""
        if ct is None:
            return self.ct_image.resample_to_grid(grid)
        if tuple(map(int, _phase_grid(ct).dimensions)) != tuple(map(int, grid.dimensions[:3])):
            raise ValueError("The CT is not on the target grid")
        return ct

    def _vois_on_grid(
        self,
        new_ct: CT,
        apply_overlap: bool,
        only: Optional[Collection[int]] = None,
        emptied: Optional[list[int]] = None,
    ) -> dict[int, VOI]:
        """
        Return the structures on the grid of ``new_ct`` by their index, optionally just those in ``only``.

        Resolving the overlap needs the masks of the structures that can cut the ones in
        ``only``, but it and the resampling skip all others. ``emptied`` is passed on to
        :meth:`_overlap_vois`.
        """
        vois = self._overlap_vois(only, emptied) if apply_overlap else self.vois
        indices = range(len(vois)) if only is None else sorted(only)
        return {i: self._voi_on_ct(vois[i], new_ct) for i in indices}

    @staticmethod
    def _voi_on_ct(voi: VOI, new_ct: CT) -> VOI:
        """
        Resample ``voi`` onto ``new_ct``, phase by phase for a 4D CT.

        A 3D structure on a 4D CT is repeated for every phase (matRad's convention for a
        structure set without per-phase contours).
        """
        cube = new_ct.cube_hu
        if cube.GetDimension() == 3:
            return voi._resample_on_new_ct(new_ct)
        num_phases = cube.GetSize()[3]
        phase_ct = CT(cube_hu=cube[:, :, :, 0])
        if voi.mask.GetDimension() == 4:
            if voi.mask.GetSize()[3] != num_phases:
                raise ValueError(
                    f"CT image mismatch: structure {voi.name!r} has {voi.mask.GetSize()[3]} "
                    f"phases, the CT {num_phases}"
                )
            masks = []
            for i in range(num_phases):
                phase_mask = voi.mask[:, :, :, i]
                phase_voi = voi.model_copy(
                    update={"mask": phase_mask, "grid": Grid.from_sitk_image(phase_mask)}
                )
                masks.append(phase_voi._resample_on_new_ct(phase_ct).mask)
        else:
            masks = [voi._resample_on_new_ct(phase_ct).mask] * num_phases
        grid = Grid.from_sitk_image(cube)
        mask = sitk.JoinSeries(masks)
        mask.SetOrigin(grid.origin)
        mask.SetSpacing(grid.resolution_vector)
        mask.SetDirection(grid.direction_vector)
        return voi.model_copy(update={"mask": mask, "grid": grid})

    def apply_overlap_priorities(self) -> Self:
        """
        Apply overlaps to the StructureSet.

        Only VOIs with objectives are resolved against each other: a voxel is removed
        from a VOI with objectives if it also belongs to a VOI with objectives and a
        lower overlap priority number. VOIs without objectives neither take voxels from
        other VOIs nor lose any, so they keep their full masks.

        A VOI's ``overlap_handling`` refines this: with ``"keep"`` the VOI keeps its
        voxels but still takes voxels from VOIs with higher priority numbers, with
        ``"ignore"`` it is left out of the overlap handling like a VOI without objectives.

        Returns
        -------
        StructureSet
            The StructureSet with overlaps applied.
        """

        if not self.vois:
            return self.model_copy(deep=True)

        return self.model_copy(deep=True, update={"vois": self._overlap_vois()})

    def _overlap_vois(
        self, only: Optional[Collection[int]] = None, emptied: Optional[list[int]] = None
    ) -> list[VOI]:
        """
        Return the VOIs after :meth:`apply_overlap_priorities`, without copying the structure set.

        A VOI that is cut (:func:`_is_cut_by_overlap`) loses exactly the voxels of the VOIs
        with a strictly lower priority number that take part in the overlap handling
        (:func:`_takes_part_in_overlap`), and nothing else influences its mask.

        Parameters
        ----------
        only : collection of int, optional
            Indices of the VOIs to resolve. The other VOIs are returned as they are and only
            take part in cutting those in ``only``, so VOIs with a higher priority number than
            all of them are not even looked at.
        emptied : list of int, optional
            Receives the indices of the VOIs that lose all their voxels. Without it, the loss is
            logged as a warning.
        """
        if not self.vois:
            return []

        selected = None if only is None else set(only)
        if selected is not None and not selected:
            return list(self.vois)
        last_priority = (
            None if selected is None else max(self.vois[i].overlap_priority for i in selected)
        )

        ix_sorted = np.argsort([v.overlap_priority for v in self.vois], kind="stable")

        # Work on numpy arrays, since sitk's mask filters do not support 4D images
        shape = sitk.GetArrayViewFromImage(self.vois[ix_sorted[0]].mask).shape
        # union of the VOIs with objectives and a strictly lower priority number
        carving_mask = np.zeros(shape, dtype=bool)
        # union of the VOIs with objectives in the current priority group
        group_mask = np.zeros(shape, dtype=bool)
        group_priority = self.vois[ix_sorted[0]].overlap_priority

        new_vois = list(self.vois) if selected is not None else [None] * len(self.vois)

        for ix_voi in ix_sorted:
            curr_voi = self.vois[ix_voi]
            if last_priority is not None and curr_voi.overlap_priority > last_priority:
                break
            if selected is None or ix_voi in selected:
                curr_voi = curr_voi.model_copy()
            if curr_voi.overlap_priority != group_priority:
                carving_mask = carving_mask | group_mask
                group_mask = np.zeros(shape, dtype=bool)
                group_priority = curr_voi.overlap_priority

            new_vois[ix_voi] = curr_voi
            if not _takes_part_in_overlap(curr_voi):
                continue

            orig_mask = sitk.GetArrayViewFromImage(curr_voi.mask) > 0
            group_mask = group_mask | orig_mask

            if _is_cut_by_overlap(curr_voi) and carving_mask.any():
                if selected is not None and ix_voi not in selected:
                    continue
                curr_mask = orig_mask & ~carving_mask
                curr_voi.mask = curr_mask.astype(np.uint8)
                if orig_mask.any() and not curr_mask.any():
                    if emptied is None:
                        _warn_fully_overlapped(curr_voi.name)
                    else:
                        emptied.append(int(ix_voi))

        return new_vois

    def create_body_seg(
        self, threshold: float = -200.0, name: str = "BODY", voi_type="OAR"
    ) -> Self:
        """
        Create a body segmentation from CT data based on a HU threshold.

        This method generates a body contour by thresholding the CT image,
        identifying the largest connected component (main body), and filling
        internal air cavities (like lungs) slice by slice to handle cases
        where the scan is cut off.

        Parameters
        ----------
        threshold : float, optional
            HU threshold value for body segmentation. Voxels with HU values above
            this threshold are considered part of the body. Default is -200.0 HU
            (approximately air/tissue boundary).
        name : str, optional
            Name for the body VOI. Default is "BODY".
        voi_type : str, optional
            Type of the VOI to create. Default is "OAR".

        Returns
        -------
        Self
            Updated StructureSet with the body segmentation added.
        """
        # Segment the Body Contour using the provided threshold
        max_value = sitk.GetArrayViewFromImage(self.ct_image.cube_hu).max()
        binary_segmentation = sitk.BinaryThreshold(
            self.ct_image.cube_hu, threshold, float(max_value * 1.1)
        )

        # Step 1: Label connected components
        labeled = sitk.ConnectedComponent(binary_segmentation)

        # Step 2: Compute statistics
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(labeled)

        # Step 3: Identify label with largest number of pixels
        largest_label = max(stats.GetLabels(), key=stats.GetNumberOfPixels)

        # Step 4: Create binary mask of largest component
        body_segmentation = sitk.Equal(labeled, largest_label)

        # Step 5: Fill holes slice by slice to handle cases where scan is cut off
        # (e.g. cutting of lungs results in not enclosing the entire lung volume)
        size = body_segmentation.GetSize()
        filled_slices = []

        for slice_idx in range(size[2]):  # Iterate through z-direction
            # Extract 2D slice
            slice_2d = sitk.Extract(
                body_segmentation,
                size=[size[0], size[1], 0],  # 2D slice
                index=[0, 0, slice_idx],
            )

            # Fill holes in this 2D slice
            filled_slice = sitk.BinaryFillhole(slice_2d)
            filled_slices.append(filled_slice)

        # Join all slices back into 3D volume
        body_segmentation = sitk.JoinSeries(filled_slices)

        body_voi_data = {
            "name": name,
            "ct_image": self.ct_image,
            "mask": body_segmentation,
            "voi_type": voi_type,
            "tissue_properties": TissueProperties(),
        }

        body_voi = validate_voi(body_voi_data)

        # Add to existing VOIs
        self.vois = self.vois + [body_voi]

    def get_tissue_data(
        self, resample_grid: Optional[Grid] = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare reference alpha, beta, tissue indices and classes together.

        A voxel that several VOIs share gets the values of the VOI with the lowest
        overlap priority number. One VOI-label volume is resampled using nearest
        neighbors. Label zero denotes unassigned voxels: their alpha/beta are
        zero and their tissue index is zero, preserving the separate getters'
        conventions. The structure set is not modified.

        Parameters
        ----------
        resample_grid : Grid, optional
            Target grid for nearest-neighbor label resampling.

        Returns
        -------
        alpha, beta : numpy.ndarray
            Reference LQ parameters, each shaped (num_voxels, num_ct_scenarios).
        tissue_indices : numpy.ndarray
            Integer class indices with the same shape as alpha and beta.
        classes : numpy.ndarray
            Distinct tissue properties in original first-occurrence order.
        """
        classes = self.get_tissue_classes()
        class_list = list(classes)
        labels = np.zeros(
            (int(np.prod(self.ct_image.size)), self.ct_image.num_of_ct_scen), dtype=np.int64
        )
        alpha = np.zeros(len(self.vois) + 1)
        beta = np.zeros(len(self.vois) + 1)
        tissue = np.zeros(len(self.vois) + 1, dtype=np.int64)
        for label, voi in self._labeled_vois_highest_priority_last():
            for phase, indices in enumerate(voi.scenario_indices(order="numpy")):
                labels[indices, phase] = label
            alpha[label] = voi.tissue_properties.alpha_x
            beta[label] = voi.tissue_properties.beta_x
            tissue[label] = class_list.index(voi.tissue_properties)
        if resample_grid is not None:
            labels = self._resample_scenario_columns(labels, resample_grid)
        return alpha[labels], beta[labels], tissue[labels], classes

    def get_reference_lq_params(
        self, overlap_is_applied: Optional[bool] = None, resample_grid: Optional[Grid] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the reference LQ parameters (alpha_x and beta_x) for the given CT.

        A voxel that several VOIs share gets the parameters of the VOI with the lowest
        overlap priority number.

        Parameters
        ----------
        overlap_is_applied : bool, optional
            Deprecated, has no effect: the result is the same with and without overlap
            priorities applied.
        resample_grid : Grid, optional
            Grid to resample the parameters onto (nearest neighbor), e.g. the dose grid.

        Returns
        -------
        alpha, beta : numpy.ndarray
            Shaped (num_voxels, num_ct_scenarios), voxels in numpy order.
        """
        _warn_overlap_is_applied(overlap_is_applied)
        num_voxels = np.prod(self.ct_image.size)
        # One column per CT scenario, filled from the VOI masks of that scenario
        num_ct_scen = self.ct_image.num_of_ct_scen
        alpha = np.zeros((num_voxels, num_ct_scen))
        beta = np.zeros((num_voxels, num_ct_scen))
        for _, voi in self._labeled_vois_highest_priority_last():
            for scen, ix in enumerate(voi.scenario_indices(order="numpy")):
                alpha[ix, scen] = voi.tissue_properties.alpha_x
                beta[ix, scen] = voi.tissue_properties.beta_x

        if resample_grid is not None:
            alpha = self._resample_scenario_columns(alpha, resample_grid)
            beta = self._resample_scenario_columns(beta, resample_grid)

        return alpha, beta

    def _labeled_vois_highest_priority_last(self) -> list[tuple[int, VOI]]:
        """Return the VOIs with 1-based labels, highest overlap priority last.

        Writing per-voxel values in this order lets the VOI with the lowest overlap
        priority number win voxels that several VOIs share. That VOI keeps the voxel in
        :meth:`apply_overlap_priorities`, since only a lower number takes voxels away, so
        the result is the same with and without overlap priorities applied.

        VOIs with ``overlap_handling="ignore"`` are left out of the overlap handling and of
        this list, so they never take voxels' tissue data from the other VOIs.
        """
        labeled = [
            (label, voi)
            for label, voi in enumerate(self.vois, 1)
            if voi.overlap_handling != "ignore"
        ]
        return sorted(labeled, key=lambda item: -item[1].overlap_priority)

    def _resample_scenario_columns(self, values: np.ndarray, target_grid: Grid) -> np.ndarray:
        """Nearest-neighbor resample each scenario column of a (num_voxels, num_scen) array."""
        # the columns live on one 3D phase of the CT, also when the CT itself is 4D
        original_grid = _phase_grid(self.ct_image)
        return np.stack(
            [
                resample_array(
                    column.reshape(original_grid.dimensions[::-1]),
                    reference_grid=original_grid,
                    interpolator=sitk.sitkNearestNeighbor,
                    target_grid=target_grid,
                ).ravel()
                for column in values.T
            ],
            axis=1,
        )

    def get_tissue_class_indices(
        self, overlap_is_applied: Optional[bool] = None, resample_grid: Optional[Grid] = None
    ) -> np.ndarray:
        """
        Get the tissue class index of every voxel of the CT.

        Indices refer to :meth:`get_tissue_classes`. A voxel that several VOIs share gets
        the class of the VOI with the lowest overlap priority number; voxels outside every
        VOI get index 0.

        Parameters
        ----------
        overlap_is_applied : bool, optional
            Deprecated, has no effect: the result is the same with and without overlap
            priorities applied.
        resample_grid : Grid, optional
            Grid to resample the indices onto (nearest neighbor), e.g. the dose grid.

        Returns
        -------
        np.ndarray
            Indices of shape (num_voxels, num_ct_scenarios), voxels in numpy order.
        """

        _warn_overlap_is_applied(overlap_is_applied)
        num_voxels = np.prod(self.ct_image.size)
        # One column per CT scenario, filled from the VOI masks of that scenario
        num_ct_scen = self.ct_image.num_of_ct_scen
        ix = np.zeros((num_voxels, num_ct_scen), dtype=np.int64)
        tissue_classes = list(self.get_tissue_classes())
        for _, voi in self._labeled_vois_highest_priority_last():
            tissue_ix = tissue_classes.index(voi.tissue_properties)
            for scen, voxels in enumerate(voi.scenario_indices(order="numpy")):
                ix[voxels, scen] = tissue_ix

        if resample_grid is not None:
            ix = self._resample_scenario_columns(ix, resample_grid)

        return ix

    def get_tissue_classes(self) -> np.ndarray:
        """
        Get the distinct tissue properties of the VOIs, in order of first occurrence.

        Tissues are told apart by (NaN-aware) equality, so VOIs whose tissue properties
        are equal share one class.

        Returns
        -------
        np.ndarray
            1D object array of :class:`TissueProperties`.
        """
        classes: list[TissueProperties] = []
        for voi in self.vois:
            if voi.tissue_properties not in classes:
                classes.append(voi.tissue_properties)
        tissue_classes = np.empty(len(classes), dtype=object)
        tissue_classes[:] = classes
        return tissue_classes

    def set_colors(self) -> Self:
        """Assign colors from ``DEFAULT_VOI_COLORS`` to VOIs lacking ``color``.

        Colors are popped in order from the predefined list for each VOI type, skipping
        any color already taken by another VOI. If the list is exhausted the last color
        in the list is reused. Explicitly set ``color`` values are preserved, and so is an
        auto-assigned color that is still free, so revalidating the structure set (e.g.
        after a VOI was retyped or removed) does not recolor the remaining VOIs.
        """
        # Per-type pool of unused predefined colors.
        pool: dict[str, list[tuple[int, int, int]]] = {
            t: list(palette) for t, palette in DEFAULT_VOI_COLORS.items()
        }
        for voi in self.vois:
            if "color" in voi.model_fields_set:
                color = tuple(voi.color)
                if color in pool.get(voi.voi_type, []):
                    pool[voi.voi_type].remove(color)

        unassigned = []
        for voi in self.vois:
            if "color" not in voi.model_fields_set:
                remaining = pool.get(voi.voi_type, [])
                color = tuple(voi.color)
                if color in remaining:
                    remaining.remove(color)
                else:
                    unassigned.append(voi)

        for voi in unassigned:
            palette = DEFAULT_VOI_COLORS.get(voi.voi_type, [(128, 128, 128)])
            remaining = pool.setdefault(voi.voi_type, list(palette))
            new_color = remaining.pop(0) if remaining else palette[-1]
            if tuple(voi.color) != new_color:
                voi.color = new_color
                # The assignment marks the field as set; keep "set" meaning "explicitly
                # chosen" so consumers can still tell a default color from a picked one.
                voi.model_fields_set.discard("color")

        return self


def _phase_grid(ct: CT) -> Grid:
    """Grid of one phase of ``ct``: its 3D geometry, also for a 4D CT."""
    cube = ct.cube_hu
    return Grid.from_sitk_image(cube[:, :, :, 0] if cube.GetDimension() == 4 else cube)


def create_cst(
    cst_data: Union[dict[str, Any], StructureSet, None] = None,
    ct: Union[CT, dict, None] = None,
    **kwargs,
) -> StructureSet:
    """
    Create a StructureSet from various input types.

    Parameters
    ----------
    cst_data : Union[dict[str, Any], StructureSet, None] , optional
        The input data to create the CT object from. Can be a dictionary,
        existing CT object, file path, or None.

    ct : Union[CT,dict,None], CT, None], optional
        The input data to create the CT object from. Can be a dictionary,
        existing CT object, or None.

    **kwargs
        Additional keyword arguments to create the CT object.

    Returns
    -------
    cst
        A StructureSet object created from the input data or keyword arguments.
    """

    if isinstance(cst_data, StructureSet):
        if ct is None:
            return cst_data
        ct = validate_ct(ct)
        if cst_data.ct_image == ct:
            return cst_data
        if _phase_grid(cst_data.ct_image) == _phase_grid(ct):
            # same voxel grid: attach the structures to this CT; a 3D structure set on a 4D CT
            # is repeated for every phase
            return cst_data.resample_on_new_ct(ct)
        raise ValueError("CT image mismatch between StructureSet and provided CT")
    elif isinstance(cst_data, dict):
        cst_data = {**decode_input(cst_data), **kwargs}
        if ct is not None or not {"ct_image", "ctImage"} & cst_data.keys():
            cst_data.pop("ctImage", None)
            cst_data["ct_image"] = ct
    else:
        cst_data = {"vois": cst_data, "ct_image": ct, **kwargs}
    return StructureSet(**cst_data)


def validate_cst(
    cst_data: Union[dict[str, Any], StructureSet, None] = None,
    ct: Union[CT, dict, None] = None,
    **kwargs,
) -> StructureSet:
    """
    Validate a StructureSet.

    Parameters
    ----------
    cst_data : Union[dict[str, Any], StructureSet, None] , optional
        The input data to create the CT object from. Can be a dictionary,
        existing CT object, file path, or None.

    ct : Union[CT,dict,None], CT, None], optional
        The input data to create the CT object from. Can be a dictionary,
        existing CT object, or None.

    **kwargs
        Additional keyword arguments to create the CT object.

    Returns
    -------
    cst
        A StructureSet object created from the input data or keyword arguments.
    """
    return create_cst(cst_data, ct, **kwargs)
