"""Export a dose distribution as a DICOM RTDOSE file."""

import os
import re
import warnings

import numpy as np
import SimpleITK as sitk
from typing import Any, Iterable, Literal, Optional, Sequence

from pydicom.dataset import Dataset
from pydicom.tag import Tag
from pydicom.uid import generate_uid
from pydicom.valuerep import format_number_as_ds

from pyRadPlan.result import PlanResult

from ..base import check_export_grid
from ._export_dvh import DvhExport, add_dvh_module
from ._export_common import (
    RT_DOSE_STORAGE,
    ExportContext,
    PlanReference,
    populate_common,
    direction_to_orientation,
    ds_list,
)

_UINT16_MAX = 2**16 - 1


def _frame_offsets(dose: sitk.Image, orientation: list) -> list:
    """Grid frame offsets: frame positions projected on the slice normal, relative to frame 0."""
    normal = np.cross(orientation[:3], orientation[3:])
    origin = np.array(dose.TransformIndexToPhysicalPoint((0, 0, 0)))
    return [
        float(np.dot(np.array(dose.TransformIndexToPhysicalPoint((0, 0, k))) - origin, normal))
        for k in range(dose.GetSize()[2])
    ]


def _nonzero_box(pixels: np.ndarray) -> tuple[slice, slice, slice]:
    """Index ranges ``(z, y, x)`` of the nonzero voxels' box, with a voxel of margin where it fits."""
    nonzero = np.nonzero(pixels)
    if not nonzero[0].size:
        return tuple(slice(0, n) for n in pixels.shape)
    return tuple(
        slice(max(int(i.min()) - 1, 0), min(int(i.max()) + 2, n))
        for i, n in zip(nonzero, pixels.shape)
    )


def _referenced_plan_sequence(
    plan_ref: PlanReference, summation: str, beam_number: Optional[int]
) -> list:
    item = Dataset()
    item.ReferencedSOPClassUID = plan_ref.sop_class_uid
    item.ReferencedSOPInstanceUID = plan_ref.sop_instance_uid
    if summation != "PLAN":
        group = Dataset()
        group.ReferencedFractionGroupNumber = plan_ref.fraction_group_number
        if summation == "BEAM":
            beam = Dataset()
            beam.ReferencedBeamNumber = beam_number
            group.ReferencedBeamSequence = [beam]
        item.ReferencedFractionGroupSequence = [group]
    return [item]


def export_dose(  # noqa: PLR0913 - DICOM dose attributes
    dose: sitk.Image,
    directory: str,
    ctx: ExportContext,
    *,
    file_name: str = "RTDOSE.dcm",
    dose_type: str = "PHYSICAL",
    summation_type: str = "PLAN",
    comment: Optional[str] = None,
    series_number: int = 2,
    plan_ref: Optional[PlanReference] = None,
    beam_number: Optional[int] = None,
    dvh: Optional[DvhExport] = None,
) -> str:
    """
    Write a dose distribution as a multi-frame DICOM RTDOSE file.

    The dose is stored as 16-bit integers scaled by Dose Grid Scaling, on the smallest box
    of the dose grid that holds every voxel with a nonzero stored value, plus one voxel of
    zero dose around it (where the grid has one), so that interpolating the stored dose onto
    another grid still falls off to zero as the full grid would. Readers treat the region
    outside the box as zero dose, so nothing is lost.

    Parameters
    ----------
    dose : sitk.Image
        The dose distribution (in Gy). Flipped and oblique grids are supported.
    directory : str
        Output directory.
    ctx : ExportContext
        Shared identifiers.
    file_name : str
        Name of the written file.
    dose_type : str
        DICOM Dose Type, e.g. ``"PHYSICAL"`` or ``"EFFECTIVE"``.
    summation_type : str
        DICOM Dose Summation Type (``"PLAN"``, ``"FRACTION"`` or ``"BEAM"``).
    comment : str, optional
        Dose Comment; also used as the series description.
    series_number : int
        Series number.
    plan_ref : PlanReference, optional
        Plan to reference in the Referenced RT Plan Sequence.
    beam_number : int, optional
        Beam number of a ``"BEAM"`` dose (required with ``plan_ref``).
    dvh : DvhExport, optional
        Structures to write the RT DVH module for (one cumulative DVH per structure,
        computed from the dose as stored in the file).

    Returns
    -------
    str
        The path of the written RTDOSE file.
    """
    arr = sitk.GetArrayFromImage(dose).astype(np.float64)  # (z, y, x)

    finite = np.isfinite(arr)
    if not finite.all():
        warnings.warn(
            f"Dose contains {int((~finite).sum())} non-finite voxel(s); they are written as 0.",
            stacklevel=2,
        )
        arr = np.where(finite, arr, 0.0)
    max_value = float(arr.max()) if arr.size else 0.0
    if max_value > 0:
        # DoseGridScaling is a DS (16 characters at most), so quantize it before use.
        scaling = float(format_number_as_ds(max_value / _UINT16_MAX))
        # Divide in float64; clip guards against float rounding overflowing uint16.
        pixels = np.clip(np.round(arr / scaling), 0, _UINT16_MAX).astype("<u2")
    else:
        scaling = 1.0
        pixels = np.zeros_like(arr, dtype="<u2")

    box_z, box_y, box_x = _nonzero_box(pixels)
    stored_grid = dose[box_x, box_y, box_z]
    nz, ny, nx = pixels[box_z, box_y, box_x].shape
    spacing = stored_grid.GetSpacing()
    orientation = direction_to_orientation(stored_grid.GetDirection())
    position = stored_grid.TransformIndexToPhysicalPoint((0, 0, 0))

    ds = Dataset()
    populate_common(
        ds,
        ctx,
        RT_DOSE_STORAGE,
        generate_uid(),
        "RTDOSE",
        series_number,
        comment or "pyRadPlan dose - research use only",
    )
    ds.OperatorsName = ""

    ds.InstanceNumber = 1
    ds.ImagePositionPatient = ds_list(position)
    ds.ImageOrientationPatient = ds_list(orientation)
    ds.PixelSpacing = ds_list([spacing[1], spacing[0]])  # row (y), column (x)
    ds.SliceThickness = ds_list([spacing[2]])[0]

    ds.Rows = ny
    ds.Columns = nx
    ds.NumberOfFrames = nz
    ds.FrameIncrementPointer = Tag(0x3004, 0x000C)  # -> GridFrameOffsetVector
    ds.GridFrameOffsetVector = ds_list(_frame_offsets(stored_grid, orientation))

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    ds.DoseUnits = "GY"
    ds.DoseType = dose_type
    ds.DoseSummationType = summation_type
    if comment:
        ds.DoseComment = comment
    ds.DoseGridScaling = scaling
    if plan_ref is not None:
        ds.ReferencedRTPlanSequence = _referenced_plan_sequence(
            plan_ref, summation_type, beam_number
        )

    if dvh is not None:
        # On the full grid: structures may reach beyond the stored box.
        stored = sitk.GetImageFromArray(pixels.astype(np.float64) * scaling)
        stored.CopyInformation(dose)
        add_dvh_module(ds, stored, dose_type, dvh)

    ds.PixelData = np.ascontiguousarray(pixels[box_z, box_y, box_x]).tobytes()

    out_path = os.path.join(directory, file_name)
    ds.save_as(out_path, enforce_file_format=True)
    return out_path


#: Result key -> DICOM Dose Type of the dose quantities that are exported.
RESULT_DOSE_TYPES = {"physical_dose": "PHYSICAL", "rbe_x_dose": "EFFECTIVE"}


def _safe_label(name: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", name).strip("._") or "unnamed"


def result_labels(names: Iterable[str]) -> dict[str, str]:
    """Map result names to distinct labels that are safe in file names."""
    labels: dict[str, str] = {}
    taken: set[str] = set()
    for name in names:
        base = label = _safe_label(name)
        i = 2
        while label.lower() in taken:
            label = f"{base}_{i}"
            i += 1
        taken.add(label.lower())
        labels[name] = label
    return labels


def _distribution(
    result: PlanResult, quantity: str, index: Optional[int], grid: str
) -> Optional[Any]:
    """Return a quantity (or its per-beam entry) of *result* as stored or on the CT grid."""
    if grid == "ct":
        return result.ct_quantity(quantity, beam=index)
    if index is None:
        return result.quantities[quantity]
    return result.beam_quantities[quantity][index]


def _dose_items(
    result: PlanResult,
    per_beam: bool,
    skipped_beams: Sequence[int],
    name: Optional[str],
    grid: str = "dose",
) -> list[tuple[str, str, str, Optional[int], Any]]:
    """List ``(file name, quantity, dose type, beam index or None, distribution)`` of a result."""
    prefix = f"{_safe_label(name)}_" if name is not None else ""
    items: list[tuple[str, str, str, Optional[int], Any]] = []
    for quantity, dose_type in RESULT_DOSE_TYPES.items():
        if quantity in result.quantities:
            distribution = _distribution(result, quantity, None, grid)
            items.append(
                (f"RTDOSE_{prefix}{quantity}.dcm", quantity, dose_type, None, distribution)
            )
    if per_beam:
        for quantity, dose_type in RESULT_DOSE_TYPES.items():
            for index in range(len(result.beam_quantities.get(quantity, ()))):
                if index not in skipped_beams:
                    file_name = f"RTDOSE_{prefix}{quantity}_beam{index + 1}.dcm"
                    distribution = _distribution(result, quantity, index, grid)
                    items.append((file_name, quantity, dose_type, index, distribution))
    return items


def result_dose_files(
    result: PlanResult,
    *,
    per_beam: bool = False,
    skipped_beams: Sequence[int] = (),
    name: Optional[str] = None,
) -> list[str]:
    """Return the file names :func:`export_result` writes for *result* (same arguments)."""
    return [item[0] for item in _dose_items(result, per_beam, skipped_beams, name)]


def export_result(  # noqa: PLR0913 - export options
    result: PlanResult,
    directory: str,
    ctx: ExportContext,
    *,
    summation_type: str = "PLAN",
    per_beam: bool = False,
    plan_ref: Optional[PlanReference] = None,
    dvh: Optional[DvhExport] = None,
    skipped_beams: Sequence[int] = (),
    name: Optional[str] = None,
    series_number: int = 2,
    grid: Literal["dose", "ct"] = "dose",
) -> list[str]:
    """
    Write the dose quantities of a plan result as RTDOSE files.

    Physical dose is written with Dose Type ``PHYSICAL`` and RBE-weighted dose with
    ``EFFECTIVE`` as ``RTDOSE_<quantity>.dcm``. Other quantities (LET, effect, alpha, ...)
    are skipped with a warning, as are the scenarios of ``result.scenario_quantities``
    beyond the nominal one. With ``per_beam``, the per-beam quantities are written as
    ``RTDOSE_<quantity>_beam<N>.dcm`` with Dose Summation Type ``BEAM``, except for the
    beams in ``skipped_beams`` (0-based, left out of the plan export). With ``dvh``, every
    file also gets the RT DVH module. With a result ``name``, the files are called
    ``RTDOSE_<name>_<quantity>[_beam<N>].dcm`` (the name made safe for file names) and the
    quantity in the Dose Comment is followed by the name, so that the doses of several
    results can share a directory. ``series_number`` is the Series Number of the first file.
    ``grid`` chooses the grid of the files: ``"dose"`` (default) writes every dose on the grid it
    is stored on, which is the dose grid of a plan result (cropped to the box with dose, see
    :func:`export_dose`), ``"ct"`` on the CT grid of the result
    (:meth:`~pyRadPlan.result.PlanResult.ct_quantity`; a result on the CT grid is written
    as it is either way).

    Returns
    -------
    list of str
        The paths of the written files.
    """
    quantities = {*result.quantities, *result.beam_quantities, *result.scenario_quantities}
    skipped = sorted(quantity for quantity in quantities if quantity not in RESULT_DOSE_TYPES)
    if skipped:
        warnings.warn(
            f"DICOM RTDOSE export skips non-dose quantities: {', '.join(skipped)}.",
            stacklevel=3,
        )
    if any(
        sum(v is not None for v in result.scenario_quantities.get(quantity, ())) > 1
        for quantity in RESULT_DOSE_TYPES
    ):
        warnings.warn(
            "DICOM RTDOSE export writes the nominal scenario only; "
            "the other scenarios of the result are skipped.",
            stacklevel=3,
        )

    check_export_grid(grid)
    items = _dose_items(result, per_beam, skipped_beams, name, grid)
    if per_beam and not any(item[3] is not None for item in items):
        warnings.warn("per_beam_doses requested, but the result has no per-beam doses.")
    tag = f" ({name})" if name is not None else ""
    written = []
    for offset, (file_name, quantity, dose_type, index, distribution) in enumerate(items):
        if index is None:
            options: dict[str, Any] = {
                "summation_type": summation_type,
                "comment": f"{quantity}{tag}",
            }
        else:
            number = plan_ref.beam_number(index) if plan_ref else index + 1
            options = {
                "summation_type": "BEAM",
                "comment": f"{quantity} beam {index + 1}{tag}",
                "beam_number": number,
            }
        written.append(
            export_dose(
                distribution.values,
                directory,
                ctx,
                file_name=file_name,
                dose_type=dose_type,
                series_number=series_number + offset,
                plan_ref=plan_ref,
                dvh=dvh,
                **options,
            )
        )
    return written
