"""DICOM exporter: writes CT, RTSTRUCT and RTDOSE into a folder."""

import os
import tempfile
import logging
import warnings
from typing import Any, ClassVar, Mapping, Optional

import pydicom
import SimpleITK as sitk

from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import PlanResult, validate_result

from ..base import BaseExporter, check_export_grid
from ._export_common import (
    RT_PLAN_FILE,
    RT_STRUCT_STORAGE,
    DicomReferences,
    ExportContext,
    PlanReference,
    resolve_export_context,
)
from ._export_ct import export_ct
from ._export_cst import export_cst, validate_roi_interpreted_types
from ._export_dose import (
    export_dose,
    export_result,
    result_dose_files,
    result_labels,
)
from ._export_dvh import DvhExport
from ._export_photon_plan import export_photon_plan, is_photon_stf
from ._export_plan import export_ion_plan, is_ion_stf
from ._export_seg import export_seg
from ._helpers import find_dicom_files

logger = logging.getLogger(__name__)


def _existing_ct_info(ct: CT) -> dict:
    """Return the CT series an unexported CT was imported from (empty if unknown)."""
    info = getattr(ct, "dicom_info", None)
    series = getattr(info, "series_instance_uid", None)
    sop_uids = list(getattr(info, "sop_instance_uids", None) or [])
    if not series or not sop_uids:
        return {}
    return {"series_uid": str(series), "sop_instance_uids": sop_uids}


class ForeignDicomFolderError(ValueError):
    """The output directory holds DICOM files of another study or frame of reference.

    Raised when an export that writes neither the CT nor the structure set would add to the
    directory (see :class:`DicomExporter`).

    Attributes
    ----------
    files : list of str
        The files of another study or frame of reference.
    """

    def __init__(self, message: str, files: list[str]) -> None:
        super().__init__(message)
        self.files = files


_IDENTITY_TAGS = [
    "Modality",
    "StudyInstanceUID",
    "FrameOfReferenceUID",
    "SOPInstanceUID",
    "ReferencedRTPlanSequence",
    "ReferencedFrameOfReferenceSequence",
]


def _read_identity(path: str) -> Optional[dict]:
    """Read the identifiers of a DICOM file that tie it to a study (``None`` if unreadable)."""
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=_IDENTITY_TAGS)
    except Exception:  # noqa: BLE001 - not a readable DICOM file: neither foreign nor referencing
        return None
    # An RTSTRUCT names its frame of reference only in ReferencedFrameOfReferenceSequence.
    frames = {str(ds.get("FrameOfReferenceUID", ""))} | {
        str(item.get("FrameOfReferenceUID", ""))
        for item in ds.get("ReferencedFrameOfReferenceSequence", [])
    }
    return {
        "modality": str(ds.get("Modality", "")),
        "study": str(ds.get("StudyInstanceUID", "")),
        "frames": frames - {""},
        "sop": str(ds.get("SOPInstanceUID", "")),
        "plans": [
            str(item.ReferencedSOPInstanceUID) for item in ds.get("ReferencedRTPlanSequence", [])
        ],
    }


class DicomExporter(BaseExporter):
    """Exporter writing pyRadPlan objects as DICOM into a directory.

    Parameters
    ----------
    path : str or os.PathLike
        Output directory.
    structure_format : str, optional
        How to export a StructureSet: ``"rtstruct"`` (default) or ``"seg"``.
    metadata : DicomInfo or dict or pydicom.Dataset, optional
        Explicit DICOM metadata. Attributes set here override those of the
        CT's ``dicom_info``, which in turn override generated defaults.
    anonymize : bool, default False
        Replace patient identifiers and generate new study and frame of
        reference UIDs, consistently over all exported objects.
    overwrite : bool, default False
        Allow replacing DICOM files of the output directory (top level only; ``.dcm`` files
        and files recognized by :func:`pydicom.misc.is_dicom`); without it, a ``save`` that
        would replace or remove files raises :class:`FileExistsError`. Which files are
        affected depends on the export (see Notes); other files and subdirectories are left
        alone.
    roi_interpreted_types : dict, optional
        Maps ROI names to a Defined Term of RT ROI Interpreted Type (3006,00A4) for
        RTSTRUCT export, overriding the type derived from the VOI type and name.
        Unknown terms raise :class:`ValueError`.
    per_beam_doses : bool, default False
        With a ``result`` that holds per-beam doses (``result.beam.physical_dose``, ...), also
        write one RTDOSE per beam as ``RTDOSE_<quantity>_beam<N>.dcm`` (Dose Summation
        Type ``BEAM``, 1-based beam numbers in STF beam order).
    export_plan : bool, default True
        With an ``stf`` (and spot weights for ions), also write the RT (Ion) Plan
        (``RTPLAN.dcm``) before the doses, which then reference it.
    export_ct : bool, default True
        Write the ``ct`` (or, without one, the reference CT of the ``cst``) as a CT series.
        With ``False`` the CT is not written but still gives the other objects their
        geometry and DICOM identifiers (patient, study, frame of reference); a structure set
        then references the CT series of the CT's ``dicom_info`` (a CT imported from DICOM,
        unless anonymized), or only its frame of reference.
    dvh : bool, default False
        Add the RT DVH module to the RTDOSE files: one cumulative DVH per exported ROI
        (1000 bins from zero to the maximum dose, volumes in cm3), computed on the dose grid
        with the masks of the structures. Needs a ``cst`` exported as RTSTRUCT in the same
        call, which the DVHs reference; otherwise a warning is issued and no DVHs are written.
    grid : {"dose", "ct"}, default "dose"
        The grid of the RTDOSE files of a ``result`` (or of ``results``): ``"dose"`` writes each
        dose on the grid it is stored on, the dose grid of a plan result, cropped to the box
        that holds the dose; ``"ct"`` writes it on the CT grid of the result. A result stored
        on the CT grid is written there either way. The RT DVH module (``dvh``) is computed on
        the grid written. A ``dose=`` image is written on its own grid.
    references : DicomReferences, optional
        Instances an earlier export wrote (its :attr:`exported`), for the objects this export
        does not write: the CT series (taking precedence over the series of the CT's
        ``dicom_info``) that a structure set references, and the RTSTRUCT that the RT plan
        references when no structure set is written in this call (only if it references the
        CT series this export references). Ignored unless its study and frame of reference
        are those of this export, and always when ``anonymize`` is set.

    Attributes
    ----------
    exported : DicomReferences or None
        What the last :meth:`save` wrote: study and frame of reference, the CT series and its
        slices (if the CT was written), the RTSTRUCT (if written as RTSTRUCT) and the RT plan
        (if written). ``None`` before the first and after a failed ``save``. Pass it as
        ``references=`` to a later exporter to link its files to these.

    Notes
    -----
    ``save(result=...)`` exports the dose quantities of a :class:`~pyRadPlan.result.PlanResult`
    (a mapping of quantities is validated into one): physical dose (``physical_dose``, Dose
    Type ``PHYSICAL``) and RBE-weighted dose (``rbe_x_dose``, Dose Type ``EFFECTIVE``) as
    ``RTDOSE_<quantity>.dcm``. All other quantities are skipped with a warning, and for
    multi-scenario results only the nominal scenario (``result.quantities``) is written.
    ``save(results={name: result, ...})`` writes the doses of further named results into the
    same directory, as ``RTDOSE_<name>_<quantity>.dcm`` (per-beam files likewise) with the same
    study and frame of reference; as their weights are not those of the exported plan, they
    reference no plan.
    With ``pln`` the Dose Summation Type follows ``pln.dose_convention`` (``"per_fraction"``
    gives ``FRACTION``, ``"total"`` gives ``PLAN``); without it, ``PLAN`` is written. The
    ``dose=`` image is written as ``RTDOSE.dcm`` (Dose Type ``PHYSICAL``).

    With photon steering information, ``save`` writes an RT Plan ``RTPLAN.dcm`` (beams as
    above, weights optional) with jaws and multileaf collimators of field-based beams, or an
    open field around the bixels of bixel-based beams, which only holds the beam geometry and
    warns that it is not deliverable. There is no meterset, as photon weights have no
    calibration to monitor units. See :mod:`pyRadPlan.io.dicom._export_photon_plan`.

    With an ion ``stf`` and spot weights (``weights=`` or ``result.fluence``), ``save`` writes
    an RT Ion Plan ``RTPLAN.dcm`` (plan intent RESEARCH, unapproved) with one beam per STF
    beam (Beam Number = STF index + 1), using the isocenter of each beam and
    ``pln.num_of_fractions`` planned fractions (one, with a warning, without ``pln``). Weights
    are per fraction and written as numbers of particles, ``w * 1e6`` (Primary Dosimeter Unit
    ``NP``). The RTDOSE files of the same export reference the plan, and the plan references
    the RTSTRUCT written in the same call. Only Head First Supine is supported
    (:class:`NotImplementedError` otherwise). See :mod:`pyRadPlan.io.dicom._export_plan` for
    the geometry conventions.

    An export that writes the CT treats the directory as fresh: all its DICOM files are
    replaced. One that writes the structure set but not the CT keeps the CT series of the
    directory, which the structure set references, and replaces all other DICOM files (they
    reference the structure set, directly or through the RT plan). An export of an RT plan
    and/or doses only adds to the directory: only files of the same name are replaced, and an
    RTDOSE that references an RT plan being replaced is removed with it. Unless it writes the
    CT, an export refuses (:class:`ForeignDicomFolderError`) a directory holding DICOM files of
    another study or frame of reference. :meth:`replaced_files` lists
    what a ``save`` would replace or remove.
    """

    format: ClassVar[str] = "dcm"
    name: ClassVar[str] = "DICOM Exporter"
    extensions: ClassVar[tuple[str, ...]] = (".dcm",)
    container: ClassVar[bool] = False
    supports: ClassVar[frozenset[str]] = frozenset(
        {"ct", "cst", "dose", "result", "results", "pln", "stf", "weights"}
    )

    #: Default used when the exporter is reached via the combined handler (whose
    #: cooperative __init__ chain does not pass through DicomExporter.__init__).
    structure_format: str = "rtstruct"
    metadata: Any = None
    anonymize: bool = False
    overwrite: bool = False
    roi_interpreted_types: Optional[dict[str, str]] = None
    per_beam_doses: bool = False
    export_plan: bool = True
    export_ct: bool = True
    dvh: bool = False
    grid: str = "dose"
    references: Optional[DicomReferences] = None
    exported: Optional[DicomReferences] = None
    #: Plan referenced by the exported RTDOSE files; set by the RT plan export.
    _plan_ref: Optional[PlanReference] = None

    def __init__(  # noqa: PLR0913 - exporter options
        self,
        path,
        *,
        structure_format: str = "rtstruct",
        metadata: Any = None,
        anonymize=False,
        overwrite: bool = False,
        roi_interpreted_types: Optional[dict[str, str]] = None,
        per_beam_doses: bool = False,
        export_plan: bool = True,
        dvh: bool = False,
        export_ct: bool = True,
        references: Optional[DicomReferences] = None,
        grid: str = "dose",
    ):
        super().__init__(path)
        self.grid = check_export_grid(grid)
        self.references = references
        self.exported = None
        self.export_plan = bool(export_plan)
        self.export_ct = bool(export_ct)
        self.dvh = bool(dvh)
        self.per_beam_doses = bool(per_beam_doses)
        self.overwrite = bool(overwrite)
        self.roi_interpreted_types = validate_roi_interpreted_types(roi_interpreted_types)
        self.metadata = metadata
        self.anonymize = bool(anonymize)
        if structure_format not in ("rtstruct", "seg"):
            raise ValueError("structure_format must be 'rtstruct' or 'seg'.")
        self.structure_format = structure_format

    def save(  # noqa: PLR0913 - mirrors the saved objects
        self,
        *,
        ct: Optional[CT] = None,
        cst: Optional[StructureSet] = None,
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        results: Optional[Mapping[str, PlanResult]] = None,
        pln: Optional[Any] = None,
        stf: Optional[Any] = None,
        weights: Optional[Any] = None,
        **extra,
    ) -> None:
        plan = self.export_plan and stf is not None
        if (
            ct is None
            and cst is None
            and dose is None
            and result is None
            and not results
            and not plan
        ):
            raise ValueError(
                "Nothing to export: provide at least one of ct, cst, dose, result, results, stf."
            )
        result, results = self._validated_results(result, results)

        self.exported = None
        preset = self._plan_ref
        try:
            self.exported = self._save(ct, cst, dose, result, results, pln, stf, weights)
        finally:
            self._plan_ref = preset

    def replaced_files(  # noqa: PLR0913 - mirrors the saved objects
        self,
        *,
        ct: Optional[CT] = None,
        cst: Optional[StructureSet] = None,
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        results: Optional[Mapping[str, PlanResult]] = None,
        pln: Optional[Any] = None,
        stf: Optional[Any] = None,
        weights: Optional[Any] = None,
        **extra,
    ) -> list[str]:
        """List the existing files of the directory that :meth:`save` would replace or remove.

        Takes the arguments of :meth:`save` and writes nothing. These are all DICOM files of
        the directory if the export writes the CT, all but the CT series if it writes the
        structure set, otherwise the files of the same names and the RTDOSE files of an RT
        plan that is replaced.

        Raises
        ------
        ForeignDicomFolderError
            If an export that does not write the CT finds DICOM files of another study or
            frame of reference in the directory.
        """
        if not find_dicom_files(self.path):
            return []
        result, results = self._validated_results(result, results)
        ctx = resolve_export_context(ct, cst, self.metadata, self.anonymize)
        plan_ref = self._validate_plan(stf, pln, weights, result, ctx)
        return self._affected_files(ctx, ct, cst, dose, result, results, plan_ref)

    @staticmethod
    def _validated_results(result, results):
        return (
            validate_result(result) if result is not None else None,
            {name: validate_result(value) for name, value in (results or {}).items()},
        )

    def _save(  # noqa: PLR0913 - mirrors save
        self, ct, cst, dose, result, results, pln, stf, weights
    ) -> DicomReferences:
        directory = self.path
        ctx = resolve_export_context(ct, cst, self.metadata, self.anonymize)
        plan_ref = self._validate_plan(stf, pln, weights, result, ctx)
        if (
            ct is None
            and cst is None
            and dose is None
            and result is None
            and not results
            and plan_ref is None
        ):
            raise ValueError(
                "Nothing to export: the steering information gives no RT plan "
                "(an ion plan needs spot weights)."
            )

        affected = self._affected_files(ctx, ct, cst, dose, result, results, plan_ref)
        if affected and not self.overwrite:
            raise FileExistsError(
                f"Directory {str(directory)!r} already contains {len(affected)} DICOM file(s) "
                "that this export would replace or remove; pass overwrite=True to do so."
            )
        os.makedirs(directory, exist_ok=True)
        removed = tuple(
            identity["sop"]
            for identity in map(_read_identity, affected)
            if identity and identity["sop"]
        )
        for path in affected:
            os.remove(path)

        # A CT (or the cst's reference CT) anchors the frame of reference.
        if ct is None and cst is not None:
            ct = cst.ct_image

        refs = self._usable_references(ctx)
        ct_info = {}
        written_ct = False
        struct_ref = None
        written_struct = None
        if ct is not None and self.export_ct:
            ct_info = export_ct(ct, directory, ctx)
            written_ct = True
        elif ct is not None and not self.anonymize:
            ct_info = (refs.ct_info() if refs else {}) or _existing_ct_info(ct)

        if cst is not None:
            if self.structure_format == "seg":
                export_seg(cst, directory, ctx, ct_info)
            else:
                struct_path = export_cst(cst, directory, ctx, ct_info, self.roi_interpreted_types)
                written_struct = str(
                    pydicom.dcmread(struct_path, specific_tags=["SOPInstanceUID"]).SOPInstanceUID
                )
                struct_ref = (RT_STRUCT_STORAGE, written_struct)
        elif (
            refs is not None
            and refs.structure_set_sop_uid
            and refs.structure_set_ct_series_uid == ct_info.get("series_uid")
        ):
            struct_ref = (RT_STRUCT_STORAGE, refs.structure_set_sop_uid)

        dvh_export = None
        if self.dvh:
            if cst is not None and struct_ref is not None:
                dvh_export = DvhExport(cst, struct_ref)
            else:
                warnings.warn(
                    "DVH export needs a structure set exported as RTSTRUCT in the same call; "
                    "skipping the DVHs.",
                    stacklevel=4,
                )

        summation = "PLAN"
        if pln is not None and getattr(pln, "dose_convention", "total") == "per_fraction":
            summation = "FRACTION"

        written_plan = None
        if self.export_plan and stf is not None:
            self._export_plan(stf, pln, weights, result, directory, ctx, struct_ref)
            if self._plan_ref is not None:
                written_plan = self._plan_ref.sop_instance_uid

        if dose is not None:
            export_dose(
                dose,
                directory,
                ctx,
                summation_type=summation,
                plan_ref=self._plan_ref,
                dvh=dvh_export,
            )

        written_doses = 0
        if result is not None:
            written_doses += len(
                export_result(
                    result,
                    directory,
                    ctx,
                    summation_type=summation,
                    per_beam=self.per_beam_doses,
                    plan_ref=self._plan_ref,
                    dvh=dvh_export,
                    skipped_beams=self._plan_ref.skipped_beams if self._plan_ref else (),
                    grid=self.grid,
                )
            )
        for name, label in result_labels(results).items():
            written_doses += len(
                export_result(
                    results[name],
                    directory,
                    ctx,
                    summation_type=summation,
                    per_beam=self.per_beam_doses,
                    dvh=dvh_export,
                    name=label,
                    series_number=2 + written_doses,
                    grid=self.grid,
                )
            )
        if (
            (result is not None or results)
            and not written_doses
            and ct is None
            and cst is None
            and dose is None
        ):
            raise ValueError("The result holds no dose quantity to export.")

        return DicomReferences(
            study_uid=ctx.study_uid,
            frame_of_reference_uid=ctx.frame_uid,
            ct_series_uid=ct_info["series_uid"] if written_ct else None,
            ct_sop_uids=tuple(ct_info["sop_instance_uids"]) if written_ct else (),
            structure_set_sop_uid=written_struct,
            structure_set_ct_series_uid=ct_info.get("series_uid") if written_struct else None,
            plan_sop_uid=written_plan,
            removed_sop_uids=removed,
        )

    def _usable_references(self, ctx: ExportContext) -> Optional[DicomReferences]:
        """Return the references that belong to this export's study (none when anonymizing)."""
        refs = self.references
        if (
            refs is None
            or self.anonymize
            or refs.study_uid != ctx.study_uid
            or refs.frame_of_reference_uid != ctx.frame_uid
        ):
            return None
        return refs

    def _planned_files(self, dose, result, results, plan_ref) -> set[str]:
        """Return the (case-normalized) names of the plan and dose files this export writes."""
        names = []
        if plan_ref is not None:
            names.append(RT_PLAN_FILE)
        if dose is not None:
            names.append("RTDOSE.dcm")
        if result is not None:
            skipped = plan_ref.skipped_beams if plan_ref else ()
            names += result_dose_files(result, per_beam=self.per_beam_doses, skipped_beams=skipped)
        for name, label in result_labels(results).items():
            names += result_dose_files(results[name], per_beam=self.per_beam_doses, name=label)
        return {os.path.normcase(name) for name in names}

    def _affected_files(self, ctx, ct, cst, dose, result, results, plan_ref) -> list[str]:
        """Return the existing files this export replaces or removes (see :meth:`save`)."""
        existing = find_dicom_files(self.path)
        # Without a CT, the structure set's reference CT is written (see _save).
        if not existing or (self.export_ct and (ct is not None or cst is not None)):
            return existing
        identities = {path: _read_identity(path) for path in existing}
        foreign = [
            path
            for path, identity in identities.items()
            if identity
            and (
                identity["study"] not in ("", ctx.study_uid)
                or bool(identity["frames"] - {ctx.frame_uid})
            )
        ]
        if foreign:
            raise ForeignDicomFolderError(
                f"Directory {str(self.path)!r} holds {len(foreign)} DICOM file(s) of another "
                "study or frame of reference, so this export cannot be added to it; use "
                "another directory or write the CT as well, which replaces the DICOM files "
                "of the directory.",
                foreign,
            )
        if cst is not None:
            return [
                path
                for path, identity in identities.items()
                if identity and identity["modality"] != "CT"
            ]
        planned = self._planned_files(dose, result, results, plan_ref)
        replaced = [p for p in existing if os.path.normcase(os.path.basename(p)) in planned]
        plan_file = os.path.normcase(RT_PLAN_FILE)
        old_plans = {
            identities[p]["sop"]
            for p in replaced
            if identities[p] and os.path.normcase(os.path.basename(p)) == plan_file
        }
        orphaned = [
            p
            for p in existing
            if p not in replaced
            and identities[p]
            and old_plans.intersection(identities[p]["plans"])
        ]
        return replaced + orphaned

    def _validate_plan(self, stf, pln, weights, result, ctx) -> Optional[PlanReference]:
        """Run the plan export into a scratch directory so that errors surface before any write.

        Returns the reference to the RT plan that the export writes (``None`` if it writes
        none).
        """
        if not (self.export_plan and stf is not None):
            return None
        preset = self._plan_ref
        self._plan_ref = None
        try:
            with tempfile.TemporaryDirectory() as scratch, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._export_plan(stf, pln, weights, result, scratch, ctx, None)
            return self._plan_ref
        finally:
            self._plan_ref = preset

    def _export_plan(self, stf, pln, weights, result, directory, ctx, struct_ref) -> None:
        from pyRadPlan.stf import validate_stf  # noqa: PLC0415

        stf = validate_stf(stf)
        if weights is None and result is not None:
            weights = result.fluence
        if is_photon_stf(stf):
            # photon weights are optional: they only select beams and bixels
            self._plan_ref = export_photon_plan(
                stf, pln, weights, directory, ctx, structure_set_ref=struct_ref
            )
            return
        if not is_ion_stf(stf):
            warnings.warn(
                "The DICOM RT plan export supports ion and photon steering information only; "
                "skipping the plan export.",
                stacklevel=4,
            )
            return
        if weights is None:
            warnings.warn(
                "No spot weights (weights= or result.fluence) for the steering information; "
                "skipping the plan export.",
                stacklevel=4,
            )
            return
        self._plan_ref = export_ion_plan(
            stf, pln, weights, directory, ctx, structure_set_ref=struct_ref
        )
