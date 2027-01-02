"""Export of a patient as DICOM, binary images or a workspace (GUI "Export").

Both frontends build their Export dialogs from :func:`export_options`: per export kind, the
parts the session can write (CT, structures, plan, doses, ...), the dose quantities and the
kind's options, each with whether it is available and why not. The user's choice comes back
as a *selection* ``{"kind", "parts", "doses", "options"}``, written to a path by
:func:`prepare_export_path` (Qt) or into a download by :func:`export_bundle` (web).

- ``dicom``: CT series, structure set (RTSTRUCT or SEG), RT (Ion) Plan of the active result
  and RTDOSE files, written together into one folder so they reference each other. The doses
  of the active result reference the plan, those of other results are named
  ``RTDOSE_<result>_<quantity>.dcm`` and reference none, as their weights are not the
  plan's. An export without the CT keeps the folder's CT series, one without CT and
  structures adds to the folder (see :func:`existing_files`). The study and frame of reference are kept on the CT's
  ``dicom_info``, the UIDs of the written instances in the session
  (:class:`~pyRadPlan.app._export_records.DicomExportRecords`), so that a later export of the
  session links to an earlier one.
- ``binary``: ``ct.<ext>``, one binary mask per structure in ``masks/`` and one image per
  dose in ``doses/`` (NIfTI, NRRD or MetaImage), the folder Import Binary Patient reads.
- ``workspace``: the chosen workspace objects in one HDF5 or pickle file.

The doses of both are written on the grid they are stored on, the dose grid of a plan result,
unless the option ``dose_grid`` is off: then they are resampled onto the CT grid
(:meth:`~pyRadPlan.result.PlanResult.ct_quantity`). A result stored on the CT grid is written
there either way.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
from typing import Any, Mapping, Optional

import numpy as np

from ._io import (
    EXPORT_FORMATS,
    MIME_ZIP,
    _dicom_plan,
    _file_result,
    _safe_name,
    _sitk,
    _zip_folder,
    dicom_position_reason,
    module_missing,
    sitk_missing,
    unique_stems,
)
from ._session import Operation, PreconditionError

logger = logging.getLogger(__name__)

EXPORT_KINDS = ("dicom", "binary", "workspace")

KIND_LABELS = {
    "dicom": "DICOM",
    "binary": "Binary images",
    "workspace": "Workspace",
}

KIND_DESCRIPTIONS = {
    "dicom": "CT, structures, RT plan and doses as DICOM, for planning systems and viewers",
    "binary": "CT, one mask per structure and doses as image files (NIfTI, NRRD, MetaImage)",
    "workspace": "pyRadPlan objects in one file, to continue working later",
}

#: Image formats of a binary export: (format, label, extension).
BINARY_FORMATS = (
    ("nifti", "NIfTI (*.nii.gz)", ".nii.gz"),
    ("nrrd", "NRRD (*.nrrd)", ".nrrd"),
    ("meta", "MetaImage (*.mha)", ".mha"),
)

#: Subfolders of a binary export (Import Binary Patient reads ``masks``, not ``doses``).
BINARY_MASK_FOLDER = "masks"
BINARY_DOSE_FOLDER = "doses"


def _part(part_id: str, label: str, reason: Optional[str], *, locked: bool = False) -> dict:
    return {
        "id": part_id,
        "label": label,
        "available": reason is None,
        "reason": reason,
        "default": reason is None,
        "locked": locked and reason is None,
    }


def _choice(value: str, label: str, reason: Optional[str] = None) -> dict:
    return {"value": value, "label": label, "available": reason is None, "reason": reason}


def _choice_option(option_id: str, label: str, choices: list[dict]) -> dict:
    first = next((c["value"] for c in choices if c["available"]), choices[0]["value"])
    return {"id": option_id, "label": label, "type": "choice", "choices": choices, "value": first}


def _bool_option(option_id: str, label: str, value: bool = False, tooltip: str = "") -> dict:
    option = {"id": option_id, "label": label, "type": "bool", "value": value}
    if tooltip:
        option["tooltip"] = tooltip
    return option


#: The option of the DICOM and binary kinds that chooses the grid of the doses.
DOSE_GRID_OPTION = _bool_option(
    "dose_grid",
    "Export doses on the dose grid",
    True,
    "Write the doses on the grid they were calculated on, which is smaller than the CT grid; "
    "unticked, they are resampled onto the CT grid. A dose stored on the CT grid (imported, "
    "or from a calculation with the result grid set to the CT grid) is written there either way",
)


def _dose_entries(ws: Any, dicom: bool) -> list[dict]:
    """List the dose quantities of all results, the active result first (DICOM: dose types)."""
    from pyRadPlan.io.dicom._export_dose import RESULT_DOSE_TYPES  # noqa: PLC0415
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415

    from ._results import full_quantities, quantity_meta  # noqa: PLC0415

    entries = []
    for key in full_quantities(ws.result_entries()):
        tag, quantity = split_result_key(key)
        if dicom and quantity not in RESULT_DOSE_TYPES:
            continue
        label = quantity_meta(key, ("", ""), suffixes=("_beam",))[0] or quantity
        result = tag or ws.active_result
        entries.append({"key": key, "label": f"{label} ({result})", "result": result})
    return entries


def _plan_missing(ws: Any) -> Optional[str]:
    """Why the RT plan of the active result cannot be exported, ``None`` if it can.

    A photon plan needs the steering information (its weights are optional); an ion plan
    also needs the spot weights of the active result, matching the steering information.
    """
    if ws.pln is None or ws.stf is None:
        return "Needs a plan with steering information (Calc. Dose Influence)"
    position_reason = dicom_position_reason(ws.ct)
    if position_reason is not None:
        return position_reason
    from pyRadPlan.io.dicom._export_photon_plan import is_photon_stf  # noqa: PLC0415

    if is_photon_stf(ws.stf):
        return None
    weights = ws.result.fluence if ws.result is not None else None
    if weights is None:
        return "An ion plan needs the spot weights of an optimized result (Optimize)"
    if np.size(weights) != ws.stf.total_number_of_bixels:
        return "The spot weights of the active result do not fit the steering information"
    return None


def _dicom_kind(ws: Any) -> dict:
    reason = module_missing("pydicom")
    if reason is None and ws.ct is None:
        reason = "Load a CT first"
    plan_reason = _plan_missing(ws)
    doses = _dose_entries(ws, dicom=True)
    parts = [
        _part("ct", "CT series", None if ws.ct is not None else "No CT"),
        _part("cst", "Structure set", None if ws.cst is not None else "No structure set"),
        _part("plan", f"RT plan ({ws.active_result})", plan_reason),
        _part(
            "doses",
            "Doses (RTDOSE)",
            None if doses else "No physical or RBE-weighted dose in the results",
        ),
    ]
    rtstruct = module_missing("contourpy")
    options = [
        _choice_option(
            "structure_format",
            "Structures as",
            [_choice("rtstruct", "RTSTRUCT (contours)", rtstruct), _choice("seg", "SEG (masks)")],
        ),
        dict(DOSE_GRID_OPTION),
        _bool_option(
            "dvh",
            "Add DVHs to the RTDOSE files",
            tooltip="Needs the structure set as RTSTRUCT in the same export",
        ),
        _bool_option(
            "anonymize",
            "Anonymize",
            tooltip="Replace the patient identifiers and generate new study UIDs",
        ),
    ]
    return {"parts": parts, "doses": doses, "options": options, "reason": reason}


def _binary_kind(ws: Any) -> dict:
    reason = sitk_missing("WriteImage")
    if reason is None and ws.ct is None:
        reason = "Load a CT first"
    doses = _dose_entries(ws, dicom=False)
    parts = [
        _part("ct", "CT image", None if ws.ct is not None else "No CT"),
        _part(
            "cst",
            "Structure masks (one file per structure)",
            None if ws.cst is not None else "No structure set",
        ),
        _part("doses", "Doses", None if doses else "No dose in the results"),
    ]
    options = [
        _choice_option(
            "format", "Image format", [_choice(f, label) for f, label, _ in BINARY_FORMATS]
        ),
        dict(DOSE_GRID_OPTION),
    ]
    return {"parts": parts, "doses": doses, "options": options, "reason": reason}


def _workspace_kind(ws: Any) -> dict:
    reason = None if ws.ct is not None else "Load a CT first"
    has_dij = ws.stf is not None or ws.dij is not None
    parts = [
        _part("ct", "CT", None if ws.ct is not None else "No CT", locked=True),
        _part(
            "cst", "Structures and objectives", None if ws.cst is not None else "No structure set"
        ),
        _part("pln", "Plan", None if ws.pln is not None else "No plan"),
        _part(
            "dij",
            "Steering information and dose influence",
            None if has_dij else "No steering information or dose influence",
        ),
        _part("results", "Results", None if ws.results else "No result"),
    ]
    formats = [
        _choice(entry.format, entry.label, entry.reason())
        for entry in EXPORT_FORMATS
        if entry.object == "workspace"
    ]
    if all(not f["available"] for f in formats):
        reason = reason or formats[0]["reason"]
    return {
        "parts": parts,
        "doses": [],
        "options": [_choice_option("format", "Format", formats)],
        "reason": reason,
    }


def export_options(session: Any) -> dict[str, Any]:
    """Return what each export kind can write in the session's current state.

    ``{"kinds": [{"kind", "label", "description", "available", "reason", "parts": [{"id",
    "label", "available", "reason", "default", "locked"}], "doses": [{"key", "label",
    "result"}], "options": [{"id", "label", "type": "choice" | "bool", "value",
    "choices"?}]}]}``. A locked part is always exported (the CT of a workspace).
    """
    ws = session.workspace
    kinds = []
    for kind, build in (
        ("dicom", _dicom_kind),
        ("binary", _binary_kind),
        ("workspace", _workspace_kind),
    ):
        spec = build(ws)
        reason = spec.pop("reason")
        kinds.append(
            {
                "kind": kind,
                "label": KIND_LABELS[kind],
                "description": KIND_DESCRIPTIONS[kind],
                "available": reason is None,
                "reason": reason,
                **spec,
            }
        )
    return {"kinds": kinds}


def _kind_spec(session: Any, kind: str) -> dict:
    if kind not in EXPORT_KINDS:
        raise ValueError(f"Unknown export kind {kind!r}; use one of {list(EXPORT_KINDS)}")
    return next(k for k in export_options(session)["kinds"] if k["kind"] == kind)


def _resolve(session: Any, selection: Mapping[str, Any]) -> dict[str, Any]:
    """Check a selection against the session; return kind, parts, doses and options."""
    kind = str(selection.get("kind", ""))
    spec = _kind_spec(session, kind)
    if not spec["available"]:
        raise PreconditionError(
            f"Cannot export {KIND_LABELS[kind]}: {spec['reason']}", "not_available"
        )
    parts_by_id = {p["id"]: p for p in spec["parts"]}
    parts = list(dict.fromkeys(selection.get("parts") or []))
    unknown = [p for p in parts if p not in parts_by_id]
    if unknown:
        raise ValueError(f"Unknown parts {unknown} for {kind}; use some of {list(parts_by_id)}")
    unavailable = [p for p in parts if not parts_by_id[p]["available"]]
    if unavailable:
        reasons = "; ".join(
            f"{parts_by_id[p]['label']}: {parts_by_id[p]['reason']}" for p in unavailable
        )
        raise PreconditionError(f"Cannot export {reasons}", "not_available")
    parts += [p["id"] for p in spec["parts"] if p["locked"] and p["id"] not in parts]
    doses: list[str] = []
    if "doses" in parts:
        offered = [d["key"] for d in spec["doses"]]
        requested = selection.get("doses")
        doses = offered if requested is None else list(dict.fromkeys(requested))
        missing = [d for d in doses if d not in offered]
        if missing:
            raise ValueError(f"No dose {missing} to export as {kind}; available: {offered}")
        if not doses:
            parts.remove("doses")
    if not parts:
        raise PreconditionError("Select at least one part to export", "no_data")
    options = {o["id"]: o["value"] for o in spec["options"]}
    for key, value in dict(selection.get("options") or {}).items():
        option = next((o for o in spec["options"] if o["id"] == key), None)
        if option is None:
            raise ValueError(f"Unknown option {key!r} for {kind}")
        if option["type"] == "choice":
            choice = next((c for c in option["choices"] if c["value"] == value), None)
            if choice is None:
                raise ValueError(f"{key} must be one of {[c['value'] for c in option['choices']]}")
            if not choice["available"]:
                raise PreconditionError(
                    f"Cannot use {choice['label']}: {choice['reason']}", "not_available"
                )
            options[key] = value
        else:
            options[key] = bool(value)
    return {"kind": kind, "parts": parts, "doses": doses, "options": options}


def _capture(session: Any, choice: Mapping[str, Any]) -> dict[str, Any]:
    """Capture the objects a resolved selection writes (the compute step reads only these)."""
    from ._results import full_quantities  # noqa: PLC0415

    ws = session.workspace
    parts = choice["parts"]
    data: dict[str, Any] = {"ct": ws.ct}
    if choice["kind"] == "workspace":
        objects = {"ct": ws.ct}
        if "cst" in parts:
            objects["cst"] = ws.cst
        if "pln" in parts:
            objects["pln"] = ws.pln
        if "dij" in parts:
            objects.update(stf=ws.stf, dij=ws.dij)
        if "results" in parts:
            objects.update(result=ws.result, results=ws.results, active_result=ws.active_result)
        data["objects"] = {k: v for k, v in objects.items() if v is not None}
        return data
    data["cst"] = ws.cst if "cst" in parts else None
    grid = "stored" if choice["options"]["dose_grid"] else "ct"
    images = full_quantities(ws.result_entries(), grid, choice["doses"])
    data["doses"] = {key: images[key] for key in choice["doses"]}
    if choice["kind"] == "dicom":
        data["plan"] = _dicom_plan(ws) if "plan" in parts else {"pln": ws.pln}
        data["active_name"] = ws.active_result
        anonymize = choice["options"]["anonymize"]
        data["references"] = None if anonymize else session.dicom_records.references(ws.ct, ws.cst)
    return data


def _workspace_entry(fmt: str):
    return next(e for e in EXPORT_FORMATS if e.object == "workspace" and e.format == fmt)


def _binary_extension(fmt: str) -> str:
    return next(ext for f, _, ext in BINARY_FORMATS if f == fmt)


def _file_name(name: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", name).strip("._") or "unnamed"


def binary_files(
    choice: Mapping[str, Any], data: Mapping[str, Any], folder: str
) -> dict[str, Any]:
    """Return the images of a binary export by the path they are written to."""
    ext = _binary_extension(choice["options"]["format"])
    files: dict[str, Any] = {}
    if "ct" in choice["parts"]:
        files[os.path.join(folder, f"ct{ext}")] = data["ct"].cube_hu
    cst = data.get("cst")
    if cst is not None:
        for stem, voi in zip(unique_stems(_file_name(voi.name) for voi in cst.vois), cst.vois):
            files[os.path.join(folder, BINARY_MASK_FOLDER, f"{stem}{ext}")] = voi.mask
    doses = data.get("doses", {})
    for stem, image in zip(unique_stems(map(_file_name, doses)), doses.values()):
        files[os.path.join(folder, BINARY_DOSE_FOLDER, f"{stem}{ext}")] = image
    return files


def _write_binary(choice: Mapping[str, Any], data: Mapping[str, Any], folder: str) -> list[str]:
    sitk = _sitk()
    written = []
    for path, image in binary_files(choice, data, folder).items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sitk.WriteImage(image, path, useCompression=True)
        written.append(path)
    return written


def _dicom_export(
    choice: Mapping[str, Any], data: Mapping[str, Any], folder: str, overwrite: bool
) -> tuple[Any, dict[str, Any]]:
    """Return the exporter of a DICOM selection into *folder* and the objects it saves.

    The active result's doses reference the plan; those of the other results go in as
    ``results`` and reference none. Unexported, the CT still gives the others geometry and
    DICOM identifiers.
    """
    from pyRadPlan.io.dicom import DicomExporter  # noqa: PLC0415
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415
    from pyRadPlan.result import validate_result  # noqa: PLC0415

    options = choice["options"]
    parts = choice["parts"]
    groups: dict[str, dict[str, Any]] = {}
    for key, image in data.get("doses", {}).items():
        tag, quantity = split_result_key(key)
        groups.setdefault(tag, {})[quantity] = image

    objects: dict[str, Any] = {"ct": data["ct"]}
    if data.get("cst") is not None:
        objects["cst"] = data["cst"]
    if "plan" in parts:
        objects.update(data["plan"])
    else:
        objects["pln"] = data["plan"].get("pln")
    if "" in groups:
        objects["result"] = validate_result(groups.pop(""))
    if groups:
        objects["results"] = {tag: validate_result(doses) for tag, doses in groups.items()}
    exporter = DicomExporter(
        folder,
        structure_format=options["structure_format"],
        anonymize=options["anonymize"],
        overwrite=overwrite,
        export_ct="ct" in parts,
        export_plan="plan" in parts,
        dvh=options["dvh"],
        references=data.get("references"),
    )
    return exporter, objects


def _has_dicom_content(parts: Any, objects: Mapping[str, Any]) -> bool:
    return "ct" in parts or any(
        objects.get(key) is not None for key in ("cst", "result", "results", "stf")
    )


def _write_dicom(
    choice: Mapping[str, Any], data: Mapping[str, Any], folder: str, overwrite: bool
) -> tuple[list[str], Any]:
    """Write CT, structures, plan and the doses of all selected results into *folder*.

    Returns the paths written and what the exporter wrote (``DicomReferences``).
    """
    exporter, objects = _dicom_export(choice, data, folder, overwrite)
    if not _has_dicom_content(choice["parts"], objects):
        return [folder], None
    exporter.save(**objects)
    return [folder], exporter.exported


def _write(
    choice: Mapping[str, Any], data: Mapping[str, Any], target: str, overwrite: bool
) -> tuple[list[str], Any]:
    """Write the selection; returns the paths written and, for DICOM, what was written."""
    kind = choice["kind"]
    if kind == "workspace":
        from pyRadPlan.io import save_data  # noqa: PLC0415

        entry = _workspace_entry(choice["options"]["format"])
        options = dict(entry.options) or None
        save_data(
            file_name=target, format=entry.format, exporter_options=options, **data["objects"]
        )
        return [target], None
    if kind == "binary":
        return _write_binary(choice, data, target), None
    return _write_dicom(choice, data, target, overwrite)


def _record_export(session: Any, data: Mapping[str, Any], written: Any) -> None:
    """Keep what a DICOM export wrote, on the thread owning the workspace (the commit).

    The study and frame of reference go to the CT's ``dicom_info`` where it has none, the
    instances to the session's records.
    """
    ct = data["ct"]
    ct.fill_dicom_uids(written.study_uid, written.frame_of_reference_uid)
    session.dicom_records.record(ct, data.get("cst"), written)


def _committer(session: Any, choice: Mapping[str, Any], data: Mapping[str, Any]):
    """Return the commit of an export operation, computing ``(result, written)``.

    An anonymized export is self-contained: it records nothing, but the instances it removed
    from the folder are forgotten like those of any export.
    """
    dicom = choice["kind"] == "dicom"
    keep = dicom and not choice["options"]["anonymize"]

    def commit(outcome: tuple[Any, Any]) -> Any:
        value, written = outcome
        if keep and written is not None:
            _record_export(session, data, written)
        elif dicom and written is not None:
            session.dicom_records.forget(written.removed_sop_uids)
        return value

    return commit


def existing_files(choice: Mapping[str, Any], data: Mapping[str, Any], target: str) -> list[str]:
    """Return the files of a folder export into *target* that it would replace or remove.

    A DICOM export of the CT replaces all DICOM files of the folder, one of the structures
    without the CT all but its CT series; one of plan and doses only adds to the folder,
    replacing the files of the same names and removing the doses of a replaced plan.

    Raises
    ------
    PreconditionError
        ``"foreign_folder"`` for an export without the CT into a folder holding DICOM files
        of another study or frame of reference (the files are in ``data``).
    """
    if choice["kind"] == "binary":
        return [p for p in binary_files(choice, data, target) if os.path.exists(p)]
    if choice["kind"] == "dicom":
        from pyRadPlan.io.dicom import ForeignDicomFolderError  # noqa: PLC0415

        exporter, objects = _dicom_export(choice, data, target, False)
        if not _has_dicom_content(choice["parts"], objects):
            return []
        try:
            return exporter.replaced_files(**objects)
        except ForeignDicomFolderError as exc:
            raise PreconditionError(
                f"The folder holds DICOM files of another study or frame of reference, so "
                f"this export cannot be added to it:\n{target}\n\nChoose another folder, or "
                "include the CT, which replaces the folder's DICOM files.",
                "foreign_folder",
                data={"files": exc.files},
            ) from exc
        except Exception:  # noqa: BLE001 - the export reports its errors when it runs
            logger.debug("Could not list the files a DICOM export replaces", exc_info=True)
    return []


def export_target_is_folder(kind: str) -> bool:
    """Whether an export of *kind* is written into a folder (else into one file)."""
    return kind != "workspace"


def export_extension(selection: Mapping[str, Any]) -> str:
    """Return the file ending of a workspace export (``""`` for the folder kinds)."""
    if selection.get("kind") != "workspace":
        return ""
    fmt = dict(selection.get("options") or {}).get("format", "hdf5")
    return _workspace_entry(fmt).extension


def _label(kind: str) -> str:
    return f"Exporting {KIND_LABELS[kind]}"


def prepare_export_path(
    session: Any, selection: Mapping[str, Any], path: Any, overwrite: bool = False
) -> Operation:
    """Export the selection to *path*: a folder (DICOM, binary) or a file (workspace).

    A workspace file without an ending gets the format's. Files the export would replace or
    remove (:func:`existing_files`) raise :class:`PreconditionError` ``"exists"`` (with the
    files in ``data``) unless *overwrite* is set; an export that adds to a folder of another
    study without the CT raises ``"foreign_folder"`` regardless. The commit returns the paths written and,
    for DICOM, keeps what was written for later exports of the session.
    """
    choice = _resolve(session, selection)
    data = _capture(session, choice)
    target = os.fspath(path)
    if choice["kind"] == "workspace":
        extension = export_extension(choice)
        if not target.lower().endswith(extension):
            if os.path.splitext(target)[1]:
                raise ValueError(f"Use {extension} for this workspace format.")
            target += extension
    else:
        existing = existing_files(choice, data, target)
        if existing and not overwrite:
            raise PreconditionError(
                f"The folder already contains {len(existing)} file(s) that this export replaces "
                f"or removes:\n{target}",
                "exists",
                data={"files": existing},
            )

    def compute() -> tuple[list[str], Any]:
        return _write(choice, data, target, overwrite)

    return Operation(
        "export_path", _label(choice["kind"]), compute, _committer(session, choice, data)
    )


def export_bundle(
    session: Any, selection: Mapping[str, Any], basename: Optional[str] = None
) -> dict:
    """Export the selection into a ``FileResult`` (web download): a zip for the folder kinds."""
    choice = _resolve(session, selection)
    data = _capture(session, choice)
    kind = choice["kind"]
    base = _safe_name(os.path.splitext(basename)[0]) if basename else None

    def compute() -> tuple[dict[str, Any], Any]:
        folder = tempfile.mkdtemp(prefix="pyradplan-export-")
        try:
            if kind == "workspace":
                entry = _workspace_entry(choice["options"]["format"])
                name = f"{base or 'workspace'}{entry.extension}"
                target = os.path.join(folder, name)
                _write(choice, data, target, False)
                with open(target, "rb") as handle:
                    return _file_result(name, entry.mime, handle.read()), None
            target = os.path.join(folder, "export")
            _, written = _write(choice, data, target, False)
            payload, members = _zip_folder(target)
            return _file_result(f"{base or kind}.zip", MIME_ZIP, payload, members), written
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    return session.execute(
        Operation("export_bundle", _label(kind), compute, _committer(session, choice, data))
    )


def selection_defaults(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return the default selection of a kind of :func:`export_options` (all available parts)."""
    return {
        "kind": spec["kind"],
        "parts": [p["id"] for p in spec["parts"] if p["default"]],
        "doses": [d["key"] for d in spec["doses"]],
        "options": {o["id"]: o["value"] for o in spec["options"]},
    }
