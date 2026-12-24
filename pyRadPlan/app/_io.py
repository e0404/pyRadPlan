"""File import and export of a session (protocol v1 ``data.*`` and ``export.save``).

The load and save steps of both frontends. The Qt GUI writes to and reads from real paths
(:func:`prepare_save_path`, :func:`prepare_import_image`, :func:`prepare_import_binary`,
:func:`prepare_scan_dicom`, :func:`prepare_import_dicom`, :func:`prepare_scan_voxelplan`,
:func:`prepare_import_voxelplan`, run as session operations); the
browser works with bytes: uploads are written to a temporary file and read with
:func:`pyRadPlan.io.load_data`, exports are written by the same code into a temporary
folder and returned as one file (several files and folders zipped). The format tables
behind both (``capabilities.formats``, the Qt file dialog filters) are defined here once.
Which formats work depends on the runtime's SimpleITK: formats needing ``sitk.WriteImage``
/ ``sitk.ReadImage`` are reported unavailable (with the reason) when it lacks them, e.g.
under the Pyodide SimpleITK stand-in; the image and binary imports need them too (DICOM is
read with pydicom).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import shutil
import tempfile
import warnings
import zipfile
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from ._profiles import running_in_pyodide
from ._session import Operation, PreconditionError, dij_payload
from ._results import dose_result, full_quantities, result_components
from ._stages import ADDED_RESULT_KEY, ADOPT_DOSE_GRID_KEY, LOAD_NOTES_KEY
from ._workspace import DEFAULT_RESULT_NAME, unique_result_name

MIME_MAT = "application/x-matlab-data"
MIME_BINARY = "application/octet-stream"
MIME_ZIP = "application/zip"

#: matRad ``resultGUI`` field names of the quantities that have one.
MATRAD_RESULT_NAMES = {"physical_dose": "physicalDose", "rbe_x_dose": "RBExDose", "let": "LET"}

#: The ``kind`` values of ``data.load_file`` reserved for image files.
IMAGE_LOAD_KINDS = ("ct_new", "ct_replace", "structures", "dose")

_ALL_OBJECTS = ["ct", "cst", "pln", "stf", "dij", "result"]


# ----------------------------------------------------------------------
# Runtime support
# ----------------------------------------------------------------------


def _sitk() -> Any:
    import SimpleITK as sitk  # noqa: PLC0415

    return sitk


def is_sitk_shim() -> bool:
    """Whether ``SimpleITK`` is the numpy/scipy stand-in of the Pyodide runtime."""
    return bool(getattr(_sitk(), "IS_PYRADPLAN_SHIM", False))


def _probe_write(sitk: Any, folder: str) -> None:
    sitk.WriteImage(sitk.Image([2, 2, 2], sitk.sitkUInt8), os.path.join(folder, "probe.mha"))


def _probe_read(sitk: Any, folder: str) -> None:
    sitk.ReadImage(os.path.join(folder, "missing.mha"))


def _probe_series(sitk: Any, folder: str) -> None:
    sitk.ImageSeriesReader()


_SITK_PROBES = {
    "WriteImage": _probe_write,
    "ReadImage": _probe_read,
    "ImageSeriesReader": _probe_series,
}

#: Probe results by (SimpleITK module, function name).
_SITK_SUPPORT: dict[tuple[int, str], bool] = {}


def sitk_supports(name: str) -> bool:
    """Whether the runtime's SimpleITK implements the file IO function *name*.

    Probed by calling it once (on a temporary folder): a stand-in that defines the name
    but raises :class:`NotImplementedError` does not count, any other outcome (e.g. a
    missing file) does.
    """
    sitk = _sitk()
    key = (id(sitk), name)
    if key not in _SITK_SUPPORT:
        supported = hasattr(sitk, name)
        if supported and name in _SITK_PROBES:
            folder = tempfile.mkdtemp(prefix="pyradplan-probe-")
            try:
                _SITK_PROBES[name](sitk, folder)
            except NotImplementedError:
                supported = False
            except Exception:  # noqa: BLE001, S110 - implemented, the probe input is just bad
                pass
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        _SITK_SUPPORT[key] = supported
    return _SITK_SUPPORT[key]


def sitk_missing(*names: str) -> Optional[str]:
    """Why the runtime's SimpleITK lacks the functions *names*, ``None`` if it has them."""
    missing = [name for name in names if not sitk_supports(name)]
    if not missing:
        return None
    which = "the SimpleITK stand-in of this runtime" if is_sitk_shim() else "SimpleITK"
    return f"Needs SimpleITK file IO ({', '.join(missing)}), which {which} does not provide"


def module_missing(*modules: str) -> Optional[str]:
    """Why one of the Python *modules* cannot be used, ``None`` if all are installed."""
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if not missing:
        return None
    return f"Needs the Python package(s) {', '.join(missing)}, which are not installed"


def voxelplan_missing() -> Optional[str]:
    """Why the Voxelplan folder import cannot run here, ``None`` if it can."""
    # Voxelplan uses its own readers; only in-memory SimpleITK operations are needed.
    return module_missing("h5py")


def dicom_import_missing() -> Optional[str]:
    """Why DICOM folders cannot be imported in this runtime, ``None`` if they can.

    The DICOM import reads everything with pydicom (no SimpleITK file IO), so it works
    under the Pyodide SimpleITK stand-in too.
    """
    return module_missing("pydicom")


def image_extensions() -> tuple[str, ...]:
    """Return the endings of bare image files (Qt opens the Import Image dialog for them)."""
    from pyRadPlan.io.sitk_based._binary_import import IMAGE_EXTENSIONS  # noqa: PLC0415

    return IMAGE_EXTENSIONS


# ----------------------------------------------------------------------
# Format tables
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ExportFormat:
    """One entry of the export table (``capabilities.formats.export``)."""

    object: str
    format: str
    label: str
    extension: str
    mime: str
    archive: bool = False
    keeps_objectives: Optional[bool] = None
    structure_format: Optional[str] = None
    note: Optional[str] = None
    needs_sitk: tuple[str, ...] = ()
    needs_modules: tuple[str, ...] = ()
    #: Keyword arguments of the exporter, as ``(name, value)`` pairs.
    options: tuple[tuple[str, Any], ...] = ()

    def reason(self) -> Optional[str]:
        """Why the format cannot be written in this runtime, ``None`` if it can."""
        return sitk_missing(*self.needs_sitk) or module_missing(*self.needs_modules)

    def describe(self) -> dict[str, Any]:
        reason = self.reason()
        entry = {
            "object": self.object,
            "format": self.format,
            "label": self.label,
            "extension": self.extension,
            "mime": self.mime,
            "available": reason is None,
            "reason": reason,
            "archive": self.archive,
        }
        if self.keeps_objectives is not None:
            entry["keeps_objectives"] = self.keeps_objectives
        if self.structure_format is not None:
            entry["structure_format"] = self.structure_format
        if self.note:
            entry["note"] = self.note
        return entry


#: File endings :func:`pyRadPlan.io.load_data` unpickles.
PICKLE_EXTENSIONS = (".pkl", ".pickle")


def pickle_load_reason(allow_pickle: bool = True) -> Optional[str]:
    """Why pickles cannot be loaded here, ``None`` if they can.

    Unpickling runs code from the file. In the browser that code could read and send out
    the patient data in the page, so loading is disabled there (saving pickles is not).
    """
    if running_in_pyodide():
        return (
            "Loading a pickle runs code from the file, which could read the data in this "
            "page; it is disabled in the browser. Use .mat or .npz instead"
        )
    if not allow_pickle:
        return "This server does not load pickle files"
    return None


def check_pickle_load(name: Any, allow_pickle: bool = True) -> None:
    """Raise ``PreconditionError("not_available")`` if *name* is a pickle that cannot load."""
    if not os.fspath(name).lower().endswith(PICKLE_EXTENSIONS):
        return
    reason = pickle_load_reason(allow_pickle)
    if reason:
        raise PreconditionError(
            f"Cannot load {os.path.basename(os.fspath(name))}: {reason}", "not_available"
        )


_WRITE = ("WriteImage",)
_SEVERAL_ZIPPED = "Several quantities are zipped, one file each"

EXPORT_FORMATS: tuple[ExportFormat, ...] = (
    ExportFormat("pln", "mat", "MATLAB (*.mat)", ".mat", MIME_MAT),
    ExportFormat("pln", "pickle", "Pickle (*.pkl)", ".pkl", MIME_BINARY),
    ExportFormat("dij", "mat", "MATLAB (*.mat)", ".mat", MIME_MAT),
    ExportFormat("dij", "pickle", "Pickle (*.pkl)", ".pkl", MIME_BINARY),
    ExportFormat(
        "cst",
        "mat",
        "MATLAB (*.mat)",
        ".mat",
        MIME_MAT,
        keeps_objectives=True,
        note="Loading it again needs the CT (a cst-only .mat file does not load)",
    ),
    ExportFormat("cst", "pickle", "Pickle (*.pkl)", ".pkl", MIME_BINARY, keeps_objectives=True),
    ExportFormat(
        "cst",
        "hdf5",
        "HDF5 (*.h5)",
        ".h5",
        MIME_BINARY,
        keeps_objectives=True,
        note="Includes the CT",
        needs_modules=("h5py",),
    ),
    ExportFormat(
        "cst",
        "npz",
        "NumPy (*.npz)",
        ".npz",
        MIME_BINARY,
        keeps_objectives=False,
        note="Includes the CT",
    ),
    ExportFormat(
        "cst",
        "nifti",
        "NIfTI label map (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "cst",
        "nrrd",
        "NRRD label map (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "cst",
        "nrrd",
        "NRRD Slicer segmentation, keeps overlaps (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        structure_format="layers",
        note="One layer per overlapping structure (cst.seg.nrrd)",
        needs_sitk=_WRITE,
        options=(("segmentation", "layers"),),
    ),
    ExportFormat(
        "cst",
        "meta",
        "MetaImage label map (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "cst",
        "dcm",
        "DICOM RTSTRUCT (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        structure_format="rtstruct",
        note="With the CT series",
        needs_modules=("pydicom", "contourpy"),
    ),
    ExportFormat(
        "cst",
        "dcm",
        "DICOM SEG (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        keeps_objectives=False,
        structure_format="seg",
        note="With the CT series",
        needs_modules=("pydicom",),
    ),
    ExportFormat(
        "result",
        "npz",
        "NumPy (*.npz)",
        ".npz",
        MIME_BINARY,
        note=f"{_SEVERAL_ZIPPED}; a file loads back as the physical dose of the current patient",
    ),
    ExportFormat(
        "result",
        "mat",
        "MATLAB resultGUI (*.mat)",
        ".mat",
        MIME_MAT,
        note="All selected quantities in one resultGUI; loading it again needs the CT",
    ),
    ExportFormat(
        "result",
        "dcm",
        "DICOM RTDOSE (zip)",
        ".zip",
        MIME_ZIP,
        archive=True,
        note=(
            "With the CT, one RTDOSE per physical or RBE-weighted dose and the RT (Ion) Plan "
            "of the active result"
        ),
        needs_modules=("pydicom",),
    ),
    ExportFormat(
        "result",
        "nifti",
        "NIfTI (*.nii.gz)",
        ".nii.gz",
        MIME_BINARY,
        note=_SEVERAL_ZIPPED,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "result",
        "nrrd",
        "NRRD (*.nrrd)",
        ".nrrd",
        MIME_BINARY,
        note=_SEVERAL_ZIPPED,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "result",
        "meta",
        "MetaImage (*.mha)",
        ".mha",
        MIME_BINARY,
        note=_SEVERAL_ZIPPED,
        needs_sitk=_WRITE,
    ),
    ExportFormat(
        "workspace",
        "hdf5",
        "pyRadPlan workspace, HDF5 (*.h5)",
        ".h5",
        MIME_BINARY,
        note="Loads without running code from the file",
        needs_modules=("h5py",),
        options=(("strict", True),),
    ),
    ExportFormat(
        "workspace", "pickle", "pyRadPlan workspace, pickle (*.pkl)", ".pkl", MIME_BINARY
    ),
)


_OBJECT_NAMES = {
    "workspace": "the complete workspace",
    "pln": "the plan",
    "dij": "the dose influence",
    "cst": "the structure set",
    "result": "the result",
}


def export_entries(obj: str, formats: Optional[Sequence[str]] = None) -> list[ExportFormat]:
    """Return the export table's entries of *obj* this runtime can write, in table order.

    *formats* restricts them to these format keys.
    """
    return [
        entry
        for entry in EXPORT_FORMATS
        if entry.object == obj
        and (formats is None or entry.format in formats)
        and entry.reason() is None
    ]


def path_label(entry: ExportFormat) -> str:
    """Return the label of *entry* written to a path, where archives are folders."""
    return entry.label.replace("(zip)", "(folder)") if entry.archive else entry.label


def path_extensions(entry: ExportFormat) -> tuple[str, ...]:
    """Return the endings a file written as *entry* may have, the default first."""
    from pyRadPlan.io import get_exporter  # noqa: PLC0415

    try:
        extensions = tuple(get_exporter(entry.format).extensions)
    except ValueError:
        extensions = ()
    return tuple(dict.fromkeys((entry.extension, *extensions)))


def writes_folder(entry: ExportFormat, count: int = 1) -> bool:
    """Whether *entry* writes a folder for *count* objects or quantities (else one file)."""
    if entry.object == "cst":
        return entry.archive
    if entry.object == "result":
        return entry.format == "dcm" or (entry.format != "mat" and count > 1)
    return False


def _plain_label(label: str) -> str:
    return re.sub(r"\s*\([^()]*\)\s*$", "", label)


def _patterns(extensions: Sequence[str], both_cases: bool) -> list[str]:
    # GTK file dialogs (Linux) match patterns case-sensitively.
    cases = (lambda e: dict.fromkeys((e, e.upper()))) if both_cases else (lambda e: (e,))
    return [f"*{case}" for ext in extensions for case in cases(ext)]


def dialog_filter(
    rows: Sequence[tuple[str, Sequence[str]]], *, both_cases: bool = False, catch_all: bool = False
) -> str:
    """Return a file dialog filter (``"Label (*.a *.b);;..."``) of ``(label, extensions)``.

    A trailing pattern list in a label is replaced by the row's own. *catch_all* frames the
    rows with "All supported" and "All files"; *both_cases* adds upper-case patterns.
    """
    entries = [
        f"{_plain_label(label)} ({' '.join(_patterns(extensions, both_cases))})"
        for label, extensions in rows
    ]
    if catch_all:
        every = sorted({p for _, ext in rows for p in _patterns(ext, both_cases)})
        entries = [f"All supported ({' '.join(every)})", *entries, "All files (*)"]
    return ";;".join(entries)


def export_filter(entries: Sequence[ExportFormat]) -> str:
    """Return the save dialog filter of single-file export *entries*."""
    return dialog_filter([(entry.label, path_extensions(entry)) for entry in entries])


def entry_for_filter(selected: str, entries: Sequence[ExportFormat]) -> ExportFormat:
    """Return the entry of the filter *selected* in a dialog built by :func:`export_filter`.

    Falls back to the first entry when the filter cannot be matched.
    """
    for entry in entries:
        if selected and selected.startswith(_plain_label(entry.label) + " ("):
            return entry
    return entries[0]


def entry_for_extension(path: Any, entries: Sequence[ExportFormat]) -> Optional[ExportFormat]:
    """Return the first of *entries* whose file endings *path* has, ``None`` if none."""
    lowered = os.fspath(path).lower()
    for entry in entries:
        if lowered.endswith(tuple(e.lower() for e in path_extensions(entry))):
            return entry
    return None


def load_filter() -> str:
    """Return the Load File dialog filter: every file format this runtime can import.

    DICOM is a folder import (Load Folder) and not listed; "All files" still opens one.
    """
    rows = [
        (row["label"], row["extensions"])
        for row in import_formats()
        if row["available"] and row["format"] != "dcm"
    ]
    return dialog_filter(rows, both_cases=True, catch_all=True)


def import_formats(allow_pickle: bool = True) -> list[dict[str, Any]]:
    """Return the import table (``capabilities.formats.import``)."""
    read = sitk_missing("ReadImage")
    entries = [
        ("mat", "MATLAB / matRad (*.mat)", [".mat"], _ALL_OBJECTS, None, None),
        ("npz", "NumPy (*.npz)", [".npz"], ["ct", "cst", "dose"], None, None),
        (
            "hdf5",
            "pyRadPlan workspace, HDF5 (*.h5, *.hdf5)",
            [".h5", ".hdf5"],
            [*_ALL_OBJECTS, "dose"],
            module_missing("h5py"),
            None,
        ),
        (
            "pickle",
            "pyRadPlan workspace, pickle (*.pkl)",
            [".pkl", ".pickle"],
            [*_ALL_OBJECTS, "dose"],
            pickle_load_reason(allow_pickle),
            "Unpickling runs code from the file: load only files you trust",
        ),
        (
            "nifti",
            "NIfTI image (*.nii, *.nii.gz)",
            [".nii", ".nii.gz"],
            ["ct", "cst", "dose"],
            read,
            None,
        ),
        (
            "nrrd",
            "NRRD image (*.nrrd, *.nhdr)",
            [".nrrd", ".nhdr"],
            ["ct", "cst", "dose"],
            read,
            None,
        ),
        ("meta", "MetaImage (*.mha, *.mhd)", [".mha", ".mhd"], ["ct", "cst", "dose"], read, None),
        (
            "dcm",
            "DICOM folder",
            [".dcm"],
            ["ct", "cst", "dose"],
            dicom_import_missing(),
            "A folder (Load Folder), not a single file",
        ),
        (
            "voxelplan",
            "Voxelplan / KonRad plan, CT header or dose (*.pln, *.hed, *.dos)",
            [".pln", ".hed", ".dos"],
            ["ct", "cst", "stf", "pln", "result", "dose"],
            voxelplan_missing(),
            "Opens the import dialog of its folder; use Load Folder in the browser",
        ),
    ]
    rows = []
    for fmt, label, extensions, objects, reason, note in entries:
        row = {
            "format": fmt,
            "label": label,
            "extensions": extensions,
            "objects": objects,
            "available": reason is None,
            "reason": reason,
        }
        if note:
            row["note"] = note
        rows.append(row)
    return rows


def export_formats() -> list[dict[str, Any]]:
    """Return the export table (``capabilities.formats.export``)."""
    return [entry.describe() for entry in EXPORT_FORMATS]


def _export_format(obj: str, fmt: str, structure_format: Optional[str]) -> ExportFormat:
    candidates = [e for e in EXPORT_FORMATS if e.object == obj and e.format == fmt]
    if not candidates:
        known = sorted({e.format for e in EXPORT_FORMATS if e.object == obj})
        if not known:
            raise ValueError(
                f"Unknown object {obj!r}; use one of pln, dij, cst, result, workspace"
            )
        raise ValueError(f"Cannot save {obj} as {fmt!r}; formats: {', '.join(known)}")
    if structure_format is not None:
        chosen = [e for e in candidates if e.structure_format == structure_format]
        if not chosen:
            raise ValueError(f"Unknown structure_format {structure_format!r}")
        return chosen[0]
    return candidates[0]


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def _upload_name(filename: str) -> str:
    return os.path.basename(str(filename).replace("\\", "/")) or "upload"


def _payload_bytes(data: Any) -> bytes:
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    return np.asarray(data).tobytes()


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _package_warning(caught: warnings.WarningMessage) -> bool:
    """Whether a caught warning is one of pyRadPlan's own user warnings."""
    if not issubclass(caught.category, UserWarning):
        return False
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.abspath(caught.filename).startswith(package + os.sep)


def summarize_notes(messages: Sequence[str]) -> list[str]:
    """Drop repeated messages; ones differing only in numbers collapse into the first.

    The first of a group is kept with the number of similar ones that followed.
    """
    order: list[str] = []
    groups: dict[str, list[str]] = {}
    for message in messages:
        key = _NUMBER.sub("#", message)
        if key not in groups:
            groups[key] = []
            order.append(key)
        if message not in groups[key]:
            groups[key].append(message)
    return [
        groups[key][0]
        if len(groups[key]) == 1
        else f"{groups[key][0]} (and {len(groups[key]) - 1} similar)"
        for key in order
    ]


def collect_load_notes(compute: Callable[[], dict]) -> dict:
    """Run a load and add the user warnings of pyRadPlan raised meanwhile to its data.

    The notes (``LOAD_NOTES_KEY``, a short list without repeats) are reported by the
    session's commit of a load; other warnings (third-party, deprecations) are not.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = compute()
    notes = [str(w.message) for w in caught if _package_warning(w)]
    notes = summarize_notes([*(data.get(LOAD_NOTES_KEY) or ()), *notes])
    if notes:
        data = {**data, LOAD_NOTES_KEY: notes}
    return data


def load_path_data(path: Any, allow_pickle: bool = True) -> dict:
    """Read everything a file or folder holds (:func:`pyRadPlan.io.load_data`).

    The importers need a CT; a dose-only archive (Save Result as npz) is returned as a bare
    ``dose`` instead, which merges onto the loaded patient. Pickles are refused (see
    :func:`pickle_load_reason`). Warnings of the importer come back as ``LOAD_NOTES_KEY``.
    """
    from pyRadPlan.io import load_data  # noqa: PLC0415

    check_pickle_load(path, allow_pickle)

    def read() -> dict:
        try:
            with _dicom_decoder_precondition():
                return load_data(path)
        except ValueError:
            if not os.fspath(path).lower().endswith(".npz"):
                raise
            from pyRadPlan.io.npz import NpzImporter  # noqa: PLC0415

            dose = NpzImporter(path).load_dose()
            if dose is None:
                raise
            return {"dose": dose}

    return collect_load_notes(read)


def _load_upload(filename: str, payload: bytes, allow_pickle: bool = True) -> dict:
    check_pickle_load(filename, allow_pickle)
    directory = tempfile.mkdtemp(prefix="pyradplan-upload-")
    path = os.path.join(directory, filename)
    try:
        with open(path, "wb") as handle:
            handle.write(payload)
        return load_path_data(path, allow_pickle)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _check_image_upload(basename: str, kind: str) -> None:
    is_image = basename.lower().endswith(image_extensions())
    if kind in IMAGE_LOAD_KINDS:
        reason = sitk_missing("ReadImage") if is_image else None
        raise PreconditionError(
            reason
            or f"Importing an image as {kind!r} (Qt Import Image dialog) is not available "
            "through the protocol yet",
            "not_available",
        )
    if kind != "auto":
        raise ValueError(f"Unknown kind {kind!r}; use 'auto' or one of {list(IMAGE_LOAD_KINDS)}")
    if is_image:
        reason = sitk_missing("ReadImage")
        if reason:
            raise PreconditionError(f"Cannot load {basename}: {reason}", "not_available")


def prepare_load_file(session: Any, filename: str, data: Any, kind: str = "auto") -> Operation:
    """Return the operation loading an uploaded file (Qt "Load File")."""
    basename = _upload_name(filename)
    _check_image_upload(basename, kind)
    check_pickle_load(basename, session.allow_pickle)
    payload = _payload_bytes(data)
    allow_pickle = session.allow_pickle

    def compute() -> dict:
        return _load_upload(basename, payload, allow_pickle)

    return Operation("load_file", f"Loading {basename}", compute, session._commit_loaded)


def load_file(session: Any, filename: str, data: Any, kind: str = "auto") -> None:
    """Load an uploaded file into the session (Qt "Load File").

    ``.mat``, ``.npz``, ``.h5`` / ``.hdf5`` and ``.pkl`` / ``.pickle`` containers load
    directly (pickles not in the browser); a workspace file brings all of its named results.
    """
    session.execute(prepare_load_file(session, filename, data, kind))


def prepare_load_dij(
    session: Any, name: str, load: Callable[[], dict], label: Optional[str] = None
) -> Operation:
    """Return the operation merging the steering information and dose influence *load* reads."""

    def compute() -> dict:
        return dij_payload(load(), name)

    def commit(found: dict) -> None:
        session.workspace.set_many(**found)

    return Operation("load_dij", label or f"Loading dose influence from {name}", compute, commit)


def prepare_load_dij_upload(session: Any, filename: str, data: Any) -> Operation:
    """Return the operation loading the dose influence of an uploaded file."""
    basename = _upload_name(filename)
    check_pickle_load(basename, session.allow_pickle)
    payload = _payload_bytes(data)
    allow_pickle = session.allow_pickle
    return prepare_load_dij(
        session, basename, lambda: _load_upload(basename, payload, allow_pickle)
    )


def load_dij(session: Any, filename: str, data: Any) -> None:
    """Merge the steering information and dose influence of a file (Qt "Load Dij")."""
    session.execute(prepare_load_dij_upload(session, filename, data))


# ----------------------------------------------------------------------
# Native imports: image files, binary folders, DICOM folders
# ----------------------------------------------------------------------


def is_image_file(path: Any) -> bool:
    """Whether *path* is a bare image file (CT, structures or dose: the user decides)."""
    return os.fspath(path).lower().endswith(image_extensions())


def unique_name(name: str, taken: Any) -> str:
    """Return *name*, or ``name_2`` / ``name_3`` / ... if it collides with *taken*."""
    if name not in taken:
        return name
    i = 2
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}"


def same_grid(a: Any, b: Any) -> bool:
    """Whether two images (or image file readers) share size, spacing, origin and direction."""
    return (
        a.GetSize() == b.GetSize()
        and a.GetSpacing() == b.GetSpacing()
        and a.GetOrigin() == b.GetOrigin()
        and a.GetDirection() == b.GetDirection()
    )


def _require_sitk_io(*names: str) -> None:
    reason = sitk_missing(*names)
    if reason:
        raise PreconditionError(reason, "not_available")


def default_dose_name(path: Any) -> str:
    """Return the result name of a dose image file: its sanitized file name."""
    from pyRadPlan.io.sitk_based._binary_import import _file_stem  # noqa: PLC0415

    return re.sub(r"\W+", "_", _file_stem(os.fspath(path))).strip("_") or "imported_dose"


@dataclass(frozen=True)
class ImageInfo:
    """What the Import Image choice needs to know about an image file."""

    num_labels: int
    grid_matches: bool
    inferred: str
    default_name: str


def inspect_image(path: Any, ct_image: Any = None) -> ImageInfo:
    """Read an image file: its label count, whether it lies on *ct_image*'s grid, its kind.

    The kind (``"ct"``, ``"structures"`` or ``"dose"``) is a guess from the pixel type and
    values (:func:`pyRadPlan.io.sitk_based.infer_image_kind`).
    """
    from pyRadPlan.io.sitk_based import infer_image_kind  # noqa: PLC0415

    sitk = _sitk()
    image = sitk.ReadImage(os.fspath(path))
    values = np.unique(sitk.GetArrayViewFromImage(image))
    return ImageInfo(
        num_labels=int(np.count_nonzero(values)),
        grid_matches=ct_image is not None and same_grid(image, ct_image),
        inferred=infer_image_kind(image),
        default_name=default_dose_name(path),
    )


def _file_grid(path: str) -> Any:
    reader = _sitk().ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return reader


def prepare_import_image(
    session: Any, path: Any, mode: str, name: Optional[str] = None
) -> Operation:
    """Import a bare image file (Qt Import Image) as *mode*.

    ``ct_new`` starts a new patient; ``ct_replace`` swaps the CT and, if the grid differs,
    clears the structures, dose influence and results built on the old one; ``structures``
    adds the mask or every label of a label map to the structure set (clashing names get a
    numeric suffix); ``dose`` adds the image as a result of its own, with the image as
    its ``physical_dose`` on the grid of the file, named *name* (default: the file name),
    suffixed if taken. The commit of ``dose`` returns the name of that result; its
    quantity is listed as ``"<name>/physical_dose"``.
    """
    path = os.fspath(path)
    _require_sitk_io("ReadImage")
    ws = session.workspace
    ct = ws.ct
    if mode not in IMAGE_LOAD_KINDS:
        raise ValueError(f"Unknown mode {mode!r}; use one of {list(IMAGE_LOAD_KINDS)}")
    if mode != "ct_new" and ct is None:
        raise PreconditionError(f"Importing an image as {mode!r} needs a CT", "no_data")
    basename = os.path.basename(path)

    if mode in ("ct_new", "ct_replace"):

        def compute_ct() -> tuple:
            from pyRadPlan.io.sitk_based import read_ct_image  # noqa: PLC0415

            matches = ct is not None and same_grid(_file_grid(path), ct.cube_hu)
            return read_ct_image(path), matches

        def commit_ct(value: tuple) -> None:
            new_ct, matches = value
            if mode == "ct_new":
                session._commit_loaded({"ct": new_ct})
            elif matches:
                ws.ct = new_ct
            else:
                ws.set_many(ct=new_ct, cst=None, dij=None, results={})

        return Operation("import_image", f"Importing CT from {basename}", compute_ct, commit_ct)

    if mode == "structures":
        existing = list(ws.cst.vois) if ws.cst is not None else []

        def compute_cst() -> Any:
            from pyRadPlan.cst import validate_cst  # noqa: PLC0415
            from pyRadPlan.io.sitk_based import image_file_to_vois  # noqa: PLC0415

            taken = {voi.name for voi in existing}
            merged = list(existing)
            for voi in image_file_to_vois(ct, path):
                unique = unique_name(voi.name, taken)
                taken.add(unique)
                merged.append(
                    voi if unique == voi.name else voi.model_copy(update={"name": unique})
                )
            return validate_cst(merged, ct)

        return Operation(
            "import_image",
            f"Importing structures from {basename}",
            compute_cst,
            lambda cst: ws.set("cst", cst),
        )

    key_name = name or default_dose_name(path)

    def compute_dose() -> Any:
        return _sitk().ReadImage(path)

    def commit_dose(image: Any) -> str:
        result_name = unique_result_name(key_name, {*ws.results, ws.active_result})
        ws.add_result(result_name, dose_result(image, ws.ct))
        return result_name

    return Operation("import_image", f"Importing dose from {basename}", compute_dose, commit_dose)


def folder_has_images(directory: Any) -> bool:
    """Whether a folder (or an immediate subfolder) holds image files SimpleITK reads."""
    from pyRadPlan.io import list_image_files  # noqa: PLC0415

    directory = os.fspath(directory)
    if list_image_files(directory):
        return True
    return any(
        os.path.isdir(os.path.join(directory, entry))
        and bool(list_image_files(os.path.join(directory, entry)))
        for entry in sorted(os.listdir(directory))
    )


def _is_dicom_folder(directory: str) -> bool:
    from pyRadPlan.io.dicom import DicomImporter  # noqa: PLC0415

    return DicomImporter.handles_directory(directory)


def _is_voxelplan_folder(directory: str) -> bool:
    try:
        from pyRadPlan.io.voxelplan import VoxelplanImporter  # noqa: PLC0415
    except ImportError:
        return False
    return VoxelplanImporter.handles_directory(directory)


#: What a folder can hold, ordered by how common the format is: DICOM, then common image
#: formats, then the in-house Voxelplan / KonRad format. :func:`folder_kind` takes the first
#: of the kinds a folder has, :func:`folder_kinds` lists them all (a frontend asks which to
#: import, offering the first).
FOLDER_KINDS: tuple[tuple[str, Callable[[str], bool]], ...] = (
    ("dicom", _is_dicom_folder),
    ("images", folder_has_images),
    ("voxelplan", _is_voxelplan_folder),
)


def folder_kinds(directory: Any) -> list[str]:
    """Kinds of a patient folder: all of :data:`FOLDER_KINDS` it matches, in their order.

    ``"dicom"`` is a DICOM folder, ``"images"`` a folder of image files and ``"voxelplan"`` a
    Voxelplan / KonRad folder. A frontend may ask which of several to import, offering the
    first as the default.
    """
    directory = os.fspath(directory)
    return [kind for kind, matches in FOLDER_KINDS if matches(directory)]


def folder_kind(directory: Any) -> Optional[str]:
    """Kind of a patient folder: the first of :func:`folder_kinds`, else ``None``."""
    directory = os.fspath(directory)
    for kind, matches in FOLDER_KINDS:
        if matches(directory):
            return kind
    return None


def binary_folder_files(directory: Any) -> tuple[Optional[str], list[str]]:
    """Propose the CT file and the mask files of a binary patient folder.

    The first top-level image is the CT candidate; the other top-level images and every
    image in an immediate subfolder are the masks, except for the ``doses`` subfolder of a
    binary export (:mod:`pyRadPlan.app._export`).
    """
    from pyRadPlan.io import list_image_files  # noqa: PLC0415

    directory = os.fspath(directory)
    top = list_image_files(directory)
    masks = list(top[1:])
    for entry in sorted(os.listdir(directory)):
        full = os.path.join(directory, entry)
        if os.path.isdir(full) and entry.lower() != "doses":
            masks.extend(list_image_files(full))
    return (top[0] if top else None), masks


def prepare_import_binary(
    session: Any, ct_file: Any, selections: Sequence[Mapping[str, Any]]
) -> Operation:
    """Import a CT image file and binary masks (Qt Import Binary Patient), as a load does.

    *selections* are ``{path, name, voi_type}`` rows; ``voi_type`` ``"IGNORED"`` drops one.
    """
    _require_sitk_io("ReadImage")
    ct_file = os.fspath(ct_file)
    selections = [dict(selection) for selection in selections]

    def compute() -> dict:
        from pyRadPlan.io import load_binary_patient  # noqa: PLC0415
        from pyRadPlan.io.sitk_based import read_ct_image  # noqa: PLC0415

        active = [s for s in selections if str(s.get("voi_type", "")).upper() != "IGNORED"]
        if not active:
            return {"ct": read_ct_image(ct_file)}
        ct, cst = load_binary_patient(ct_file, [], selections=selections)
        return {"ct": ct, "cst": cst}

    return Operation("import_binary", "Importing binary data", compute, session._commit_loaded)


@contextlib.contextmanager
def _dicom_decoder_precondition():
    """Report compressed DICOM without a decoder as ``PreconditionError("dicom_decoder_missing")``.

    The GUIs show it as a warning (what to install or do) rather than as a failure.
    """
    from pyRadPlan.io.dicom import DicomDecoderMissingError  # noqa: PLC0415

    try:
        yield
    except DicomDecoderMissingError as exc:
        raise PreconditionError(str(exc), "dicom_decoder_missing") from exc


def dicom_catalog(importer: Any) -> dict[str, list]:
    """Return the CT series, structure sets and doses of a DICOM folder (headers only)."""
    return {
        "series": importer.list_ct_series(),
        "structs": importer.list_structure_sets(),
        "doses": importer.list_doses(),
    }


def _require_dicom() -> None:
    reason = dicom_import_missing()
    if reason:
        raise PreconditionError(reason, "not_available")


def prepare_scan_dicom(session: Any, directory: Any) -> Operation:
    """Scan a DICOM folder; the commit returns ``{"importer": ..., "catalog": ...}``.

    The importer goes with the user's choice to :func:`prepare_import_dicom`.
    """
    from pyRadPlan.io.dicom import DicomImporter  # noqa: PLC0415

    _require_dicom()
    importer = DicomImporter(os.fspath(directory))
    return Operation(
        "scan_dicom",
        "Scanning DICOM folder",
        lambda: dicom_catalog(importer),
        lambda catalog: {"importer": importer, "catalog": catalog},
    )


#: Tooltips of the dose import choices ``own_grid`` and ``adopt_dose_grid`` (both frontends).
OWN_GRID_HINT = (
    "Keep the dose on the grid it was calculated on, which is smaller than the CT grid, instead "
    "of resampling it onto the CT grid. A dose whose axes are rotated against the CT is "
    "resampled onto the CT grid."
)
ADOPT_DOSE_GRID_HINT = (
    "Make the dose grid of the plan that of the dose, so that a recalculation lands on the same "
    "voxels and can be compared with it voxel by voxel. If the grid does not cover the "
    "structures with objectives, only its voxel size is taken. Replaces the dose grid of the "
    "plan and outdates its dose influence matrix."
)


def _offer_dose_grid(data: dict[str, Any], dose: Any, ct: Any, cst: Any, notes: list[str]) -> None:
    """Make the plan of the load take the grid of *dose* as its dose grid (``adopt_dose_grid``).

    Puts the :class:`~pyRadPlan.plan.PlanDoseGrid` in *data* for the commit, which sets it on the
    plan that results (:meth:`Session.merge_loaded`); *cst* are the structures its coverage is
    checked against. A dose on the CT grid offers nothing: the plan has its own dose grid.
    """
    from pyRadPlan.core import same_grid  # noqa: PLC0415
    from pyRadPlan.plan import plan_dose_grid  # noqa: PLC0415

    if same_grid(dose, ct.cube_hu):
        notes.append("The dose lies on the CT grid, so the dose grid of the plan was not changed.")
        return
    data[ADOPT_DOSE_GRID_KEY] = plan_dose_grid(dose, ct, cst)


def prepare_import_dicom(session: Any, importer: Any, selection: Mapping[str, Any]) -> Operation:
    """Import the chosen CT series, structure set and dose of a scanned DICOM folder.

    *selection*: ``series_uid`` (``None``: the importer's choice), ``struct_file`` (``None``
    skips structures), ``load_dose`` and ``dose_file`` (``None``: the plan's physical dose),
    ``own_grid`` (default ``True``) and ``adopt_dose_grid`` (default ``False``). The dose is
    kept on its own grid if that has the axes of the CT (``own_grid``), else it is read on the
    CT grid; it becomes a result of the CT (``ct_grid``). With ``adopt_dose_grid`` the plan
    takes the grid of the dose as its dose grid, see :func:`~pyRadPlan.plan.plan_dose_grid`
    for what is taken if the grid does not cover the structures with objectives. Merged as a
    load is.
    """
    _require_dicom()
    sel = dict(selection)
    grid = "own" if sel.get("own_grid", True) else "ct"
    adopt = bool(sel.get("adopt_dose_grid"))

    def compute() -> dict:
        with _dicom_decoder_precondition():
            return _import_selection()

    def _import_selection() -> dict:
        # One step per object, so the progress reflects the whole import and each loader's
        # own progress advances it by that step's share.
        steps = 1 + bool(sel.get("struct_file")) + bool(sel.get("load_dose"))
        data: dict[str, Any] = {}
        notes: list[str] = []
        with importer.progress("Importing DICOM", total=steps) as step:
            data["ct"] = importer.load_ct(series_uid=sel.get("series_uid"))
            step.advance()
            if sel.get("struct_file"):
                cst = importer.load_cst(ct=data["ct"], struct_file=sel["struct_file"])
                if cst is not None:
                    data["cst"] = cst
                step.advance()
            if sel.get("load_dose"):
                dose = importer.load_dose(dose_file=sel.get("dose_file"), ct=data["ct"], grid=grid)
                if dose is not None:
                    data["dose"] = dose
                    if adopt:
                        _offer_dose_grid(data, dose, data["ct"], data.get("cst"), notes)
                step.advance()
        if notes:
            data[LOAD_NOTES_KEY] = notes
        return data

    return Operation("import_dicom", "Importing DICOM data", compute, session._commit_loaded)


# ----------------------------------------------------------------------
# Voxelplan / KonRad
# ----------------------------------------------------------------------

_VOXELPLAN_DOSE_CUBES = (("dc_h5", "dc"), ("bc_dc_h5", "bc_dc"), ("wc_dc_h5", "wc_dc"))


def _stf_machines(files: Mapping[int, str]) -> list[str]:
    """Machine names in the headers of the ``.stf`` files of a plan (without reading rows)."""
    names: list[str] = []
    for path in files.values():
        try:
            with open(path, encoding="latin-1") as handle:
                for line in handle:
                    text = line.strip()
                    if text.startswith("#"):
                        key, _, value = text[1:].strip().partition(":")
                        if key == "Machinename" and value.strip() not in names:
                            names.append(value.strip())
                    elif text:
                        break
        except OSError:
            continue
    return names


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _dose_entry(
    path: str, kind: str, plan: Optional[str], primary: bool = False
) -> dict[str, Any]:
    label = os.path.basename(path)
    return {
        "path": path,
        "label": label,
        "kind": kind,
        "plan": plan,
        "name": os.path.splitext(label)[0],
        "primary": primary,
    }


def _is_dose_file(path: str) -> bool:
    """Whether a ``.dos`` has a header that does not describe a CT."""
    from pyRadPlan.io.voxelplan._scan import _hed_modality, dose_header  # noqa: PLC0415

    header = dose_header(path)
    return header is not None and _hed_modality(header) != "ct"


def _dos_files(files: Mapping[str, Any]) -> list[str]:
    """Return the ``.dos`` files of a plan or series: its plain one and the extra ones."""
    paths = [files["dos"]] if files.get("dos") else []
    paths += [path for key, path in sorted(files.get("extra", {}).items()) if key.endswith(".dos")]
    return paths


def _plan_doses(number: str, files: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries = [
        _dose_entry(files[key], kind, number, primary=kind == "dc")
        for key, kind in _VOXELPLAN_DOSE_CUBES
        if files.get(key)
    ]
    entries += [
        _dose_entry(
            path, "dos", number, primary=path == files.get("dos") and not files.get("dc_h5")
        )
        for path in _dos_files(files)
        if _is_dose_file(path)
    ]
    return entries


def _series_doses(files: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [_dose_entry(path, "dos", None) for path in _dos_files(files) if _is_dose_file(path)]


def _unclaimed_doses(folder: str, patients: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the ``.dos`` files of a folder that no patient owns (e.g. ``mydose.dos``)."""
    claimed = {
        _norm_path(path)
        for patient in patients
        for files in (*patient["series"].values(), *patient["plans"].values())
        for path in _dos_files(files)
    }
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    paths = [
        os.path.join(folder, name)
        for name in names
        if name.lower().endswith(".dos") and os.path.isfile(os.path.join(folder, name))
    ]
    return [
        _dose_entry(path, "dos", None)
        for path in paths
        if _norm_path(path) not in claimed and _is_dose_file(path)
    ]


def _unique_doses(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for entry in entries:
        seen.setdefault(_norm_path(entry["path"]), entry)
    return sorted(seen.values(), key=lambda entry: (entry["plan"] or "", entry["label"]))


def _dij_bytes(files: Mapping[str, Any]) -> int:
    total = 0
    for path in files["dij"].values():
        try:
            total += os.path.getsize(path)
        except OSError:
            continue
    return total


def _plan_entry(number: str, files: Mapping[str, Any], has_dose: bool) -> dict[str, Any]:
    fields = set(files["stf"]) | set(files["bwf"]) | set(files["dij"])
    return {
        "plan": number,
        "has_pln": bool(files.get("pln")),
        "stf": len(files["stf"]),
        "bwf": len(files["bwf"]),
        "has_steering": bool(fields),
        "dij": len(files["dij"]),
        "has_dij": fields <= set(files["dij"]) and bool(fields),
        "dij_mb": round(_dij_bytes(files) / 2**20),
        "machines": _stf_machines(files["stf"]),
        "has_dose": has_dose,
        "has_dvh": bool(files.get("dvh")),
        "has_cst": bool(files.get("cst")),
        "has_voi": bool(files.get("voi")),
        "complete": bool(files.get("pln") and fields),
    }


def _series_grid(importer: Any, series: Optional[Mapping[str, Any]] = None) -> Optional[dict]:
    """Grid of a series of *importer* (its selected one by default), ``None`` if not readable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return importer.ct_grid(series)
        except Exception:  # noqa: BLE001 - an unreadable header only means no match
            return None


def voxelplan_series_matches(grid: Optional[Mapping[str, Any]], ct: Any) -> bool:
    """Whether the grid of a Voxelplan series (``VoxelplanImporter.ct_grid``) is that of *ct*.

    Size and direction agree and spacing and origin differ by at most 1e-3 mm. ``False``
    without a grid or a CT, or if the CT is not a single 3D image.
    """
    from pyRadPlan.io.voxelplan._geometry import grid_matches  # noqa: PLC0415

    image = getattr(ct, "cube_hu", None)
    if grid is None or image is None:
        return False
    return grid_matches(grid, image)


def _series_entry(
    number: str, files: Mapping[str, Any], importer: Any = None, ct: Any = None
) -> dict[str, Any]:
    from pyRadPlan.io.voxelplan._readers import read_hed  # noqa: PLC0415

    entry: dict[str, Any] = {
        "series": number,
        "has_cst": bool(files.get("cst")),
        "has_vdx": bool(files.get("vdx")),
        "size": None,
        "matches_ct": False,
    }
    try:
        hed = read_hed(files["hed"])
        entry["size"] = [int(hed[key]) for key in ("dimx", "dimy", "dimz")]
    except Exception:  # noqa: BLE001 - the header is only described
        pass
    if importer is not None and ct is not None:
        entry["matches_ct"] = voxelplan_series_matches(_series_grid(importer, files), ct)
    return entry


def _structure_files(patient: Mapping[str, Any]) -> list[dict[str, str]]:
    found: list[tuple[str, str, str]] = []
    for number, files in sorted(patient["series"].items()):
        if files.get("vdx"):
            found.append((files["vdx"], "vdx", f"series {number}"))
        if files.get("voi"):
            found.append((files["voi"], "voi", f"series {number}"))
    for kind in ("voibits", "voi"):
        if patient.get(kind):
            found.append((patient[kind], kind, "patient"))
    for number, files in sorted(patient["plans"].items()):
        if files.get("voi"):
            found.append((files["voi"], "voi", f"plan {number}"))
    return [
        {"path": path, "kind": kind, "origin": origin, "label": os.path.basename(path)}
        for path, kind, origin in found
    ]


def _constraint_files(patient: Mapping[str, Any]) -> list[dict[str, str]]:
    found = [
        (f"series {number}", files["cst"])
        for number, files in sorted(patient["series"].items())
        if files.get("cst")
    ]
    found += [
        (f"plan {number}", files["cst"])
        for number, files in sorted(patient["plans"].items())
        if files.get("cst")
    ]
    return [
        {"path": path, "origin": origin, "label": os.path.basename(path)} for origin, path in found
    ]


def voxelplan_catalog(
    importer: Any, patient: Optional[str] = None, ct: Any = None
) -> dict[str, Any]:
    """Describe the patients of a Voxelplan folder (from file names and headers only).

    Returns ``patients`` (one entry per patient with its CT ``series``, its ``plans``, the
    ``structures`` files, the ``constraints`` (.cst) files and the ``doses`` it offers) and
    ``patient``, the name of the one to preselect (*patient* if the folder has it, else the
    first).

    A series is ``{series, has_cst, has_vdx, size, matches_ct}``; ``matches_ct`` tells
    whether its CT grid (from the header, no voxels are read) equals that of *ct*, the CT of
    the workspace: only then can structures, plan and dose influence of the folder, which
    belong to that grid, be imported onto *ct*. It is ``False`` without a *ct*.

    A dose is ``{path, label, kind, plan, name, primary}``: a dose cube (``kind`` ``"dc"``,
    ``"bc_dc"`` or ``"wc_dc"``) or a ``.dos`` file (``"dos"``) with a header that does not
    describe a CT, of a plan (``plan`` its number, else ``None``). ``name`` is the file name
    without ending, which names the result of an import; ``primary`` marks the nominal dose of
    its plan (``_dc.h5``, else its plain ``.dos``). Every ``.dos`` in the folder that has a
    header but no patient (e.g. ``mydose.dos``) is offered to all patients.
    """
    patients = importer.list_patients()
    folder_doses = _unclaimed_doses(importer.folder, patients)
    entries = []
    for found in patients:
        plan_doses = {
            number: _plan_doses(number, files) for number, files in found["plans"].items()
        }
        doses = [dose for number in sorted(plan_doses) for dose in plan_doses[number]]
        for _, files in sorted(found["series"].items()):
            doses += _series_doses(files)
        entries.append(
            {
                "patient": found["patient"],
                "series": [
                    _series_entry(number, files, importer, ct)
                    for number, files in sorted(found["series"].items())
                    if files.get("hed") and files.get("ctx")
                ],
                "plans": [
                    _plan_entry(number, files, bool(plan_doses[number]))
                    for number, files in sorted(found["plans"].items())
                ],
                "structures": _structure_files(found),
                "constraints": _constraint_files(found),
                "doses": _unique_doses([*doses, *folder_doses]),
            }
        )
    names = [entry["patient"] for entry in entries]
    if patient not in names:
        from pyRadPlan.io.voxelplan._importer import _has_image_data  # noqa: PLC0415

        with_images = [p["patient"] for p in patients if _has_image_data(p)]
        patient = (with_images or names or [None])[0]
    return {"patients": entries, "patient": patient}


def voxelplan_dose_entry(path: Any) -> dict[str, Any]:
    """Catalog entry of a ``.dos`` file picked by hand (``kind`` ``"dos"``, no plan, not primary).

    Raises
    ------
    ValueError
        If *path* is not a ``.dos`` file, has no header ``.hed`` of the same name next to it
        or the header describes a CT.
    """
    from pyRadPlan.io.voxelplan._scan import _hed_modality, dose_header  # noqa: PLC0415

    path = os.fspath(path)
    name = os.path.basename(path)
    if not name.lower().endswith(".dos"):
        raise ValueError(f"{name} is not a .dos file.")
    header = dose_header(path)
    if header is None:
        raise ValueError(f"The header {os.path.splitext(name)[0]}.hed of {name} was not found.")
    if _hed_modality(header) == "ct":
        raise ValueError(f"{os.path.basename(header)} describes a CT, not a dose.")
    return _dose_entry(path, "dos", None)


def voxelplan_file_choice(path: Any, catalog: Optional[dict] = None) -> dict[str, Optional[str]]:
    """Folder, patient and plan, series or dose selected by a Voxelplan file.

    With the scanned catalog, distinguish CT series from plans. Before the scan, return
    the file number as ``plan``; the file name alone cannot distinguish a CT header from
    a plan's header. ``dose`` is the path of a ``.dos`` file, else ``None``; the number of a
    ``.dos`` is a plan only if the catalog has that plan of the patient.
    """
    from pyRadPlan.io.voxelplan._scan import classify_file  # noqa: PLC0415

    path = os.fspath(path)
    info = classify_file(os.path.basename(path))
    patient = None if info is None else info["base"]
    number = None if info is None else info["num"]
    entries = [p for p in (catalog or {}).get("patients", []) if p["patient"] == patient]
    is_series = any(s["series"] == number for p in entries for s in p["series"])
    is_dose = path.lower().endswith(".dos")
    if is_dose and catalog is not None:
        is_plan = any(item["plan"] == number for p in entries for item in p["plans"])
    else:
        is_plan = not is_series
    return {
        "directory": os.path.dirname(os.path.abspath(path)),
        "patient": patient,
        "plan": number if is_plan else None,
        "series": number if is_series else None,
        "dose": path if is_dose else None,
    }


def is_voxelplan_file(path: Any) -> bool:
    """Whether Load File routes *path* to the Voxelplan import dialog.

    Any existing file with an extension of the Voxelplan format (``.pln``, ``.hed``, ``.dos``,
    in any case; ``format_for_path`` decides, no other format claims them), whatever its name:
    a backup like ``synth105.2009Dec22_141328.pln`` opens the dialog on its folder, with the
    default patient (see :func:`voxelplan_file_choice`).
    """
    from pyRadPlan.io._factory import format_for_path  # noqa: PLC0415

    path = os.fspath(path)
    return os.path.isfile(path) and format_for_path(path) == "voxelplan"


def _require_voxelplan() -> None:
    reason = voxelplan_missing()
    if reason:
        raise PreconditionError(reason, "not_available")


def prepare_scan_voxelplan(
    session: Any, directory: Any, patient: Optional[str] = None
) -> Operation:
    """Scan a Voxelplan folder; the commit returns ``{"importer": ..., "catalog": ...}``.

    The importer goes with the user's choice to :func:`prepare_import_voxelplan`;
    *patient* is the one the catalog preselects. The CT series are compared with the CT of
    the workspace (their ``matches_ct``, see :func:`voxelplan_catalog`).
    """
    from pyRadPlan.io.voxelplan import VoxelplanImporter  # noqa: PLC0415

    _require_voxelplan()
    importer = VoxelplanImporter(os.fspath(directory))
    ct = session.workspace.ct
    return Operation(
        "scan_voxelplan",
        "Scanning Voxelplan folder",
        lambda: voxelplan_catalog(importer, patient, ct),
        lambda catalog: {"importer": importer, "catalog": catalog},
    )


def _voxelplan_machine(machine: Any) -> Any:
    if machine is None or not isinstance(machine, (str, os.PathLike)):
        return machine
    text = os.fspath(machine)
    if text.lower().endswith(".mat"):
        from pyRadPlan.machines import load_machine  # noqa: PLC0415

        return load_machine(text)
    return text


def _import_voxelplan_plan(  # noqa: PLR0913 - the import context
    reader: Any,
    sel: Mapping[str, Any],
    ct: Any,
    with_dij: bool,
    data: dict[str, Any],
    notes: list[str],
    step: Any,
    keep_ct: bool = False,
) -> None:
    plan = sel["plan"]
    try:
        imported = reader.load_plan(
            plan,
            ct=ct,
            radiation_mode=sel.get("radiation_mode"),
            machine=_voxelplan_machine(sel.get("machine")),
            energy_tolerance=float(
                1.0 if sel.get("energy_tolerance") is None else sel["energy_tolerance"]
            ),
            isocenter=sel.get("isocenter") or "auto",
        )
    except Exception as exc:  # noqa: BLE001 - the plan must not fail the import
        notes.append(f"The plan {plan} was not imported: {exc}")
    else:
        data["stf"], data["pln"] = imported["stf"], imported["pln"]
        if imported["result"] is None:
            notes.append(f"Plan {plan} has no weights matching its steering files.")
        elif keep_ct:
            data[ADDED_RESULT_KEY] = (reader.plan_name(plan), imported["result"])
        else:
            data["result"] = imported["result"]
    step.advance()
    if with_dij:
        if "stf" in data:
            try:
                data["dij"] = reader.load_dij(plan, ct=ct, imported=imported)
            except Exception as exc:  # noqa: BLE001 - the dij must not fail the import
                notes.append(f"The dose influence matrix was not imported: {exc}")
        step.advance()


def _import_voxelplan_doses(  # noqa: PLR0913 - the import context
    reader: Any, paths: Sequence[str], ct: Any, notes: list[str], step: Any, grid: str = "ct"
) -> dict[str, Any]:
    """Read the dose files *paths*, named by their file names, on their own grid or that of *ct*."""
    doses: dict[str, Any] = {}
    for dose_path in paths:
        basename = os.path.basename(dose_path)
        try:
            dose = reader.load_dose_file(dose_path, ct=ct, grid=grid)
        except Exception as exc:  # noqa: BLE001 - a dose must not fail the import
            notes.append(f"The dose {basename} was not imported: {exc}")
        else:
            name = unique_name(os.path.splitext(basename)[0], {*doses, DEFAULT_RESULT_NAME})
            doses[name] = dose
        step.advance()
    return doses


def _offer_voxelplan_dose_grid(
    data: dict[str, Any], doses: Mapping[str, Any], ct: Any, kept_cst: Any, notes: list[str]
) -> None:
    """Offer the grid of the first imported dose off the CT grid to the plan (see above).

    Doses on the CT grid offer nothing, silently: the dialogs tick the choice for a plan that is
    imported with doses, which are mostly ``.dos`` files on the CT grid.
    """
    from pyRadPlan.core import same_grid  # noqa: PLC0415

    if data.get("dij") is not None:
        notes.append(
            "The dose grid of the plan was not set to that of the dose: the dose influence "
            "matrix imported with the plan is on the CT grid."
        )
        return
    source = next((d for d in doses.values() if not same_grid(d, ct.cube_hu)), None)
    if source is not None:
        _offer_dose_grid(data, source, ct, data.get("cst", kept_cst), notes)


def prepare_import_voxelplan(
    session: Any, importer: Any, selection: Mapping[str, Any]
) -> Operation:
    """Import the chosen CT, structures, plan and doses of a scanned Voxelplan folder.

    *selection*: ``patient`` and ``series`` (``None``: the first), ``plan`` (a plan number or
    file; ``None``: CT and structures only), ``structures`` (``None`` none, ``"auto"`` the
    importer's choice for the plan, or a structure file), ``constraints`` (``None`` or
    ``"auto"``: those of the plan, or a ``.cst`` file), ``load_plan`` (steering information,
    plan and weights), ``radiation_mode`` (``None``: from the energies), ``machine``
    (``None``: Generic, a machine name or the path of a machine ``.mat``),
    ``energy_tolerance``, ``isocenter`` (``"auto"``, ``"pln"``, ``"dij"`` or a world vector, see
    ``VoxelplanImporter.load_plan``), ``load_dij`` (also the dose influence matrix of the plan, with
    ``load_plan``; large), ``doses`` (paths of dose files: dose cubes of the catalog's
    ``doses`` or any ``.dos`` with its header, independent of the plan), ``own_grid`` (default
    ``True``) and ``adopt_dose_grid`` (default ``False``). Each dose becomes a result of its own
    (of the CT, ``ct_grid``), named by its file name (suffixed if taken in this import), on its
    own grid if that has the axes of the CT (``own_grid``), else on the CT grid. With
    ``adopt_dose_grid`` the plan takes the grid of the first dose that is not on the CT grid as
    its dose grid (see :func:`~pyRadPlan.plan.plan_dose_grid`); not with ``load_dij``, whose
    matrix is on the CT grid. A plan or dose that cannot be imported is reported and does not
    fail the rest. Merged as a load is.

    With ``keep_ct`` the CT of the workspace stays: no CT is imported, ``series`` only places
    the files of the folder in its frame (``.dos``) and defines the grid that the structures,
    plan and dose influence belong to, and ``structures`` is ``None`` (keep those of the
    workspace) unless given. The doses are added as results, and so are the weights of the
    plan: they become a result named after the plan (``<patient><number>``, suffixed if taken)
    and the active result, while the existing results are kept; the dose influence matrix of
    the workspace, which belongs to the previous steering information, is removed with a
    new plan (see :func:`~pyRadPlan.app._stages.merge_loaded_data`). It raises
    :class:`PreconditionError` ``"no_ct"`` if the workspace has no CT, and ``"grid_mismatch"``
    if structures or a plan are selected and the CT grid of the series differs from the CT of
    the workspace (size, direction, spacing or origin; see :func:`voxelplan_catalog`), as the
    files of the folder belong to the grid of its CT. Importing only doses works for any CT.
    """
    from pyRadPlan.io.voxelplan import VoxelplanImporter  # noqa: PLC0415

    _require_voxelplan()
    sel = dict(selection)
    path = importer.path
    keep_ct = bool(sel.get("keep_ct"))
    kept = session.workspace.ct if keep_ct else None
    if keep_ct and kept is None:
        raise PreconditionError(
            "Importing onto the current CT needs a CT in the workspace", "no_ct"
        )
    plan = sel.get("plan")
    structures = sel.get("structures") if keep_ct else sel.get("structures", "auto")
    constraints = sel.get("constraints")
    constraints = None if constraints == "auto" else constraints
    dose_paths = list(dict.fromkeys(os.fspath(p) for p in sel.get("doses") or []))
    with_plan = plan is not None and bool(sel.get("load_plan"))
    with_dij = with_plan and bool(sel.get("load_dij"))
    dose_placement = "own" if sel.get("own_grid", True) else "ct"
    adopt = bool(sel.get("adopt_dose_grid"))
    kept_cst = session.workspace.cst if keep_ct else None
    reader = VoxelplanImporter(path, patient=sel.get("patient"), series=sel.get("series"))
    if keep_ct and (structures is not None or with_plan):
        grid = reader.ct_grid()
        if not voxelplan_series_matches(grid, kept):
            reason = (
                "The CT grid of the Voxelplan series differs from the CT in the workspace"
                if grid is not None
                else "The folder has no CT image series to compare with the CT in the workspace"
            )
            raise PreconditionError(
                f"{reason}, so its structures and plan cannot be imported onto it; "
                "only doses can.",
                "grid_mismatch",
            )

    def compute() -> dict:
        notes: list[str] = []
        data: dict[str, Any] = {LOAD_NOTES_KEY: notes}
        steps = (structures is not None) + with_plan + with_dij + len(dose_paths)
        if keep_ct and not steps:
            notes.append("Nothing was selected to import.")
            return data
        with reader.progress("Importing Voxelplan", total=steps if keep_ct else steps + 1) as step:
            ct = kept
            if not keep_ct:
                ct = reader.load_ct()
                data["ct"] = ct
                step.advance()
            if structures is not None:
                cst = reader.load_cst(
                    ct,
                    plan=plan,
                    structures=None if structures == "auto" else structures,
                    constraints=constraints,
                )
                if cst is not None:
                    data["cst"] = cst
                step.advance()
            if with_plan:
                _import_voxelplan_plan(reader, sel, ct, with_dij, data, notes, step, keep_ct)
            doses = _import_voxelplan_doses(reader, dose_paths, ct, notes, step, dose_placement)
            if doses:
                data["doses"] = doses
                if adopt:
                    _offer_voxelplan_dose_grid(data, doses, ct, kept_cst, notes)
        return data

    return Operation(
        "import_voxelplan",
        "Importing Voxelplan data",
        lambda: collect_load_notes(compute),
        session._commit_loaded,
    )


# ----------------------------------------------------------------------
# DICOM folder upload (the browser's Load Folder)
# ----------------------------------------------------------------------


@dataclass
class DicomUpload:
    """An uploaded DICOM folder kept on the session between ``scan`` and ``import``."""

    directory: str
    importer: Any
    #: File name in the upload folder -> path, for the files the catalog names.
    files: dict[str, str]


def _upload_file_names(names: Sequence[str]) -> list[str]:
    """Flat, unique, safe file names for uploaded paths (``a/b.dcm`` -> ``b.dcm``)."""
    taken: set[str] = set()
    out = []
    for name in names:
        base = _upload_name(name)
        if base in (".", ".."):
            base = "upload"
        stem, ext = os.path.splitext(base)
        candidate, i = base, 2
        while candidate.lower() in taken:
            candidate = f"{stem}_{i}{ext}"
            i += 1
        taken.add(candidate.lower())
        out.append(candidate)
    return out


def dicom_upload(session: Any) -> Optional[DicomUpload]:
    """Return the DICOM upload awaiting its import on *session*, if any."""
    return getattr(session, "_dicom_upload", None)


def discard_dicom_upload(session: Any) -> None:
    """Drop the uploaded DICOM folder of *session* and delete its files."""
    upload = dicom_upload(session)
    session._dicom_upload = None
    if upload is not None:
        shutil.rmtree(upload.directory, ignore_errors=True)


def _catalog_payload(catalog: Mapping[str, list], files: Mapping[str, str]) -> dict:
    name_of = {path: name for name, path in files.items()}
    return {
        "series": [
            {
                "series_uid": s["series_uid"],
                "description": s["description"],
                "num_slices": s["num_slices"],
            }
            for s in catalog["series"]
        ],
        "structs": [
            {
                "file": name_of[s["path"]],
                "modality": s["modality"],
                "label": s["label"],
                "structure_names": list(s["structure_names"]),
            }
            for s in catalog["structs"]
        ],
        "doses": [
            {
                "file": name_of[d["path"]],
                "summation": d["summation"],
                "description": d["description"],
            }
            for d in catalog["doses"]
        ],
    }


def prepare_scan_dicom_upload(session: Any, files: Sequence[Mapping[str, Any]]) -> Operation:
    """Write uploaded files (``{name, data}``) into a folder and scan it as DICOM.

    The commit keeps the upload on the session for :func:`prepare_import_dicom_upload`
    (a previous one is discarded) and returns the catalog with the CT series, structure sets
    and doses; structure sets and doses are named by their file name in the upload.
    """
    from pyRadPlan.io.dicom import DicomImporter  # noqa: PLC0415

    _require_dicom()
    if not files:
        raise ValueError("No files were given")
    names = _upload_file_names([str(f.get("name", "")) for f in files])
    payloads = [f.get("data") for f in files]

    def compute() -> dict:
        directory = tempfile.mkdtemp(prefix="pyradplan-dicom-")
        try:
            paths = {}
            for name, data in zip(names, payloads):
                path = os.path.join(directory, name)
                with open(path, "wb") as handle:
                    handle.write(memoryview(np.ascontiguousarray(data)).cast("B"))
                paths[name] = path
            importer = DicomImporter(directory)
            catalog = dicom_catalog(importer)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        if not (catalog["series"] or catalog["structs"] or catalog["doses"]):
            shutil.rmtree(directory, ignore_errors=True)
            raise PreconditionError(
                "No DICOM CT series, structure set or dose was found in the chosen files",
                "no_dicom",
            )
        return {"upload": DicomUpload(directory, importer, paths), "catalog": catalog}

    def commit(value: dict) -> dict:
        discard_dicom_upload(session)
        session._dicom_upload = value["upload"]
        return _catalog_payload(value["catalog"], value["upload"].files)

    return Operation("scan_dicom", "Scanning DICOM files", compute, commit)


def prepare_import_dicom_upload(session: Any, selection: Mapping[str, Any]) -> Operation:
    """Import the chosen objects of the uploaded DICOM folder (see :func:`prepare_import_dicom`).

    *selection* names structure set and dose by their file name in the catalog.
    """
    upload = dicom_upload(session)
    if upload is None:
        raise PreconditionError("No DICOM folder was loaded; choose one first", "no_dicom_upload")
    sel = dict(selection)
    for key in ("struct_file", "dose_file"):
        name = sel.get(key)
        if name is not None:
            if name not in upload.files:
                raise ValueError(f"{name!r} is not a file of the chosen DICOM folder")
            sel[key] = upload.files[name]
    return prepare_import_dicom(session, upload.importer, sel)


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "export"


def unique_stems(stems: Iterable[str]) -> list[str]:
    """Return the file name stems with repeated ones numbered (``a_2``), ignoring case."""
    taken: set[str] = set()
    unique = []
    for base in stems:
        stem, i = base, 2
        while stem.lower() in taken:
            stem = f"{base}_{i}"
            i += 1
        taken.add(stem.lower())
        unique.append(stem)
    return unique


def image_keys(results: Any) -> list[str]:
    """Keys of the quantities that can be saved as images.

    These are the whole-volume quantities of all results (the entries of
    :meth:`Workspace.result_entries`), ``"[<result>/]<quantity>"``; per-beam and
    per-scenario lists are not offered.
    """
    return list(full_quantities(results))


def _zip_folder(folder: str) -> tuple[bytes, list[str]]:
    members = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for root, _, files in os.walk(folder):
            for name in sorted(files):
                path = os.path.join(root, name)
                member = os.path.relpath(path, folder).replace(os.sep, "/")
                archive.write(path, member)
                members.append(member)
    return buffer.getvalue(), sorted(members)


def _file_result(filename: str, mime: str, data: bytes, files=None) -> dict[str, Any]:
    result = {"filename": filename, "mime": mime, "data": np.frombuffer(data, dtype=np.uint8)}
    if files is not None:
        result["files"] = files
    return result


def _result_images(
    session: Any, quantities: Optional[Sequence[str]], dose_grid: bool = True
) -> dict[str, Any]:
    """Return the images to save by key, on the grid they are stored on or on the CT grid.

    Without *quantities* these are the whole-volume quantities of all results; a chosen
    key may also name a per-beam or per-scenario component. With ``dose_grid=False`` the
    images are resampled onto the CT grid (those stored there are not).
    """
    entries = session.workspace.result_entries()
    grid = "stored" if dose_grid else "ct"
    if quantities is None:
        keys = list(full_quantities(entries))
    else:
        available = result_components(entries)
        if isinstance(quantities, str):
            raise TypeError("quantities must be a list of component keys")
        keys = list(dict.fromkeys(quantities))
        unknown = [key for key in keys if key not in available]
        if unknown:
            raise KeyError(
                f"No volume quantity {unknown} in the results; available: {list(available)}"
            )
    if not keys:
        raise PreconditionError("The results have no exportable image quantities", "no_data")
    images = result_components(entries, grid, keys)
    return {key: images[key] for key in keys}


def _require(obj: Any, what: str) -> None:
    if obj is None:
        raise PreconditionError(f"No {what} to save", "no_data")


def dicom_position_reason(ct: Any) -> Optional[str]:
    """Why no RT plan can be exported for the patient position of *ct*, ``None`` if it can."""
    info = getattr(ct, "dicom_info", None)
    position = (getattr(info, "patient_position", None) or "HFS").upper()
    if position == "HFS":
        return None
    return f"RT plans can only be exported for head first supine patients, not {position}"


def _dicom_plan(ws: Any) -> dict[str, Any]:
    """Return the plan of the active result for a DICOM export: ``pln``, ``stf``, ``weights``.

    ``pln`` selects the Dose Summation Type. The steering information and weights, which give
    the RT (Ion) Plan, are left out when there are none or they do not fit together.
    """
    plan = {"pln": ws.pln}
    stf = ws.stf
    if stf is None:
        return plan
    reason = dicom_position_reason(ws.ct)
    if reason is not None:
        warnings.warn(f"{reason}; the DICOM export leaves out the RT plan.", stacklevel=3)
        return plan
    weights = ws.result.fluence if ws.result is not None else None
    if weights is not None and np.size(weights) != stf.total_number_of_bixels:
        warnings.warn(
            "The fluence of the active result does not fit the steering information; "
            "the DICOM export leaves out the RT plan.",
            stacklevel=3,
        )
        return plan
    return {**plan, "stf": stf, "weights": weights}


def _dicom_doses(images: Mapping[str, Any]) -> dict[str, Any]:
    """Return the images of *images* DICOM RTDOSE stores (physical and RBE-weighted dose)."""
    from pyRadPlan.io.dicom._export_dose import RESULT_DOSE_TYPES  # noqa: PLC0415
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415

    doses = {k: v for k, v in images.items() if split_result_key(k)[1] in RESULT_DOSE_TYPES}
    if not doses:
        raise PreconditionError(
            "DICOM RTDOSE stores physical and RBE-weighted doses only; select one of them",
            "no_data",
        )
    skipped = [k for k in images if k not in doses]
    if skipped:
        warnings.warn(
            f"DICOM RTDOSE export skips the quantities {', '.join(skipped)}.", stacklevel=3
        )
    return doses


def _save_inputs(
    session: Any,
    obj: str,
    fmt: str,
    quantities: Optional[Sequence[str]],
    structure_format: Optional[str],
    dose_grid: bool = True,
) -> tuple[ExportFormat, dict[str, Any], Any, dict[str, Any]]:
    """Check a save and capture what it writes.

    Returns the format entry, the objects, the CT and further keyword arguments of
    :func:`write_export` (the plan of a result DICOM export). The images of a result are on
    the grid they are stored on, or on the CT grid with ``dose_grid=False``.
    """
    entry = _export_format(obj, fmt, structure_format)
    reason = entry.reason()
    if reason is not None:
        raise PreconditionError(f"Cannot save {obj} as {entry.label}: {reason}", "not_available")
    ws = session.workspace
    extra: dict[str, Any] = {}
    if obj == "workspace":
        _require(ws.ct, "CT (a workspace needs one)")
        objects = {key: value for key, value in ws.snapshot().items() if value is not None}
        # ``result`` is the active one of ``results``, for readers of a single result.
        objects.update(results=ws.results, active_result=ws.active_result)
    elif obj == "result":
        objects = _result_images(session, quantities, dose_grid)
        if entry.format == "dcm":
            objects = _dicom_doses(objects)
            extra = {"plan": _dicom_plan(ws), "active_name": ws.active_result}
    else:
        _require(
            getattr(ws, obj),
            {"pln": "plan", "dij": "dose influence", "cst": "structure set"}[obj],
        )
        objects = {obj: getattr(ws, obj)}
    return entry, objects, ws.ct, extra


def matrad_field(key: str) -> str:
    """``resultGUI`` field of a quantity key: matRad's name, ``<name>_<result>`` for other results."""
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415

    tag, quantity = split_result_key(key)
    field = MATRAD_RESULT_NAMES.get(quantity) or re.sub(r"\W+", "_", quantity).strip("_")
    return f"{field}_{_safe_name(tag)}" if tag else field


def _result_folders(
    target: str, tags: Sequence[str], active_name: Optional[str]
) -> dict[str, str]:
    """Return the DICOM folder of each result: *target*, or a subfolder each for several."""
    if len(tags) == 1:
        return {tags[0]: target}
    stems = unique_stems(_safe_name(tag or active_name or "active") for tag in tags)
    return {tag: os.path.join(target, stem) for tag, stem in zip(tags, stems)}


def _write_result_dicom(  # noqa: PLR0913 - the export context
    images: Mapping[str, Any],
    target: str,
    ct: Any,
    plan: Mapping[str, Any],
    active_name: Optional[str],
    overwrite: bool,
) -> list[str]:
    """Write the doses of each result with the CT into a DICOM folder of its own.

    The doses of the active result reference its RT (Ion) Plan (*plan*). With doses of one
    result, *target* is that folder, otherwise it holds one subfolder per result.
    """
    from pyRadPlan.io.dicom import DicomExporter  # noqa: PLC0415
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415
    from pyRadPlan.result import validate_result  # noqa: PLC0415

    groups: dict[str, dict[str, Any]] = {}
    for key, image in images.items():
        tag, quantity = split_result_key(key)
        groups.setdefault(tag, {})[quantity] = image
    folders = _result_folders(target, list(groups), active_name)
    for tag, doses in groups.items():
        objects: dict[str, Any] = {"ct": ct, "result": validate_result(doses)}
        if not tag:
            objects.update(plan)
        DicomExporter(folders[tag], overwrite=overwrite).save(**objects)
    return [target]


def existing_dicom_files(
    entry: ExportFormat,
    objects: Mapping[str, Any],
    target: str,
    active_name: Optional[str] = None,
) -> list[str]:
    """Return the DICOM files a save of *objects* as *entry* into *target* would replace."""
    if entry.format != "dcm":
        return []
    from pyRadPlan.io.dicom import find_dicom_files  # noqa: PLC0415
    from pyRadPlan.quantities._display_names import split_result_key  # noqa: PLC0415

    folders = [target]
    if entry.object == "result":
        tags = list(dict.fromkeys(split_result_key(key)[0] for key in objects))
        if tags:
            folders = list(_result_folders(target, tags, active_name).values())
    return [path for folder in folders for path in find_dicom_files(folder)]


def _write_result(  # noqa: PLR0913 - the export context
    entry: ExportFormat,
    images: dict[str, Any],
    target: str,
    ct: Any = None,
    plan: Optional[Mapping[str, Any]] = None,
    active_name: Optional[str] = None,
    overwrite: bool = False,
) -> list[str]:
    from pyRadPlan.io import save_data  # noqa: PLC0415

    if entry.format == "mat":
        from pyRadPlan.app._views import _quantity_on_ct_grid  # noqa: PLC0415

        sitk = _sitk()
        result_gui = {}
        fields = unique_stems(matrad_field(key) for key in images)
        for field, image in zip(fields, images.values()):
            # matRad cubes carry no geometry and are read on the CT grid
            array = (
                sitk.GetArrayFromImage(image) if ct is None else _quantity_on_ct_grid(image, ct)
            )
            result_gui[field] = np.transpose(array, (1, 2, 0))
        save_data(file_name=target, format="mat", resultGUI=result_gui)
        return [target]
    if entry.format == "dcm":
        return _write_result_dicom(images, target, ct, plan or {}, active_name, overwrite)
    if len(images) == 1:
        (image,) = images.values()
        return [save_data(file_name=target, format=entry.format, dose=image)]
    os.makedirs(target, exist_ok=True)
    return [
        save_data(
            file_name=os.path.join(target, f"{stem}{entry.extension}"),
            format=entry.format,
            dose=image,
        )
        for stem, image in zip(unique_stems(map(_safe_name, images)), images.values())
    ]


def write_export(  # noqa: PLR0913 - the export context
    entry: ExportFormat,
    objects: Mapping[str, Any],
    ct: Any,
    target: str,
    *,
    plan: Optional[Mapping[str, Any]] = None,
    active_name: Optional[str] = None,
    overwrite: bool = False,
) -> list:
    """Write *objects* as *entry* to *target* and return the paths written.

    *target* is a file, or a folder where :func:`writes_folder` says so. For a result,
    *objects* are the images to write by quantity key; each is written on its own grid,
    except for matRad, whose cubes are resampled onto the grid of *ct*. A result DICOM
    export adds the CT and the RT (Ion) Plan *plan* of the active result (*active_name*).
    DICOM replaces DICOM files in the target folder only with *overwrite*.
    """
    from pyRadPlan.io import save_data  # noqa: PLC0415

    if entry.object == "result":
        return _write_result(entry, dict(objects), target, ct, plan, active_name, overwrite)
    if entry.archive and entry.format == "dcm":
        from pyRadPlan.io.dicom import DicomExporter  # noqa: PLC0415

        DicomExporter(target, structure_format=entry.structure_format, overwrite=overwrite).save(
            **objects
        )
        return [target]
    options = dict(entry.options) or None
    return [
        save_data(file_name=target, format=entry.format, exporter_options=options, **objects)
        or target
    ]


def _save_label(obj: str) -> str:
    return {"workspace": "Saving workspace", "result": "Saving result"}.get(obj, f"Saving {obj}")


def _file_target(path: str, entry: ExportFormat) -> str:
    extensions = path_extensions(entry)
    if path.lower().endswith(tuple(e.lower() for e in extensions)):
        return path
    if not os.path.splitext(path)[1]:
        return path + entry.extension
    raise ValueError(f"Use {' or '.join(extensions)} to save {_OBJECT_NAMES[entry.object]}.")


def prepare_save_path(  # noqa: PLR0913 - the save options
    session: Any,
    object: str,  # noqa: A002 - the export.save parameter name
    format: str,  # noqa: A002 - the export.save parameter name
    path: Any,
    quantities: Optional[Sequence[str]] = None,
    structure_format: Optional[str] = None,
    label: Optional[str] = None,
    overwrite: bool = False,
    dose_grid: bool = True,
) -> Operation:
    """Write a workspace object to *path* (Qt File > Save ...); returns the paths written.

    *path* is a file, or a folder where :func:`writes_folder` says so (structure label maps
    and DICOM, several result quantities, result DICOM). A file without an ending gets the
    format's; another format's ending is refused. Pending plan-form edits are the
    frontend's to apply first. A DICOM save into a folder that holds DICOM files raises
    :class:`PreconditionError` ``"exists"`` unless *overwrite* is set, which replaces them.
    The quantities of a result are written on the grid they are stored on (the dose grid of a
    plan result), or resampled onto the CT grid with ``dose_grid=False``; matRad files always
    hold CT-grid cubes.
    """
    entry, objects, ct, extra = _save_inputs(
        session, object, format, quantities, structure_format, dose_grid
    )
    target = os.fspath(path)
    if not writes_folder(entry, len(objects)):
        target = _file_target(target, entry)
    existing = existing_dicom_files(entry, objects, target, extra.get("active_name"))
    if existing and not overwrite:
        raise PreconditionError(
            f"The folder already contains {len(existing)} DICOM file(s):\n{target}",
            "exists",
            data={"files": existing},
        )

    def compute() -> list:
        return write_export(entry, objects, ct, target, overwrite=overwrite, **extra)

    return Operation("save_path", label or _save_label(object), compute, lambda written: written)


def _download_target(
    entry: ExportFormat, objects: Mapping[str, Any], folder: str, base: Optional[str]
) -> tuple[str, str, bool]:
    """Where a download is written in *folder*: the target, the file name, whether zipped."""
    obj = entry.object
    if obj != "result":
        name = f"{base or obj}{entry.extension}"
        if entry.archive:
            return os.path.join(folder, "export"), name, True
        return os.path.join(folder, name), name, False
    if entry.format == "mat":
        name = f"{base or 'result'}.mat"
        return os.path.join(folder, name), name, False
    if entry.format == "dcm":
        return os.path.join(folder, "dicom"), f"{base or 'result'}_dicom.zip", True
    if len(objects) == 1:
        name = f"{base or _safe_name(next(iter(objects)))}{entry.extension}"
        return os.path.join(folder, name), name, False
    return os.path.join(folder, "files"), f"{base or 'result'}.zip", True


def save(
    session: Any,
    object: str,  # noqa: A002 - protocol parameter name
    format: str,  # noqa: A002 - protocol parameter name
    quantities: Optional[Sequence[str]] = None,
    structure_format: Optional[str] = None,
    basename: Optional[str] = None,
    dose_grid: bool = True,
) -> dict[str, Any]:
    """Write a workspace object to a ``FileResult`` (``export.save``, Qt File > Save ...).

    Written by :func:`write_export` into a temporary folder, as :func:`prepare_save_path`
    writes to a path. Pending plan-form edits are the frontend's to apply first, as the Qt
    widget asks for them before Save Plan and Save Workspace. *dose_grid* is as in
    :func:`prepare_save_path`.
    """
    entry, objects, ct, extra = _save_inputs(
        session, object, format, quantities, structure_format, dose_grid
    )
    base = _safe_name(os.path.splitext(basename)[0]) if basename else None
    if base and basename.lower().endswith(".nii.gz"):
        base = _safe_name(basename[: -len(".nii.gz")])

    def compute() -> dict[str, Any]:
        folder = tempfile.mkdtemp(prefix="pyradplan-export-")
        try:
            target, name, zipped = _download_target(entry, objects, folder, base)
            written = write_export(entry, objects, ct, target, **extra)
            if zipped:
                data, members = _zip_folder(target)
                return _file_result(name, MIME_ZIP, data, members)
            with open(written[0], "rb") as handle:
                return _file_result(name, entry.mime, handle.read())
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    return session.execute(Operation("export_save", _save_label(object), compute, lambda v: v))
