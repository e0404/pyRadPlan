"""Top-level import/export API: ``load_patient``, ``load_data`` and ``save_data``."""

import os
import warnings
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Union

import SimpleITK as sitk

from pyRadPlan.core import BaseDataFile, get_base_data_kind, list_base_data
from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.datasets import DownloadableCase, available_datasets, downloadable_cases
from pyRadPlan.result import PlanResult, validate_result

from .base import ANY_OBJECT, BaseExporter
from .matlab import validate_matrad_patient
from ._bundle import ExportBundle
from ._factory import (
    DEFAULT_SAVE_FORMAT,
    detect_format,
    get_importer,
    get_exporter,
    get_available_formats,
    is_container_format,
    default_extension,
    format_for_path,
)

logger = logging.getLogger(__name__)

_FORMAT_ALIASES = {"matlab": "mat", "dicom": "dcm"}


def _normalize_format(fmt: str) -> str:
    """Normalize a user-supplied format string to a registry key."""
    key = fmt.lower().lstrip(".")
    key = _FORMAT_ALIASES.get(key, key)
    if key not in get_available_formats():
        raise ValueError(f"Unsupported format: {fmt!r}")
    return key


def list_phantoms() -> list[BaseDataFile]:
    """Return the phantom files, shipped ones first, then the user's and the shared ones.

    Phantoms are the ``.mat`` (matRad) and ``.npz`` files in the ``phantoms`` folders of
    the base data (see :mod:`pyRadPlan.core._base_data`): ``pyRadPlan/data/phantoms``,
    ``<data_dir>/phantoms`` and ``<root>/phantoms`` for each root in
    ``pyRadPlan.settings.base_data_path``. A phantom is named by its file name without
    the ending; a file named like one listed before it is skipped, whatever its ending.
    """
    phantoms: list[BaseDataFile] = []
    seen: set[str] = set()
    for entry in list_base_data("phantoms"):
        stem = os.path.splitext(entry.name)[0].casefold()
        if stem not in seen:
            seen.add(stem)
            phantoms.append(entry)
    return phantoms


def available_phantoms() -> list[str]:
    """Names of the available phantoms (see :func:`list_phantoms`), e.g. ``["TG119"]``."""
    return [os.path.splitext(entry.name)[0] for entry in list_phantoms()]


@dataclass(frozen=True)
class ProvidedPhantom:
    """A curated phantom (see :func:`provided_phantoms`).

    Attributes
    ----------
    name : str
        Name to load it by: its file name without the ending, or ``"<dataset>/<case>"``.
    path : Traversable, Path or str
        Location of the file, or the web page of the dataset if it must be downloaded first.
    source : {"bundled", "provided", "dataset"}
        Whether it ships with pyRadPlan, is in a folder of
        ``pyRadPlan.settings.provided_phantoms_path`` or belongs to an example dataset
        (:mod:`pyRadPlan.datasets`).
    location : {"local", "download"}
        Whether the file is on this computer or must be downloaded first.
    size : int, optional
        Size of the download in bytes.
    group : str
        Heading to list it under: the name of its dataset for those of a dataset.
    description, license, citation, homepage : str
        What it is, its license, what to cite and its web page. Empty if unknown.
    """

    name: str
    path: Any
    source: Literal["bundled", "provided", "dataset"]
    location: Literal["local", "download"] = "local"
    size: Optional[int] = None
    group: str = ""
    description: str = ""
    license: str = ""
    citation: str = ""
    homepage: str = ""

    @property
    def label(self) -> str:
        """Name within its group, e.g. ``"PROSTATE"`` for ``"CORT/PROSTATE"``."""
        return self.name.removeprefix(f"{self.group}/")


_LOCAL_GROUPS = {
    "bundled": "Shipped with pyRadPlan",
    "provided": "Provided with this installation",
}


def provided_phantoms_dirs() -> list[Path]:
    """Folders listed in ``pyRadPlan.settings.provided_phantoms_path``."""
    from pyRadPlan._settings import get_settings  # noqa: PLC0415

    entries = get_settings().provided_phantoms_path.split(os.pathsep)
    return [Path(entry.strip()).expanduser() for entry in entries if entry.strip()]


def provided_phantoms() -> list[ProvidedPhantom]:
    """Return the curated phantoms: the shipped, the provided and the downloadable ones.

    The provided phantoms are the ``.mat`` and ``.npz`` files directly in the folders of
    ``pyRadPlan.settings.provided_phantoms_path`` (``PYRADPLAN_PROVIDED_PHANTOMS_PATH``), each
    folder sorted by name, e.g. the datasets of a standalone installation for teaching. Unlike
    :func:`list_phantoms`, the user's and the shared phantom folders are not included. A file
    named like one listed before it is skipped, whatever its ending.

    The downloadable phantoms are the cases of the example datasets
    (:func:`pyRadPlan.datasets.available_datasets`). Listing them touches no network:
    :func:`pyRadPlan.datasets.download_case` downloads a case. With
    ``pyRadPlan.settings.ai.modelhub_offline`` only those downloaded before are listed.
    """
    phantoms = _local_provided_phantoms()
    for case in downloadable_cases():
        cached = case.cached()
        dataset = case.dataset
        phantoms.append(
            ProvidedPhantom(
                name=case.name,
                path=dataset.homepage if cached is None else cached,
                source="dataset",
                location="download" if cached is None else "local",
                size=case.size if cached is None else None,
                group=dataset.name,
                description=case.case.description or dataset.description,
                license=case.license,
                citation=case.citation,
                homepage=dataset.homepage,
            )
        )
    return phantoms


def _local_provided_phantoms() -> list[ProvidedPhantom]:
    """Return the phantoms shipped with pyRadPlan and those of the provided folders."""
    endings = get_base_data_kind("phantoms").endings
    phantoms: list[ProvidedPhantom] = []
    seen: set[str] = set()

    def add(name: str, path: Any, source: Literal["bundled", "provided"]) -> None:
        stem = os.path.splitext(name)[0]
        if stem.casefold() not in seen:
            seen.add(stem.casefold())
            phantoms.append(ProvidedPhantom(stem, path, source, group=_LOCAL_GROUPS[source]))

    for entry in list_base_data("phantoms", source="bundled"):
        add(entry.name, entry.path, "bundled")
    for folder in provided_phantoms_dirs():
        if not folder.is_dir():
            logger.warning("Provided phantom folder %s does not exist", folder)
            continue
        files = sorted(
            (f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in endings),
            key=lambda f: (f.name.casefold(), f.name),
        )
        for file in files:
            add(file.name, file, "provided")
    return phantoms


def find_phantom(name: str) -> Any:
    """
    Find a phantom like :func:`phantom_path`, also one that was not downloaded yet.

    Returns
    -------
    Traversable or DownloadableCase
        The phantom file, or the case of an example dataset (its ``download()`` returns the
        file).
    """
    stem, ending = os.path.splitext(name)
    if ending.lower() not in get_base_data_kind("phantoms").endings:
        stem = name
    candidates = [(p.name, p.path) for p in _local_provided_phantoms()]
    candidates += [(os.path.splitext(e.name)[0], e.path) for e in list_phantoms()]
    candidates += [(c.name, c) for dataset in available_datasets() for c in dataset.downloadable()]
    for candidate, found in candidates:
        if candidate.casefold() == stem.casefold():
            return found
    names = ", ".join(dict.fromkeys(candidate for candidate, _ in candidates))
    raise FileNotFoundError(f"No phantom named {name!r}; available: {names}")


def phantom_path(name: str) -> Any:
    """
    Resolve a phantom by name (see :func:`provided_phantoms` and :func:`list_phantoms`).

    The phantoms shipped with pyRadPlan come first, then the provided ones, then those of the
    user's and the shared phantom folders, then the cases of the example datasets that were
    downloaded before. Nothing is downloaded: :func:`pyRadPlan.datasets.download_case` does that.

    Parameters
    ----------
    name : str
        Phantom name, case-insensitive, with or without its file ending
        (``"TG119"``, ``"tg119.mat"``). A case of an example dataset is named by both
        (``"CORT/PROSTATE"``).

    Returns
    -------
    Traversable
        Path-like object of the phantom file, accepted by :func:`load_patient` and
        :func:`load_data`.

    Raises
    ------
    FileNotFoundError
        If no phantom has that name or it was not downloaded yet.
    """
    found = find_phantom(name)
    if not isinstance(found, DownloadableCase):
        return found
    if found.cached() is None:
        raise FileNotFoundError(
            f"{found.name!r} was not downloaded yet. Download it with "
            f"pyRadPlan.datasets.download_case({found.name!r})."
        )
    return found.download()  # only checks the file


def load_tg119() -> tuple[CT, StructureSet]:
    """
    Load the included TG119 phantom.

    Returns
    -------
    tuple[CT, StructureSet]
        The CT and StructureSet objects.
    """
    return load_patient(phantom_path("TG119"))


def load_patient(
    filename: os.PathLike,
    extra_plan_data: Optional[dict] = None,
    extra_data: Optional[dict] = None,
) -> tuple[CT, StructureSet]:
    """
    Load a patient (CT and StructureSet) from a file or DICOM folder.

    The format is chosen automatically from the path.

    Parameters
    ----------
    filename : os.PathLike
        Path to the file or DICOM directory.
    extra_plan_data : Optional[dict]
        If provided, updated with additional validated pyRadPlan structures found
        in the file (e.g. ``pln``, ``stf``, ``dij``, ``result``). Only populated
        for matRad ``.mat`` files.
    extra_data : Optional[dict]
        If provided, updated with the raw leftover data found in the file. Only
        populated for matRad ``.mat`` files.

    Returns
    -------
    tuple[CT, StructureSet]
        The CT and StructureSet objects.
    """
    path = os.path.normpath(os.fspath(filename))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Patient file not found: {path}")

    fmt = detect_format(path)
    importer = get_importer(fmt)(path)

    with importer.progress("Importing patient", total=2) as step:
        ct = importer.load_ct()
        if ct is None:
            raise ValueError("ct is missing from the patient file.")
        step.advance()

        cst = importer.load_cst(ct)
        if cst is None:
            warnings.warn("cst/StructureSet is missing from the patient file.")
        step.advance()

    if (isinstance(extra_plan_data, dict) or isinstance(extra_data, dict)) and fmt == "mat":
        mdict = dict(importer.mdict)
        patient_dict = validate_matrad_patient(mdict, remove_matrad_structures=True)
        patient_dict.pop("ct", None)
        patient_dict.pop("cst", None)
        if isinstance(extra_plan_data, dict):
            extra_plan_data.update(patient_dict)
        if isinstance(extra_data, dict):
            extra_data.update(mdict)

    return ct, cst


def load_data(path: os.PathLike) -> dict:
    """
    Load everything available from a file or DICOM folder.

    Parameters
    ----------
    path : os.PathLike
        Path to the file or DICOM directory.

    Returns
    -------
    dict
        A dictionary containing the loaded objects. May contain ``"ct"``,
        ``"cst"``, ``"dose"`` and any further structures the backend recognizes.
    """
    p = os.path.normpath(os.fspath(path))
    if not os.path.exists(p):
        raise FileNotFoundError(f"File not found: {p}")

    fmt = detect_format(p)
    importer = get_importer(fmt)(p)
    return importer.load_data()


def _collect_objects(  # noqa: PLR0913 - mirrors save_data's convenience arguments
    data, ct, cst, dose, result, extra
) -> dict:
    """Gather the named objects to save into a single dict, leaving out ``None`` values."""
    objects: dict = {}
    if data is not None:
        if isinstance(data, ExportBundle):
            data = data.to_dict()
        elif not isinstance(data, dict):
            raise TypeError("'data' must be a dict of named objects or an ExportBundle.")
        objects.update({k: v for k, v in data.items() if v is not None})
    for key, value in (("ct", ct), ("cst", cst), ("dose", dose), ("result", result)):
        if value is not None:
            objects[key] = value
    objects.update({k: v for k, v in extra.items() if v is not None})
    if not objects:
        raise ValueError(
            "Nothing to save: provide ct, cst, dose, result, extra objects or a data dict."
        )
    return objects


def _split_supported(objects: dict, fmt: str, grid: str = "dose") -> dict:
    """Keep the objects the exporter of ``fmt`` stores and warn once about the others.

    A format that stores a dose but no result writes the physical dose of the result, on the
    grid it is stored on (``grid="dose"``) or on the CT grid (``"ct"``).
    """
    supports = get_exporter(fmt).supports
    if ANY_OBJECT in supports:
        return objects
    result = objects.get("result")
    if result is not None and "result" not in supports and "dose" in supports:
        result = validate_result(result)
        if objects.get("dose") is None and "physical_dose" in result:
            objects = {k: v for k, v in objects.items() if k != "result"}
            objects["dose"] = BaseExporter.resolve_dose(None, result, grid)
    kept = {k: v for k, v in objects.items() if k in supports}
    dropped = [k for k in objects if k not in supports]
    if dropped:
        warnings.warn(
            f"The {fmt} format cannot store {', '.join(dropped)}; they were not saved.",
            UserWarning,
            stacklevel=3,
        )
    if not kept:
        raise ValueError(
            f"Nothing to export: the {fmt} format stores {', '.join(sorted(supports))}."
        )
    return kept


def _resolve_format(file_name, fmt) -> str:
    """Resolve the export format key from an explicit value or the file extension."""
    if fmt is not None:
        return _normalize_format(fmt)
    if file_name is not None:
        path = os.fspath(file_name)
        if os.path.splitext(path)[1]:
            resolved = format_for_path(path)
            if resolved is None:
                raise ValueError(f"Unsupported file extension: {path!r}")
            return resolved
    return DEFAULT_SAVE_FORMAT


def save_data(  # noqa: PLR0913 - convenience keyword arguments are intentional
    data: Optional[Union[dict, ExportBundle]] = None,
    *,
    file_name: Optional[Union[str, os.PathLike]] = None,
    format: Optional[str] = None,  # noqa: A002 - intentional public API name
    ct: Optional[CT] = None,
    cst: Optional[StructureSet] = None,
    dose: Optional[sitk.Image] = None,
    result: Optional[PlanResult] = None,
    exporter_options: Optional[dict] = None,
    **extra,
) -> Union[str, list[str]]:
    """
    Save pyRadPlan objects to disk.

    The export format is resolved in this order: explicit ``format`` argument,
    then the extension of ``file_name``, then :data:`DEFAULT_SAVE_FORMAT`.

    Parameters
    ----------
    data : dict or ExportBundle, optional
        A dictionary of named objects to save (e.g. ``{"ct": ct, "cst": cst}``) or an
        :class:`ExportBundle`. Entries that are ``None`` are ignored.
    file_name : str or os.PathLike, optional
        Target file name. If it has no extension, the format's default extension
        is appended. For DICOM, this is treated as the output directory and is
        required. If omitted, each object is written to ``<name>.<ext>`` (e.g. ``ct.mat``).
    format : str, optional
        Explicit format (e.g. ``"mat"``, ``"dcm"``).
    ct, cst : optional
        Convenience keyword arguments for the most common objects.
    dose : sitk.Image, optional
        A dose distribution to save.
    result : PlanResult, optional
        A plan result to save. Formats that store only a single dose image fall
        back to its physical dose; DICOM writes its dose quantities as RTDOSE files.
    exporter_options : dict, optional
        Keyword arguments forwarded to the exporter's constructor, e.g.
        ``{"structure_format": "seg", "anonymize": True}`` for DICOM. ``{"grid": "ct"}`` writes
        the doses of a ``result`` on the CT grid instead of the grid they are stored on (the
        dose grid of a plan result) in DICOM, NIfTI, NRRD, MetaImage and NumPy files. DICOM refuses to
        replace DICOM files of the directory (all of them for an export of the CT or the
        structures, only those of the same names for plan and doses) unless
        ``{"overwrite": True}`` is given. The ``"topas"`` and ``"fred"`` formats write
        Monte Carlo simulation inputs of ``ct``, ``pln``, ``stf`` and spot weights into a
        directory (e.g. ``{"num_histories": 1e6}``).
    **extra
        Further named objects passed through to the exporter. The DICOM exporter
        consumes ``pln`` (selects the Dose Summation Type from its ``dose_convention``),
        ``stf`` and ``weights`` (RT (Ion) Plan; the weights default to ``result.fluence``)
        and ``results``, a mapping of names to further results whose doses are written as
        ``RTDOSE_<name>_<quantity>.dcm`` into the same directory.

    Returns
    -------
    str or list[str]
        The path(s) written.

    Warns
    -----
    UserWarning
        Once per call, listing the objects the format cannot store (see
        :attr:`BaseExporter.supports`); only the others are saved. If none is left,
        a :class:`ValueError` is raised.
    """
    objects = _collect_objects(data, ct, cst, dose, result, extra)
    fmt = _resolve_format(file_name, format)
    options = dict(exporter_options or {})
    objects = _split_supported(objects, fmt, options.get("grid", "dose"))

    ext = default_extension(fmt)
    exporter_cls = get_exporter(fmt)

    # DICOM is directory-based and always writes the full multi-file set together.
    if not is_container_format(fmt):
        if file_name is None and fmt in ("dcm", "topas", "fred"):
            label = "DICOM" if fmt == "dcm" else fmt.upper()
            raise ValueError(f"{label} export needs 'file_name' to name the output directory.")
        target = os.fspath(file_name) if file_name is not None else os.getcwd()
        exporter_cls(target, **options).save(**objects)
        return target

    # Container formats (e.g. .mat): one combined file when a name is given,
    # otherwise one file per object named after its key.
    if file_name is not None:
        target = os.fspath(file_name)
        if not os.path.splitext(target)[1]:
            target += ext
        exporter_cls(target, **options).save(**objects)
        return target

    written = []
    for key, value in objects.items():
        target = f"{key}{ext}"
        exporter_cls(target, **options).save(**{key: value})
        written.append(target)
    return written
