"""Discovery of Voxelplan patients, image series and plans in a folder."""

import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

_BACKUP_PLN = re.compile(r"\.\d{4}[A-Za-z]{3}\d{2}_\d{6}\.pln$", re.IGNORECASE)
_NUM = r"(?P<base>.+?)(?P<num>\d{3})"

_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(pattern, re.IGNORECASE), role)
    for pattern, role in (
        (rf"^{_NUM}_(?P<kind>bc_dc|wc_dc|dc|ct|im)\.h5$", "cube_h5"),
        (rf"^{_NUM}_(?P<field>\d+)\.(?P<kind>stf|bwf|dij\.info|dij)$", "field"),
        (rf"^{_NUM}(?P<field>\d{{2}})\.mlc_th$", "mlc_th"),
        (rf"^{_NUM}\.hed\.xml$", "xml"),
        (rf"^{_NUM}\.ctx(?:\.gz)?$", "ctx"),
        (rf"^{_NUM}\.(?P<kind>hed|vdx|cst|voi|pln|ct|dif|dvh|dos)$", "plain"),
        (r"^(?P<base>.+)(?P<num>\d{3})_(?P<name>[^.]+)\.(?P<kind>hed|dvh|dos)$", "extra"),
        (r"^(?P<base>.+)\.(?P<kind>voi|voibits)$", "patient"),
    )
]

_H5_KEYS = {"ct": "ct_h5", "dc": "dc_h5", "bc_dc": "bc_dc_h5", "wc_dc": "wc_dc_h5", "im": "im_h5"}
_PLAN_PLAIN = ("pln", "cst", "voi", "ct", "dif", "dvh", "hed", "dos")
_FIELD_KEYS = {"stf": "stf", "bwf": "bwf", "dij": "dij", "dij.info": "dij_info"}


def classify_file(filename: str) -> Optional[dict]:
    """Classify a file name of a Voxelplan folder.

    The ending is matched case-insensitively (files from VMS are upper case); ``kind`` is
    lower case, ``base`` keeps the case of the name.

    Returns
    -------
    dict or None
        ``base`` (patient), ``num`` (3-digit series/plan number or ``None``), ``role`` and
        further ``kind``/``field``/``name`` entries; ``None`` for files to ignore (backups,
        other formats).
    """
    lowered = filename.lower()
    if lowered.endswith(".bak") or _BACKUP_PLN.search(filename):
        return None
    for pattern, role in _PATTERNS:
        match = pattern.match(filename)
        if match:
            info = {"role": role, "num": None, **match.groupdict()}
            info["kind"] = (info.get("kind") or role).lower()
            return info
    return None


def _hed_modality(path: str) -> Optional[str]:
    try:
        with open(path, encoding="latin-1") as f:
            for line in f:
                parts = line.split(None, 1)
                if not parts:
                    continue
                key = parts[0].lower()
                if key == "slice_no":
                    break
                if key == "modality" and len(parts) > 1:
                    return parts[1].strip().lower()
    except OSError:
        return None
    return None


def dose_header(path) -> Optional[str]:
    """Path of the header (``X.hed``) of a ``X.dos`` in the same folder, ``None`` if absent.

    The header is looked up case-insensitively in the folder listing.
    """
    folder, name = os.path.split(os.fspath(path))
    stem, extension = os.path.splitext(name)
    if extension.lower() != ".dos":
        return None
    wanted = f"{stem}.hed"
    try:
        listing = sorted(os.listdir(folder or "."))
    except OSError:
        return None
    candidates = [entry for entry in listing if entry.lower() == wanted.lower()]
    candidates.sort(key=lambda entry: entry != wanted)
    for entry in candidates:
        header = os.path.join(folder, entry)
        if os.path.isfile(header):
            return header
    return None


def _empty_plan() -> dict:
    return {"stf": {}, "bwf": {}, "dij": {}, "dij_info": {}, "mlc_th": {}, "extra": {}}


def _new_patient(base: str) -> dict:
    return {"patient": base, "series": {}, "voi": None, "voibits": None, "plans": {}}


def _series_numbers(entries: list[tuple[str, dict]], folder: str) -> set[str]:
    """Numbers with a ``.ctx``, or a CT header and no plan file (``.pln``, ``.stf``, ``.bwf``).

    A plan may have a header claiming ``modality ct`` without image data (e.g. for a dose).
    """
    with_ctx, ct_header, planned = set(), set(), set()
    for name, info in entries:
        if info["num"] is None:
            continue
        if info["role"] == "ctx":
            with_ctx.add(info["num"])
        elif info["role"] == "field" or (info["role"] == "plain" and info["kind"] == "pln"):
            planned.add(info["num"])
        elif (
            info["role"] == "plain"
            and info["kind"] == "hed"
            and _hed_modality(os.path.join(folder, name)) == "ct"
        ):
            ct_header.add(info["num"])
    return with_ctx | (ct_header - planned)


def _attach_series(series: dict, info: dict, path: str) -> None:
    if info["role"] == "extra":
        series.setdefault("extra", {})[f"{info['name']}.{info['kind']}"] = path
        return
    key = {"xml": "xml", "ctx": "ctx"}.get(info["role"], info["kind"])
    series[key] = path


def _attach_plan(plan: dict, info: dict, path: str) -> None:
    role = info["role"]
    if role == "cube_h5":
        plan[_H5_KEYS[info["kind"]]] = path
    elif role in ("field", "mlc_th"):
        key = _FIELD_KEYS[info["kind"]] if role == "field" else "mlc_th"
        plan[key][int(info["field"])] = path
    elif role == "extra":
        plan["extra"][f"{info['name']}.{info['kind']}"] = path
    elif role == "plain" and info["kind"] in _PLAN_PLAIN:
        plan[info["kind"]] = path


def scan_folder(folder) -> dict[str, dict]:
    """Scan a folder (not its subfolders) for Voxelplan patients.

    A patient base name is followed by a 3-digit number. Numbers that have an image header
    of modality ``ct`` or a ``.ctx`` are CT series; all other numbers are plans, found from
    any of their files. Plan files of a number that is also a series (e.g. a ``.cst`` next
    to the series) belong to the series.

    Returns
    -------
    dict
        Patient base name to ``{"patient", "series", "voi", "voibits", "plans"}``. ``series``
        maps the series number to its files (``hed``, ``xml``, ``ctx``, ``vdx``, ``cst``,
        ``voi``) and ``plans`` maps the plan number to its files (``pln``, ``cst``, ``voi``,
        ``ct``, ``dif``, ``ct_h5``, ``dc_h5``, ``bc_dc_h5``, ``wc_dc_h5``, ``im_h5``, ``dvh``,
        ``hed``, ``dos`` and the per-field dicts ``stf``, ``bwf``, ``dij``, ``dij_info``, ``mlc_th``).
    """
    folder = os.fspath(folder)
    by_base: dict[str, list[tuple[str, dict]]] = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        info = classify_file(name)
        if info is not None:
            by_base.setdefault(info["base"], []).append((name, info))

    patients: dict[str, dict] = {}
    for base, entries in by_base.items():
        series_numbers = _series_numbers(entries, folder)
        patient = _new_patient(base)
        for name, info in entries:
            path = os.path.join(folder, name)
            num = info["num"]
            if num is None:
                patient[info["kind"]] = path
            elif num in series_numbers:
                _attach_series(patient["series"].setdefault(num, {"number": num}), info, path)
            elif info["role"] == "plain" and info["kind"] == "vdx":
                logger.info("Ignoring %s: contours of a series without image data.", name)
            else:
                _attach_plan(patient["plans"].setdefault(num, _empty_plan()), info, path)
        patients[base] = patient
    return patients


def list_patients(folder) -> list[dict]:
    """List the patients of a folder, sorted by name (see :func:`scan_folder`)."""
    return [p for _, p in sorted(scan_folder(folder).items())]
