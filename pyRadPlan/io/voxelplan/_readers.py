"""Low-level readers for the DKFZ Voxelplan / KonRad file formats.

The readers return plain dictionaries and numpy arrays; no pyRadPlan model is built here.
Cube arrays are returned in the order stored on disk, see :mod:`._geometry` for the
conversion to world-referenced images.
"""

import gzip
import math
import os
import re
import warnings
import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np

_HED_INT_KEYS = (
    "num_bytes",
    "slice_dimension",
    "slice_number",
    "xoffset",
    "dimx",
    "yoffset",
    "dimy",
    "zoffset",
    "dimz",
)
_HED_FLOAT_KEYS = ("pixel_size", "slice_distance")
_HED_PAIR = re.compile(r"\b(xoffset|dimx|yoffset|dimy|zoffset|dimz)\s+(-?\d+)")


def _open_binary(path):
    path = os.fspath(path)
    return gzip.open(path, "rb") if path.lower().endswith(".gz") else open(path, "rb")


def read_hed(path) -> dict:
    """Read a ``.hed`` image header.

    Parameters
    ----------
    path : str or os.PathLike
        The header file.

    Returns
    -------
    dict
        The ``key value`` lines (numeric keys converted) and ``z_table``, an array with the
        columns slice number, position, thickness and gantry tilt (empty if there is none).
    """
    with open(path, encoding="latin-1") as f:
        lines = f.read().splitlines()

    hed: dict = {}
    z_rows: list[list[float]] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if in_table:
            try:
                row = [float(v) for v in stripped.split()]
            except ValueError:
                in_table = False
            else:
                if len(row) >= 4:
                    z_rows.append(row[:4])
                continue
        key, _, value = stripped.partition(" ")
        if key == "slice_no":
            in_table = True
            continue
        if key in ("xoffset", "dimx", "yoffset", "dimy", "zoffset", "dimz"):
            continue
        hed[key] = value.strip()

    for key, value in _HED_PAIR.findall("\n".join(lines)):
        hed[key] = int(value)
    for key in _HED_INT_KEYS:
        if key in hed and not isinstance(hed[key], int):
            hed[key] = int(float(hed[key]))
    for key in _HED_FLOAT_KEYS:
        if key in hed:
            hed[key] = float(hed[key])

    hed.setdefault("dimx", hed.get("slice_dimension"))
    hed.setdefault("dimy", hed.get("slice_dimension"))
    hed.setdefault("dimz", hed.get("slice_number"))
    hed["z_table"] = np.asarray(z_rows, dtype=float).reshape(-1, 4)
    return hed


def hed_dtype(hed: dict) -> np.dtype:
    """Numpy dtype of the binary data described by a ``.hed`` header."""
    endian = "<" if str(hed.get("byte_order", "linux")).strip().lower() == "linux" else ">"
    kind = "f" if str(hed.get("data_type", "integer")).strip().lower() == "float" else "i"
    return np.dtype(f"{endian}{kind}{int(hed.get('num_bytes', 2))}")


def _text(element: Optional[ET.Element]) -> Optional[str]:
    if element is None or element.text is None:
        return None
    return element.text.strip() or None


def _floats(element: Optional[ET.Element]) -> Optional[np.ndarray]:
    text = _text(element)
    return None if text is None else np.array([float(v) for v in text.split()])


def read_hed_xml(path) -> dict:
    """Read the optional ``.hed.xml`` (DKFZ_ImageSeries) of an image series.

    Returns
    -------
    dict
        Patient and series attributes (``patient_id``, ``last_name``, ``patient_position``,
        ``frame_of_reference_uid``, ...), the geometry (``dim_x``, ``dim_y``, ``pixelsize_x``,
        ``pixelsize_y``, ``orientation_x``, ``orientation_y``, ``slice_thickness``) and
        ``positions``, the DICOM image position (LPS) of each slice as an ``(n, 3)`` array.
    """
    root = ET.parse(path).getroot()

    def find(tag):
        return root.find(f".//{tag}")

    out: dict = {}
    for key, tag in (
        ("patient_id", "Patient/ID"),
        ("last_name", "Patient/Last_Name"),
        ("first_name", "Patient/First_Name"),
        ("birth_date", "Patient/Birth_Date"),
        ("sex", "Patient/Sex"),
        ("study_id", "Study/ID"),
        ("dicom_id", "Series_Common_Attributes/DICOM_ID"),
        ("frame_of_reference_uid", "Series_Common_Attributes/Frame_Of_Reference_UID"),
        ("patient_position", "Series_Common_Attributes/Patient_Position"),
        ("byte_order", "Data_Format/Byte_Order"),
    ):
        out[key] = _text(find(tag))
    for key, tag in (
        ("dim_x", "Geometry/DimX"),
        ("dim_y", "Geometry/DimY"),
        ("number_of_images", "Geometry/Number_Of_Images"),
    ):
        text = _text(find(tag))
        out[key] = None if text is None else int(text)
    for key, tag in (
        ("pixelsize_x", "Geometry/Pixelsize_X"),
        ("pixelsize_y", "Geometry/Pixelsize_Y"),
        ("slice_thickness", "Geometry/Common_Attributes/Slice_Thickness"),
    ):
        text = _text(find(tag))
        out[key] = None if text is None else float(text)
    out["orientation_x"] = _floats(find("Geometry/Common_Attributes/OrientationX"))
    out["orientation_y"] = _floats(find("Geometry/Common_Attributes/OrientationY"))

    entries = []
    for item in root.findall(".//Geometry/Individual_Attributes/Individual_Attributes_Index"):
        position = _floats(item.find("Position"))
        if position is not None:
            entries.append((int(item.get("no", len(entries) + 1)), position))
    entries.sort(key=lambda e: e[0])
    out["positions"] = np.array([p for _, p in entries], dtype=float).reshape(-1, 3)
    return out


def read_raw_cube(path, hed: dict) -> np.ndarray:
    """Read a raw ``.ctx`` / ``.dos`` cube (optionally gzipped) described by its header.

    Returns
    -------
    np.ndarray
        Array of shape ``(dimz, dimy, dimx)``, i.e. SimpleITK array order.
    """
    shape = (int(hed["dimz"]), int(hed["dimy"]), int(hed["dimx"]))
    dtype = hed_dtype(hed)
    if min(shape) <= 0:
        raise ValueError(f"{os.fspath(path)}: invalid cube shape {shape}.")
    expected = math.prod(shape) * dtype.itemsize
    with _open_binary(path) as f:
        # Bound gzip expansion by the declared cube, including one byte to detect excess data.
        buffer = f.read(expected + 1)
    if len(buffer) != expected:
        raise ValueError(
            f"{os.fspath(path)}: found {len(buffer)} bytes, expected {expected} for the "
            f"{shape[::-1]} cube of the header."
        )
    return np.frombuffer(buffer, dtype=dtype).reshape(shape)


def read_cube_h5(path) -> tuple[np.ndarray, dict]:
    """Read a plan cube (``_ct.h5``, ``_dc.h5``, ...) and its root attributes.

    Returns
    -------
    tuple[np.ndarray, dict]
        The ``cube`` dataset, shape ``(nZ, nY, nX)`` in the cube frame, and the attributes
        as floats.
    """
    import h5py  # noqa: PLC0415 - h5py is an optional import cost

    with h5py.File(path, "r") as f:
        cube = np.asarray(f["cube"])
        attrs = {key: float(np.asarray(value).ravel()[0]) for key, value in f.attrs.items()}
    return cube, attrs


def read_cube_attrs(path) -> dict:
    """Read only the root attributes of a plan cube file."""
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as f:
        return {key: float(np.asarray(value).ravel()[0]) for key, value in f.attrs.items()}


def read_dif(path) -> dict:
    """Read a ``.dif`` file of ``Key value`` lines into a dict of floats (ints if integral)."""
    out: dict = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    value = float(parts[1])
                except ValueError:
                    continue
                out[parts[0]] = int(value) if value.is_integer() else value
    return out


def read_ct_raw(path, dif: dict) -> np.ndarray:
    """Read a plan CT ``.ct`` (raw little-endian int16) of the layout given by its ``.dif``."""
    shape = (
        int(dif["Dimension-CT-Z"]),
        int(dif["Dimension-CT-Y"]),
        int(dif["Dimension-CT-X"]),
    )
    cube = np.fromfile(path, dtype="<i2")
    if cube.size != int(np.prod(shape)):
        raise ValueError(f"{os.fspath(path)}: {cube.size} values, expected {shape}.")
    return cube.reshape(shape)


def read_im_h5(path) -> dict:
    """Read an intensity-map file (``_im.h5``): attributes and one array per beam."""
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as f:
        attrs = {key: float(np.asarray(value).ravel()[0]) for key, value in f.attrs.items()}
        beams = sorted((k for k in f.keys() if k.startswith("Beam")), key=lambda k: int(k[4:]))
        maps = [np.asarray(f[k]["intmap"]) for k in beams]
    return {"attrs": attrs, "beams": maps}


def read_voi(path, shape: Optional[tuple] = None) -> np.ndarray:
    """Read a ``.voi`` labelmap: one byte per voxel, the 0-based organ index (127 = none).

    Parameters
    ----------
    shape : tuple, optional
        Reshape to this shape; the flat array is returned by default.
    """
    data = np.fromfile(path, dtype=np.uint8)
    return data if shape is None else data.reshape(shape)


def read_voibits(path) -> dict:
    """Read a ``.voibits`` bitmask file.

    Returns
    -------
    dict
        ``num_vois``, ``dimx``, ``dimy``, ``dimz`` and ``masks``, a boolean array of shape
        ``(num_vois, dimz, dimy, dimx)``.
    """
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(16), dtype="<i4")
        body = np.frombuffer(f.read(), dtype=np.uint8)
    n, dimx, dimy, dimz = (int(v) for v in header)
    nvox, nbytes = dimx * dimy * dimz, (n + 7) // 8
    if body.size != nvox * nbytes:
        raise ValueError(f"{os.fspath(path)}: {body.size} data bytes, expected {nvox * nbytes}.")
    bits = np.unpackbits(body.reshape(nvox, nbytes), axis=1)[:, :n]
    masks = np.ascontiguousarray(bits.T.reshape(n, dimz, dimy, dimx).astype(bool))
    return {"num_vois": n, "dimx": dimx, "dimy": dimy, "dimz": dimz, "masks": masks}


def _cst_val(element: ET.Element, tag: str, default=None):
    child = element.find(tag)
    return default if child is None else child.get("val", default)


def _cst_float(element: ET.Element, tag: str, default: float = 0.0) -> float:
    try:
        return float(_cst_val(element, tag, default))
    except (TypeError, ValueError):
        return default


def _cst_true(element: ET.Element, tag: str) -> bool:
    return str(_cst_val(element, tag, "FALSE")).strip().upper() == "TRUE"


def _cst_organ(organ: ET.Element, position: int) -> dict:
    oid = organ.get("ConstraintOID", "")
    suffix = oid.rsplit("_", 1)[-1]
    index = int(suffix) if suffix.isdigit() else position
    color = organ.find("OrganColor")
    dvps = [
        {"dose": float(d.get("dose", 0.0)), "volume": float(d.get("volume", 0.0))}
        for d in organ.findall("NumberOfDVPs/DVP")
    ]
    return {
        "number": int(organ.get("val", position + 1)),
        "oid": oid,
        "index": index,
        "name": _cst_val(organ, "OrganName", oid),
        "organ_type": _cst_val(organ, "OrganType", ""),
        "is_body": _cst_true(organ, "OrganIsBody"),
        "color": None
        if color is None
        else tuple(float(color.get(c, 0)) for c in ("red", "green", "blue")),
        "organ_class": str(_cst_val(organ, "OrganClass", "IGNORED")).upper(),
        "unit": _cst_val(organ, "ConstraintUnit", "Gy"),
        "max_dose": _cst_float(organ, "MaxDose"),
        "max_penalty": _cst_float(organ, "MaxPenalty"),
        "min_dose": _cst_float(organ, "MinDose"),
        "min_penalty": _cst_float(organ, "MinPenalty"),
        "priority_used": _cst_true(organ, "PriorityUsed"),
        "priority": int(_cst_float(organ, "Priority", 0)),
        "dvp_used": _cst_true(organ, "DVPUsed"),
        "dvps": dvps,
    }


def read_cst(path) -> dict:
    """Read a ``.cst`` constraint file (XML).

    Returns
    -------
    dict
        ``plan_id``, ``patient_id``, ``plan_file``, ``created_by`` and ``organs``, a list
        of dicts with the organ ``index`` (suffix of the ConstraintOID), ``name``,
        ``color``, ``organ_class``, dose/penalty constraints, the ``priority`` of the file,
        the ``overlap_priority`` (pyRadPlan convention, lower wins) and the dose-volume
        points ``dvps``.
    """
    root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    cst = root.find("CST")
    if cst is None:
        raise ValueError(f"{os.fspath(path)} is not a Voxelplan constraint file.")
    organs = [_cst_organ(o, i) for i, o in enumerate(cst.findall("NumberOfOrgans/OrganNumber"))]
    _scale_cst_colors(organs)
    created_by = str(_cst_val(cst, "CreatedBy", "") or "").strip()
    if not created_by:
        warnings.warn(
            f"{os.fspath(path)} has no CreatedBy; assuming the overlap priorities of KonRad "
            "(the lower Priority wins).",
            stacklevel=2,
        )
    _set_overlap_priorities(organs, created_by)
    return {
        "plan_id": cst.get("ConstraintSetOID"),
        "patient_id": _cst_val(cst, "PatientID"),
        "plan_file": _cst_val(cst, "PlanFile"),
        "created_by": created_by,
        "organs": organs,
    }


def priority_higher_wins(created_by: str) -> bool:
    """Whether a higher ``Priority`` wins overlapping voxels in a cst of this creator.

    Files written by KonRad and older Voxelplan versions rank the organs (0 wins; the body
    comes last). Files of DynaPlan, which came later, count the other way: their labelmaps
    give overlapping voxels to the organ with the higher number. Any other creator, also a
    missing one, is taken as KonRad.
    """
    return "dynaplan" in created_by.lower()


def _set_overlap_priorities(organs: list[dict], created_by: str) -> None:
    top = max((o["priority"] for o in organs), default=0)
    higher_wins = priority_higher_wins(created_by)
    for organ in organs:
        organ["overlap_priority"] = top - organ["priority"] if higher_wins else organ["priority"]


def _scale_cst_colors(organs: list[dict]) -> None:
    """Convert the organ colors to 0-255 integers.

    Some files store them as fractions (``red="0.100008" green="1"``); the scale is decided
    per file, since a single organ like ``1 1 0`` fits both.
    """
    values = [v for o in organs if o["color"] is not None for v in o["color"]]
    fractional = any(v != int(v) for v in values) and all(0.0 <= v <= 1.0 for v in values)
    scale = 255.0 if fractional else 1.0
    for organ in organs:
        if organ["color"] is not None:
            organ["color"] = tuple(int(min(max(round(v * scale), 0), 255)) for v in organ["color"])


def _vdx_new_voi(name: str) -> dict:
    return {"name": name, "key": None, "type": None, "slices": []}


def read_vdx(path) -> dict:
    """Read a ``.vdx`` contour file (text, version 2.0).

    Returns
    -------
    dict
        ``version``, ``identity_frame`` (whether the reference frame is the identity) and
        ``vois``: dicts with ``name``, ``key``, ``type`` and ``slices``; each slice has ``z``,
        ``thickness`` and ``contours``, a list of ``{"internal": bool, "points": (n, 3)}`` in
        image coordinates (mm).
    """
    out: dict = {"version": None, "identity_frame": True, "vois": []}
    voi = slice_ = contour = None
    frame: dict[str, np.ndarray] = {}
    remaining = 0
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.strip()
            if remaining > 0 and contour is not None:
                values = line.split()
                contour["points"].append([float(values[0]), float(values[1]), float(values[2])])
                remaining -= 1
                if remaining == 0:
                    contour["points"] = np.asarray(contour["points"], dtype=float)
                continue
            key, _, value = line.partition(" ")
            value = value.strip()
            if key == "vdx_file_version":
                out["version"] = value
            elif key == "voi":
                voi = _vdx_new_voi(value)
                out["vois"].append(voi)
                slice_ = contour = None
            elif voi is None:
                continue
            elif key == "key":
                voi["key"] = value
            elif key == "type":
                voi["type"] = int(value)
            elif key in ("origin", "point_on_x_axis", "point_on_y_axis", "point_on_z_axis"):
                frame[key] = np.array([float(v) for v in value.split()])
            elif key == "slice":
                slice_ = {"z": None, "thickness": None, "contours": []}
                voi["slices"].append(slice_)
            elif slice_ is None:
                continue
            elif key == "slice_in_frame":
                slice_["z"] = float(value)
            elif key == "thickness":
                slice_["thickness"] = float(value.split()[0])
            elif key == "contour":
                contour = {"internal": False, "points": []}
                slice_["contours"].append(contour)
            elif contour is not None and key == "internal":
                contour["internal"] = value.lower() == "true"
            elif contour is not None and key == "number_of_points":
                remaining = int(value)
                if remaining == 0:
                    contour["points"] = np.zeros((0, 3))
    expected = {
        "origin": (0, 0, 0),
        "point_on_x_axis": (1, 0, 0),
        "point_on_y_axis": (0, 1, 0),
        "point_on_z_axis": (0, 0, 1),
    }
    out["identity_frame"] = all(np.allclose(frame.get(k, v), v) for k, v in expected.items())
    return out


_PLN_VALUE_COLUMN = 36
_PLN_DC09 = re.compile(r"x:\s*(\S+)\s+y:\s*(\S+)\s+z:\s*(\S+)")


def _pln_split(line: str) -> tuple[str, str]:
    if len(line) > _PLN_VALUE_COLUMN and line[_PLN_VALUE_COLUMN - 1] == " ":
        return line[:_PLN_VALUE_COLUMN].strip(), line[_PLN_VALUE_COLUMN:].strip()
    parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
    return parts[0], parts[1].strip() if len(parts) > 1 else ""


def read_pln(path) -> dict:
    """Read a ``.pln`` plan file (RTP File Version 6.0).

    Returns
    -------
    dict
        The header lines (``Key`` -> string value), ``fields``, a list of dicts with the
        lines of each field block, ``dc09_reference_point`` if present (image coordinates)
        and ``crc``. All values are kept as stripped strings. The sub groups of a field
        (e.g. the seven beams of a ``ST7`` star field, each with its own gantry angle) are
        listed as ``sub_groups`` of the field: the lines after each ``Sub Group Number:``.
    """
    header: dict = {"fields": []}
    current = header
    field: Optional[dict] = None
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("CRC="):
                header["crc"] = line[4:].strip()
                continue
            if line.startswith("DC09 Information"):
                match = _PLN_DC09.search(line)
                if match:
                    header["dc09_reference_point"] = tuple(float(v) for v in match.groups())
                continue
            key, value = _pln_split(line)
            if key == "Field Name":
                field = current = {}
                header["fields"].append(current)
            elif key == "Sub Group Number:" and field is not None:
                current = {}
                field.setdefault("sub_groups", []).append(current)
            if key:
                current[key] = value
    return header


def read_stf(path) -> dict:
    """Read a steering ``.stf`` file of one field.

    Returns
    -------
    dict
        ``machine``, ``gantry_angle``, ``table_angle``, ``colli_angle``, ``delta_x``,
        ``delta_y`` and one array per column: ``index``, ``energy``, ``c2``, ``c3``, ``c4``,
        ``flag``, ``c6``, ``x`` and ``y`` (isocenter-plane position in the IEC gantry system,
        mm). The columns ``c2`` to ``c6`` are of unknown meaning and kept raw.
    """
    header: dict = {}
    rows: list[list[str]] = []
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                _stf_header_line(line[1:].strip(), header)
            else:
                rows.append(line.split())
    columns = ("index", "energy", "c2", "c3", "c4", "flag", "c6", "x", "y")
    for row in rows:
        if len(row) < len(columns):
            raise ValueError(f"{os.fspath(path)}: malformed row {' '.join(row)!r}.")
    out = dict(header)
    for i, name in enumerate(columns):
        values = [r[i] for r in rows]
        out[name] = np.array(values) if name == "flag" else np.array(values, dtype=float)
    out["index"] = out["index"].astype(int)
    return out


def _stf_header_line(text: str, header: dict) -> None:
    if text.startswith("Machinename:"):
        header["machine"] = text.split(":", 1)[1].strip()
    elif text.startswith("Gantry-Angle:"):
        header["gantry_angle"] = float(text.split(":", 1)[1])
    elif text.startswith("Table-Angle:"):
        header["table_angle"] = float(text.split(":", 1)[1])
    elif text.startswith("Colli-Angle:"):
        header["colli_angle"] = float(text.split(":", 1)[1])
    elif text.startswith("Delta X:"):
        match = re.match(r"Delta X:\s*(\S+)\s+Delta Y:\s*(\S+)", text)
        if match:
            header["delta_x"], header["delta_y"] = float(match.group(1)), float(match.group(2))


#: Data rows start with a number; some files have the column header without a leading "#".
_NUMERIC_ROW = re.compile(r"^[-+]?(\d|\.\d)")


def read_bwf(path) -> dict:
    """Read a ``.bwf`` beamlet-weight file of one field.

    Returns
    -------
    dict
        ``beam_number``, ``num_dbs`` and one array per column: ``index`` (the beamlet number),
        ``weight``, ``ssd``, ``np``, ``used``, ``cfree``, ``ray_index`` (index in the
        399 x 399 5 mm beam's-eye-view grid), ``x`` and ``y``.
    """
    header: dict = {}
    rows: list[list[float]] = []
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#Beam Number:"):
                header["beam_number"] = int(line.split(":", 1)[1])
            elif line.startswith("#Number of DBs:"):
                header["num_dbs"] = int(line.split(":", 1)[1])
            elif not line.startswith("#") and _NUMERIC_ROW.match(line):
                rows.append([float(v) for v in line.split()[:9]])
    data = np.asarray(rows, dtype=float).reshape(-1, 9)
    out = dict(header)
    for i, name in enumerate(
        ("index", "weight", "ssd", "np", "used", "cfree", "ray_index", "x", "y")
    ):
        out[name] = data[:, i]
    for name in ("index", "np", "used", "cfree", "ray_index"):
        out[name] = out[name].astype(int)
    return out


_DIJ_HEADER = np.dtype([("floats", "<f4", 8), ("shape", "<i4", 3), ("n", "<i4"), ("flag", "<f4")])
_DIJ_BLOCK = np.dtype(
    [("energy", "<f4"), ("x", "<f4"), ("y", "<f4"), ("m", "<i4"), ("scale", "<f4")]
)
_DIJ_ENTRY = np.dtype([("index", "<u4"), ("value", "<u2")])


def _dij_header(f, path) -> dict:
    raw = f.read(_DIJ_HEADER.itemsize)
    if len(raw) < _DIJ_HEADER.itemsize:
        raise ValueError(f"{path}: file too short for a .dij header.")
    head = np.frombuffer(raw, _DIJ_HEADER)[0]
    shape = tuple(int(v) for v in head["shape"])
    if min(shape) < 1 or head["n"] < 0:
        raise ValueError(
            f"{path}: invalid .dij header (shape {shape}, {int(head['n'])} beamlets)."
        )
    floats = head["floats"].astype(float)
    return {
        "header": floats,
        "angles": floats[:3],
        "bixel_width": (float(floats[3]), float(floats[4])),
        "shape": shape,
        "n_beamlets": int(head["n"]),
    }


def _walk_dij_blocks(f, path, n_beamlets: int, read_entries: bool):
    """Yield ``(block, indices, values)`` of each beamlet; entries are skipped if not read."""
    size = os.fstat(f.fileno()).st_size
    for k in range(n_beamlets):
        raw = f.read(_DIJ_BLOCK.itemsize)
        if len(raw) < _DIJ_BLOCK.itemsize:
            raise ValueError(f"{path}: truncated in the header of beamlet {k}.")
        block = np.frombuffer(raw, _DIJ_BLOCK)[0]
        count = int(block["m"])
        nbytes = count * _DIJ_ENTRY.itemsize
        if count < 0 or f.tell() + nbytes > size:
            raise ValueError(f"{path}: truncated in the entries of beamlet {k}.")
        if read_entries:
            yield block, np.fromfile(f, _DIJ_ENTRY, count)
        else:
            f.seek(nbytes, os.SEEK_CUR)
            yield block, None
    if f.tell() != size:
        raise ValueError(
            f"{path}: {size - f.tell()} unexpected bytes after the last of {n_beamlets} beamlets."
        )


def _dij_beamlets(blocks: list) -> dict:
    table = np.array([b.item() for b in blocks], dtype=_DIJ_BLOCK)
    return {
        "energy": table["energy"].astype(float),
        "x": table["x"].astype(float),
        "y": table["y"].astype(float),
        "scale": table["scale"],
        "counts": table["m"].astype(np.int64),
    }


def read_dij_header(path) -> dict:
    """Read the header and the beamlet block headers of a ``.dij`` without its entries.

    Returns
    -------
    dict
        ``header`` (the 8 raw floats), ``angles``, ``bixel_width`` ``(dx, dy)``, ``shape``
        ``(nx, ny, nz)``, ``n_beamlets``, and per beamlet ``energy``, ``x``, ``y``, ``scale``
        and ``counts`` (number of entries). The walk checks that the blocks end at the end
        of the file.

    Raises
    ------
    ValueError
        If the file is truncated or has trailing data.
    """
    path = os.fspath(path)
    with open(path, "rb") as f:
        out = _dij_header(f, path)
        blocks = [b for b, _ in _walk_dij_blocks(f, path, out["n_beamlets"], False)]
    return {**out, **_dij_beamlets(blocks)}


def read_dij_info(path) -> np.ndarray:
    """Read a ``.dij.info``: the entry counts as ``(n_slices, n_beamlets)`` int32 array."""
    raw = np.fromfile(path, "<i4")
    if raw.size < 1 or raw[0] < 1 or (raw.size - 1) % raw[0]:
        raise ValueError(f"{os.fspath(path)}: malformed .dij.info.")
    return raw[1:].reshape(-1, int(raw[0]))


def read_dij(path, info_path=None) -> dict:
    """Read a ``.dij`` dose influence matrix of one field.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.dij`` file.
    info_path : str or os.PathLike, optional
        The ``.dij.info``; if given, the entry counts of every beamlet in every slice are
        verified against the file.

    Returns
    -------
    dict
        As :func:`read_dij_header` and ``matrix``, a ``scipy.sparse.csc_matrix`` of float32
        values (``scale`` applied, Gy per unit beamlet weight) with ``nx * ny * nz`` rows
        (x fastest) and one column per beamlet in the order of the file.

    Raises
    ------
    ValueError
        If the file is truncated, has unsorted or out-of-range voxel indices or does not match
        the ``.dij.info``.
    """
    import scipy.sparse as sp  # noqa: PLC0415

    path = os.fspath(path)
    with open(path, "rb") as f:
        out = _dij_header(f, path)
        n = out["n_beamlets"]
        blocks, indices, values = [], [], []
        for block, entries in _walk_dij_blocks(f, path, n, True):
            blocks.append(block)
            indices.append(entries["index"])
            values.append(entries["value"].astype(np.float32) * block["scale"])
    beamlets = _dij_beamlets(blocks)
    n_voxels = int(np.prod(out["shape"], dtype=np.int64))
    index = np.concatenate(indices) if indices else np.empty(0, np.uint32)
    if index.size and int(index.max()) >= n_voxels:
        raise ValueError(f"{path}: voxel index outside the {out['shape']} grid.")
    indptr = np.concatenate([[0], np.cumsum(beamlets["counts"])])
    starts = np.zeros(index.size, dtype=bool)
    starts[indptr[:-1][beamlets["counts"] > 0]] = True
    if index.size > 1 and np.any((np.diff(index.astype(np.int64)) <= 0) & ~starts[1:]):
        raise ValueError(f"{path}: voxel indices are not strictly increasing within a beamlet.")
    data = np.concatenate(values) if values else np.empty(0, np.float32)
    matrix = sp.csc_matrix(
        (
            data,
            index.astype(np.int32),
            indptr.astype(np.int64 if index.size > 2**31 - 1 else np.int32),
        ),
        shape=(n_voxels, n),
    )
    if info_path is not None:
        _check_dij_info(path, info_path, out["shape"], index, indptr)
    return {**out, **beamlets, "matrix": matrix}


def _check_dij_info(path, info_path, shape, index: np.ndarray, indptr: np.ndarray) -> None:
    counts = read_dij_info(info_path)
    n_slices, n = counts.shape
    if n_slices != shape[2] or n != len(indptr) - 1:
        raise ValueError(
            f"{os.fspath(info_path)}: {n_slices} slices x {n} beamlets, but {os.fspath(path)} "
            f"has {shape[2]} slices x {len(indptr) - 1} beamlets."
        )
    column = np.repeat(np.arange(n), np.diff(indptr))
    slice_of = index.astype(np.int64) // (shape[0] * shape[1])
    found = np.bincount(slice_of * n + column, minlength=n_slices * n).reshape(n_slices, n)
    if not np.array_equal(found, counts):
        raise ValueError(
            f"{os.fspath(info_path)}: the entry counts do not match {os.fspath(path)}."
        )


def read_dvh(path) -> dict:
    """Read a ``.dvh`` reference file.

    Returns
    -------
    dict
        ``names`` (structure names), ``dose`` (Gy, ``(n_dose,)``) and ``volume`` (relative
        volume in %, ``(n_dose, n_voi)``).
    """
    names: list[str] = []
    rows: list[list[float]] = []
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.strip()
            if line.lower().startswith("dose (gy)"):
                names = [n.strip() for n in line.split(";")[1:]]
            elif names and ";" in line:
                rows.append([float(v) for v in line.split(";")])
    data = np.asarray(rows, dtype=float).reshape(-1, len(names) + 1)
    return {"names": names, "dose": data[:, 0], "volume": data[:, 1:]}


def read_mlc_th(path) -> dict:
    """Read a ``.mlc_th`` fluence file.

    Returns
    -------
    dict
        ``x_resolution`` and ``y_resolution`` (mm), ``x_count``, ``y_count`` and ``fluence``,
        an array of shape ``(y_count, x_count)``.
    """
    meta: dict = {}
    values: list[float] = []
    in_data = False
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.strip()
            if in_data:
                values.extend(float(v) for v in line.split())
            elif line.lower().startswith("data:"):
                in_data = True
            elif "=" in line:
                key, _, value = line.partition("=")
                meta[key.strip().lower()] = value.strip()
    nx, ny = int(meta["x-count"]), int(meta["y-count"])
    if len(values) != nx * ny:
        raise ValueError(f"{os.fspath(path)}: {len(values)} values, expected {nx * ny}.")
    return {
        "x_resolution": float(meta["x-resolution [mm]"]),
        "y_resolution": float(meta["y-resolution [mm]"]),
        "x_count": nx,
        "y_count": ny,
        "fluence": np.asarray(values, dtype=float).reshape(ny, nx),
    }
