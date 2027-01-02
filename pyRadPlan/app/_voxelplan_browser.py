"""Conservative file and allocation policy for the browser Voxelplan prototype."""

import math
import os
import struct
from pathlib import Path

from pyRadPlan.io.voxelplan._scan import classify_file

LARGE_FILE_BYTES = 128 * 2**20
NESTED_DIRECTORY_LIMIT = 5
FALLBACK_IMPORT_BUDGET_BYTES = 1024 * 2**20
WASM_LIMIT_BYTES = 2**32 - 65536
TEXT_LIMIT_BYTES = 8 * 2**20
_TEXT = {"hed", "xml", "pln", "stf", "bwf", "cst", "vdx", "dif"}
# Discovery also recognizes reports/legacy files which this import flow never reads.
_READABLE = _TEXT | {
    "ctx",
    "ct",
    "voi",
    "voibits",
    "dos",
    "dij",
    "dij.info",
    "dc",
    "bc_dc",
    "wc_dc",
    "im",
}


def _readable_info(filename: str) -> dict | None:
    """Classification of a file the browser import can read, ``None`` for any other file.

    Extra headers and doses (``<patient><n>_<name>.hed`` / ``.dos``) and any other ``.hed`` /
    ``.dos`` (e.g. a hand-named dose, without a patient: ``base`` is empty) are readable.
    """
    info = classify_file(filename)
    if info is None:
        extension = os.path.splitext(filename)[1].lower()
        return {"base": "", "kind": extension[1:]} if extension in (".hed", ".dos") else None
    if info["role"] == "extra":
        return info if info["kind"] in ("hed", "dos") else None
    return info if info["kind"] in _READABLE else None


def browser_files(files: list[dict]) -> dict:
    """Classify names and sizes without opening any file; ignore nested directories.

    Returns ``files`` (the readable files directly in the folder, each with the ``patient`` its
    name gives: empty for a ``.hed`` / ``.dos`` of any other name, which belongs to no patient and
    is offered with every one), ``ignored`` (the number of other files), ``large_bytes`` and
    ``nested_voxelplan``: up to :data:`NESTED_DIRECTORY_LIMIT` directories below the folder
    (``"sub"``, ``"sub/deeper"``) that hold files named like a patient's, which are not read, so
    that a frontend can point at the folder to choose instead.
    """
    rows = []
    nested: set[str] = set()
    if len(files) > 10000:
        raise ValueError("Choose a smaller folder (at most 10,000 files).")
    for index, file in enumerate(files):
        name = str(file["name"]).replace("\\", "/")
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts):
            continue
        info = _readable_info(parts[-1])
        if len(parts) > 2:
            if info is not None and info["base"]:
                nested.add("/".join(parts[1:-1]))
            continue
        if info is None:
            continue
        size = int(file["size"])
        if size < 0:
            raise ValueError("Invalid file size")
        is_matrix = info["kind"] in ("dij", "dij.info")
        blocked = info["kind"] in _TEXT and size > TEXT_LIMIT_BYTES
        rows.append(
            {
                "index": index,
                "name": parts[-1],
                "size": size,
                "kind": info["kind"],
                "patient": info["base"],
                "default": size < LARGE_FILE_BYTES and not is_matrix and not blocked,
                "blocked": blocked,
            }
        )
    return {
        "files": rows,
        "ignored": len(files) - len(rows),
        "large_bytes": LARGE_FILE_BYTES,
        "nested_voxelplan": sorted(nested)[:NESTED_DIRECTORY_LIMIT],
    }


def check_scan(directory: str) -> None:
    """Check mounted files before the catalog opens text headers."""
    names = os.listdir(directory)
    result = browser_files(
        [{"name": n, "size": os.path.getsize(os.path.join(directory, n))} for n in names]
    )
    if result["ignored"] or any(row["blocked"] for row in result["files"]):
        raise ValueError("The selection contains unsupported files or oversized text headers.")


def _cube_size(files: dict, key: str = "ct_h5") -> tuple[int, int]:
    """Voxel count and decoded bytes of one image; never read its pixel payload."""
    import h5py  # noqa: PLC0415

    from pyRadPlan.io.voxelplan._readers import read_dif, read_hed, hed_dtype  # noqa: PLC0415

    if key.endswith("_h5") and files.get(key):
        with h5py.File(files[key], "r") as handle:
            cube = handle["cube"]
            shape, itemsize = cube.shape, cube.dtype.itemsize
    elif key == "ct_h5" and files.get("ct") and files.get("dif"):
        dif = read_dif(files["dif"])
        shape = [int(dif[f"Dimension-CT-{axis}"]) for axis in "XYZ"]
        itemsize = 2
    else:
        hed = read_hed(files["hed"])
        shape = [int(hed[k]) for k in ("dimx", "dimy", "dimz")]
        itemsize = hed_dtype(hed).itemsize
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"Invalid image dimensions: {shape}")
    n = math.prod(shape)
    return n, n * itemsize


def _dose_size(reader, path: str) -> tuple[int, int] | None:
    """Return the voxel count and decoded bytes of a dose file, ``None`` if it is refused."""
    from pyRadPlan.io.voxelplan._scan import dose_header  # noqa: PLC0415

    owner = reader._dose_cube_owner(path)
    if owner is not None:
        return _cube_size(*owner)
    header = dose_header(path) if path.lower().endswith(".dos") else None
    return _cube_size({"hed": header}, "hed") if header else None


def _structure_memory(reader, plan: dict, selection: dict, ct_voxels: int) -> int:
    """Estimate only the chosen source and the masks it actually describes."""
    import numpy as np  # noqa: PLC0415

    chosen = selection.get("structures")
    if chosen is None:
        return 0
    if chosen == "auto":
        source = reader._resolve_source("auto", plan or None)
        if source is None and not plan:
            labeled = reader._only_labeled_plan()
            source = reader._plan_voi_source(labeled) if labeled else None
    else:
        source = reader._structure_file_source(chosen)
    if source is None:
        return 0
    path = Path(source["path"])
    size = path.stat().st_size
    if source["kind"] == "vdx":
        with path.open(encoding="latin-1") as handle:
            count = sum(line.strip().startswith("voi ") for line in handle)
        source_bytes = size * 4  # Parsed coordinates and contour lists.
    elif source["kind"] == "voibits":
        with path.open("rb") as handle:
            count, x, y, z = struct.unpack("<4i", handle.read(16))
        if min(count, x, y, z) <= 0:
            raise ValueError(f"Invalid structure dimensions in {path.name}")
        # Packed input, unpackbits (rounded to a byte), and its contiguous mask copy.
        source_bytes = size + x * y * z * (((count + 7) // 8) * 8 + count)
    else:
        # A byte labelmap need not contain 128 organs. Count labels in bounded chunks;
        # do not allocate the volume or masks just to estimate them.
        if size > WASM_LIMIT_BYTES:
            return size * 3
        labels = np.zeros(256, dtype=bool)
        with path.open("rb") as handle:
            while chunk := handle.read(2**20):
                labels[np.frombuffer(chunk, dtype=np.uint8)] = True
        labels[127] = False  # Voxelplan's background label.
        count = int(labels.sum())
        source_bytes = size * 3  # Labelmap and source-grid comparison/resampling buffers.
    # Rasterized masks plus model/viewer copies, with one resampling working volume.
    return source_bytes + ct_voxels * (count * 3 + (8 if count else 0))


def _matrix_memory(path: str, full: bool) -> int:
    """Bound matrix metadata/sampled beamlets, or full sparse assembly, from block sizes."""
    from pyRadPlan.io.voxelplan._readers import (  # noqa: PLC0415
        _dij_header,
        _walk_dij_blocks,
    )

    with open(path, "rb") as handle:
        head = _dij_header(handle, path)
        metadata = head["n_beamlets"] * 256
        if metadata > WASM_LIMIT_BYTES:
            return metadata
        entries, largest = 0, 0
        for block, _ in _walk_dij_blocks(handle, path, head["n_beamlets"], False):
            count = int(block["m"])
            entries += count
            largest = max(largest, count)
    # Full import retains field matrices and combines them, with index validation buffers.
    # Isocenter recovery handles one sampled beamlet at a time (coordinates, SVD, weights).
    return metadata + (entries * 48 if full else largest * 96)


def _plan_memory(reader, plan: dict, selection: dict) -> int:
    if not selection.get("load_plan") or not plan:
        return 0
    # Steering may be borrowed from another plan; count its small text arrays as well.
    text = {p for item in reader.list_plans() for p in item["files"]["stf"].values()}
    text.update(plan["bwf"].values())
    if plan.get("pln"):
        text.add(plan["pln"])
    total = sum(os.path.getsize(p) * 8 for p in text)
    for path in plan["dij"].values():
        total += _matrix_memory(path, bool(selection.get("load_dij")))
    if selection.get("load_dij"):
        total += sum(os.path.getsize(p) * 4 for p in plan["dij_info"].values())
    # Photon weights may be provided by an intensity map.
    if plan.get("im_h5"):
        import h5py  # noqa: PLC0415

        with h5py.File(plan["im_h5"], "r") as handle:
            for name in handle:
                if name.startswith("Beam"):
                    data = handle[name]["intmap"]
                    total += math.prod(data.shape) * max(data.dtype.itemsize, 8) * 3
    return total


def estimate_memory(
    directory: str, selection: dict, session, limit_bytes: int = WASM_LIMIT_BYTES
) -> dict[str, int]:
    """Estimate the selected import, excluding unread files and duplicate header/payload counts.

    Values are working-memory allowances by component, not a measurement of free tab memory.
    Source images use decoded sizes; HDF5 and gzip compression cannot hide oversized data.
    With ``keep_ct`` no CT is read (the CT of the workspace is the reference for the voxel
    count), while structures, plan, matrix and doses are charged as in a full import.
    """
    from pyRadPlan.io.voxelplan import VoxelplanImporter  # noqa: PLC0415

    reader = VoxelplanImporter(
        directory, patient=selection.get("patient"), series=selection.get("series")
    )
    keep_ct = bool(selection.get("keep_ct"))
    if keep_ct:
        if session.workspace.ct is None:
            raise ValueError("Importing onto the current CT needs a CT in the workspace.")
        n = math.prod(session.workspace.ct.cube_hu.GetSize())
        parts = {"CT": 0}
        plan = reader._plan_files(selection["plan"]) if selection.get("plan") is not None else {}
    else:
        ct_files = reader._series()
        if ct_files is None:
            ct_files = next(
                (
                    p["files"]
                    for p in reader.list_plans()
                    if p["files"].get("ct_h5") or (p["files"].get("ct") and p["files"].get("dif"))
                ),
                None,
            )
        if ct_files is None:
            raise ValueError("No CT image series or plan cube selected.")
        n, raw = _cube_size(ct_files)
        # One float32 CT, conversion/model copy, and worker-to-viewer copy. Source bytes are
        # transient: charge the larger of conversion peak and retained CT/viewer buffers.
        parts = {"CT": max(raw + n * 8, n * 12)}
        # Refuse an enormous source before scanning any structure payload.
        if parts["CT"] > limit_bytes:
            return parts
        plan = reader._plan_files(selection["plan"]) if selection.get("plan") is not None else {}
    parts["structures"] = _structure_memory(reader, plan, selection, n)
    parts["doses"] = 0
    for path in dict.fromkeys(os.fspath(p) for p in selection.get("doses") or []):
        size = _dose_size(reader, path)
        if size is not None:
            voxels, raw_dose = size
            parts["doses"] += raw_dose + voxels * 8 + n * 8
    parts["plan / matrix"] = _plan_memory(reader, plan, selection)
    existing = _existing_dij_bytes(session.workspace.dij)
    if session.workspace.ct is not None:
        existing += math.prod(session.workspace.ct.cube_hu.GetSize()) * 12
    if session.workspace.cst is not None:
        existing += sum(math.prod(v.mask.GetSize()) * 3 for v in session.workspace.cst.vois)
    parts["existing CT / structures / matrices"] = existing
    return parts


def import_memory_budget(context: dict | None = None) -> dict:
    """Estimate additional import headroom, not free physical RAM.

    The worker supplies fresh allocator use. Browser startup allocation and rounded device
    RAM are upper-bound hints only. Reserve 15% (at least 256 MiB) for fragmentation, growth,
    display buffers and uncounted work. Missing runtime figures use the conservative fallback.
    """
    context = context or {}

    def number(key):
        value = context.get(key)
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    used, ceiling = number("heap_used_bytes"), number("heap_limit_bytes")
    if used is None or used < 0 or ceiling is None or ceiling <= 0:
        return {
            "budget_bytes": FALLBACK_IMPORT_BUDGET_BYTES,
            "basis": "fallback",
            "used_bytes": None,
            "capacity_bytes": None,
            "reserve_bytes": None,
        }
    capacity = min(ceiling, WASM_LIMIT_BYTES)
    probe, device = number("probe_bytes"), number("device_bytes")
    if probe is not None and probe >= 0:
        capacity = min(capacity, probe)
    if device is not None and device > 0:
        capacity = min(capacity, device / 2)
    reserve = max(256 * 2**20, math.ceil(capacity * 0.15))
    return {
        "budget_bytes": max(0, math.floor(capacity - used - reserve)),
        "basis": "allocator" if context.get("allocator_measured") else "heap",
        "used_bytes": math.ceil(used),
        "capacity_bytes": math.floor(capacity),
        "reserve_bytes": reserve,
    }


def check_memory(directory: str, selection: dict, session, memory_context=None) -> int:
    """Refuse excessive decoded allocations and explain the contributing components."""
    budget = import_memory_budget(memory_context)
    parts = estimate_memory(directory, selection, session, budget["budget_bytes"])
    if budget["basis"] != "fallback":
        # Existing Python data is already charged in the live allocator usage.
        parts.pop("existing CT / structures / matrices", None)
    estimated = sum(parts.values())
    if estimated > budget["budget_bytes"]:
        breakdown = "; ".join(
            f"{name}: {size / 2**20:.0f} MiB" for name, size in parts.items() if size
        )
        raise ValueError(
            f"Estimated import working memory is {estimated / 2**20:.0f} MiB "
            f"({breakdown}); the estimated import budget is {budget['budget_bytes'] / 2**20:.0f} "
            f"MiB ({budget['basis']}-based, with headroom reserved). "
            "Select fewer structures/doses, disable the full matrix, or use the desktop importer."
        )
    return estimated


def _existing_dij_bytes(dij) -> int:
    estimated = 0
    if dij is not None:
        for field in ("physical_dose", "let_dose", "alpha_dose", "sqrt_beta_dose"):
            matrices = getattr(dij, field, None)
            if matrices is not None:
                for matrix in matrices.flat:
                    if hasattr(matrix, "indptr"):
                        estimated += (
                            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
                        )
                    else:
                        estimated += matrix.nbytes
    return estimated
