"""Importer for DKFZ Voxelplan / KonRad data (CT series, contours, plans, doses)."""

import logging
import os
import warnings
from typing import ClassVar, Optional, Sequence, Union

import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import Grid
from pyRadPlan.cst import StructureSet, validate_cst
from pyRadPlan.ct import CT
from pyRadPlan.dij import Dij

from ..base import BaseImporter
from ..dicom._importer import _place_dose
from . import _geometry as geo
from ._import_cst import (
    bit_masks,
    build_voi,
    label_masks,
    organs_by_index,
    organs_by_name,
    prescribed_dose_of,
    vdx_masks,
)
from ._import_ct import (
    ct_from_plan_cube,
    ct_from_series,
    dicom_info_from_series,
    plan_cube_attrs,
    read_plan_cube,
)
from ._import_plan import build_dij, import_plan, pln_fields, pln_isocenter
from ._readers import (
    read_cst,
    read_dij_header,
    read_dvh,
    read_hed,
    read_hed_xml,
    read_pln,
    read_raw_cube,
    read_vdx,
    read_voi,
    read_voibits,
)
from ._scan import classify_file, dose_header, scan_folder

logger = logging.getLogger(__name__)

_DOSE_KINDS = ("dc", "bc_dc", "wc_dc", "dos")
_DOSE_CUBES = ("dc_h5", "bc_dc_h5", "wc_dc_h5")
_SOURCES = ("auto", "vdx", "voibits", "voi", "plan_voi")


def _plan_key(plan: Union[int, str]) -> str:
    text = str(plan).strip()
    if not text.isdigit():
        raise ValueError(f"Invalid plan number {plan!r}; expected e.g. 105 or '105'.")
    return f"{int(text):03d}"


def _norm_folder(folder) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(folder) or "."))


def _norm_path(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _has_image_data(patient: dict) -> bool:
    return any("hed" in s and "ctx" in s for s in patient["series"].values()) or any(
        p.get("ct_h5") or (p.get("ct") and p.get("dif")) for p in patient["plans"].values()
    )


def _has_steering(files: dict) -> bool:
    return bool(files["stf"] or files["bwf"] or files["dij"])


def _has_dij(files: dict) -> bool:
    fields = set(files["stf"]) | set(files["bwf"]) | set(files["dij"])
    return bool(fields) and fields <= set(files["dij"])


class VoxelplanImporter(BaseImporter):
    """Importer for a folder (or one file) of DKFZ Voxelplan / KonRad data.

    Parameters
    ----------
    path : str or os.PathLike
        A folder, or one of its files; the folder is then the directory of the file and the
        patient and the CT series or plan follow from the file name.
    patient : str, optional
        The patient base name (e.g. ``"quasimodo"``). With several patients and none given,
        the first is used with a warning.
    series : int or str, optional
        The CT series number (e.g. ``0`` or ``"000"``); overrides the file selection.
        Without either, the first series is used.
    """

    format: ClassVar[str] = "voxelplan"
    name: ClassVar[str] = "Voxelplan Importer"
    extensions: ClassVar[tuple[str, ...]] = (".hed", ".ctx", ".pln", ".vdx", ".dos")

    def __init__(self, path, patient: Optional[str] = None, series: Union[int, str, None] = None):
        super().__init__(path)
        self._patient_name = patient
        self._file_number: Optional[str] = None
        self._series_key = None if series is None else _plan_key(series)
        self._scan: Optional[dict] = None
        self._selected: Optional[dict] = None
        self._default_plan: Optional[str] = None
        self._file_cache: dict = {}
        self._isocenter_cache: dict = {}
        self._foreign_scans: dict = {}
        self._ct: Optional[CT] = None
        self._infer_from_file()

    def _infer_from_file(self) -> None:
        if os.path.isdir(self.path) or not os.path.exists(self.path):
            self._folder = self.path
            return
        self._folder = os.path.dirname(self.path) or "."
        info = classify_file(os.path.basename(self.path))
        if info is not None:
            self._patient_name = self._patient_name or info["base"]
            self._file_number = info["num"]

    @property
    def folder(self) -> str:
        """The folder the importer reads: its path, or the folder of the file it was given."""
        return self._folder

    @classmethod
    def handles_directory(cls, path) -> bool:
        """Return True if the folder has a CT header (modality ct) or ``_ct.h5`` + ``.cst``."""
        try:
            patients = scan_folder(path)
        except OSError:
            return False
        for patient in patients.values():
            if any("hed" in s for s in patient["series"].values()):
                return True
            if any(p.get("ct_h5") and p.get("cst") for p in patient["plans"].values()):
                return True
        return False

    # ------------------------------------------------------------------ discovery

    def list_patients(self) -> list[dict]:
        """List the patients of the folder with their CT series and plans."""
        if self._scan is None:
            if not os.path.isdir(self._folder):
                raise FileNotFoundError(f"Path not found: {self.path}")
            self._scan = scan_folder(self._folder)
        return [p for _, p in sorted(self._scan.items())]

    def _patient(self) -> dict:
        if self._selected is not None:
            return self._selected
        patients = self.list_patients()
        if not patients:
            raise ValueError(f"No Voxelplan data found in {self._folder}.")
        by_name = {p["patient"]: p for p in patients}
        if self._patient_name is not None:
            if self._patient_name not in by_name:
                raise ValueError(
                    f"Patient {self._patient_name!r} not found in {self._folder}; "
                    f"available: {sorted(by_name)}."
                )
            self._selected = by_name[self._patient_name]
        else:
            patients = sorted(patients, key=lambda p: not _has_image_data(p))
            if len(patients) > 1:
                warnings.warn(
                    f"Multiple patients found in {self._folder} ({sorted(by_name)}); using "
                    f"'{patients[0]['patient']}'.",
                    stacklevel=3,
                )
            self._selected = patients[0]
        number = self._file_number
        if number in self._selected["plans"]:
            self._default_plan = number
        elif number in self._selected["series"] and self._series_key is None:
            self._series_key = number
        return self._selected

    def list_plans(self) -> list[dict]:
        """List the plans of the selected patient.

        Each entry has ``plan`` (the number), ``files`` (the plan-level files),
        ``has_steering`` (stf, bwf or dij files: a plan with only ``.dij`` files is steered by
        their headers), ``has_dij`` (a ``.dij`` for every field), ``has_dose`` and ``complete``
        (a ``.pln`` and steering files).
        """
        plans = self._patient()["plans"]
        return [
            {
                "plan": number,
                "files": files,
                "has_steering": _has_steering(files),
                "has_dij": _has_dij(files),
                "has_dose": any(files.get(k) for k in ("dc_h5", "bc_dc_h5", "wc_dc_h5", "dos")),
                "complete": bool(files.get("pln")) and _has_steering(files),
            }
            for number, files in sorted(plans.items())
        ]

    def plan_name(self, plan: Union[int, str, os.PathLike, None] = None) -> str:
        """Name of a plan: the patient and the plan number, e.g. ``"quasimodo105"``.

        *plan* is resolved as in :meth:`load_plan`.
        """
        key = self._resolve_plan(plan)
        return f"{self._patient()['patient']}{key}"

    def _plan_number(self, plan: Union[int, str, os.PathLike]) -> str:
        """Return the plan number of a plan given as number or as the path of one of its files."""
        if isinstance(plan, int) or (isinstance(plan, str) and plan.strip().isdigit()):
            return _plan_key(plan)
        if not isinstance(plan, (str, os.PathLike)):
            raise ValueError(f"Invalid plan {plan!r}; expected a number or a path.")
        path = os.fspath(plan)
        info = classify_file(os.path.basename(path))
        if info is None:
            raise ValueError(f"{path!r} is neither a plan number nor a Voxelplan plan file.")
        patient = self._patient()
        if _norm_folder(os.path.dirname(path)) != _norm_folder(self._folder):
            raise ValueError(f"{path!r} is not in the folder of the importer ({self._folder}).")
        if info["base"] != patient["patient"]:
            raise ValueError(
                f"{path!r} belongs to patient {info['base']!r}, not {patient['patient']!r}."
            )
        if info["num"] not in patient["plans"]:
            raise ValueError(f"{path!r} does not belong to a plan of {patient['patient']!r}.")
        return info["num"]

    def _plan_files(self, plan: Union[int, str, os.PathLike]) -> dict:
        key = self._plan_number(plan)
        plans = self._patient()["plans"]
        if key not in plans:
            raise ValueError(f"Plan {key} not found; available: {sorted(plans)}.")
        return plans[key]

    def _resolve_plan(self, plan: Union[int, str, os.PathLike, None]) -> str:
        if plan is not None:
            _ = self._plan_files(plan)
            return self._plan_number(plan)
        self._patient()
        if self._default_plan is not None:
            return self._default_plan
        complete = [p["plan"] for p in self.list_plans() if p["complete"]]
        if len(complete) == 1:
            return complete[0]
        raise ValueError(
            f"Please select a plan; available: {[p['plan'] for p in self.list_plans()]}."
        )

    def _series(self) -> Optional[dict]:
        series = {k: s for k, s in self._patient()["series"].items() if "hed" in s and "ctx" in s}
        if self._series_key is not None:
            if self._series_key not in series:
                raise ValueError(f"CT series {self._series_key} not found; have {sorted(series)}.")
            return series[self._series_key]
        return series[sorted(series)[0]] if series else None

    # ------------------------------------------------------------------ cached reads

    def _cached(self, reader, path):
        key = (reader.__name__, path)
        if key not in self._file_cache:
            self._file_cache[key] = reader(path)
        return self._file_cache[key]

    def _series_headers(self, series: dict) -> tuple[dict, Optional[dict]]:
        hed = self._cached(read_hed, series["hed"])
        xml = None
        if series.get("xml"):
            try:
                xml = self._cached(read_hed_xml, series["xml"])
            except Exception as exc:  # noqa: BLE001 - the xml is optional
                warnings.warn(f"Could not read {series['xml']}: {exc}", stacklevel=3)
        return hed, xml

    def _frame(self) -> tuple[np.ndarray, str]:
        """Offset ``world - image`` and patient position of the CT frame."""
        series = self._series()
        if series is None:
            return np.zeros(3), "HFS"
        hed, xml = self._series_headers(series)
        return geo.image_offset(hed, xml), geo.patient_position(hed, xml)

    def _pln(self, files: dict) -> Optional[dict]:
        return self._cached(read_pln, files["pln"]) if files.get("pln") else None

    def _cst_of(self, source: Optional[str]) -> Optional[dict]:
        return self._cached(read_cst, source) if source else None

    # ------------------------------------------------------------------ CT

    def ct_grid(self, series: Optional[dict] = None) -> Optional[dict]:
        """Grid of a CT series, from its headers only (no voxels are read).

        Parameters
        ----------
        series : dict, optional
            The files of a series of the folder (an entry of ``list_patients()[i]["series"]``);
            the selected series by default.

        Returns
        -------
        dict or None
            ``size`` ``(x, y, z)``, ``spacing``, ``origin`` and ``direction`` of the image
            :meth:`load_ct` builds from that series. ``None`` if there is no image series,
            when the CT would be built from the cube of a plan.
        """
        series = self._series() if series is None else series
        if series is None:
            return None
        hed, xml = self._series_headers(series)
        return geo.ct_grid(hed, geo.image_offset(hed, xml))

    def load_ct(self) -> CT:
        """Load the CT: the image series if there is one, else the cube of the first plan."""
        series = self._series()
        if series is not None:
            hed, xml = self._series_headers(series)
            offset, position = self._frame()
            info = dicom_info_from_series(hed, xml, position)
            self._ct = ct_from_series(series["ctx"], hed, offset, info)
            return self._ct
        for entry in self.list_plans():
            files = entry["files"]
            if files.get("ct_h5") or (files.get("ct") and files.get("dif")):
                logger.info("Using the cube of plan %s as the CT.", entry["plan"])
                iso = self._plan_isocenter(files)
                info = {"patient_name": self._patient()["patient"], "patient_position": "HFS"}
                self._ct = ct_from_plan_cube(files, iso_image=iso, dicom_info=info)
                return self._ct
        raise ValueError(
            f"No CT image series or plan cube found for {self._patient()['patient']}."
        )

    def _plan_isocenter(self, files: dict) -> Optional[np.ndarray]:
        pln = self._pln(files)
        for number in sorted(pln_fields(pln)):
            iso = pln_isocenter(pln_fields(pln)[number])
            if iso is not None:
                return iso
        return None

    def _z_edge0(self) -> Optional[float]:
        series = self._series()
        if series is None:
            return None
        table = self._series_headers(series)[0]["z_table"]
        return float(table[0, 1] - table[0, 2] / 2.0)

    def _plan_attrs(self, files: dict) -> dict:
        key = ("cube_attrs", files.get("ct_h5") or files.get("ct"))
        if key not in self._file_cache:
            self._file_cache[key] = plan_cube_attrs(files)
        return self._file_cache[key]

    def _plan_cube_context(
        self, files: dict, attrs: Optional[dict] = None
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Attributes, isocenter (image coordinates) and world offset of a plan's cubes."""
        attrs = self._plan_attrs(files) if attrs is None else attrs
        iso = self._plan_isocenter(files)
        if iso is None:
            iso = geo.cube_isocenter_from_attrs(attrs, self._z_edge0())
        return attrs, iso, self._frame()[0]

    # ------------------------------------------------------------------ structures

    def load_cst(
        self,
        ct: Optional[CT] = None,
        plan: Union[int, str, os.PathLike, None] = None,
        source: str = "auto",
        structures: Union[str, os.PathLike, None] = None,
        constraints: Union[str, os.PathLike, None] = None,
    ) -> Optional[StructureSet]:
        """Load the structure set on the CT grid.

        Parameters
        ----------
        ct : CT, optional
            The reference CT; loaded if omitted.
        plan : int, str or os.PathLike, optional
            A plan (number or path of one of its files): its labelmap (``S.voi``) is
            preferred and the constraints (types, colors, priorities, objectives) come
            from its ``.cst``.
        source : {"auto", "vdx", "voibits", "voi", "plan_voi"}
            ``"auto"`` takes the plan's labelmap if a plan with one is given, else the
            patient level ``.vdx`` > ``.voibits`` > ``.voi``.
        structures : str or os.PathLike, optional
            Path of a structure file, in this or another folder, instead of ``source``: a
            ``.vdx`` (contours), a ``.voibits`` or a ``.voi`` without number or of a CT
            series (labels on the patient label grid), or the ``.voi`` of a plan (labels
            in the cube geometry of that plan). A plan labelmap is named after the cst of
            the given ``plan`` (``constraints`` first), else of its own plan.
        constraints : str or os.PathLike, optional
            Path of a ``.cst`` that replaces the one of the plan for types, colors,
            priorities and objectives, and names the labels of a plan labelmap (label index
            = ConstraintOID suffix); patient labelmaps stay named by the patient level
            ``.cst``. Together with ``structures`` this combines files of different plans.

        Returns
        -------
        StructureSet or None
            ``None`` (with a warning) if no structure source exists.
        """
        if source not in _SOURCES:
            raise ValueError(f"Unknown source {source!r}; use one of {_SOURCES}.")
        ct = ct if ct is not None else self.load_ct()
        self._patient()
        plan = plan if plan is not None else self._default_plan
        files = None if plan is None else self._plan_files(plan)
        if structures is not None:
            if source != "auto":
                raise ValueError("Give either structures or a source other than 'auto'.")
            resolved = self._structure_file_source(structures)
        else:
            resolved = self._resolve_source(source, files)
            if resolved is None and source == "auto" and files is None:
                files = self._only_labeled_plan()
                resolved = None if files is None else self._plan_voi_source(files)
        if resolved is None:
            warnings.warn(f"No structures found for patient {self._patient()['patient']}.")
            return None
        logger.info("Importing structures from %s.", resolved["path"])
        vois = self._build_vois(resolved, ct, files, constraints)
        if not vois:
            return None
        return validate_cst(vois, ct)

    def _only_labeled_plan(self) -> Optional[dict]:
        labeled = [p for p in self.list_plans() if p["files"].get("voi")]
        if len(labeled) != 1:
            return None
        logger.info(
            "Using the labelmap of plan %s as the only structure source.", labeled[0]["plan"]
        )
        return labeled[0]["files"]

    def _patient_voi(self) -> Optional[str]:
        series = self._series()
        return (series or {}).get("voi") or self._patient()["voi"]

    @staticmethod
    def _plan_voi_source(files: dict) -> dict:
        return {"kind": "plan_voi", "path": files["voi"], "files": files}

    def _resolve_source(self, source: str, files: Optional[dict]) -> Optional[dict]:
        series = self._series() or {}
        paths = {
            "plan_voi": files.get("voi") if files else None,
            "vdx": series.get("vdx"),
            "voibits": self._patient()["voibits"],
            "voi": self._patient_voi(),
        }
        if source != "auto":
            if not paths[source]:
                raise ValueError(f"No source for structures of kind {source!r} found.")
            chosen = source
        else:
            chosen = next((s for s in ("plan_voi", "vdx", "voibits", "voi") if paths[s]), None)
        if chosen is None:
            return None
        if chosen == "plan_voi":
            return self._plan_voi_source(files)
        return {"kind": chosen, "path": paths[chosen]}

    def _scan_of(self, folder: str) -> dict:
        if _norm_folder(folder) == _norm_folder(self._folder):
            _ = self.list_patients()
            return self._scan
        key = _norm_folder(folder)
        if key not in self._foreign_scans:
            self._foreign_scans[key] = scan_folder(folder)
        return self._foreign_scans[key]

    def _structure_file_source(self, structures) -> dict:
        path = os.fspath(structures)
        info = classify_file(os.path.basename(path))
        if info is None or info["kind"] not in ("vdx", "voibits", "voi"):
            raise ValueError(f"{path!r} is not a structure file (.vdx, .voibits or .voi).")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Structure file not found: {path}")
        kind = info["kind"]
        own = self._patient()
        if (
            kind == "voi"
            and info["num"] is not None
            and not (info["base"] == own["patient"] and info["num"] in own["series"])
        ):
            patient = self._scan_of(os.path.dirname(path) or ".").get(info["base"])
            if patient is None:
                raise ValueError(f"No patient {info['base']!r} found for {path!r}.")
            if info["num"] in patient["plans"]:
                return self._plan_voi_source(patient["plans"][info["num"]])
            if info["num"] not in patient["series"]:
                raise ValueError(f"{path!r} belongs to neither a plan nor a CT series.")
        return {"kind": kind, "path": path}

    def _constraint_sources(
        self, files: Optional[dict], constraints=None
    ) -> tuple[Optional[dict], Optional[dict]]:
        """Return the parsed cst providing the names and the one providing the constraints."""
        series = self._series() or {}
        series_cst = self._cst_of(series.get("cst"))
        plan_cst = self._cst_of(files.get("cst")) if files else None
        if constraints is not None:
            path = os.fspath(constraints)
            if not path.lower().endswith(".cst"):
                raise ValueError(f"{path!r} is not a .cst file.")
            explicit = self._cst_of(path)
            return series_cst or explicit, explicit
        if files is not None and plan_cst is None:
            logger.info("The plan has no .cst; using the patient level one.")
        return series_cst or plan_cst, (plan_cst or series_cst) if files else series_cst

    def _build_vois(self, source: dict, ct: CT, files: Optional[dict], constraints=None) -> list:
        names_cst, attr_cst = self._constraint_sources(files, constraints)
        kind = source["kind"]
        if kind == "plan_voi":
            owner_cst = self._cst_of(source["files"].get("cst"))
            chosen = constraints is not None or bool(files and files.get("cst"))
            return self._vois_from_plan_labels(
                ct, source["files"], (attr_cst if chosen else None) or owner_cst or attr_cst
            )
        offset = self._frame()[0]
        by_name = organs_by_name(attr_cst)
        if kind == "vdx":
            vdx = self._cached(read_vdx, source["path"])
            types = {v["name"]: v["type"] for v in vdx["vois"]}
            entries = [
                (name, cube, by_name.get(name.lower()), types[name])
                for name, cube in vdx_masks(vdx, ct, offset)
            ]
        else:
            entries = self._label_entries(source, ct, names_cst, by_name)
        return [build_voi(ct, n, c, o, t) for n, c, o, t in self._non_empty(entries)]

    @staticmethod
    def _non_empty(entries):
        for entry in entries:
            if entry[1].any():
                yield entry
            else:
                logger.info("Skipping empty structure '%s'.", entry[0])

    def _label_entries(self, source: dict, ct: CT, names_cst, by_name) -> list:
        hed, _ = self._series_headers(self._series())
        offset = self._frame()[0]
        if source["kind"] == "voibits":
            data = self._cached(read_voibits, source["path"])
            spacing, origin = geo.label_grid_geometry(data["masks"].shape[1:], hed, offset)
            masks = bit_masks(data["masks"], spacing, origin, ct)
        else:
            flat = self._cached(read_voi, source["path"])
            shape, _ = geo.deduce_label_grid(flat.size, hed)
            spacing, origin = geo.label_grid_geometry(shape, hed, offset)
            masks = label_masks(flat.reshape(shape), spacing, origin, ct)
        by_index = organs_by_index(names_cst)
        entries = []
        for index, cube in sorted(masks.items()):
            organ_names = by_index.get(index)
            name = organ_names["name"] if organ_names else self._unnamed(index)
            entries.append((name, cube, by_name.get(name.lower()), None))
        return entries

    @staticmethod
    def _unnamed(index: int) -> str:
        warnings.warn(f"No constraint entry names organ {index}; calling it 'VOI_{index}'.")
        return f"VOI_{index}"

    def _vois_from_plan_labels(self, ct: CT, files: dict, cst: Optional[dict]) -> list:
        attrs, iso, offset = self._plan_cube_context(files)
        shape = tuple(reversed(geo.cube_dimensions(attrs)["shape_xyz"]))
        labels = read_voi(files["voi"])
        if labels.size != int(np.prod(shape)):
            raise ValueError(
                f"The plan labelmap has {labels.size} voxels, the plan cube {int(np.prod(shape))}."
            )
        image = geo.plan_cube_image(labels.reshape(shape), attrs, iso, offset)
        array = sitk.GetArrayViewFromImage(image)
        masks = label_masks(array, image.GetSpacing(), image.GetOrigin(), ct)
        by_index = organs_by_index(cst)
        entries = []
        for index, cube in sorted(masks.items()):
            organ = by_index.get(index)
            name = organ["name"] if organ else self._unnamed(index)
            entries.append((name, cube, organ, None))
        return [build_voi(ct, n, c, o, t) for n, c, o, t in self._non_empty(entries)]

    # ------------------------------------------------------------------ plan

    def load_plan(
        self,
        plan: Union[int, str, os.PathLike, None] = None,
        ct: Optional[CT] = None,
        radiation_mode: Optional[str] = None,
        machine=None,
        energy_tolerance: float = 1.0,
        load_dij: bool = False,
        isocenter: Union[str, Sequence[float]] = "auto",
    ) -> dict:
        """Load the steering information, plan and (if consistent) weights of a plan.

        Parameters
        ----------
        plan : int, str or os.PathLike, optional
            The plan number or the path of one of its files in the importer's folder (e.g.
            ``.../S107.pln``); optional only if the importer's path names a plan file or
            there is exactly one complete plan.
        ct : CT, optional
            The CT; its patient position is used. Loaded from the importer otherwise.
        radiation_mode : str, optional
            ``"photons"``, ``"protons"``, ...; assumed from the stf energies (photons up to
            25, else protons) by default.
        machine : str or Machine, optional
            Machine, ``"Generic"`` by default. Particle energies are snapped to its energies.
        energy_tolerance : float
            Largest accepted difference to a machine energy for particles.
        load_dij : bool
            Also load the dose influence matrix (see :meth:`load_dij`); large.
        isocenter : {"auto", "pln", "dij"} or sequence of float
            The isocenter of the beams, in world (LPS, mm) coordinates if a vector. KonRad
            may compute a ``.dij`` around another point than the target point of the ``.pln``
            (often the world origin). ``"pln"`` uses the target point of the ``.pln``;
            ``"dij"`` the point estimated from the ``.dij`` files (seconds over a network
            share; error without ``.dij``); ``"auto"`` (default) the estimate if the plan has
            ``.dij`` files for its fields, snapped to the target point or the world origin when
            within 2 mm, with a warning if it differs from the target point; an unreliable
            estimate (rms above 3 mm) keeps the target point.

        Returns
        -------
        dict
            ``stf``, ``pln`` (its doses are total-course doses, as the ``.cst`` gives
            them), ``weights`` (``None`` if the bwf is missing or inconsistent with
            the stf), ``result`` (``PlanResult`` with the weights as fluence, or ``None``),
            ``info`` (the raw parsed pln, notes and the ``isocenter`` choice) and, with
            ``load_dij``, ``dij``.

        Fields without ``.stf`` and ``.bwf`` rows are steered by their ``.dij`` header; such a
        plan has no weights.
        """
        key = self._resolve_plan(plan)
        files = self._plan_files(key)
        pln = self._pln(files)
        offset, position = self._frame()
        if ct is not None and ct.dicom_info is not None and ct.dicom_info.patient_position:
            position = ct.dicom_info.patient_position
        cst = self._cst_of(files.get("cst"))
        fallback = self._fallback_isocenter(files)
        ct_image = None
        if files["dij"] and not (isinstance(isocenter, str) and isocenter == "pln"):
            ct = ct if ct is not None else self._ct if self._ct is not None else self.load_ct()
            ct_image = ct.cube_hu
        imported = import_plan(
            files,
            pln,
            offset=offset,
            patient_position=position,
            radiation_mode=radiation_mode,
            machine=machine,
            energy_tolerance=energy_tolerance,
            isocenter_fallback=fallback,
            isocenter=isocenter,
            ct_image=ct_image,
            dij_header=lambda path: self._cached(read_dij_header, path),
            cache=self._isocenter_cache.setdefault(key, {}),
            label=f"plan {key}",
            prescribed_dose=prescribed_dose_of(cst),
            donors={
                other: other_files["stf"]
                for other, other_files in self._patient()["plans"].items()
                if other != key and other_files.get("stf")
            },
        )
        if load_dij:
            imported["dij"] = self._dij_of(files, imported, ct)
        return imported

    def _dij_of(self, files: dict, imported: dict, ct: Optional[CT]) -> Dij:
        ct = ct if ct is not None else self._ct if self._ct is not None else self.load_ct()
        return build_dij(files, imported, Grid.from_sitk_image(ct.cube_hu))

    def load_dij(
        self,
        plan: Union[int, str, os.PathLike, None] = None,
        ct: Optional[CT] = None,
        imported: Optional[dict] = None,
        **plan_kwargs,
    ) -> Dij:
        """Load the dose influence matrix (``S_<n>.dij``) of a plan.

        All fields of the plan need a ``.dij`` (no subsets: the matrix must belong to the
        whole steering information). The columns follow the bixel order of the steering
        information of :meth:`load_plan`, i.e. the order of its weights. The matrix is on the
        CT grid (also the dose grid; the files must have its dimensions) and holds the dose
        per fraction: the values of the files (Gy per unit weight for the whole course) divided
        by the number of fractions of the plan. The ``.bwf`` weights as fluence thus give the
        total dose of KonRad.

        A whole plan takes GBs of memory (about 8 bytes per stored entry, twice while building).

        Parameters
        ----------
        plan : int, str or os.PathLike, optional
            The plan, see :meth:`load_plan`.
        ct : CT, optional
            The CT; loaded if omitted.
        imported : dict, optional
            The result of :meth:`load_plan` of this plan, to avoid importing it again.
        **plan_kwargs
            ``radiation_mode``, ``machine``, ``energy_tolerance`` and ``isocenter`` of
            :meth:`load_plan`.

        Raises
        ------
        ValueError
            If a field has no ``.dij``, a ``.dij`` differs from the CT grid or does not
            match the beamlets of the steering information.
        """
        key = self._resolve_plan(plan)
        files = self._plan_files(key)
        if imported is None:
            imported = self.load_plan(key, ct=ct, **plan_kwargs)
        return self._dij_of(files, imported, ct)

    def _fallback_isocenter(self, files: dict) -> Optional[np.ndarray]:
        try:
            return self._plan_cube_context(files)[1]
        except (ValueError, KeyError, FileNotFoundError, OSError):
            return None

    # ------------------------------------------------------------------ dose

    def load_dose(
        self,
        plan: Union[int, str, os.PathLike, None] = None,
        kind: str = "dc",
        ct: Optional[CT] = None,
        grid: str = "ct",
    ) -> Optional[sitk.Image]:
        """Load a dose of a plan, by default resampled onto the CT grid.

        Parameters
        ----------
        plan : int, str or os.PathLike, optional
            The plan number or the path of one of its files (see :meth:`load_plan`).
        kind : {"dc", "bc_dc", "wc_dc", "dos"}
            The nominal, best-case or worst-case dose cube (``S_<kind>.h5``) or a ``S.hed`` +
            ``S.dos`` pair. ``"dc"`` falls back to the pair if there is no cube.
        ct : CT, optional
            The CT; loaded if omitted.
        grid : {"ct", "own"}
            ``"ct"`` resamples the dose onto the CT grid, ``"own"`` keeps the grid of the
            cube or ``.dos`` file if its axes are those of the CT (any origin, spacing and
            extent), see :meth:`~pyRadPlan.io.dicom.DicomImporter.load_dose`.

        Returns
        -------
        sitk.Image or None
            The dose in Gy on the grid chosen, ``None`` if the plan has no such dose.
        """
        if kind not in _DOSE_KINDS:
            raise ValueError(f"Unknown dose kind {kind!r}; use one of {_DOSE_KINDS}.")
        files = self._plan_files(self._resolve_plan(plan))
        if kind == "dos" or (kind == "dc" and not files.get("dc_h5")):
            dose = self._dose_from_dos(files)
        else:
            dose = self._dose_from_cube(files, f"{kind}_h5")
        if dose is None:
            return None
        if ct is None:
            ct = self._ct if self._ct is not None else self.load_ct()
        return _place_dose(dose, ct, grid)

    def load_dose_file(
        self, path: Union[str, os.PathLike], ct: Optional[CT] = None, grid: str = "ct"
    ) -> sitk.Image:
        """Load a dose file, by default resampled onto the CT grid.

        Parameters
        ----------
        path : str or os.PathLike
            A dose cube (``S_dc.h5``, ``S_bc_dc.h5`` or ``S_wc_dc.h5``) of a plan of the
            selected patient, or a ``.dos`` file with its header ``.hed`` (same name, same
            folder, matched case-insensitively) in any folder; the header must not describe a
            CT. A ``.dos`` is placed in the frame of the selected CT series; in a folder
            without Voxelplan patients (only a dose and its header) it has no frame offset,
            as for a patient without a CT series.
        ct : CT, optional
            The CT; loaded if omitted.
        grid : {"ct", "own"}
            ``"ct"`` resamples the dose onto the CT grid, ``"own"`` keeps the grid of the file
            if its axes are those of the CT, see :meth:`load_dose`.

        Returns
        -------
        sitk.Image
            The dose in Gy on the grid chosen.

        Raises
        ------
        ValueError
            If the file is neither of the above, or the header of a ``.dos`` is missing or
            describes a CT.
        """
        path = os.fspath(path)
        owner = self._dose_cube_owner(path)
        if owner is not None:
            dose = self._dose_from_cube(*owner)
        elif path.lower().endswith(".dos"):
            dose = self._dose_from_dos_file(path)
        else:
            raise ValueError(
                f"{path!r} is neither a dose cube (_dc.h5, _bc_dc.h5, _wc_dc.h5) of a plan in "
                f"{self._folder} nor a .dos file."
            )
        if ct is None:
            ct = self._ct if self._ct is not None else self.load_ct()
        return _place_dose(dose, ct, grid)

    def _dose_cube_owner(self, path: str) -> Optional[tuple[dict, str]]:
        if not self.list_patients():
            return None
        target = _norm_path(path)
        for files in self._patient()["plans"].values():
            for key in _DOSE_CUBES:
                if files.get(key) and _norm_path(files[key]) == target:
                    return files, key
        return None

    def _dose_from_cube(self, files: dict, key: str) -> Optional[sitk.Image]:
        if not files.get(key):
            return None
        cube, cube_attrs = read_plan_cube(files, key)
        _, iso, offset = self._plan_cube_context(files, cube_attrs)
        return geo.plan_cube_image(cube.astype(np.float32), cube_attrs, iso, offset)

    def _dos_image(self, path: str, hed: dict) -> sitk.Image:
        offset = self._frame()[0] if self.list_patients() else np.zeros(3)
        return geo.ct_image(read_raw_cube(path, hed), hed, offset)

    def _dose_from_dos(self, files: dict) -> Optional[sitk.Image]:
        if not (files.get("hed") and files.get("dos")):
            return None
        hed = self._cached(read_hed, files["hed"])
        if str(hed.get("modality", "")).lower() != "dose":
            return None
        return self._dos_image(files["dos"], hed)

    def _dose_from_dos_file(self, path: str) -> sitk.Image:
        header = dose_header(path)
        if header is None:
            stem = os.path.splitext(os.path.basename(path))[0]
            raise ValueError(f"The header {stem}.hed of {os.path.basename(path)} was not found.")
        hed = self._cached(read_hed, header)
        if str(hed.get("modality", "")).lower() == "ct":
            raise ValueError(f"{os.path.basename(header)} describes a CT, not a dose.")
        return self._dos_image(path, hed)

    def load_reference_dvh(
        self, plan: Union[int, str, os.PathLike, None] = None
    ) -> Optional[dict]:
        """Read the reference DVH (``S.dvh``) of a plan: ``names``, ``dose`` and ``volume``."""
        files = self._plan_files(self._resolve_plan(plan))
        return read_dvh(files["dvh"]) if files.get("dvh") else None

    # ------------------------------------------------------------------ bulk

    def load_data(self, plan: Union[int, str, os.PathLike, None] = None) -> dict:
        """Load CT, structures and, for a plan, ``stf``, ``pln``, ``result`` and ``dose``.

        The plan is the given one, the one named by the path, or the only complete plan.
        A plan that cannot be imported only produces a warning.
        """
        data: dict = {}
        key = self._select_plan_for_data(plan)
        with self.progress("Importing", total=3) as step:
            ct = self.load_ct()
            data["ct"] = ct
            step.advance()
            cst = self.load_cst(ct, plan=key)
            if cst is not None:
                data["cst"] = cst
            step.advance()
            if key is not None:
                self._load_plan_data(data, key, ct)
            step.advance()
        return data

    def _select_plan_for_data(self, plan) -> Optional[str]:
        if plan is not None:
            _ = self._plan_files(plan)
            return self._plan_number(plan)
        self._patient()
        if self._default_plan is not None:
            return self._default_plan
        complete = [p["plan"] for p in self.list_plans() if p["complete"]]
        return complete[0] if len(complete) == 1 else None

    def _load_plan_data(self, data: dict, key: str, ct: CT) -> None:
        try:
            plan = self.load_plan(key, ct=ct)
        except Exception as exc:  # noqa: BLE001 - the plan must not break the rest
            warnings.warn(f"Could not import plan {key}: {exc}", stacklevel=3)
        else:
            data["stf"], data["pln"] = plan["stf"], plan["pln"]
            if plan["result"] is not None:
                data["result"] = plan["result"]
        try:
            dose = self.load_dose(key, ct=ct)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not import the dose of plan {key}: {exc}", stacklevel=3)
        else:
            if dose is not None:
                data["dose"] = dose
