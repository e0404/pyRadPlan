"""Exporter for the NumPy ``.npz`` backend."""

import json
from typing import ClassVar, Literal, Optional

import numpy as np
import SimpleITK as sitk

from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import PlanResult

from ..base import BaseExporter, check_export_grid
from ._serialize import FORMAT_VERSION, image_to_array_geom


class NpzExporter(BaseExporter):
    """Exporter writing CT, StructureSet and dose into a single ``.npz`` archive.

    Parameters
    ----------
    path : str or os.PathLike
        Target file.
    grid : {"dose", "ct"}, default "dose"
        The grid of the dose of a ``result``: the grid it is stored on (the dose grid of a plan
        result) or the CT grid. Ignored for a ``dose`` image, written as it is.
    """

    format: ClassVar[str] = "npz"
    name: ClassVar[str] = "NumPy Exporter"
    extensions: ClassVar[tuple[str, ...]] = (".npz",)
    container: ClassVar[bool] = True
    supports: ClassVar[frozenset[str]] = frozenset({"ct", "cst", "dose"})

    def __init__(self, path, grid: Literal["dose", "ct"] = "dose"):
        super().__init__(path)
        self.grid = check_export_grid(grid)

    def save(
        self,
        *,
        ct: Optional[CT] = None,
        cst: Optional[StructureSet] = None,
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        **extra,
    ) -> None:
        # The archive stores a single dose cube, not a full result.
        dose = self.resolve_dose(dose, result, self.grid)
        if ct is None and cst is None and dose is None:
            raise ValueError("Nothing to export: provide at least one of ct, cst, dose.")

        # A StructureSet needs its CT to be reconstructed, so keep the file self-contained.
        if cst is not None and ct is None:
            ct = cst.ct_image

        arrays: dict = {}
        meta: dict = {"format_version": FORMAT_VERSION, "contents": []}

        if ct is not None:
            array, geom = image_to_array_geom(ct.cube_hu)
            arrays["ct_cube"] = array
            meta["ct"] = {"array": "ct_cube", **geom}
            meta["contents"].append("ct")

        if dose is not None:
            array, geom = image_to_array_geom(dose)
            arrays["dose_cube"] = array
            meta["dose"] = {"array": "dose_cube", **geom}
            meta["contents"].append("dose")

        if cst is not None:
            voi_meta = []
            for i, voi in enumerate(cst.vois):
                key = f"cst_voi{i}_indices"
                arrays[key] = np.asarray(voi.indices_numpy, dtype=np.int64)
                voi_meta.append(
                    {
                        "name": voi.name,
                        "voi_type": voi.voi_type,
                        "alpha_x": voi.tissue_properties.alpha_x,
                        "beta_x": voi.tissue_properties.beta_x,
                        "tissue_properties": voi.tissue_properties.model_dump(),
                        "overlap_priority": voi.overlap_priority,
                        "overlap_handling": voi.overlap_handling,
                        "visible": voi.visible,
                        "color": list(voi.color),
                        "indices_array": key,
                    }
                )
            meta["cst"] = {"vois": voi_meta}
            meta["contents"].append("cst")

        np.savez_compressed(self.path, meta=np.array(json.dumps(meta)), **arrays)
