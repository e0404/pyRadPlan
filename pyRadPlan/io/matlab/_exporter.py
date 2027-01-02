"""Exporter for matRad-style MATLAB ``.mat`` files."""

from typing import ClassVar, Optional

import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import grid_of_image, same_grid
from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import PlanResult, QuantityDistribution, validate_result

from ..base import ANY_OBJECT, BaseExporter
from . import _matfile


def _dose_to_matrad_cube(dose: sitk.Image, ct: Optional[CT] = None) -> np.ndarray:
    """Convert a dose SimpleITK image to a matRad cube (y, x, z), on the CT grid if given."""
    if ct is not None:
        grid = grid_of_image(ct.cube_hu)
        if not same_grid(dose, grid):
            dose = (
                QuantityDistribution.model_validate({"values": dose}).resample_to_grid(grid).values
            )
    # SimpleITK array is (z, y, x); matRad expects (y, x, z).
    return np.transpose(sitk.GetArrayFromImage(dose), (1, 2, 0))


class MatlabExporter(BaseExporter):
    """Exporter that writes pyRadPlan objects into a single matRad ``.mat`` file."""

    format: ClassVar[str] = "mat"
    name: ClassVar[str] = "MATLAB Exporter"
    extensions: ClassVar[tuple[str, ...]] = (".mat",)
    container: ClassVar[bool] = True
    supports: ClassVar[frozenset[str]] = frozenset({ANY_OBJECT})

    def save(
        self,
        *,
        ct: Optional[CT] = None,
        cst: Optional[StructureSet] = None,
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        **extra,
    ) -> None:
        mdict = {}

        if ct is not None:
            mdict["ct"] = ct.to_matrad(context="mat-file")

        if cst is not None:
            mdict["cst"] = cst.to_matrad(context="mat-file")

        # matRad stores the result under "resultGUI"; a full result wins over a bare dose.
        # matRad cubes carry no geometry and are read on the CT grid: a result or dose stored on
        # another grid is resampled onto the grid of the CT given (a result else onto its own).
        if result is not None:
            ct_grid = None if ct is None else grid_of_image(ct.cube_hu)
            mdict["resultGUI"] = validate_result(result).to_matrad(
                context="mat-file", stf=extra.get("stf"), grid=ct_grid
            )
        elif dose is not None:
            mdict["resultGUI"] = {"physicalDose": _dose_to_matrad_cube(dose, ct)}

        for key, value in extra.items():
            if value is None:
                continue
            if hasattr(value, "to_matrad"):
                mdict[key] = value.to_matrad(context="mat-file")
            else:
                mdict[key] = value

        if not mdict:
            raise ValueError("Nothing to export: no ct, cst, dose, result or extra data provided.")

        _matfile.save(self.path, mdict)
