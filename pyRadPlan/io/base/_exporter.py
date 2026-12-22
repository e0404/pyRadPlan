"""Abstract base class for all pyRadPlan exporters."""

import os
from abc import ABC, abstractmethod
from typing import ClassVar, Optional, Union

import SimpleITK as sitk

from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import PlanResult

#: Entry of :attr:`BaseExporter.supports` for exporters that store any named object.
ANY_OBJECT = "*"

#: Grids the doses of a result can be exported on: the grid they are stored on (``"dose"``,
#: the dose grid of a plan result) or the CT grid (``"ct"``).
EXPORT_GRIDS = ("dose", "ct")


def check_export_grid(grid: str) -> str:
    """Return *grid* if it is one of :data:`EXPORT_GRIDS`, else raise a :class:`ValueError`."""
    if grid not in EXPORT_GRIDS:
        raise ValueError(f"grid must be one of {EXPORT_GRIDS}, not {grid!r}.")
    return grid


class BaseExporter(ABC):
    """
    Abstract interface for all exporters.

    An exporter is bound to a single target (a file or a folder) and writes the
    provided pyRadPlan objects to that target.

    Attributes
    ----------
    format : str
        Short format key used to register and look up the exporter (e.g. ``"mat"``).
    name : str
        Human-readable name of the exporter.
    extensions : tuple of str
        File extensions handled by this exporter (lower case, with dot).
    container : bool
        True if the format stores multiple objects in a single file (e.g. ``.mat``);
        False for directory-based formats (e.g. DICOM).
    supports : frozenset of str
        Names of the objects :meth:`save` writes (``"ct"``, ``"cst"``, ``"dose"``, ``"pln"``,
        ``"stf"``, ``"dij"``, ``"result"``, ``"weights"``, ...), or :data:`ANY_OBJECT` (the
        default) for exporters that receive any named object. :func:`pyRadPlan.io.save_data`
        passes only the declared objects and warns about the others.

    Notes
    -----
    Exporters that write the doses of a ``result`` (DICOM, NIfTI, NRRD, MetaImage, NumPy) take
    the option ``grid`` (``exporter_options={"grid": "ct"}``): ``"dose"`` (default) writes
    each dose on the grid it is stored on, the dose grid of a plan result, ``"ct"`` on the CT
    grid of the result (:meth:`~pyRadPlan.result.PlanResult.ct_quantity`). A result stored on the
    CT grid, or whose CT grid is unknown, is written as it is either way. Doses passed
    as an image (``dose=``) are written on the grid of the image.
    """

    format: ClassVar[Optional[str]] = None
    name: ClassVar[str] = "Base Exporter"
    extensions: ClassVar[tuple[str, ...]] = ()
    container: ClassVar[bool] = True
    supports: ClassVar[frozenset[str]] = frozenset({ANY_OBJECT})
    #: Grid of the doses of a result, see :data:`EXPORT_GRIDS`.
    grid: str = "dose"

    def __init__(self, path: Union[str, os.PathLike]):
        self.path = os.fspath(path)

    @staticmethod
    def resolve_dose(
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        grid: str = "dose",
    ) -> Optional[sitk.Image]:
        """Return the dose to write, falling back to the physical dose of *result*.

        Used by formats that store a single dose image rather than a full result,
        so that passing ``result=`` does not silently write nothing. *grid* selects the
        grid of the result's dose (``"dose"``: as stored, ``"ct"``: on the CT grid).
        """
        check_export_grid(grid)
        if dose is not None:
            return dose
        if result is not None and "physical_dose" in result:
            if grid == "ct":
                return result.ct_quantity("physical_dose").values
            return result["physical_dose"].values
        return None

    @abstractmethod
    def save(
        self,
        *,
        ct: Optional[CT] = None,
        cst: Optional[StructureSet] = None,
        dose: Optional[sitk.Image] = None,
        result: Optional[PlanResult] = None,
        **extra,
    ) -> None:
        """
        Write the provided objects to the target.

        Parameters
        ----------
        ct : CT, optional
            The CT to export.
        cst : StructureSet, optional
            The StructureSet to export.
        dose : sitk.Image, optional
            A dose distribution to export.
        result : PlanResult, optional
            A plan result to export. Exporters that cannot store a full result
            ignore it (a bare dose can be passed via *dose* instead).
        **extra
            Additional named objects an exporter may understand.
        """
