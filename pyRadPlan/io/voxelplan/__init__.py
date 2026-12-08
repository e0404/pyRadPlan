"""Import of DKFZ Voxelplan / KonRad data (CT series, contours, plans, doses)."""

from .._factory import register_importer
from ._importer import VoxelplanImporter
from ._isocenter import dij_isocenter
from ._scan import list_patients

register_importer(VoxelplanImporter)

__all__ = ["VoxelplanImporter", "dij_isocenter", "list_patients"]
