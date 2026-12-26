"""Putting the structures and the quantity of an analysis on one grid."""

from typing import Any, Literal, Optional

import SimpleITK as sitk

from pyRadPlan.core import grid_of_image, same_grid
from pyRadPlan.cst import StructureSet
from pyRadPlan.result import QuantityDistribution

#: Which grid an analysis of a quantity with a structure set runs on.
AnalysisGrid = Literal["dose", "ct"]


def quantity_image(quantity: Any) -> Optional[sitk.Image]:
    """Return the image of a quantity that has a geometry, ``None`` for arrays and masks."""
    if isinstance(quantity, QuantityDistribution):
        quantity = quantity.values
    return quantity if isinstance(quantity, sitk.Image) else None


def structures_and_quantity_on_grid(
    cst: StructureSet, quantity: Any, grid: AnalysisGrid = "dose"
) -> tuple[StructureSet, Any]:
    """
    Bring a structure set and a quantity to one grid.

    A plan result stores its quantities on the dose grid, whereas the structures lie on the grid
    of the CT. ``grid="dose"`` analyses on the grid of the quantity: the structures are
    resampled onto it (``cst.on_grid(grid, apply_overlap=False)``: the full structures with
    nearest-neighbor sampling, without the overlap handling of the optimization). ``grid="ct"``
    analyses on the grid of the CT: the quantity is resampled onto it (linear interpolation,
    zero outside the quantity's grid), the structures stay as they are.

    Quantities without a geometry (arrays) cannot be moved and are returned with the
    structures unchanged, as are those that already lie on the grid of the CT.

    Parameters
    ----------
    cst : StructureSet
        The structure set, on the grid of its CT.
    quantity : QuantityDistribution, sitk.Image or array
        The quantity to analyse.
    grid : {"dose", "ct"}, default "dose"
        The grid to analyse on.

    Returns
    -------
    tuple of StructureSet and the quantity
        The structures and the quantity on one grid.

    Raises
    ------
    ValueError
        If *grid* is neither ``"dose"`` nor ``"ct"``.
    """
    if grid not in ("dose", "ct"):
        raise ValueError(f"grid must be 'dose' or 'ct', not {grid!r}.")
    image = quantity_image(quantity)
    if image is None or image.GetDimension() != 3:
        return cst, quantity
    ct_image = cst.ct_image.cube_hu
    if same_grid(image, ct_image):
        return cst, quantity
    if grid == "dose":
        return cst.on_grid(grid_of_image(image), apply_overlap=False), quantity
    target = grid_of_image(ct_image)
    if isinstance(quantity, QuantityDistribution):
        return cst, quantity.resample_to_grid(target)
    from pyRadPlan.core.resample import resample_image  # noqa: PLC0415

    return cst, resample_image(
        image, interpolator=sitk.sitkLinear, target_grid=target, extrapolate=0
    )
