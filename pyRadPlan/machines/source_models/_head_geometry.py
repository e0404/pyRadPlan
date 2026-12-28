"""Geometry of the treatment head and of the collimators of a beam."""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, ValidationInfo, field_validator

from .._common import MachineDataModel, as_scalar, as_vector, is_empty


def check_collimator_planes(planes: Any) -> np.ndarray:
    """
    Normalize collimator planes to ``[top, bottom]``.

    Parameters
    ----------
    planes : array_like
        Distance [mm] from the source of a thin edge, or ``[top, bottom]`` of a thick focused
        edge.

    Returns
    -------
    numpy.ndarray, shape (2,)
        Equal entries for a thin edge.

    Raises
    ------
    ValueError
        Unless one or two increasing positive distances are given.
    """
    message = (
        "Collimator planes must be one distance [mm] or two increasing distances "
        "[top bottom] from the source."
    )
    try:
        values = as_vector(planes)
    except ValueError:
        raise ValueError(message) from None
    if values.size not in (1, 2) or np.any(values <= 0) or values[0] > values[-1]:
        raise ValueError(message)
    return values[[0, -1]]


class HeadGeometry(MachineDataModel):
    """
    Distances [mm] of the components of the treatment head from the target.

    Attributes
    ----------
    flattening_filter : float, optional
        Lower face of the flattening filter.
    monitor_chamber, accessory_slot : float, optional
        Planes of the monitor chamber and the accessory slot.
    jaws_x, jaws_y, mlc : numpy.ndarray, shape (2,), optional
        ``[top, bottom]`` faces of the collimators; one distance gives a thin edge. ``None`` if
        the machine has no such collimator.
    mlc_edge_blur_fwhm : numpy.ndarray, shape (2,)
        Gaussian blur FWHM [mm at the isocenter] of the beamlet edges caused by the shape of
        the leaves, ``[x (leaf ends), y (leaf sides)]``; a scalar applies to both.
    provenance : str
        Where the values come from.
    """

    flattening_filter: Optional[float] = None
    monitor_chamber: Optional[float] = None
    jaws_x: Optional[NDArray[Shape["2"], np.float64]] = None
    jaws_y: Optional[NDArray[Shape["2"], np.float64]] = None
    mlc: Optional[NDArray[Shape["2"], np.float64]] = None
    accessory_slot: Optional[float] = None
    mlc_edge_blur_fwhm: NDArray[Shape["2"], np.float64] = Field(
        default_factory=lambda: np.zeros(2), alias="mlcEdgeBlurFWHM"
    )
    provenance: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _default_if_empty(cls, value: Any, info: ValidationInfo) -> Any:
        if is_empty(value):
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return value

    @field_validator("flattening_filter", "monitor_chamber", "accessory_slot", mode="before")
    @classmethod
    def _plane(cls, value: Any) -> Any:
        value = as_scalar(value)
        if value is not None and value < 0:
            raise ValueError("Distances of the head geometry must be non-negative [mm].")
        return value

    @field_validator("jaws_x", "jaws_y", "mlc", mode="before")
    @classmethod
    def _collimator(cls, value: Any) -> Any:
        return None if is_empty(value) else check_collimator_planes(value)

    @field_validator("mlc_edge_blur_fwhm", mode="before")
    @classmethod
    def _blur(cls, value: Any) -> Any:
        if is_empty(value):
            return None
        blur = as_vector(value)
        if blur.size not in (1, 2) or np.any(blur < 0):
            raise ValueError("mlcEdgeBlurFWHM must hold one or two non-negative widths [mm].")
        return blur[[0, -1]]


@dataclass(frozen=True, eq=False)
class CollimatorAperture:
    """
    Opening of one collimator.

    Attributes
    ----------
    planes : numpy.ndarray, shape (2,)
        ``[top, bottom]`` distances [mm] from the source.
    x, y : numpy.ndarray, shape (2,), optional
        Opening ``[lower, upper]`` [mm] at the isocenter, focused to the target; ``None`` if
        the collimator does not bound the axis.
    """

    planes: np.ndarray
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "planes", check_collimator_planes(self.planes))
        for axis in ("x", "y"):
            opening = getattr(self, axis)
            if opening is None or is_empty(opening):
                object.__setattr__(self, axis, None)
                continue
            opening = as_vector(opening)
            if opening.size != 2:
                raise ValueError("A collimator opening needs two edges [mm].")
            object.__setattr__(self, axis, opening)


@dataclass(frozen=True, eq=False)
class BeamGeometry:
    """
    Distances of a beam line needed by the source models.

    Parameters
    ----------
    sad : float
        Source to axis distance [mm].
    scd : float, optional
        Source to collimator distance [mm], used if the head geometry has no MLC.
    head_geometry : HeadGeometry or dict, optional
        Geometry of the treatment head.
    """

    sad: float
    scd: Optional[float] = None
    head_geometry: Optional[HeadGeometry] = None

    def __post_init__(self) -> None:
        sad = as_scalar(self.sad)
        if sad is None or sad <= 0:
            raise ValueError("The source to axis distance SAD must be positive [mm].")
        head = self.head_geometry
        if head is None or is_empty(head):
            head = HeadGeometry()
        elif not isinstance(head, HeadGeometry):
            head = HeadGeometry.model_validate(head)
        object.__setattr__(self, "sad", sad)
        object.__setattr__(self, "scd", as_scalar(self.scd))
        object.__setattr__(self, "head_geometry", head)

    def beamlet_collimator_planes(self) -> np.ndarray:
        """
        ``[top, bottom]`` distances [mm] of the collimator that shapes the beamlets.

        The MLC leaf stack of the head geometry if given, else a thin edge at the SCD. The jaws
        only shape the outer edges of a field, which a beamlet does not know.
        """
        planes = self.head_geometry.mlc
        if planes is None:
            planes = self.scd
        if planes is None:
            raise ValueError(
                "The machine needs an SCD or headGeometry.mlc for the collimator of the beamlets."
            )
        return check_collimator_planes(planes)

    def beamlet_edge_blur_fwhm(self) -> np.ndarray:
        """
        Gaussian blur FWHM ``[x, y]`` [mm at the isocenter] of the beamlet edges.

        It approximates the transmission ramp across rounded leaf ends, which a focused edge
        lacks, and is added in quadrature to the projected focal spot.
        """
        return self.head_geometry.mlc_edge_blur_fwhm.copy()

    def rectangular_field_apertures(self, x_range: Any, y_range: Any) -> list[CollimatorAperture]:
        """
        Build the collimator openings of a rectangular field.

        Parameters
        ----------
        x_range : array_like
            Field edges ``[x1, x2]`` [mm] at the isocenter (direction of leaf motion).
        y_range : array_like
            Field edges ``[y1, y2]`` [mm] at the isocenter.

        Returns
        -------
        list of CollimatorAperture
            The MLC bounds both axes, the jaws their own. Without any of them a thin
            collimator at the SCD bounds both.
        """
        head = self.head_geometry
        collimators = (
            (head.mlc, x_range, y_range),
            (head.jaws_x, x_range, None),
            (head.jaws_y, None, y_range),
        )
        apertures = [
            CollimatorAperture(planes, x, y) for planes, x, y in collimators if planes is not None
        ]
        if not apertures:
            apertures = [CollimatorAperture(self.beamlet_collimator_planes(), x_range, y_range)]
        return apertures
