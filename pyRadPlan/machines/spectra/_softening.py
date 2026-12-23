"""Off-axis softening models of fluence spectra."""

from typing import Annotated, Literal, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, ValidationInfo, field_validator, model_validator

from pyRadPlan.core import PyRadPlanBaseModel

from .._common import as_scalar, as_vector, is_empty, warn_unknown_fields


class _SofteningModel(PyRadPlanBaseModel):
    @model_validator(mode="before")
    @classmethod
    def _warn_unknown_fields(cls, data):
        return warn_unknown_fields(cls, data)

    @model_validator(mode="after")
    def _keep_type(self):
        # a dump with exclude_unset must keep the union discriminator
        self.__pydantic_fields_set__.add("type")
        return self

    # not "*": the discriminator field type must not have a before validator
    @field_validator(
        "material", "coefficients", "exponent", "max_angle", mode="before", check_fields=False
    )
    @classmethod
    def _default_if_empty(cls, value, info: ValidationInfo):
        field = cls.model_fields[info.field_name]
        if is_empty(value) and not field.is_required():
            return field.get_default(call_default_factory=True)
        return value


class NoSoftening(_SofteningModel):
    """No off-axis variation."""

    type: Literal["none"] = "none"


class HvlSoftening(_SofteningModel):
    """
    Half-value layer softening of Fippel et al (2003), equations 15 to 21.

    The energies of the central axis spectrum are scaled by
    ``s(theta) = (<mu(theta)>/<mu(0)>)^(-1/exponent)``, where the ratio of the mean
    attenuation coefficients of water is a polynomial in theta [deg] with ``coefficients``
    (lowest order first) and theta is limited to ``max_angle`` [deg].

    References
    ----------
    Fippel et al, Med. Phys. 30, 301 (2003).
    """

    type: Literal["hvl"] = "hvl"

    coefficients: NDArray[Shape["1-*"], np.float64] = Field(
        default_factory=lambda: np.array([1, 0.00181, 0.00202, -0.0000942])
    )
    exponent: float = 0.45
    max_angle: float = 15.0

    @field_validator("coefficients", mode="before")
    @classmethod
    def _vector(cls, value):
        return as_vector(value)

    @field_validator("exponent", "max_angle", mode="before")
    @classmethod
    def _scalar(cls, value):
        return as_scalar(value)


class FilterSoftening(_SofteningModel):
    """
    Filtration of the central axis spectrum by an effective mass thickness.

    ``p(E, r) = p(E, 0) exp(-mu(E) t(r))`` with the mass thickness t [g/cm^2] of
    ``material`` given on the radial knots ``radius`` [mm] (starting at 0, in the plane at the
    reference distance), interpolated linearly and held constant beyond the last knot.
    ``mass_thickness`` is zero on the central axis; negative values soften.

    References
    ----------
    Ali, Rogers, Phys. Med. Biol. 57, 31 (2012).
    """

    type: Literal["filter"] = "filter"

    material: Literal["aluminium", "tungsten"] = "aluminium"
    radius: NDArray[Shape["*"], np.float64]
    mass_thickness: NDArray[Shape["*"], np.float64]

    @field_validator("radius", "mass_thickness", mode="before")
    @classmethod
    def _vector(cls, value):
        return as_vector(value)

    @model_validator(mode="after")
    def _check_knots(self) -> "FilterSoftening":
        radius, thickness = self.radius, self.mass_thickness
        if not (
            radius.size >= 2
            and thickness.size == radius.size
            and radius[0] == 0
            and np.all(np.diff(radius) > 0)
            and thickness[0] == 0
        ):
            raise ValueError(
                "The 'filter' off-axis softening model needs at least two increasing radii "
                "[mm] starting at 0 and one finite mass thickness [g/cm^2] per radius, zero "
                "on the central axis."
            )
        return self


OffAxisSoftening = Annotated[
    Union[NoSoftening, HvlSoftening, FilterSoftening], Field(discriminator="type")
]
