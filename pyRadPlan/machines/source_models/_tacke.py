"""Single-source photon model of Tacke et al."""

from typing import Any, ClassVar, Literal, Optional, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, field_validator, model_validator

from ..spectra import BinnedSpectrum, FluenceSpectrum
from .._common import as_scalar, as_vector, is_empty
from ._base import (
    BoundSourceModel,
    OutputCorrection,
    SpectrumReference,
    VirtualSourceModel,
    check_distance,
    check_points,
)
from ._context import SourceModelContext
from ._numerics import colon, radial_gaussian_blur

_DEFAULT_PENUMBRA_FWHM = 5.0  # mm at the isocenter, for machines without penumbra
_FWHM_PER_SIGMA = np.sqrt(8 * np.log(2))


class TackeSourceModel(VirtualSourceModel):
    """
    Minimal single-source photon model (``matRad_VirtualSourceModelTacke``).

    A Gaussian focal spot in the target plane emits all photons with one ``"total"`` spectrum.
    Their lateral distribution is a radial table of the planar photon density in a plane below
    the flattening filter; a photon flies along the line from a point of the focal spot through
    a point of the table. Empty parameters are inferred when the model is bound.

    Attributes
    ----------
    focal_spot_fwhm : numpy.ndarray, shape (2,), optional
        FWHM ``[x, y]`` [mm] of the focal spot; a scalar gives a round spot.
    spectrum : str or FluenceSpectrum
        Id of the photon spectrum of the machine, or the spectrum.
    fluence_plane_distance : float, optional
        Distance [mm] of the plane of the fluence table from the target.
    fluence_radius : numpy.ndarray, optional
        Radii [mm] of the table in its plane, increasing from 0.
    fluence : numpy.ndarray, optional
        Relative planar photon density at ``fluence_radius``; zero beyond the table.
    fluence_type : str
        ``"photon"`` for a photon density, ``"dose"`` for a dose-shaped profile, whose spectrum
        is the reference spectrum at every off-axis angle.
    fitted_radius : float, optional
        Radius [mm] in the fluence plane up to which the table was fitted.
    output_correction : OutputCorrection, optional
        Over square fields; takes the role of the head scatter factor.

    References
    ----------
    Tacke et al, Med. Phys. 33, 1125 (2006).
    Tacke et al, Med. Phys. 35, 1634 (2008).
    """

    name: ClassVar[str] = "Tacke single-source photon model"

    type: Literal["tacke"] = "tacke"

    focal_spot_fwhm: Optional[NDArray[Shape["2"], np.float64]] = Field(
        default=None, alias="focalSpotFWHM"
    )
    spectrum: SpectrumReference = "total"
    fluence_plane_distance: Optional[float] = None
    fluence_radius: Optional[NDArray[Shape["*"], np.float64]] = None
    fluence: Optional[NDArray[Shape["*"], np.float64]] = None
    fluence_type: Literal["photon", "dose"] = "photon"
    fitted_radius: Optional[float] = None
    output_correction: Optional[OutputCorrection] = None

    @field_validator("focal_spot_fwhm", mode="before")
    @classmethod
    def _spot(cls, value: Any) -> Any:
        if is_empty(value):
            return None
        spot = as_vector(value)
        if spot.size not in (1, 2) or np.any(spot <= 0):
            raise ValueError("focalSpotFWHM must hold one or two positive widths [mm].")
        return spot[[0, -1]]

    @field_validator("fluence_radius", "fluence", mode="before")
    @classmethod
    def _table(cls, value: Any) -> Any:
        if is_empty(value):
            return None
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError("The fluence table must be numeric.")
        return as_vector(array.reshape(-1))

    @field_validator("fluence_plane_distance", "fitted_radius", mode="before")
    @classmethod
    def _distance(cls, value: Any) -> Any:
        value = as_scalar(value)
        if value is not None and not value > 0:
            raise ValueError("Distances of the Tacke model must be positive [mm].")
        return value

    @model_validator(mode="after")
    def _check_parameters(self) -> "TackeSourceModel":
        table = (self.fluence_plane_distance, self.fluence_radius, self.fluence)
        given = [value is not None for value in table]
        if any(given):
            if not all(given):
                raise ValueError(
                    "The fluence table needs fluencePlaneDistance, fluenceRadius and fluence "
                    "together."
                )
            radius, values = self.fluence_radius, self.fluence
            if not (
                radius.size >= 2
                and values.size == radius.size
                and radius[0] == 0
                and np.all(np.diff(radius) > 0)
                and np.all(values >= 0)
                and values[0] > 0
            ):
                raise ValueError(
                    "The fluence table needs at least two increasing radii [mm] starting at 0 "
                    "and one finite non-negative fluence per radius, positive on the central "
                    "axis."
                )
        if self.output_correction is not None and self.output_correction.field_size is None:
            raise ValueError("The output correction of the Tacke model is over fieldSize.")
        return self

    def bind(self, context: SourceModelContext) -> "BoundTackeSourceModel":
        """Bind to machine data, see :meth:`VirtualSourceModel.bind`."""
        return BoundTackeSourceModel(self, context)


class BoundTackeSourceModel(BoundSourceModel):
    """
    A :class:`TackeSourceModel` bound to a machine.

    Missing parameters are inferred: the fluence from the primary fluence in the isocenter
    plane (``fluence_type="dose"``), the focal spot from the penumbra without the leaf edge
    blur projected back through the beamlet collimator.
    """

    model: TackeSourceModel

    def _complete(self) -> None:
        model = self.model
        context = self.context
        sad = context.geometry.sad
        updates = {}
        notes = []

        if model.fluence is None:
            profile = context.primary_fluence
            if profile is None or profile.ndim != 2 or profile.shape[1] < 2:
                raise ValueError(
                    f"The {model.name} needs a fluence table or a primary fluence of the "
                    "machine to infer it from."
                )
            updates.update(
                fluence_plane_distance=sad,
                fluence_radius=profile[:, 0],
                fluence=profile[:, 1],
                fluence_type="dose",
            )
            notes.append(
                "Its fluence is the primary fluence profile of the pencil beam engine in the "
                "isocenter plane, a dose profile, so the spectrum does not soften off axis."
            )

        if model.focal_spot_fwhm is None:
            planes = context.geometry.beamlet_collimator_planes()
            if planes[-1] >= sad:
                raise ValueError(
                    f"The {model.name} needs focalSpotFWHM or a collimator above the "
                    "isocenter to infer it from the penumbra."
                )
            penumbra = context.penumbra
            if penumbra is None:
                penumbra = _DEFAULT_PENUMBRA_FWHM
                notes.append(f"The machine contains no penumbra, {penumbra:g} mm is assumed.")
            # the penumbra contains the leaf shape blur, which the beamlet edges add again
            blur = context.geometry.beamlet_edge_blur_fwhm()
            if np.any(blur >= penumbra):
                raise ValueError(
                    f"The {model.name} cannot infer its focal spot: the penumbra "
                    f"({penumbra:g} mm FWHM at the isocenter) must exceed the leaf edge blur "
                    f"mlcEdgeBlurFWHM ({blur[0]:g}, {blur[1]:g} mm)."
                )
            spot = np.sqrt(penumbra**2 - blur**2) / np.mean((sad - planes) / planes)
            updates["focal_spot_fwhm"] = spot
            notes.append(
                f"Its focal spot of ({spot[0]:.3g}, {spot[1]:.3g}) mm FWHM is the penumbra "
                f"({penumbra:g} mm FWHM at the isocenter) without the leaf edge blur projected "
                f"back through the collimator at ({planes[0]:g}, {planes[1]:g}) mm."
            )

        # a missing spectrum is reported by get_spectrum, so that engines given a spectrum of
        # their own can still use the model
        spectrum, message = context.resolve_spectrum(model.spectrum)
        if spectrum is not None:
            if spectrum.particle != "photon" or spectrum.component in (
                "extraFocal",
                "contamination",
            ):
                raise ValueError(
                    f"The {model.name} needs a photon spectrum of all photons (component "
                    f"'total'), not a {spectrum.particle} spectrum of component "
                    f"'{spectrum.component}'."
                )
            if message:
                notes.append(message)
            if spectrum.component == "primary":
                notes.append(
                    "Its spectrum holds the primary photons only (component 'primary'), "
                    "without the softer head scatter."
                )
        self._spectrum, self._spectrum_message = spectrum, message

        if updates:
            fields = {name: getattr(model, name) for name in type(model).model_fields}
            self.model = type(model).model_validate({**fields, **updates})
            self.inferred = tuple(sorted(updates))
            notes.insert(
                0,
                f"The {model.name} was inferred from the machine data "
                f"({', '.join(self.inferred)}).",
            )
        self.messages = notes

    @property
    def has_spectrum(self) -> bool:
        """Whether the machine holds the photon spectrum of the model."""
        return self._spectrum is not None

    def get_spectrum(self) -> FluenceSpectrum:
        """Photon spectrum of the model; raises with the reason if there is none."""
        if self._spectrum is None:
            raise ValueError(
                f"The {self.model.name} has no photon spectrum: {self._spectrum_message}"
            )
        return self._spectrum

    def get_binned_spectrum(
        self,
        off_axis_angle: Union[float, Literal["reference"]] = 0.0,
        energy_edges: Optional[Any] = None,
    ) -> BinnedSpectrum:
        """
        Binned photon spectrum, see :meth:`BoundSourceModel.get_binned_spectrum`.

        For ``fluence_type="dose"`` the reference spectrum at every angle.
        """
        if off_axis_angle is None:
            off_axis_angle = 0.0
        if self.model.fluence_type != "dose":
            return super().get_binned_spectrum(off_axis_angle, energy_edges)
        spectrum = self.get_spectrum().get_binned_spectrum("reference", energy_edges)
        if isinstance(off_axis_angle, str):
            return spectrum
        return spectrum.model_copy(update={"off_axis_angle": float(off_axis_angle)})

    def get_edge_penumbra_fwhm(self, collimator_planes: Any, distance: float) -> np.ndarray:
        """
        Geometric penumbra FWHM ``[x, y]`` [mm]: the focal spot projected through an edge.

        Parameters
        ----------
        collimator_planes : array_like
            Distance [mm] of a thin edge, or ``[top, bottom]`` of a thick focused edge, for
            which the mean of both magnifications is used.
        distance : float
            Distance [mm] of the plane.
        """
        planes, distance = self._edge_arguments(collimator_planes, distance)
        return self.model.focal_spot_fwhm * np.mean(np.abs(distance - planes) / planes)

    def get_source_fwhm(self) -> np.ndarray:
        """FWHM ``[x, y]`` [mm] of the focal spot."""
        return self.model.focal_spot_fwhm.copy()

    def _blur_sigma(self, distance: float) -> float:
        """Sigma [mm] of the focal spot blur in the coordinates of the fluence plane."""
        plane = self.model.fluence_plane_distance
        sigma = np.mean(self.model.focal_spot_fwhm) / _FWHM_PER_SIGMA
        return float(sigma * abs(distance - plane) / distance)

    def get_fluence(self, x: Any, y: Any, distance: float) -> np.ndarray:
        """
        Relative planar photon density including the blur by the focal spot.

        The table is projected into the plane and convolved with the focal spot projected
        through the fluence plane; a non-round spot blurs with the mean of its widths.

        Parameters
        ----------
        x, y : array_like
            Coordinates [mm] in the plane, of equal shape.
        distance : float
            Distance [mm] of the plane from the target.

        Returns
        -------
        numpy.ndarray
            In the shape of ``x``.
        """
        distance = check_distance(distance, "distance")
        x, y = check_points(x, y)
        model = self.model
        radius = np.sqrt(x**2 + y**2) * model.fluence_plane_distance / distance
        return radial_gaussian_blur(
            model.fluence_radius, model.fluence, radius, self._blur_sigma(distance)
        )

    def get_fluence_profile(self, distance: float, spacing: float) -> np.ndarray:
        """
        Radial profile of the fluence in the plane at ``distance``.

        Parameters
        ----------
        distance : float
            Distance [mm] of the plane from the target.
        spacing : float
            Largest distance [mm] between the radii.

        Returns
        -------
        numpy.ndarray, shape (n, 2)
            ``[radius, fluence]`` at the projected knots of the table and radii ``spacing``
            apart, up to five sigma of the blur beyond the table.
        """
        distance = check_distance(distance, "distance")
        spacing = check_distance(spacing, "spacing")
        scale = distance / self.model.fluence_plane_distance
        projected = self.model.fluence_radius * scale
        end = projected[-1] + 5 * self._blur_sigma(distance) * scale
        radii = np.union1d(projected, colon(0.0, spacing, end))
        return np.column_stack([radii, self.get_fluence(radii, np.zeros(radii.size), distance)])

    def get_output_correction(self, field_size: Any) -> np.ndarray:
        """
        Output correction factor for square fields.

        Parameters
        ----------
        field_size : array_like
            Sides [mm] of square fields at the isocenter.

        Returns
        -------
        numpy.ndarray
            Interpolated linearly, held constant outside the table; 1 without correction.
        """
        field_size = np.asarray(field_size, dtype=np.float64)
        table = self.model.output_correction
        if table is None:
            return np.ones_like(field_size)
        return np.asarray(np.interp(field_size, table.field_size, table.factor))
