"""Photon model of several Gaussian sources (Fippel et al)."""

from collections.abc import Sequence
from typing import Annotated, Any, ClassVar, Literal, Optional, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Discriminator, Field, Tag, field_validator, model_validator
from scipy.special import erfc

from ..spectra import FluenceSpectrum
from .._common import as_scalar, as_vector, is_empty
from ._base import (
    BoundSourceModel,
    OutputCorrection,
    SourceData,
    SpectrumReference,
    VirtualSourceModel,
    check_distance,
    check_points,
    struct_list,
)
from ._context import SourceModelContext
from ._head_geometry import CollimatorAperture
from ._numerics import colon

_HORN_RADIUS = 100.0  # mm, normalizes the radius of the horn
_AXIS_TOLERANCE = 1e-6  # allowed deviation of an intensity table from 1 on the axis


class _IntensityBase(SourceData):
    """
    Intensity profile of a source over the radius at the isocenter.

    Beyond its end a profile continues in a straight line with its end slope until it reaches
    zero; it is never negative.
    """

    fitted_radius: Optional[float] = None

    @model_validator(mode="before")
    @classmethod
    def _drop_other_form(cls, data: Any) -> Any:
        # a matRad struct holds the fields of both forms, those of the other one empty
        if isinstance(data, dict):
            other = {"radius", "value", "coefficients", "cutoffRadius", "cutoff_radius"}
            other -= set(cls.model_fields) | {f.alias for f in cls.model_fields.values()}
            return {k: v for k, v in data.items() if not (k in other and is_empty(v))}
        return data

    @field_validator("fitted_radius", mode="before")
    @classmethod
    def _fitted(cls, value: Any) -> Any:
        value = as_scalar(value)
        if value is not None and not value > 0:
            raise ValueError("fittedRadius must be a positive distance [mm].")
        return value

    def _end(self) -> tuple[float, float, float]:
        """End radius [mm] of the profile, its value and slope [1/mm] there."""
        raise NotImplementedError

    def _inside(self, radius: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def zero_radius(self) -> float:
        """Radius [mm] from which the continuation of the profile is zero."""
        end_radius, end_value, end_slope = self._end()
        if end_value > 0:
            return end_radius - end_value / end_slope
        return end_radius

    def evaluate(self, isocenter_radius: Any) -> np.ndarray:
        """Intensity at radii [mm] at the isocenter."""
        r = np.abs(np.asarray(isocenter_radius, dtype=np.float64))
        end_radius, end_value, end_slope = self._end()
        value = np.zeros(r.shape)
        inside = r <= end_radius
        value[inside] = self._inside(r[inside])
        if end_value > 0:
            value[~inside] = end_value + end_slope * (r[~inside] - end_radius)
        return np.maximum(value, 0)

    def _check_end(self) -> None:
        _, end_value, end_slope = self._end()
        if end_value > 0 and not end_slope < 0:
            raise ValueError(
                "An intensity profile must fall at its end, where it is not zero, so that its "
                "continuation describes where the beam ends."
            )


class TableIntensity(_IntensityBase):
    """
    Tabulated intensity profile, linear between the nodes.

    Attributes
    ----------
    radius : numpy.ndarray
        Radii [mm] at the isocenter, increasing from 0.
    value : numpy.ndarray
        Intensity at ``radius``, 1 on the central axis.
    fitted_radius : float, optional
        Provenance only.
    """

    form: Literal["table"] = "table"
    radius: NDArray[Shape["*"], np.float64]
    value: NDArray[Shape["*"], np.float64]

    @field_validator("radius", "value", mode="before")
    @classmethod
    def _vector(cls, value: Any) -> Any:
        return as_vector(np.asarray(value).reshape(-1))

    @model_validator(mode="after")
    def _check_table(self) -> "TableIntensity":
        radius, value = self.radius, self.value
        if not (
            radius.size >= 2
            and value.size == radius.size
            and radius[0] == 0
            and np.all(np.diff(radius) > 0)
            and np.all(value >= 0)
            and abs(value[0] - 1) <= _AXIS_TOLERANCE
        ):
            raise ValueError(
                "An intensity table needs at least two increasing radii [mm] starting at 0 "
                "and one finite non-negative value per radius, 1 on the central axis."
            )
        self._check_end()
        return self

    def _end(self):
        slope = (self.value[-1] - self.value[-2]) / (self.radius[-1] - self.radius[-2])
        return float(self.radius[-1]), float(self.value[-1]), float(slope)

    def _inside(self, radius):
        return np.interp(radius, self.radius, self.value)


class HornIntensity(_IntensityBase):
    """
    Horn of Fippel et al: ``F(r) = 1 + rho^2 sum h_k rho^k`` with ``rho = r / 100 mm``.

    Attributes
    ----------
    coefficients : numpy.ndarray
        ``h_0 ... h_(n-1)``.
    cutoff_radius : float
        Radius R [mm] at the isocenter up to which the horn applies.
    fitted_radius : float, optional
        Provenance only.
    """

    form: Literal["horn"] = "horn"
    coefficients: NDArray[Shape["*"], np.float64]
    cutoff_radius: float

    @field_validator("coefficients", mode="before")
    @classmethod
    def _vector(cls, value: Any) -> Any:
        if is_empty(value):
            raise ValueError("The horn needs finite coefficients.")
        return as_vector(np.asarray(value).reshape(-1))

    @field_validator("cutoff_radius", mode="before")
    @classmethod
    def _cutoff(cls, value: Any) -> Any:
        return check_distance(value, "cutoffRadius")

    @model_validator(mode="after")
    def _check_horn(self) -> "HornIntensity":
        self._check_end()
        return self

    def _end(self):
        h = self.coefficients
        rho = self.cutoff_radius / _HORN_RADIUS
        k = np.arange(h.size)
        value = 1 + rho**2 * np.sum(h * rho**k)
        slope = np.sum((k + 2) * h * rho ** (k + 1)) / _HORN_RADIUS
        return float(self.cutoff_radius), float(value), float(slope)

    def _inside(self, radius):
        rho = radius / _HORN_RADIUS
        return 1 + rho**2 * np.polyval(self.coefficients[::-1], rho)


def _intensity_form(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        return str(value.get("form"))
    return getattr(value, "form", None)


IntensityProfile = Annotated[
    Union[Annotated[TableIntensity, Tag("table")], Annotated[HornIntensity, Tag("horn")]],
    Discriminator(_intensity_form),
]


def evaluate_intensity(intensity: Optional[IntensityProfile], isocenter_radius: Any) -> np.ndarray:
    """Intensity of a profile at radii [mm] at the isocenter; 1 without profile."""
    if intensity is None:
        return np.ones(np.shape(isocenter_radius))
    return intensity.evaluate(isocenter_radius)


class PhotonSource(SourceData):
    """
    One Gaussian photon source.

    Attributes
    ----------
    name : str
        ``"primary"``, ``"extraFocal"`` or another label.
    plane_distance : float
        Distance [mm] of the source plane from the target.
    fwhm : numpy.ndarray, shape (2,)
        FWHM ``[x, y]`` [mm] in the source plane; a scalar gives a round source, 0 a point.
    weight : float
        Relative to the primary source, whose weight is 1.
    spectrum : str or FluenceSpectrum
        Id of the photon spectrum of the machine, or the spectrum. Only the primary spectrum
        may vary off axis.
    intensity : TableIntensity or HornIntensity, optional
        Intensity profile at the isocenter, ``None`` for 1.
    """

    name: str = Field(min_length=1)
    plane_distance: float
    fwhm: NDArray[Shape["2"], np.float64]
    weight: float
    spectrum: SpectrumReference
    intensity: Optional[IntensityProfile] = None

    @field_validator("plane_distance", mode="before")
    @classmethod
    def _plane(cls, value: Any) -> Any:
        value = as_scalar(value)
        if value is not None and value < 0:
            raise ValueError("The planeDistance of a photon source must be non-negative [mm].")
        return value

    @field_validator("fwhm", mode="before")
    @classmethod
    def _fwhm(cls, value: Any) -> Any:
        fwhm = as_vector(value)
        if fwhm.size not in (1, 2) or np.any(fwhm < 0):
            raise ValueError("The fwhm of a photon source needs one or two widths [mm] >= 0.")
        return fwhm[[0, -1]]

    @field_validator("weight", mode="before")
    @classmethod
    def _weight(cls, value: Any) -> Any:
        value = as_scalar(value)
        if value is not None and not value > 0:
            raise ValueError("The weight of a photon source must be a positive scalar.")
        return value


class TwoSourceModel(VirtualSourceModel):
    """
    Photon model of Gaussian sources (``matRad_VirtualSourceModelTwoSource``).

    Usually a focal source in the target plane (``"primary"``) and an extra-focal source at the
    lower face of the flattening filter. The planar photon fluence of source c at a point P at
    the distance z_P is ``w_c M_c(P) F_c(P) / (z_P - z_c)^2`` with the mass M_c of its Gaussian
    seen through the collimators and its intensity profile F_c. The model cannot be inferred
    from pencil beam data.

    Attributes
    ----------
    photon_sources : list of PhotonSource
        With unique names, one of them ``"primary"``.
    output_correction : OutputCorrection, optional
        Over square fields or jaw openings.

    References
    ----------
    Fippel et al, Med. Phys. 30, 301 (2003).
    Tillikainen et al, Phys. Med. Biol. 52, 1441 (2007).
    """

    name: ClassVar[str] = "two-source photon model"

    type: Literal["twoSource"] = "twoSource"

    photon_sources: list[PhotonSource] = Field(default_factory=list)
    output_correction: Optional[OutputCorrection] = None

    @field_validator("photon_sources", mode="before")
    @classmethod
    def _sources(cls, value: Any) -> Any:
        return struct_list(value, "name")

    @model_validator(mode="after")
    def _check_sources(self) -> "TwoSourceModel":
        if not self.photon_sources:
            return self
        names = [source.name for source in self.photon_sources]
        if len(set(names)) < len(names) or "primary" not in names:
            raise ValueError("The photon sources need unique names, one of them 'primary'.")
        if self.photon_sources[names.index("primary")].weight != 1:
            raise ValueError(
                "The weights of the sources are relative to the primary source, whose weight "
                "must be 1."
            )
        return self

    def bind(self, context: SourceModelContext) -> "BoundTwoSourceModel":
        """Bind to machine data, see :meth:`VirtualSourceModel.bind`."""
        return BoundTwoSourceModel(self, context)


class BoundTwoSourceModel(BoundSourceModel):
    """
    A :class:`TwoSourceModel` bound to a machine.

    The single-source queries describe the primary source. Source indices are zero-based.
    """

    model: TwoSourceModel

    def _complete(self) -> None:
        model = self.model
        if not model.photon_sources:
            raise ValueError(
                f"The {model.name} cannot be inferred from pencil beam data, which hold no "
                "extra-focal source; the machine needs a twoSource source model."
            )
        sad = self.context.geometry.sad
        if any(source.plane_distance >= sad for source in model.photon_sources):
            raise ValueError(f"The photon sources of the {model.name} must lie above the SAD.")
        self._spectra = []
        self._spectrum_messages = []
        for source in model.photon_sources:
            spectrum, message = self.context.resolve_spectrum(source.spectrum)
            self._spectra.append(spectrum)
            self._spectrum_messages.append(message)
            if spectrum is None:
                continue
            self._check_spectrum(source, spectrum)
            if message:
                self.messages.append(message)

    def _check_spectrum(self, source: PhotonSource, spectrum: FluenceSpectrum) -> None:
        prefix = f"The {source.name} source of the {self.model.name}"
        if spectrum.particle != "photon" or spectrum.component == "contamination":
            raise ValueError(
                f"{prefix} needs a photon spectrum, not a {spectrum.particle} spectrum of "
                f"component '{spectrum.component}'."
            )
        if source.name == "primary" and spectrum.component in ("total", "extraFocal"):
            raise ValueError(
                f"{prefix} needs the spectrum of the primary photons (component 'primary'), "
                f"not of component '{spectrum.component}'."
            )
        if source.name != "primary" and spectrum.has_off_axis_model:
            raise ValueError(
                f"{prefix} has a spectrum that varies off axis; only the primary spectrum may, "
                "its intensity profile is fitted together with that softening."
            )

    @property
    def primary_source_index(self) -> int:
        """Index of the primary source in ``model.photon_sources``."""
        return [source.name for source in self.model.photon_sources].index("primary")

    @property
    def _primary(self) -> PhotonSource:
        return self.model.photon_sources[self.primary_source_index]

    def _source(self, index: int) -> PhotonSource:
        num = len(self.model.photon_sources)
        if not isinstance(index, (int, np.integer)) or not 0 <= index < num:
            raise ValueError(f"The {self.model.name} has photon sources 0 to {num - 1}.")
        return self.model.photon_sources[index]

    def get_source_spectrum(self, index: int) -> FluenceSpectrum:
        """Photon spectrum of a source; raises with the reason if there is none."""
        source = self._source(index)
        if self._spectra[index] is None:
            raise ValueError(
                f"The {source.name} source of the {self.model.name} has no photon spectrum: "
                f"{self._spectrum_messages[index]}"
            )
        return self._spectra[index]

    def get_spectrum(self) -> FluenceSpectrum:
        """Photon spectrum of the primary source."""
        return self.get_source_spectrum(self.primary_source_index)

    @property
    def has_spectrum(self) -> bool:
        """Whether the machine holds the photon spectrum of the primary source."""
        return self._spectra[self.primary_source_index] is not None

    def get_edge_penumbra_fwhm(self, collimator_planes: Any, distance: float) -> np.ndarray:
        """
        Geometric penumbra FWHM ``[x, y]`` [mm]: the primary source projected through an edge.

        Parameters
        ----------
        collimator_planes : array_like
            Distance [mm] of a thin edge, or ``[top, bottom]`` of a thick focused edge.
        distance : float
            Distance [mm] of the plane.
        """
        planes, distance = self._edge_arguments(collimator_planes, distance)
        primary = self._primary
        if np.any(planes <= primary.plane_distance):
            raise ValueError("The collimator planes must lie below the primary source.")
        magnification = np.abs(distance - planes) / (planes - primary.plane_distance)
        return primary.fwhm * np.mean(magnification)

    def get_source_fwhm(self) -> np.ndarray:
        """FWHM ``[x, y]`` [mm] of the primary source."""
        return self._primary.fwhm.copy()

    def get_fluence(self, x: Any, y: Any, distance: float) -> np.ndarray:
        """
        Relative planar photon density of the primary source in an open field.

        Its intensity profile at the isocenter radius of the points, 1 on the central axis.
        """
        phi = self.get_photon_fluence(x, y, distance, sources=self.primary_source_index)
        return phi.reshape(np.shape(x))

    def get_fluence_profile(self, distance: float, spacing: float) -> np.ndarray:
        """
        Radial profile of the primary fluence in the plane at ``distance``.

        Parameters
        ----------
        distance : float
            Distance [mm] of the plane from the target.
        spacing : float
            Largest distance [mm] between the radii.

        Returns
        -------
        numpy.ndarray, shape (n, 2)
            ``[radius, fluence]`` at the projected nodes of the intensity table and radii
            ``spacing`` apart, up to where the profile is zero.
        """
        distance = check_distance(distance, "distance")
        spacing = check_distance(spacing, "spacing")
        intensity = self._primary.intensity
        if intensity is None:
            raise ValueError(
                "The primary source has no intensity profile, so its fluence has no radial extent."
            )
        scale = distance / self.context.geometry.sad
        end = intensity.zero_radius * scale
        radii = colon(0.0, spacing, end)
        if isinstance(intensity, TableIntensity):
            radii = np.concatenate([radii, intensity.radius * scale])
        radii = np.unique(np.append(radii, end))
        return np.column_stack([radii, self.get_fluence(radii, np.zeros(radii.size), distance)])

    def get_source_intensity(self, index: int, radii: Any) -> np.ndarray:
        """Intensity profile of a source at radii [mm] at the isocenter."""
        return evaluate_intensity(self._source(index).intensity, radii)

    def get_visible_source_mass(
        self,
        index: int,
        x: Any,
        y: Any,
        distance: float,
        apertures: Optional[Sequence[CollimatorAperture]] = None,
    ) -> np.ndarray:
        """
        Mass of the normalized Gaussian of a source seen through the collimators.

        Parameters
        ----------
        index : int
            Index of the source.
        x, y : array_like
            Coordinates [mm] in the plane, of equal shape.
        distance : float
            Distance [mm] of the plane from the target, below all sources.
        apertures : sequence of CollimatorAperture, optional
            Collimator openings, see :meth:`BeamGeometry.rectangular_field_apertures`; empty for
            an open beam.

        Returns
        -------
        numpy.ndarray
            In the shape of ``x``.
        """
        source = self._source(index)
        distance = self._check_fluence_distance(distance)
        x, y = check_points(x, y)
        sigma = source.fwhm / np.sqrt(8 * np.log(2))
        apertures = list(apertures or [])
        sad = self.context.geometry.sad
        mass = [
            _axis_mass(
                coordinate, distance, source.plane_distance, sigma[axis], apertures, name, sad
            )
            for axis, (name, coordinate) in enumerate((("x", x), ("y", y)))
        ]
        return mass[0] * mass[1]

    def get_photon_fluence(
        self,
        x: Any,
        y: Any,
        distance: float,
        apertures: Optional[Sequence[CollimatorAperture]] = None,
        sources: Optional[Union[int, Sequence[int]]] = None,
    ) -> np.ndarray:
        """
        Photon fluence of the sources relative to the primary on the axis of an open beam.

        Parameters
        ----------
        x, y : array_like
            Coordinates [mm] in the plane, of equal shape.
        distance : float
            Distance [mm] of the plane from the target, below all sources.
        apertures : sequence of CollimatorAperture, optional
            Collimator openings; empty for an open beam.
        sources : int or sequence of int, optional
            Source indices, by default all.

        Returns
        -------
        numpy.ndarray, shape (n_points, n_sources)
            The points in C order; the sum over the sources is the total fluence.
        """
        if sources is None:
            sources = range(len(self.model.photon_sources))
        indices = [sources] if isinstance(sources, (int, np.integer)) else list(sources)
        distance = self._check_fluence_distance(distance)
        x, y = check_points(x, y)
        x, y = x.reshape(-1), y.reshape(-1)
        radius = np.sqrt(x**2 + y**2) * self.context.geometry.sad / distance
        phi = np.zeros((x.size, len(indices)))
        for i, index in enumerate(indices):
            source = self._source(index)
            phi[:, i] = (
                source.weight
                * (distance / (distance - source.plane_distance)) ** 2
                * self.get_visible_source_mass(index, x, y, distance, apertures)
                * self.get_source_intensity(index, radius)
            )
        return phi

    def get_output_correction(self, jaw_x: Any, jaw_y: Optional[Any] = None) -> np.ndarray:
        """
        Output correction factor, interpolated linearly and held constant outside the table.

        Parameters
        ----------
        jaw_x : array_like
            Side [mm] of square fields, or jaw openings along x at the isocenter.
        jaw_y : array_like, optional
            Jaw openings along y, by default ``jaw_x``. A table over field sizes uses the
            equivalent square.

        Returns
        -------
        numpy.ndarray
            1 without correction.
        """
        jaw_x = np.asarray(jaw_x, dtype=np.float64)
        jaw_y = jaw_x if jaw_y is None else np.asarray(jaw_y, dtype=np.float64)
        jaw_x, jaw_y = np.broadcast_arrays(jaw_x, jaw_y)
        table = self.model.output_correction
        if table is None:
            return np.ones(jaw_x.shape)
        if table.field_size is not None:
            sides = 2 * jaw_x * jaw_y / (jaw_x + jaw_y)
            return np.asarray(np.interp(sides, table.field_size, table.factor))
        factor = np.zeros(jaw_x.shape)
        for i in np.ndindex(jaw_x.shape):
            along_y = [np.interp(jaw_y[i], table.jaw_y, row) for row in table.factor]
            factor[i] = np.interp(jaw_x[i], table.jaw_x, along_y)
        return factor

    def _check_fluence_distance(self, distance: float) -> float:
        distance = check_distance(distance, "distance")
        if distance <= max(source.plane_distance for source in self.model.photon_sources):
            raise ValueError(f"The fluence of the {self.model.name} is defined below its sources.")
        return distance


def _axis_mass(
    coordinate: np.ndarray,
    distance: float,
    source_plane: float,
    sigma: float,
    apertures: list[CollimatorAperture],
    axis: str,
    sad: float,
) -> np.ndarray:
    """
    Visible mass of a 1D Gaussian source along one axis.

    A ray from the source point s to the point x_P crosses the plane z_k at
    ``s + (x_P - s) q_k`` with ``q_k = (z_k - z_c) / (z_P - z_c)``; the source points passing
    the openings of all faces are intersected.
    """
    lower = np.full(coordinate.shape, -np.inf)
    upper = np.full(coordinate.shape, np.inf)
    for aperture in apertures:
        opening = getattr(aperture, axis)
        if opening is None:
            continue
        for plane in np.unique(aperture.planes):
            if plane <= source_plane or plane >= distance:
                continue
            q = (plane - source_plane) / (distance - source_plane)
            edges = opening * plane / sad
            lower = np.maximum(lower, (edges[0] - q * coordinate) / (1 - q))
            upper = np.minimum(upper, (edges[1] - q * coordinate) / (1 - q))
    if sigma > 0:
        scale = np.sqrt(2) * sigma
        mass = (erfc(-upper / scale) - erfc(-lower / scale)) / 2
    else:
        mass = ((upper > 0) + (upper == 0) / 2) - ((lower > 0) + (lower == 0) / 2)
    return np.maximum(mass, 0)
