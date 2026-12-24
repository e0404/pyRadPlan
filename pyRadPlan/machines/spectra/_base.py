"""Base classes of the fluence spectrum models."""

import os
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Literal, Optional, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, PrivateAttr, ValidationInfo, field_validator

from pyRadPlan.core import PyRadPlanBaseModel

from ._attenuation import mass_attenuation
from .._common import MachineDataModel, as_scalar, as_vector, is_empty
from ._softening import FilterSoftening, HvlSoftening, NoSoftening, OffAxisSoftening

ParticleType = Literal["photon", "electron", "positron", "neutron", "proton"]
SpectrumPlane = Literal["unspecified", "target", "preCollimator", "phantomSurface"]
SpectrumComponent = Literal["total", "primary", "extraFocal", "contamination"]

_NUM_REFERENCE_RINGS = 64
_MAX_INVERSION_ITERATIONS = 50
_INVERSION_TOLERANCE = 1e-9
_MIN_FILTER_ENERGY = 0.1  # MeV, below which the generic filter transmission is held constant
_MAX_FILTER_PIECE_WIDTH = 0.01  # MeV


def subdivide_bins(energy_edges: np.ndarray, max_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Split each bin into equal pieces of at most ``max_width``; also return each piece's bin."""
    widths = np.diff(energy_edges)
    num_pieces = np.maximum(1, np.ceil(widths / max_width)).astype(np.int64)
    piece_bin = np.repeat(np.arange(widths.size), num_pieces)
    piece_number = np.arange(num_pieces.sum()) - np.repeat(
        np.cumsum(num_pieces) - num_pieces, num_pieces
    )
    piece_width = widths / num_pieces
    piece_edges = energy_edges[piece_bin] + piece_number * piece_width[piece_bin]
    return np.append(piece_edges, energy_edges[-1]), piece_bin


def check_off_axis_angle(angle: Any) -> Union[float, Literal["reference"]]:
    """Off-axis angle [deg] as float, 0 for None, or ``"reference"``; raises if invalid."""
    if angle is None:
        return 0.0
    if isinstance(angle, str):
        if angle == "reference":
            return "reference"
        angle = -1.0  # any other string is rejected below
    angle = np.asarray(angle)
    if angle.size != 1 or not np.isfinite(angle).all() or np.any(angle < 0):
        raise ValueError("The off-axis angle must be a scalar >= 0 [deg] or 'reference'.")
    return float(angle.reshape(()))


class BinnedSpectrum(PyRadPlanBaseModel):
    """
    A fluence spectrum evaluated on energy bins.

    Attributes
    ----------
    energy_edges : numpy.ndarray
        Bin edges [MeV].
    energy : numpy.ndarray
        Bin centers [MeV].
    fluence : numpy.ndarray
        Relative fluence per bin, normalized to a sum of one.
    off_axis_angle : float or "reference"
        Off-axis angle [deg], or ``"reference"`` for the reference spectrum.
    particle, plane, plane_distance, component, field_size
        Metadata of the spectrum, see :class:`FluenceSpectrum`.
    """

    energy_edges: NDArray[Shape["*"], np.float64]
    energy: NDArray[Shape["*"], np.float64]
    fluence: NDArray[Shape["*"], np.float64]
    off_axis_angle: Union[float, Literal["reference"]]
    particle: ParticleType
    plane: SpectrumPlane
    plane_distance: Optional[float] = None
    component: SpectrumComponent
    field_size: Optional[float] = None

    @property
    def mean_energy(self) -> float:
        """Fluence weighted mean energy [MeV]."""
        return float(np.sum(self.fluence * self.energy))


class FluenceSpectrum(MachineDataModel, ABC):
    """
    Abstract fluence spectrum, the Python counterpart of ``matRad_FluenceSpectrum``.

    The parameters describe the central axis spectrum (``represents="centralAxis"``) or its
    average over the reference disc (``"referenceAverage"``). In the latter case the central
    axis spectrum is derived by inverting the average of the ``"filter"`` softening model.

    Attributes
    ----------
    off_axis_softening : NoSoftening, HvlSoftening or FilterSoftening
        Off-axis softening model of spectra without own off-axis data, photons only.
    particle : str
        ``"photon"``, ``"electron"``, ``"positron"``, ``"neutron"`` or ``"proton"``.
    plane : str
        Plane in which the spectrum is defined: ``"unspecified"``, ``"target"`` (before the
        flattening filter), ``"preCollimator"`` or ``"phantomSurface"``.
    plane_distance : float, optional
        Distance [mm] of that plane from the source.
    reference_radius : float
        Radius [mm] of the reference disc, by default that of 100 cm^2.
    reference_distance : float
        Distance [mm] from the source of the plane of the reference disc and radial knots.
    represents : str
        ``"centralAxis"`` or ``"referenceAverage"``.
    component : str
        ``"total"``, ``"primary"``, ``"extraFocal"`` or ``"contamination"``.
    field_size : float, optional
        Side length [mm] at ``reference_distance`` of the square field of the spectrum.

    References
    ----------
    Fippel et al, Med. Phys. 30, 301 (2003).
    Ali, Rogers, Phys. Med. Biol. 57, 31 (2012).
    """

    name: ClassVar[str]

    off_axis_softening: OffAxisSoftening = Field(default_factory=NoSoftening)
    particle: ParticleType = "photon"
    plane: SpectrumPlane = "unspecified"
    plane_distance: Optional[float] = None
    reference_radius: float = 56.418958354775630
    reference_distance: float = 1000.0
    represents: Literal["centralAxis", "referenceAverage"] = "centralAxis"
    component: SpectrumComponent = "total"
    field_size: Optional[float] = None

    # (fingerprint of the model, derived central axis spectrum)
    _central_axis_cache: Optional[tuple] = PrivateAttr(default=None)

    @field_validator("*", mode="before")
    @classmethod
    def _default_if_empty(cls, value: Any, info: ValidationInfo) -> Any:
        if not is_empty(value):
            return value
        # an empty softening model means none, also for classes with another default
        if info.field_name == "off_axis_softening":
            return NoSoftening()
        field = cls.model_fields[info.field_name]
        return value if field.is_required() else field.get_default(call_default_factory=True)

    @field_validator(
        "plane_distance", "reference_radius", "reference_distance", "field_size", mode="before"
    )
    @classmethod
    def _scalar_distance(cls, value: Any) -> Any:
        return as_scalar(value)

    @field_validator("plane_distance")
    @classmethod
    def _non_negative(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and value < 0:
            raise ValueError("The spectrum planeDistance must be a non-negative distance [mm].")
        return value

    @field_validator("reference_radius", "reference_distance", "field_size")
    @classmethod
    def _positive(cls, value: Optional[float], info: ValidationInfo) -> Optional[float]:
        if value is not None and not value > 0:
            raise ValueError(f"The spectrum {info.field_name} must be a positive distance [mm].")
        return value

    # Hooks of the concrete classes

    @abstractmethod
    def _central_axis_bin_fluence(self, energy_edges: np.ndarray) -> np.ndarray:
        """Unnormalized fluence per bin on the central axis."""

    @abstractmethod
    def _default_energy_edges(self) -> np.ndarray:
        """Bin edges [MeV] used if none are requested."""

    def _has_off_axis_table(self) -> bool:
        return False

    def _bin_centers(self, energy_edges: np.ndarray) -> np.ndarray:
        return 0.5 * (energy_edges[:-1] + energy_edges[1:])

    def _bin_fluence(self, energy_edges: np.ndarray, off_axis_angle: float) -> np.ndarray:
        """Unnormalized fluence per bin at an off-axis angle [deg]."""
        model = self.off_axis_softening
        if isinstance(model, FilterSoftening):
            thickness = float(self.filter_thickness(off_axis_angle))
            if thickness == 0:
                return self._central_axis_bin_fluence(energy_edges)
            return self._filtered_bin_fluence(energy_edges, model.material, thickness)
        return self._central_axis_bin_fluence(energy_edges / self.softening_factor(off_axis_angle))

    def _filtered_bin_fluence(
        self, energy_edges: np.ndarray, material: str, mass_thickness: float
    ) -> np.ndarray:
        piece_edges, piece_bin = subdivide_bins(energy_edges, _MAX_FILTER_PIECE_WIDTH)
        centers = np.maximum(0.5 * (piece_edges[:-1] + piece_edges[1:]), _MIN_FILTER_ENERGY)
        transmission = np.exp(-mass_attenuation(material, centers) * mass_thickness)
        piece_fluence = self._central_axis_bin_fluence(piece_edges) * transmission
        return np.bincount(piece_bin, weights=piece_fluence, minlength=energy_edges.size - 1)

    def _interpolate_in_angle(
        self,
        off_axis_angle: float,
        energy_edges: np.ndarray,
        entry_fluence: Callable[[int, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Interpolate the normalized spectra of an off-axis table linearly in the angle."""
        angles = self.off_axis_angles
        theta = min(max(off_axis_angle, angles[0]), angles[-1])
        high = int(np.argmax(angles >= theta))
        low = max(high - 1, 0)
        # normalized over the whole energy range, so that cropping the requested bins does
        # not change the interpolation weights
        default = self._default_energy_edges()
        full_range = np.array(
            [min(default[0], energy_edges[0]), max(default[-1], energy_edges[-1])]
        )

        def normalized(i: int) -> np.ndarray:
            return entry_fluence(i, energy_edges) / np.sum(entry_fluence(i, full_range))

        fluence_high = normalized(high)
        if low == high or angles[high] == theta:
            return fluence_high
        f = (theta - angles[low]) / (angles[high] - angles[low])
        return (1 - f) * normalized(low) + f * fluence_high

    # Evaluation

    @property
    def has_off_axis_model(self) -> bool:
        """Whether the spectrum varies with the off-axis angle."""
        return self._has_off_axis_table() or not isinstance(self.off_axis_softening, NoSoftening)

    def get_binned_spectrum(
        self,
        off_axis_angle: Union[float, Literal["reference"]] = 0.0,
        energy_edges: Optional[Any] = None,
    ) -> BinnedSpectrum:
        """
        Binned spectrum at an off-axis angle.

        Parameters
        ----------
        off_axis_angle : float or "reference", optional
            Angle [deg] between ray and central axis, or ``"reference"``, see
            :meth:`get_reference_spectrum`.
        energy_edges : array_like, optional
            Bin edges [MeV], by default the native binning.

        Returns
        -------
        BinnedSpectrum
        """
        angle = check_off_axis_angle(off_axis_angle)
        if angle == "reference":
            return self.get_reference_spectrum(energy_edges)
        energy_edges = self._check_energy_edges(energy_edges)
        if self._is_derived_central_axis():
            return self._derived_central_axis().get_binned_spectrum(angle, energy_edges)
        return self._binned(energy_edges, self._bin_fluence(energy_edges, angle), angle)

    def get_reference_spectrum(
        self,
        energy_edges: Optional[Any] = None,
        fluence_profile: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> BinnedSpectrum:
        """
        Fluence weighted average of the normalized spectra over the reference disc.

        The disc of radius ``reference_radius`` at ``reference_distance`` is divided into 64
        rings of equal area, each represented by the spectrum at its area midpoint. A
        ``"referenceAverage"`` spectrum is returned as is unless a fluence profile is given.

        Parameters
        ----------
        energy_edges : array_like, optional
            Bin edges [MeV], by default the native binning.
        fluence_profile : callable, optional
            Relative planar fluence at an array of radii [mm] in the reference plane, by
            default uniform.

        Returns
        -------
        BinnedSpectrum
            With ``off_axis_angle="reference"``.
        """
        energy_edges = self._check_energy_edges(energy_edges)
        derived = self._is_derived_central_axis()
        if derived and fluence_profile is not None:
            return self._derived_central_axis().get_reference_spectrum(
                energy_edges, fluence_profile
            )
        if derived or not self.has_off_axis_model:
            return self._binned(energy_edges, self._bin_fluence(energy_edges, 0.0), "reference")

        ring_edges = self.reference_radius * np.sqrt(
            np.arange(_NUM_REFERENCE_RINGS + 1) / _NUM_REFERENCE_RINGS
        )
        radii = np.sqrt(0.5 * (ring_edges[:-1] ** 2 + ring_edges[1:] ** 2))
        if fluence_profile is None:
            weights = np.ones_like(radii)
        elif callable(fluence_profile):
            weights = np.asarray(fluence_profile(radii), dtype=np.float64)
        else:
            raise ValueError("The fluence profile must be a function of the radius [mm].")
        if (
            weights.shape != radii.shape
            or not np.all(np.isfinite(weights) & (weights >= 0))
            or not np.sum(weights) > 0
        ):
            raise ValueError(
                "The fluence profile must return finite non-negative values, not all zero."
            )
        default = self._default_energy_edges()
        angles = np.degrees(np.arctan(radii / self.reference_distance))
        scale = np.ones_like(angles)
        if isinstance(self.off_axis_softening, HvlSoftening):
            scale = self.softening_factor(angles)
        fluence = np.zeros(energy_edges.size - 1)
        for k in np.flatnonzero(weights > 0):
            # each ring is normalized over its whole (scaled) energy range
            full_range = np.array(
                [
                    min(scale[k] * default[0], energy_edges[0]),
                    max(scale[k] * default[-1], energy_edges[-1]),
                ]
            )
            ring_total = np.sum(self._bin_fluence(full_range, angles[k]))
            if ring_total > 0:
                ring = self._bin_fluence(energy_edges, angles[k])
                fluence = fluence + weights[k] / ring_total * np.maximum(ring, 0)
        return self._binned(energy_edges, fluence, "reference")

    def mean_energy(
        self,
        off_axis_angle: Union[float, Literal["reference"]] = 0.0,
        energy_edges: Optional[Any] = None,
    ) -> float:
        """Fluence weighted mean energy [MeV], see :meth:`get_binned_spectrum`."""
        return self.get_binned_spectrum(off_axis_angle, energy_edges).mean_energy

    def softening_factor(self, off_axis_angle: Any) -> np.ndarray:
        """
        Factor by which the central axis energies are scaled at an off-axis angle.

        Parameters
        ----------
        off_axis_angle : array_like
            Off-axis angles [deg].

        Returns
        -------
        numpy.ndarray
            One without softening.

        Raises
        ------
        ValueError
            For the ``"filter"`` model, which does not scale energies, or for particles
            other than photons.
        """
        angle = np.asarray(off_axis_angle, dtype=np.float64)
        model = self.off_axis_softening
        if isinstance(model, NoSoftening):
            return np.ones_like(angle)
        if not isinstance(model, HvlSoftening):
            raise ValueError(
                "The softening factor is defined for the 'hvl' off-axis softening model "
                f"only, not for '{model.type}'."
            )
        self._check_photon_model()
        theta = np.minimum(np.maximum(angle, 0), model.max_angle)
        return np.polyval(model.coefficients[::-1], theta) ** (-1 / model.exponent)

    def filter_thickness(self, off_axis_angle: Any) -> np.ndarray:
        """
        Mass thickness of the ``"filter"`` softening model at an off-axis angle.

        Parameters
        ----------
        off_axis_angle : array_like
            Off-axis angles [deg].

        Returns
        -------
        numpy.ndarray
            Mass thickness [g/cm^2], zero for the other models.
        """
        angle = np.asarray(off_axis_angle, dtype=np.float64)
        model = self.off_axis_softening
        if not isinstance(model, FilterSoftening):
            return np.zeros_like(angle)
        self._check_photon_model()
        radius = self.reference_distance * np.tan(np.radians(np.minimum(np.abs(angle), 89.9)))
        return np.interp(radius, model.radius, model.mass_thickness)

    def write_egsnrc(
        self,
        path: Union[str, os.PathLike],
        off_axis_angle: Union[float, Literal["reference"]] = 0.0,
        energy_edges: Optional[Any] = None,
        separator: str = ", ",
    ) -> None:
        """
        Write the binned spectrum as EGSnrc spectrum file (counts per bin).

        Parameters
        ----------
        path : str or os.PathLike
            File to write.
        off_axis_angle : float or "reference", optional
            See :meth:`get_binned_spectrum`.
        energy_edges : array_like, optional
            Bin edges [MeV], by default the native binning.
        separator : str, optional
            Commas and/or spaces between the numbers of a line. Some readers (e.g. ompMC)
            need ``" "``.
        """
        if not isinstance(separator, str) or not separator or set(separator) - set(", "):
            raise ValueError(
                "The separator of an EGSnrc spectrum file must consist of commas and spaces."
            )
        spectrum = self.get_binned_spectrum(off_axis_angle, energy_edges)
        plane = self.plane
        if self.plane_distance is not None:
            plane = f"{plane} at {self.plane_distance:g} mm"
        if isinstance(spectrum.off_axis_angle, str):
            position = (
                f"reference disc r <= {self.reference_radius:g} mm "
                f"at {self.reference_distance:g} mm"
            )
        else:
            position = f"{spectrum.off_axis_angle:g} deg off axis"
        lines = [
            f"{self.name}, {self.particle} ({self.component}), plane {plane}, "
            f"{position} (pyRadPlan)",
            f"{spectrum.fluence.size}{separator}{spectrum.energy_edges[0]:.8g}{separator}0",
        ]
        lines += [
            f"{edge:.8g}{separator}{value:.10g}"
            for edge, value in zip(spectrum.energy_edges[1:], spectrum.fluence)
        ]
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")

    @staticmethod
    def off_axis_angle_from_iso_distance(iso_distance: Any, sad: float) -> np.ndarray:
        """Off-axis angle [deg] of a point at a lateral distance [mm] in the isocenter plane."""
        return np.degrees(np.arctan(np.abs(np.asarray(iso_distance, dtype=np.float64)) / sad))

    # Helpers

    def _is_derived_central_axis(self) -> bool:
        derived = self.represents == "referenceAverage" and self.has_off_axis_model
        if derived and (
            self._has_off_axis_table() or not isinstance(self.off_axis_softening, FilterSoftening)
        ):
            raise ValueError(
                "A 'referenceAverage' spectrum needs the 'filter' off-axis softening model "
                "(or none); the 'hvl' model and off-axis tables cannot be inverted."
            )
        return derived

    def _derived_central_axis(self) -> "FluenceSpectrum":
        """Central axis histogram whose reference average is the given spectrum (cached)."""
        from ._histogram import FluenceSpectrumHistogram  # noqa: PLC0415 - subclass

        key = self.fingerprint()
        cache = self._central_axis_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        edges, _ = subdivide_bins(self._default_energy_edges(), _MAX_FILTER_PIECE_WIDTH)
        given = np.maximum(self._bin_fluence(edges, 0.0), 0)
        given = given / np.sum(given)
        spectrum = FluenceSpectrumHistogram(
            energy_edges=edges,
            fluence=given,
            off_axis_softening=self.off_axis_softening.model_copy(deep=True),
            particle=self.particle,
            plane=self.plane,
            plane_distance=self.plane_distance,
            reference_radius=self.reference_radius,
            reference_distance=self.reference_distance,
            component=self.component,
            field_size=self.field_size,
            title=f"central axis of the reference {self.name}",
        )
        residual = np.inf
        for _ in range(_MAX_INVERSION_ITERATIONS):
            average = spectrum.get_reference_spectrum(edges).fluence
            residual = np.max(np.abs(average - given)) / np.max(given)
            if residual <= _INVERSION_TOLERANCE:
                break
            fluence = spectrum.fluence[0].copy()
            valid = average > 0
            fluence[valid] = fluence[valid] * given[valid] / average[valid]
            spectrum.fluence = fluence / np.sum(fluence)
        if residual > _INVERSION_TOLERANCE:
            warnings.warn(
                f"The central axis spectrum of the reference {self.name} reproduces the "
                f"reference to {residual:.1e} only."
            )
        self._central_axis_cache = (key, spectrum)
        return spectrum

    def _check_photon_model(self) -> None:
        if self.particle != "photon":
            raise ValueError(
                f"The '{self.off_axis_softening.type}' off-axis softening model applies to "
                f"photon spectra only, not to {self.particle} spectra."
            )

    def _check_energy_edges(self, energy_edges: Optional[Any]) -> np.ndarray:
        if energy_edges is None or is_empty(energy_edges):
            energy_edges = self._default_energy_edges()
        edges = as_vector(energy_edges)
        if edges.size < 2 or np.any(np.diff(edges) <= 0) or edges[0] < 0:
            raise ValueError("Energy bin edges must be non-negative and strictly increasing.")
        return edges

    def _binned(
        self,
        energy_edges: np.ndarray,
        fluence: np.ndarray,
        off_axis_angle: Union[float, str],
    ) -> BinnedSpectrum:
        fluence = np.maximum(fluence, 0)
        total = np.sum(fluence)
        if not total > 0:
            raise ValueError(
                f"The {self.name} spectrum has no fluence within "
                f"{energy_edges[0]:g} to {energy_edges[-1]:g} MeV."
            )
        return BinnedSpectrum(
            energy_edges=energy_edges,
            energy=self._bin_centers(energy_edges),
            fluence=fluence / total,
            off_axis_angle=off_axis_angle,
            particle=self.particle,
            plane=self.plane,
            plane_distance=self.plane_distance,
            component=self.component,
            field_size=self.field_size,
        )


class PhotonSpectrum(FluenceSpectrum, ABC):
    """Abstract photon spectrum parameterization; the particle is fixed to photons."""

    particle: Literal["photon"] = "photon"
