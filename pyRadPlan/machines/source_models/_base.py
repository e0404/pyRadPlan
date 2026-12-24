"""Base classes of the virtual source models and their common submodels."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal, Optional, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, ValidationInfo, field_validator, model_validator

from ..spectra import BinnedSpectrum, FluenceSpectrum, FluenceSpectrumUnion, mass_attenuation
from .._common import MachineDataModel, as_scalar, as_vector, is_empty
from ._context import SourceModelContext
from ._head_geometry import check_collimator_planes

SpectrumReference = Union[str, FluenceSpectrumUnion]


def check_distance(value: Any, name: str) -> float:
    """Return a positive finite distance [mm] as float or raise naming it."""
    try:
        distance = as_scalar(value)
    except ValueError:
        distance = None
    if distance is None or not distance > 0:
        raise ValueError(f"The source model parameter {name} must be a positive distance [mm].")
    return distance


def check_points(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates of fluence points as finite float arrays of equal shape."""
    x, y = np.asarray(x), np.asarray(y)
    if (
        x.dtype.kind not in "iuf"
        or y.dtype.kind not in "iuf"
        or x.shape != y.shape
        or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)))
    ):
        raise ValueError(
            "The points of the fluence must be finite coordinates x and y of equal size."
        )
    return x.astype(np.float64), y.astype(np.float64)


def struct_list(value: Any, key: str) -> list:
    """
    Turn a MATLAB struct array into a list of dictionaries.

    pymatreader reads a struct array as a dictionary of lists (one list per field) and a 1x1
    struct array as a dictionary of plain values; ``key`` is a field holding a string, which
    tells the two apart.
    """
    if is_empty(value):
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if not isinstance(value, dict) or not isinstance(value.get(key), (list, tuple, np.ndarray)):
        return [value]
    size = len(value[key])
    if any(
        not isinstance(column, (list, tuple, np.ndarray)) or len(column) != size
        for column in value.values()
    ):
        raise ValueError("The fields of a struct array must have one entry per element.")
    return [{name: column[i] for name, column in value.items()} for i in range(size)]


class SourceData(MachineDataModel):
    """Base of the source model data: empty values (MATLAB ``[]``) give the default."""

    # specific before validators run first and turn empty values into None
    @field_validator("*", mode="before")
    @classmethod
    def _default_if_empty(cls, value: Any, info: ValidationInfo) -> Any:
        if not is_empty(value):
            return value
        field = cls.model_fields[info.field_name]
        return value if field.is_required() else field.get_default(call_default_factory=True)


def _non_negative(value: Any, info: ValidationInfo) -> Optional[float]:
    value = as_scalar(value)
    if value is not None and value < 0:
        raise ValueError(f"The parameter {info.field_name} must be a non-negative scalar.")
    return value


class ElectronLateralPart(SourceData):
    """
    Lateral part of the electron contamination.

    ``form="source"`` is a source in the plane ``plane_distance``, a uniform disc (``radius``)
    or a Gaussian (``fwhm``), whose electrons fly towards a Gaussian of aim points in the
    target plane (``aim="target"``, ``aim_fwhm``) or evenly over the open field
    (``"openField"``). ``form="apertureConvolution"`` is the field shape at the isocenter
    convolved with a Gaussian of ``fwhm`` there. Fields a form does not use are ``None``.

    Attributes
    ----------
    form : str
        ``"source"`` or ``"apertureConvolution"``.
    plane_distance : float, optional
        Distance [mm] of the source plane from the target.
    shape : str, optional
        ``"disc"`` or ``"gaussian"``.
    radius, fwhm : float, optional
        Radius of the disc or FWHM of the Gaussian [mm].
    aim : str, optional
        ``"target"`` or ``"openField"``.
    aim_fwhm : float, optional
        FWHM [mm] of the aim points.
    weight : float
        Relative weight of the part.
    """

    form: Literal["source", "apertureConvolution"]
    plane_distance: Optional[float] = None
    shape: Optional[str] = None
    radius: Optional[float] = None
    fwhm: Optional[float] = None
    aim: Optional[str] = None
    aim_fwhm: Optional[float] = Field(default=None, alias="aimFWHM")
    weight: float

    @field_validator("plane_distance", "radius", "fwhm", "aim_fwhm", "weight", mode="before")
    @classmethod
    def _scalar(cls, value: Any) -> Any:
        return as_scalar(value)

    @model_validator(mode="after")
    def _check_part(self) -> "ElectronLateralPart":
        def non_negative(*values: Optional[float]) -> bool:
            return all(value is not None and value >= 0 for value in values)

        valid = non_negative(self.weight)
        if self.form == "source":
            valid = (
                valid
                and non_negative(self.plane_distance)
                and (
                    (self.shape == "disc" and non_negative(self.radius))
                    or (self.shape == "gaussian" and non_negative(self.fwhm))
                )
                and (
                    self.aim == "openField"
                    or (self.aim == "target" and non_negative(self.aim_fwhm))
                )
            )
        else:
            valid = valid and non_negative(self.fwhm)
        if not valid:
            raise ValueError(
                "Every part of the electron contamination must be of form 'source' "
                "(planeDistance, shape 'disc' with radius or 'gaussian' with fwhm, aim "
                "'target' with aimFWHM or 'openField', weight) or 'apertureConvolution' "
                "(fwhm, weight)."
            )
        return self


class ElectronContamination(SourceData):
    """
    Contamination electrons as a particle source.

    Attributes
    ----------
    type : str
        ``"particleSource"``.
    spectrum : str or FluenceSpectrum
        Id of the electron spectrum of the machine, or the spectrum.
    particle_ratio : float
        Electrons per photon on the central axis in air at ``reference_distance`` in a square
        field of side ``field_size``.
    reference_distance, field_size : float, optional
        [mm]
    lateral_parts : list of ElectronLateralPart
        Their weights are relative; ``particle_ratio`` sets the total.
    """

    type: Literal["particleSource"] = "particleSource"
    spectrum: SpectrumReference
    particle_ratio: float
    reference_distance: Optional[float] = None
    field_size: Optional[float] = None
    lateral_parts: list[ElectronLateralPart] = Field(min_length=1)

    @field_validator("particle_ratio", "reference_distance", "field_size", mode="before")
    @classmethod
    def _scalar(cls, value: Any, info: ValidationInfo) -> Any:
        return _non_negative(value, info)

    @field_validator("lateral_parts", mode="before")
    @classmethod
    def _parts(cls, value: Any) -> Any:
        return struct_list(value, "form")

    @model_validator(mode="after")
    def _check_weights(self) -> "ElectronContamination":
        if not sum(part.weight for part in self.lateral_parts) > 0:
            raise ValueError(
                "The weights of the lateral parts of the electron contamination must have a "
                "positive sum."
            )
        return self


class OutputCorrection(SourceData):
    """
    Measured output factor divided by the output factor of the model.

    Either over square fields (``field_size``) or over the jaw openings (``jaw_x``, ``jaw_y``);
    for an axis without jaws the opening is the field width the MLC sets along it.

    Attributes
    ----------
    field_size : numpy.ndarray, optional
        Increasing sides [mm] of square fields at the isocenter.
    jaw_x, jaw_y : numpy.ndarray, optional
        Increasing jaw openings [mm] at the isocenter.
    factor : numpy.ndarray
        One factor per field size, or a ``(len(jaw_x), len(jaw_y))`` matrix.
    """

    field_size: Optional[NDArray[Shape["*"], np.float64]] = None
    jaw_x: Optional[NDArray[Shape["*"], np.float64]] = None
    jaw_y: Optional[NDArray[Shape["*"], np.float64]] = None
    factor: Union[NDArray[Shape["*"], np.float64], NDArray[Shape["*, *"], np.float64]]

    @field_validator("field_size", "jaw_x", "jaw_y", mode="before")
    @classmethod
    def _vector(cls, value: Any) -> Any:
        return None if is_empty(value) else as_vector(value)

    @field_validator("factor", mode="before")
    @classmethod
    def _array(cls, value: Any) -> Any:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf" or array.ndim > 2 or array.size == 0:
            raise ValueError("The output correction factors must be a numeric vector or matrix.")
        return np.atleast_1d(np.array(array, dtype=np.float64))

    @model_validator(mode="after")
    def _check_table(self) -> "OutputCorrection":
        axes = [self.field_size] if self.field_size is not None else [self.jaw_x, self.jaw_y]
        valid = not (
            self.field_size is not None and (self.jaw_x is not None or self.jaw_y is not None)
        )
        valid = valid and all(
            axis is not None and np.all(axis > 0) and np.all(np.diff(axis) > 0) for axis in axes
        )
        if valid:
            shape = tuple(axis.size for axis in axes)
            factor = self.factor
            if self.field_size is not None:
                valid = sum(n > 1 for n in factor.shape) <= 1 and factor.size == shape[0]
                if valid:
                    self.__dict__["factor"] = factor.reshape(-1)
            else:
                # MATLAB files squeeze the matrix of a single jaw opening to a vector
                squeezed = factor.ndim == 1 and factor.size == max(shape) and 1 in shape
                valid = factor.shape == shape or (squeezed and factor.size == np.prod(shape))
                if valid:
                    self.__dict__["factor"] = factor.reshape(shape)
        if not (valid and np.all(np.isfinite(self.factor) & (self.factor > 0))):
            raise ValueError(
                "The output correction needs increasing positive field sizes [mm] (fieldSize) "
                "with one positive factor each, or increasing jaw openings jawX and jawY [mm] "
                "with a len(jawX) x len(jawY) matrix of positive factors."
            )
        return self


class VirtualSourceModel(SourceData, ABC):
    """
    Abstract virtual source model, the Python counterpart of ``matRad_VirtualSourceModel``.

    A source model describes the particles that leave the treatment head. It holds the stored
    parameters only; :meth:`bind` resolves its spectra and completes missing parameters from
    machine data into a separate :class:`BoundSourceModel`, which answers all queries.

    Attributes
    ----------
    provenance : str
        Where the parameters come from.
    electron_contamination : ElectronContamination, optional
        Particle source of the contamination electrons.
    """

    name: ClassVar[str]
    possible_radiation_modes: ClassVar[tuple[str, ...]] = ("photons",)

    provenance: str = ""
    electron_contamination: Optional[ElectronContamination] = None

    @abstractmethod
    def bind(self, context: SourceModelContext) -> "BoundSourceModel":
        """
        Bind the model to the data of a machine; the model itself is not changed.

        Parameters
        ----------
        context : SourceModelContext
            The machine data.

        Returns
        -------
        BoundSourceModel

        Raises
        ------
        ValueError
            If the model cannot be used for the machine.
        """


class BoundSourceModel(ABC):
    """
    A source model bound to a machine, answering the queries of dose engines.

    Coordinates are in the beam's eye view (x: direction of leaf motion), distances are
    measured from the target.

    Attributes
    ----------
    model : VirtualSourceModel
        Copy of the data model with the inferred parameters filled in.
    context : SourceModelContext
        The machine data.
    inferred : tuple of str
        Names of the parameters inferred from other machine data.
    messages : list of str
        Notes on inferred parameters and spectra used.
    """

    def __init__(self, model: VirtualSourceModel, context: SourceModelContext) -> None:
        if context.radiation_mode not in model.possible_radiation_modes:
            raise ValueError(
                f"The {model.name} describes {', '.join(model.possible_radiation_modes)} "
                f"machines, not '{context.radiation_mode}'."
            )
        self.model = model.model_copy(deep=True)
        self.context = context
        self.inferred: tuple[str, ...] = ()
        self.messages: list[str] = []
        self._electron_spectrum: Optional[FluenceSpectrum] = None
        self._electron_message = ""
        self._complete()
        self._bind_electrons()

    @property
    def type(self) -> str:
        """Type of the source model."""
        return self.model.type

    @property
    def message(self) -> str:
        """All :attr:`messages` as one text."""
        return " ".join(self.messages)

    @abstractmethod
    def _complete(self) -> None:
        """Resolve the spectra and complete missing parameters."""

    def _bind_electrons(self) -> None:
        electrons = self.model.electron_contamination
        if electrons is None:
            return
        spectrum, self._electron_message = self.context.resolve_spectrum(electrons.spectrum)
        if spectrum is not None and spectrum.particle != "electron":
            raise ValueError(
                f"The electron contamination of the {self.model.name} needs an electron "
                f"spectrum, not a {spectrum.particle} spectrum."
            )
        self._electron_spectrum = spectrum

    # Queries of the concrete classes

    @abstractmethod
    def get_fluence(self, x: Any, y: Any, distance: float) -> np.ndarray:
        """Relative photon fluence at the points (x, y) [mm] of the plane at ``distance``."""

    @abstractmethod
    def get_fluence_profile(self, distance: float, spacing: float) -> np.ndarray:
        """Radial profile ``[radius [mm], fluence]`` in the plane at ``distance``."""

    @abstractmethod
    def get_spectrum(self) -> FluenceSpectrum:
        """Photon spectrum of the model; raises with the reason if there is none."""

    @property
    @abstractmethod
    def has_spectrum(self) -> bool:
        """Whether the machine holds the photon spectrum of the model."""

    @abstractmethod
    def get_edge_penumbra_fwhm(self, collimator_planes: Any, distance: float) -> np.ndarray:
        """Geometric penumbra FWHM ``[x, y]`` [mm] of a collimator edge at ``distance``."""

    @abstractmethod
    def get_source_fwhm(self) -> np.ndarray:
        """FWHM ``[x, y]`` [mm] of a single Gaussian source representing the model."""

    # Common queries

    def get_binned_spectrum(
        self,
        off_axis_angle: Union[float, Literal["reference"]] = 0.0,
        energy_edges: Optional[Any] = None,
    ) -> BinnedSpectrum:
        """
        Binned spectrum of the photons that :meth:`get_fluence` counts.

        Parameters
        ----------
        off_axis_angle : float or "reference", optional
            Off-axis angle [deg] or the reference spectrum.
        energy_edges : array_like, optional
            Bin edges [MeV], by default the native binning.
        """
        return self.get_spectrum().get_binned_spectrum(off_axis_angle, energy_edges)

    def get_beamlet_edge_fwhm(self, distance: float) -> np.ndarray:
        """
        Penumbra FWHM ``[x, y]`` [mm] of the beamlet edges in the plane at ``distance``.

        The focal spot projected through the beamlet collimator, combined in quadrature with
        the blur of the leaf shape.
        """
        geometry = self.context.geometry
        penumbra = self.get_edge_penumbra_fwhm(geometry.beamlet_collimator_planes(), distance)
        blur = geometry.beamlet_edge_blur_fwhm() * distance / geometry.sad
        return np.sqrt(penumbra**2 + blur**2)

    def get_terma_softening_factor(self, off_axis_angles: Any, depths: Any) -> np.ndarray:
        """
        TERMA in water per photon off axis relative to the central axis spectrum.

        ``T(theta, d) / T(0, d)`` with ``T(d) = sum E phi(E) mu(E) exp(-mu(E) d)``.

        Parameters
        ----------
        off_axis_angles : array_like
            Off-axis angles [deg].
        depths : array_like
            Depths [mm] in water.

        Returns
        -------
        numpy.ndarray, shape (n_angles, n_depths)
        """
        central = self.get_binned_spectrum(0.0)
        edges = central.energy_edges
        depths = np.asarray(depths, dtype=np.float64).reshape(-1) / 10  # cm
        mu = mass_attenuation("water", central.energy)

        def terma(spectrum: BinnedSpectrum) -> np.ndarray:
            return (spectrum.fluence * spectrum.energy * mu) @ np.exp(-mu[:, None] * depths)

        reference = terma(central)
        angles = np.asarray(off_axis_angles, dtype=np.float64).reshape(-1)
        factor = np.zeros((angles.size, depths.size))
        for i, angle in enumerate(angles):
            factor[i] = terma(self.get_binned_spectrum(float(angle), edges)) / reference
        return factor

    def get_electron_spectrum(self) -> FluenceSpectrum:
        """Electron spectrum of the contamination; raises if there is none."""
        if self._electron_spectrum is None:
            if self.model.electron_contamination is None:
                raise ValueError(f"The {self.model.name} has no electron contamination.")
            raise ValueError(
                f"The electron contamination of the {self.model.name} has no spectrum: "
                f"{self._electron_message}"
            )
        return self._electron_spectrum

    def _edge_arguments(self, planes: Any, distance: float) -> tuple[np.ndarray, float]:
        return check_collimator_planes(planes), check_distance(distance, "distance")
