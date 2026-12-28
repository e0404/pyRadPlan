"""Functional form of linac photon spectra of Ali and Rogers."""

from typing import Any, ClassVar, Literal

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, field_validator, model_validator

from ._attenuation import mass_attenuation
from ._base import PhotonSpectrum
from .._common import as_scalar, as_vector, is_empty, linspace
from ._histogram import FluenceSpectrumHistogram
from ._softening import FilterSoftening

_NUM_DEFAULT_BINS = 100
_ANNIHILATION_ENERGY = 0.511  # MeV
_LOW_ENERGY_CUTOFF = 0.01  # MeV, below which photons are neglected
_MAX_PIECE_WIDTH = 0.05  # MeV, largest interval of one quadrature
_PARAMETERS = ("electron_energy", "c1", "c2", "c3", "c4", "energy_spread")

# 8-point Gauss-Legendre quadrature on [-1, 1]
_GAUSS_NODES = np.array(
    [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.5255324099163290,
        -0.1834346424956498,
        0.1834346424956498,
        0.5255324099163290,
        0.7966664774136267,
        0.9602898564975363,
    ]
)
_GAUSS_WEIGHTS = np.array(
    [
        0.1012285362903763,
        0.2223810344533745,
        0.3137066458778873,
        0.3626837833783620,
        0.3626837833783620,
        0.3137066458778873,
        0.2223810344533745,
        0.1012285362903763,
    ]
)

# Ali and Rogers, report CLRP 11-01, table 1 (function 13): per beam
# [c1 [g^(1/2)/cm], c2 [g^(1/2)/cm], c3, c4 * 100 [MeV], Ee [MeV]] of the central and the
# off-axis fit. The negative off-axis c4 of 'siemens18FFF' is set to 0.
_PRESET_NAMES = (
    "varian4",
    "varian4FFF",
    "varian6",
    "varian6FFF",
    "varian10",
    "varian10FFF",
    "varian15",
    "varian15FFF",
    "varian18",
    "varian18FFF",
    "elekta6",
    "elekta6FFF",
    "elekta25",
    "elekta25FFF",
    "siemens6",
    "siemens6FFF",
    "siemens18",
    "siemens18FFF",
)
_PRESET_CENTRAL = np.array(
    [
        [3.824, 3.522, -1.222, 0.308, 3.75],
        [1.225, 2.708, -0.988, 0.159, 3.75],
        [1.222, 5.147, -1.186, 0.881, 5.76],
        [1.071, 3.170, -1.035, 0.477, 5.77],
        [0.702, 6.226, -1.285, 3.891, 10.46],
        [0.460, 3.091, -0.985, 0.540, 10.47],
        [4.614, 3.804, -1.060, 14.034, 14.58],
        [0.980, 3.517, -0.905, 2.421, 14.60],
        [3.347, 5.847, -1.228, 43.160, 18.33],
        [0.877, 3.817, -0.928, 4.333, 18.39],
        [1.320, 5.072, -1.109, 2.526, 6.49],
        [1.247, 3.962, -1.084, 1.686, 6.49],
        [0.000, 7.504, -1.274, 57.864, 19.02],
        [0.919, 5.492, -0.963, 8.277, 19.07],
        [1.184, 4.840, -1.161, 1.416, 6.83],
        [1.126, 3.057, -1.032, 0.925, 6.83],
        [1.213, 6.142, -1.126, 12.522, 14.94],
        [1.135, 3.562, -0.837, 4.290, 14.96],
    ]
)
_PRESET_OFF_AXIS = np.array(
    [
        [2.718, 3.302, -1.245, 0.330, 3.71],
        [1.199, 2.771, -1.108, 0.195, 3.70],
        [1.087, 3.865, -1.203, 0.790, 5.66],
        [1.015, 3.249, -1.176, 0.732, 5.68],
        [0.709, 4.445, -1.295, 2.535, 10.03],
        [0.430, 3.127, -1.181, 1.150, 10.03],
        [2.092, 3.640, -1.185, 3.867, 14.16],
        [0.859, 3.480, -1.130, 3.839, 14.16],
        [1.101, 4.865, -1.294, 6.754, 17.74],
        [0.715, 3.808, -1.202, 5.367, 17.78],
        [1.172, 3.751, -1.173, 2.154, 6.33],
        [1.210, 3.719, -1.176, 2.251, 6.33],
        [0.453, 6.020, -1.338, 14.650, 18.41],
        [0.599, 5.268, -1.243, 12.290, 18.39],
        [1.041, 3.626, -1.179, 1.290, 6.65],
        [1.002, 3.334, -1.163, 1.302, 6.65],
        [1.832, 4.610, -1.209, 0.497, 14.46],
        [1.562, 4.020, -1.157, 0.000, 14.54],
    ]
)
# edge of the central 100 cm^2 disc and area-weighted mean radius of the rim between 150 and
# 200 mm, at 1000 mm
_RIM_RADIUS = 2 / 3 * (200**3 - 150**3) / (200**2 - 150**2)
_PRESET_ANGLES = np.degrees(np.arctan(np.array([np.sqrt(100 / np.pi) * 10, _RIM_RADIUS]) / 1000))

_GENERIC_ENERGIES = (4, 6, 10, 15, 18, 25)
_GENERIC_BEAMS = ("varian4", "varian6", "varian10", "varian15", "varian18", "elekta25")


def _filtration(energy: Any, thickness: np.ndarray) -> np.ndarray:
    """Transmission through tungsten and aluminium mass thicknesses [g/cm^2]."""
    return np.exp(
        -mass_attenuation("tungsten", energy) * thickness[0]
        - mass_attenuation("aluminium", energy) * thickness[1]
    )


def _continuum_bin_fluence(
    energy_edges: np.ndarray, electron_energy: float, c3: float, thickness: np.ndarray
) -> np.ndarray:
    """Integral of psi(E) / E of the attenuated thin-target continuum over each bin."""
    lo = np.maximum(energy_edges[:-1], _LOW_ENERGY_CUTOFF)
    hi = np.minimum(energy_edges[1:], electron_energy)
    bins = np.flatnonzero(hi > lo)
    fluence = np.zeros(lo.size)
    if bins.size == 0:
        return fluence
    num_pieces = np.maximum(1, np.ceil((hi[bins] - lo[bins]) / _MAX_PIECE_WIDTH)).astype(np.int64)
    piece_bin = np.repeat(bins, num_pieces)
    piece_number = np.arange(num_pieces.sum()) - np.repeat(
        np.cumsum(num_pieces) - num_pieces, num_pieces
    )
    piece_width = (hi[piece_bin] - lo[piece_bin]) / np.repeat(num_pieces, num_pieces)
    piece_lo = lo[piece_bin] + piece_number * piece_width
    half = 0.5 * piece_width
    energy = (piece_lo + half)[:, None] + half[:, None] * _GAUSS_NODES
    ratio = energy / electron_energy
    psi_thin = (1 + c3 * ratio + ratio**2) * (
        np.log(electron_energy * (electron_energy - energy) / energy + 1.65) - 0.5
    )
    psi = np.maximum(psi_thin, 0) * _filtration(energy, thickness)
    piece_fluence = half * ((psi / energy) @ _GAUSS_WEIGHTS)
    return np.bincount(piece_bin, weights=piece_fluence, minlength=lo.size)


class PhotonSpectrumAliRogers(PhotonSpectrum):
    """
    Functional form of linac photon spectra of Ali and Rogers (2012).

    The energy fluence is a thin-target bremsstrahlung spectrum with a 511 keV line, filtered
    by tungsten and aluminium (functions 12 to 14 of table 2); photons below 10 keV are
    neglected. An energy spread of the electrons is modelled with four electron energies
    ``Ee (1 +- 0.5 sigma)`` and ``Ee (1 +- 1.5 sigma)`` weighted 0.34 and 0.16.

    Every parameter is a vector with one entry, or one per off-axis angle, between which the
    normalized spectra are interpolated linearly. A ``"filter"`` softening model of a single
    entry is exact here: the mass thickness adds to ``c2^2`` (aluminium) or ``c1^2``
    (tungsten) and must not make them negative.

    Attributes
    ----------
    electron_energy : numpy.ndarray
        Mean kinetic energy of the incident electrons [MeV].
    c1, c2 : numpy.ndarray
        Square roots of the effective tungsten and aluminium thickness [g^(1/2)/cm].
    c3 : numpy.ndarray
        Coefficient of the linear term of the thin-target spectrum.
    c4 : numpy.ndarray
        Energy fluence [MeV] of the 511 keV photons relative to the unnormalized continuum.
    energy_spread : numpy.ndarray
        Standard deviation of the electron energy [% of Ee].
    off_axis_angles : numpy.ndarray
        Off-axis angles [deg] of the parameter entries.

    References
    ----------
    Ali, Rogers, Phys. Med. Biol. 57, 31 (2012).
    Ali, Rogers, Report CLRP 11-01, Carleton University (2011).
    """

    name: ClassVar[str] = "Ali-Rogers photon spectrum"

    type: Literal["aliRogers"] = "aliRogers"

    electron_energy: NDArray[Shape["*"], np.float64]
    c1: NDArray[Shape["*"], np.float64]
    c2: NDArray[Shape["*"], np.float64]
    c3: NDArray[Shape["*"], np.float64]
    c4: NDArray[Shape["*"], np.float64] = Field(default_factory=lambda: np.zeros(1))
    energy_spread: NDArray[Shape["*"], np.float64] = Field(default_factory=lambda: np.zeros(1))
    off_axis_angles: NDArray[Shape["*"], np.float64] = Field(default_factory=lambda: np.zeros(1))

    @field_validator(*_PARAMETERS, "off_axis_angles", mode="before")
    @classmethod
    def _vector(cls, value):
        if is_empty(value):
            raise ValueError("Ali-Rogers parameters must not be empty.")
        return as_vector(value)

    @model_validator(mode="after")
    def _check_parameters(self) -> "PhotonSpectrumAliRogers":
        angles = self.off_axis_angles
        for name in _PARAMETERS:
            if getattr(self, name).size not in (1, angles.size):
                alias = type(self).model_fields[name].alias
                raise ValueError(
                    f"Ali-Rogers parameter {alias} must be a finite scalar or have one entry "
                    "per off-axis angle."
                )
        if (
            np.any(self.electron_energy <= 0)
            or np.any(self.c4 < 0)
            or np.any(self.energy_spread < 0)
            or np.any(self.energy_spread >= 100 / 1.5)
        ):
            raise ValueError(
                "Ali-Rogers spectra need electronEnergy > 0, c4 >= 0 and "
                "0 <= energySpread < 66.7 %."
            )
        if np.any(np.diff(angles) <= 0) or np.any(angles < 0):
            raise ValueError(
                "The off-axis angles of the Ali-Rogers spectrum must be increasing and "
                "non-negative."
            )
        model = self.off_axis_softening
        if isinstance(model, FilterSoftening):
            self._check_filtered_thickness(model.material, model.mass_thickness)
        return self

    def _check_filtered_thickness(self, material: str, mass_thickness: Any) -> None:
        coefficient = "c1" if material == "tungsten" else "c2"
        thickness = np.min(getattr(self, coefficient) ** 2)
        lowest = np.min(mass_thickness)
        if thickness + lowest < 0:
            raise ValueError(
                f"The 'filter' off-axis softening removes {-lowest:g} g/cm^2 of {material}, "
                "more than the Ali-Rogers spectrum contains "
                f"({coefficient}^2 = {thickness:g} g/cm^2)."
            )

    def _entry_bin_fluence(
        self, i: int, energy_edges: np.ndarray, extra_thickness: Any = (0.0, 0.0)
    ) -> np.ndarray:
        def entry(values: np.ndarray) -> float:
            return values[min(i, values.size - 1)]

        electron_energy = entry(self.electron_energy)
        spread = entry(self.energy_spread) / 100
        if spread > 0:
            energies = electron_energy * (1 + np.array([-1.5, -0.5, 0.5, 1.5]) * spread)
            weights = (0.16, 0.34, 0.34, 0.16)
        else:
            energies, weights = (electron_energy,), (1.0,)
        thickness = np.array([entry(self.c1) ** 2, entry(self.c2) ** 2]) + extra_thickness
        fluence = np.zeros(energy_edges.size - 1)
        for energy, weight in zip(energies, weights):
            fluence = fluence + weight * _continuum_bin_fluence(
                energy_edges, energy, entry(self.c3), thickness
            )
        # the 511 keV line is part of psi_thin and filtered like the continuum
        line = np.flatnonzero(
            (energy_edges[:-1] <= _ANNIHILATION_ENERGY) & (energy_edges[1:] > _ANNIHILATION_ENERGY)
        )
        if line.size:
            fluence[line[0]] += (
                entry(self.c4)
                / _ANNIHILATION_ENERGY
                * _filtration(_ANNIHILATION_ENERGY, thickness)
            )
        return fluence

    def _has_off_axis_table(self) -> bool:
        return self.off_axis_angles.size > 1

    def _central_axis_bin_fluence(self, energy_edges):
        if self._has_off_axis_table():
            return self._interpolate_in_angle(0.0, energy_edges, self._entry_bin_fluence)
        return self._entry_bin_fluence(0, energy_edges)

    def _bin_fluence(self, energy_edges, off_axis_angle):
        if self._has_off_axis_table():
            return self._interpolate_in_angle(
                off_axis_angle, energy_edges, self._entry_bin_fluence
            )
        return super()._bin_fluence(energy_edges, off_axis_angle)

    def _filtered_bin_fluence(self, energy_edges, material, mass_thickness):
        self._check_filtered_thickness(material, mass_thickness)
        extra = np.array([material == "tungsten", material == "aluminium"]) * mass_thickness
        return self._entry_bin_fluence(0, energy_edges, extra)

    def _default_energy_edges(self):
        max_energy = np.max(self.electron_energy * (1 + 1.5 * self.energy_spread / 100))
        return linspace(0.0, max_energy, _NUM_DEFAULT_BINS + 1)

    @staticmethod
    def preset_names() -> list[str]:
        """Names of the presets: nine linac beams, with and without (``FFF``) flattening filter."""
        return list(_PRESET_NAMES)

    @classmethod
    def from_preset(cls, name: str) -> "PhotonSpectrumAliRogers":
        """
        Spectrum of one of the linac beams fitted by Ali and Rogers.

        The presets are an off-axis table of the central fit (up to the edge of the central
        100 cm^2 disc, 3.23 deg) and the off-axis fit (at 9.99 deg), describing all photons at
        the phantom surface at 1000 mm in a 400 mm field. The reference spectrum is therefore
        the central fit, while the spectrum on the axis itself is slightly too soft. The
        spectra without flattening filter were simulated by removing the filter from the
        same beam models.

        Parameters
        ----------
        name : str
            One of :meth:`preset_names` (case-insensitive), e.g. ``"varian6"``.
        """
        lower = [preset.lower() for preset in _PRESET_NAMES]
        if not isinstance(name, str) or name.lower() not in lower:
            raise ValueError(f"Unknown Ali-Rogers preset. Available: {', '.join(_PRESET_NAMES)}.")
        i = lower.index(name.lower())
        rows = np.stack([_PRESET_CENTRAL[i], _PRESET_OFF_AXIS[i]])
        return cls(
            c1=rows[:, 0],
            c2=rows[:, 1],
            c3=rows[:, 2],
            c4=rows[:, 3] / 100,
            electron_energy=rows[:, 4],
            off_axis_angles=_PRESET_ANGLES,
            plane="phantomSurface",
            plane_distance=1000,
            component="total",
            field_size=400,
        )

    @classmethod
    def from_nominal_energy(
        cls, energy: float, has_flattening_filter: bool = True
    ) -> "PhotonSpectrumAliRogers | FluenceSpectrumHistogram":
        """
        Create a generic spectrum of a nominal energy between 4 and 25 MV.

        At the energies of the Variant beams (4, 6, 10, 15, 18 MV) and the Elekta 25 MV beam
        the preset is returned. In between, the normalized spectra of the neighboring beams
        are interpolated linearly in the nominal energy on the energy axis scaled by the
        electron energy, with the 511 keV line kept in place.

        Parameters
        ----------
        energy : float
            Nominal energy [MV].
        has_flattening_filter : bool, optional
            False for a flattening filter free beam.

        Returns
        -------
        PhotonSpectrumAliRogers or FluenceSpectrumHistogram
            The preset, or an off-axis table histogram.
        """
        try:
            energy = as_scalar(energy)
        except ValueError:
            energy = None
        if energy is None:
            raise ValueError("The nominal energy must be a finite scalar [MV].")
        flag = np.asarray(has_flattening_filter)
        if flag.size != 1 or flag.dtype.kind not in "biuf" or flag.item() not in (0, 1):
            raise ValueError("has_flattening_filter must be True or False.")
        has_flattening_filter = bool(flag.item())
        names = [n if has_flattening_filter else n + "FFF" for n in _GENERIC_BEAMS]
        energies = _GENERIC_ENERGIES
        if not energies[0] <= energy <= energies[-1]:
            raise ValueError(
                f"No generic photon spectrum for {energy:g} MV: the Ali-Rogers presets cover "
                f"{energies[0]} to {energies[-1]} MV. Give a spectrum explicitly."
            )
        if energy in energies:
            return cls.from_preset(names[energies.index(energy)])
        high = int(np.argmax(np.array(energies) > energy))
        low = high - 1
        w = (energy - energies[low]) / (energies[high] - energies[low])
        low_beam, high_beam = cls.from_preset(names[low]), cls.from_preset(names[high])
        electron_energy = (1 - w) * low_beam.electron_energy + w * high_beam.electron_energy
        edges = linspace(
            0.0,
            np.max(electron_energy),
            int(np.ceil(np.max(electron_energy) / _MAX_PIECE_WIDTH)) + 1,
        )
        fluence = np.stack(
            [
                (1 - w) * cls._scaled_entry_fluence(low_beam, row, target, edges)
                + w * cls._scaled_entry_fluence(high_beam, row, target, edges)
                for row, target in enumerate(electron_energy)
            ]
        )
        description = "with" if has_flattening_filter else "without"
        return FluenceSpectrumHistogram(
            energy_edges=edges,
            fluence=fluence,
            off_axis_angles=low_beam.off_axis_angles,
            plane="phantomSurface",
            plane_distance=1000,
            component="total",
            field_size=400,
            title=(
                f"{energy:g} MV {description} flattening filter, interpolated between "
                f"{names[low]} and {names[high]}"
            ),
        )

    @classmethod
    def _scaled_entry_fluence(
        cls,
        preset: "PhotonSpectrumAliRogers",
        row: int,
        electron_energy: float,
        energy_edges: np.ndarray,
    ) -> np.ndarray:
        """Rebin a preset entry with the continuum scaled to ``electron_energy``, normalized."""
        parameters = {name: getattr(preset, name)[row] for name in ("c1", "c2", "c3")}
        parameters["electron_energy"] = preset.electron_energy[row]
        full = cls(**parameters, c4=preset.c4[row])
        continuum = cls(**parameters, c4=0.0)
        own_energy = parameters["electron_energy"]
        own_edges = linspace(0.0, own_energy, 101)
        full_fluence = full.get_binned_spectrum(0.0, own_edges).fluence
        continuum_fluence = continuum.get_binned_spectrum(0.0, own_edges).fluence
        outside = ~(
            (own_edges[:-1] <= _ANNIHILATION_ENERGY) & (own_edges[1:] > _ANNIHILATION_ENERGY)
        )
        line_fraction = 1 - np.sum(full_fluence[outside]) / np.sum(continuum_fluence[outside])
        scaled = continuum.get_binned_spectrum(
            0.0, energy_edges * own_energy / electron_energy
        ).fluence
        fluence = (1 - line_fraction) * scaled / np.sum(scaled)
        line = np.flatnonzero(
            (energy_edges[:-1] <= _ANNIHILATION_ENERGY) & (energy_edges[1:] > _ANNIHILATION_ENERGY)
        )[0]
        fluence[line] += line_fraction
        return fluence
