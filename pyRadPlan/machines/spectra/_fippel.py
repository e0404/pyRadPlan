"""Analytical photon spectrum of Fippel et al."""

from typing import ClassVar, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator
from scipy.special import gammainc

from ._base import PhotonSpectrum
from .._common import as_scalar, linspace
from ._softening import HvlSoftening, OffAxisSoftening

_NUM_DEFAULT_BINS = 100


class PhotonSpectrumFippel(PhotonSpectrum):
    """
    Photon spectrum of the virtual energy fluence model of Fippel et al (2003).

    The central axis fluence spectrum is ``p(E) ~ E^l exp(-b E)`` for
    ``min_energy <= E <= max_energy`` (equations 12 to 14). Off axis the energies are scaled
    with the half-value layer model, the default ``off_axis_softening`` of this class.

    Attributes
    ----------
    l : float
        Exponent of the energy, > -1.
    b : float
        Exponential coefficient [1/MeV], > 0.
    min_energy, max_energy : float
        Range of the photon energies [MeV].

    References
    ----------
    Fippel et al, Med. Phys. 30, 301 (2003).
    """

    name: ClassVar[str] = "Fippel virtual energy fluence spectrum"

    type: Literal["fippel"] = "fippel"

    off_axis_softening: OffAxisSoftening = Field(default_factory=HvlSoftening)
    l: float  # noqa: E741 - name of the stored parameter
    b: float
    min_energy: float = 0.0
    max_energy: float

    @field_validator("l", "b", "min_energy", "max_energy", mode="before")
    @classmethod
    def _scalar(cls, value):
        return as_scalar(value)

    @model_validator(mode="after")
    def _check_parameters(self) -> "PhotonSpectrumFippel":
        if not (self.l > -1 and self.b > 0 and 0 <= self.min_energy < self.max_energy):
            raise ValueError(
                "The Fippel spectrum needs l > -1, b > 0 and 0 <= minEnergy < maxEnergy."
            )
        return self

    def _central_axis_bin_fluence(self, energy_edges):
        clipped = np.clip(energy_edges, self.min_energy, self.max_energy)
        return np.diff(gammainc(self.l + 1, self.b * clipped))

    def _default_energy_edges(self):
        return linspace(self.min_energy, self.max_energy, _NUM_DEFAULT_BINS + 1)
