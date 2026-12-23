"""Particle fluence spectra of machine models, ported from matRad."""

from ._ali_rogers import PhotonSpectrumAliRogers
from ._attenuation import mass_attenuation
from ._base import BinnedSpectrum, FluenceSpectrum, PhotonSpectrum
from ._factory import FluenceSpectrumUnion, validate_fluence_spectrum
from ._fippel import PhotonSpectrumFippel
from ._histogram import FluenceSpectrumHistogram
from ._softening import FilterSoftening, HvlSoftening, NoSoftening, OffAxisSoftening

__all__ = [
    "BinnedSpectrum",
    "FluenceSpectrum",
    "FluenceSpectrumHistogram",
    "PhotonSpectrum",
    "PhotonSpectrumFippel",
    "PhotonSpectrumAliRogers",
    "FluenceSpectrumUnion",
    "validate_fluence_spectrum",
    "OffAxisSoftening",
    "NoSoftening",
    "HvlSoftening",
    "FilterSoftening",
    "mass_attenuation",
]
