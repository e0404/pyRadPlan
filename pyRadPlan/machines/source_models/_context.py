"""The machine data a source model is bound to."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from ..spectra import FluenceSpectrum, PhotonSpectrumAliRogers, validate_fluence_spectrum
from .._common import as_scalar, is_empty
from ._head_geometry import BeamGeometry


@dataclass(frozen=True, eq=False)
class SourceModelContext:
    """
    Machine data needed to bind a source model.

    Parameters
    ----------
    geometry : BeamGeometry
        Distances of the beam line.
    spectra : mapping of str to FluenceSpectrum or dict, optional
        Spectra of the machine by id, referenced by the source models.
    primary_fluence : array_like, shape (n, 2), optional
        ``[radius [mm] in the isocenter plane, value]`` of the pencil beam data.
    penumbra : float, optional
        Penumbra FWHM [mm] at the isocenter of the pencil beam data.
    energy : float, optional
        Nominal energy [MV].
    has_flattening_filter : bool, optional
        False for a flattening filter free beam.
    radiation_mode : str, optional
        Radiation mode of the machine.
    """

    geometry: BeamGeometry
    spectra: Mapping[str, Any] = field(default_factory=dict)
    primary_fluence: Optional[np.ndarray] = None
    penumbra: Optional[float] = None
    energy: Optional[float] = None
    has_flattening_filter: bool = True
    radiation_mode: str = "photons"

    def __post_init__(self) -> None:
        object.__setattr__(self, "spectra", dict(self.spectra or {}))
        fluence = self.primary_fluence
        if fluence is not None:
            fluence = None if is_empty(fluence) else np.array(fluence, dtype=np.float64)
            object.__setattr__(self, "primary_fluence", fluence)
        for name in ("penumbra", "energy"):
            object.__setattr__(self, name, as_scalar(getattr(self, name)))
        flag = self.has_flattening_filter
        object.__setattr__(self, "has_flattening_filter", True if is_empty(flag) else flag)

    def resolve_spectrum(
        self, reference: Union[str, FluenceSpectrum, dict]
    ) -> tuple[Optional[FluenceSpectrum], str]:
        """
        Spectrum of an id of the machine, or of a spectrum object or dictionary.

        For photon machines the id ``"total"`` falls back to the generic Ali-Rogers spectrum
        of the nominal energy.

        Parameters
        ----------
        reference : str, FluenceSpectrum or dict
            Spectrum id, object or dictionary.

        Returns
        -------
        spectrum : FluenceSpectrum or None
        message : str
            Why there is no spectrum, or a note on the spectrum used.
        """
        if not isinstance(reference, str):
            return validate_fluence_spectrum(reference), ""
        if reference in self.spectra:
            return validate_fluence_spectrum(self.spectra[reference]), ""
        if reference != "total":
            return None, f"The machine contains no spectrum '{reference}'."
        if self.radiation_mode != "photons" or self.energy is None:
            return None, "The machine contains no spectrum 'total'."
        try:
            spectrum = PhotonSpectrumAliRogers.from_nominal_energy(
                self.energy, self.has_flattening_filter
            )
        except ValueError as error:
            return None, str(error)
        kind = "flattened" if self.has_flattening_filter else "flattening filter free"
        return spectrum, (
            f"The machine contains no energy spectrum, the generic {self.energy:g} MV {kind} "
            "spectrum of Ali and Rogers is used."
        )
