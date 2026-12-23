from typing import Any, Optional

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, field_validator, model_validator
from typing_extensions import Self

from pyRadPlan.core import PyRadPlanBaseModel


class PhotonEnergySpectrum(PyRadPlanBaseModel):
    """
    Binned photon energy spectrum.

    The validation follows matRad's ``matRad_validateSpectrum``: the energies are finite and
    positive, the fluences finite and non-negative, both have the same length and the fluences
    a positive sum. The fluence is stored as given; it is relative and normalized where it is
    used (:attr:`normalized_fluence`).

    Attributes
    ----------
    energy : np.ndarray, shape (n_bins,)
        Bin centers [MeV].
    fluence : np.ndarray, shape (n_bins,)
        Relative photon fluence per bin.
    title : str, optional
        Description of the spectrum, e.g. the title line of an EGSnrc spectrum file.
    energy_edges : np.ndarray, shape (n_bins + 1,), optional
        Bin edges [MeV], if the spectrum was read from a file of binned data.
    """

    energy: NDArray[Shape["1-*"], np.float64] = Field(description="Bin centers [MeV]")
    fluence: NDArray[Shape["1-*"], np.float64] = Field(description="Relative fluence per bin")
    title: Optional[str] = Field(default=None, description="Description of the spectrum")
    energy_edges: Optional[NDArray[Shape["2-*"], np.float64]] = Field(
        default=None, description="Bin edges [MeV]"
    )

    @field_validator("energy", "fluence", "energy_edges", mode="before")
    @classmethod
    def _as_vector(cls, v: Any) -> Any:
        if v is None:
            return v
        return np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()

    @model_validator(mode="after")
    def _check_spectrum(self) -> Self:
        if self.energy.size != self.fluence.size:
            raise ValueError("The energy spectrum needs one fluence per bin energy.")
        if not np.all(np.isfinite(self.energy) & (self.energy > 0)):
            raise ValueError("The energy spectrum needs finite, positive bin energies.")
        if not np.all(np.isfinite(self.fluence) & (self.fluence >= 0)) or not np.any(
            self.fluence > 0
        ):
            raise ValueError(
                "The energy spectrum needs finite, non-negative fluences with a positive sum."
            )
        if self.energy_edges is not None and self.energy_edges.size != self.energy.size + 1:
            raise ValueError("The energy edges need one entry more than the bin energies.")
        return self

    @property
    def normalized_fluence(self) -> np.ndarray:
        """Fluence per bin normalized to a sum of one."""
        scaled = self.fluence / self.fluence.max()
        return scaled / scaled.sum()
