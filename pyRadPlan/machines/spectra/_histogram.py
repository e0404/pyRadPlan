"""Tabulated fluence spectrum."""

from typing import ClassVar, Literal, Optional

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, field_validator, model_validator

from ._base import FluenceSpectrum
from .._common import as_vector, is_empty


class FluenceSpectrumHistogram(FluenceSpectrum):
    """
    Tabulated fluence spectrum of any particle (``matRad_FluenceSpectrumHistogram``).

    Rebinning assumes a constant fluence per unit energy within each bin. With several
    ``off_axis_angles`` the normalized rows of ``fluence`` are interpolated linearly in the
    angle and held constant outside; a single spectrum can be softened with
    ``off_axis_softening``.

    Attributes
    ----------
    energy_edges : numpy.ndarray, shape (n_bins + 1,)
        Bin edges [MeV]. Derived from ``energy`` if not given (edges midway between the
        centers, a single bin gets +-5 %).
    energy : numpy.ndarray, shape (n_bins,)
        Bin centers [MeV], by default the middle of the bins.
    fluence : numpy.ndarray, shape (n_angles, n_bins)
        Relative fluence per bin; a vector is accepted for one angle.
    off_axis_angles : numpy.ndarray, shape (n_angles,)
        Off-axis angles [deg] of the rows of ``fluence``.
    title : str
        Description of the spectrum.
    """

    name: ClassVar[str] = "Tabulated fluence spectrum"

    type: Literal["histogram"] = "histogram"

    energy_edges: Optional[NDArray[Shape["*"], np.float64]] = None
    energy: Optional[NDArray[Shape["*"], np.float64]] = None
    fluence: NDArray[Shape["*, *"], np.float64]
    off_axis_angles: NDArray[Shape["*"], np.float64] = Field(default_factory=lambda: np.zeros(1))
    title: str = ""

    @field_validator("energy_edges", "energy", "off_axis_angles", mode="before")
    @classmethod
    def _vector(cls, value):
        return None if is_empty(value) else as_vector(value)

    @field_validator("fluence", mode="before")
    @classmethod
    def _matrix(cls, value):
        array = np.asarray(value)
        if array.dtype.kind not in "iuf" or array.ndim > 2 or array.size == 0:
            raise ValueError("The fluence must be a numeric vector or matrix.")
        return np.atleast_2d(np.array(array, dtype=np.float64))

    @model_validator(mode="after")
    def _complete_bins(self) -> "FluenceSpectrumHistogram":
        angles, fluence = self.off_axis_angles, self.fluence
        # MATLAB files squeeze the matrix of one bin per angle to a vector (and vice versa)
        if fluence.shape[0] != angles.size and 1 in fluence.shape and angles.size == 1:
            fluence = fluence.reshape(1, -1)
        elif fluence.shape == (1, angles.size) and self.energy_edges is not None:
            if self.energy_edges.size == 2:
                fluence = fluence.reshape(-1, 1)
        if fluence.shape[0] != angles.size or np.any(np.diff(angles) <= 0) or np.any(angles < 0):
            raise ValueError(
                "The histogram spectrum needs one row of fluence per off-axis angle "
                "(increasing, >= 0)."
            )
        if not np.all(np.isfinite(fluence) & (fluence >= 0)) or np.any(fluence.sum(axis=1) <= 0):
            raise ValueError(
                "The fluence of a histogram spectrum must be non-negative with a positive sum."
            )

        edges, energy = self.energy_edges, self.energy
        if edges is None:
            if energy is None:
                raise ValueError("A histogram spectrum needs fluence and energy or energyEdges.")
            edges = self._edges_from_centers(energy)
        num_bins = fluence.shape[1]
        if edges.size != num_bins + 1 or np.any(np.diff(edges) <= 0) or edges[0] < 0:
            raise ValueError(
                "The histogram spectrum needs nBins + 1 increasing, non-negative energy bin edges."
            )
        if energy is None:
            energy = 0.5 * (edges[:-1] + edges[1:])
        if energy.size != num_bins:
            raise ValueError("The histogram spectrum needs one energy per bin.")
        self.__dict__.update(fluence=fluence, energy_edges=edges, energy=energy)
        return self

    @staticmethod
    def _edges_from_centers(energy: np.ndarray) -> np.ndarray:
        if energy.size == 1:
            return energy[0] * np.array([0.95, 1.05])
        middle = 0.5 * (energy[:-1] + energy[1:])
        first = max(0.0, 2 * energy[0] - middle[0])
        return np.concatenate(([first], middle, [2 * energy[-1] - middle[-1]]))

    def _rebin(self, row: int, energy_edges: np.ndarray) -> np.ndarray:
        cumulative = np.concatenate(([0.0], np.cumsum(self.fluence[row])))
        return np.diff(np.interp(energy_edges, self.energy_edges, cumulative))

    def _has_off_axis_table(self) -> bool:
        return self.off_axis_angles.size > 1

    def _central_axis_bin_fluence(self, energy_edges):
        if self._has_off_axis_table():
            return self._interpolate_in_angle(0.0, energy_edges, self._rebin)
        return self._rebin(0, energy_edges)

    def _bin_fluence(self, energy_edges, off_axis_angle):
        if self._has_off_axis_table():
            return self._interpolate_in_angle(off_axis_angle, energy_edges, self._rebin)
        return super()._bin_fluence(energy_edges, off_axis_angle)

    def _default_energy_edges(self):
        return self.energy_edges

    def _bin_centers(self, energy_edges):
        if np.array_equal(energy_edges, self.energy_edges):
            return self.energy
        return super()._bin_centers(energy_edges)
