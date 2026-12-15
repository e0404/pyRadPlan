"""Database of monoenergetic collapsed cone kernels and their combination for a spectrum."""

import functools
import hashlib
import os
import sys
from typing import Any, Optional, Union

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field, field_validator, model_validator
from pymatreader import read_mat
from typing_extensions import Self

from pyRadPlan.core import PyRadPlanBaseModel

from ._energy_spectrum import PhotonEnergySpectrum

if sys.version_info < (3, 10):
    import importlib_resources as resources  # Backport for older versions
else:
    from importlib import resources

DEFAULT_KERNEL_DATABASE = resources.files("pyRadPlan.data.kernels").joinpath(
    "photons_collapsedCone_kernelDatabase_water.mat"
)


def _as_vector(v: Any) -> np.ndarray:
    return np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()


def _empty_char_as_string(v: Any) -> Any:
    # An empty MATLAB char ('') is read as an empty array
    return "" if getattr(v, "size", None) == 0 else v


class PhotonConicalKernel(PyRadPlanBaseModel):
    """
    Energy deposition kernel in cones and radial shells for one photon energy.

    The kernel of the database is monoenergetic. The combination for a spectrum is a
    polyenergetic kernel of the same form with the mean energy of the weighted kernels. The
    field aliases follow matRad's ``edkDatabase.kernels`` struct.

    Attributes
    ----------
    energy : float
        Photon energy [MeV] (mean energy for a polyenergetic kernel).
    angle_edges : np.ndarray, shape (n_cones + 1,)
        Polar edges of the cones [deg].
    radius_edges : np.ndarray, shape (n_shells + 1,)
        Radial edges of the shells [mm of water].
    primary, scatter : np.ndarray, shape (n_cones, n_shells)
        Energy fraction of the primary and the scatter component deposited per cone and shell.
    num_histories : float, optional
        Number of Monte Carlo histories of the kernel.
    primary_rel_unc, scatter_rel_unc, total_rel_unc : np.ndarray, shape (n_cones, n_shells), optional
        Relative statistical uncertainties of the Monte Carlo data.
    """

    energy: float = Field(gt=0.0, description="Photon energy [MeV]")
    angle_edges: NDArray[Shape["2-*"], np.float64] = Field(description="Polar cone edges [deg]")
    radius_edges: NDArray[Shape["2-*"], np.float64] = Field(
        description="Radial shell edges [mm of water]"
    )
    primary: NDArray[Shape["1-*, 1-*"], np.float64] = Field(
        description="Primary energy fraction per cone and shell"
    )
    scatter: NDArray[Shape["1-*, 1-*"], np.float64] = Field(
        description="Scatter energy fraction per cone and shell"
    )
    num_histories: Optional[float] = Field(default=None, description="Monte Carlo histories")
    primary_rel_unc: Optional[NDArray[Shape["1-*, 1-*"], np.float64]] = None
    scatter_rel_unc: Optional[NDArray[Shape["1-*, 1-*"], np.float64]] = None
    total_rel_unc: Optional[NDArray[Shape["1-*, 1-*"], np.float64]] = None

    @property
    def total(self) -> np.ndarray:
        """Total energy fraction per cone and shell."""
        return self.primary + self.scatter

    @field_validator("angle_edges", "radius_edges", mode="before")
    @classmethod
    def _edges_as_vector(cls, v: Any) -> np.ndarray:
        return _as_vector(v)

    @field_validator("primary", "scatter", "primary_rel_unc", "scatter_rel_unc",
                     "total_rel_unc", mode="before")  # fmt: skip
    @classmethod
    def _as_matrix(cls, v: Any) -> Any:
        return None if v is None else np.atleast_2d(np.asarray(v, dtype=np.float64))

    @model_validator(mode="after")
    def _check_shapes(self) -> Self:
        shape = (self.angle_edges.size - 1, self.radius_edges.size - 1)
        if np.any(np.diff(self.angle_edges) <= 0) or np.any(np.diff(self.radius_edges) <= 0):
            raise ValueError("The cone and shell edges of a kernel must be increasing.")
        for name in ("primary", "scatter", "primary_rel_unc", "scatter_rel_unc", "total_rel_unc"):
            value = getattr(self, name)
            if value is not None and value.shape != shape:
                raise ValueError(f"{name} must have one row per cone and one column per shell.")
        return self


class PhotonAttenuationData(PyRadPlanBaseModel):
    """
    Mass attenuation coefficients of the kernel medium.

    Attributes
    ----------
    energy : np.ndarray, shape (n_energies,)
        Photon energies [MeV], increasing.
    mu_rho : np.ndarray, shape (n_energies,)
        Mass attenuation coefficients [cm^2/g].
    unit : str
        Unit of ``mu_rho``.
    source : str
        Source of the data.
    """

    energy: NDArray[Shape["2-*"], np.float64] = Field(description="Photon energies [MeV]")
    mu_rho: NDArray[Shape["2-*"], np.float64] = Field(
        description="Mass attenuation coefficients [cm^2/g]"
    )
    unit: str = "cm^2/g"
    source: str = ""

    @field_validator("energy", "mu_rho", mode="before")
    @classmethod
    def _as_vector(cls, v: Any) -> np.ndarray:
        return _as_vector(v)

    @field_validator("unit", "source", mode="before")
    @classmethod
    def _empty_char(cls, v: Any) -> Any:
        return _empty_char_as_string(v)

    @model_validator(mode="after")
    def _check_data(self) -> Self:
        if self.energy.size != self.mu_rho.size:
            raise ValueError("The attenuation data needs one coefficient per energy.")
        if np.any(self.energy <= 0) or np.any(np.diff(self.energy) <= 0):
            raise ValueError("The attenuation energies must be positive and increasing.")
        if not np.all(np.isfinite(self.mu_rho) & (self.mu_rho > 0)):
            raise ValueError("The mass attenuation coefficients must be finite and positive.")
        return self


class PhotonKernelDatabaseMeta(PyRadPlanBaseModel):
    """Description of a kernel database (matRad's ``edkDatabase.meta``)."""

    description: str = ""
    material: str = ""
    source: str = ""
    radial_unit: str = ""
    created: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _empty_char(cls, v: Any) -> Any:
        return _empty_char_as_string(v)


class PhotonKernelDatabase(PyRadPlanBaseModel):
    """
    Database of monoenergetic energy deposition kernels and the attenuation of their medium.

    Port of matRad's ``edkDatabase``. The kernels share the cone and shell geometry. The
    database is combined with a photon energy spectrum into the polyenergetic kernel that is
    fitted per polar bin (:func:`get_collapsed_cone_kernel`).

    Attributes
    ----------
    meta : PhotonKernelDatabaseMeta
        Description of the data.
    kernels : list[PhotonConicalKernel]
        The monoenergetic kernels.
    attenuation : PhotonAttenuationData
        Mass attenuation coefficients of the medium.
    """

    meta: PhotonKernelDatabaseMeta = Field(default_factory=PhotonKernelDatabaseMeta)
    kernels: list[PhotonConicalKernel] = Field(min_length=1)
    attenuation: PhotonAttenuationData

    @model_validator(mode="after")
    def _check_geometry(self) -> Self:
        first = self.kernels[0]
        for kernel in self.kernels[1:]:
            if not (
                np.array_equal(kernel.angle_edges, first.angle_edges)
                and np.array_equal(kernel.radius_edges, first.radius_edges)
            ):
                raise ValueError("All kernels of the database must share the same geometry.")
        energies = [kernel.energy for kernel in self.kernels]
        if len(set(energies)) != len(energies):
            raise ValueError("The kernels of the database must have distinct energies.")
        return self

    @property
    def energies(self) -> np.ndarray:
        """Energies of the kernels [MeV], in the order of ``kernels``."""
        return np.array([kernel.energy for kernel in self.kernels])

    @property
    def digest(self) -> str:
        """Hash of the kernel and attenuation data, which identifies the database."""
        h = hashlib.sha256()
        for kernel in self.kernels:
            h.update(np.float64(kernel.energy).tobytes())
            for array in (kernel.angle_edges, kernel.radius_edges, kernel.primary,
                          kernel.scatter):  # fmt: skip
                h.update(np.ascontiguousarray(array).tobytes())
        h.update(self.attenuation.energy.tobytes())
        h.update(self.attenuation.mu_rho.tobytes())
        return h.hexdigest()


class KernelSpectrumInfo(PyRadPlanBaseModel):
    """
    TERMA weighting of an energy spectrum in the combination with a kernel database.

    Attributes
    ----------
    energy, fluence : np.ndarray, shape (n_bins,)
        The spectrum, with the fluence normalized to a sum of one.
    mu_rho : np.ndarray, shape (n_bins,)
        Mass attenuation coefficients of the bin energies [cm^2/g].
    terma_weight : np.ndarray, shape (n_bins,)
        Fraction of the TERMA of each bin, ``fluence * energy * mu_rho`` normalized to one.
    kernel_energies : np.ndarray, shape (n_kernels,)
        Energies of the kernels of the database [MeV], increasing.
    kernel_weights : np.ndarray, shape (n_kernels,)
        Weight of each kernel in the polyenergetic kernel (sum one).
    terma_below_range, terma_above_range : float
        Fractions of the TERMA below the lowest and above the highest kernel energy; those
        bins use the kernel of the closest energy.
    """

    energy: NDArray[Shape["1-*"], np.float64]
    fluence: NDArray[Shape["1-*"], np.float64]
    mu_rho: NDArray[Shape["1-*"], np.float64]
    terma_weight: NDArray[Shape["1-*"], np.float64]
    kernel_energies: NDArray[Shape["1-*"], np.float64]
    kernel_weights: NDArray[Shape["1-*"], np.float64]
    terma_below_range: float
    terma_above_range: float

    @property
    def mean_energy(self) -> float:
        """Mean energy of the weighted kernels [MeV]."""
        return float(np.sum(self.kernel_weights * self.kernel_energies))


def _database_from_mat(data: dict) -> dict:
    """Convert the variable ``edkDatabase`` read by ``read_mat`` to the model's input."""
    kernels = data["kernels"]
    energy = _as_vector(kernels["energy"])
    n = energy.size

    def per_kernel(key: str) -> list:
        if key not in kernels:
            return [None] * n
        values = np.asarray(kernels[key])
        return list(values[None] if n == 1 else values)

    names = {
        "angle_edges": "angleEdges",
        "radius_edges": "radiusEdges",
        "primary": "primary",
        "scatter": "scatter",
        "num_histories": "numHistories",
        "primary_rel_unc": "primaryRelUnc",
        "scatter_rel_unc": "scatterRelUnc",
        "total_rel_unc": "totalRelUnc",
    }
    columns = {name: per_kernel(key) for name, key in names.items()}
    return {
        "meta": data.get("meta", {}),
        "kernels": [
            {"energy": energy[i], **{name: column[i] for name, column in columns.items()}}
            for i in range(n)
        ],
        "attenuation": data["attenuation"],
    }


@functools.lru_cache(maxsize=4)
def _read_database(path: str, mtime_ns: int, size: int) -> PhotonKernelDatabase:
    data = read_mat(path)
    if "edkDatabase" not in data:
        raise ValueError(
            f"File {path} does not contain a collapsed cone kernel database "
            "(variable edkDatabase)!"
        )
    try:
        return PhotonKernelDatabase.model_validate(_database_from_mat(data["edkDatabase"]))
    except (KeyError, ValueError) as err:
        raise ValueError(f"Invalid collapsed cone kernel database {path}: {err}") from err


def load_kernel_database(
    filename: Union[str, os.PathLike, None] = None,
) -> PhotonKernelDatabase:
    """
    Read a matRad collapsed cone kernel database file (variable ``edkDatabase``).

    The database is kept in memory per file: a file is read again when it changes on disk.
    The returned object is shared and must not be modified.

    Parameters
    ----------
    filename : str or PathLike, optional
        Database file. Default: the water kernels shipped with pyRadPlan, computed with
        EGSnrc/EDKnrc for 18 energies between 0.1 and 25 MeV.

    Returns
    -------
    PhotonKernelDatabase
        The monoenergetic kernels, their attenuation data and the meta data.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file contains no valid database.
    """
    path = os.path.abspath(os.fspath(DEFAULT_KERNEL_DATABASE if filename is None else filename))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Collapsed cone kernel database {path} not found!")
    info = os.stat(path)
    return _read_database(path, info.st_mtime_ns, info.st_size)


def combine_collapsed_cone_kernels(
    database: PhotonKernelDatabase,
    spectrum: Union[PhotonEnergySpectrum, dict],
) -> tuple[PhotonConicalKernel, KernelSpectrumInfo]:
    """
    Combine the monoenergetic kernels of a database for a photon energy spectrum.

    Port of matRad's ``matRad_combineCollapsedConeKernel``. Each spectral bin contributes with
    its fraction of the TERMA in water, ``fluence * E * mu/rho(E)``, where ``mu/rho`` is
    interpolated log-log (and extrapolated) from the attenuation data. The weight of a bin is
    distributed linearly to the two neighboring kernel energies of the database; bins outside
    the energy range of the database use the kernel of the closest energy, and their TERMA
    fraction is reported.

    Parameters
    ----------
    database : PhotonKernelDatabase
        The kernel database.
    spectrum : PhotonEnergySpectrum or dict
        The spectrum, or its ``energy`` [MeV] and ``fluence``.

    Returns
    -------
    PhotonConicalKernel
        The polyenergetic kernel per unit TERMA, with the mean energy of the kernels.
    KernelSpectrumInfo
        The TERMA weighting of the spectrum.

    References
    ----------
    .. [1] Ahnesjo, Med. Phys. 16, 577 (1989)
    """
    if not isinstance(spectrum, PhotonEnergySpectrum):
        spectrum = PhotonEnergySpectrum.model_validate(spectrum)
    energy = spectrum.energy
    fluence = spectrum.normalized_fluence

    order = np.argsort(database.energies)
    kernels = [database.kernels[i] for i in order]
    kernel_energies = database.energies[order]

    att = database.attenuation
    log_att_e = np.log(att.energy)
    log_mu = np.log(att.mu_rho)
    log_e = np.log(energy)
    log_mu_bins = np.interp(log_e, log_att_e, log_mu)
    below = log_e < log_att_e[0]
    above = log_e > log_att_e[-1]
    log_mu_bins[below] = log_mu[0] + (log_e[below] - log_att_e[0]) * (log_mu[1] - log_mu[0]) / (
        log_att_e[1] - log_att_e[0]
    )
    log_mu_bins[above] = log_mu[-1] + (log_e[above] - log_att_e[-1]) * (
        log_mu[-1] - log_mu[-2]
    ) / (log_att_e[-1] - log_att_e[-2])
    mu_rho = np.exp(log_mu_bins)

    terma_weight = fluence * energy * mu_rho
    terma_weight = terma_weight / terma_weight.sum()

    kernel_weights = np.zeros(len(kernels))
    clamped = np.clip(energy, kernel_energies[0], kernel_energies[-1])
    for e, w in zip(clamped, terma_weight):
        i_high = int(np.searchsorted(kernel_energies, e, side="left"))
        if kernel_energies[i_high] == e:
            kernel_weights[i_high] += w
        else:
            f = (e - kernel_energies[i_high - 1]) / (
                kernel_energies[i_high] - kernel_energies[i_high - 1]
            )
            kernel_weights[i_high - 1] += (1 - f) * w
            kernel_weights[i_high] += f * w

    info = KernelSpectrumInfo(
        energy=energy,
        fluence=fluence,
        mu_rho=mu_rho,
        terma_weight=terma_weight,
        kernel_energies=kernel_energies,
        kernel_weights=kernel_weights,
        terma_below_range=float(terma_weight[energy < kernel_energies[0]].sum()),
        terma_above_range=float(terma_weight[energy > kernel_energies[-1]].sum()),
    )
    poly = PhotonConicalKernel(
        energy=info.mean_energy,
        angle_edges=kernels[0].angle_edges,
        radius_edges=kernels[0].radius_edges,
        primary=np.tensordot(kernel_weights, np.stack([k.primary for k in kernels]), axes=1),
        scatter=np.tensordot(kernel_weights, np.stack([k.scatter for k in kernels]), axes=1),
    )
    return poly, info
