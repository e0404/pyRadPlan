"""Fit of collapsed cone kernels into polar bins (ports of matRad's collapsed cone kernel code).

``fit_collapsed_cone_kernel`` is the port of ``matRad_fitCollapsedConeKernel`` and
``get_collapsed_cone_kernel`` that of ``matRad_getCollapsedConeKernel``, which combines a kernel
database for an energy spectrum and fits (and caches) the result.
"""

import os
import threading
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Literal, Union

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import minimize, minimize_scalar
from typing_extensions import Self

from pyRadPlan.core import PyRadPlanBaseModel

from ._collapsed_cone_database import (
    KernelSpectrumInfo,
    PhotonConicalKernel,
    PhotonKernelDatabase,
    combine_collapsed_cone_kernels,
    load_kernel_database,
)
from ._collapsed_cone_kernel import PhotonCollapsedConeKernel
from ._energy_spectrum import PhotonEnergySpectrum

#: Number of fitted kernels kept by :func:`get_collapsed_cone_kernel`.
MAX_CACHE_ENTRIES = 10

_KERNEL_CACHE: OrderedDict[tuple, tuple[PhotonCollapsedConeKernel, KernelSpectrumInfo]] = (
    OrderedDict()
)
_CACHE_LOCK = threading.Lock()


def drop_unknown_fields(model: type[BaseModel], data: Any, label: str) -> Any:
    """
    Remove the entries of a mapping that are no field of a model, with a warning.

    Entries are known by field name or alias. Entries that are ``None`` are removed as well,
    so the field keeps its default.

    Parameters
    ----------
    model : type[BaseModel]
        The model the mapping is validated with.
    data : Any
        The input of the model; anything but a mapping is returned unchanged.
    label : str
        Name of the settings for the warning.

    Returns
    -------
    Any
        The input without the unknown and empty entries.
    """
    if not isinstance(data, Mapping):
        return data
    known = set(model.model_fields)
    known.update(info.alias for info in model.model_fields.values() if info.alias)
    unknown = [key for key in data if key not in known]
    if unknown:
        warnings.warn(f"Ignoring unknown {label}: {', '.join(str(key) for key in unknown)}.")
    return {key: value for key, value in data.items() if key in known and value is not None}


class CollapsedConeFitSettings(PyRadPlanBaseModel):
    """
    Settings of the fit of a conical kernel into polar bins.

    Port of the settings struct of matRad's ``matRad_fitCollapsedConeKernel``. Unknown entries
    of a mapping are ignored with a warning, empty entries take their default.

    Attributes
    ----------
    num_polar_angles : int
        Number of polar bins, which must divide the number of cones of the kernel.
    min_radius : float
        Smallest radius [mm] included in the fit and in the residuals.
    num_scatter_exponentials : {1, 2}
        Number of exponential terms of the scatter component.
    scatter_fit_radius : float
        Largest radius [mm] included in the fit of the scatter component, not smaller than
        ``min_radius``.
    """

    num_polar_angles: int = Field(gt=0, description="Number of polar bins")
    min_radius: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    num_scatter_exponentials: Literal[1, 2] = 1
    scatter_fit_radius: float = Field(default=np.inf, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _drop_unknown(cls, data: Any) -> Any:
        return drop_unknown_fields(cls, data, "collapsed cone fit settings")

    @model_validator(mode="after")
    def _check_radii(self) -> Self:
        if self.scatter_fit_radius < self.min_radius:
            raise ValueError(
                f"scatter_fit_radius must not be smaller than min_radius ({self.min_radius:g} mm)."
            )
        return self


def _cones(edk: Union[PhotonConicalKernel, Mapping]) -> tuple[np.ndarray, ...]:
    """Angle edges, radius edges, primary and scatter data of a conical kernel."""
    if isinstance(edk, PhotonConicalKernel):
        return edk.angle_edges, edk.radius_edges, edk.primary, edk.scatter
    return (
        np.asarray(edk["angleEdges"], dtype=np.float64).ravel(),
        np.asarray(edk["radiusEdges"], dtype=np.float64).ravel(),
        np.atleast_2d(np.asarray(edk["primary"], dtype=np.float64)),
        np.atleast_2d(np.asarray(edk["scatter"], dtype=np.float64)),
    )


def fit_collapsed_cone_kernel(
    edk: Union[PhotonConicalKernel, Mapping],
    settings: Union[CollapsedConeFitSettings, Mapping],
) -> PhotonCollapsedConeKernel:
    """
    Collapse a conical energy deposition kernel into polar bins and fit exponentials.

    For each polar bin the primary and scatter energy fractions are taken from the Monte
    Carlo data (no renormalization) and the attenuation coefficients (and for two scatter
    terms the split of the scatter energy) are fitted to the normalized cumulative radial
    energy distribution of each component. The fit range of each component has to contain at
    least as many kernel shells (by their outer radius) as the fit has free parameters: one
    for a single exponential and three for two exponentials.

    Parameters
    ----------
    edk : PhotonConicalKernel or dict
        Conical kernel, or a dictionary with ``angleEdges`` [deg], ``radiusEdges`` [mm],
        ``primary`` and ``scatter`` (``n_cones x n_shells``).
    settings : CollapsedConeFitSettings or dict
        The fit settings: the number of polar bins (which must divide the number of cones),
        the smallest fitted radius, the number of scatter exponentials and the largest
        radius of the scatter fit.

    Returns
    -------
    PhotonCollapsedConeKernel
        The fitted kernel. ``residual`` holds per bin the maximum absolute error of the
        normalized cumulative energy for r >= min_radius (``primaryCum``, ``scatterCum``),
        r <= 10 mm (``...CumNear``) and r >= 100 mm (``...CumFar``), and the negative
        fraction of the modeled energy beyond the kernel range (``...Energy``).

    Raises
    ------
    ValueError
        If the settings are invalid for the kernel: the polar bins do not divide the cones or
        the fit range holds too few shells.
    """
    settings = CollapsedConeFitSettings.model_validate(settings)
    num_polar_angles = settings.num_polar_angles
    min_radius = settings.min_radius
    num_scatter_exponentials = settings.num_scatter_exponentials
    scatter_fit_radius = settings.scatter_fit_radius

    angle_edges, radius_edges, primary, scatter = _cones(edk)
    n_cones = primary.shape[0]
    if n_cones % num_polar_angles != 0:
        raise ValueError(
            f"num_polar_angles must be a positive integer that divides the {n_cones} kernel "
            f"cones, got {num_polar_angles}."
        )
    cones_per_bin = n_cones // num_polar_angles

    r_outer = radius_edges[1:]
    for comp, num_terms, max_radius in (
        ("primary", 1, np.inf),
        ("scatter", num_scatter_exponentials, scatter_fit_radius),
    ):
        num_shells = int(np.count_nonzero((r_outer >= min_radius) & (r_outer <= max_radius)))
        num_params = 2 * num_terms - 1
        if num_shells < num_params:
            raise ValueError(
                f"The {comp} fit needs at least {num_params} kernel shells between "
                f"{min_radius:g} and {max_radius:g} mm, but there are {num_shells}."
            )

    # Polar bins of cones_per_bin cones, with the solid angle bisectors as polar angles
    polar_edges = angle_edges[::cones_per_bin]
    cos_edges = np.cos(np.deg2rad(polar_edges))
    polar_angles = np.rad2deg(np.arccos(0.5 * (cos_edges[:-1] + cos_edges[1:])))

    # Residual masks: whole fit range, near (r <= 10 mm) and far (r >= 100 mm)
    in_fit = r_outer >= min_radius
    masks = (in_fit, in_fit & (r_outer <= 10), in_fit & (r_outer >= 100))
    suffix = ("Cum", "CumNear", "CumFar")

    results = {}
    residual = {}
    for comp, val, num_terms, max_radius in (
        ("primary", primary, 1, np.inf),
        ("scatter", scatter, num_scatter_exponentials, scatter_fit_radius),
    ):
        weight = np.zeros((num_terms, num_polar_angles))
        att = np.ones((num_terms, num_polar_angles))
        err = np.zeros((3, num_polar_angles))
        tail = np.zeros(num_polar_angles)
        for p in range(num_polar_angles):
            # Energy of the bin per radial shell and its normalized cumulative distribution
            y = val[p * cones_per_bin : (p + 1) * cones_per_bin, :].sum(axis=0)
            energy = y.sum()
            if energy <= 0:
                continue
            cum_data = np.cumsum(y) / energy
            sel = in_fit & (r_outer <= max_radius)
            frac, att[:, p] = _fit_cumulative_exponentials(r_outer[sel], cum_data[sel], num_terms)
            # The weights keep the Monte Carlo energy of the bin (no renormalization)
            weight[:, p] = energy * frac
            model = 1 - frac @ np.exp(-np.outer(att[:, p], r_outer))
            for m, mask in enumerate(masks):
                if np.any(mask):
                    err[m, p] = np.max(np.abs(model[mask] - cum_data[mask]))
            tail[p] = -frac @ np.exp(-att[:, p] * r_outer[-1])
        results[comp] = (weight, att)
        for m in range(3):
            residual[comp + suffix[m]] = err[m]
        residual[comp + "Energy"] = tail

    return PhotonCollapsedConeKernel(
        polar_angles=polar_angles,
        polar_edges=polar_edges,
        A=results["primary"][0],
        a=results["primary"][1],
        B=results["scatter"][0],
        b=results["scatter"][1],
        min_radius=float(min_radius),
        scatter_fit_radius=float(scatter_fit_radius),
        residual=residual,
    )


def get_collapsed_cone_kernel(
    database: Union[PhotonKernelDatabase, str, os.PathLike, None],
    spectrum: Union[PhotonEnergySpectrum, Mapping],
    fit_settings: Union[CollapsedConeFitSettings, Mapping],
) -> tuple[PhotonCollapsedConeKernel, KernelSpectrumInfo]:
    """
    Fitted collapsed cone kernel for a photon energy spectrum from a kernel database.

    Port of matRad's ``matRad_getCollapsedConeKernel``. The monoenergetic kernels are combined
    with the TERMA weights of the spectrum (:func:`combine_collapsed_cone_kernels`) and fitted
    per polar bin (:func:`fit_collapsed_cone_kernel`). The fit is derived data: it is cached
    for the identical database (by its content), spectrum and fit settings, so that repeated
    dose calculations do not repeat it. The cache holds the last
    :data:`MAX_CACHE_ENTRIES` kernels and is emptied by
    :func:`clear_collapsed_cone_kernel_cache`.

    Parameters
    ----------
    database : PhotonKernelDatabase or str or PathLike or None
        The kernel database or its file; ``None`` selects the water kernels shipped with
        pyRadPlan (see :func:`load_kernel_database`).
    spectrum : PhotonEnergySpectrum or dict
        The spectrum, or its ``energy`` [MeV] and ``fluence``.
    fit_settings : CollapsedConeFitSettings or dict
        The fit settings.

    Returns
    -------
    PhotonCollapsedConeKernel
        The fitted kernel.
    KernelSpectrumInfo
        The TERMA weighting of the spectrum.
    """
    if not isinstance(database, PhotonKernelDatabase):
        database = load_kernel_database(database)
    if not isinstance(spectrum, PhotonEnergySpectrum):
        spectrum = PhotonEnergySpectrum.model_validate(spectrum)
    fit_settings = CollapsedConeFitSettings.model_validate(fit_settings)

    key = (
        database.digest,
        spectrum.energy.tobytes(),
        spectrum.fluence.tobytes(),
        tuple(fit_settings.model_dump().items()),
    )
    with _CACHE_LOCK:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            _KERNEL_CACHE.move_to_end(key)
            return cached[0].model_copy(deep=True), cached[1].model_copy(deep=True)

    poly, info = combine_collapsed_cone_kernels(database, spectrum)
    kernel = fit_collapsed_cone_kernel(poly, fit_settings)

    with _CACHE_LOCK:
        _KERNEL_CACHE[key] = (kernel, info)
        while len(_KERNEL_CACHE) > MAX_CACHE_ENTRIES:
            _KERNEL_CACHE.popitem(last=False)
    return kernel.model_copy(deep=True), info.model_copy(deep=True)


def clear_collapsed_cone_kernel_cache() -> None:
    """Empty the cache of :func:`get_collapsed_cone_kernel`."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()


def _fminbnd(fun, lo: float, hi: float, xatol: float) -> tuple[float, float]:
    """
    Minimize a scalar function on an interval, like MATLAB's ``fminbnd``.

    Parameters
    ----------
    fun : callable
        Function of one variable.
    lo, hi : float
        Interval.
    xatol : float
        Absolute tolerance of the minimizer.

    Returns
    -------
    tuple[float, float]
        Minimizer and minimum.
    """
    if lo == hi:
        return lo, float(fun(lo))
    res = minimize_scalar(fun, bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    return float(res.x), float(res.fun)


def _fit_cumulative_exponentials(
    r: np.ndarray, cum_data: np.ndarray, num_terms: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit ``1 - sum_k f_k exp(-a_k r)`` to a normalized cumulative radial distribution.

    Parameters
    ----------
    r : np.ndarray
        Outer radii of the shells [mm].
    cum_data : np.ndarray
        Normalized cumulative energy at ``r``.
    num_terms : int
        Number of exponential terms (1 or 2).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Fractions ``f_k`` (summing to 1) and attenuation coefficients ``a_k`` [1/mm], in
        descending order of the coefficients.
    """
    # One term: grid search of the log coefficient, refined on the neighboring interval
    if num_terms == 1:

        def cost(log_att):
            return float(np.sum((1 - np.exp(-np.exp(log_att) * r) - cum_data) ** 2))

        log_grid = np.linspace(np.log(1e-5), np.log(20), 300)
        i_best = int(np.argmin([cost(lg) for lg in log_grid]))
        lo = log_grid[max(i_best - 1, 0)]
        hi = log_grid[min(i_best + 1, log_grid.size - 1)]
        log_att, _ = _fminbnd(cost, lo, hi, 1e-10)
        return np.ones(1), np.array([np.exp(log_att)])

    # Two terms: grid search of both log coefficients (the fraction is solved for), refined
    # with Nelder-Mead as matRad's fminsearch
    log_grid = np.linspace(np.log(1e-5), np.log(20), 80)
    best_cost = np.inf
    best_log = np.zeros(2)
    for i in range(log_grid.size):
        for j in range(i):
            c, _ = _two_term_cost(log_grid[[i, j]], r, cum_data)
            if c < best_cost:
                best_cost = c
                best_log = log_grid[[i, j]]
    res = minimize(
        lambda la: _two_term_cost(la, r, cum_data)[0],
        best_log,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxfev": 4000, "maxiter": 4000},
    )
    _, f1 = _two_term_cost(res.x, r, cum_data)
    att = np.exp(res.x)
    frac = np.array([f1, 1 - f1])
    order = np.argsort(-att, kind="stable")
    return frac[order], att[order]


def _two_term_cost(log_att, r, cum_data) -> tuple[float, float]:
    """
    Least squares cost of a two term fit with the optimal fraction of the first term.

    Parameters
    ----------
    log_att : array_like
        Logarithms of the two attenuation coefficients.
    r : np.ndarray
        Outer radii of the shells [mm].
    cum_data : np.ndarray
        Normalized cumulative energy at ``r``.

    Returns
    -------
    tuple[float, float]
        The cost and the fraction of the first term, clipped to [0, 1].
    """
    e1 = np.exp(-np.exp(log_att[0]) * r)
    e2 = np.exp(-np.exp(log_att[1]) * r)
    target = 1 - cum_data - e2
    basis = e1 - e2
    f1 = np.sum(target * basis) / max(np.sum(basis**2), np.finfo(float).tiny)
    f1 = min(max(f1, 0.0), 1.0)
    cost = np.sum((f1 * e1 + (1 - f1) * e2 - (1 - cum_data)) ** 2)
    return float(cost), float(f1)
