"""Uncertainty sampling and DVH bands (matRad ``matRad_sampling`` / ``matRad_samplingAnalysis``).

:func:`sample_scenarios` recomputes a plan's dose in random error scenarios, keeping the dose
only on the voxels of the analyzed structures. :func:`sampling_analysis` turns the samples into
statistics: DVH bands (mean, min, max, std and percentile DVHs), statistics of the quality
indicators, mean and standard deviation dose cubes and a gamma comparison of the nominal dose
with the mean dose.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import SimpleITK as sitk
from numpydantic import NDArray
from pydantic import Field

from pyRadPlan.core import ProgressReporter, PyRadPlanBaseModel
from pyRadPlan.result import PlanResult, QuantityDistribution
from pyRadPlan.scenarios import (
    RandomScenarioModel,
    ScenarioModel,
    ScenarioSet,
    create_scenario_model,
)

from ._dvh import DVH, _unit_symbol, ureg
from ._gamma import GammaResult, gamma_index
from ._qi import DEFAULT_REF_VOLS, QICollection, StructureQIs

logger = logging.getLogger(__name__)

#: Number of random scenarios sampled by default (matRad ``defaults.samplingScenarios``).
DEFAULT_SAMPLING_SCENARIOS = 25

#: Percentiles evaluated by default (matRad ``matRad_samplingAnalysis``).
DEFAULT_PERCENTILES: tuple[float, ...] = (0.01, 0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95, 0.99)

#: Fewer scenarios than this are flagged as insufficient for statistics (as in matRad).
MIN_SUFFICIENT_SCENARIOS = 21

Weighting = Literal["weights", "probabilities", "uniform"]

#: Default statistical weighting of the scenarios, see :func:`statistical_weights`.
DEFAULT_WEIGHTING: Weighting = "weights"

STAT_NAMES: tuple[str, ...] = ("mean", "min", "max", "std")


def statistical_weights(scenarios: ScenarioSet, weighting: Weighting = DEFAULT_WEIGHTING):
    """Return the per-scenario weights used for the sampling statistics.

    Parameters
    ----------
    scenarios : ScenarioSet
        The sampled scenarios.
    weighting : {"weights", "probabilities", "uniform"}
        ``"weights"``: the scenario weights (:attr:`ScenarioSet.weights`, ``1/n`` per CT phase
        for random samples). ``"probabilities"``: the probability density of each scenario, as
        matRad's ``matRad_samplingAnalysis`` does (``scenProb``). ``"uniform"``: equal weights.

    Returns
    -------
    np.ndarray
        Weights normalized to sum one.

    Notes
    -----
    The default ``"weights"`` uses the aggregation weights of the scenario set, as the robust
    optimization does: ``1/n`` for random samples, which already follow the error
    distribution, and the normalized densities for gridded scenarios. matRad's
    ``matRad_samplingAnalysis`` weights random samples by their density (``scenProb``) instead,
    which counts the distribution twice: for Gaussian errors the statistics then correspond to
    standard deviations smaller by a factor of sqrt(2), and the bands are narrower.
    ``"probabilities"`` reproduces matRad for comparisons.
    """
    if weighting == "weights":
        w = np.asarray(scenarios.weights, dtype=float)
    elif weighting == "probabilities":
        w = np.asarray(scenarios.probabilities, dtype=float)
    elif weighting == "uniform":
        w = np.ones(len(scenarios))
    else:
        raise ValueError("weighting must be 'weights', 'probabilities' or 'uniform'.")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"Scenario {weighting} do not sum to a positive value.")
    return w / total


def weighted_quantile(values, percentiles, weights=None) -> np.ndarray:
    """Weighted quantiles of a sample (port of matRad's ``matRad_weightedQuantile``).

    Each sorted value sits at the midpoint of its weight on the cumulative weight axis,
    ``(cumsum(w) - w / 2) / sum(w)``, and the quantiles are interpolated linearly between those
    positions. Quantiles outside the range covered by the sample are NaN, e.g. the 1st and
    99th percentile of fewer than 50 equally weighted values.

    Parameters
    ----------
    values : array_like
        Sample, 1-D, or 2-D with the samples along the first axis (one quantile set per column).
    percentiles : array_like
        Quantiles in [0, 1].
    weights : array_like, optional
        Weight per sample (along the first axis). Equal weights if not given.

    Returns
    -------
    np.ndarray
        ``(num_percentiles,)`` for 1-D values, ``(num_percentiles, num_columns)`` for 2-D.
    """
    values = np.asarray(values, dtype=float)
    percentiles = np.atleast_1d(np.asarray(percentiles, dtype=float))
    if np.any((percentiles < 0) | (percentiles > 1)):
        raise ValueError("Quantiles must not be outside [0, 1].")
    weights = np.ones(values.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (values.shape[0],):
        raise ValueError("Need one weight per sample.")

    if values.ndim == 1:
        return _weighted_quantile_1d(values, percentiles, weights)
    if values.ndim != 2:
        raise ValueError("values must be 1-D or 2-D.")
    out = np.empty((percentiles.size, values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = _weighted_quantile_1d(values[:, j], percentiles, weights)
    return out


def _weighted_quantile_1d(values, percentiles, weights) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    positions = (np.cumsum(sorted_weights) - 0.5 * sorted_weights) / np.sum(sorted_weights)
    positions, first = np.unique(positions, return_index=True)
    return np.interp(percentiles, positions, sorted_values[first], left=np.nan, right=np.nan)


def _weighted_mean(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.tensordot(w, values, axes=(0, 0))


def _weighted_std(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return the population standard deviation with normalized weights (MATLAB ``std(X, w)``)."""
    mean = _weighted_mean(values, w)
    return np.sqrt(np.maximum(_weighted_mean((values - mean) ** 2, w), 0.0))


def percentile_label(percentile: float) -> str:
    """Name of a percentile, e.g. ``P5`` or ``P12.5``."""
    return f"P{100 * percentile:g}"


# --------------------------------------------------------------------------- sampling


class SamplingResult:
    """Doses of the sampled scenarios on the voxels of the analyzed structures.

    Attributes
    ----------
    nominal : PlanResult
        Result of the nominal scenario on the CT grid.
    quantity : str
        Quantity sampled, e.g. ``"physical_dose"`` or ``"rbe_x_dose"``.
    scenarios : ScenarioSet
        The sampled scenarios.
    voxel_indices : np.ndarray
        Sorted linear indices (numpy / C order of the CT cube) of the sampled voxels.
    doses : np.ndarray
        ``(num_voxels, num_scenarios)`` float32 doses at :attr:`voxel_indices`.
    structures : dict[str, np.ndarray]
        Structures lying completely within the sampled voxels, with the rows of :attr:`doses`
        that belong to them.
    """

    def __init__(  # noqa: PLR0913
        self,
        nominal: PlanResult,
        quantity: str,
        scenarios: ScenarioSet,
        voxel_indices: np.ndarray,
        doses: np.ndarray,
        structures: dict[str, np.ndarray],
    ):
        self.nominal = nominal
        self.quantity = quantity
        self.scenarios = scenarios
        self.voxel_indices = voxel_indices
        self.doses = doses
        self.structures = structures

    @property
    def num_scenarios(self) -> int:
        """Number of sampled scenarios."""
        return int(self.doses.shape[1])

    @property
    def nominal_quantity(self) -> QuantityDistribution:
        """The sampled quantity in the nominal scenario."""
        return self.nominal.quantities[self.quantity]

    def nominal_array(self) -> np.ndarray:
        """Nominal quantity as a numpy array in (z, y, x) order."""
        return sitk.GetArrayFromImage(self.nominal_quantity.values)

    def structure_doses(self, name: str) -> np.ndarray:
        """``(num_structure_voxels, num_scenarios)`` sampled doses of one structure."""
        return self.doses[self.structures[name]]

    def nominal_structure_doses(self, name: str) -> np.ndarray:
        """Nominal doses of one structure."""
        return self.nominal_array().ravel()[self.voxel_indices[self.structures[name]]]

    def to_cube(self, values: np.ndarray, fill: float = 0.0) -> QuantityDistribution:
        """Place per-voxel values on the CT grid as a :class:`QuantityDistribution`."""
        reference = self.nominal_quantity.values
        cube = np.full(reference.GetSize()[::-1], fill, dtype=np.float64)
        cube.ravel()[self.voxel_indices] = values
        image = sitk.GetImageFromArray(cube)
        image.CopyInformation(reference)
        return QuantityDistribution(values=image)


def _sampled_quantity(result: PlanResult, quantity: Optional[str]) -> str:
    if quantity is not None:
        if quantity not in result.quantities:
            raise ValueError(
                f"Quantity '{quantity}' not in the result; available: {result.stored_quantities}"
            )
        return quantity
    for candidate in ("rbe_x_dose", "physical_dose"):
        if candidate in result.quantities:
            return candidate
    raise ValueError("The result has neither 'rbe_x_dose' nor 'physical_dose'.")


def _scenario_arrays(result: PlanResult, quantity: str, num: int) -> list[np.ndarray]:
    per_scenario = result.scenario_quantities.get(quantity)
    if per_scenario:
        images = [q for q in per_scenario if q is not None]
    else:
        images = [result.quantities[quantity]]
    if len(images) != num:
        raise RuntimeError(f"Expected {num} scenario results, got {len(images)}.")
    return [sitk.GetArrayViewFromImage(q.values) for q in images]


class _SamplingProgress(ProgressReporter):
    """Reports the sampled scenarios; a stop request ends the sampling between them."""

    console_progress = False


def random_scenario_model(
    scenario_model: Union[ScenarioModel, ScenarioSet, str, dict, None] = None,
    n_samples: int = DEFAULT_SAMPLING_SCENARIOS,
    seed: Optional[int] = None,
) -> RandomScenarioModel:
    """Random scenarios with the uncertainties of another scenario model.

    Parameters
    ----------
    scenario_model : ScenarioModel or str or dict, optional
        Model whose setup, range and CT phase uncertainties (and distribution) are taken over,
        e.g. ``pln.scenarios``. The default uncertainties (as matRad: setup 2.25 mm, range
        1 mm + 3.5 %) if not given or a :class:`ScenarioSet`.
    n_samples : int
        Number of samples.
    seed : int, optional
        Seed of the random generator.

    Returns
    -------
    RandomScenarioModel
    """
    if scenario_model is None or isinstance(scenario_model, ScenarioSet):
        return RandomScenarioModel(n_samples=n_samples, seed=seed)
    source = create_scenario_model(scenario_model)
    extra = {}
    if isinstance(source.distribution, (str, dict)):
        extra["distribution"] = deepcopy(source.distribution)
    return RandomScenarioModel(
        n_samples=n_samples,
        seed=seed,
        setup=source.setup.model_copy(deep=True),
        range=source.range.model_copy(deep=True),
        ct_phase=source.ct_phase.model_copy(deep=True),
        **extra,
    )


def _resolve_scenarios(
    scenarios: Union[ScenarioModel, ScenarioSet, str, dict, None], ct: Any
) -> ScenarioSet:
    if scenarios is None:
        scenarios = RandomScenarioModel(n_samples=DEFAULT_SAMPLING_SCENARIOS)
    if isinstance(scenarios, ScenarioSet):
        return scenarios
    return create_scenario_model(scenarios, ct).scenarios(ct)


def sample_scenarios(  # noqa: PLR0913
    ct: Any,
    cst: Any,
    stf: Any,
    pln: Any,
    weights: Optional[np.ndarray] = None,
    scenarios: Union[ScenarioModel, ScenarioSet, str, dict, None] = None,
    structures: Optional[Sequence[str]] = None,
    quantity: Optional[str] = None,
    batch_size: int = 1,
) -> SamplingResult:
    """Recompute a plan's dose in sampled error scenarios (matRad ``matRad_sampling``).

    Parameters
    ----------
    ct, cst, stf, pln
        The plan.
    weights : np.ndarray, optional
        Beamlet weights, e.g. ``result.fluence``. The weights stored in ``stf`` if not given.
    scenarios : ScenarioModel or ScenarioSet or str or dict, optional
        Scenarios to sample. Defaults to a :class:`RandomScenarioModel` with
        :data:`DEFAULT_SAMPLING_SCENARIOS` samples and the default uncertainties (as matRad, the
        plan's own scenario model is not used).
    structures : sequence of str, optional
        Structures whose voxels are kept. All structures if not given.
    quantity : str, optional
        Quantity to sample. ``"rbe_x_dose"`` if the plan has it, else ``"physical_dose"``.
    batch_size : int
        Scenarios per forward dose calculation. Each scenario of a batch is held as a full
        cube, so larger batches need more memory.

    Returns
    -------
    SamplingResult
    """
    from pyRadPlan.ct import validate_ct  # noqa: PLC0415
    from pyRadPlan.cst import validate_cst  # noqa: PLC0415
    from pyRadPlan.dose import calc_dose_forward  # noqa: PLC0415

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    ct = validate_ct(ct)
    cst = validate_cst(cst, ct=ct)

    vois = {voi.name: voi for voi in cst.vois}
    if structures is None:
        selected = list(vois)
    else:
        missing = [s for s in structures if s not in vois]
        if missing:
            raise ValueError(f"Structures not in the structure set: {missing}")
        selected = list(structures)

    # The engines' progress (beams, rays) is reported below "Nominal dose" / "Scenario".
    reporter = _SamplingProgress()
    with reporter.progress("Nominal dose", 1) as handle, reporter.nested():
        nominal = calc_dose_forward(ct, cst, stf, pln, weights, scenarios="nomScen")
        handle.advance()
    quantity = _sampled_quantity(nominal, quantity)

    voxel_indices = np.unique(
        np.concatenate([np.asarray(vois[s].indices_numpy, dtype=np.int64) for s in selected])
    )
    structure_rows: dict[str, np.ndarray] = {}
    for name, voi in vois.items():
        idx = np.asarray(voi.indices_numpy, dtype=np.int64)
        rows = np.searchsorted(voxel_indices, idx)
        if idx.size and np.all(rows < voxel_indices.size) and np.all(voxel_indices[rows] == idx):
            structure_rows[name] = rows
        elif name not in selected:
            logger.info("Structure '%s' is not completely sampled and is not analyzed.", name)

    scenario_set = _resolve_scenarios(scenarios, ct)
    num = len(scenario_set)
    doses = np.zeros((voxel_indices.size, num), dtype=np.float32)
    logger.info(
        "Sampling %d scenarios on %d voxels (%.3f GB).",
        num,
        voxel_indices.size,
        doses.nbytes / 1e9,
    )

    with reporter.progress("Scenario", num) as handle:
        for start in range(0, num, batch_size):
            batch = list(range(start, min(start + batch_size, num)))
            with reporter.nested():
                result = calc_dose_forward(
                    ct, cst, stf, pln, weights, scenarios=scenario_set.subset(batch)
                )
            for i, array in zip(batch, _scenario_arrays(result, quantity, len(batch))):
                doses[:, i] = np.asarray(array).ravel()[voxel_indices]
            logger.info("Sampled scenario %d / %d.", batch[-1] + 1, num)
            handle.advance(len(batch))

    return SamplingResult(nominal, quantity, scenario_set, voxel_indices, doses, structure_rows)


# --------------------------------------------------------------------------- DVH bands


class DVHBand(PyRadPlanBaseModel):
    """Statistics of the cumulative DVHs of one structure over sampled scenarios.

    All curves share the dose axis :attr:`bins` (left bin edges, as :attr:`DVH.bins`) and are
    cumulative volumes in percent.
    """

    name: str = Field(description="Structure name")
    unit: Any = Field(default=ureg.gray, description="Unit of the dose axis")
    bins: NDArray = Field(description="Dose axis (left bin edges)")
    nominal: NDArray = Field(description="Nominal cumulative DVH")
    mean: NDArray = Field(description="Weighted mean DVH")
    min: NDArray = Field(description="Minimum over the scenarios per dose point")
    max: NDArray = Field(description="Maximum over the scenarios per dose point")
    std: NDArray = Field(description="Weighted standard deviation per dose point")
    percentiles: tuple[float, ...] = Field(description="Percentiles in [0, 1]")
    percentile_dvhs: NDArray = Field(description="(num_percentiles, num_points) DVHs")
    scenario_dvhs: Optional[NDArray] = Field(
        default=None, description="(num_scenarios, num_points) DVHs of the scenarios"
    )
    weights: Optional[NDArray] = Field(
        default=None, description="Statistical weight per scenario (with scenario_dvhs)"
    )

    @classmethod
    def from_doses(  # noqa: PLR0913
        cls,
        name: str,
        doses: np.ndarray,
        nominal: np.ndarray,
        bin_edges: np.ndarray,
        weights: np.ndarray,
        percentiles: Sequence[float] = DEFAULT_PERCENTILES,
        unit: Any = ureg.gray,
        keep_scenarios: bool = True,
    ) -> "DVHBand":
        """Compute the band from ``(num_voxels, num_scenarios)`` doses of a structure."""
        num_points = bin_edges.size - 1
        lo, hi = float(bin_edges[0]), float(bin_edges[-1])

        def cum(values: np.ndarray) -> np.ndarray:
            # The histogram drops values above the axis; clipped into the last bin they still
            # count for every dose point below it, as in a cumulative DVH.
            return DVH.compute(
                np.clip(values, lo, hi), num_points=num_points, min_value=lo, max_value=hi
            ).cum_volume

        curves = np.stack([cum(doses[:, k]) for k in range(doses.shape[1])])
        percentiles = tuple(float(p) for p in percentiles)
        return cls(
            name=name,
            unit=unit,
            bins=bin_edges[:-1],
            nominal=cum(nominal),
            mean=_weighted_mean(curves, weights),
            min=curves.min(axis=0),
            max=curves.max(axis=0),
            std=_weighted_std(curves, weights),
            percentiles=percentiles,
            percentile_dvhs=weighted_quantile(curves, percentiles, weights),
            scenario_dvhs=curves if keep_scenarios else None,
            weights=np.asarray(weights, dtype=float) if keep_scenarios else None,
        )

    def percentile(self, percentile: float) -> np.ndarray:
        """Return the DVH of one of the computed percentiles."""
        matches = np.flatnonzero(np.isclose(self.percentiles, percentile))
        if matches.size == 0:
            raise KeyError(f"Percentile {percentile} not computed; have {self.percentiles}.")
        return self.percentile_dvhs[matches[0]]

    def confidence_levels(self) -> list[float]:
        """Levels of the bands :meth:`confidence_bands` gives, widest first."""
        return [level for level, _, _ in self.confidence_bands()]

    def confidence_band(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper DVH of the central band covering *level* (in (0, 1)).

        The ``(1 - level) / 2`` and ``(1 + level) / 2`` percentiles, e.g. P5 and P95 for 0.9,
        computed from the scenario DVHs, so any level works; without them (``keep_scenarios``
        off) only the levels of :meth:`confidence_bands`. Points outside the range the
        samples cover are NaN.
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"A confidence level must lie in (0, 1), got {level}.")
        if self.scenario_dvhs is None:
            for known, lower, upper in self.confidence_bands():
                if np.isclose(known, level):
                    return lower, upper
            raise KeyError(
                f"Level {level} needs the scenario DVHs; computed levels: "
                f"{self.confidence_levels()}."
            )
        lower, upper = weighted_quantile(
            self.scenario_dvhs, [(1.0 - level) / 2.0, (1.0 + level) / 2.0], self.weights
        )
        return lower, upper

    def confidence_bands(self) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Bands between symmetric percentile pairs, widest first.

        Pairs the i-th lowest with the i-th highest percentile (as ``matRad_plotDVHBand``).

        Returns
        -------
        list of (level, lower, upper)
            ``level`` is the covered probability, e.g. 0.9 for P5 to P95.
        """
        num = len(self.percentiles)
        bands = []
        for j in range(num // 2):
            low, high = j, num - 1 - j
            level = self.percentiles[high] - self.percentiles[low]
            bands.append((level, self.percentile_dvhs[low], self.percentile_dvhs[high]))
        return bands

    def plot(self, ax=None, cmap: str = "viridis", alpha: float = 0.35, show_legend: bool = True):
        """Plot the band: nominal DVH, mean DVH and the confidence bands.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure if not given.
        cmap : str
            Colormap the bands are colored from (widest band first).
        alpha : float
            Opacity of the bands.
        show_legend : bool
            Draw a legend.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415 - optional at runtime

        if ax is None:
            _, ax = plt.subplots()
        bands = self.confidence_bands()
        colors = plt.get_cmap(cmap)(np.linspace(0.15, 0.85, max(len(bands), 1)))
        for (level, lower, upper), color in zip(bands, colors):
            if np.all(np.isnan(lower)) or np.all(np.isnan(upper)):
                continue
            ax.fill_between(
                self.bins, lower, upper, color=color, alpha=alpha, lw=0, label=f"C{100 * level:g}"
            )
        ax.plot(self.bins, self.mean, "k--", lw=1.5, label="mean")
        ax.plot(self.bins, self.nominal, "k-", lw=2, label="nominal")
        ax.set_xlabel(f"Dose [{_unit_symbol(self.unit)}]")
        ax.set_ylabel("Volume [%]")
        ax.set_ylim(0, 100)
        ax.set_xlim(self.bins[0], self.bins[-1])
        ax.set_title(self.name)
        if show_legend:
            ax.legend()
        return ax


class DVHBandCollection(PyRadPlanBaseModel):
    """DVH bands of several structures on a common dose axis."""

    bands: list[DVHBand] = Field(default_factory=list)

    def __getitem__(self, name: str) -> DVHBand:
        for band in self.bands:
            if band.name == name:
                return band
        raise KeyError(name)

    def __iter__(self):
        return iter(self.bands)

    def __len__(self) -> int:
        return len(self.bands)

    @property
    def names(self) -> list[str]:
        """Structure names."""
        return [band.name for band in self.bands]

    def plot(self, structures: Optional[Sequence[str]] = None, ncols: int = 2, **kwargs):
        """Plot the bands of the given (default: all) structures, one panel each.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415 - optional at runtime

        names = self.names if structures is None else list(structures)
        if not names:
            raise ValueError("No structures to plot.")
        ncols = max(1, min(ncols, len(names)))
        nrows = int(np.ceil(len(names) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
        for ax, name in zip(axes.flat, names):
            self[name].plot(ax=ax, **kwargs)
        for ax in axes.flat[len(names) :]:
            ax.set_visible(False)
        fig.tight_layout()
        return fig


# --------------------------------------------------------------------------- QI statistics


class QIStatistics(PyRadPlanBaseModel):
    """Statistics of the quality indicators of one structure over the sampled scenarios.

    ``values[metric][stat]`` with ``stat`` one of ``mean``, ``min``, ``max``, ``std`` and the
    percentile labels (``P1``, ``P5``, ...).
    """

    name: str
    nominal: dict[str, float] = Field(default_factory=dict)
    values: dict[str, dict[str, float]] = Field(default_factory=dict)
    stat_names: tuple[str, ...] = ()

    @classmethod
    def from_qis(
        cls,
        name: str,
        qis: Sequence[StructureQIs],
        nominal: StructureQIs,
        weights: np.ndarray,
        percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    ) -> "QIStatistics":
        """Compute the statistics from one :class:`StructureQIs` per scenario."""
        labels = tuple(percentile_label(p) for p in percentiles)
        values: dict[str, dict[str, float]] = {}
        for metric in nominal.keys():
            sample = np.array([q[metric].value for q in qis], dtype=float)
            stats = {
                "mean": float(_weighted_mean(sample, weights)),
                "min": float(np.min(sample)),
                "max": float(np.max(sample)),
                "std": float(_weighted_std(sample, weights)),
            }
            quantiles = weighted_quantile(sample, percentiles, weights)
            stats.update({label: float(v) for label, v in zip(labels, quantiles)})
            values[metric] = stats
        return cls(
            name=name,
            nominal={m: float(nominal[m].value) for m in nominal.keys()},
            values=values,
            stat_names=("nominal", *STAT_NAMES, *labels),
        )

    def to_rows(self) -> list[list[str]]:
        """Table with one row per statistic and one column per metric, header first."""
        metrics = list(self.values)
        rows = [["", *metrics]]
        for stat in self.stat_names:
            if stat == "nominal":
                row = [self.nominal[m] for m in metrics]
            else:
                row = [self.values[m][stat] for m in metrics]
            rows.append([stat, *(f"{v:.4g}" for v in row)])
        return rows


# --------------------------------------------------------------------------- analysis


class SamplingAnalysis:
    """Statistics of a :class:`SamplingResult` (see :func:`sampling_analysis`).

    Attributes
    ----------
    dvh_bands : DVHBandCollection
    qi_statistics : dict[str, QIStatistics]
    mean, std : QuantityDistribution
        Unweighted mean and population standard deviation per voxel (zero outside the
        sampled voxels).
    mean_weighted, std_weighted : QuantityDistribution
        The same with the statistical weights.
    gamma : GammaResult or None
        Gamma index of the nominal dose (reference) against :attr:`mean_weighted`.
    weights : np.ndarray
        Normalized statistical weights of the scenarios.
    weighting : str
        How the weights were obtained (see :func:`statistical_weights`).
    percentiles : tuple of float
    sufficient_statistics : bool
        Whether there are enough scenarios for meaningful statistics (more than 20, as
        matRad).
    """

    def __init__(self, **kwargs: Any):
        self.__dict__.update(kwargs)


def sampling_analysis(  # noqa: PLR0913
    sampling: SamplingResult,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    weighting: Weighting = DEFAULT_WEIGHTING,
    num_points: int = 1000,
    max_dose: Optional[float] = None,
    ref_vols: Optional[Sequence[float]] = None,
    ref_doses: Optional[Sequence[float]] = None,
    gamma_criterion: Optional[tuple[float, float]] = (2.0, 2.0),
    keep_scenario_dvhs: bool = True,
) -> SamplingAnalysis:
    """Analyze sampled scenarios (matRad ``matRad_samplingAnalysis``).

    Parameters
    ----------
    sampling : SamplingResult
        Output of :func:`sample_scenarios`.
    percentiles : sequence of float
        Percentiles in (0, 1) for the DVH bands and QI statistics.
    weighting : {"weights", "probabilities", "uniform"}
        Statistical weights of the scenarios, see :func:`statistical_weights`.
    num_points : int
        Points of the DVH dose axis.
    max_dose : float, optional
        End of the DVH dose axis. Defaults to 1.05 times the highest dose of the nominal cube
        and of all sampled voxels (matRad uses the nominal maximum only, which cuts off
        scenario DVHs reaching higher doses).
    ref_vols : sequence of float, optional
        Reference volumes (%) for the Dx QIs. Defaults to :data:`DEFAULT_REF_VOLS`.
    ref_doses : sequence of float, optional
        Reference doses for the Vx QIs. Defaults to five doses up to the nominal maximum.
    gamma_criterion : (float, float) or None
        Gamma criterion ``(dose difference %, distance mm)``; ``None`` skips the gamma
        analysis.
    keep_scenario_dvhs : bool
        Store every scenario's DVH in the bands (for plotting single scenarios).

    Returns
    -------
    SamplingAnalysis
    """
    percentiles = tuple(float(p) for p in percentiles)
    if any(p <= 0 or p >= 1 for p in percentiles):
        raise ValueError("Percentiles must lie in (0, 1).")
    weights = statistical_weights(sampling.scenarios, weighting)
    num = sampling.num_scenarios
    sufficient = num >= MIN_SUFFICIENT_SCENARIOS
    if not sufficient:
        logger.warning("Only %d scenarios; statistics may be unreliable.", num)
    nominal_cube = sampling.nominal_array()
    if max_dose is None:
        max_dose = 1.05 * max(float(np.max(nominal_cube)), float(np.max(sampling.doses)))
    bin_edges = np.linspace(0.0, max_dose, num_points + 1)
    ref_vols = list(DEFAULT_REF_VOLS) if ref_vols is None else list(ref_vols)
    if ref_doses is None:
        ref_doses = QICollection.default_ref_doses(nominal_cube)

    bands = []
    qi_statistics = {}
    for name in sampling.structures:
        doses = sampling.structure_doses(name)
        nominal = sampling.nominal_structure_doses(name)
        bands.append(
            DVHBand.from_doses(
                name,
                doses,
                nominal,
                bin_edges,
                weights,
                percentiles,
                keep_scenarios=keep_scenario_dvhs,
            )
        )
        qis = [
            StructureQIs.from_voxels(doses[:, k], name, ref_vols=ref_vols, ref_doses=ref_doses)
            for k in range(num)
        ]
        nominal_qis = StructureQIs.from_voxels(
            nominal, name, ref_vols=ref_vols, ref_doses=ref_doses
        )
        qi_statistics[name] = QIStatistics.from_qis(name, qis, nominal_qis, weights, percentiles)

    undefined = sorted(
        {
            percentile_label(p)
            for band in bands
            for p, curve in zip(band.percentiles, band.percentile_dvhs)
            if np.all(np.isnan(curve))
        }
    )
    if undefined:
        logger.warning(
            "Percentiles %s lie outside the range covered by %d samples and are NaN.",
            undefined,
            num,
        )

    doses = sampling.doses.astype(np.float64)
    mean = sampling.to_cube(doses.mean(axis=1))
    std = sampling.to_cube(doses.std(axis=1))
    mean_weighted = sampling.to_cube(doses @ weights)
    std_weighted = sampling.to_cube(_weighted_std(doses.T, weights))

    gamma: Optional[GammaResult] = None
    if gamma_criterion is not None:
        dose_diff, dta = gamma_criterion
        logger.info("Gamma analysis nominal vs. weighted mean (%g %% / %g mm).", dose_diff, dta)
        gamma = gamma_index(
            sampling.nominal_quantity.values, mean_weighted.values, dta=dta, dose_diff=dose_diff
        )

    return SamplingAnalysis(
        dvh_bands=DVHBandCollection(bands=bands),
        qi_statistics=qi_statistics,
        mean=mean,
        std=std,
        mean_weighted=mean_weighted,
        std_weighted=std_weighted,
        gamma=gamma,
        weights=weights,
        weighting=weighting,
        percentiles=percentiles,
        sufficient_statistics=sufficient,
    )
