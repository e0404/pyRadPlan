import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.analysis import (
    DEFAULT_PERCENTILES,
    DVHBand,
    QIStatistics,
    sample_scenarios,
    sampling_analysis,
    statistical_weights,
    weighted_quantile,
)
from pyRadPlan.analysis._qi import StructureQIs
from pyRadPlan.scenarios import RandomScenarioModel, ScenarioSet


def test_weighted_quantile_equal_weights_midpoints():
    values = np.array([4.0, 1.0, 3.0, 2.0])
    # Sorted values sit at (k + 0.5) / 4.
    np.testing.assert_allclose(
        weighted_quantile(values, [0.125, 0.375, 0.5, 0.875]), [1, 2, 2.5, 4]
    )


def test_weighted_quantile_nan_outside_sample_range():
    q = weighted_quantile(np.arange(10.0), [0.01, 0.05, 0.5, 0.99])
    assert np.isnan(q[0]) and np.isnan(q[-1])
    assert q[1] == pytest.approx(0.0)
    assert q[2] == pytest.approx(4.5)


def test_weighted_quantile_weights_shift_median():
    values = np.array([0.0, 1.0])
    assert weighted_quantile(values, [0.5], [1.0, 1.0])[0] == pytest.approx(0.5)
    assert weighted_quantile(values, [0.5], [1.0, 3.0])[0] > 0.5


def test_weighted_quantile_columns():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(200, 3))
    q = weighted_quantile(values, [0.25, 0.5, 0.75])
    assert q.shape == (3, 3)
    for j in range(3):
        np.testing.assert_allclose(q[:, j], weighted_quantile(values[:, j], [0.25, 0.5, 0.75]))
    np.testing.assert_allclose(q[1], np.median(values, axis=0), atol=0.05)


def test_weighted_quantile_rejects_bad_input():
    with pytest.raises(ValueError):
        weighted_quantile([1.0, 2.0], [1.5])
    with pytest.raises(ValueError):
        weighted_quantile([1.0, 2.0], [0.5], [1.0])


@pytest.fixture
def random_set():
    return RandomScenarioModel(n_samples=8, seed=3).scenarios()


def test_statistical_weights(random_set: ScenarioSet):
    w = statistical_weights(random_set)
    np.testing.assert_allclose(w, 1 / 8)
    p = statistical_weights(random_set, "probabilities")
    assert p.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(p, random_set.probabilities / np.sum(random_set.probabilities))
    np.testing.assert_allclose(statistical_weights(random_set, "uniform"), 1 / 8)
    with pytest.raises(ValueError):
        statistical_weights(random_set, "density")


def test_dvh_band_from_doses():
    rng = np.random.default_rng(1)
    num_scen = 60
    doses = 2.0 + 0.1 * rng.normal(size=(500, num_scen))
    nominal = np.full(500, 2.0)
    edges = np.linspace(0, 3, 301)
    w = np.full(num_scen, 1 / num_scen)
    band = DVHBand.from_doses("PTV", doses, nominal, edges, w)

    assert band.bins.shape == (300,)
    assert band.percentile_dvhs.shape == (len(DEFAULT_PERCENTILES), 300)
    assert band.scenario_dvhs.shape == (num_scen, 300)
    np.testing.assert_allclose(band.mean, band.scenario_dvhs.mean(axis=0))
    assert np.all(band.min <= band.mean + 1e-12) and np.all(band.mean <= band.max + 1e-12)
    finite = band.percentile_dvhs[~np.isnan(band.percentile_dvhs).any(axis=1)]
    assert np.all(np.diff(finite, axis=0) >= -1e-12)
    assert band.nominal[0] == pytest.approx(100.0)
    np.testing.assert_allclose(band.percentile(0.5), band.percentile_dvhs[4])

    levels = [level for level, _, _ in band.confidence_bands()]
    np.testing.assert_allclose(levels, [0.98, 0.9, 0.75, 0.5])
    band.plot()


def test_dvh_band_confidence_band_at_any_level():
    rng = np.random.default_rng(2)
    num_scen = 30
    doses = 2.0 + 0.1 * rng.normal(size=(200, num_scen))
    edges = np.linspace(0, 3, 101)
    w = np.full(num_scen, 1 / num_scen)
    band = DVHBand.from_doses("PTV", doses, np.full(200, 2.0), edges, w)

    assert band.confidence_levels() == pytest.approx([0.98, 0.9, 0.75, 0.5])
    for level, lower, upper in band.confidence_bands():
        got_lower, got_upper = band.confidence_band(level)
        np.testing.assert_allclose(got_lower, lower, rtol=1e-12)
        np.testing.assert_allclose(got_upper, upper, rtol=1e-12)
    lower, upper = band.confidence_band(0.68)
    np.testing.assert_allclose(
        np.stack([lower, upper]), weighted_quantile(band.scenario_dvhs, [0.16, 0.84], w)
    )
    assert np.all(lower <= upper + 1e-12)
    # 30 equally weighted samples cover levels up to 1 - 1 / 30.
    assert np.all(np.isnan(band.confidence_band(0.98)[0]))
    with pytest.raises(ValueError, match="confidence level"):
        band.confidence_band(1.0)

    kept = DVHBand.from_doses("PTV", doses, np.full(200, 2.0), edges, w, keep_scenarios=False)
    np.testing.assert_allclose(kept.confidence_band(0.9)[0], band.confidence_band(0.9)[0])
    with pytest.raises(KeyError, match="scenario DVHs"):
        kept.confidence_band(0.68)


def test_dvh_band_dose_axis_below_max_dose():
    doses = np.array([[1.0, 1.0], [2.0, 5.0], [3.0, 9.0]])
    edges = np.linspace(0, 4, 5)
    band = DVHBand.from_doses("PTV", doses, doses[:, 0], edges, np.array([0.5, 0.5]))
    np.testing.assert_allclose(band.scenario_dvhs[1], [100, 100, 200 / 3, 200 / 3])
    np.testing.assert_allclose(band.nominal, [100, 100, 200 / 3, 100 / 3])


def test_qi_statistics():
    rng = np.random.default_rng(2)
    doses = 2.0 + 0.1 * rng.normal(size=(100, 30))
    qis = [StructureQIs.from_voxels(doses[:, k], "PTV") for k in range(30)]
    nominal = StructureQIs.from_voxels(np.full(100, 2.0), "PTV")
    stats = QIStatistics.from_qis("PTV", qis, nominal, np.full(30, 1 / 30), (0.25, 0.75))

    means = np.array([q["mean"].value for q in qis])
    assert stats.values["mean"]["mean"] == pytest.approx(means.mean())
    assert stats.values["mean"]["min"] == pytest.approx(means.min())
    assert stats.values["D95"]["P25"] <= stats.values["D95"]["P75"]
    assert stats.nominal["mean"] == pytest.approx(2.0)
    rows = stats.to_rows()
    assert rows[0][1:] == list(nominal.keys())
    assert [r[0] for r in rows[1:]] == ["nominal", "mean", "min", "max", "std", "P25", "P75"]


@pytest.fixture
def proton_plan(test_data_protons_raw):
    from pyRadPlan.plan import validate_pln
    from pyRadPlan.stf import validate_stf
    from pyRadPlan.ct import validate_ct
    from pyRadPlan.cst import validate_cst

    tmp = test_data_protons_raw
    pln = validate_pln(tmp["pln"])
    pln.prop_dose_calc["dosimetric_lateral_cutoff"] = 0.995
    pln.prop_dose_calc["lateral_model"] = "single"
    ct = validate_ct(tmp["ct"])
    cst = validate_cst(tmp["cst"], ct=ct)
    stf = validate_stf(tmp["stf"])
    return ct, cst, stf, pln


def test_sampling_end_to_end(proton_plan):
    ct, cst, stf, pln = proton_plan
    model = RandomScenarioModel(n_samples=4, seed=0)
    sampling = sample_scenarios(ct, cst, stf, pln, scenarios=model, batch_size=2)

    names = [voi.name for voi in cst.vois]
    assert sorted(sampling.structures) == sorted(names)
    assert sampling.doses.shape == (sampling.voxel_indices.size, 4)
    assert sampling.doses.dtype == np.float32

    nominal = sampling.nominal_array()
    target = names[0]
    idx = cst.vois[0].indices_numpy
    np.testing.assert_allclose(sampling.nominal_structure_doses(target), nominal.ravel()[idx])

    single = sample_scenarios(ct, cst, stf, pln, scenarios=sampling.scenarios, batch_size=1)
    np.testing.assert_allclose(single.doses, sampling.doses)

    analysis = sampling_analysis(sampling, num_points=200)
    assert analysis.dvh_bands.names == list(sampling.structures)
    assert not analysis.sufficient_statistics
    np.testing.assert_allclose(analysis.weights, 0.25)

    mean = sitk.GetArrayFromImage(analysis.mean_weighted.values).ravel()
    np.testing.assert_allclose(
        mean[sampling.voxel_indices], sampling.doses.astype(float).mean(axis=1), rtol=1e-6
    )
    outside = np.setdiff1d(np.arange(mean.size), sampling.voxel_indices)
    assert np.all(mean[outside] == 0)
    std = sitk.GetArrayFromImage(analysis.std.values).ravel()
    np.testing.assert_allclose(
        std[sampling.voxel_indices], sampling.doses.astype(float).std(axis=1), rtol=1e-5
    )

    assert analysis.gamma is not None
    assert set(analysis.qi_statistics) == set(sampling.structures)
    analysis.dvh_bands.plot()


def test_sampling_structure_selection(proton_plan):
    ct, cst, stf, pln = proton_plan
    target = cst.vois[0].name
    sampling = sample_scenarios(
        ct, cst, stf, pln, scenarios=RandomScenarioModel(n_samples=2, seed=0), structures=[target]
    )
    assert target in sampling.structures
    assert sampling.voxel_indices.size == np.unique(cst.vois[0].indices_numpy).size
    with pytest.raises(ValueError):
        sample_scenarios(ct, cst, stf, pln, structures=["does-not-exist"])


def test_sampling_analysis_without_gamma(proton_plan):
    ct, cst, stf, pln = proton_plan
    sampling = sample_scenarios(ct, cst, stf, pln, scenarios=RandomScenarioModel(n_samples=2))
    analysis = sampling_analysis(sampling, gamma_criterion=None, keep_scenario_dvhs=False)
    assert analysis.gamma is None
    assert all(band.scenario_dvhs is None for band in analysis.dvh_bands)
    with pytest.raises(ValueError):
        sampling_analysis(sampling, percentiles=(0.0, 0.5))
