"""Robust terms in the non-linear fluence planning problem."""

import logging
from typing import Literal

import array_api_compat
import numpy as np
import pytest

from pyRadPlan.core import xp_utils
from pyRadPlan.ct import validate_ct
from pyRadPlan.cst import validate_cst
from pyRadPlan.dij import validate_dij
from pyRadPlan.optimization.objectives import (
    SquaredDeviation,
    SquaredOverdosing,
    SquaredUnderdosing,
)
from pyRadPlan.optimization.objectives.outcome import OutcomeObjective
from pyRadPlan.optimization.problems import NonLinearFluencePlanningProblem
from pyRadPlan.optimization.robustness import (
    RobustnessOperator,
    RobustnessOptions,
    ScenarioStack,
    _factory,
    register_robustness_operator,
)
from pyRadPlan.quantities import QuantityResolver
from pyRadPlan.scenarios import (
    CTPhaseUncertainty,
    RangeUncertainty,
    ScenarioSet,
    SetupUncertainty,
)
from pyRadPlan.stf import validate_stf

# Scales the matrix to doses of order one for fluences of order one.
DOSE_SCALE = 1000.0
SCALES = (1.0, 0.85, 1.2)
WEIGHTS = (0.5, 0.3, 0.2)


class _SquaredScenarioSum(RobustnessOperator):
    """Test composite: ``sum_s w_s (sum_j p_j f_js)^2``, coupling the entries per scenario."""

    name = "test_squared_scenario_sum"
    scope = "composite"

    def _totals(self, entries, values):
        xp = array_api_compat.array_namespace(values[0])
        total = None
        for entry, value in zip(entries, values):
            objective = entry.objective
            f = xp.stack(
                [objective.compute_objective(value[s, ...]) for s in range(self.num_scenarios)]
            )
            total = objective.priority * f if total is None else total + objective.priority * f
        return xp, total, xp.asarray(np.asarray(self.weights), dtype=total.dtype)

    def evaluate(self, entries, values):
        self._check(entries, values)
        xp, total, weights = self._totals(entries, values)
        return xp.sum(weights * total**2)

    def gradient(self, entries, values):
        self._check(entries, values)
        xp, total, weights = self._totals(entries, values)
        coefficient = 2.0 * weights * total
        grads = []
        for entry, value in zip(entries, values):
            objective = entry.objective
            g = xp.stack(
                [objective.compute_gradient(value[s, ...]) for s in range(self.num_scenarios)]
            )
            grads.append(objective.priority * coefficient[:, None] * g)
        return grads


class _Spread(SquaredDeviation):
    """Test scenario-aware objective: weighted spread of the voxel values over the scenarios."""

    scenario_aware = True

    def compute_objective(self, values, weights=None):
        xp = array_api_compat.array_namespace(values)
        w = xp.asarray(np.asarray(weights), dtype=values.dtype)[:, None]
        mean = xp.sum(values * w, axis=0)
        return xp.sum(w * (values - mean) ** 2) / values.shape[1]

    def compute_gradient(self, values, weights=None):
        xp = array_api_compat.array_namespace(values)
        w = xp.asarray(np.asarray(weights), dtype=values.dtype)[:, None]
        mean = xp.sum(values * w, axis=0)
        return 2.0 * w * (values - mean) / values.shape[1]


@pytest.fixture
def composite_operator():
    register_robustness_operator(_SquaredScenarioSum)
    yield _SquaredScenarioSum.name
    _factory._OPERATORS.pop(_SquaredScenarioSum.name, None)
    _factory._ALIASES.pop(_SquaredScenarioSum.name, None)


@pytest.fixture
def proton_case(test_data_protons_raw):
    """
    The small proton case with its physical-dose matrix only.

    The dose grid is placed on the CT (the stored one lacks the CT's origin, which would move
    the target off its dose when the structures are resampled onto it).
    """
    tmp = test_data_protons_raw
    pln = tmp["pln"]
    ct = validate_ct(tmp["ct"])
    cst = validate_cst(tmp["cst"], ct=ct)
    stf = validate_stf(tmp["stf"])
    dij = validate_dij(tmp["dij"])
    dij.dose_grid = ct.grid
    for name in dij.quantities:
        if name != "physical_dose":
            setattr(dij, name, None)
    return pln, ct, cst, stf, dij


def _scenario_set():
    return ScenarioSet.from_points(
        (CTPhaseUncertainty(), SetupUncertainty(), RangeUncertainty()),
        {"setup": [[0, 0, 0], [3, 0, 0], [-3, 0, 0]]},
        weights=list(WEIGHTS),
    )


def _dij_with(dij, scales, scenarios=None):
    """Copy of ``dij`` with one scaled copy of its matrix per scenario slot."""
    base = DOSE_SCALE * dij.physical_dose.flat[0]
    out = dij.model_copy(deep=True)
    container = np.empty((len(scales),), dtype=object)
    for i, scale in enumerate(scales):
        container[i] = scale * base
    out.physical_dose = container
    out.scenarios = scenarios
    return out


def _problem(case, dij, cst=None, **prop_opt):
    pln, ct, case_cst, stf, _ = case
    pln = dict(pln)
    pln["prop_opt"] = {
        "solver": {"name": "scipy", "max_iter": 1, "display": False},
        "convert_dose_objectives": False,
        **prop_opt,
    }
    prob = NonLinearFluencePlanningProblem(pln)
    prob._ct = ct
    prob._cst = case_cst if cst is None else cst
    prob._stf = stf
    prob._dij = dij
    prob._initialize()
    return prob


def _set_robustness(cst, robustness):
    for voi in cst.vois:
        for obj in voi.objectives:
            obj.robustness = robustness


def _fluence(prob, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 1.0, prob._dij.total_num_of_bixels)
    return xp_utils.from_numpy(prob._array_backend, x)


def _value(prob, x):
    return float(prob._objective_function(x))


def test_none_evaluates_only_the_nominal_scenario(proton_case):
    pln, ct, cst, stf, dij = proton_case
    single = _problem(proton_case, _dij_with(dij, (1.0,)))
    robust = _problem(proton_case, _dij_with(dij, SCALES, _scenario_set()))
    x = _fluence(single)

    assert _value(robust, x) == pytest.approx(_value(single, x), rel=1e-12)
    nominal = [int(i) for i in robust._scenario_set.nominal_indices()]
    assert nominal == [0]
    for q in robust._quantities:
        assert q.scenarios.tolist() == nominal
        assert all(q._q_cache.flat[s] is None for s in range(1, len(SCALES)))


def test_evaluate_all_scenarios_overrides_the_objectives_needs(proton_case):
    pln, ct, cst, stf, dij = proton_case
    single = _problem(proton_case, _dij_with(dij, (1.0,)))
    robust = _problem(
        proton_case, _dij_with(dij, SCALES, _scenario_set()), evaluate_all_scenarios=True
    )
    x = _fluence(single)

    assert robust.evaluate_all_scenarios is True
    assert _value(robust, x) == pytest.approx(_value(single, x), rel=1e-12)
    for q in robust._quantities:
        assert q.scenarios.tolist() == [0, 1, 2]
        assert all(q._q_cache.flat[s] is not None for s in range(len(SCALES)))


def test_expected_value_is_the_weighted_sum_of_scenario_values(proton_case):
    pln, ct, cst, stf, dij = proton_case
    _set_robustness(cst, "expected_value")
    robust = _problem(proton_case, _dij_with(dij, SCALES, _scenario_set()))
    x = _fluence(robust)

    _set_robustness(cst, "none")
    expected = sum(
        w * _value(_problem(proton_case, _dij_with(dij, (scale,))), x)
        for scale, w in zip(SCALES, WEIGHTS)
    )
    assert _value(robust, x) == pytest.approx(expected, rel=1e-12)
    for q in robust._quantities:
        assert q.scenarios.tolist() == [0, 1, 2]


@pytest.fixture
def mixed_problem(proton_case, composite_operator):
    """
    Problem mixing ``none``, ``expected_value``, a scenario-aware objective and a composite.

    The composite acts on a target objective on ``rbe_x_dose`` and a body objective on
    ``physical_dose``.
    """
    pln, ct, cst, stf, dij = proton_case
    target, body = cst.vois[0], cst.vois[1]
    assert (target.voi_type, body.voi_type) == ("TARGET", "OAR")
    target.objectives = [
        SquaredDeviation(priority=2.0, d_ref=1.0),
        _Spread(priority=5.0, d_ref=0.0),
        SquaredUnderdosing(
            priority=1.5, d_min=1.6, quantity="rbe_x_dose", robustness=composite_operator
        ),
    ]
    body.objectives = [
        SquaredOverdosing(priority=3.0, d_max=0.1, robustness="expected_value"),
        SquaredOverdosing(priority=0.5, d_max=0.05, robustness=composite_operator),
    ]
    robust_dij = _dij_with(dij, SCALES, _scenario_set())
    robust_dij.bio_model = {"model": "constant_rbe", "rbe": 1.1}
    return _problem(proton_case, robust_dij, cst=cst)


def test_terms_group_objectives(mixed_problem):
    prob = mixed_problem
    operators = [type(term.operator).__name__ for term in prob._terms]
    assert operators == ["NoRobustness", "ScenarioStack", "_SquaredScenarioSum", "ExpectedValue"]
    assert isinstance(prob._terms[1].operator, ScenarioStack)
    composite = prob._terms[2]
    assert [item.voi_type for item in composite.items] == ["TARGET", "OAR"]
    assert composite.quantities == ["rbe_x_dose", "physical_dose"]
    assert prob._num_objectives == 4
    assert prob._objectives_per_quantity == {"physical_dose": [0, 1, 2, 3], "rbe_x_dose": [2]}
    assert prob._q_cache_index[2] == {"rbe_x_dose": 0, "physical_dose": 2}
    for q in prob._quantities:
        assert q.scenarios.tolist() == [0, 1, 2]


def test_mixed_gradient_matches_finite_differences(mixed_problem):
    prob = mixed_problem
    rng = np.random.default_rng(1)
    for seed in range(3):
        x = _fluence(prob, seed)
        gradient = xp_utils.to_numpy(prob._objective_gradient(x))
        x_np = xp_utils.to_numpy(x)
        for _ in range(2):
            direction = rng.standard_normal(x_np.size)
            direction /= np.linalg.norm(direction)
            h = 1e-4 * np.linalg.norm(x_np)
            f_plus = _value(prob, xp_utils.from_numpy(prob._array_backend, x_np + h * direction))
            f_minus = _value(prob, xp_utils.from_numpy(prob._array_backend, x_np - h * direction))
            numeric = (f_plus - f_minus) / (2 * h)
            assert gradient @ direction == pytest.approx(numeric, rel=1e-5)


def test_jacobian_has_one_row_per_term(mixed_problem):
    prob = mixed_problem
    x = _fluence(prob)
    gradient = xp_utils.to_numpy(prob._objective_gradient(x))

    prob.bypass_objective_jacobian = False
    prob._grad_cache = prob._grad_cache_intermediate = None
    jacobian = xp_utils.to_numpy(prob._objective_jacobian(x))
    values = xp_utils.to_numpy(prob._objective_functions(x))

    num_objectives = sum(len(objs) for _, objs in prob._objective_list)
    assert num_objectives == 5
    assert jacobian.shape == (len(prob._terms), prob._dij.total_num_of_bixels)
    assert values.shape == (len(prob._terms),)
    np.testing.assert_allclose(jacobian.sum(axis=0), gradient, rtol=1e-6, atol=1e-12)


def test_multi_slot_dij_without_scenario_set(proton_case, caplog):
    pln, ct, cst, stf, dij = proton_case
    legacy = _dij_with(dij, SCALES)
    cst.vois[1].objectives[0].robustness = "expected_value"
    with pytest.raises(ValueError, match="attach_scenarios"):
        _problem(proton_case, legacy)

    cst.vois[1].objectives[0].robustness = "none"
    with caplog.at_level(logging.WARNING):
        prob = _problem(proton_case, legacy)
    assert "slot 0" in caplog.text
    single = _problem(proton_case, _dij_with(dij, (1.0,)))
    x = _fluence(prob)
    assert _value(prob, x) == pytest.approx(_value(single, x), rel=1e-12)
    for q in prob._quantities:
        assert q.scenarios.tolist() == [0]


def test_robustness_options_reach_the_operators(proton_case):
    pln, ct, cst, stf, dij = proton_case
    assert {"max_approximation", "p_norm"} <= set(
        NonLinearFluencePlanningProblem.config_model().model_fields
    )
    prob = _problem(
        proton_case,
        _dij_with(dij, SCALES, _scenario_set()),
        max_approximation="pnorm",
        p_norm=12.0,
    )
    assert prob._terms
    for term in prob._terms:
        assert term.operator.options == RobustnessOptions(max_approximation="pnorm", p_norm=12.0)


def test_resolver_widens_dependencies_to_their_consumers(proton_case):
    pln, ct, cst, stf, dij = proton_case
    robust_dij = _dij_with(dij, SCALES, _scenario_set())
    robust_dij.bio_model = {"model": "constant_rbe", "rbe": 1.1}
    resolver = QuantityResolver(robust_dij, scenarios={"rbe_x_dose": [2, 0], "physical_dose": [1]})
    resolver.resolve(["rbe_x_dose", "physical_dose"])
    assert resolver.instances["rbe_x_dose"].scenarios.tolist() == [0, 2]
    assert resolver.instances["physical_dose"].scenarios.tolist() == [0, 1, 2]

    resolver = QuantityResolver(robust_dij, scenarios={"rbe_x_dose": [1]})
    resolver.resolve(["rbe_x_dose"])
    assert resolver.instances["physical_dose"].scenarios.tolist() == [1]


@pytest.fixture
def worst_case_problem(proton_case, request):
    """Every shipped operator on the proton case: OWC, COWC, VWWC (both), expected quantity."""
    from pyRadPlan.optimization.objectives import Variance

    pln, ct, cst, stf, dij = proton_case
    target, body = cst.vois[0], cst.vois[1]
    target.objectives = [
        SquaredDeviation(priority=2.0, d_ref=1.0, robustness="objective_worst_case"),
        SquaredUnderdosing(priority=1.5, d_min=0.9, robustness="composite_worst_case"),
        SquaredDeviation(priority=0.7, d_ref=1.0, robustness="voxel_worst_case"),
        Variance(priority=4.0),
    ]
    body.objectives = [
        SquaredOverdosing(priority=3.0, d_max=0.1, robustness="voxel_worst_case_inverted"),
        SquaredOverdosing(priority=0.5, d_max=0.05, robustness="composite_worst_case"),
        SquaredOverdosing(priority=1.0, d_max=0.2, robustness="expected_quantity"),
    ]
    robust_dij = _dij_with(dij, SCALES, _scenario_set())
    return _problem(proton_case, robust_dij, cst=cst, max_approximation=request.param)


@pytest.mark.parametrize("worst_case_problem", ["logsumexp", "pnorm"], indirect=True)
def test_shipped_operators_match_finite_differences(worst_case_problem):
    prob = worst_case_problem
    names = [term.operator.name for term in prob._terms]
    assert names == [
        "objective_worst_case",
        "composite_worst_case",
        "voxel_worst_case",
        "scenario_stack",
        "voxel_worst_case_inverted",
        "expected_quantity",
    ]
    assert len(prob._terms[1].items) == 2
    rng = np.random.default_rng(2)
    for seed in range(2):
        x = _fluence(prob, seed)
        gradient = xp_utils.to_numpy(prob._objective_gradient(x))
        x_np = xp_utils.to_numpy(x)
        for _ in range(3):
            direction = rng.standard_normal(x_np.size)
            direction /= np.linalg.norm(direction)
            h = 1e-5 * np.linalg.norm(x_np)
            f_plus = _value(prob, xp_utils.from_numpy(prob._array_backend, x_np + h * direction))
            f_minus = _value(prob, xp_utils.from_numpy(prob._array_backend, x_np - h * direction))
            numeric = (f_plus - f_minus) / (2 * h)
            assert gradient @ direction == pytest.approx(numeric, rel=1e-4, abs=1e-10)


def test_robust_fluence_optimization_end_to_end(proton_case):
    from pyRadPlan.optimization import fluence_optimization
    from pyRadPlan.plan import validate_pln

    pln, ct, cst, stf, dij = proton_case
    cst.vois[0].objectives = [
        SquaredDeviation(priority=100.0, d_ref=1.0, robustness="composite_worst_case")
    ]
    cst.vois[1].objectives = [
        SquaredOverdosing(priority=10.0, d_max=0.3, robustness="expected_value")
    ]
    pln = validate_pln(
        {
            **dict(pln),
            "prop_opt": {
                "solver": {"name": "scipy", "max_iter": 3, "display": False},
                "convert_dose_objectives": False,
                "max_approximation": "logsumexp",
            },
        }
    )
    robust_dij = _dij_with(dij, SCALES, _scenario_set())
    w = fluence_optimization(ct, cst, stf, robust_dij, pln).fluence
    assert w.shape == (robust_dij.total_num_of_bixels,)
    assert np.all(np.isfinite(w)) and np.all(w >= 0)
    result = robust_dij.get_result_arrays_from_intensity(w, scenario_index=2)
    assert "physical_dose" in result


def test_least_squares_gradient_uses_the_nominal_slot(proton_case):
    from pyRadPlan.optimization.problems._simple_least_squares import (
        SimpleLeastSquaresFluenceOptimization,
    )

    pln, ct, cst, stf, dij = proton_case
    scen = ScenarioSet.from_points(
        (CTPhaseUncertainty(), SetupUncertainty(), RangeUncertainty()),
        {"setup": [[3, 0, 0], [0, 0, 0]]},
    )
    robust_dij = _dij_with(dij, (0.7, 1.0), scen)
    assert robust_dij.nominal_scenario_index() == 1

    pln = dict(pln)
    pln["prop_opt"] = {"solver": {"name": "scipy", "max_iter": 1, "display": False}}
    prob = SimpleLeastSquaresFluenceOptimization(pln)
    prob._ct, prob._cst, prob._stf, prob._dij = ct, cst, stf, robust_dij
    prob._initialize()

    w = np.random.default_rng(0).uniform(0.5, 1.5, robust_dij.total_num_of_bixels)
    grad = prob._objective_gradient(w)
    eps = 1e-6
    for k in range(5):
        step = np.zeros_like(w)
        step[k] = eps
        fd = (prob._objective_function(w + step) - prob._objective_function(w - step)) / (2 * eps)
        np.testing.assert_allclose(grad[k], fd, rtol=1e-4, atol=1e-8)


def test_reinitializing_a_problem_with_other_scenarios_resets_the_gradient_caches(proton_case):
    pln, ct, cst, stf, dij = proton_case
    _set_robustness(cst, "none")
    prob = _problem(proton_case, _dij_with(dij, SCALES, _scenario_set()))
    x = _fluence(prob)
    prob._objective_gradient(x)

    _set_robustness(cst, "expected_value")
    prob._initialize()
    gradient = prob._objective_gradient(x)
    assert gradient.shape == (prob._dij.total_num_of_bixels,)


def _distinct_masks(prob):
    masks = {}
    for term in prob._terms:
        for item_masks in term.scenario_masks:
            for mask in item_masks:
                masks[id(mask)] = mask
    return list(masks.values())


def test_voxel_indices_are_converted_once_per_solve(proton_case, monkeypatch):
    pln, ct, cst, stf, dij = proton_case
    prob = _problem(proton_case, _dij_with(dij, (1.0,)))
    x = _fluence(prob)
    assert prob._voxel_indices == {}

    calls = []
    original = xp_utils.from_numpy
    monkeypatch.setattr(
        xp_utils,
        "from_numpy",
        lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs),
    )
    for _ in range(3):
        prob._objective_function(x)
        prob._objective_gradient(x)

    masks = _distinct_masks(prob)
    assert len(masks) > 0
    assert len(calls) == len(masks)
    for mask in masks:
        kept, indices = prob._voxel_indices[id(mask)]
        assert kept is mask
        np.testing.assert_array_equal(xp_utils.to_numpy(indices), np.flatnonzero(mask))

    prob._initialize()
    assert prob._voxel_indices == {}


def test_term_values_keep_the_voxel_order_of_the_mask(proton_case):
    pln, ct, cst, stf, dij = proton_case
    prob = _problem(proton_case, _dij_with(dij, (1.0,)))
    xp = prob._array_backend
    term = prob._terms[0]
    item = term.items[0]
    num_voxels = prob._dij.dose_grid.num_voxels
    ramp = xp_utils.from_numpy(xp, np.arange(num_voxels, dtype=np.float64))
    container = np.empty((1,), dtype=object)
    container[0] = ramp
    q_vectors = {item.quantity: container}

    indices, values = prob._term_values(xp, q_vectors, term)

    expected = np.flatnonzero(term.scenario_masks[0][0])
    np.testing.assert_array_equal(xp_utils.to_numpy(indices[0][0]), expected)
    np.testing.assert_array_equal(xp_utils.to_numpy(values[0])[0], expected)


class _MeanDoseOutcome(OutcomeObjective):
    """Test outcome model: the mean of the full-grid dose."""

    name: Literal["Test Mean Outcome"] = "Test Mean Outcome"

    def _predict(self, dose):
        return float(array_api_compat.array_namespace(dose).mean(dose))

    def _predict_with_gradient(self, dose):
        xp = array_api_compat.array_namespace(dose)
        return float(xp.mean(dose)), xp.ones_like(dose) / dose.shape[0]


def _outcome_of(prob):
    """The problem's copy of the outcome objective."""
    (outcome,) = [
        o for _, objs in prob._objective_list for o in objs if isinstance(o, OutcomeObjective)
    ]
    return outcome


@pytest.mark.parametrize("robustness", ["none", "objective_worst_case", "composite_worst_case"])
def test_outcome_value_is_evaluated_at_the_solution(proton_case, robustness):
    """The final value is a fresh evaluation at the solution, kept out of the history."""
    pln, ct, cst, stf, dij = proton_case
    cst.vois[0].objectives = [_MeanDoseOutcome(robustness=robustness)]
    prob = _problem(proton_case, _dij_with(dij, SCALES, _scenario_set()), cst=cst)
    outcome = _outcome_of(prob)
    x = _fluence(prob)
    prob._objective_function(x)
    history = list(outcome.history)

    prob._evaluate_outcomes(x)

    assert outcome.history == history
    assert outcome.final_value == pytest.approx(history[0])
    (report,) = [r for r in prob.collect_objective_info() if "value" in r]
    assert report["value"] == outcome.final_value


def test_solve_reports_the_outcome_value_at_the_returned_solution(proton_case):
    pln, ct, cst, stf, dij = proton_case
    cst.vois[0].objectives = [SquaredDeviation(d_ref=1.0), _MeanDoseOutcome(monitor_only=True)]
    prob = _problem(proton_case, _dij_with(dij, (1.0,)), cst=cst)
    outcome = _outcome_of(prob)

    x, _ = prob._solve()
    final = outcome.final_value

    prob._objective_function(x)
    assert final == pytest.approx(outcome.history[-1])
