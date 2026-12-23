import pytest
import array_api_strict as xp
import array_api_compat
import array_api_extra as xpx
import numpy as np


from pyRadPlan.optimization.solvers import get_solver, OptimizerIpax, SolverBase

if OptimizerIpax is None:
    pytest.skip("ipax not installed", allow_module_level=True)

import ipax  # noqa: E402  (only importable once the solver registered)


def build_quadratic_problem(solver):
    def objective(x):
        return float(x[0] ** 2 + x[1] ** 2)

    def gradient(x):
        return np.asarray([2 * x[0], 2 * x[1]], dtype=np.float64)

    solver.objective = objective
    solver.gradient = gradient
    return np.asarray([1.0, -1.0], dtype=np.float64)


def test_get_solver_ipax():
    solver = get_solver("ipax")
    assert isinstance(solver, OptimizerIpax)
    assert isinstance(solver, SolverBase)
    assert solver.short_name == "ipax"
    assert solver.gpu_compatible is True


def test_ipax_quadratic_solution():
    solver = get_solver("ipax")
    x0 = build_quadratic_problem(solver)
    # API: allow_keyboard_cancel is configured on the solver, not per-call
    solver.allow_keyboard_cancel = False
    res, status = solver.solve(x0)
    # Interior-point methods approach the (bound) optimum from the feasible
    # interior, so they settle a little short of exactly zero.
    assert np.allclose(res, 0.0, atol=5e-3)


def test_simple_problem_ipax():
    solver = get_solver("ipax")

    # Define the problem
    def objective(x):
        return xp.sum(x**2)

    def gradient(x):
        return 2 * x

    solver.objective = objective
    solver.gradient = gradient

    # Initial guess
    x0 = xp.asarray([1.0, 1.0], dtype=xp.float64)

    # Solve
    result, status = solver.solve(x0)

    assert array_api_compat.array_namespace(result) is xp
    assert xp.all(xpx.isclose(result, 0.0, atol=5e-3))


def test_bound_array_handling():
    solver = get_solver("ipax")
    x0 = np.asarray([1.0, -1.0], dtype=np.float64)

    # Finite bounds broadcast to full-length vectors.
    lower = solver._bound_array(np, -1.0, x0, is_lower=True)
    upper = solver._bound_array(np, 5.0, x0, is_lower=False)
    assert lower.shape == x0.shape
    assert upper.shape == x0.shape
    assert np.all(lower == -1.0)
    assert np.all(upper == 5.0)

    # Infinite scalar bounds collapse to ipax's "unbounded" sentinel (None).
    assert solver._bound_array(np, -np.inf, x0, is_lower=True) is None
    assert solver._bound_array(np, np.inf, x0, is_lower=False) is None
    assert solver._bound_array(np, None, x0, is_lower=True) is None


def test_ipax_respects_bounds():
    solver = get_solver("ipax")

    def objective(x):
        return float(x[0] ** 2 + x[1] ** 2)

    def gradient(x):
        return np.asarray([2 * x[0], 2 * x[1]], dtype=np.float64)

    solver.objective = objective
    solver.gradient = gradient
    # Force the unconstrained minimum (origin) out of the feasible region.
    solver.bounds = [1.0, np.inf]

    x0 = np.asarray([2.0, 2.0], dtype=np.float64)
    res, status = solver.solve(x0)

    assert np.all(res >= 1.0 - 1e-4)
    assert np.allclose(res, 1.0, atol=1e-3)


def test_ipax_reports_status_per_iteration():
    """The iteration callback must reach ``status_callback`` (regression: it raised)."""
    solver = get_solver("ipax")
    x0 = build_quadratic_problem(solver)

    seen = []

    def status_callback(message="", **data):
        seen.append(data)
        return True

    solver.status_callback = status_callback
    solver.solve(x0)

    assert seen, "solver never reported iteration status"
    assert seen[0]["iteration"] == 0
    assert {"objective", "kkt_error", "mu", "step"} <= set(seen[0])


def test_ipax_status_callback_can_stop():
    """Returning False from ``status_callback`` terminates the solve cooperatively."""
    solver = get_solver("ipax")
    x0 = build_quadratic_problem(solver)

    calls = []

    def status_callback(message="", **data):
        calls.append(data)
        return len(calls) < 2

    solver.status_callback = status_callback
    solver.solve(x0)

    assert len(calls) == 2


def test_ipax_forwards_budgets_to_options(monkeypatch):
    """``max_iter`` / ``max_time`` are plumbed into the ipax options object."""
    solver = get_solver("ipax")
    x0 = build_quadratic_problem(solver)
    solver.max_iter = 7
    solver.max_time = 42.0

    captured = {}
    real_solve = ipax.solve

    def spy(problem, x0, *, options=None, **kwargs):
        captured["options"] = options
        return real_solve(problem, x0, options=options, **kwargs)

    monkeypatch.setattr(ipax, "solve", spy)
    solver.solve(x0)

    assert captured["options"].max_iter == 7
    assert captured["options"].max_time == 42.0


@pytest.mark.parametrize("backend", ["strict", "torch"])
@pytest.mark.parametrize("force_cpu", [False, True])
def test_backend_arrays_and_vector_bounds(backend, force_cpu):
    namespace = xp if backend == "strict" else pytest.importorskip("array_api_compat.torch")
    solver = get_solver("ipax")
    solver.allow_keyboard_cancel = False
    solver.force_cpu_inner_solve = force_cpu

    def objective(x):
        assert array_api_compat.array_namespace(x) is namespace
        return namespace.sum(x**2)

    solver.objective = objective
    solver.gradient = lambda x: 2 * x
    solver.bounds = (
        namespace.asarray([1.0, 2.0], dtype=namespace.float64),
        namespace.asarray([3.0, 4.0], dtype=namespace.float64),
    )
    x0 = namespace.asarray([2.0, 3.0], dtype=namespace.float64)
    result, info = solver.solve(x0)
    assert array_api_compat.array_namespace(result) is namespace
    assert array_api_compat.device(result) == array_api_compat.device(x0)
    assert np.allclose(np.asarray(result), [1.0, 2.0], atol=1e-3)
    assert info["status"] in ("optimal", "acceptable")


def test_cpu_inner_solve_keeps_the_input_cuda_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    solver = get_solver("ipax")
    solver.allow_keyboard_cancel = False
    solver.force_cpu_inner_solve = True
    x0 = torch.tensor([2.0, 3.0], dtype=torch.float64, device="cuda")

    def objective(x):
        assert x.device == x0.device
        return torch.sum(x**2)

    solver.objective = objective
    solver.gradient = lambda x: 2 * x
    solver.bounds = (torch.ones_like(x0), torch.full_like(x0, 4.0))
    result, _ = solver.solve(x0)
    assert result.device == x0.device
    assert torch.allclose(result, torch.ones_like(result), atol=1e-3)


def test_ipax_num_iter_counts_iterations_not_iterates():
    """Regression: ipax's `n_iter` includes the starting point, so `num_iter` was one too high."""
    solver = get_solver("ipax")
    x0 = build_quadratic_problem(solver)
    solver.max_iter = 2
    seen = []
    solver.status_callback = lambda message="", **data: seen.append(data["iteration"]) or True

    _, info = solver.solve(x0)

    assert info["status"] == "max_iter"
    assert info["num_iter"] == 2 == seen[-1]


def build_rosenbrock_problem(solver, values):
    """Rosenbrock in a box; records every objective value in *values*."""

    def objective(x):
        value = float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)
        values.append(value)
        return value

    def gradient(x):
        return np.asarray(
            [-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] ** 2)]
        )

    solver.objective = objective
    solver.gradient = gradient
    solver.bounds = (-5.0, 5.0)
    solver.allow_keyboard_cancel = False
    return np.asarray([-1.2, 1.0])


def test_ipax_iterate_evaluations_pick_one_value_per_iteration():
    """The evaluations at the iterates carry the objective ipax reports per iteration."""
    solver = get_solver("ipax")
    values = []
    x0 = build_rosenbrock_problem(solver, values)
    solver.max_iter = 30
    reported = []
    solver.status_callback = lambda message="", **data: reported.append(data["objective"]) or True

    _, info = solver.solve(x0)

    picked = [values[i] for i in info["iterate_evaluations"]]
    assert len(values) > len(picked), "no rejected trials, so the test proves nothing"
    assert picked == pytest.approx(reported, rel=1e-12)


@pytest.mark.parametrize("start", [(-1.2, 1.0), (2.0, -2.0), (-4.0, 4.0), (0.9, 0.81)])
def test_ipax_iterate_evaluations_are_at_the_iterates(monkeypatch, start):
    """Each listed evaluation was made at the iterate ipax hands the callback.

    The index relies on ipax evaluating the objective at the iterate (or serving it from
    its cache) right before the callback; a change to that would break this test.
    """
    solver = get_solver("ipax")
    points = []
    values = []
    build_rosenbrock_problem(solver, values)
    rosenbrock = solver.objective

    def objective(x):
        points.append(np.array(x, copy=True))
        return rosenbrock(x)

    solver.objective = objective
    solver.max_iter = 40
    iterates = []
    callback = solver._callback

    def recording_callback(info):
        iterates.append(np.array(info.x, copy=True))
        return callback(info)

    monkeypatch.setattr(solver, "_callback", recording_callback)

    _, info = solver.solve(np.asarray(start))

    evaluations = info["iterate_evaluations"]
    assert len(evaluations) == len(iterates) > 1
    assert len(points) > len(evaluations), "no rejected trials, so the test proves nothing"
    for k, (i, x) in enumerate(zip(evaluations, iterates)):
        np.testing.assert_array_equal(points[i], x, err_msg=f"iteration {k}")


def test_ipax_return_last_iterate():
    """At max_iter the last iterate is returned instead of the best-KKT one."""
    solver = get_solver("ipax")
    values = []
    x0 = build_rosenbrock_problem(solver, values)
    solver.max_iter = 10
    solver.return_last_iterate = True
    reported = []
    solver.status_callback = lambda message="", **data: reported.append(data["objective"]) or True

    x, info = solver.solve(x0)

    assert info["status"] == "max_iter"
    assert info["objective"] == pytest.approx(reported[-1], rel=1e-12)
    assert solver.objective(x) == pytest.approx(reported[-1], rel=1e-12)


def test_ipax_last_iterate_comes_with_its_own_kkt_error_and_message():
    """The result info describes the returned iterate, not ipax's best one."""
    solver = get_solver("ipax")
    x0 = build_rosenbrock_problem(solver, [])
    solver.max_iter = 10
    solver.return_last_iterate = True
    kkt_errors = []
    solver.status_callback = lambda message="", **d: kkt_errors.append(d["kkt_error"]) or True

    _, info = solver.solve(x0)

    assert min(kkt_errors) < kkt_errors[-1], "last is the best iterate: the test proves nothing"
    assert info["kkt_error"] == kkt_errors[-1]
    assert "last iterate 10 used" in info["message"]


def test_ipax_return_last_iterate_skips_non_finite_iterates():
    solver = get_solver("ipax")
    values = []
    x0 = build_rosenbrock_problem(solver, values)
    rosenbrock = solver.objective
    solver.objective = lambda x: rosenbrock(x) if len(values) < 12 else float("nan")
    solver.max_iter = 30
    solver.return_last_iterate = True

    x, info = solver.solve(x0)

    assert info["status"] not in ("optimal", "acceptable")
    assert np.isfinite(info["objective"])
    assert rosenbrock(x) == pytest.approx(info["objective"], rel=1e-12)
