import numpy as np
import pytest


def test_probabilistic_defaults_follow_the_plans_scenario_model(tg119_pipeline):
    client, _, _ = tg119_pipeline
    defaults = client.ok("workflow.probabilistic_defaults")["result"]
    assert defaults["scenario_model"] == "random" and defaults["scenario_models"] == ["random"]
    assert defaults["n_samples"] == 25 and defaults["seed"] is None
    assert defaults["setup_sd"] == pytest.approx([2.25, 2.25, 2.25])
    assert defaults["range_abs_sd"] == pytest.approx(1.0)
    assert defaults["range_rel_sd"] == pytest.approx(3.5)


def test_probabilistic_analysis_keeps_bands_of_the_active_result(tg119_pipeline):
    client, _, _ = tg119_pipeline
    session = client.manager.get(client.session)
    result = session.workspace.result
    response = client.ok(
        "workflow.probabilistic_analysis",
        {"n_samples": 3, "seed": 1, "setup_sd": [3.0, 3.0, 3.0], "structures": ["Core"]},
    )["result"]
    assert session.workspace.result is result
    assert response["actions"]["probabilistic_analysis"]
    sampling = response["sampling"]
    assert sampling["result"] == session.workspace.active_result
    assert sampling["num_scenarios"] == 3 and sampling["structures"] == ["Core"]
    assert not sampling["sufficient_statistics"]
    assert sampling["settings"]["seed"] == 1 and sampling["settings"]["n_samples"] == 3
    assert sampling["settings"]["setup_sd"] == pytest.approx([3.0, 3.0, 3.0])
    assert session.last_probabilistic_analysis() == sampling

    response = client.ok("analysis.dvh_bands")
    sets = response["result"]["sets"]
    assert [s["key"] for s in sets] == ["physical_dose"]
    (core,) = sets[0]["structures"]
    assert core["name"] == "Core" and core["color"] is not None
    collection = session.dvh_band_collections()["physical_dose"]
    mean = np.frombuffer(response["buffers"][core["mean"]["$array"]], dtype=np.float32)
    np.testing.assert_allclose(mean, collection["Core"].mean, rtol=1e-6)
    # With three equally weighted samples only the 50 % band (P25 to P75) is covered.
    assert [band["level"] for band in core["bands"]] == pytest.approx([0.5])

    chosen = client.ok("analysis.dvh_bands", {"levels": [0.5, 0.25]})["result"]["sets"]
    levels = [band["level"] for band in chosen[0]["structures"][0]["bands"]]
    assert levels == pytest.approx([0.5, 0.25])

    missing = client.call("analysis.dvh_bands", {"keys": ["rbe_x_dose"]})
    assert not missing["ok"] and missing["error"]["type"] == "KeyError"


def test_probabilistic_analysis_refuses_unknown_scenario_models(tg119_pipeline):
    client, _, _ = tg119_pipeline
    response = client.call("workflow.probabilistic_analysis", {"scenario_model": "wcScen"})
    assert not response["ok"] and response["error"]["type"] == "ValueError"


def test_probabilistic_analysis_needs_a_result(client):
    client.ok("data.load_phantom", {"name": "TG119"})
    state = client.ok("session.state")["result"]
    assert not state["actions"]["probabilistic_analysis"]
    response = client.call("workflow.probabilistic_analysis", {"n_samples": 2})
    assert not response["ok"] and response["error"]["type"] == "PreconditionError"
