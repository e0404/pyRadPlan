import json

import pytest

from pyRadPlan.app import Session, SessionManager, dispatch
from pyRadPlan.app._profiles import WEB_DEFAULT_PLAN


@pytest.fixture
def web_client(client):
    """The shared client fixture, but with a web-profile session."""
    client.session = client.ok("session.create", {"profile": "web"}, session=False)["result"][
        "session"
    ]
    client.ok("data.load_phantom", {"name": "TG119"})
    return client


def test_profiles_give_the_default_plan():
    native = Session(profile="native")
    web = Session(profile="web")
    assert native.default_plan["dose_grid_resolution"] == [3.0, 3.0, 3.0]
    assert web.default_plan == WEB_DEFAULT_PLAN
    assert web.default_plan["dose_grid_resolution"] == [5.0, 5.0, 5.0]
    with pytest.raises(ValueError, match="Unknown profile"):
        Session(profile="cloud")


def test_web_profile_applies_5mm_and_total(web_client):
    detail = web_client.ok("plan.get", {"detail": True})["result"]
    assert detail["dose_grid_resolution"] == [5.0, 5.0, 5.0]
    assert detail["dose_convention"] == "total"
    assert detail["machine_source"] == "name"
    assert len(detail["resolved_iso_center"]) == 3
    state = web_client.ok("session.state")["result"]
    assert state["options"]["profile"] == "web"


def test_locked_fields_are_rejected():
    manager = SessionManager()
    options = {"locked_fields": ["dose_grid_resolution"]}
    created = dispatch(
        {"id": 1, "method": "session.create", "params": {"profile": "web", "options": options}},
        manager=manager,
    )
    sid = created["result"]["session"]
    assert created["result"]["options"]["locked_fields"] == ["dose_grid_resolution"]

    def call(method, params):
        request = {"id": 2, "session": sid, "method": method, "params": params}
        return dispatch(request, manager=manager)

    assert call("data.load_phantom", {"name": "TG119"})["ok"]
    refused = call("plan.set", {"dose_grid_resolution": [3, 3, 3]})
    assert refused["error"]["code"] == "locked"
    assert call("plan.set", {"dose_grid_resolution": [5, 5, 5], "num_of_fractions": 3})["ok"]
    fields = {f["name"]: f for f in call("plan.options", {})["result"]["fields"]}
    assert fields["dose_grid_resolution"]["editable"] is False
    manager.close_all()


def test_plan_options_list_the_registries(web_client):
    options = web_client.ok("plan.options")["result"]
    assert options["radiation_mode"] == "photons"
    assert [c["value"] for c in options["engines"]] == ["SVDPB", "CCC"]
    assert "Generic" in [c["value"] for c in options["machines"]]
    assert json.loads(options["default_bio_model"])["model"] == "none"
    assert {"nomScen", "wcScen"} <= {c["value"] for c in options["scenario_models"]}
    assert "scipy" in [c["value"] for c in options["solvers"]]
    assert options["beam_presets"] and options["beam_presets"][0]["typical"]
    fields = {f["name"]: f for f in options["fields"]}
    assert fields["num_of_fractions"]["min"] == 1 and fields["num_of_fractions"]["advanced"]
    assert fields["run_dao"]["editable"] is False
    assert "run_sequencing" not in fields

    protons = web_client.ok("plan.options", {"radiation_mode": "protons"})["result"]
    assert json.loads(protons["default_bio_model"])["model"] == "constant_rbe"
    assert "HongPB" in [c["value"] for c in protons["engines"]]


@pytest.mark.parametrize(
    ("kind", "name", "field"),
    [
        ("engine", "SVDPB", "enable_dij_sampling"),
        ("problem", "nonlin_fluence", "p_norm"),
        ("solver", "scipy", "method"),
        ("scenario", "wcScen", "setup"),
    ],
)
def test_algorithm_forms(web_client, kind, name, field):
    form = web_client.ok("plan.form", {"kind": kind, "name": name})["result"]
    assert form["id"] == f"{kind}:{name}" and form["title"].startswith("Configure ")
    assert field in {f["name"] for f in form["fields"]}


def test_problem_form_hides_solver_settings(web_client):
    form = web_client.ok("plan.form", {"kind": "problem", "name": "nonlin_fluence"})["result"]
    names = {f["name"] for f in form["fields"]}
    assert not names & {"solver", "convert_dose_objectives", "max_iter", "display"}


def test_bio_model_form_of_another_mode(web_client):
    params = {"kind": "bio_model", "name": "constant_rbe", "radiation_mode": "protons"}
    form = web_client.ok("plan.form", params)["result"]
    assert [f["name"] for f in form["fields"]] == ["rbe"]


def test_plan_set_v1_round_trip(web_client):
    changes = {
        "dose_convention": "per_fraction",
        "engine_config": {"values": {"enable_dij_sampling": False}},
        "scenarios": {"model": "wcScen", "values": {"wc_sigma": 2.0}},
        "problem": {"name": "nonlin_fluence", "values": {"p_norm": 10.0}},
        "solver": {"name": "scipy", "values": {"max_iter": 20}},
    }
    web_client.ok("plan.set", changes)
    detail = web_client.ok("plan.get", {"detail": True})["result"]
    assert detail["dose_convention"] == "per_fraction"
    assert detail["engine_config"]["values"] == {"enable_dij_sampling": False}
    assert detail["scenario"] == {"model": "wcScen", "values": {"wc_sigma": 2.0}}
    assert detail["problem"]["values"] == {"p_norm": 10.0}
    assert detail["solver"] == {"name": "scipy", "values": {"max_iter": 20}}
    assert detail["dose_grid_resolution"] == [5.0, 5.0, 5.0]

    solver_form = web_client.ok("plan.form", {"kind": "solver", "name": "scipy"})["result"]
    assert solver_form["values"]["max_iter"] == 20 and "max_iter" in solver_form["explicit"]

    session = web_client.manager.get(web_client.session)
    instance = session.workspace.pln.scenarios
    web_client.ok("plan.set", {"scenarios": {"model": "wcScen", "values": {"wc_sigma": 2.0}}})
    assert session.workspace.pln.scenarios is not instance
    assert session.workspace.pln.scenarios.wc_sigma == 2.0


def test_plan_set_validation_details(web_client):
    bad = {"problem": {"name": "nonlin_fluence", "values": {"p_norm": "abc"}}}
    error = web_client.call("plan.set", bad)["error"]
    assert error["type"] == "ValidationError" and error["code"] == "invalid"
    assert error["details"][0]["field"] == "problem.p_norm"
    error = web_client.call("plan.set", {"num_of_fractions": 0})["error"]
    assert error["type"] == "ValidationError" and error["details"]


def test_ccc_kernel_settings_form_and_round_trip(web_client):
    form = web_client.ok("plan.form", {"kind": "engine", "name": "CCC"})["result"]
    fields = {f["name"]: f for f in form["fields"]}
    assert not {"num_polar_angles", "kernel_file", "kernel_tilt"} & set(fields)
    group = fields["kernel_settings"]
    assert group["type"] == "group"
    assert {f["name"]: f["default"] for f in group["fields"]} == {
        "kernel_settings.database": None,
        "kernel_settings.num_polar_angles": 12,
        "kernel_settings.num_azimuthal_angles": 8,
        "kernel_settings.num_scatter_exponentials": 1,
        "kernel_settings.scatter_fit_radius": 200.0,
        "kernel_settings.tilt": "beam",
    }
    assert fields["energy_spectrum"]["type"] == "json"

    values = {
        "kernel_settings": {"num_polar_angles": 6, "tilt": "ray"},
        "energy_spectrum": {"energy": [1.0, 2.0], "fluence": [1.0, 0.5]},
    }
    web_client.ok("plan.set", {"engine": "CCC", "engine_config": {"values": values}})
    detail = web_client.ok("plan.get", {"detail": True})["result"]
    assert detail["engine_config"] == {"name": "CCC", "values": values}

    error = web_client.call(
        "plan.set", {"engine_config": {"values": {"kernel_settings": {"tilt": "bogus"}}}}
    )["error"]
    assert error["code"] == "invalid"
    assert error["details"][0]["field"].endswith("kernel_settings.tilt")


def test_plan_set_rejects_an_engine_of_another_mode(web_client):
    error = web_client.call("plan.set", {"radiation_mode": "photons", "engine": "HongPB"})["error"]
    assert error["type"] == "ValidationError"
    assert error["details"] == [
        {"field": "engine", "message": "dose engine 'HongPB' is not available for photons"}
    ]
    assert web_client.ok("plan.get", {"detail": True})["result"]["engine"] != "HongPB"
    web_client.ok("plan.set", {"radiation_mode": "protons", "engine": "HongPB"})


def test_bio_model_option_selects_base_data(web_client):
    options = web_client.ok("plan.options", {"radiation_mode": "protons"})["result"]
    option = options["default_bio_model"]
    web_client.ok(
        "plan.set",
        {
            "radiation_mode": "protons",
            "bio_model": {"model": "constant_rbe", "option": option, "values": {"rbe": 1.2}},
        },
    )
    detail = web_client.ok("plan.get", {"detail": True})["result"]
    assert detail["bio"]["model"] == "constant_rbe"
    assert detail["bio"]["values"] == {"rbe": 1.2}
    assert detail["bio"]["option"] == option
    assert web_client.ok("plan.tissue_check")["result"] == {"marker": "", "issues": []}


def test_bio_model_options_say_whether_they_are_configurable(web_client):
    options = web_client.ok("plan.options", {"radiation_mode": "protons"})["result"]
    configurable = {o["identifier"]: o["configurable"] for o in options["bio_models"]}
    assert configurable["none"] is False
    assert configurable["MCN"] is True


def test_comparison_key_tells_values_apart():
    import enum

    import numpy as np

    from pyRadPlan.app._forms import comparison_key

    class Mode(enum.Enum):
        A = "a"

    assert comparison_key({"b": (1, 2), "a": np.float64(1.5)}) == comparison_key(
        {"a": 1.5, "b": [1, 2]}
    )
    assert comparison_key(Mode.A) == comparison_key("a")
    assert comparison_key(float("nan")) != comparison_key(None)
    assert comparison_key({"rbe": 1.0}) == '{"rbe": 1.0}'


def test_changes_from_form_sends_only_what_differs():
    from pyRadPlan.app._planform import changes_from_form, plan_form_values
    from pyRadPlan.optimization.solvers import get_solver
    from pyRadPlan.plan import PhotonPlan

    solver = get_solver("scipy")
    pln = PhotonPlan(
        prop_stf={"gantry_angles": [0.0], "couch_angles": [0.0], "bixel_width": 5.0},
        prop_opt={"solver": solver, "legacy": 1},
    )
    form = plan_form_values(pln)
    assert form["engine"] == "SVDPB" and form["machine"] == "Generic"
    assert changes_from_form(pln, form) == {}
    form["gantry_angles"] = [0.0, 90.0]
    form["couch_angles"] = [0.0, 0.0]
    assert set(changes_from_form(pln, form)) == {"gantry_angles", "couch_angles"}
    form["engine_config"] = {"values": {"kernel_cutoff": 60.0}}
    assert {"engine", "engine_config"} <= set(changes_from_form(pln, form))
    assert changes_from_form(None, form) == form
    assert changes_from_form(pln, {**form, "radiation_mode": "protons"})["engine"] == "SVDPB"

    session = Session(auto_plan=False)
    session.workspace.pln = pln
    session.set_plan(changes_from_form(pln, {**plan_form_values(pln), "num_of_fractions": 5}))
    assert session.workspace.pln.num_of_fractions == 5
    assert session.workspace.pln.prop_opt["solver"] is solver
    assert session.workspace.pln.prop_opt["legacy"] == 1


def test_plan_set_keeps_problem_entries_the_form_does_not_show():
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(
        prop_opt={"convert_dose_objectives": False, "legacy": 1, "p_norm": 2.0}
    )
    session.set_plan({"problem": {"name": "nonlin_fluence", "values": {"p_norm": 3.0}}})
    assert session.workspace.pln.prop_opt == {
        "p_norm": 3.0,
        "convert_dose_objectives": False,
        "legacy": 1,
    }


def test_problem_settings_of_the_plan_detail_can_be_sent_back_edited():
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(
        prop_opt={"convert_dose_objectives": False, "legacy": 1, "max_iter": 50}
    )
    values = session.plan_detail()["problem"]["values"]
    assert "convert_dose_objectives" not in values and "legacy" not in values
    session.set_plan({"problem": {"name": "nonlin_fluence", "values": {**values, "p_norm": 3.0}}})
    assert session.workspace.pln.prop_opt == {
        "p_norm": 3.0,
        "max_iter": 50,
        "convert_dose_objectives": False,
        "legacy": 1,
    }


def test_unshown_problem_entries_sent_unchanged_are_kept():
    from pyRadPlan.app._forms import FormValidationError
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(prop_opt={"convert_dose_objectives": False, "legacy": 1})
    sent = {"convert_dose_objectives": False, "legacy": 1, "p_norm": 3.0}
    session.set_plan({"problem": {"name": "nonlin_fluence", "values": sent}})
    assert session.workspace.pln.prop_opt == sent
    with pytest.raises(FormValidationError, match="convert_dose_objectives"):
        session.set_plan(
            {"problem": {"name": "nonlin_fluence", "values": {"convert_dose_objectives": True}}}
        )


def test_a_mode_change_keeps_scenario_model_and_problem_settings():
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(
        scenarios={"model": "wcScen", "wc_sigma": 2.0},
        prop_opt={"solver": {"name": "scipy", "max_iter": 7}, "convert_dose_objectives": False},
    )
    session.set_plan({"radiation_mode": "protons"})
    pln = session.workspace.pln
    assert pln.radiation_mode == "protons"
    assert pln.scenarios.short_name == "wcScen" and pln.scenarios.wc_sigma == 2.0
    assert pln.prop_opt == {
        "solver": {"name": "scipy", "max_iter": 7},
        "convert_dose_objectives": False,
    }


def test_a_mode_change_keeps_an_explicit_scenario_set():
    from pyRadPlan.app._planform import changes_from_form, plan_form_values
    from pyRadPlan.plan import PhotonPlan
    from pyRadPlan.scenarios import ScenarioSet, SetupUncertainty

    scenarios = ScenarioSet.from_points(
        dimensions=[SetupUncertainty()], points={"setup": [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]}
    )
    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(scenarios=scenarios)
    session.set_plan({"radiation_mode": "protons"})
    assert session.workspace.pln.scenarios.short_name == "explicit"

    session.workspace.pln = PhotonPlan(scenarios=scenarios)
    form = {**plan_form_values(session.workspace.pln), "radiation_mode": "protons"}
    form.update(engine=None, engine_config={"values": {}}, bio_model="none")
    session.set_plan(changes_from_form(session.workspace.pln, form))
    assert session.workspace.pln.scenarios.short_name == "explicit"


def test_a_mode_change_sending_scenarios_and_problem_uses_them():
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(
        scenarios={"model": "wcScen"}, prop_opt={"convert_dose_objectives": False}
    )
    session.set_plan(
        {
            "radiation_mode": "protons",
            "scenarios": {"model": "nomScen", "values": {}},
            "problem": {"name": "nonlin_fluence", "values": {"p_norm": 4.0}},
        }
    )
    pln = session.workspace.pln
    assert pln.scenarios.short_name == "nomScen"
    assert pln.prop_opt == {"p_norm": 4.0, "convert_dose_objectives": False}


def test_engine_settings_the_engine_form_does_not_show_are_kept():
    from pyRadPlan.app._planform import changes_from_form, plan_form_values
    from pyRadPlan.plan import PhotonPlan

    hidden = {"select_voxels_in_scenarios": False, "voxel_sub_ix": [1, 2, 3]}
    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(prop_dose_calc={"engine": "SVDPB", **hidden})
    assert session.plan_detail()["engine_config"]["values"] == {}
    form = plan_form_values(session.workspace.pln)
    assert form["engine_config"] == {"values": {}}
    assert changes_from_form(session.workspace.pln, form) == {}

    session.set_plan({"engine": "SVDPB", "engine_config": {"values": {"kernel_cutoff": 60.0}}})
    prop = session.workspace.pln.prop_dose_calc
    assert {k: prop[k] for k in hidden} == hidden and prop["kernel_cutoff"] == 60.0
    session.set_plan({"engine_config": {"values": {**hidden, "kernel_cutoff": 50.0}}})
    prop = session.workspace.pln.prop_dose_calc
    assert {k: prop[k] for k in hidden} == hidden and prop["kernel_cutoff"] == 50.0


def test_plan_set_rejects_a_plain_bio_model_specification():
    from pyRadPlan.app._forms import FormValidationError

    session = Session(auto_plan=False)
    with pytest.raises(FormValidationError, match="model, option and values"):
        session.set_plan(
            {"radiation_mode": "protons", "bio_model": {"model": "constant_rbe", "rbe": 1.2}}
        )


def test_sequencing_settings_are_a_plan_change():
    from pyRadPlan.app._forms import FormValidationError
    from pyRadPlan.app._planform import changes_from_form, plan_form_values
    from pyRadPlan.plan import PhotonPlan

    session = Session(auto_plan=False)
    session.workspace.pln = PhotonPlan(prop_seq={"kept": 1})
    off = {"run": False, "sequencer": None, "values": {}}
    assert plan_form_values(session.workspace.pln)["sequencing"] == off

    sequencing = {"run": True, "sequencer": "xia", "values": {"num_of_levels": 9}}
    form = {**plan_form_values(session.workspace.pln), "sequencing": sequencing}
    changes = changes_from_form(session.workspace.pln, form)
    assert changes == {"sequencing": sequencing}
    session.set_plan(changes)

    # Entries of the plan the form does not edit are kept
    pln = session.workspace.pln
    assert pln.prop_seq == {
        "kept": 1,
        "run_sequencing": True,
        "sequencer": "xia",
        "num_of_levels": 9,
    }
    assert plan_form_values(pln)["sequencing"] == sequencing
    assert changes_from_form(pln, form) == {}

    session.set_plan({"sequencing": off})
    assert session.workspace.pln.prop_seq == {"kept": 1}

    with pytest.raises(FormValidationError, match="not available"):
        session.set_plan({"sequencing": {"run": True, "sequencer": "nope"}})
    with pytest.raises(FormValidationError, match="num_of_levels"):
        session.set_plan({"sequencing": {**sequencing, "values": {"num_of_levels": "many"}}})
    # Another radiation mode starts without the sequencing of the photon plan
    session.set_plan({"sequencing": sequencing})
    session.set_plan({"radiation_mode": "protons"})
    assert not session.workspace.pln.prop_seq


def test_form_choices_list_the_engine_suggestions(client, monkeypatch):
    """``plan.form_choices`` serves an algorithm's ``config_choices`` apart from the form."""
    from pyRadPlan.dose.engines import AIBeamletEngine

    calls = []

    def config_choices(radiation_mode=None):
        calls.append(radiation_mode)
        return {
            "model": ["org/a", "org/b", "org/a"],
            "mult_scen": ["hidden: set elsewhere"],
            "no_such_field": ["x"],
        }

    monkeypatch.setattr(AIBeamletEngine, "config_choices", staticmethod(config_choices))
    params = {"kind": "engine", "name": "AIBeamlet", "radiation_mode": "protons"}
    form = client.ok("plan.form", params)["result"]
    assert calls == []  # the form itself never looks suggestions up
    assert next(f for f in form["fields"] if f["name"] == "model")["type"] == "str"

    result = client.ok("plan.form_choices", params)["result"]
    assert calls == ["protons"]
    assert result == {
        "id": "engine:AIBeamlet",
        "choices": {
            "model": [{"value": "org/a", "label": "org/a"}, {"value": "org/b", "label": "org/b"}]
        },
    }


def test_form_choices_are_empty_without_a_lookup_or_when_it_fails(client, monkeypatch):
    from pyRadPlan.dose.engines import AIBeamletEngine

    svd = client.ok("plan.form_choices", {"kind": "engine", "name": "SVDPB"})["result"]
    assert svd == {"id": "engine:SVDPB", "choices": {}}

    def broken(radiation_mode=None):
        raise ConnectionError("hub down")

    monkeypatch.setattr(AIBeamletEngine, "config_choices", staticmethod(broken))
    params = {"kind": "engine", "name": "AIBeamlet", "radiation_mode": "protons"}
    assert client.ok("plan.form_choices", params)["result"]["choices"] == {}

    unknown = client.call("plan.form_choices", {"kind": "solver", "name": "nope"})
    assert not unknown["ok"]


def test_form_choices_without_a_hub_client_offer_the_local_models_only(
    client, monkeypatch, tmp_path
):
    """As in Pyodide: no ``huggingface_hub``, so nothing is fetched and nothing fails."""
    import json
    import shutil
    import sys
    from pathlib import Path

    from pyRadPlan._settings import get_settings
    from pyRadPlan.ai.modelhub import _load_model

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(get_settings().ai, "modelhub_offline", False)
    monkeypatch.setattr(get_settings().ai, "modelhub_local_models_dir", tmp_path)
    params = {"kind": "engine", "name": "AIBeamlet", "radiation_mode": "protons"}
    # without a model on disk the engine cannot run here and has no form
    assert client.ok("plan.form_choices", params)["result"]["choices"] == {}

    model_id = "DKFZ-RadOpt/dummy_dosecalc_model"
    source = Path(__file__).resolve().parents[1] / "data" / "ai_models" / model_id
    shutil.copytree(source, tmp_path / model_id)
    config_file = tmp_path / model_id / "model_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["metadata"]["requirements"] = []
    config_file.write_text(json.dumps(config), encoding="utf-8")
    _load_model.list_hub_models.cache_clear()
    _load_model.hub_config_dir.cache_clear()
    try:
        result = client.ok("plan.form_choices", params)["result"]
    finally:
        _load_model.list_hub_models.cache_clear()
        _load_model.hub_config_dir.cache_clear()
    assert result["choices"] == {"model": [{"value": model_id, "label": model_id}]}
