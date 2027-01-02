"""The planning agent's run lifecycle on a Qt-free workspace."""

from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic_ai")

from pyRadPlan.ai.agents import Goal, PlanRecord, Protocol
from pyRadPlan.app import AgenticRun, Workspace
from pyRadPlan.ct import validate_ct
from pyRadPlan.cst import validate_cst
from pyRadPlan.plan import PhotonPlan
from pyRadPlan.result import create_result


def _plan(index, dose, score):
    goal = {"goal": "Core max <= 1.6", "hard": True, "passed": True, "rel_margin": 0.1 * score}
    evaluation = {"all_hard_passed": True, "num_failed": 0, "score": score, "goals": [goal]}
    beams = {"gantry_angles": [0, 180], "couch_angles": [0, 0]}
    result = create_result({"physical_dose": dose})
    return PlanRecord(
        index=index, beams=beams, objectives={}, evaluation=evaluation, result=result
    )


@pytest.fixture
def run(test_data_photons_raw):
    ct = validate_ct(test_data_photons_raw["ct"])
    cst = validate_cst(test_data_photons_raw["cst"], ct=ct)
    ws = Workspace()
    ws.set_many(ct=ct, cst=cst, pln=PhotonPlan())
    return AgenticRun(ws), test_data_photons_raw["resultGUI"]["physicalDose"]


def test_publish_and_clear_a_run(run):
    agentic, dose = run
    ws = agentic.workspace
    before = create_result({"physical_dose": dose})
    ws.result = before
    before = ws.result
    state = agentic.start(Protocol(goals=[]))
    assert state.pln is not ws.pln

    plan = _plan(1, dose, 1.0)
    state.plans.append(plan)
    agentic.show_plan(plan)
    assert ws.result is plan.result
    assert agentic.finish(state, SimpleNamespace(output="report")) == [plan]
    assert agentic.session == (state, agentic.session[1]) and not agentic.is_paused

    tabs = agentic.publish()
    assert ws.result is before and ws.results["Plan_1"] is plan.result
    assert [t["label"] for t in tabs] == ["Plan 1"]
    assert tabs[0]["state"]["results"]["current"] is plan.result
    assert tabs[0]["state"]["pln"].prop_stf["gantry_angles"] == [0, 180]
    assert agentic.load_plan(1)[1]["label"] == "Plan 1" and agentic.load_plan(7) is None

    agentic.clear()
    assert list(ws.results) == [ws.active_result] and ws.result is before
    assert agentic.session is None and not agentic.picks and not agentic.agent_doses


def test_a_failed_run_is_kept_only_with_its_conversation(run):
    agentic, _dose = run
    state = agentic.start(Protocol(goals=[]))
    agentic.finish(state, error=RuntimeError("boom"))
    assert agentic.session is None

    error = RuntimeError("limit")
    error.usage, error.all_messages = None, list
    agentic.finish(state, error=error)
    assert agentic.session == (state, error) and agentic.has_failed


def test_resume_passes_only_goals_the_planner_changed(run):
    agentic, _dose = run
    state = agentic.start(Protocol(goals=[]))
    chosen = [Goal(voi="Core", metric="max", op="<=", value=1.6)]
    state.protocol = Protocol(goals=chosen)  # the agent applied a constraint table
    agentic.finish(state, SimpleNamespace(output="report"))
    assert agentic.agent_goals() == chosen and agentic.agent_goals() is None

    agentic.editor_goals = chosen  # what the goal editor now shows
    assert agentic.resume(Protocol(goals=chosen))[2] is None
    edited = Protocol(goals=[chosen[0].model_copy(update={"value": 1.5})], locked=True)
    assert agentic.resume(edited)[2] is edited
    assert agentic.resume(edited)[2] is None
