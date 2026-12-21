"""The planning agent's runs on a workspace: what a frontend keeps between runs and publishes."""

from typing import Any, Optional

from ._workspace import DEFAULT_RESULT_NAME, unique_result_name


def is_resumable(error: Any) -> bool:
    """Whether *error* carries the conversation of the failed run (``PlanningRunError``)."""
    return callable(getattr(error, "all_messages", None)) and hasattr(error, "usage")


def is_paused(previous: Any) -> bool:
    """Whether *previous*, the last result of a run, waits for the planner's review."""
    try:
        from pydantic_ai import DeferredToolRequests  # noqa: PLC0415
    except ImportError:
        return False
    return isinstance(getattr(previous, "output", None), DeferredToolRequests)


class AgenticRun:
    """The planning agent's runs on the patient of a workspace.

    Prepares a run and its continuations, records how a run ended, selects its plans,
    publishes them (as workspace results and one workspace state per plan) and takes them
    out of the workspace again when the run is cleared. The frontend runs the agent itself
    (``run_planning_agent`` / ``continue_planning_agent``, e.g. in a worker thread) with the
    state and protocol prepared here, and calls the other methods in the thread owning the
    workspace.

    Parameters
    ----------
    workspace
        A :class:`~pyRadPlan.app.Workspace`, or an object with its interface such as the
        Qt GUI's ``WorkspaceManager``.
    """

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        #: ``(PlanningState, last result or the error of a failed run)`` to continue
        self.session: Optional[tuple] = None
        #: ``PlanningState`` of the last run, for its plans
        self.last_state: Any = None
        #: ``PlanRecord`` of each plan selected from the last run
        self.picks: list = []
        #: The picks as workspace results, by result name
        self.agent_doses: dict = {}
        #: The goals as the frontend's goal editor shows them, to tell its edits apart
        self.editor_goals: Optional[list] = None
        self._state_goals: Optional[list] = None  # the goals of the run, as last seen here
        self._result_before: Any = None  # the workspace's active result before the run
        self._shown_result: Any = None  # the plan of the run that replaced the active result

    @property
    def is_paused(self) -> bool:
        """Whether the last run waits for the planner's review."""
        return self.session is not None and is_paused(self.session[1])

    @property
    def has_failed(self) -> bool:
        """Whether the last run stopped early with an error it can be resumed from."""
        return self.session is not None and isinstance(self.session[1], BaseException)

    def start(self, protocol: Any) -> Any:
        """Forget the last run and return the ``PlanningState`` of a new one on *protocol*."""
        from pyRadPlan.ai.agents import PlanningState  # noqa: PLC0415

        ws = self.workspace
        self.session, self.last_state, self.picks = None, None, []
        self.editor_goals = self._state_goals = list(protocol.goals)
        self._result_before, self._shown_result = ws.result, None
        return PlanningState(
            ct=ws.ct, cst=ws.cst, pln=ws.pln.model_copy(deep=True), protocol=protocol
        )

    def resume(self, protocol: Any) -> tuple[Any, Any, Optional[Any]]:
        """Prepare continuing the last run with the goals *protocol* of the goal editor.

        Returns the run's state, its last result (or error) and the protocol to continue
        with: ``None`` unless the planner changed the goals, so that goals the agent chose
        itself (from a constraint table) stay.
        """
        if self.session is None:
            raise RuntimeError("There is no run to continue.")
        state, previous = self.session
        if not is_paused(previous):  # the plans of the next report replace the shown one
            self._result_before, self._shown_result = self.workspace.result, None
        if protocol.goals == self.editor_goals:
            protocol = None
        else:
            self.editor_goals = self._state_goals = list(protocol.goals)
        return state, previous, protocol

    def show_plan(self, plan: Any) -> None:
        """Make *plan*, just optimized by the running agent, the active workspace result."""
        ws = self.workspace
        ws.result = plan.result
        self._shown_result = ws.result

    def finish(
        self,
        state: Any,
        result: Any = None,
        error: Optional[BaseException] = None,
        num_plans: int = 1,
    ) -> list:
        """Record the end of a run (*result*, or the *error* it stopped with); select its plans.

        A run that finished, paused or stopped with an error holding its conversation can
        be continued (:meth:`resume`). Returns up to *num_plans* plans that make different
        trade-offs (:attr:`picks`).
        """
        from pyRadPlan.ai.agents import select_distinct_plans  # noqa: PLC0415

        if result is not None:
            self.session = (state, result)
        elif is_resumable(error):
            self.session = (state, error)
        else:
            self.session = None
        self.last_state = state
        self.picks = select_distinct_plans(state.plans, n=num_plans)
        return self.picks

    def agent_goals(self) -> Optional[list]:
        """Return the goals of the last run if the agent changed them, else None.

        The agent may choose the goals itself (from a constraint table) when it was given
        none. A frontend shows them in its goal editor and then sets :attr:`editor_goals`
        to what the editor holds now.
        """
        if self.last_state is None:
            return None
        goals = list(self.last_state.protocol.goals)
        if goals == self._state_goals:
            return None
        self._state_goals = goals
        return goals

    def publish(self) -> list[dict]:
        """Add the picks to the workspace results; return one plan tab per pick.

        The picks of an earlier run are replaced, and the active result is set back to the
        one before the run. See :meth:`plan_tab` for the tabs.
        """
        ws = self.workspace
        active = ws.active_result
        results = {n: r for n, r in ws.results.items() if n not in self.agent_doses}
        if self._result_before is None:
            results.pop(active, None)
        else:
            results[active] = self._result_before
        doses: dict = {}
        for i, p in enumerate(self.picks, start=1):
            name = unique_result_name(f"Plan_{i}", [*results, *doses])
            doses[name] = p.result
        self.agent_doses = doses
        ws.set_many(results={**results, **doses}, active_result=active)
        self._result_before = self._shown_result = None
        return [self.plan_tab(p, f"Plan {i}") for i, p in enumerate(self.picks, start=1)]

    def plan_tab(self, plan: Any, label: str) -> dict:
        """Return the tab of one plan of the last run: its key, label and workspace state.

        The tooltip is left to the frontend.
        """
        from pyRadPlan.plan import validate_pln  # noqa: PLC0415

        pln = self.last_state.pln.model_copy(deep=True)
        pln.prop_stf = {**(pln.prop_stf or {}), **plan.beams}
        return {
            "key": plan.index,
            "label": label,
            "state": {
                "cst": plan.cst,
                "pln": validate_pln(pln),
                "stf": None,
                "dij": None,
                "results": {DEFAULT_RESULT_NAME: plan.result, **self.agent_doses},
                "active_result": DEFAULT_RESULT_NAME,
            },
        }

    def load_plan(self, index: int) -> Optional[tuple[Any, dict]]:
        """Return optimization *index* of the last run and its plan tab, None if unknown."""
        state = self.last_state
        plan = next((p for p in state.plans if p.index == index), None) if state else None
        if plan is None:
            return None
        number = next((n for n, p in enumerate(self.picks, 1) if p.index == index), None)
        kind = "Blend" if plan.blend else "Opt"
        return plan, self.plan_tab(plan, f"Plan {number}" if number else f"{kind} {index}")

    def clear(self) -> None:
        """Forget the last run and remove the results it put into the workspace.

        Of the workspace results only the run's selected plans go, and the plan a paused
        run shows in place of the active result, which is the one before the run again.
        """
        self.session, self.last_state, self.picks = None, None, []
        self.editor_goals = self._state_goals = None
        doses, self.agent_doses = self.agent_doses, {}
        before, self._result_before = self._result_before, None
        shown, self._shown_result = self._shown_result, None
        ws = self.workspace
        active = ws.active_result
        current = ws.results
        results = {n: r for n, r in current.items() if doses.get(n) is not r}
        if shown is not None and results.get(active) is shown:
            if before is None:
                del results[active]
            else:
                results[active] = before
            ws.set_many(results=results, active_result=active)
        elif len(results) != len(current):
            ws.set_many(results=results, active_result=active)
