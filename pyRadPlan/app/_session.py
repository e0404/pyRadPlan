"""A planning session: workspace, workflow operations, stage tracking, views and events."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np

from pyRadPlan.core import (
    ComputeCancelledError,
    ComputeControl,
    ProgressReport,
    StatusReport,
    WarningReport,
    observe_control,
    observe_reports,
)

from ._export_records import DicomExportRecords
from ._plan import DEFAULT_PLAN, build_plan, plan_summary
from ._profiles import running_in_pyodide
from ._sequence_view import has_sequence, sequence_view
from ._session_editors import SessionEditorsMixin
from ._stages import (
    LOAD_NOTES_KEY,
    StageTracker,
    available_actions,
    merge_loaded_data,
    nested_fraction,
    only_sequencing_changed,
    progress_detail,
    recalculation_angles_match,
    sequencing_blocker,
    stage_status,
    status_text,
)
from ._views import ViewCache, grid_info, result_quantities
from ._workspace import WORKSPACE_KEYS, Workspace

logger = logging.getLogger(__name__)

#: An event sink, receiving the event dicts of ``web/PROTOCOL.md``.
EventListener = Callable[[dict], None]

#: Sessions emitting an event in the current context; an event emitted by a listener of
#: the same session is dropped instead of recursing.
_EMITTING: ContextVar[tuple[int, ...]] = ContextVar("pyRadPlan_app_emitting", default=())

#: Scenario models of the probabilistic analysis, the default first.
PROBABILISTIC_SCENARIO_MODELS: tuple[str, ...] = ("random",)


class PreconditionError(RuntimeError):
    """A workflow step cannot run in the session's current state.

    Parameters
    ----------
    message
        What is missing or wrong, addressed to the user.
    code
        Machine-readable reason a frontend can branch on, e.g. to offer
        ``physical_only`` for ``"bio_model_unsupported"``.
    details
        JSON-able entries the protocol sends as ``error.details`` (e.g. tissue issues).
    data
        Python objects for an in-process frontend that builds its own message, e.g. the
        ``TissueIssue`` objects of ``"bio_model_unsupported"``; never serialized.
    """

    def __init__(
        self,
        message: str,
        code: str = "not_available",
        details: Optional[list] = None,
        data: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details
        self.data = dict(data or {})


@dataclass
class Operation:
    """A prepared workflow step, split so a frontend can choose where it runs.

    :meth:`Session.prepare` validates the preconditions and captures the inputs; only
    :attr:`compute` does expensive work and it never touches the workspace, so it can run
    on a worker thread (Qt) or synchronously (Pyodide); :attr:`commit` writes the result
    to the workspace and belongs on the thread owning the workspace. Hosts schedule the
    parts through :meth:`Session.begin`, :meth:`Session.run`, :meth:`Session.finish` and
    :meth:`Session.abort`.
    """

    name: str
    label: str
    compute: Callable[[], Any]
    commit: Callable[[Any], Any]
    control: ComputeControl = field(default_factory=ComputeControl)
    #: Iteration cap of an optimization, used to turn its status into a fraction.
    max_iter: Optional[int] = None
    #: Non-blocking issues found while preparing (e.g. ``TissueIssue`` warnings), already
    #: reported as ``log`` events.
    warnings: list = field(default_factory=list)
    #: A stop request ends the computation with its result so far (an optimization keeps
    #: its last iterate) instead of discarding it.
    keeps_partial_result: bool = False


class _EventLogHandler(logging.Handler):
    """Forwards log records emitted during an operation as ``log`` events."""

    def __init__(self, session: Session, level: int) -> None:
        super().__init__(level)
        self._session = session
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:  # noqa: BLE001 - a malformed record must not break compute
            message = str(record.msg)
        self._session._log(record.levelname.lower(), message, record.name)


@contextmanager
def _interrupt_requests_stop(operation: Operation) -> Iterator[None]:
    """Under Pyodide, let the first interrupt stop *operation* the way the Qt Stop does.

    The browser's Stop writes SIGINT to Pyodide's interrupt buffer, which raises
    ``KeyboardInterrupt`` at the next bytecode check and so discards the run. For an
    operation keeping its partial result, the first interrupt requests a cooperative stop
    through its control instead (an optimization ends after the current iteration); a
    second one raises ``KeyboardInterrupt`` as before.

    Library code can turn the ``KeyboardInterrupt`` into another error: numpy reports any
    exception raised during the dtype promotion of a structured comparison (which runs
    Python code, e.g. inside ``np.unique(..., axis=...)``) as a ``TypeError``. An error
    escaping after the interrupt was raised is therefore re-raised as the interrupt.
    """
    if not running_in_pyodide():
        yield
        return
    import signal  # noqa: PLC0415

    control = operation.control
    interrupted = False

    def handler(signum: int, frame: Any) -> None:
        nonlocal interrupted
        if operation.keeps_partial_result and not control.stop_requested:
            control.request_stop()
            return
        interrupted = True
        raise KeyboardInterrupt

    try:
        previous = signal.signal(signal.SIGINT, handler)
    except ValueError:  # not the main thread
        yield
        return
    try:
        yield
    except Exception as exc:
        if interrupted and not isinstance(exc, ComputeCancelledError):
            raise KeyboardInterrupt from exc
        raise
    finally:
        signal.signal(signal.SIGINT, previous)


def dij_payload(loaded: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return the steering information and dose influence of a loaded file (Qt "Load Dij").

    Raises
    ------
    PreconditionError
        ``code="no_dij"`` if the file holds no dose influence matrix.
    """
    found = {key: loaded[key] for key in ("stf", "dij") if loaded.get(key) is not None}
    if "dij" not in found:
        raise PreconditionError(f"No dose-influence matrix found in {name}", "no_dij")
    return found


def _derived(build: Callable[[], Any], default: Any) -> Any:
    try:
        return build()
    except Exception:  # noqa: BLE001 - the state reports what it cannot derive as missing
        logger.debug("Could not derive a part of the session state", exc_info=True)
        return default


def _json_number(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, str):
        return value
    if np.ndim(value) == 0:
        try:
            return _json_number(value.item())
        except (AttributeError, ValueError, TypeError):
            pass
    return None


class Session(SessionEditorsMixin):
    """One planning session, independent of any GUI toolkit.

    Owns (or wraps) a :class:`Workspace` and offers the workflow operations of the Qt
    workflow widget as plain method calls. The convenience methods run synchronously in
    the calling thread; a frontend that wants the work elsewhere uses :meth:`prepare` and
    schedules the :class:`Operation` with :meth:`begin`, :meth:`run` and :meth:`finish`
    (see ``docs/development/app_layer.md``).

    Parameters
    ----------
    session_id
        Identifier put into every event.
    workspace
        Workspace to work on; a new one when omitted.
    auto_plan
        Apply :data:`default_plan` as soon as CT and structures are loaded without a plan,
        as the Qt plan form does.
    default_plan
        Partial ``PlanSummary`` of the plan applied by *auto_plan* and :meth:`run_all`.
    solver_preference
        Solvers tried in order when neither the request nor the plan names one; the first
        registered one is used. Under Pyodide only ``"scipy"`` is registered. Empty: the
        optimization problem's default solver applies.
    max_iter
        Default iteration cap of the optimization; ``None`` keeps the solver's.
    log_level
        If given, the ``pyRadPlan`` logger is lowered to this level while an operation
        runs, so its records reach the ``log`` events. Records always propagate as usual,
        so a console handler would print them too.
    profile
        ``"native"`` or ``"web"`` (default: ``"web"`` under Pyodide); gives the default
        plan unless *default_plan* is passed, and the locked plan fields.
    options
        Overrides of the profile (``default_plan`` entries are merged, ``locked_fields``
        replaced).
    capture_logs
        Forward the ``pyRadPlan`` log records emitted while an operation runs as ``log``
        events. A host with its own log handler (the Qt log panel) turns this off.
    allow_pickle
        Whether pickle files may be loaded (they run code); never under Pyodide.
    """

    def __init__(  # noqa: PLR0913 - keyword-only host options
        self,
        session_id: str = "s1",
        *,
        workspace: Optional[Workspace] = None,
        auto_plan: bool = True,
        default_plan: Optional[Mapping[str, Any]] = None,
        solver_preference: Sequence[str] = ("ipopt", "scipy"),
        max_iter: Optional[int] = None,
        log_level: Optional[int] = None,
        profile: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
        capture_logs: bool = True,
        allow_pickle: bool = True,
    ) -> None:
        self.id = session_id
        self.allow_pickle = allow_pickle
        self._owns_workspace = workspace is None
        self.workspace = workspace if workspace is not None else Workspace()
        self.auto_plan = auto_plan
        self.default_plan = dict(DEFAULT_PLAN if default_plan is None else default_plan)
        self.solver_preference = tuple(solver_preference)
        self.max_iter = max_iter
        self.log_level = log_level
        self.capture_logs = capture_logs

        self._listeners: list[EventListener] = []
        self._tracker = StageTracker().update([], self.workspace.present(), self.workspace.cst)
        #: Active result the staleness refers to; changes of other results keep it.
        self._active_result = self.workspace.result
        #: Plan the staleness refers to; a change of its sequencing settings keeps it.
        self._tracked_pln = self.workspace.pln
        self.views = ViewCache(self.workspace.get)
        #: DICOM instances this session exported, for later exports to reference.
        self.dicom_records = DicomExportRecords()
        #: Uncertainty sampling analyses by result name, with the result and quantity sampled.
        #: Probabilistic analyses by result name: (result, quantity, analysis, summary).
        self._dvh_bands: dict[str, tuple[Any, str, Any, dict[str, Any]]] = {}
        self._busy: Optional[Operation] = None
        self._idle_callbacks: list[Callable[[], Any]] = []
        self._logged: set[tuple[str, str]] = set()
        self._logged_lock = threading.Lock()
        self._init_editors(profile, options, explicit_default_plan=default_plan is not None)
        self._unsubscribe = self.workspace.subscribe(self._on_workspace_changed)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def add_listener(self, callback: EventListener) -> Callable[[], None]:
        """Receive this session's events; returns a function removing the listener."""
        self._listeners.append(callback)

        def remove() -> None:
            try:
                self._listeners.remove(callback)
            except ValueError:
                pass

        return remove

    @contextmanager
    def listening(self, callback: Optional[EventListener]) -> Iterator[None]:
        """Add *callback* as a listener for the duration of the ``with`` block."""
        if callback is None:
            yield
            return
        remove = self.add_listener(callback)
        try:
            yield
        finally:
            remove()

    def _emit(self, event: dict) -> None:
        active = _EMITTING.get()
        if not self._listeners or id(self) in active:
            return
        token = _EMITTING.set((*active, id(self)))
        try:
            event = {"event": event["event"], "session": self.id, **event}
            for callback in list(self._listeners):
                try:
                    callback(event)
                except Exception:  # noqa: BLE001 - a listener must never break compute
                    logging.getLogger("pyRadPlan.app.events").debug(
                        "Event listener raised", exc_info=True
                    )
        finally:
            _EMITTING.reset(token)

    def _emit_state(self) -> None:
        if self._listeners and id(self) not in _EMITTING.get():
            self._emit({"event": "state", "state": self.state()})

    def _log(self, level: str, message: str, logger_name: str, report: bool = False) -> None:
        # Algorithms both log a warning and report it; the log shows it once.
        with self._logged_lock:
            repeat = (level, message) in self._logged
            if repeat and not report:
                return
            if self._busy is not None:
                self._logged.add((level, message))
        event = {"event": "log", "level": level, "message": message, "logger": logger_name}
        if report:
            # A WarningReport: what the Qt workflow collects and shows after the run.
            event["report"] = True
            if repeat:
                event["repeat"] = True
        self._emit(self.history.number(event))

    def _warn(self, message: str) -> None:
        self._log("warning", message, "pyRadPlan.app", report=True)

    def _on_workspace_changed(self, changed_keys: list[str]) -> None:
        ws = self.workspace
        result = ws.result
        # A snapshot or an imported dose is announced as "result" too, but only a
        # replaced active result is a fresh one.
        tracked = [k for k in changed_keys if k != "result" or result is not self._active_result]
        self._active_result = result
        if "pln" in tracked and only_sequencing_changed(self._tracked_pln, ws.pln):
            tracked.remove("pln")
        self._tracked_pln = ws.pln
        self._tracker = self._tracker.update(tracked, ws.present(), ws.cst)
        self.views.invalidate()
        self._editors_workspace_changed(changed_keys)
        # A running operation emits the state once it ends, after all of its writes.
        if self._busy is None:
            self._emit_state()

    def _on_report(self, operation: Operation) -> Callable[[Any], None]:
        def observe(report: Any) -> None:
            if isinstance(report, WarningReport):
                self._warn(report.message)
            elif isinstance(report, ProgressReport):
                if not report.levels or not self._listeners:
                    return
                self._emit(
                    {
                        "event": "progress",
                        "label": operation.label,
                        "fraction": nested_fraction(report.levels),
                        "detail": progress_detail(report.levels),
                    }
                )
            elif isinstance(report, StatusReport):
                data = {key: _json_number(value) for key, value in report.data.items()}
                data = {key: value for key, value in data.items() if value is not None}
                self._editors_status(operation, data)
                if not self._listeners:
                    return
                iteration = data.get("iteration")
                fraction = None
                if operation.max_iter and isinstance(iteration, (int, float)):
                    fraction = min(max(float(iteration) / operation.max_iter, 0.0), 1.0)
                detail = " · ".join(
                    f"{key} {value:.6g}" if isinstance(value, float) else f"{key} {value}"
                    for key, value in data.items()
                )
                self._emit(
                    {
                        "event": "progress",
                        "label": operation.label,
                        "fraction": fraction,
                        "detail": detail or report.message,
                        "data": data,
                    }
                )

        return observe

    @contextmanager
    def _capture_logs(self) -> Iterator[None]:
        if not self.capture_logs:
            yield
            return
        package_logger = logging.getLogger("pyRadPlan")
        handler = _EventLogHandler(self, self.log_level or logging.NOTSET)
        previous = package_logger.level
        if self.log_level is not None and package_logger.getEffectiveLevel() > self.log_level:
            package_logger.setLevel(self.log_level)
        package_logger.addHandler(handler)
        try:
            yield
        finally:
            package_logger.removeHandler(handler)
            package_logger.setLevel(previous)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def tracker(self) -> StageTracker:
        """The staleness flags of the computed products."""
        return self._tracker

    @property
    def busy(self) -> bool:
        """Whether an operation is running."""
        return self._busy is not None

    def stages(self) -> dict[str, str]:
        """Status (missing / done / stale) of every workflow stage."""
        return stage_status(self.workspace.present(), self._tracker)

    def actions(self) -> dict[str, bool]:
        """Which workflow actions can run now."""
        if self._busy is not None:
            return dict.fromkeys(available_actions(()), False)
        return available_actions(self.workspace.present())

    def state(self) -> dict[str, Any]:
        """Return the JSON-able ``SessionState`` (see ``web/PROTOCOL.md``).

        Parts that cannot be derived from the stored objects (e.g. placeholders a host
        put into the workspace) are reported as missing instead of raising.
        """
        ws = self.workspace
        present = ws.present()

        def ct_info() -> Optional[dict[str, Any]]:
            if ws.ct is None:
                return None
            scenarios = int(getattr(ws.ct, "num_of_ct_scen", 1))
            return {**grid_info(ws.ct), "num_scenarios": scenarios}

        def structures() -> list[dict[str, Any]]:
            if ws.cst is None:
                return []
            return [
                {
                    "name": voi.name,
                    "type": voi.voi_type,
                    "color": [int(c) for c in voi.color],
                    "visible": bool(voi.visible),
                    "index": i,
                }
                for i, voi in enumerate(ws.cst.vois)
            ]

        state = {
            "session": self.id,
            "has": {key: key in present for key in WORKSPACE_KEYS},
            "stages": self.stages(),
            "actions": self.actions(),
            "ct": _derived(ct_info, None),
            "plan": _derived(lambda: plan_summary(ws.pln), None),
            "quantities": result_quantities(ws.result_entries()),
            "structures": _derived(structures, []),
            "status": self._busy.label if self._busy else status_text(present, self._tracker),
            "busy": self._busy.label if self._busy else None,
        }
        blocker = self._busy.label + " is still running" if self._busy else None
        blocker = blocker or _derived(self.sequencing_blocker, "Sequencing is not available.")
        state["sequencing"] = {
            "available": blocker is None,
            "reason": blocker,
            "sequenced": _derived(lambda: has_sequence(ws.result), False),
        }
        return self._editors_state(state)

    # ------------------------------------------------------------------
    # Host-scheduled operations
    # ------------------------------------------------------------------

    def begin(self, operation: Operation) -> None:
        """Mark *operation* as running (on the thread owning the workspace).

        Starts its history and emits the busy state. Every :meth:`begin` must be followed
        by :meth:`finish` or :meth:`abort`.

        Raises
        ------
        PreconditionError
            ``code="busy"`` while another operation runs.
        """
        if self._busy is not None:
            raise PreconditionError(f"{self._busy.label} is still running", "busy")
        self._busy = operation
        with self._logged_lock:
            self._logged.clear()
        self._editors_begin(operation)
        self._emit_state()

    def run(self, operation: Operation) -> Any:
        """Compute *operation* and return its value; may run on a worker thread.

        Installs the report, control and log observation in the calling thread, so the
        progress, status and warning reports of the algorithms become events. Never writes
        the workspace.
        """
        if self._busy is not operation:
            raise RuntimeError(f"{operation.label}: call begin() before run()")
        with (
            observe_reports(self._on_report(operation)),
            observe_control(operation.control),
            self._capture_logs(),
            _interrupt_requests_stop(operation),
        ):
            return operation.compute()

    def finish(self, operation: Operation, value: Any) -> Any:
        """Commit the computed *value* to the workspace and end *operation*.

        Returns what the commit returns. A failing commit aborts the operation and
        re-raises.
        """
        if self._busy is not operation:
            raise RuntimeError(f"{operation.label} is not running")
        try:
            committed = operation.commit(value)
        except BaseException as exc:
            self.abort(operation, exc)
            raise
        self._editors_end(operation, "stopped" if operation.control.stop_requested else "done")
        self._emit({"event": "progress", "label": operation.label, "fraction": 1.0, "detail": ""})
        self._busy = None
        self._emit_state()
        self._run_idle_callbacks()
        return committed

    def abort(self, operation: Operation, exc: Optional[BaseException] = None) -> None:
        """End *operation* without a result: ``"stopped"`` when cancelled, else ``"failed"``."""
        if self._busy is not operation:
            return
        cancelled = isinstance(exc, (ComputeCancelledError, KeyboardInterrupt))
        self._editors_end(operation, "stopped" if cancelled else "failed")
        self._busy = None
        self._emit_state()
        self._run_idle_callbacks()

    def call_when_idle(self, callback: Callable[[], Any]) -> None:
        """Call *callback* now, or once the running operation has ended (or was aborted).

        Lets an in-process frontend keep an edit the session refuses while busy, e.g. a
        structure edited while a calculation runs, and apply it afterwards on the thread
        ending the operation. A failing callback is logged.
        """
        if self._busy is None:
            callback()
        else:
            self._idle_callbacks.append(callback)

    def _run_idle_callbacks(self) -> None:
        callbacks, self._idle_callbacks = self._idle_callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception:  # noqa: BLE001 - one deferred edit must not break the others
                logger.exception("A deferred edit failed")

    # ------------------------------------------------------------------
    # Running operations
    # ------------------------------------------------------------------

    def execute(self, operation: Operation) -> Any:
        """Run a prepared operation synchronously and commit its result.

        Progress, status and warning reports of the pyRadPlan algorithms it calls become
        ``progress`` / ``log`` events; the state is emitted when it starts and ends. The
        same as :meth:`begin`, :meth:`run` and :meth:`finish` in one thread.
        """
        self.begin(operation)
        try:
            value = self.run(operation)
        except BaseException as exc:
            self.abort(operation, exc)
            raise
        return self.finish(operation, value)

    def cancel(self) -> None:
        """Request a cooperative stop of the running operation (no-op when idle).

        Only reachable from another thread, or under Pyodide through its interrupt
        buffer (which raises :class:`KeyboardInterrupt` instead).
        """
        if self._busy is not None:
            self._busy.control.request_stop()

    def prepare(self, action: str, **params: Any) -> Operation:
        """Validate and capture the inputs of *action*, returning an :class:`Operation`."""
        builder = getattr(self, f"_prepare_{action}", None)
        if builder is None:
            raise ValueError(f"Unknown operation {action!r}")
        return builder(**params)

    def _require(self, action: str) -> None:
        if self._busy is not None:
            raise PreconditionError(f"{self._busy.label} is still running", "busy")
        if not available_actions(self.workspace.present())[action]:
            needs = {
                "generate_stf": "a CT, structures and a plan",
                "calc_dose_influence": "a CT, structures and a plan",
                "optimize": "steering information and a dose influence matrix",
                "recalc": "a dose influence matrix and an optimized result",
                "probabilistic_analysis": "steering information and an optimized result",
            }[action]
            raise PreconditionError(f"{action} needs {needs}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _commit_loaded(self, data: Mapping[str, Any]) -> list[str]:
        ws = self.workspace
        payload, warnings = merge_loaded_data(
            data, ws.has("ct"), WORKSPACE_KEYS, ws.results, ws.active_result
        )
        warnings = [*(data.get(LOAD_NOTES_KEY) or ()), *warnings]
        for message in warnings:
            self._warn(message)
        after = {**ws.snapshot(), **payload}
        if (
            self.auto_plan
            and after.get("pln") is None
            and after.get("ct") is not None
            and after.get("cst") is not None
        ):
            try:
                payload["pln"] = build_plan(None, self.default_plan)
            except Exception as exc:  # noqa: BLE001 - the data is loaded nonetheless
                message = f"Default plan not applied: {type(exc).__name__}: {exc}"
                self._warn(message)
                warnings.append(message)
        if payload:
            ws.set_many(**payload)
        return warnings

    def merge_loaded(self, data: Mapping[str, Any]) -> list[str]:
        """Merge objects a host loaded itself into the workspace, as a load does.

        A CT starts a new patient and replaces all results; without one, a loaded plan
        result replaces the active result and other loaded results are added (see
        :func:`merge_loaded_data`). Returns the user-facing warnings, which are also
        reported as ``log`` events.
        """
        self._require_idle()
        return self._commit_loaded(data)

    def _prepare_load_dij(self, path: Any, label: Optional[str] = None) -> Operation:
        name = os.path.basename(os.fspath(path))

        from ._io import check_pickle_load, load_path_data, prepare_load_dij  # noqa: PLC0415

        check_pickle_load(path, self.allow_pickle)
        return prepare_load_dij(self, name, lambda: load_path_data(path, self.allow_pickle), label)

    def _prepare_load_path(self, path: Any, label: Optional[str] = None) -> Operation:
        from ._io import check_pickle_load, load_path_data  # noqa: PLC0415

        check_pickle_load(path, self.allow_pickle)
        return Operation(
            "load_path",
            label or f"Loading {os.path.basename(os.fspath(path))}",
            lambda: load_path_data(path, self.allow_pickle),
            self._commit_loaded,
        )

    # Native file operations (paths, not uploads), defined in ``_io``.

    def _prepare_save_path(self, **params: Any) -> Operation:
        from ._io import prepare_save_path  # noqa: PLC0415

        return prepare_save_path(self, **params)

    def _prepare_export_path(self, **params: Any) -> Operation:
        from ._export import prepare_export_path  # noqa: PLC0415

        return prepare_export_path(self, **params)

    def _prepare_import_image(self, **params: Any) -> Operation:
        from ._io import prepare_import_image  # noqa: PLC0415

        return prepare_import_image(self, **params)

    def _prepare_import_binary(self, **params: Any) -> Operation:
        from ._io import prepare_import_binary  # noqa: PLC0415

        return prepare_import_binary(self, **params)

    def _prepare_scan_dicom(self, **params: Any) -> Operation:
        from ._io import prepare_scan_dicom  # noqa: PLC0415

        return prepare_scan_dicom(self, **params)

    def _prepare_import_dicom(self, **params: Any) -> Operation:
        from ._io import prepare_import_dicom  # noqa: PLC0415

        return prepare_import_dicom(self, **params)

    def _prepare_scan_voxelplan(self, **params: Any) -> Operation:
        from ._io import prepare_scan_voxelplan  # noqa: PLC0415

        return prepare_scan_voxelplan(self, **params)

    def _prepare_import_voxelplan(self, **params: Any) -> Operation:
        from ._io import prepare_import_voxelplan  # noqa: PLC0415

        return prepare_import_voxelplan(self, **params)

    def _prepare_load_phantom(self, name: str) -> Operation:
        from pyRadPlan.io import phantom_path  # noqa: PLC0415

        return self._prepare_load_path(phantom_path(name), label=f"Loading {name}")

    def _prepare_load_file(self, filename: str, data: Any, kind: str = "auto") -> Operation:
        from ._io import prepare_load_file  # noqa: PLC0415

        return prepare_load_file(self, filename, data, kind)

    def load_phantom(self, name: str) -> None:
        """Load a bundled phantom (see :func:`pyRadPlan.io.available_phantoms`)."""
        self.execute(self.prepare("load_phantom", name=name))

    def load_path(self, path: Any) -> None:
        """Load everything a file or DICOM folder holds, as the Qt "Load File" does."""
        self.execute(self.prepare("load_path", path=path))

    def load_file(self, filename: str, data: Any, kind: str = "auto") -> None:
        """Load a file from its raw bytes; *filename* selects the importer by its ending."""
        self.execute(self.prepare("load_file", filename=filename, data=data, kind=kind))

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    def get_plan(self) -> Optional[dict[str, Any]]:
        """Return the ``PlanSummary`` of the current plan (``None`` without one)."""
        return plan_summary(self.workspace.pln)

    def set_plan(self, changes: Mapping[str, Any]) -> None:
        """Apply a partial ``PlanSummary`` to the current (or the default) plan."""
        if self._busy is not None:
            raise PreconditionError(f"{self._busy.label} is still running", "busy")
        self.workspace.pln = self._build_plan_checked(self.workspace.pln, changes)

    def _ensure_plan(self) -> None:
        if self.workspace.pln is None:
            self.workspace.pln = build_plan(None, self.default_plan)

    # ------------------------------------------------------------------
    # Checks before a calculation
    # ------------------------------------------------------------------

    def _tissue_issues(self, pln: Any, cst: Any) -> list:
        """Return the issues of the tissue check the plan's dose engine runs."""
        from pyRadPlan.biology._editing import (  # noqa: PLC0415
            load_machine_quietly,
            plan_dose_engine,
            tissue_issues_quietly,
        )
        from pyRadPlan.biology.models import BiologicalModel  # noqa: PLC0415

        model = getattr(pln, "bio_model", None)
        if not isinstance(model, BiologicalModel) or model.model == "none" or cst is None:
            return []
        machine = getattr(pln, "machine", None)
        if isinstance(machine, str) or machine is None:
            machine = load_machine_quietly(
                getattr(pln, "radiation_mode", ""), machine or "Generic"
            )
        return tissue_issues_quietly(machine, model, cst, plan_dose_engine(pln))

    def _check_bio_model(self, step: str, physical_only: bool) -> tuple[list, Optional[Any]]:
        """Check the biological model as the Qt widget does, with the answer given up front.

        Invalid reference alpha_x / beta_x always block. Other errors block unless
        *physical_only* is set, which switches the plan's model to ``none``. Warnings are
        reported as ``log`` events and returned, unless the model was switched off.

        Returns the warnings and the physical-only plan (``None`` if the plan stays as it
        is). Nothing is written to the workspace: the operation computes with that plan
        and its commit writes it, as the Qt dialog does. The errors travel as
        ``PreconditionError.data``: ``issues`` (the ``TissueIssue`` errors) and ``model``
        (the plan's ``BiologicalModel``).
        """
        ws = self.workspace
        issues = self._tissue_issues(ws.pln, ws.cst)
        errors = [issue for issue in issues if issue.is_error]
        warnings = [issue for issue in issues if not issue.is_error]
        for issue in warnings:
            self._warn(f"{step}: {issue}")
        if not errors:
            return warnings, None
        text = "\n".join(f"- {issue}" for issue in errors)
        model = ws.pln.bio_model
        data = {"issues": errors, "model": model}
        if any(issue.kind == "invalid_reference" for issue in errors):
            raise PreconditionError(
                f"{step}: invalid reference photon parameters alpha_x / beta_x, which no "
                f"biological model can be evaluated with:\n{text}",
                "invalid_reference",
                data=data,
            )
        if not physical_only:
            raise PreconditionError(
                f"{step}: the biological model '{model.model}' cannot be evaluated for the "
                f"structures, machine and dose engine of the plan:\n{text}\n"
                "Fix the tissue parameters, choose another model, or pass "
                "physical_only=true to calculate the physical dose only.",
                "bio_model_unsupported",
                data=data,
            )
        from pyRadPlan.plan import validate_pln  # noqa: PLC0415

        pln = ws.pln
        fields = {name: deepcopy(getattr(pln, name)) for name in type(pln).model_fields}
        fields["bio_model"] = "none"
        return [], validate_pln(type(pln)(**fields))

    def _check_objective_quantities(self) -> None:
        """Biological objectives need a dose influence computed with a biological model."""
        ws = self.workspace
        dij = ws.dij
        if dij is None or getattr(dij, "bio_model", None) is not None:
            return
        if getattr(dij, "alpha_dose", None) is not None:
            return
        from pyRadPlan.quantities import get_available_quantities  # noqa: PLC0415

        quantities = get_available_quantities()
        found: list[tuple[str, str]] = []
        for voi in getattr(ws.cst, "vois", None) or []:
            for objective in getattr(voi, "objectives", None) or []:
                identifier = getattr(objective, "quantity", None)
                quantity = quantities.get(identifier) if isinstance(identifier, str) else None
                if quantity is not None and quantity.biological:
                    entry = (voi.name, identifier)
                    if entry not in found:
                        found.append(entry)
        if found:
            raise PreconditionError(
                "These objectives are evaluated on biological quantities: "
                + ", ".join(f"{name}: {identifier}" for name, identifier in found)
                + ", but the dose influence holds the physical dose only. Select a "
                "biological model and calculate the dose influence again, or evaluate the "
                "objectives on the physical dose.",
                "biological_objectives",
                data={"objectives": found},
            )

    # ------------------------------------------------------------------
    # Workflow
    # ------------------------------------------------------------------

    def _prepare_generate_stf(self) -> Operation:
        self._require("generate_stf")
        ws = self.workspace
        ct, cst, pln = ws.ct, ws.cst, ws.pln

        def compute() -> Any:
            from pyRadPlan import generate_stf  # noqa: PLC0415

            return generate_stf(ct, cst, pln)

        return Operation(
            "generate_stf", "Generating beam geometry", compute, lambda stf: ws.set("stf", stf)
        )

    def _prepare_calc_dose_influence(self, physical_only: bool = False) -> Operation:
        self._require("calc_dose_influence")
        warnings, physical_pln = self._check_bio_model("Calculate dose influence", physical_only)
        ws = self.workspace
        ct, cst = ws.ct, ws.cst
        pln = physical_pln if physical_pln is not None else ws.pln

        def compute() -> tuple:
            from pyRadPlan import calc_dose_influence, generate_stf  # noqa: PLC0415

            stf = generate_stf(ct, cst, pln)
            return stf, calc_dose_influence(ct, cst, stf, pln)

        def commit(value: tuple) -> None:
            stf, dij = value
            written = {"stf": stf, "dij": dij}
            if physical_pln is not None:
                written["pln"] = physical_pln
            ws.set_many(**written)

        return Operation(
            "calc_dose_influence",
            "Calculating dose influence",
            compute,
            commit,
            warnings=warnings,
        )

    def _preferred_solver(self) -> Optional[str]:
        from pyRadPlan.optimization.solvers import get_available_solvers  # noqa: PLC0415

        solvers = get_available_solvers()
        return next((name for name in self.solver_preference if name in solvers), None)

    def _prop_opt(self, pln: Any, solver: Optional[str], max_iter: Optional[int]) -> dict:
        prop_opt = dict(pln.prop_opt or {})
        if solver is not None:
            prop_opt["solver"] = solver
        elif "solver" not in prop_opt:
            preferred = self._preferred_solver()
            if preferred is not None:
                prop_opt["solver"] = preferred
        max_iter = max_iter if max_iter is not None else self.max_iter
        if max_iter is not None:
            prop_opt["max_iter"] = int(max_iter)
        return prop_opt

    def _prepare_optimize(
        self, solver: Optional[str] = None, max_iter: Optional[int] = None
    ) -> Operation:
        self._require("optimize")
        self._check_objective_quantities()
        ws = self.workspace
        ct, cst, stf, dij, pln = ws.ct, ws.cst, ws.stf, ws.dij, ws.pln
        prop_opt = self._prop_opt(pln, solver, max_iter)
        unchanged = prop_opt == dict(pln.prop_opt or {})
        opt_pln = pln if unchanged else pln.model_copy(update={"prop_opt": prop_opt})

        def compute() -> tuple:
            from pyRadPlan import fluence_optimization  # noqa: PLC0415

            info: dict = {}
            result = fluence_optimization(
                ct, cst, stf, dij, opt_pln, opt_info=info, scenarios=True
            )
            return result, info

        def commit(value: tuple) -> dict:
            result, info = value
            ws.result = result
            history = info.get("obj_history") or []
            solver_config = prop_opt.get("solver")
            return {
                # A configured solver is stored as {"name": ..., <options>}; report its name.
                "solver": solver_config.get("name")
                if isinstance(solver_config, Mapping)
                else solver_config,
                "num_iter": info.get("num_iter"),
                "objective": float(history[-1]) if history else None,
            }

        max_iter_value = prop_opt.get("max_iter")
        return Operation(
            "optimize",
            "Optimizing fluence",
            compute,
            commit,
            max_iter=int(max_iter_value) if isinstance(max_iter_value, (int, float)) else None,
            keeps_partial_result=True,
        )

    def _prepare_recalc(self, physical_only: bool = False) -> Operation:
        self._require("recalc")
        ws = self.workspace
        weights = ws.result.fluence
        if weights is None:
            raise PreconditionError("No beamlet weights found in the current result", "no_weights")
        if not recalculation_angles_match(ws.pln, ws.stf):
            raise PreconditionError(
                "The plan's beam angles or beam count differ from the stored steering "
                "information. Calculate the dose influence and optimize again before "
                "recalculating dose.",
                "beam_geometry_changed",
            )
        warnings, physical_pln = self._check_bio_model("Recalculate dose", physical_only)
        ct, cst, stf = ws.ct, ws.cst, ws.stf
        pln = physical_pln if physical_pln is not None else ws.pln

        def compute() -> tuple:
            from pyRadPlan import calc_dose_forward  # noqa: PLC0415
            from pyRadPlan.stf import resolve_iso_centers  # noqa: PLC0415

            iso_centers = resolve_iso_centers(
                (pln.prop_stf or {}).get("iso_center"), cst, len(stf.beams)
            )
            recalc_stf = stf
            if not np.allclose([beam.iso_center for beam in stf.beams], iso_centers):
                recalc_stf = deepcopy(stf)
                for beam, iso_center in zip(recalc_stf.beams, iso_centers):
                    beam.iso_center = iso_center
            result = calc_dose_forward(ct, cst, recalc_stf, pln, weights)
            if result.fluence is None:
                result = result.model_copy(update={"fluence": weights})
            return recalc_stf, result

        def commit(value: tuple) -> None:
            recalc_stf, result = value
            written: dict[str, Any] = {"result": result}
            if recalc_stf is not stf:
                written["stf"] = recalc_stf
            if physical_pln is not None:
                written["pln"] = physical_pln
            ws.set_many(**written)

        return Operation("recalc", "Recalculating dose", compute, commit, warnings=warnings)

    def probabilistic_defaults(self) -> dict[str, Any]:
        """Return the settings :meth:`probabilistic_analysis` starts from.

        The scenario model (``scenario_model``, one of ``scenario_models``; only
        ``"random"`` sampling so far), matRad's number of samples and the uncertainties of
        the plan's scenario model (setup SD per axis in mm, absolute range SD in mm,
        relative range SD in %), which are matRad's defaults unless the user set them.
        """
        from pyRadPlan.analysis import DEFAULT_SAMPLING_SCENARIOS  # noqa: PLC0415
        from pyRadPlan.analysis import random_scenario_model  # noqa: PLC0415

        pln = self.workspace.pln
        model = random_scenario_model(getattr(pln, "scenarios", None) if pln else None)
        return {
            "scenario_model": PROBABILISTIC_SCENARIO_MODELS[0],
            "scenario_models": list(PROBABILISTIC_SCENARIO_MODELS),
            "n_samples": DEFAULT_SAMPLING_SCENARIOS,
            "seed": None,
            "setup_sd": [float(v) for v in model.setup.sd],
            "range_abs_sd": float(model.range.abs_sd),
            "range_rel_sd": float(model.range.rel_sd),
        }

    def _prepare_probabilistic_analysis(  # noqa: PLR0913
        self,
        scenario_model: str = "random",
        n_samples: Optional[int] = None,
        seed: Optional[int] = None,
        setup_sd: Optional[Sequence[float]] = None,
        range_abs_sd: Optional[float] = None,
        range_rel_sd: Optional[float] = None,
        structures: Optional[Sequence[str]] = None,
        physical_only: bool = False,
    ) -> Operation:
        if scenario_model not in PROBABILISTIC_SCENARIO_MODELS:
            raise ValueError(
                f"Unknown scenario model {scenario_model!r} for a probabilistic analysis; "
                f"available: {', '.join(PROBABILISTIC_SCENARIO_MODELS)}"
            )
        self._require("probabilistic_analysis")
        ws = self.workspace
        weights = ws.result.fluence
        if weights is None:
            raise PreconditionError("No beamlet weights found in the current result", "no_weights")
        if not recalculation_angles_match(ws.pln, ws.stf):
            raise PreconditionError(
                "The plan's beam angles or beam count differ from the stored steering "
                "information. Calculate the dose influence and optimize again before "
                "sampling.",
                "beam_geometry_changed",
            )
        warnings, physical_pln = self._check_bio_model("Probabilistic Analysis", physical_only)
        from pyRadPlan.analysis import random_scenario_model  # noqa: PLC0415

        defaults = self.probabilistic_defaults()
        model = random_scenario_model(
            ws.pln.scenarios,
            n_samples=int(defaults["n_samples"] if n_samples is None else n_samples),
            seed=None if seed is None else int(seed),
        )
        if setup_sd is not None:
            model.setup = type(model.setup).model_validate(
                {**model.setup.model_dump(), "sd": tuple(float(v) for v in setup_sd)}
            )
        range_changes = {
            k: float(v)
            for k, v in (("abs_sd", range_abs_sd), ("rel_sd", range_rel_sd))
            if v is not None
        }
        if range_changes:
            model.range = type(model.range).model_validate(
                {**model.range.model_dump(), **range_changes}
            )
        ct, cst, stf = ws.ct, ws.cst, ws.stf
        pln = physical_pln if physical_pln is not None else ws.pln
        result, name = ws.result, ws.active_result
        selected = None if structures is None else list(structures)

        def compute() -> tuple:
            from pyRadPlan.analysis import sample_scenarios, sampling_analysis  # noqa: PLC0415

            sampling = sample_scenarios(
                ct, cst, stf, pln, weights, scenarios=model, structures=selected
            )
            return sampling.quantity, sampling_analysis(sampling, gamma_criterion=None)

        settings = {
            "scenario_model": scenario_model,
            "n_samples": int(model.n_samples),
            "seed": None if seed is None else int(seed),
            "setup_sd": [float(v) for v in model.setup.sd],
            "range_abs_sd": float(model.range.abs_sd),
            "range_rel_sd": float(model.range.rel_sd),
        }

        def commit(value: tuple) -> dict[str, Any]:
            quantity, analysis = value
            summary = {
                "result": name,
                "quantity": quantity,
                "num_scenarios": len(analysis.weights),
                "structures": analysis.dvh_bands.names,
                "sufficient_statistics": bool(analysis.sufficient_statistics),
                "settings": settings,
            }
            self._dvh_bands[name] = (result, quantity, analysis, summary)
            return summary

        return Operation(
            "probabilistic_analysis", "Probabilistic analysis", compute, commit, warnings=warnings
        )

    def probabilistic_analysis(self, **params: Any) -> dict[str, Any]:
        """Recompute the active result in random error scenarios and keep its DVH bands.

        Parameters are those of :meth:`probabilistic_defaults` plus ``structures``. The bands
        belong to the active result and are dropped once it changes (see
        :meth:`dvh_band_collections`). Returns a summary of the sampling.
        """
        return self.execute(self.prepare("probabilistic_analysis", **params))

    def _drop_stale_probabilistic_analyses(self) -> None:
        results = self.workspace.results
        self._dvh_bands = {
            name: entry for name, entry in self._dvh_bands.items() if results.get(name) is entry[0]
        }

    def last_probabilistic_analysis(self) -> Optional[dict[str, Any]]:
        """Summary of the active result's probabilistic analysis, ``None`` without one.

        As :meth:`probabilistic_analysis` returned it, including the ``settings`` it ran
        with, so a frontend can show the kept analysis again instead of recomputing it.
        """
        self._drop_stale_probabilistic_analyses()
        entry = self._dvh_bands.get(self.workspace.active_result)
        return None if entry is None else entry[3]

    def dvh_band_collections(self) -> dict[str, Any]:
        """DVH bands of the current results by component key of the sampled quantity.

        Bands of a result that was replaced or removed since its sampling are dropped.
        """
        from pyRadPlan.quantities._display_names import result_key  # noqa: PLC0415

        self._drop_stale_probabilistic_analyses()
        active = self.workspace.active_result
        collections = {}
        for name, (_, quantity, analysis, _) in self._dvh_bands.items():
            tag = "" if name == active else name
            collections[result_key(tag, quantity)] = analysis.dvh_bands
        return collections

    def sequencing_blocker(self) -> Optional[str]:
        """Why the active result cannot be sequenced now (``None`` if it can)."""
        ws = self.workspace
        return sequencing_blocker(ws.present(), self._tracker, ws.pln)

    def _prepare_sequence(self) -> Operation:
        if self._busy is not None:
            raise PreconditionError(f"{self._busy.label} is still running", "busy")
        blocker = self.sequencing_blocker()
        if blocker is not None:
            raise PreconditionError(blocker)
        ws = self.workspace
        result, pln, stf, dij = ws.result, ws.pln, ws.stf, ws.dij

        def compute() -> Any:
            from pyRadPlan import run_sequencing  # noqa: PLC0415

            # Sequenced on a copy: the result in the workspace stays as it is until the
            # commit, also when the run fails or is stopped.
            return run_sequencing(deepcopy(result), pln, stf, dij=dij)

        def commit(value: Any) -> None:
            ws.result = value

        return Operation("sequence", "Sequencing", compute, commit)

    def sequence(self) -> None:
        """Sequence the active result with the plan's sequencer (``prop_seq``).

        The sequenced result replaces the active result; other results are kept.
        """
        self.execute(self.prepare("sequence"))

    def generate_stf(self) -> None:
        """Generate the steering information (beam geometry) for the plan."""
        self.execute(self.prepare("generate_stf"))

    def calc_dose_influence(self, physical_only: bool = False) -> None:
        """Generate the beams and calculate their dose influence (Qt "Calc. Dose Influence")."""
        self.execute(self.prepare("calc_dose_influence", physical_only=physical_only))

    def optimize(self, solver: Optional[str] = None, max_iter: Optional[int] = None) -> dict:
        """Optimize the fluence and store the result as the active result.

        Other results (snapshots, imported doses) are kept.

        Returns the solver used, the iteration count and the final objective value.
        """
        summary = self.execute(self.prepare("optimize", solver=solver, max_iter=max_iter))
        logger.info("Optimization finished: %s", summary)
        return summary

    def recalc(self, physical_only: bool = False) -> None:
        """Recalculate the dose of the active result's weights with the current plan.

        The forward result replaces the active result; other results are kept.
        """
        self.execute(self.prepare("recalc", physical_only=physical_only))

    def run_all(
        self,
        solver: Optional[str] = None,
        max_iter: Optional[int] = None,
        physical_only: bool = False,
    ) -> None:
        """Run every step that is missing or stale: plan, dose influence, optimization."""
        if not self.workspace.has("ct", "cst"):
            raise PreconditionError(
                "run_all needs a CT and structures; load data first", "no_data"
            )
        self._ensure_plan()
        stages = self.stages()
        if stages["dij"] != "done" or stages["stf"] == "stale":
            self.calc_dose_influence(physical_only=physical_only)
        if self.stages()["optimization"] != "done":
            self.optimize(solver=solver, max_iter=max_iter)

    # ------------------------------------------------------------------
    # Views
    # ------------------------------------------------------------------

    def volume(self, name: str, phase: int = 0) -> dict[str, Any]:
        """``"ct"`` or a result quantity as a ``Volume`` on the CT grid, ``(z, y, x)``."""
        return self.views.volume(name, phase)

    def structure_masks(self, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
        """uint8 masks of the structures on the CT grid, ``(z, y, x)``."""
        return self.views.structure_masks(names)

    def dvh(
        self,
        quantity: Optional[str] = None,
        names: Optional[Sequence[str]] = None,
        num_points: int = 500,
    ) -> dict[str, Any]:
        """Cumulative DVHs of the structures for a result quantity."""
        return self.views.dvh(quantity, names, num_points)

    def sequence_view(self) -> dict[str, Any]:
        """Return the delivery sequence of the active result, as a sequence viewer draws it."""
        ws = self.workspace
        if not has_sequence(ws.result):
            raise PreconditionError("The active result has no delivery sequence.", "no_sequence")
        return sequence_view(ws.result, ws.stf, ws.ct, ws.cst)

    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release the views and listeners; clears the workspace if the session owns it."""
        self._unsubscribe()
        self._listeners.clear()
        self.views.clear()
        if self._owns_workspace:
            self.workspace.clear()
