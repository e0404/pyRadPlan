"""Tests for the ProgressReporter mixin and report value objects."""

import threading
import time

import pytest

from pyRadPlan.core import (
    ComputeCancelledError,
    ComputeControl,
    ProgressReport,
    ProgressReporter,
    StatusReport,
    checkpoint,
    observe_control,
    observe_reports,
)


class _Algo(ProgressReporter):
    """Minimal algorithm using the mixin; no console bar, no throttling."""

    console_progress = False

    def __init__(self):
        super().__init__()
        self.min_report_interval = 0.0


def _collect(algo):
    reports = []
    algo.add_report_observer(reports.append)
    return reports


def test_single_level_progress():
    algo = _Algo()
    reports = _collect(algo)

    out = list(algo.track(range(3), name="Beam"))
    assert out == [0, 1, 2]

    progress = [r for r in reports if isinstance(r, ProgressReport)]
    # push (0/3), three advances (1,2,3), pop (empty)
    assert progress[0].levels[0].name == "Beam"
    assert progress[0].levels[0].total == 3
    # the last non-empty snapshot reached current == total
    non_empty = [r for r in progress if r.levels]
    assert non_empty[-1].levels[0].current == 3


def test_nested_multi_level_progress():
    algo = _Algo()
    reports = _collect(algo)

    seen_depths = set()
    for _i in algo.track(range(2), name="Beam"):
        for _j in algo.track(range(2), name="Ray"):
            pass
        seen_depths.add(max(len(r.levels) for r in reports if isinstance(r, ProgressReport)))

    # At some point two levels (Beam + Ray) were active simultaneously.
    two_level = [r for r in reports if isinstance(r, ProgressReport) and len(r.levels) == 2]
    assert two_level, "expected nested Beam/Ray progress reports"
    names = {(r.levels[0].name, r.levels[1].name) for r in two_level}
    assert ("Beam", "Ray") in names


def test_status_is_separate_from_progress():
    algo = _Algo()
    reports = _collect(algo)

    algo.report_status(iteration=5, objective=12.3, message="iter 5")

    statuses = [r for r in reports if isinstance(r, StatusReport)]
    assert len(statuses) == 1
    assert statuses[0].data["objective"] == 12.3
    assert statuses[0].data["iteration"] == 5
    # A status report carries no progress levels.
    assert not any(isinstance(r, ProgressReport) for r in reports)


def test_context_scoped_observer():
    algo = _Algo()  # no observer registered on the instance
    reports = []

    with observe_reports(reports.append):
        list(algo.track(range(2), name="Beam"))

    assert any(isinstance(r, ProgressReport) for r in reports)

    # Outside the context, new reports are not collected.
    reports.clear()
    list(algo.track(range(2), name="Beam"))
    assert reports == []


def test_observer_exception_does_not_break_iteration():
    algo = _Algo()

    def _bad(_report):
        raise ValueError("boom")

    algo.add_report_observer(_bad)
    # Must complete despite the failing observer.
    assert list(algo.track(range(3), name="Beam")) == [0, 1, 2]


def test_cancel_check():
    algo = _Algo()
    assert not algo.should_cancel()
    algo.set_cancel_check(lambda: True)
    assert algo.should_cancel()


def test_compute_control_stop_unblocks_and_flags():
    control = ComputeControl()
    assert not control.stop_requested
    assert not control.is_paused

    control.pause()
    assert control.is_paused

    # request_stop must clear stop flag state and release a paused wait.
    control.request_stop()
    assert control.stop_requested
    assert not control.is_paused  # stop takes precedence over pause
    # wait_if_paused returns immediately once stopped.
    control.wait_if_paused(timeout=1.0)


def test_compute_control_pause_blocks_then_resumes():
    control = ComputeControl()
    control.pause()

    released = threading.Event()

    def _worker():
        control.wait_if_paused(timeout=2.0)
        released.set()

    t = threading.Thread(target=_worker)
    t.start()
    # Still paused: the worker should be blocked.
    assert not released.wait(timeout=0.2)
    control.resume()
    assert released.wait(timeout=2.0)
    t.join()


def test_checkpoint_honours_active_control():
    algo = _Algo()
    control = ComputeControl()

    with observe_control(control):
        assert algo.checkpoint() is True  # running
        control.request_stop()
        assert algo.checkpoint() is False  # stop requested
        assert algo.should_cancel() is True

    # Outside the context the control no longer affects the reporter.
    assert algo.should_cancel() is False
    assert algo.checkpoint() is True


def test_checkpoint_blocks_while_paused():
    algo = _Algo()
    control = ComputeControl()
    control.pause()

    returned = []

    def _worker():
        with observe_control(control):
            returned.append(algo.checkpoint())

    t = threading.Thread(target=_worker)
    t.start()
    time.sleep(0.1)
    assert returned == []  # blocked in checkpoint while paused
    control.resume()
    t.join(timeout=2.0)
    assert returned == [True]


def test_observe_control_none_is_noop():
    algo = _Algo()
    with observe_control(None):
        assert algo.checkpoint() is True


def test_progress_level_fraction():
    algo = _Algo()
    reports = _collect(algo)
    with algo.progress("Phase", total=4) as handle:
        handle.update(2)
    prog = [r for r in reports if isinstance(r, ProgressReport) and r.levels]
    mid = [r for r in prog if r.levels[0].current == 2][0]
    assert mid.levels[0].fraction == 0.5


def test_track_raises_once_a_stop_is_requested():
    algo = _Algo()
    control = ComputeControl()
    seen = []

    with observe_control(control), pytest.raises(ComputeCancelledError):
        for i in algo.track(range(5), name="Ray"):
            seen.append(i)
            if i == 1:
                control.request_stop()

    assert seen == [0, 1]
    # without a stop request the loop completes
    assert list(algo.track(range(3), name="Ray")) == [0, 1, 2]


def test_track_without_stderr_skips_the_console_bar(monkeypatch):
    """Windowed processes (pythonw, the desktop bundle) have no stderr for tqdm to write to."""
    algo = _Algo()
    algo.console_progress = True
    reports = _collect(algo)
    monkeypatch.setattr("sys.stderr", None)

    assert list(algo.track(range(3), name="Ray")) == [0, 1, 2]
    assert any(isinstance(r, ProgressReport) and r.levels for r in reports)


def test_progress_handle_advances_by_any_step():
    algo = _Algo()
    reports = _collect(algo)
    with algo.progress("Scenarios", total=5) as handle:
        handle.advance(3)
        handle.advance(2)
    currents = [r.levels[0].current for r in reports if isinstance(r, ProgressReport) and r.levels]
    assert currents == [0, 3, 5]


def test_progress_console_bar_follows_the_handle(monkeypatch):
    bars = []

    class _Bar:
        def __init__(self, iterable=None, **kwargs):
            self.n = 0
            self.kwargs = kwargs
            self.closed = False
            bars.append(self)

        def update(self, n):
            self.n += n

        def refresh(self):
            pass

        def close(self):
            self.closed = True

    import tqdm

    monkeypatch.setattr(tqdm, "tqdm", _Bar)
    algo = _Algo()
    algo.console_progress = True

    with algo.progress("Scenarios", total=4, console=True, unit="scen") as handle:
        handle.advance(3)
        handle.update(4)
    assert len(bars) == 1
    assert bars[0].kwargs["total"] == 4
    assert bars[0].kwargs["unit"] == "scen"
    assert bars[0].n == 4
    assert bars[0].closed

    # a level without `console` shows no bar
    with algo.progress("Quiet", total=2) as handle:
        handle.advance()
    assert len(bars) == 1


def test_module_checkpoint_follows_active_control():
    assert checkpoint() is True
    control = ComputeControl()
    with observe_control(control):
        assert checkpoint() is True
        control.request_stop()
        assert checkpoint() is False
    assert checkpoint() is True


def test_nested_puts_the_outer_levels_in_front_of_inner_reports():
    outer, inner = _Algo(), _Algo()
    seen = []
    with observe_reports(seen.append):
        with outer.progress("Scenario", 2) as handle:
            for _ in range(2):
                with outer.nested():
                    for _ in inner.track(range(3), "Beam"):
                        inner.report_status("ray done", ray=1)
                handle.advance()
    progress = [
        tuple((lvl.name, lvl.current, lvl.total) for lvl in r.levels)
        for r in seen
        if isinstance(r, ProgressReport)
    ]
    assert (("Scenario", 0, 2), ("Beam", 2, 3)) in progress
    assert (("Scenario", 1, 2), ("Beam", 3, 3)) in progress
    # The outer reporter's own reports are not prefixed again.
    assert (("Scenario", 2, 2),) in progress
    assert all(levels[0][0] == "Scenario" for levels in progress if levels)
    assert not any(len(levels) > 2 for levels in progress)
    # Status reports pass unchanged and reach the observer once each.
    assert sum(isinstance(r, StatusReport) for r in seen) == 6

    # Outside the block inner reports are not prefixed.
    seen.clear()
    with observe_reports(seen.append):
        list(inner.track(range(1), "Beam"))
    assert all(lvl.name == "Beam" for r in seen for lvl in r.levels)
