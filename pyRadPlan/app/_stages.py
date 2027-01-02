"""Pure workflow rules: stage staleness, action availability, status text and load merging.

These are the rules of the Qt :class:`~pyRadPlan.gui.widgets.workflow.WorkflowWidget`,
lifted out of the widget so every frontend applies the same ones. Nothing here holds
state or imports Qt; :class:`StageTracker` is the only stateful piece and it is a plain
value object.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import Any, Iterable, Literal, Mapping, Optional

import numpy as np

from ._results import loaded_results
from ._workspace import DEFAULT_RESULT_NAME, unique_result_name

StageStatus = Literal["missing", "done", "stale"]

#: Stage names of :func:`stage_status`, in workflow order.
STAGES: tuple[str, ...] = ("data", "plan", "stf", "dij", "optimization")

#: Action names of :func:`available_actions`.
ACTIONS: tuple[str, ...] = ("generate_stf", "calc_dose_influence", "optimize", "recalc")


def tissue_signature(cst: Any) -> Optional[tuple]:
    """Per-structure tissue properties, as far as they influence the dose influence.

    Keyed by the structure's position rather than its name, so renaming a structure leaves
    the signature unchanged. ``None`` without a structure set; a structure without
    serializable tissue properties contributes ``None``.
    """
    vois = getattr(cst, "vois", None)
    if vois is None:
        return None
    return tuple(_tissue_json(voi) for voi in vois)


def mask_identity(cst: Any) -> Optional[tuple]:
    """Return the mask objects of the structures by position; ``None`` without a structure set.

    The dose engines compute on the union of the structures' voxels, so a replaced mask
    outdates the dose influence even if the tissues are unchanged. Display-only edits
    (color, visibility, name) keep the mask objects.
    """
    vois = getattr(cst, "vois", None)
    if vois is None:
        return None
    return tuple(getattr(voi, "mask", None) for voi in vois)


def _same_objects(a: Optional[tuple], b: Optional[tuple]) -> bool:
    return (
        a is not None and b is not None and len(a) == len(b) and all(x is y for x, y in zip(a, b))
    )


def _tissue_json(voi: Any) -> Optional[str]:
    dump = getattr(getattr(voi, "tissue_properties", None), "model_dump_json", None)
    if not callable(dump):
        return None
    try:
        return dump()
    except Exception:  # noqa: BLE001 - an unserializable tissue cannot be compared
        return None


@dataclass(frozen=True)
class StageTracker:
    """Staleness flags of the computed products, updated by :meth:`update`.

    A product is *stale* once an upstream object it was computed from changes. The rules
    are those of the Qt workflow widget, with ``stf`` tracked as a stage of its own
    and the CT counted as an upstream object (see :meth:`update`).
    """

    stf_stale: bool = False
    dij_stale: bool = False
    result_stale: bool = False
    tissue_signature: Optional[tuple] = None
    mask_identity: Optional[tuple] = dataclass_field(default=None, compare=False)

    def update(
        self, changed_keys: Iterable[str], present: Iterable[str], cst: Any
    ) -> StageTracker:
        """Return the flags after a workspace change.

        Parameters
        ----------
        changed_keys
            Keys written in this change. A product written in the same change as its
            upstream (e.g. a ``.mat`` carrying both ``pln`` and ``dij``) is fresh; only an
            upstream-only change marks it stale. ``"result"`` stands for a replaced active
            result: the caller leaves it out when only other results changed (a snapshot,
            an imported dose), which do not make an outdated active result current.
        present
            Keys holding a value after the change.
        cst
            The structure set after the change. Only a change of the structures' tissue
            properties or masks outdates the dose influence; objectives, colors, names and
            visibility only outdate the result.

        Notes
        -----
        Deviation from the Qt widget: a CT written without the products also outdates
        them. The widget never sees this in practice (a new CT clears the products), but
        a CT replaced on the same grid would otherwise leave a dose influence of the old
        HU values marked current.
        """
        keys = set(changed_keys)
        have = set(present)
        signature = tissue_signature(cst)
        masks = mask_identity(cst)
        tissue_changed = self.tissue_signature is not None and signature != self.tissue_signature
        masks_changed = self.mask_identity is not None and not _same_objects(
            self.mask_identity, masks
        )

        stf_stale = self.stf_stale
        if "stf" not in have or "stf" in keys:
            stf_stale = False
        elif keys & {"ct", "pln"}:
            stf_stale = True

        dij_stale = self.dij_stale
        if "dij" not in have or "dij" in keys:
            dij_stale = False
        elif keys & {"ct", "pln", "stf"} or ("cst" in keys and (tissue_changed or masks_changed)):
            dij_stale = True

        result_stale = self.result_stale
        if "result" not in have or "result" in keys:
            result_stale = False
        elif keys & {"ct", "pln", "cst", "stf", "dij"}:
            result_stale = True

        return replace(
            self,
            stf_stale=stf_stale,
            dij_stale=dij_stale,
            result_stale=result_stale,
            tissue_signature=signature,
            mask_identity=masks,
        )


def _status(done: bool, stale: bool = False) -> StageStatus:
    if not done:
        return "missing"
    return "stale" if stale else "done"


def stage_status(present: Iterable[str], tracker: StageTracker) -> dict[str, StageStatus]:
    """Status of every stage in :data:`STAGES`."""
    have = set(present)
    return {
        "data": _status({"ct", "cst"} <= have),
        "plan": _status("pln" in have),
        "stf": _status("stf" in have, tracker.stf_stale),
        "dij": _status("dij" in have, tracker.dij_stale),
        "optimization": _status("result" in have, tracker.result_stale),
    }


def available_actions(present: Iterable[str]) -> dict[str, bool]:
    """Which workflow actions can run, as the Qt widget enables its buttons.

    The dose influence calculation generates the steering information itself, so it only
    needs the patient and a plan, like ``generate_stf``.
    Stale inputs do not disable an action, they only change the status text.
    """
    have = set(present)
    has_patient_and_plan = {"ct", "cst", "pln"} <= have
    has_stf_dij = {"stf", "dij"} <= have
    return {
        "generate_stf": has_patient_and_plan,
        "calc_dose_influence": has_patient_and_plan,
        "optimize": has_stf_dij,
        "recalc": has_stf_dij and "result" in have,
    }


def sequencing_settings(pln: Any) -> tuple[bool, Optional[str], dict[str, Any]]:
    """Whether a plan asks for sequencing, its sequencer and that sequencer's settings.

    The settings are the ``prop_seq`` entries of the sequencer's configuration, as stored.
    """
    prop_seq = getattr(pln, "prop_seq", None)
    if not isinstance(prop_seq, Mapping):
        return False, None, {}
    run = bool(prop_seq.get("run_sequencing"))
    name = prop_seq.get("sequencer")
    if not isinstance(name, str):
        return run, None, {}
    from pyRadPlan.sequencing.sequencer import get_available_sequencers  # noqa: PLC0415

    cls = get_available_sequencers(pln.radiation_mode).get(name)
    fields = cls.config_model().model_fields if cls is not None else ()
    return run, name, {key: prop_seq[key] for key in fields if key in prop_seq}


def only_sequencing_changed(previous: Any, current: Any) -> bool:
    """Whether two plans differ in their sequencing settings (``prop_seq``) at most.

    Sequencing runs on the optimized result, so its settings outdate neither the dose
    influence nor the result. Base data a plan carries itself is compared by identity.
    """
    from ._forms import comparison_key  # noqa: PLC0415

    if previous is None or current is None or type(previous) is not type(current):
        return False
    if previous is current:
        # Edited in place, so the previous state is gone: assume more has changed.
        return False
    fields = getattr(type(current), "model_fields", None)
    if fields is None:
        return False
    for name in fields:
        if name == "prop_seq":
            continue
        old, new = getattr(previous, name, None), getattr(current, name, None)
        if old is new:
            continue
        if name == "machine" and not (isinstance(old, str) and isinstance(new, str)):
            return False
        try:
            if comparison_key(old) != comparison_key(new):
                return False
        except Exception:  # noqa: BLE001 - values that cannot be compared count as changed
            return False
    return True


def sequencing_blocker(present: Iterable[str], tracker: StageTracker, pln: Any) -> Optional[str]:
    """Why sequencing cannot run on the active result, addressed to the user (else ``None``).

    Sequencing needs the dose influence matrix to recompute the delivered dose, and a
    result that is current: an outdated one no longer belongs to the plan and its beams.
    """
    have = set(present)
    if getattr(pln, "radiation_mode", None) != "photons":
        return "Sequencing is only available for photon plans."
    if not {"stf", "dij"} <= have:
        return (
            "Sequencing needs steering information and a dose influence matrix to "
            "recompute the delivered dose — calculate or load a dose influence first."
        )
    if "result" not in have:
        return "No result available to sequence."
    if tracker.result_stale:
        return (
            "Result is outdated relative to the current plan (e.g. after switching "
            "radiation mode) — recalculate dose influence and re-optimize before "
            "sequencing."
        )
    if not sequencing_settings(pln)[0]:
        return "Enable 'Run sequencing' in the Plan panel first."
    return None


def status_text(present: Iterable[str], tracker: StageTracker) -> str:
    """One-line workflow status, as the Qt widget shows it."""
    have = set(present)
    if not {"ct", "cst"} <= have:
        return "No data loaded"
    if "pln" not in have:
        return "CT and structures loaded – configure a plan to continue"
    if not {"stf", "dij"} <= have:
        return "Ready for dose influence calculation"
    if tracker.dij_stale:
        return "Dose influence outdated — recalculate"
    if "result" not in have:
        return "Ready for optimization"
    if tracker.result_stale:
        return "Result outdated — re-optimize"
    return "Optimization result available"


#: Key of the loaded data holding the user-facing notes of a load (warnings of the importer);
#: the session reports them next to those of :func:`merge_loaded_data`.
LOAD_NOTES_KEY = "load_notes"

#: Key of the loaded data holding ``(name, result)``: a result that is added to the results of
#: the workspace under *name* (suffixed if taken) and becomes the active one, instead of
#: replacing the active result as the key ``"result"`` does. Imports onto the current
#: patient use it for the weights of an imported plan.
ADDED_RESULT_KEY = "added_result"

#: Key of the loaded data holding the :class:`~pyRadPlan.plan.PlanDoseGrid` that the plan of the
#: workspace (the loaded one, else the existing or default plan) takes as its dose grid; see
#: :meth:`~pyRadPlan.app.Session.merge_loaded`.
ADOPT_DOSE_GRID_KEY = "adopt_dose_grid"


def merge_loaded_data(
    data: Mapping[str, Any],
    has_ct: bool,
    keys: Iterable[str],
    results: Optional[Mapping[str, Any]] = None,
    active_result: str = DEFAULT_RESULT_NAME,
    ct: Any = None,
) -> tuple[dict[str, Any], list[str]]:
    """Decide which loaded objects go into the workspace.

    A supplied CT starts a new patient: every key absent from the import is cleared and
    the results are replaced by those of the file, so observers never see a new CT with
    the previous patient's structures or products. Imports without a CT update the current
    patient: a loaded plan result replaces the active result, any other loaded result
    (e.g. a bare dose) is added under a free name, and the existing results are kept; a
    result under :data:`ADDED_RESULT_KEY` is added under a free name and made the active
    one. A structure set needs a CT, in the file or already loaded; otherwise it is skipped
    with a warning. Loaded steering information (``stf``) without a dose influence matrix
    removes the one of the workspace, which belongs to the previous steering information
    (its columns are the bixels of the previous beams). See
    :func:`~pyRadPlan.app._results.loaded_results` for the results a file brings.

    Parameters
    ----------
    data
        What the importer returned (see :func:`pyRadPlan.io.load_data`).
    has_ct
        Whether the workspace already holds a CT.
    keys
        The workspace keys.
    results
        The results of the workspace by name (:attr:`Workspace.results`).
    active_result
        Name of the active result of the workspace.
    ct
        The CT of the workspace, which the results of a bare dose belong to unless the load
        brings a CT.

    Returns
    -------
    payload, warnings
        Keyword arguments for :meth:`Workspace.set_many` and user-facing warnings. The
        results are passed as ``results`` and ``active_result``, never as ``result``.
    """
    keys = tuple(k for k in keys if k != "result")
    warnings: list[str] = []
    payload = {k: data[k] for k in keys if data.get(k) is not None}
    if "cst" in payload and "ct" not in payload and not has_ct:
        warnings.append("Load a CT before loading a structure set; the structures were skipped.")
        payload.pop("cst")
    if "stf" in payload and "dij" not in payload and "dij" in keys:
        payload["dij"] = None
    loaded, loaded_active = loaded_results(data, data["ct"] if data.get("ct") is not None else ct)
    added = data.get(ADDED_RESULT_KEY)
    if "ct" in payload:
        payload = {**dict.fromkeys(keys), **payload}
        if added is not None:
            loaded_active = unique_result_name(added[0], loaded)
            loaded[loaded_active] = added[1]
        payload.update(results=loaded, active_result=loaded_active)
    elif loaded or added is not None:
        merged = dict(results or {})
        active = active_result
        if added is not None:
            active = unique_result_name(added[0], {*merged, active_result, DEFAULT_RESULT_NAME})
            merged[active] = added[1]
        for name, result in loaded.items():
            if name == DEFAULT_RESULT_NAME:
                merged[active_result] = result
            else:
                merged[unique_result_name(name, {*merged, active_result})] = result
        payload.update(results=merged, active_result=active)
    return payload, warnings


def recalculation_angles_match(pln: Any, stf: Any) -> bool:
    """Whether forward dose can reuse the stored beams for the plan's angles.

    Plans imported without angles use the existing steering information. A single couch
    angle applies to every beam; angles are compared modulo 360.
    """
    if pln is None or stf is None or not stf.beams:
        return False
    props = pln.prop_stf or {}
    for field, attribute in (("gantry_angles", "gantry_angle"), ("couch_angles", "couch_angle")):
        value = props.get(field)
        if value is None:
            if field == "couch_angles" and props.get("gantry_angles") is not None:
                value = [0.0]
            else:
                continue
        try:
            angles = np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            return False
        if field == "couch_angles":
            if angles.size == 0:
                angles = np.zeros(len(stf.beams))
            elif angles.size == 1:
                angles = np.repeat(angles, len(stf.beams))
        if angles.size != len(stf.beams) or not np.all(np.isfinite(angles)):
            return False
        stored = np.array([getattr(beam, attribute) for beam in stf.beams])
        difference = (angles - stored + 180.0) % 360.0 - 180.0
        if not np.allclose(difference, 0.0, atol=1e-6, rtol=0.0):
            return False
    return True


def nested_fraction(levels: Iterable[Any]) -> Optional[float]:
    """Combine nested progress levels (outer to inner) into one fraction.

    Each level contributes its progress weighted by the share of the enclosing level it
    represents, e.g. beam 1/2 with ray 50/100 gives ``0.5 + 0.5 * 0.5 = 0.75``. ``None``
    when the outermost level is indeterminate.
    """
    fraction = 0.0
    weight = 1.0
    seen = False
    for level in levels:
        if not level.total:
            break
        fraction += weight * level.fraction
        weight /= level.total
        seen = True
    return fraction if seen else None


def progress_detail(levels: Iterable[Any]) -> str:
    """``"Beam 1/3 · Ray 20/121"`` for the levels of a progress report, bytes in MB."""

    def describe(level: Any) -> str:
        counts = [level.current, level.total] if level.total else [level.current]
        if getattr(level, "unit", "") != "B":
            return f"{level.name} {'/'.join(str(count) for count in counts)}"
        return f"{level.name} {'/'.join(f'{count / 1e6:.0f}' for count in counts)} MB"

    return " · ".join(describe(level) for level in levels)
