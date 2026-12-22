"""DVH sets, quality indicators, unit comparison and gamma analysis (protocol v1).

Mirrors ``gui/widgets/_analysis_widget.py``: DVHs per structure (``DVH.compute``), the QI
table (``QICollection.from_masks`` with the Qt parameter fallbacks), the shared-axis
decision for a compared quantity (``pyRadPlan.analysis._units.compare_units``) and the
gamma tab (``gui/widgets/analysis/_gamma.py``), whose table and histogram helpers live
here for both frontends. All arrays come from the session's
:class:`~pyRadPlan.app._views.ViewCache`, so they are the CT-grid volumes the viewer shows.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ._views import _finite_range, component_info, grid_info, result_entry, unit_info

#: Width of the gamma histogram bins.
GAMMA_HIST_BIN_WIDTH = 0.05
#: The gamma histogram reaches at least this far (the gamma colormap's range).
GAMMA_HIST_MIN_TOP = 2.0
#: Name of the region of all evaluated voxels in the gamma table.
GAMMA_ALL_REGION = "All evaluated voxels"


def _require_entry(session: Any, key: str) -> None:
    session.views._require_ct()
    if result_entry(session.workspace.result_entries(), key) is None:
        raise KeyError(f"No volume quantity {key!r} in the results")


def dvh_sets(
    session: Any,
    keys: Sequence[str],
    names: Optional[Sequence[Any]] = None,
    num_points: int = 500,
    range_mode: str = "shared",
) -> dict[str, Any]:
    """One DVH set per component key; structures without voxels are omitted."""
    if isinstance(keys, str) or not keys:
        raise TypeError("keys must be a non-empty list of component keys")
    result = session.workspace.result_entries()
    for key in keys:
        _require_entry(session, key)
    indices = session.views.structure_indices(names)
    vois = [session.workspace.cst.vois[i] for i in indices]
    sets = []
    for key in keys:
        info = component_info(result, key)
        curves = session.views.dvh_curves(key, indices, num_points, range_mode)
        sets.append(
            {
                "key": key,
                "label": info["meta_label"],
                "name": info["label"],
                "unit": info["unit"],
                "unit_info": unit_info(info["unit"]),
                "curves": [
                    {"name": voi.name, "index": i, "color": list(voi.color), **curve}
                    for i, voi, curve in zip(indices, vois, curves)
                    if curve["stats"]["mean"] is not None
                ],
            }
        )
    return {"sets": sets}


def _band_curve(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _band_pairs(band: Any, levels: Optional[Sequence[float]]) -> list:
    if levels is None:
        return band.confidence_bands()
    return [(lv, *band.confidence_band(lv)) for lv in sorted(set(levels), reverse=True)]


def dvh_bands(
    session: Any, keys: Optional[Sequence[str]] = None, levels: Optional[Sequence[float]] = None
) -> dict[str, Any]:
    """Return the DVH bands of the uncertainty samplings of the current results.

    One set per component key that has bands (all of them without *keys*), as
    :meth:`~pyRadPlan.app.Session.dvh_band_collections` keeps them. Per structure the dose
    axis, the nominal and mean DVH and the confidence bands between symmetric percentiles,
    widest first; a band whose percentiles the samples do not cover is omitted.
    """
    collections = session.dvh_band_collections()
    if keys is None:
        keys = list(collections)
    elif isinstance(keys, str):
        raise TypeError("keys must be a list of component keys")
    colors = {}
    if session.workspace.cst is not None:
        colors = {voi.name: list(voi.color) for voi in session.workspace.cst.vois}
    entries = session.workspace.result_entries()
    sets = []
    for key in keys:
        if key not in collections:
            raise KeyError(f"No DVH bands for {key!r}; run workflow.probabilistic_analysis first")
        structures = []
        for name in collections[key].names:
            band = collections[key][name]
            confidence = [
                {"level": float(level), "lower": _band_curve(lower), "upper": _band_curve(upper)}
                for level, lower, upper in _band_pairs(band, levels)
                if not (np.all(np.isnan(lower)) or np.all(np.isnan(upper)))
            ]
            structures.append(
                {
                    "name": name,
                    "color": colors.get(name),
                    "dose": _band_curve(band.bins),
                    "nominal": _band_curve(band.nominal),
                    "mean": _band_curve(band.mean),
                    "bands": confidence,
                }
            )
        info = component_info(entries, key)
        sets.append(
            {
                "key": key,
                "label": info["meta_label"],
                "name": info["label"],
                "unit": info["unit"],
                "unit_info": unit_info(info["unit"]),
                "structures": structures,
            }
        )
    return {"sets": sets}


def _valid_list(values: Any, check) -> Optional[list[float]]:
    """Return the numbers of *values* if all are finite and pass *check*, else ``None``."""
    if values is None or isinstance(values, (str, bytes)):
        return None
    try:
        numbers = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not numbers or not all(np.isfinite(v) and check(v) for v in numbers):
        return None
    return numbers


def _value_unit(qi: Any) -> str:
    from pyRadPlan.analysis import format_unit_symbol  # noqa: PLC0415

    if str(qi.unit) == "percent":
        return "%"
    if qi.unit.dimensionless:
        return ""
    return format_unit_symbol(qi.unit)


def quality_indicators(
    session: Any,
    quantity: str,
    names: Optional[Sequence[Any]] = None,
    ref_vols: Optional[Sequence[float]] = None,
    ref_doses: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Compute the Qt QI table of *quantity* for the structures (all without *names*).

    Invalid or empty ``ref_vols`` (finite, 0..100 %) and ``ref_doses`` (finite, >= 0)
    fall back to :data:`~pyRadPlan.analysis.DEFAULT_REF_VOLS` and
    :meth:`~pyRadPlan.analysis.QICollection.default_ref_doses` over the whole quantity,
    as ``_analysis_widget.py:_qi_params`` / ``_update_qi_table`` do. The values used are
    returned.
    """
    from pyRadPlan.analysis import (  # noqa: PLC0415
        DEFAULT_REF_VOLS,
        QICollection,
        format_metric_label,
    )
    from pyRadPlan.analysis._units import safe_unit  # noqa: PLC0415

    _require_entry(session, quantity)
    info = component_info(session.workspace.result_entries(), quantity)
    indices = session.views.structure_indices(names)
    vois = [session.workspace.cst.vois[i] for i in indices]
    values = session.views.volume_array(quantity)
    used_vols = _valid_list(ref_vols, lambda v: 0.0 <= v <= 100.0) or list(DEFAULT_REF_VOLS)
    used_doses = _valid_list(ref_doses, lambda v: v >= 0.0)
    if used_doses is None:
        used_doses = QICollection.default_ref_doses(values)
    keys = [str(i) for i in indices]
    masks = {key: session.views.mask_array(i) for key, i in zip(keys, indices)}
    qis = QICollection.from_masks(
        masks,
        values,
        ref_vols=used_vols,
        ref_doses=used_doses,
        dose_unit=safe_unit(info["unit"]),
    )
    metric_ids = qis.metric_ids(keys)
    metrics = []
    for metric in metric_ids:
        qi = next(s.metrics[metric] for s in qis if metric in s.metrics)
        entry = {
            "id": metric,
            "label": format_metric_label(metric, qi),
            "kind": qi.qi_type,
            "unit": _value_unit(qi),
        }
        if qi.qi_type == "dx":
            entry["parameter"] = float(qi.ref_vol)
        elif qi.qi_type == "vx":
            entry["parameter"] = float(qi.ref_dose)
        metrics.append(entry)
    rows = []
    for key, i, voi in zip(keys, indices, vois):
        structure = qis[key]
        row_values = {}
        for metric in metric_ids:
            qi = structure.metrics.get(metric)
            row_values[metric] = (
                None if qi is None or not np.isfinite(qi.value) else float(qi.value)
            )
        rows.append({"name": voi.name, "index": i, "color": list(voi.color), "values": row_values})
    return {
        "quantity": quantity,
        "label": info["meta_label"],
        "name": info["label"],
        "unit": info["unit"],
        "unit_symbol": unit_info(info["unit"])["symbol"],
        "ref_vols": used_vols,
        "ref_doses": [float(v) for v in used_doses],
        "metrics": metrics,
        "rows": rows,
    }


def compare_quantity_units(session: Any, a: str, b: str) -> dict[str, Any]:
    """Whether *b* can share *a*'s DVH axis, and the factor taking *b* into *a*'s unit."""
    from pyRadPlan.analysis._units import compare_units  # noqa: PLC0415

    result = session.workspace.result_entries()
    for key in (a, b):
        _require_entry(session, key)
    shareable, scale = compare_units(
        component_info(result, a)["unit"], component_info(result, b)["unit"]
    )
    return {"shareable": bool(shareable), "scale": float(scale) if shareable else None}


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if np.isfinite(value) else None


def gamma_region_stats(result: Any, mask: Optional[Any] = None) -> dict[str, Any]:
    """Pass rate, mean and maximum gamma and voxel count of a region of a gamma result.

    Values above ``result.max_gamma`` are only upper bounds, so mean and maximum are
    taken over the values capped there and ``capped`` says that one was. Without
    evaluated voxels in the region, the numbers are ``None``.
    """
    values = result.values(mask)
    if values.size == 0:
        return {"pass_rate": None, "mean": None, "max": None, "capped": False, "voxels": 0}
    clipped = np.minimum(values, result.max_gamma)
    return {
        "pass_rate": _finite_or_none(result.pass_rate(mask)),
        "mean": float(clipped.mean()),
        "max": float(clipped.max()),
        "capped": bool(values.max() > result.max_gamma),
        "voxels": int(values.size),
    }


def gamma_histogram_edges(result: Any) -> np.ndarray:
    """Bin edges of the gamma histogram, from 0 to at least ``GAMMA_HIST_MIN_TOP``."""
    top = max(float(result.max_gamma), GAMMA_HIST_MIN_TOP)
    return np.arange(0.0, top + GAMMA_HIST_BIN_WIDTH / 2, GAMMA_HIST_BIN_WIDTH)


def gamma_histogram(result: Any, mask: Optional[Any] = None) -> np.ndarray:
    """Percentage of the region's evaluated voxels per bin of :func:`gamma_histogram_edges`.

    Values beyond the last edge are counted in the last bin.
    """
    edges = gamma_histogram_edges(result)
    values = result.values(mask)
    if values.size == 0:
        return np.zeros(edges.size - 1)
    counts, _ = np.histogram(np.clip(values, 0.0, edges[-1] - 1e-9), bins=edges)
    return 100.0 * counts / values.size


def gamma_analysis(  # noqa: PLR0913
    session: Any,
    reference: str,
    evaluated: str,
    dta: Optional[float] = None,
    dose_diff: Optional[float] = None,
    threshold: Optional[float] = None,
    local: bool = False,
    normalization_dose: Optional[float] = None,
    interp_fraction: Optional[int] = None,
    names: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Gamma index of *evaluated* against *reference* on the CT grid, as the Qt gamma tab.

    Returns the gamma map (NaN where not evaluated), the criteria used, and for all
    evaluated voxels and each structure (all without *names*) the statistics of
    :func:`gamma_region_stats` with the histogram of :func:`gamma_histogram`.
    Invalid criteria raise ``ValueError`` from :func:`~pyRadPlan.analysis.gamma_index`.
    """
    from pyRadPlan.analysis._gamma import (  # noqa: PLC0415
        DEFAULT_DOSE_DIFF,
        DEFAULT_DTA,
        DEFAULT_INTERP_FRACTION,
        DEFAULT_THRESHOLD,
        gamma_index,
    )

    for key in (reference, evaluated):
        _require_entry(session, key)
    results = session.workspace.result_entries()
    ref_info = component_info(results, reference)
    ev_info = component_info(results, evaluated)
    grid = grid_info(session.views._require_ct())
    spacing_x, spacing_y, spacing_z = grid["spacing"]
    gamma = gamma_index(
        session.views.volume_array(reference),
        session.views.volume_array(evaluated),
        (spacing_z, spacing_y, spacing_x),
        dta=DEFAULT_DTA if dta is None else float(dta),
        dose_diff=DEFAULT_DOSE_DIFF if dose_diff is None else float(dose_diff),
        threshold=DEFAULT_THRESHOLD if threshold is None else float(threshold),
        local=bool(local),
        normalization_dose=None if normalization_dose is None else float(normalization_dose),
        interp_fraction=DEFAULT_INTERP_FRACTION if interp_fraction is None else interp_fraction,
    )
    gamma_map = np.asarray(gamma.gamma, dtype=np.float32)

    regions = [
        {
            "index": None,
            "name": GAMMA_ALL_REGION,
            "color": None,
            **gamma_region_stats(gamma),
            "histogram": gamma_histogram(gamma).tolist(),
        }
    ]
    vois = session.workspace.cst.vois if session.workspace.cst is not None else []
    for i in session.views.structure_indices(names) if vois else []:
        mask = session.views.mask_array(i)
        regions.append(
            {
                "index": i,
                "name": vois[i].name,
                "color": list(vois[i].color),
                **gamma_region_stats(gamma, mask),
                "histogram": gamma_histogram(gamma, mask).tolist(),
            }
        )

    warnings = []
    if ref_info["unit"] != ev_info["unit"]:
        units = sorted({ref_info["unit"] or "no unit", ev_info["unit"] or "no unit"})
        warnings.append(f"Comparing different units ({' vs. '.join(units)}).")
    return {
        "reference": reference,
        "evaluated": evaluated,
        "unit": ref_info["unit"],
        "criteria": {
            "dta": float(gamma.dta),
            "dose_diff": float(gamma.dose_diff),
            "threshold": float(gamma.threshold),
            "local": bool(gamma.local),
            "max_gamma": float(gamma.max_gamma),
            "interp_fraction": float(gamma.interp_fraction),
            "normalization_dose": _finite_or_none(gamma.normalization_dose),
            "custom_normalization": normalization_dose is not None,
        },
        "criteria_label": gamma.criteria_label(),
        "gamma": {
            "name": "gamma",
            "unit": "",
            "data": gamma_map,
            "grid": grid,
            "range": _finite_range(gamma_map),
        },
        "histogram_edges": gamma_histogram_edges(gamma).tolist(),
        "regions": regions,
        "warnings": warnings,
    }
