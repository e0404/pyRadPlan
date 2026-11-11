"""Beam apertures from the stf beam-limiting device settings.

Engine-independent geometry shared by the Monte Carlo engines that model the
treatment head (pyRadMC head pre-solve, TOPAS jaws/MLC): it turns the jaw and
MLC settings carried by field-based stf beamlets (``Beam.collect_field_blds``,
IEC coordinates at the isocenter plane) into a per-beam aperture in BEV
coordinates (axis convention in :mod:`pyRadPlan.geometry.bld`).
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ...machines.base import Jaw as JawSetting, MLC as MLCSetting  # noqa: N811
from ...geometry import iec_interval_to_bev
from ...stf import Beam

logger = logging.getLogger(__name__)

# Margin (mm at the isocenter plane) by which an open field emitted towards
# the devices exceeds the aperture bounding box, so it covers the geometric
# penumbra region.
EMISSION_MARGIN = 2.0


@dataclass
class BeamAperture:
    """Per-beam aperture settings at the isocenter plane, in BEV coordinates.

    All values are mm at the isocenter. Intervals are ``(lo, hi)`` along the
    machine axis' BEV direction: machine axis 'x' maps to BEV x, machine axis
    'y' to BEV z (mind that DICOM/IEC device coordinates have X flipped
    against BEV LPS; :func:`field_aperture_for_beam` handles that).

    Attributes
    ----------
    box : dict[str, tuple[float, float]]
        The overall open bounding box per machine axis - used for devices
        without an explicit setting and for the pre-solve emission field.
    jaws : dict[str, tuple[float, float]]
        Explicitly configured jaw openings per machine axis.
    mlc_travel_axis : str, optional
        Machine axis the configured MLC leaves travel along.
    mlc_strips : list, optional
        Per leaf pair: ``(strip_lo, strip_hi, opening)`` where the strip
        bounds run along the orthogonal axis and ``opening`` is the
        ``(lo, hi)`` interval along the travel axis, or None for a closed
        pair. Sorted ascending by strip bound.
    """

    box: dict[str, tuple[float, float]]
    jaws: dict[str, tuple[float, float]] = field(default_factory=dict)
    mlc_travel_axis: Optional[str] = None
    mlc_strips: Optional[list] = None


def field_aperture_for_beam(beam: Beam, blds: Sequence = ()) -> BeamAperture:
    """Resolve one beam's aperture from BLD settings and/or the stf rays.

    Without device settings the aperture is the conformal bounding box of the
    ray positions plus half a bixel width. Configured jaws and MLC leaf
    positions (all stated at the isocenter plane, IEC coordinates) override
    and tighten it.
    """
    half = beam.bixel_width / 2.0
    ray_pos_bev = np.array([ray.ray_pos_bev for ray in beam.rays], dtype=np.float64)
    box = {
        "x": (float(ray_pos_bev[:, 0].min()) - half, float(ray_pos_bev[:, 0].max()) + half),
        "y": (float(ray_pos_bev[:, 2].min()) - half, float(ray_pos_bev[:, 2].max()) + half),
    }
    aperture = BeamAperture(box=box)

    for bld in blds:
        axis = "x" if bld.device_orientation == "X" else "y"
        if isinstance(bld, JawSetting):
            aperture.jaws[axis] = iec_interval_to_bev(
                axis, float(min(bld.positions)), float(max(bld.positions))
            )
        elif isinstance(bld, MLCSetting):
            if aperture.mlc_strips is not None:
                logger.warning("Multiple MLC settings found for one beam; using the last one.")
            orth = "y" if axis == "x" else "x"
            edges = np.append(
                bld.leaf_position_boundaries,
                bld.leaf_position_boundaries[-1] + bld.leaf_width,
            )
            strips = []
            for i, (o_lo, o_hi) in enumerate(np.asarray(bld.leaf_positions, dtype=np.float64)):
                strip = iec_interval_to_bev(orth, float(edges[i]), float(edges[i + 1]))
                opening = None if o_hi <= o_lo else iec_interval_to_bev(axis, o_lo, o_hi)
                strips.append((strip[0], strip[1], opening))
            strips.sort(key=lambda s: s[0])
            aperture.mlc_travel_axis = axis
            aperture.mlc_strips = strips

    # Tighten the box: MLC open extent, then jaw intersections
    if aperture.mlc_strips is not None:
        open_strips = [s for s in aperture.mlc_strips if s[2] is not None]
        if open_strips:
            travel = aperture.mlc_travel_axis
            orth = "y" if travel == "x" else "x"
            box[travel] = (
                min(s[2][0] for s in open_strips),
                max(s[2][1] for s in open_strips),
            )
            box[orth] = (min(s[0] for s in open_strips), max(s[1] for s in open_strips))
    for axis, interval in aperture.jaws.items():
        lo = max(box[axis][0], interval[0])
        hi = min(box[axis][1], interval[1])
        box[axis] = (lo, hi) if lo < hi else interval

    return aperture
