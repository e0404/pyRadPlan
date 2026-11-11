"""Beam-limiting device (BLD) axes in beam's-eye-view coordinates.

BLD settings (jaw and MLC leaf positions) are given in IEC coordinates. In
the BEV frame the beam travels along +y, so the crossplane device axis 'x'
is BEV x and the inplane axis 'y' is BEV z.
IEC X points to the patient's right while BEV LPS x points left, so settings
along X flip sign; IEC Y maps to BEV z unchanged.
"""

import numpy as np


def bev_axis_vector(axis: str) -> np.ndarray:
    """Return the unit vector of a BLD axis in BEV coordinates.

    Parameters
    ----------
    axis : str
        BLD axis, 'x' (crossplane) or 'y' (inplane).

    Returns
    -------
    np.ndarray
        BEV unit vector: BEV x for 'x', BEV z for 'y'.
    """
    if axis == "x":
        return np.array([1.0, 0.0, 0.0])
    if axis == "y":
        return np.array([0.0, 0.0, 1.0])
    raise ValueError(f"Unknown BLD axis {axis!r}")


def iec_interval_to_bev(axis: str, lo: float, hi: float) -> tuple[float, float]:
    """Map an IEC BLD interval to the axis' BEV coordinate.

    X-oriented settings flip sign (and swap interval ends); Y-oriented
    settings are unchanged. The mapping is its own inverse, so it also maps
    BEV intervals back to IEC.

    Parameters
    ----------
    axis : str
        BLD axis, 'x' or 'y'.
    lo, hi : float
        Interval along the IEC axis in mm.

    Returns
    -------
    tuple[float, float]
        The ``(lo, hi)`` interval along the BEV direction of ``axis``.
    """
    if axis == "x":
        return (-hi, -lo)
    return (lo, hi)
