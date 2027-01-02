"""Beam-limiting device (BLD) axes in beam's-eye-view coordinates.

BLD settings (jaw and MLC leaf positions) are given in the BEV frame of the
rays, which equals the IEC 61217 beam limiting device frame (see
:class:`~pyRadPlan.machines.BeamLimitingDevice`). The beam travels along BEV
+y, so the crossplane device axis 'x' is BEV x and the inplane axis 'y' is
BEV z.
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
