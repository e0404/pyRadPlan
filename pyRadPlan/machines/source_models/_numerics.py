"""Numerics of the source models, reproducing those of matRad."""

from typing import Any

import numpy as np
from scipy.special import i0e

_MAX_KERNEL_ENTRIES = 1e6  # quadrature nodes evaluated at once
_WINDOW_SIGMAS = 9  # the Gaussian is below 3e-18 of its maximum beyond
_MIN_RELATIVE_SIGMA = 1e-9  # of the last knot; double precision does not resolve less


def colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop`` for a positive step."""
    tolerance = 2 * np.finfo(np.float64).eps * max(abs(start), abs(stop))
    num = int(round((stop - start) / step))
    if start + num * step > stop + tolerance:
        num -= 1
    values = start + np.arange(num + 1) * step
    if values.size and abs(values[-1] - stop) <= tolerance:
        values[-1] = stop
    return values


def radial_gaussian_blur(
    knots: Any, values: Any, radius: Any, sigma: float, steps_per_sigma: int = 10
) -> np.ndarray:
    """
    Convolve a radially symmetric function with a round 2D Gaussian.

    The function is linear between the knots and zero beyond the last one. The convolution in
    polar coordinates,
    ``phi(r) = int f(s) s / sigma^2 exp(-(r - s)^2 / (2 sigma^2)) I0e(r s / sigma^2) ds``
    with the scaled Bessel function ``I0e(x) = I0(x) exp(-x)``, is integrated with the
    trapezoidal rule on the knots refined to ``sigma / steps_per_sigma``. Only the
    nodes within 9 sigma of each radius are used, which bounds the memory for a narrow Gaussian.

    Parameters
    ----------
    knots : array_like
        Increasing radii [mm] starting at 0.
    values : array_like
        Function values at the knots.
    radius : array_like
        Radii [mm] at which the convolution is evaluated.
    sigma : float
        Standard deviation [mm] of the Gaussian; 0, or less than 1e-9 of the last knot, only
        interpolates.
    steps_per_sigma : int, optional
        Quadrature nodes per sigma.

    Returns
    -------
    numpy.ndarray
        In the shape of ``radius``.
    """
    knots = np.asarray(knots, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    radius = np.asarray(radius, dtype=np.float64)
    if sigma <= _MIN_RELATIVE_SIGMA * knots[-1]:
        return np.asarray(np.interp(radius, knots, values, left=0.0, right=0.0))

    r = radius.reshape(-1)
    step = sigma / steps_per_sigma
    half = _WINDOW_SIGMAS * steps_per_sigma
    offsets = np.arange(-half, half + 1)
    phi = np.zeros(r.size)
    chunk_size = max(1, int(_MAX_KERNEL_ENTRIES // (offsets.size + knots.size)))
    for first in range(0, r.size, chunk_size):
        part = r[first : first + chunk_size, None]
        lattice = np.clip((np.round(part / step) + offsets) * step, 0.0, knots[-1])
        # Knots outside the window collapse onto its ends, where their intervals have no width.
        inner = np.clip(knots, lattice[:, :1], lattice[:, -1:])
        nodes = np.sort(np.concatenate([lattice, inner], axis=1), axis=1)
        integrand = (
            np.interp(nodes, knots, values)
            * (nodes / sigma)
            * np.exp(-(((part - nodes) / sigma) ** 2) / 2)
            * i0e((part / sigma) * (nodes / sigma))
        )
        widths = np.diff(nodes, axis=1) / sigma
        phi[first : first + chunk_size] = np.sum(
            widths * (integrand[:, 1:] + integrand[:, :-1]) / 2, axis=1
        )
    return phi.reshape(radius.shape)
