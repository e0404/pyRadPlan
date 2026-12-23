"""Numerics of the source models, reproducing those of matRad."""

from typing import Any

import numpy as np
from scipy.special import i0e

_MAX_KERNEL_ENTRIES = 4e6  # entries of one chunk of the blur kernel matrix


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
    trapezoidal rule on the knots refined to ``sigma / steps_per_sigma``.

    Parameters
    ----------
    knots : array_like
        Increasing radii [mm] starting at 0.
    values : array_like
        Function values at the knots.
    radius : array_like
        Radii [mm] at which the convolution is evaluated.
    sigma : float
        Standard deviation [mm] of the Gaussian; 0 only interpolates.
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
    if sigma <= 0:
        return np.asarray(np.interp(radius, knots, values, left=0.0, right=0.0))

    nodes = np.union1d(knots, colon(0.0, sigma / steps_per_sigma, knots[-1]))
    f = np.interp(nodes, knots, values, left=0.0, right=0.0)
    widths = np.diff(nodes)
    weights = (np.append(widths, 0) + np.insert(widths, 0, 0)) / 2 * f * nodes / sigma**2

    r = radius.reshape(-1)
    phi = np.zeros(r.size)
    chunk_size = max(1, int(_MAX_KERNEL_ENTRIES // nodes.size))
    for first in range(0, r.size, chunk_size):
        part = r[first : first + chunk_size, None]
        kernel = np.exp(-((part - nodes) ** 2) / (2 * sigma**2)) * i0e(part * nodes / sigma**2)
        phi[first : first + chunk_size] = kernel @ weights
    return phi.reshape(radius.shape)
