"""Photon mass attenuation coefficients used by the fluence spectrum models."""

from typing import Any

import numpy as np

# NIST XCOM water, total attenuation with coherent scattering: energy [MeV], mu/rho [cm^2/g]
_WATER_ENERGY = np.array(
    [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
)
_WATER_MU = np.array(
    [
        0.1707,
        0.1505,
        0.137,
        0.1186,
        0.1061,
        0.09687,
        0.08956,
        0.07865,
        0.07072,
        0.06323,
        0.05754,
        0.04942,
        0.03969,
        0.03403,
        0.03031,
        0.0277,
        0.02429,
        0.02219,
        0.01941,
        0.01813,
        0.0171,
    ]
)

# Ali and Rogers (2012), table 3: numerator and denominator coefficients, lowest order first
_ALUMINIUM_A = np.array([6.107e-2, 1.694e-2, -2.390e-3, 3.116e-4, 5.286e-4, 2.507e-5])
_ALUMINIUM_B = np.array([1, 7.769e-1, 2.434e-1, 3.838e-2, 3.042e-3, 9.686e-5])
_TUNGSTEN_A = np.array([6.575, -3.623e1, -1.578])
_TUNGSTEN_B = np.array([1, 9.667, 7.132e-1, -3.778e-4])


def mass_attenuation(material: str, energy: Any) -> np.ndarray:
    """
    Photon mass attenuation coefficient.

    Parameters
    ----------
    material : str
        ``"water"`` (NIST XCOM, 0.1 to 30 MeV, interpolated log-log, extrapolated outside),
        ``"aluminium"`` (1.56 keV to 30 MeV) or ``"tungsten"`` (69.5 keV to 30 MeV), the
        latter two with the parameterizations of Ali and Rogers (2012, table 3).
    energy : array_like
        Photon energies [MeV].

    Returns
    -------
    numpy.ndarray
        Mass attenuation coefficients [cm^2/g], in the shape of ``energy``.

    References
    ----------
    Ali, Rogers, Phys. Med. Biol. 57, 31 (2012).
    """
    energy = np.asarray(energy, dtype=np.float64)
    if material == "water":
        x = np.log(energy)
        xp, fp = np.log(_WATER_ENERGY), np.log(_WATER_MU)
        i = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
        return np.exp(fp[i] + (x - xp[i]) / (xp[i + 1] - xp[i]) * (fp[i + 1] - fp[i]))
    if material == "aluminium":
        x = np.log(energy)
        return np.polyval(_ALUMINIUM_A[::-1], x) / np.polyval(_ALUMINIUM_B[::-1], x)
    if material == "tungsten":
        return np.exp(
            np.polyval(_TUNGSTEN_A[::-1], energy) / np.polyval(_TUNGSTEN_B[::-1], energy)
        )
    raise ValueError(
        f"No mass attenuation coefficients for {material!r}, "
        "use 'aluminium', 'tungsten' or 'water'."
    )
