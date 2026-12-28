"""Construction of fluence spectra from objects and (matRad) dictionaries."""

import os
from typing import Annotated, Any, Optional, Union

from pydantic import Discriminator, Tag

from pyRadPlan.core.datamodel import decode_input

from ._ali_rogers import PhotonSpectrumAliRogers
from ._base import FluenceSpectrum
from ._fippel import PhotonSpectrumFippel
from ._histogram import FluenceSpectrumHistogram

_SPECTRA = {
    "histogram": FluenceSpectrumHistogram,
    "fippel": PhotonSpectrumFippel,
    "aliRogers": PhotonSpectrumAliRogers,
}


def _spectrum_type(value: Any) -> Optional[str]:
    if isinstance(value, FluenceSpectrum):
        return value.type
    if isinstance(value, dict):
        return str(value.get("type", "histogram"))
    return None


FluenceSpectrumUnion = Annotated[
    Union[
        Annotated[FluenceSpectrumHistogram, Tag("histogram")],
        Annotated[PhotonSpectrumFippel, Tag("fippel")],
        Annotated[PhotonSpectrumAliRogers, Tag("aliRogers")],
    ],
    Discriminator(_spectrum_type),
]


def validate_fluence_spectrum(data: Any) -> FluenceSpectrum:
    """
    Create a fluence spectrum, like ``matRad_FluenceSpectrum.create``.

    Parameters
    ----------
    data : FluenceSpectrum or dict
        A spectrum object (returned as is), or a dictionary of the fields of a spectrum class
        selected by ``type`` (``"histogram"``, ``"fippel"`` or ``"aliRogers"``). Without
        ``type`` it is read as histogram. Camel case (matRad) and snake case keys are
        accepted.

    Returns
    -------
    FluenceSpectrum

    Raises
    ------
    ValueError
        For invalid input, including EGSnrc spectrum files, which are not supported yet.
    """
    if isinstance(data, FluenceSpectrum):
        return data
    if isinstance(data, (str, os.PathLike)):
        raise ValueError("Reading EGSnrc spectrum files is not supported yet.")
    if not isinstance(data, dict):
        raise ValueError("A fluence spectrum must be given as spectrum object or dictionary.")
    data = decode_input(data)
    spectrum_type = _spectrum_type(data)
    if spectrum_type not in _SPECTRA:
        raise ValueError(
            f"Unknown fluence spectrum type '{spectrum_type}'. Available: {', '.join(_SPECTRA)}."
        )
    return _SPECTRA[spectrum_type].model_validate(data)
