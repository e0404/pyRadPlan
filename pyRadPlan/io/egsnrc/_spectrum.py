import os
import warnings
from typing import Union

import numpy as np

from pyRadPlan.machines.photons import PhotonEnergySpectrum


def _numbers(line: str, file_name: str) -> list[float]:
    """Numbers of a line separated by commas and/or whitespace; all have to be finite."""
    values = []
    for token in line.replace(",", " ").split():
        try:
            if "_" in token:
                raise ValueError(token)
            value = float(token)
        except ValueError:
            value = np.nan
        if not np.isfinite(value):
            raise ValueError(
                f"Spectrum file {file_name} contains a non-numeric or non-finite value in the "
                f'line "{line.strip()}".'
            )
        values.append(value)
    return values


def read_egsnrc_spectrum(file_name: Union[str, os.PathLike]) -> PhotonEnergySpectrum:
    """
    Read a binned photon energy spectrum in the EGSnrc spectrum file format.

    Port of matRad's ``matRad_readEgsnrcSpectrum``. The file contains a title line, a header
    line ``numBins, eMin, mode`` and one line ``upper bin edge [MeV], value`` per bin
    (separated by a comma or whitespace). With mode 0 the values are counts per bin, with mode
    1 counts per MeV. As in EGSnrc, empty lines are skipped and lines after the declared
    number of bins are ignored (with a warning). Files with fewer bins than declared, without
    a mode, with another mode (e.g. 2, line spectra), with non-numeric or non-finite values,
    non-increasing bin edges, negative values or a zero total are rejected.

    Parameters
    ----------
    file_name : str or PathLike
        Path to the EGSnrc spectrum file (e.g. ``mohan6.spectrum``).

    Returns
    -------
    PhotonEnergySpectrum
        The spectrum with the title line, the bin edges [MeV], the bin centers [MeV] and the
        relative photon fluence per bin, normalized to a sum of one.

    Raises
    ------
    FileNotFoundError
        If the file cannot be opened.
    ValueError
        If the file is not a valid spectrum file. The message names the file.

    References
    ----------
    .. [1] Rogers, Walters, Kawrakow, BEAMnrc Users Manual, NRCC Report PIRS-0509(A)
    """
    name = os.fspath(file_name)
    try:
        with open(name, encoding="utf-8", errors="replace") as file:
            lines = file.read().splitlines()
    except OSError as err:
        raise FileNotFoundError(f"Could not open spectrum file {name}.") from err
    if not lines:
        raise ValueError(f"Spectrum file {name} is empty.")

    title = lines[0].strip()
    content = (line for line in lines[1:] if line.strip())

    header_line = next(content, None)
    if header_line is None:
        raise ValueError(f"Spectrum file {name} has no header line.")
    header = _numbers(header_line, name)
    if len(header) != 3 or header[0] < 1 or header[0] != int(header[0]) or header[1] < 0:
        raise ValueError(
            f'The header of spectrum file {name} needs the three values "numBins, eMin, mode" '
            "with a positive integer numBins and a non-negative eMin."
        )
    num_bins = int(header[0])
    mode = header[2]
    if mode not in (0, 1):
        raise ValueError(
            f"Spectrum file {name} has the unsupported mode {mode:g}; expected 0 (counts/bin) "
            "or 1 (counts/MeV)."
        )

    data = np.zeros((2, num_bins))
    for i in range(num_bins):
        line = next(content, None)
        if line is None:
            raise ValueError(
                f"Spectrum file {name} declares {num_bins} bins but contains only {i}."
            )
        row = _numbers(line, name)
        if len(row) != 2:
            raise ValueError(
                f"Bin {i + 1} of spectrum file {name} needs an upper energy edge and a value."
            )
        data[:, i] = row
    if next(content, None) is not None:
        warnings.warn(
            f"Spectrum file {name} contains more lines than its {num_bins} declared bins; "
            "they are ignored."
        )

    values = data[1]
    edges = np.concatenate([[header[1]], data[0]])
    width = np.diff(edges)
    if np.any(width <= 0) or np.any(values < 0) or not np.any(values > 0):
        raise ValueError(
            f"Spectrum file {name} needs increasing bin edges and non-negative values with a "
            "positive total."
        )

    # Scale before multiplying and summing, so that large counts cannot overflow
    fluence = values / values.max()
    if mode == 1:
        fluence = fluence * (width / width.max())
    return PhotonEnergySpectrum(
        title=title,
        energy_edges=edges,
        energy=edges[:-1] + 0.5 * width,
        fluence=fluence / fluence.sum(),
    )
