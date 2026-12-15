"""Reader of EGSnrc spectrum files."""

import numpy as np
import pytest

from pyRadPlan.io import read_egsnrc_spectrum
from pyRadPlan.machines import PhotonEnergySpectrum


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def test_counts_per_bin_with_commas(tmp_path):
    path = _write(
        tmp_path,
        "per_bin.spectrum",
        [" test spectrum: cts/bin", "   3, 0.5, 0", "1.0, 2", "2.0, 1", "4.0, 1"],
    )
    spectrum = read_egsnrc_spectrum(path)
    assert isinstance(spectrum, PhotonEnergySpectrum)
    assert spectrum.title == "test spectrum: cts/bin"
    np.testing.assert_allclose(spectrum.energy_edges, [0.5, 1, 2, 4])
    np.testing.assert_allclose(spectrum.energy, [0.75, 1.5, 3])
    np.testing.assert_allclose(spectrum.fluence, [0.5, 0.25, 0.25])


def test_counts_per_mev_with_whitespace(tmp_path):
    path = _write(
        tmp_path,
        "per_mev.spectrum",
        ["test spectrum: cts/MeV", "   3 0.5 1", "1.0 2", "2.0 1", "4.0 1"],
    )
    # Counts per MeV times the bin widths 0.5, 1 and 2 MeV
    np.testing.assert_allclose(read_egsnrc_spectrum(path).fluence, np.array([1, 1, 2]) / 4)


def test_a_path_string_is_accepted(tmp_path):
    path = _write(tmp_path, "s.spectrum", ["title", "1, 0, 0", "2, 3"])
    np.testing.assert_allclose(read_egsnrc_spectrum(str(path)).energy, [1.0])


def test_the_generic_machine_spectrum_is_the_mohan_file(tmp_path):
    """The binned data of the Mohan et al. 6 MV spectrum reproduces the machine's spectrum."""
    from pyRadPlan.machines import load_from_name

    mohan = [
        0.004107824, 0.1295177, 0.4609022, 0.4609022, 0.4435880, 0.4084962, 0.4084962,
        0.2496504, 0.2367691, 0.1867142, 0.1382681, 0.1304545, 0.1484442, 0.09496227,
        0.1246583, 0.09773248, 0.08891984, 0.05154921, 0.04184013, 0.04803306, 0.01624749,
        0.02715377, 0.01199324, 0.01573713,
    ]  # fmt: skip
    lines = ["Mohan et al 6 MV spectrum: cts/bin or /MeV", "   24 0 1"]
    lines += [f"{0.25 * (i + 1):g} {value}" for i, value in enumerate(mohan)]
    spectrum = read_egsnrc_spectrum(_write(tmp_path, "mohan6.spectrum", lines))
    assert spectrum.energy.size == 24
    np.testing.assert_allclose(spectrum.energy_edges[[0, -1]], [0, 6])
    np.testing.assert_allclose(spectrum.fluence.sum(), 1, rtol=1e-12)
    machine = load_from_name("photons", "Generic").get_energy_spectrum(6.0)
    np.testing.assert_allclose(machine.energy, spectrum.energy, rtol=1e-14)
    np.testing.assert_allclose(machine.fluence, spectrum.fluence, rtol=1e-12)


def test_invalid_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="noSuchSpectrum"):
        read_egsnrc_spectrum(tmp_path / "noSuchSpectrum.spectrum")
    broken = _write(tmp_path, "broken.spectrum", ["broken", "   5, 0, 0", "1.0"])
    with pytest.raises(ValueError, match="broken.spectrum"):
        read_egsnrc_spectrum(broken)
    empty = tmp_path / "empty.spectrum"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty.spectrum is empty"):
        read_egsnrc_spectrum(empty)


def test_extra_lines_ignored(tmp_path):
    """As in EGSnrc, empty lines are skipped and lines after the declared bins are ignored."""
    path = _write(
        tmp_path,
        "extra.spectrum",
        ["extra", "", "2, 0, 0", "1, 2", "", "2, 1", "3, 5", "trailing text"],
    )
    with pytest.warns(UserWarning, match="extra.spectrum.*ignored"):
        spectrum = read_egsnrc_spectrum(path)
    np.testing.assert_array_equal(spectrum.energy_edges, [0, 1, 2])
    np.testing.assert_allclose(spectrum.fluence, np.array([2, 1]) / 3)


@pytest.mark.parametrize(
    "lines",
    [
        ["negative", "2,0,0", "1,-1", "2,-2"],
        ["zero", "2,0,0", "1,0", "2,0"],
        ["nonfinite", "2,0,0", "1,Inf", "2,1"],
        ["nan", "2,0,0", "1,nan", "2,1"],
        ["reversed edges", "2,0,0", "2,1", "1,1"],
        ["equal edges", "2,0,0", "1,1", "1,1"],
        ["negative edge", "2,-1,0", "1,1", "2,1"],
        ["truncated", "5,0,0", "1,2", "2,1"],
        ["missing mode", "2,0", "1,1", "3,1"],
        ["missing mode, equal bins", "2,0", "1,2", "2,1"],
        ["extra header value", "2,0,0,1", "1,1", "2,1"],
        ["three values in a bin", "2,0,0", "1,1,0.1", "2,1"],
        ["unsupported mode", "2,0,2", "1,1", "3,1"],
        ["bad bin count", "2.5,0,0", "1,1", "2,1"],
        ["zero bins", "0,0,0"],
        ["bad token", "2,0,0", "1,1 garbage", "2,1"],
        ["underscore", "2,0,0", "1_0,1", "20,1"],
        ["no header", "no header"],
    ],
    ids=lambda lines: lines[0],
)
def test_unusable_spectra_are_rejected(tmp_path, lines):
    path = _write(tmp_path, "invalid.spectrum", lines)
    with pytest.raises(ValueError, match="invalid.spectrum"):
        read_egsnrc_spectrum(path)


def test_large_counts_normalize_without_overflow(tmp_path):
    path = _write(tmp_path, "large.spectrum", ["large", "2,0,1", "2,1e308", "6,1e308"])
    np.testing.assert_allclose(read_egsnrc_spectrum(path).fluence, np.array([1, 2]) / 3)
