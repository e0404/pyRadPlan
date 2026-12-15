"""Photon energy spectrum model and the spectra of photon machines."""

import numpy as np
import pytest
import scipy.io
from pydantic import ValidationError

from pyRadPlan.machines import PhotonEnergySpectrum, load_from_name, load_machine, validate_machine


def test_spectrum_validation():
    """Positive finite energies, non-negative finite fluences with a positive sum, same length."""
    spectrum = PhotonEnergySpectrum(energy=[1.0, 2.0], fluence=[1.0, 3.0])
    np.testing.assert_allclose(spectrum.normalized_fluence, [0.25, 0.75])
    np.testing.assert_array_equal(spectrum.fluence, [1.0, 3.0])
    scalar = PhotonEnergySpectrum(energy=1.0, fluence=2.0)
    assert scalar.energy.shape == (1,)
    for energy, fluence in (
        ([1.0, 2.0], [1.0]),
        ([1.0, 2.0], [1.0, -1.0]),
        ([1.0, 2.0], [0.0, 0.0]),
        ([0.0, 2.0], [1.0, 1.0]),
        ([-1.0, 2.0], [1.0, 1.0]),
        ([1.0, np.nan], [1.0, 1.0]),
        ([1.0, 2.0], [1.0, np.inf]),
        ([], []),
    ):
        with pytest.raises(ValidationError):
            PhotonEnergySpectrum(energy=energy, fluence=fluence)
    with pytest.raises(ValidationError, match="one entry more"):
        PhotonEnergySpectrum(energy=[1.0, 2.0], fluence=[1.0, 1.0], energy_edges=[0.0, 1.0])


def test_normalized_fluence_does_not_overflow():
    spectrum = PhotonEnergySpectrum(energy=[1.0, 2.0], fluence=[1e308, 1e308])
    np.testing.assert_allclose(spectrum.normalized_fluence, [0.5, 0.5])


def test_generic_machine_has_the_mohan_spectrum():
    """The Generic machine carries the 6 MV spectrum of Mohan et al. (24 bins up to 6 MeV)."""
    machine = load_from_name("photons", "Generic")
    assert list(machine.energy_spectra) == [6.0]
    spectrum = machine.get_energy_spectrum(6.0)
    assert spectrum.energy.shape == spectrum.fluence.shape == (24,)
    np.testing.assert_allclose(spectrum.energy, 0.125 + 0.25 * np.arange(24))
    np.testing.assert_allclose(spectrum.fluence.sum(), 1.0, rtol=1e-12)
    assert spectrum.fluence.argmax() == 2
    assert machine.get_energy_spectrum(18.0) is None
    assert machine.get_energy_spectrum(6.0 + 1e-9) is spectrum


def test_machine_dump_round_trip():
    """The spectra survive validating the machine's own dump."""
    machine = load_from_name("photons", "Generic")
    copy = validate_machine(machine.model_dump())
    np.testing.assert_array_equal(
        copy.get_energy_spectrum(6.0).fluence, machine.get_energy_spectrum(6.0).fluence
    )
    assert copy.get_kernel_by_energy(6.0).m == machine.get_kernel_by_energy(6.0).m


def _generic_mat(tmp_path, *, spectrum, energy=6.0):
    """Copy of the Generic machine file with a given energy spectrum (or none)."""
    from pymatreader import read_mat

    from pyRadPlan.machines import find_machine_file

    data = read_mat(str(find_machine_file("photons", "Generic")))
    machine = data["machine"]
    machine["data"].pop("energySpectrum", None)
    if spectrum is not None:
        machine["data"]["energySpectrum"] = spectrum
    machine["data"]["energy"] = energy
    path = tmp_path / "photons_Test.mat"
    scipy.io.savemat(path, {"machine": machine})
    return path


def test_machine_file_without_a_spectrum(tmp_path):
    """Machines without a spectrum load and report none."""
    machine = load_machine(str(_generic_mat(tmp_path, spectrum=None)))
    assert machine.energy_spectra is None
    assert machine.get_energy_spectrum(6.0) is None
    assert machine.pb_kernels is not None


def test_machine_file_spectrum_is_keyed_by_the_machine_energy(tmp_path):
    """The spectrum of a machine file belongs to the energy of the file."""
    spectrum = {"energy": [1.0, 2.0, 3.0], "fluence": [1.0, 2.0, 1.0]}
    machine = load_machine(str(_generic_mat(tmp_path, spectrum=spectrum, energy=10.0)))
    assert list(machine.energy_spectra) == [10.0]
    np.testing.assert_array_equal(machine.get_energy_spectrum(10.0).energy, [1.0, 2.0, 3.0])
    assert "energySpectrum" not in machine.pb_kernels[10.0].model_dump(by_alias=True)


def test_machine_file_with_an_invalid_spectrum_is_rejected(tmp_path):
    spectrum = {"energy": [1.0, 2.0, 3.0], "fluence": [1.0, -2.0, 1.0]}
    with pytest.raises(ValueError, match="non-negative"):
        load_machine(str(_generic_mat(tmp_path, spectrum=spectrum)))
