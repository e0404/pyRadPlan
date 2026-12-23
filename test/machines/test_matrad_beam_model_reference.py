"""Photon spectra and virtual source models against values computed with matRad.

``makeReference.m`` in ``test/data/matrad_photon_beam_model`` wrote the values.
"""

from pathlib import Path

import numpy as np
import pytest
from pymatreader import read_mat

from pyRadPlan.machines import (
    BeamGeometry,
    PhotonSpectrumAliRogers,
    SourceModelContext,
    bind_source_model,
    find_machine_file,
    validate_fluence_spectrum,
    validate_source_model,
    validate_source_models,
)
from pyRadPlan.machines.spectra import mass_attenuation

DATA = Path(__file__).parents[1] / "data" / "matrad_photon_beam_model"
RTOL = 1e-12
PRESETS = PhotonSpectrumAliRogers.preset_names()


@pytest.fixture(scope="module")
def ref():
    return read_mat(DATA / "reference.mat")["ref"]


@pytest.fixture(scope="module")
def machine():
    return read_mat(find_machine_file("photons", "Generic"))["machine"]


def _context(machine, scd=None, head_geometry=None, spectra=True):
    meta, data = machine["meta"], machine["data"]
    return SourceModelContext(
        BeamGeometry(meta["SAD"], scd or meta["SCD"], head_geometry),
        spectra=data["spectra"] if spectra else {},
        primary_fluence=data["primaryFluence"],
        penumbra=data["penumbraFWHMatIso"],
        energy=data["energy"],
    )


@pytest.fixture(scope="module")
def context(machine):
    return _context(machine, head_geometry=machine["meta"]["headGeometry"])


@pytest.fixture(scope="module")
def models(machine):
    return validate_source_models(machine["data"]["sourceModels"])


def assert_matches(actual, desired):
    """Agreement to ``RTOL`` relative to the largest value of the quantity."""
    actual, desired = np.asarray(actual, dtype=float), np.asarray(desired, dtype=float)
    assert actual.shape == desired.shape
    np.testing.assert_allclose(actual, desired, rtol=0, atol=RTOL * np.abs(desired).max())


def assert_spectrum(spectrum, ref, edges, angles):
    fluence = [spectrum.get_binned_spectrum(float(a), edges).fluence for a in angles]
    assert_matches(fluence, ref["fluence"])
    assert_matches([spectrum.mean_energy(float(a)) for a in angles], ref["meanEnergy"])
    assert_matches(spectrum.get_reference_spectrum(edges).fluence, ref["referenceFluence"])
    assert_matches(spectrum.mean_energy("reference"), ref["referenceMeanEnergy"])
    native = spectrum.get_binned_spectrum()
    assert_matches(native.energy_edges, ref["nativeEdges"])
    assert_matches(native.fluence, ref["nativeFluence"])


def assert_source_model(bound, ref):
    x, y = ref["points"].T.astype(float)
    distances = [float(d) for d in ref["distances"]]
    planes = bound.context.geometry.beamlet_collimator_planes()

    def check(name, quantity):
        assert_matches(quantity, ref["model"][name])

    check("fluence", np.stack([bound.get_fluence(x, y, d) for d in distances], axis=1))
    check("edgePenumbra", [bound.get_edge_penumbra_fwhm(planes, d) for d in distances])
    check("beamletEdge", [bound.get_beamlet_edge_fwhm(d) for d in distances])
    check("profile", bound.get_fluence_profile(1000, 5))
    check("termaSoftening", bound.get_terma_softening_factor(ref["angles"], ref["depths"]))
    check("sourceFWHM", bound.get_source_fwhm())
    check("spectrumAt5", bound.get_binned_spectrum(5.0, ref["energyEdges"]).fluence)


@pytest.mark.parametrize("name", ["total", "primary", "extraFocal", "electronContamination"])
def test_machine_spectra(ref, machine, name):
    spectrum = validate_fluence_spectrum(machine["data"]["spectra"][name])
    assert_spectrum(spectrum, ref["spectra"][name], ref["energyEdges"], ref["angles"])


def test_weighted_reference_spectrum(ref, machine):
    total = validate_fluence_spectrum(machine["data"]["spectra"]["total"])
    weighted = total.get_reference_spectrum(ref["energyEdges"], lambda r: 1 + 0.001 * r)
    assert_matches(weighted.fluence, ref["weightedReference"])
    assert_matches(total.filter_thickness(ref["angles"]), ref["filterThickness"])


def test_preset_names(ref):
    assert list(ref["presetNames"]) == PRESETS


@pytest.mark.parametrize("name", PRESETS)
def test_presets(ref, name):
    spectrum = PhotonSpectrumAliRogers.from_preset(name)
    assert_spectrum(spectrum, ref["presets"][name], ref["presetEdges"], [0, 3, 7])


@pytest.mark.parametrize(("key", "flattened"), [("flat", True), ("fff", False)])
def test_nominal_energies(ref, key, flattened):
    spectra = [
        PhotonSpectrumAliRogers.from_nominal_energy(float(energy), flattened)
        for energy in ref["nominalEnergies"]
    ]
    mean = [[s.mean_energy(a) for a in (0.0, 3.0, 7.0, "reference")] for s in spectra]
    assert_matches(mean, ref["nominal"][key])


def test_fippel_spectrum(ref):
    spectrum = validate_fluence_spectrum(ref["fippelStruct"])
    assert_spectrum(spectrum, ref["fippel"], ref["energyEdges"], ref["angles"])
    assert_matches(spectrum.softening_factor(ref["angles"]), ref["softeningFactor"])


def test_energy_spread_and_tungsten_filter(ref):
    spectrum = validate_fluence_spectrum(ref["spreadStruct"])
    assert_spectrum(spectrum, ref["spread"], ref["energyEdges"], ref["angles"])


@pytest.mark.parametrize(
    ("key", "represents"), [("softHistogram", "centralAxis"), ("inverted", "referenceAverage")]
)
def test_softened_histogram(ref, machine, key, represents):
    total, edges = machine["data"]["spectra"]["total"], ref["energyEdges"]
    spectrum = validate_fluence_spectrum(
        {
            "type": "histogram",
            "energyEdges": edges,
            "fluence": validate_fluence_spectrum(total).get_binned_spectrum(0.0, edges).fluence,
            "offAxisSoftening": total["offAxisSoftening"],
            "represents": represents,
        }
    )
    assert_spectrum(spectrum, ref[key], edges, ref["angles"])


@pytest.mark.parametrize("material", ["water", "aluminium", "tungsten"])
def test_mass_attenuation(ref, material):
    assert_matches(mass_attenuation(material, ref["muEnergies"]), ref["mu"][material])


def test_tacke_model(ref, models, context):
    bound = bind_source_model(models, context, "tacke")
    assert not bound.messages
    assert_source_model(bound, {**ref, "model": ref["tacke"]})
    assert_matches(
        bound.get_output_correction(ref["fieldSizes"]), ref["tacke"]["outputCorrection"]
    )


def test_two_source_model(ref, models, context):
    bound = bind_source_model(models, context, "twoSource")
    expected = ref["twoSource"]
    assert_source_model(bound, {**ref, "model": expected})
    assert_matches(bound.get_source_intensity(0, ref["intensityRadii"]), expected["intensity"])

    x, y = ref["points"].T.astype(float)
    for i, field in enumerate(ref["fields"].astype(float)):
        apertures = context.geometry.rectangular_field_apertures(field[:2], field[2:])
        for j, distance in enumerate(ref["distances"].astype(float)):
            assert_matches(
                bound.get_photon_fluence(x, y, distance, apertures),
                expected["photonFluence"][:, :, j, i],
            )
            mass = [bound.get_visible_source_mass(k, x, y, distance, apertures) for k in (0, 1)]
            assert_matches(np.stack(mass, axis=1), expected["visibleMass"][:, :, j, i])


def test_horn_intensity_and_jaw_output_correction(ref, models, context):
    data = models["twoSource"].model_dump()
    data["photon_sources"][0].update(
        intensity={"form": "horn", "coefficients": [0.05, -0.02, 0.001], "cutoffRadius": 280},
        fwhm=[1, 2],
    )
    data["output_correction"] = {
        "jawX": [20, 100, 400],
        "jawY": [30, 200],
        "factor": [[0.98, 0.99], [1, 1.01], [1.02, 1.03]],
    }
    bound, expected = validate_source_model(data).bind(context), ref["horn"]
    assert_source_model(bound, {**ref, "model": expected})
    assert_matches(bound.get_source_intensity(0, ref["intensityRadii"]), expected["intensity"])
    assert_matches(
        bound.get_output_correction(expected["jawX"], expected["jawY"]),
        expected["outputCorrection"],
    )


def test_tacke_model_inferred_from_pencil_beam_data(ref, machine):
    """The Generic machine before matRad#959: SCD 500 mm and pencil beam data only."""
    bound = bind_source_model({}, _context(machine, scd=500, spectra=False), "tacke")
    assert_source_model(bound, {**ref, "model": ref["legacy"]})
    assert_matches(bound.model.focal_spot_fwhm, ref["legacy"]["focalSpotFWHM"])


def test_focal_spot_inferred_with_leaf_edge_blur(ref, machine):
    head = {**machine["meta"]["headGeometry"], "mlcEdgeBlurFWHM": [2, 0]}
    bound = bind_source_model({}, _context(machine, head_geometry=head), "tacke")
    assert_matches(bound.model.focal_spot_fwhm, ref["inferredSpotWithHeadGeometry"])
