"""Tests of the fluence spectra, following matRad's test_fluenceSpectra.m."""

import copy
import json

import numpy as np
import pytest
from pydantic import BaseModel
from scipy.integrate import quad

from pyRadPlan.machines import validate_fluence_spectrum
from pyRadPlan.machines.spectra import (
    FilterSoftening,
    FluenceSpectrum,
    FluenceSpectrumHistogram,
    FluenceSpectrumUnion,
    HvlSoftening,
    NoSoftening,
    PhotonSpectrum,
    PhotonSpectrumAliRogers,
    PhotonSpectrumFippel,
    mass_attenuation,
)

_EMPTY = np.zeros(0, dtype=np.uint8)  # MATLAB [] as read by pymatreader


def _softening(radius, thickness):
    return {
        "type": "filter",
        "material": "aluminium",
        "radius": np.array(radius, dtype=np.uint16),
        "massThickness": np.array(thickness, dtype=np.float64),
    }


def _metadata(component, plane="phantomSurface", plane_distance=1000):
    return {
        "component": component,
        "particle": "photon",
        "plane": plane,
        "planeDistance": plane_distance,
        "referenceDistance": 1000,
        "referenceRadius": 56.41895835477563,
        "represents": "centralAxis",
    }


def generic_spectra():
    """machine.data.spectra of matRad's photons_Generic.mat, as read by pymatreader."""
    ali = {"energySpread": 0, "fieldSize": 200, "offAxisAngles": 0, "type": "aliRogers"}
    edges = np.linspace(0.1, 7.98, 198)
    return {
        "total": {
            **ali,
            **_metadata("total"),
            "electronEnergy": 6.2476,
            "c1": 0.9058,
            "c2": 5.231,
            "c3": -0.8932,
            "c4": 0.0092,
            "offAxisSoftening": _softening(
                [*range(0, 111, 10), 150, 200, 250, 300, 350],
                [
                    0,
                    -0.0,
                    -0.111,
                    -1.211,
                    -2.11,
                    -3.231,
                    -4.273,
                    -5.112,
                    -6.14,
                    -7.172,
                    -8.391,
                    -9.542,
                    -12.509,
                    -15.325,
                    -17.171,
                    -19.028,
                    -19.028,
                ],
            ),
        },
        "primary": {
            **ali,
            **_metadata("primary"),
            "electronEnergy": 6.3347,
            "c1": 1.1611,
            "c2": 5.2712,
            "c3": -0.7856,
            "c4": 0,
            "offAxisSoftening": _softening(
                [0, 25, 50, 75, 105, 150, 200, 250, 300],
                [0, -0.646, -3.39, -6.196, -10.033, -13.511, -16.611, -18.638, -20.675],
            ),
        },
        "extraFocal": {
            **ali,
            **_metadata("extraFocal"),
            "electronEnergy": 6.0691,
            "c1": 0.7494,
            "c2": 3.8905,
            "c3": -1.7906,
            "c4": 0.0294,
            "offAxisSoftening": {"type": "none"},
        },
        "electronContamination": {
            **_metadata("contamination", "unspecified", _EMPTY),
            "particle": "electron",
            "type": "histogram",
            "fieldSize": 200,
            "offAxisAngles": 0,
            "offAxisSoftening": {"type": "none"},
            "title": "contamination electrons, exp(-E / 1.7285 MeV)",
            "energyEdges": edges,
            "energy": 0.5 * (edges[:-1] + edges[1:]),
            "fluence": -np.diff(np.exp(-edges / 1.7285)),
        },
    }


def primus_parameters():
    return {
        "electronEnergy": 6.2476,
        "c1": 0.9058,
        "c2": 5.2310,
        "c3": -0.8932,
        "c4": 0.0092,
        "offAxisSoftening": _softening(
            [*range(0, 111, 10), *range(150, 351, 50)],
            [
                0,
                0,
                -0.111,
                -1.211,
                -2.110,
                -3.231,
                -4.273,
                -5.112,
                -6.140,
                -7.172,
                -8.391,
                -9.542,
                -11.021,
                -12.863,
                -14.704,
                -16.549,
                -18.401,
            ],
        ),
    }


def primus(**kwargs):
    return PhotonSpectrumAliRogers(**{**primus_parameters(), **kwargs})


def fippel(**kwargs):
    return PhotonSpectrumFippel(**{"l": 0.3, "b": 0.6, "minEnergy": 0.1, "maxEnergy": 6, **kwargs})


def angle(radius):
    return np.degrees(np.arctan(radius / 1000))


def all_classes():
    return [
        FluenceSpectrumHistogram(energy=[1, 2], fluence=[1, 3]),
        fippel(),
        PhotonSpectrumAliRogers.from_preset("elekta6"),
        primus(),
    ]


def test_abstract_classes():
    with pytest.raises(TypeError):
        FluenceSpectrum()
    with pytest.raises(TypeError):
        PhotonSpectrum()


def test_histogram_from_dict_keeps_bins():
    spectrum = validate_fluence_spectrum({"energy": [0.5, 1, 2, 4], "fluence": [1, 2, 3, 2]})
    assert isinstance(spectrum, FluenceSpectrumHistogram)
    binned = spectrum.get_binned_spectrum()
    np.testing.assert_array_equal(binned.energy, [0.5, 1, 2, 4])
    np.testing.assert_allclose(binned.fluence, np.array([1, 2, 3, 2]) / 8, rtol=1e-14)
    np.testing.assert_allclose(binned.energy_edges, [0.25, 0.75, 1.5, 3, 5], rtol=1e-14)
    single = validate_fluence_spectrum({"energy": 2, "fluence": 1}).get_binned_spectrum()
    np.testing.assert_array_equal(single.energy, [2])
    np.testing.assert_array_equal(single.fluence, [1])


def test_histogram_rebinning():
    spectrum = FluenceSpectrumHistogram(energy_edges=[0, 1, 2, 3], fluence=[1, 2, 3])
    fine = spectrum.get_binned_spectrum(0, [0, 0.25, 1, 3]).fluence
    np.testing.assert_allclose(fine, np.array([0.25, 0.75, 5]) / 6)
    assert spectrum.get_binned_spectrum(0, [0, 3, 6]).fluence[1] == 0


def test_histogram_off_axis_table():
    spectrum = FluenceSpectrumHistogram(
        energy_edges=[0, 1, 2, 3], fluence=[[1, 1, 2], [2, 1, 1]], off_axis_angles=[0, 10]
    )
    assert spectrum.has_off_axis_model
    center = spectrum.get_binned_spectrum(0).fluence
    edge = spectrum.get_binned_spectrum(10).fluence
    np.testing.assert_allclose(center, np.array([1, 1, 2]) / 4)
    np.testing.assert_allclose(edge, np.array([2, 1, 1]) / 4)
    np.testing.assert_allclose(spectrum.get_binned_spectrum(5).fluence, 0.5 * (center + edge))
    np.testing.assert_allclose(spectrum.get_binned_spectrum(20).fluence, edge)
    assert spectrum.mean_energy(10) < spectrum.mean_energy(0)


def test_histogram_off_axis_cropped_bins():
    spectrum = FluenceSpectrumHistogram(
        energy_edges=[0, 1, 2, 3], fluence=[[8, 1, 1], [1, 1, 8]], off_axis_angles=[0, 10]
    )
    full = spectrum.get_binned_spectrum(5).fluence
    np.testing.assert_allclose(full, [0.45, 0.1, 0.45])
    cropped = spectrum.get_binned_spectrum(5, [0, 1, 2]).fluence
    np.testing.assert_allclose(cropped, full[:2] / full[:2].sum())
    spectrum.fluence = [[1, 1, 0], [0, 0, 1]]
    np.testing.assert_array_equal(spectrum.get_binned_spectrum(5, [2, 3]).fluence, [1])


def test_histogram_one_bin_table_squeezed_by_matlab():
    spectrum = FluenceSpectrumHistogram(
        energy_edges=[0, 1], fluence=np.array([1.0, 2.0]), off_axis_angles=[0, 10]
    )
    assert spectrum.fluence.shape == (2, 1)


@pytest.mark.parametrize(
    "data",
    [
        {"energy": [1, 2], "fluence": [1, -1]},
        {"energy": [1, 2], "fluence": [0, 0]},
        {"energy": [1, 2], "fluence": [1, np.nan]},
        {"energyEdges": [0, 1], "fluence": [1, 1]},
        {"energy": [1], "fluence": [1, 1]},
        {"fluence": [1, 1]},
        {"energy": [1, 2]},
        {"energyEdges": [0, 1, 2], "fluence": [[1, 1], [1, 1]], "offAxisAngles": [5, 0]},
        {"energy": [1, 2], "fluence": [1, 1], "plane": "isocenter"},
        {"energy": [1, 2], "fluence": [1, 1], "particle": "pion"},
        {"type": "noSuchSpectrumType"},
        {"type": "fippel", "l": -2, "b": 1, "minEnergy": 0, "maxEnergy": 6},
        {"type": "fippel", "l": 1, "b": 1, "minEnergy": 6, "maxEnergy": 1},
        {"type": "fippel", "l": 1, "b": "1", "maxEnergy": 1},
        {"type": "fippel"},
        {"type": "fippel", "l": 1, "b": 1, "maxEnergy": 6, "particle": "electron"},
        {
            "type": "aliRogers",
            "electronEnergy": 6,
            "c1": [1, 2, 3],
            "c2": 5,
            "c3": -1,
            "offAxisAngles": [0, 10],
        },
        {"type": "aliRogers", "electronEnergy": 0, "c1": 1, "c2": 5, "c3": -1},
        {"type": "aliRogers", "electronEnergy": 6, "c1": 1, "c2": 5, "c3": -1, "c4": -1},
        {"type": "aliRogers", "electronEnergy": 6, "c1": 1, "c2": 5, "c3": -1, "energySpread": 70},
        {"type": "aliRogers", "electronEnergy": 6, "c1": 1, "c2": _EMPTY, "c3": -1},
        "spectrum.spectrum",
        42,
    ],
)
def test_invalid_input(data):
    with pytest.raises(ValueError):
        validate_fluence_spectrum(data)


@pytest.mark.parametrize(
    "name,value",
    [
        ("plane", "jaws"),
        ("plane", 2),
        ("plane_distance", -1),
        ("plane_distance", [1, 2]),
        ("plane_distance", np.inf),
        ("component", "headScatter"),
        ("field_size", 0),
        ("field_size", [100, 100]),
        ("reference_radius", 0),
        ("reference_distance", [1000, 1000]),
        ("represents", "reference"),
        ("particle", "electron"),
        ("b", -1),
        ("off_axis_softening", {"type": "unknown"}),
        ("off_axis_softening", {"radius": [0, 1]}),
        ("off_axis_softening", "filter"),
    ],
)
def test_invalid_assignment_leaves_spectrum_unchanged(name, value):
    spectrum = fippel()
    before = spectrum.model_copy(deep=True)
    with pytest.raises(ValueError):
        setattr(spectrum, name, value)
    assert spectrum == before


def test_valid_assignment():
    spectrum = fippel()
    spectrum.plane = "target"
    spectrum.plane_distance = 0
    spectrum.field_size = 50
    spectrum.component = "extraFocal"
    spectrum.plane_distance = None
    assert spectrum.plane_distance is None
    assert (spectrum.plane, spectrum.component, spectrum.field_size) == (
        "target",
        "extraFocal",
        50,
    )


def test_unknown_softening_field_warns():
    with pytest.warns(UserWarning, match="HvlSoftening ignores unknown fields: maxAngel"):
        fippel(off_axis_softening={"type": "hvl", "maxAngel": 10})


def test_unknown_field_warns():
    with pytest.warns(UserWarning, match="nonsense"):
        fippel(nonsense=1)


def test_matlab_empties_become_defaults():
    spectrum = validate_fluence_spectrum(
        {
            "energy": [1, 2],
            "fluence": [1, 1],
            "planeDistance": _EMPTY,
            "fieldSize": _EMPTY,
            "title": _EMPTY,
            "offAxisSoftening": _EMPTY,
            "plane": "",
        }
    )
    assert spectrum.plane_distance is None and spectrum.field_size is None
    assert spectrum.title == "" and spectrum.plane == "unspecified"
    assert spectrum.off_axis_softening == NoSoftening()
    # as in matRad an empty model switches the Fippel default off
    assert fippel(offAxisSoftening=_EMPTY).off_axis_softening == NoSoftening()


def test_fippel_bin_fluence_matches_integral():
    edges = [0, 0.05, 0.5, 1, 2, 4, 6, 8]
    binned = fippel().get_binned_spectrum(0, edges).fluence

    def density(e):
        return e**0.3 * np.exp(-0.6 * e) if 0.1 <= e <= 6 else 0.0

    expected = np.array(
        [
            quad(density, lo, hi, points=[p for p in (0.1, 6) if lo < p < hi] or None)[0]
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
    )
    np.testing.assert_allclose(binned, expected / expected.sum(), rtol=1e-8)
    assert binned[0] == 0 and binned[-1] == 0
    wide = PhotonSpectrumFippel(l=1.5, b=1, max_energy=60)
    assert wide.mean_energy(0, np.linspace(0, 60, 6001)) == pytest.approx(2.5, rel=1e-4)


def test_hvl_softening():
    spectrum = fippel()
    assert spectrum.off_axis_softening == HvlSoftening()
    ratio = 1 + 0.00181 * 8 + 0.00202 * 8**2 - 0.0000942 * 8**3
    s = ratio ** (-1 / 0.45)
    assert spectrum.softening_factor(8) == pytest.approx(s, rel=1e-12)
    edges = np.linspace(0, 6, 61)
    off_axis = spectrum.get_binned_spectrum(8, edges * s).fluence
    np.testing.assert_allclose(
        off_axis, spectrum.get_binned_spectrum(0, edges).fluence, atol=1e-14
    )
    assert spectrum.softening_factor(30) == spectrum.softening_factor(15)
    assert spectrum.softening_factor(0) == 1
    assert spectrum.filter_thickness(8) == 0
    spectrum.off_axis_softening = {"type": "none"}
    assert spectrum.softening_factor(10) == 1
    assert not spectrum.has_off_axis_model


@pytest.mark.parametrize(
    "change",
    [
        {"material": "lead"},
        {"radius": None},
        {"radius": [10, 50, 100]},
        {"massThickness": [1, -1, -2]},
        {"massThickness": [0, -1]},
        {"radius": [0, 100, 50]},
        {"massThickness": [0, np.nan, -2]},
        {"radius": 0},
    ],
)
def test_filter_softening_validation(change):
    model = {"type": "filter", "radius": [0, 50, 100], "massThickness": [0, -1, -2]}
    assert FilterSoftening(**model).material == "aluminium"
    model = {k: v for k, v in {**model, **change}.items() if v is not None}
    with pytest.raises(ValueError):
        fippel(offAxisSoftening=model)


def _ali_psi(e, ee, c1, c2):
    ratio = e / ee
    continuum = (1 - 1.2 * ratio + ratio**2) * (np.log(ee * (ee - e) / e + 1.65) - 0.5)
    return continuum * np.exp(
        -mass_attenuation("tungsten", e) * c1**2 - mass_attenuation("aluminium", e) * c2**2
    )


@pytest.mark.parametrize("c4", [0, 0.05])
def test_ali_rogers_against_integral(c4):
    edges = [0, 0.3, 0.5, 0.6, 1, 2, 4, 5.9, 6, 7]
    spectrum = PhotonSpectrumAliRogers(electron_energy=6, c1=1.2, c2=5, c3=-1.2, c4=c4)
    binned = spectrum.get_binned_spectrum(0, edges).fluence
    expected = np.zeros(len(edges) - 1)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        lo, hi = max(lo, 0.01), min(hi, 6)
        if hi > lo:
            expected[i] = quad(lambda e: _ali_psi(e, 6, 1.2, 5) / e, lo, hi, epsrel=1e-10)[0]
    expected[2] += (
        c4
        / 0.511
        * np.exp(
            -mass_attenuation("tungsten", 0.511) * 1.2**2
            - mass_attenuation("aluminium", 0.511) * 25
        )
    )
    np.testing.assert_allclose(binned, expected / expected.sum(), rtol=1e-4)
    assert binned[-1] == 0


def test_ali_rogers_energy_spread():
    base = {"electron_energy": 6, "c1": 1.2, "c2": 5, "c3": -1.2}
    edges = np.linspace(0, 8, 81)
    mono = PhotonSpectrumAliRogers(**base).get_binned_spectrum(0, edges).fluence
    spread = PhotonSpectrumAliRogers(**base, energy_spread=5).get_binned_spectrum(0, edges).fluence
    assert mono[edges[:-1] >= 6].sum() == 0
    assert spread[edges[:-1] >= 6].sum() > 0
    assert np.all(spread[edges[:-1] >= 6 * 1.075] == 0)


def test_presets():
    names = PhotonSpectrumAliRogers.preset_names()
    assert len(names) == 18
    for name in names:
        spectrum = PhotonSpectrumAliRogers.from_preset(name)
        fluence = spectrum.get_binned_spectrum(5).fluence
        assert np.all(np.isfinite(fluence) & (fluence >= 0))
        assert (spectrum.plane, spectrum.plane_distance, spectrum.field_size) == (
            "phantomSurface",
            1000,
            400,
        )
    varian_beams = ["varian4", "varian6", "varian10", "varian15", "varian18"]
    mean = np.array(
        [
            [
                PhotonSpectrumAliRogers.from_preset(n + s).mean_energy("reference")
                for n in varian_beams
            ]
            for s in ("", "FFF")
        ]
    )
    assert np.all(np.diff(mean, axis=1) > 0) and np.all(mean[1] < mean[0])
    assert 1.3 < mean[0, 1] < 2
    assert PhotonSpectrumAliRogers.from_preset("VARIAN6") == PhotonSpectrumAliRogers.from_preset(
        "varian6"
    )
    elekta = PhotonSpectrumAliRogers.from_preset("elekta25")
    binned = elekta.get_binned_spectrum()
    line = (binned.energy_edges[:-1] <= 0.511) & (binned.energy_edges[1:] > 0.511)
    assert binned.fluence[line] < 0.05 and elekta.mean_energy() > 4
    for invalid in ("noSuchLinac", 6):
        with pytest.raises(ValueError):
            PhotonSpectrumAliRogers.from_preset(invalid)


def test_preset_off_axis_table():
    preset = PhotonSpectrumAliRogers.from_preset("varian6")
    central = PhotonSpectrumAliRogers(
        c1=1.222, c2=5.147, c3=-1.186, c4=0.00881, electron_energy=5.76
    )
    rim = PhotonSpectrumAliRogers(c1=1.087, c2=3.865, c3=-1.203, c4=0.0079, electron_energy=5.66)
    np.testing.assert_allclose(
        preset.off_axis_angles,
        np.degrees(np.arctan(np.array([np.sqrt(100 / np.pi) * 10, 176.190476]) / 1000)),
        atol=1e-6,
    )
    edges = np.linspace(0, 5.76, 116)
    inner = central.get_binned_spectrum(0, edges).fluence
    outer = rim.get_binned_spectrum(0, edges).fluence
    for theta in (0, 3, "reference"):
        np.testing.assert_allclose(
            preset.get_binned_spectrum(theta, edges).fluence, inner, rtol=1e-10
        )
    for theta in (preset.off_axis_angles[1], 15):
        np.testing.assert_allclose(
            preset.get_binned_spectrum(theta, edges).fluence, outer, rtol=1e-10
        )
    middle = preset.get_binned_spectrum(preset.off_axis_angles.mean(), edges).fluence
    np.testing.assert_allclose(middle, 0.5 * (inner + outer), rtol=1e-10)


@pytest.mark.parametrize("flattened", [True, False])
def test_nominal_energy(flattened):
    previous = 0
    for energy in [4, 5, 6, 8, 10, 12, 15, 16.5, 18, 20, 22, 25]:
        spectrum = PhotonSpectrumAliRogers.from_nominal_energy(energy, flattened)
        fluence = spectrum.get_binned_spectrum(10).fluence
        assert np.all(np.isfinite(fluence) & (fluence >= 0))
        current = spectrum.mean_energy("reference")
        assert current > previous
        previous = current


def test_nominal_energy_interpolation():
    suffix_preset = PhotonSpectrumAliRogers.from_preset("elekta25FFF")
    assert PhotonSpectrumAliRogers.from_nominal_energy(25, False) == suffix_preset
    spectrum = PhotonSpectrumAliRogers.from_nominal_energy(20)
    preset = PhotonSpectrumAliRogers.from_preset("varian18")
    assert isinstance(spectrum, FluenceSpectrumHistogram)
    np.testing.assert_array_equal(spectrum.off_axis_angles, preset.off_axis_angles)
    assert (spectrum.plane, spectrum.component, spectrum.field_size) == (
        "phantomSurface",
        "total",
        400,
    )
    reference = spectrum.get_reference_spectrum()
    edges = reference.energy_edges
    line = int(np.flatnonzero((edges[:-1] <= 0.511) & (edges[1:] > 0.511))[0])
    assert reference.fluence[line] > 2 * max(reference.fluence[[line - 1, line + 1]])
    near = PhotonSpectrumAliRogers.from_nominal_energy(6 - 1e-6)
    preset = PhotonSpectrumAliRogers.from_preset("varian6")
    edges = np.linspace(0, 5.76, 116)
    np.testing.assert_allclose(
        near.get_binned_spectrum(10, edges).fluence,
        preset.get_binned_spectrum(10, edges).fluence,
        atol=5e-4,
    )


@pytest.mark.parametrize("args", [(3,), (30,), ("6",), ([6, 10],), (6, 2), (6, "yes")])
def test_nominal_energy_invalid(args):
    with pytest.raises(ValueError):
        PhotonSpectrumAliRogers.from_nominal_energy(*args)


def test_filter_softening_ali_rogers_exact():
    spectrum = primus()
    t = 0.5 * (-5.112 - 6.140)
    assert spectrum.filter_thickness(angle(75)) == pytest.approx(t, rel=1e-12)
    assert spectrum.filter_thickness(0) == 0
    assert spectrum.filter_thickness(angle(400)) == -18.401
    with pytest.raises(ValueError):
        spectrum.softening_factor(5)
    edges = np.linspace(0.1, 6.2476, 241)
    softened = primus(offAxisSoftening=None, c2=np.sqrt(5.231**2 + t))
    np.testing.assert_allclose(
        spectrum.get_binned_spectrum(angle(75), edges).fluence,
        softened.get_binned_spectrum(0, edges).fluence,
        rtol=1e-12,
    )
    spectrum.off_axis_softening = {
        "type": "filter",
        "material": "tungsten",
        "radius": [0, 100],
        "massThickness": [0, -0.5],
    }
    hardened = primus(offAxisSoftening=None, c1=np.sqrt(0.9058**2 - 0.5))
    np.testing.assert_allclose(
        spectrum.get_binned_spectrum(angle(100), edges).fluence,
        hardened.get_binned_spectrum(0, edges).fluence,
        rtol=1e-12,
    )


def test_filter_softening_other_spectra():
    exact = primus()
    fine = np.arange(1241) * 0.005 + 0.1
    histogram = FluenceSpectrumHistogram(
        energy_edges=fine,
        fluence=exact.get_binned_spectrum(0, fine).fluence,
        off_axis_softening=exact.off_axis_softening,
    )
    edges = np.linspace(0.1, 6.3, 63)
    for radius in (25, 75, 150):
        np.testing.assert_allclose(
            histogram.get_binned_spectrum(angle(radius), edges).fluence,
            exact.get_binned_spectrum(angle(radius), edges).fluence,
            atol=5e-5,
        )
    soft = fippel(offAxisSoftening=exact.off_axis_softening)
    assert soft.mean_energy(angle(100)) < soft.mean_energy(0)


@pytest.mark.parametrize("kind", ["hvl", "filter"])
def test_softening_is_photon_only(kind):
    model = {"type": kind, "radius": [0, 100], "massThickness": [0, -1]}
    electrons = FluenceSpectrumHistogram(
        energy=[0.5, 1, 2], fluence=[3, 2, 1], particle="electron", off_axis_softening=model
    )
    with pytest.raises(ValueError):
        electrons.get_binned_spectrum(5)


def test_filter_thickness_stays_physical():
    model = {"type": "filter", "radius": [0, 100], "massThickness": [0, -1]}
    parameters = {
        "electron_energy": 6,
        "c1": 0.9,
        "c2": 1,
        "c3": -0.9,
        "off_axis_softening": model,
    }
    spectrum = PhotonSpectrumAliRogers(**parameters)
    assert spectrum.mean_energy(angle(100)) < spectrum.mean_energy(0)
    with pytest.raises(ValueError):
        PhotonSpectrumAliRogers(**{**parameters, "c2": 0.99})
    tungsten = {**model, "material": "tungsten", "radius": [0, 50]}
    with pytest.raises(ValueError, match="tungsten"):
        spectrum.off_axis_softening = tungsten
    # mutating the nested model is caught when the spectrum is filtered
    spectrum.off_axis_softening.mass_thickness[1] = -2
    with pytest.raises(ValueError):
        spectrum.get_binned_spectrum(angle(100))
    with pytest.raises(ValueError):
        spectrum.get_reference_spectrum(fluence_profile=lambda r: np.ones_like(r))


def test_reference_spectrum():
    single = PhotonSpectrumAliRogers(
        c1=1.184, c2=4.84, c3=-1.161, c4=0.01416, electron_energy=6.83
    )
    reference = single.get_reference_spectrum()
    assert reference.off_axis_angle == "reference"
    np.testing.assert_array_equal(reference.fluence, single.get_binned_spectrum(0).fluence)
    assert single.get_binned_spectrum("reference") == reference

    spectrum = primus()
    edges = np.linspace(0.1, 6.2476, 241)
    for theta, mean in [(0, 1.776), (angle(50), 1.686), (angle(100), 1.540), ("reference", 1.72)]:
        assert spectrum.mean_energy(theta, edges) == pytest.approx(mean, abs=1e-3)
    reference = spectrum.get_reference_spectrum(edges)
    assert reference.fluence.sum() == pytest.approx(1, rel=1e-12)
    uniform = spectrum.get_reference_spectrum(edges, lambda r: 3 * np.ones_like(r))
    np.testing.assert_allclose(uniform.fluence, reference.fluence, rtol=1e-12)
    central = spectrum.get_reference_spectrum(edges, lambda r: (r < 20).astype(float))
    assert central.mean_energy > reference.mean_energy
    for profile in (lambda r: -np.ones_like(r), lambda r: 1.0, "uniform"):
        with pytest.raises(ValueError):
            spectrum.get_reference_spectrum(edges, profile)
    spectrum.reference_radius = 20
    assert spectrum.mean_energy("reference", edges) > 1.76

    soft = fippel()
    assert soft.mean_energy(angle(56.42)) < soft.mean_energy("reference") < soft.mean_energy(0)
    table = PhotonSpectrumAliRogers(
        electron_energy=6, c1=[1.2, 2], c2=5, c3=-1.2, off_axis_angles=[0, 10]
    )
    assert table.mean_energy("reference") > table.mean_energy(0)


def test_reference_spectrum_hvl_shifted_support():
    spectrum = fippel(minEnergy=0.5)
    narrow = spectrum.get_reference_spectrum(np.linspace(0.5, 6, 56)).fluence
    wide = spectrum.get_reference_spectrum(np.linspace(0, 6, 61)).fluence
    np.testing.assert_allclose(narrow, wide[5:] / wide[5:].sum(), rtol=1e-10)
    assert wide[:5].sum() > 0


def test_reference_average_inversion():
    exact = primus()
    fine = np.linspace(0.1, 6.2476, 481)
    reference = exact.get_reference_spectrum(fine).fluence
    given = FluenceSpectrumHistogram(
        energy_edges=fine,
        fluence=reference,
        off_axis_softening=exact.off_axis_softening,
        represents="referenceAverage",
    )
    untouched = given.model_copy(deep=True)
    fingerprint = given.fingerprint()
    np.testing.assert_allclose(given.get_reference_spectrum().fluence, reference, atol=1e-15)
    edges = np.linspace(0.1, 6.2476, 61)
    for radius in (0, 50, 100):
        np.testing.assert_allclose(
            given.get_binned_spectrum(angle(radius), edges).fluence,
            exact.get_binned_spectrum(angle(radius), edges).fluence,
            atol=1e-4,
        )

    def profile(r):
        return 1 + r / 50

    np.testing.assert_allclose(
        given.get_reference_spectrum(edges, profile).fluence,
        exact.get_reference_spectrum(edges, profile).fluence,
        atol=1e-4,
    )
    # the cache is no part of the content
    assert given._central_axis_cache is not None
    assert given == untouched and given.fingerprint() == fingerprint
    assert "_central_axis_cache" not in given.model_dump()

    before = given.get_binned_spectrum(angle(100), edges).fluence
    given.component = "primary"
    assert given.get_binned_spectrum(5, edges).component == "primary"
    given.off_axis_softening.mass_thickness[-7:] = 0
    after = given.get_binned_spectrum(angle(100), edges).fluence
    assert not np.allclose(before, after)
    copied = validate_fluence_spectrum(given.model_dump())
    np.testing.assert_array_equal(copied.get_binned_spectrum(angle(100), edges).fluence, after)


def test_reference_average_ali_rogers_parameters():
    refit = primus(c1=0.9020, c2=5.0307, c3=-0.8918, represents="referenceAverage")
    central = primus(c1=0.9020, c2=5.0307, c3=-0.8918, offAxisSoftening=None)
    edges = np.linspace(0.1, 6.2476, 241)
    np.testing.assert_array_equal(
        refit.get_reference_spectrum(edges).fluence, central.get_binned_spectrum(0, edges).fluence
    )
    for radius in (0, 100):
        assert refit.mean_energy(angle(radius), edges) == pytest.approx(
            primus().mean_energy(angle(radius), edges), abs=3e-3
        )
    refit.off_axis_softening = {"type": "none"}
    np.testing.assert_array_equal(
        refit.get_binned_spectrum(0, edges).fluence, central.get_binned_spectrum(0, edges).fluence
    )


def test_reference_average_needs_filter_model():
    for spectrum in (
        fippel(represents="referenceAverage"),
        PhotonSpectrumAliRogers(
            electron_energy=6,
            c1=[1.2, 2],
            c2=5,
            c3=-1.2,
            off_axis_angles=[0, 10],
            represents="referenceAverage",
        ),
    ):
        with pytest.raises(ValueError, match="referenceAverage"):
            spectrum.get_binned_spectrum(5)
        with pytest.raises(ValueError, match="referenceAverage"):
            spectrum.get_reference_spectrum()


@pytest.mark.parametrize(
    "args", [(0, [0, 2, 1]), (-1,), (0, [7, 8]), (0, [-1, 1]), (0, [1]), ("center",), ([1, 2],)]
)
def test_invalid_binning(args):
    with pytest.raises(ValueError):
        fippel().get_binned_spectrum(*args)


def test_off_axis_angle_from_iso_distance():
    np.testing.assert_allclose(
        FluenceSpectrum.off_axis_angle_from_iso_distance([0, -200], 1000), [0, angle(200)]
    )


def test_generic_machine_spectra():
    data = generic_spectra()
    spectra = {key: validate_fluence_spectrum(value) for key, value in data.items()}
    total = spectra["total"]
    assert (total.component, total.field_size, total.plane_distance) == ("total", 200, 1000)
    assert total.off_axis_softening.radius.dtype == np.float64
    edges = np.linspace(0.1, 6.2476, 121)
    assert total.mean_energy("reference", edges) == pytest.approx(1.72, abs=2e-3)

    main = spectra["primary"]
    fine = np.linspace(0.1, main.electron_energy[0], 601)
    means = [main.mean_energy(angle(r), fine) for r in (0, 25, 50, 75, 105)]
    np.testing.assert_allclose(means, [1.888, 1.871, 1.798, 1.722, 1.616], atol=1e-3)
    extra = spectra["extraFocal"]
    fine = np.linspace(0.1, extra.electron_energy[0], 601)
    assert extra.mean_energy(0, fine) == pytest.approx(1.025, abs=2e-3)
    electrons = spectra["electronContamination"]
    assert (electrons.particle, electrons.component) == ("electron", "contamination")
    assert electrons.plane_distance is None
    assert electrons.mean_energy() == pytest.approx(1.745, abs=1e-3)


class _Holder(BaseModel):
    spectra: dict[str, FluenceSpectrumUnion]


def test_union_field():
    data = generic_spectra()
    data["plain"] = {"energy": [1, 2], "fluence": [1, 1]}
    holder = _Holder(spectra=data)
    for key, value in data.items():
        assert holder.spectra[key] == validate_fluence_spectrum(value)
    assert _Holder(spectra=holder.spectra).spectra["total"] is holder.spectra["total"]
    assert _Holder.model_validate(holder.model_dump()) == holder
    assert _Holder.model_validate(holder.model_dump(by_alias=True)) == holder
    with pytest.raises(ValueError):
        _Holder(spectra={"a": "file.spectrum"})


@pytest.mark.parametrize("by_alias", [False, True])
@pytest.mark.parametrize("mode", ["python", "json"])
def test_dump_round_trip(mode, by_alias):
    spectra = all_classes() + [validate_fluence_spectrum(v) for v in generic_spectra().values()]
    for spectrum in spectra:
        dumped = spectrum.model_dump(mode=mode, by_alias=by_alias)
        if mode == "json":
            dumped = json.loads(json.dumps(dumped))
        clone = validate_fluence_spectrum(dumped)
        assert type(clone) is type(spectrum)
        assert clone == spectrum
        assert clone.fingerprint() == spectrum.fingerprint()
        assert clone.get_binned_spectrum(7) == spectrum.get_binned_spectrum(7)
        assert validate_fluence_spectrum(spectrum) is spectrum
        assert type(spectrum).model_validate_json(spectrum.model_dump_json()) == spectrum


def test_equality_and_fingerprint():
    first, second = primus(), primus()
    assert first == second and first.fingerprint() == second.fingerprint()
    second.off_axis_softening.mass_thickness[-1] -= 1
    assert first != second and first.fingerprint() != second.fingerprint()


def _assert_same_tree(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _assert_same_tree(a[key], b[key])
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def test_input_is_not_mutated_or_aliased():
    data = generic_spectra()
    original = copy.deepcopy(data)
    spectra = {key: validate_fluence_spectrum(value) for key, value in data.items()}
    spectra["total"].get_reference_spectrum()
    spectra["electronContamination"].fluence[:] = 1
    spectra["total"].off_axis_softening.mass_thickness[:] = 0
    _assert_same_tree(data, original)


@pytest.mark.parametrize("off_axis_angle", [5, "reference"])
def test_write_egsnrc(tmp_path, off_axis_angle):
    spectrum = primus(plane="preCollimator", plane_distance=450)
    path = tmp_path / "primus.spectrum"
    spectrum.write_egsnrc(path, off_axis_angle)
    binned = spectrum.get_binned_spectrum(off_axis_angle)
    lines = path.read_text().splitlines()
    assert "photon (total), plane preCollimator at 450 mm" in lines[0]
    assert ("reference disc" in lines[0]) == (off_axis_angle == "reference")
    assert lines[1] == "100, 0, 0"
    values = np.array([line.split(",") for line in lines[2:]], dtype=float)
    np.testing.assert_allclose(values[:, 0], binned.energy_edges[1:], rtol=1e-7)
    np.testing.assert_allclose(values[:, 1], binned.fluence, rtol=1e-8)
    spectrum.write_egsnrc(path, off_axis_angle, separator=" ")
    assert all("," not in line for line in path.read_text().splitlines()[1:])
    for separator in (";", "", None):
        with pytest.raises(ValueError):
            spectrum.write_egsnrc(path, separator=separator)
