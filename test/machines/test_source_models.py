"""Tests of the source models, following matRad's test_virtualSourceModel*.m."""

import copy
import json
import tracemalloc

import numpy as np
import pytest
from pydantic import BaseModel
from scipy.special import i0e

from pyRadPlan.machines import (
    BeamGeometry,
    HeadGeometry,
    SourceModelContext,
    TackeSourceModel,
    TwoSourceModel,
    bind_source_model,
    select_source_model,
    validate_source_model,
    validate_source_models,
)
from pyRadPlan.machines.source_models import (
    HornIntensity,
    OutputCorrection,
    TableIntensity,
    VirtualSourceModels,
    VirtualSourceModelUnion,
    evaluate_intensity,
    radial_gaussian_blur,
)

_EMPTY = np.zeros(0, dtype=np.uint8)  # MATLAB [] as read by pymatreader

_TACKE_RADIUS = """
0.0 2.634282 5.268564 7.904709 10.538991 13.173273 15.807555 18.441837 21.077982 23.712264
26.346546 28.980828 31.616973 34.251255 36.885537 39.519819 42.154101 44.790246 47.424528
48.741669 49.268898 49.796127 50.321493 50.848722 51.375951 51.90318 52.430409 52.957638
53.484867 54.010233 54.537462 55.064691 55.327374 56.381832 57.43629 58.490748 59.543343
60.597801 65.205
"""
_TACKE_FLUENCE = """
1.0 0.9954 1.0351 1.077 1.1045 1.1271 1.1539 1.1917 1.2256 1.2573 1.2903 1.3068 1.3213 1.3191
1.1815 1.0503 0.996 0.8826 0.5826 0.3603 0.2929 0.2472 0.2128 0.1712 0.1442 0.1196 0.0971
0.0782 0.0648 0.0573 0.0521 0.0479 0.0464 0.0397 0.0338 0.0286 0.024 0.0205 0.0
"""
_INTENSITY_RADIUS = """
0.0 14.14 28.28 42.43 56.57 70.71 84.85 98.99 113.1 127.3 141.4 155.6 169.7 183.8 198.0 212.1
226.3 240.4 254.6 261.6 264.5 267.3 270.1 272.9 275.8 278.6 281.4 284.3 287.1 289.9 292.7
295.6 297.0 302.6 308.3 314.0 319.6 325.3 350.0
"""
_INTENSITY_VALUE = """
1.0 1.0043 1.0408 1.0826 1.1102 1.1357 1.1667 1.2053 1.2367 1.269 1.3012 1.3183 1.3324 1.3195
1.1769 1.0366 0.9667 0.8313 0.5023 0.281 0.2089 0.1496 0.1034 0.0584 0.0492 0.0408 0.0331
0.0267 0.0221 0.0195 0.0178 0.0163 0.0158 0.0135 0.0115 0.0098 0.0082 0.007 0.0
"""
_PRIMARY_RADIUS = """
0.0 14.139999999999999 28.279999999999998 42.43000000000001 56.57 70.71 84.85 98.99 113.14
127.28 141.42 155.56 169.71 183.85000000000002 197.99 212.13 226.26999999999998
240.42000000000002 254.56 261.63 264.46000000000004 267.28999999999996 270.11 272.94
275.77000000000004 278.6 281.43 284.26 287.09 289.90999999999997 292.74 295.57 296.98 302.64
308.29999999999995 313.96000000000004 319.61 325.27
"""
_PRIMARY_VALUE = """
1.0 1.0 1.01901 1.04009 1.044712 1.047264 1.052396 1.0591 1.064732 1.074517 1.081691 1.07965
1.075018 1.048304 0.943982 0.837609 0.776968 0.682931 0.461571 0.316138 0.265313 0.222511
0.187514 0.157919 0.132266 0.109405 0.087514 0.069115 0.056678 0.050055 0.045533 0.041881
0.0406 0.034637 0.029495 0.025183 0.021171 0.018089
"""


def _numbers(text):
    return np.array(text.split(), dtype=np.float64)


def electron_contamination():
    """electronContamination as pymatreader reads it: lateralParts as dict of lists."""
    return {
        "type": "particleSource",
        "spectrum": "electronContamination",
        "particleRatio": 0.00156,
        "referenceDistance": 1000,
        "fieldSize": 200,
        "lateralParts": {
            "form": ["source", "source"],
            "planeDistance": [106, 106],
            "shape": ["disc", "disc"],
            "radius": [40, 1],
            "fwhm": [_EMPTY, _EMPTY],
            "aim": ["target", "openField"],
            "aimFWHM": [23.548200450309494, _EMPTY],
            "weight": [1, 0.147],
        },
    }


def generic_source_models():
    """machine.data.sourceModels of matRad's photons_Generic.mat, as read by pymatreader."""
    return {
        "tacke": {
            "focalSpotFWHM": np.array([1.75, 1.75]),
            "spectrum": "total",
            "fluencePlaneDistance": 186.3,
            "fluenceRadius": _numbers(_TACKE_RADIUS),
            "fluence": _numbers(_TACKE_FLUENCE),
            "fluenceType": "photon",
            "fittedRadius": 50.86,
            "outputCorrection": {
                "fieldSize": _numbers(
                    "5.7 10.1 12 13.9 15.9 17.8 19.8 29.8 40 50 60 80 100 150 200 300 400"
                ),
                "factor": _numbers(
                    "1.001 0.974 0.966 0.95 0.943 0.943 0.938 0.944 0.957 0.965 0.975 0.99 1 "
                    "1.013 1.02 1.021 1.018"
                ),
            },
            "provenance": "Siemens ARTISTE 6 MV",
            "electronContamination": electron_contamination(),
        },
        "twoSource": {
            "photonSources": {
                "name": ["primary", "extraFocal"],
                "planeDistance": [0, 106],
                "fwhm": [np.array([1.52, 1.52]), np.array([30.24, 30.24])],
                "weight": [1, 0.1325],
                "spectrum": ["primary", "extraFocal"],
                "intensity": [
                    {
                        "form": "table",
                        "radius": _numbers(_INTENSITY_RADIUS),
                        "value": _numbers(_INTENSITY_VALUE),
                        "coefficients": np.zeros(0),
                        "cutoffRadius": np.zeros(0),
                        "fittedRadius": 272.9,
                    },
                    _EMPTY,
                ],
            },
            "outputCorrection": _EMPTY,
            "provenance": "Two-source model",
            "electronContamination": electron_contamination(),
        },
    }


def head_geometry():
    return {
        "flatteningFilter": 106,
        "monitorChamber": 150,
        "jawsX": _EMPTY,
        "jawsY": np.array([222.5, 299.0]),
        "mlc": np.array([357, 460], dtype=np.uint16),
        "accessorySlot": 560,
        "mlcEdgeBlurFWHM": np.array([3.5, 0.0]),
        "provenance": "160 MLC datasheet",
    }


def generic_spectra():
    """Spectra of the Generic machine with a shortened electron histogram."""
    ali = {"type": "aliRogers", "plane": "phantomSurface", "planeDistance": 1000}

    def softening(radius, thickness):
        return {
            "type": "filter",
            "radius": np.array(radius, dtype=np.uint16),
            "massThickness": np.array(thickness, dtype=np.float64),
        }

    return {
        "total": {
            **ali,
            "electronEnergy": 6.2476,
            "c1": 0.9058,
            "c2": 5.231,
            "c3": -0.8932,
            "c4": 0.0092,
            "component": "total",
            "offAxisSoftening": softening(
                [*range(0, 111, 10), 150, 200, 250, 300, 350],
                _numbers(
                    "0 0 -0.111 -1.211 -2.11 -3.231 -4.273 -5.112 -6.14 -7.172 -8.391 -9.542 "
                    "-12.509 -15.325 -17.171 -19.028 -19.028"
                ),
            ),
        },
        "primary": {
            **ali,
            "electronEnergy": 6.3347,
            "c1": 1.1611,
            "c2": 5.2712,
            "c3": -0.7856,
            "c4": 0,
            "component": "primary",
            "offAxisSoftening": softening(
                [0, 25, 50, 75, 105, 150, 200, 250, 300],
                _numbers("0 -0.646 -3.39 -6.196 -10.033 -13.511 -16.611 -18.638 -20.675"),
            ),
        },
        "extraFocal": {
            **ali,
            "electronEnergy": 6.0691,
            "c1": 0.7494,
            "c2": 3.8905,
            "c3": -1.7906,
            "c4": 0.0294,
            "component": "extraFocal",
            "offAxisSoftening": {"type": "none"},
        },
        "electronContamination": {
            "type": "histogram",
            "energyEdges": np.array([0.1, 1.0, 3.0, 7.98]),
            "fluence": np.array([0.5, 0.3, 0.2]),
            "particle": "electron",
            "component": "contamination",
            "planeDistance": _EMPTY,
        },
    }


def generic_context(**changes):
    geometry = changes.pop("geometry", BeamGeometry(1000, 460, head_geometry()))
    arguments = {
        "spectra": generic_spectra(),
        "primary_fluence": np.column_stack([_numbers(_PRIMARY_RADIUS), _numbers(_PRIMARY_VALUE)]),
        "penumbra": 5,
        "energy": 6,
        "has_flattening_filter": 1,
        **changes,
    }
    return SourceModelContext(geometry, **arguments)


@pytest.fixture(scope="module")
def models():
    return validate_source_models(generic_source_models())


@pytest.fixture(scope="module")
def context():
    return generic_context()


@pytest.fixture(scope="module")
def tacke(models, context):
    return models["tacke"].bind(context)


@pytest.fixture(scope="module")
def two_source(models, context):
    return models["twoSource"].bind(context)


def two_source_data(**changes):
    return {**generic_source_models()["twoSource"], "type": "twoSource", **changes}


def source_list():
    """The photon sources as list of dictionaries."""
    return [s.model_dump() for s in validate_source_model(two_source_data()).photon_sources]


# Loading and data models


def test_all_values_of_the_raw_structs_arrive(models):
    tacke_model, two = models["tacke"], models["twoSource"]
    raw = generic_source_models()
    assert isinstance(tacke_model, TackeSourceModel) and tacke_model.type == "tacke"
    assert isinstance(two, TwoSourceModel) and two.type == "twoSource"
    np.testing.assert_array_equal(tacke_model.focal_spot_fwhm, [1.75, 1.75])
    np.testing.assert_array_equal(tacke_model.fluence_radius, raw["tacke"]["fluenceRadius"])
    np.testing.assert_array_equal(tacke_model.fluence, raw["tacke"]["fluence"])
    assert tacke_model.fluence_plane_distance == 186.3
    assert tacke_model.fitted_radius == 50.86
    assert tacke_model.spectrum == "total" and tacke_model.fluence_type == "photon"
    for key in ("fieldSize", "factor"):
        np.testing.assert_array_equal(
            tacke_model.output_correction.model_dump(by_alias=True)[key],
            raw["tacke"]["outputCorrection"][key],
        )
    for model in (tacke_model, two):
        electrons = model.electron_contamination
        assert electrons.particle_ratio == 0.00156
        assert (electrons.reference_distance, electrons.field_size) == (1000, 200)
        main, flat = electrons.lateral_parts
        assert (main.form, main.shape, main.aim) == ("source", "disc", "target")
        assert (main.plane_distance, main.radius, main.weight) == (106, 40, 1)
        assert main.aim_fwhm == 23.548200450309494 and main.fwhm is None
        assert (flat.aim, flat.radius, flat.weight) == ("openField", 1, 0.147)
        assert flat.aim_fwhm is None
    primary, extra = two.photon_sources
    assert (primary.name, primary.plane_distance, primary.weight) == ("primary", 0, 1)
    assert (extra.name, extra.plane_distance, extra.weight) == ("extraFocal", 106, 0.1325)
    np.testing.assert_array_equal(extra.fwhm, [30.24, 30.24])
    assert (primary.spectrum, extra.spectrum) == ("primary", "extraFocal")
    assert isinstance(primary.intensity, TableIntensity) and extra.intensity is None
    assert primary.intensity.fitted_radius == 272.9
    np.testing.assert_array_equal(primary.intensity.value, _numbers(_INTENSITY_VALUE))
    assert two.output_correction is None
    assert two.provenance == "Two-source model"


def test_head_geometry():
    head = HeadGeometry.model_validate(head_geometry())
    assert head.jaws_x is None
    np.testing.assert_array_equal(head.jaws_y, [222.5, 299])
    np.testing.assert_array_equal(head.mlc, [357, 460])
    assert (head.flattening_filter, head.monitor_chamber, head.accessory_slot) == (106, 150, 560)
    np.testing.assert_array_equal(head.mlc_edge_blur_fwhm, [3.5, 0])
    assert HeadGeometry.model_validate(json.loads(head.model_dump_json())) == head
    assert "mlcEdgeBlurFWHM" in head.model_dump(by_alias=True)
    np.testing.assert_array_equal(HeadGeometry(mlc=400).mlc, [400, 400])
    np.testing.assert_array_equal(HeadGeometry(mlc_edge_blur_fwhm=2).mlc_edge_blur_fwhm, [2, 2])
    np.testing.assert_array_equal(HeadGeometry().mlc_edge_blur_fwhm, [0, 0])
    for invalid in ({"mlc": [460, 357]}, {"jawsX": [1, 2, 3]}, {"mlcEdgeBlurFWHM": -1}):
        with pytest.raises(ValueError):
            HeadGeometry.model_validate(invalid)
    with pytest.warns(UserWarning, match="unknown fields: wedge"):
        HeadGeometry.model_validate({"wedge": 1})


@pytest.mark.parametrize("key", ["tacke", "twoSource"])
def test_dump_round_trip(models, key):
    model = models[key]
    for dump in (model.model_dump(), model.model_dump(by_alias=True)):
        copied = validate_source_model(dump)
        assert copied == model and copied.fingerprint() == model.fingerprint()
    text = model.model_dump_json(by_alias=True)
    copied = validate_source_model(json.loads(text))
    assert copied == model and copied.fingerprint() == model.fingerprint()
    assert type(model).model_validate_json(text) == model


def test_models_in_a_field(models):
    class Holder(BaseModel):
        source_models: VirtualSourceModels
        model: VirtualSourceModelUnion

    raw = generic_source_models()
    holder = Holder(source_models=raw, model=two_source_data())
    assert holder.source_models == models
    assert "type" not in raw["tacke"]
    again = Holder.model_validate(holder.model_dump())
    assert again.source_models == models and again.model == holder.model


def test_factory_types():
    raw = generic_source_models()
    original = copy.deepcopy(raw)
    validate_source_models(raw)
    np.testing.assert_equal(raw, original)
    assert validate_source_models(None) == {} == validate_source_models(_EMPTY)
    with pytest.raises(ValueError, match="holds a source model of type 'fippel'"):
        validate_source_models({"tacke": {**raw["tacke"], "type": "fippel"}})
    with pytest.raises(ValueError, match="Unknown source model type 'noSuchModel'"):
        validate_source_models({"noSuchModel": {}})
    for invalid in ({}, 42, {"type": "noSuchModel"}):
        with pytest.raises(ValueError):
            validate_source_model(invalid)
    model = validate_source_model({}, "tacke")
    assert validate_source_model(model) is model
    with pytest.raises(ValueError):
        validate_source_model(model, "twoSource")
    with pytest.warns(UserWarning, match="unknown fields: focal"):
        validate_source_model({"focal": 1}, "tacke")


# Binding


def test_binding_leaves_the_data_model_untouched(context):
    model = validate_source_model({"focalSpotFWHM": 2.0}, "tacke")
    before, fingerprint, dump = (
        model.model_copy(deep=True),
        model.fingerprint(),
        model.model_dump_json(),
    )
    bound = model.bind(context)
    bound.get_fluence(0, 0, 1000)
    assert model == before and model.fingerprint() == fingerprint
    assert model.model_dump_json() == dump
    assert model.fluence is None and bound.model.fluence is not None
    assert bound.model is not model


def test_generic_tacke(tacke, context):
    assert tacke.messages == [] and tacke.inferred == ()
    assert tacke.has_spectrum and tacke.get_spectrum().component == "total"
    assert tacke.get_electron_spectrum().particle == "electron"
    np.testing.assert_array_equal(tacke.get_source_fwhm(), [1.75, 1.75])
    np.testing.assert_allclose(
        tacke.get_edge_penumbra_fwhm(186.3, 1000), 1.75 * (1000 - 186.3) / 186.3, rtol=1e-12
    )
    np.testing.assert_allclose(tacke.get_edge_penumbra_fwhm(460, 1000), 1.75 * 540 / 460)
    planes = context.geometry.beamlet_collimator_planes()
    np.testing.assert_array_equal(planes, [357, 460])
    np.testing.assert_allclose(tacke.get_edge_penumbra_fwhm(planes, 1000), 2.60, atol=0.01)
    jaws = context.geometry.head_geometry.jaws_y
    np.testing.assert_allclose(tacke.get_edge_penumbra_fwhm(jaws, 1000), 5.11, atol=0.01)
    with pytest.raises(ValueError, match="Collimator planes"):
        tacke.get_edge_penumbra_fwhm([460, 357], 1000)
    np.testing.assert_allclose(tacke.get_beamlet_edge_fwhm(1000), [4.36, 2.60], atol=0.01)
    np.testing.assert_allclose(
        tacke.get_beamlet_edge_fwhm(500),
        np.hypot(tacke.get_edge_penumbra_fwhm(planes, 500), [1.75, 0]),
        rtol=1e-12,
    )


def test_tacke_fluence(tacke):
    model = tacke.model
    knots = model.fluence_radius
    np.testing.assert_allclose(
        tacke.get_fluence(knots, np.zeros_like(knots), 186.3), model.fluence, atol=1e-14
    )
    r = np.array([0.0, 100, 170])
    phi = tacke.get_fluence(r, np.zeros(3), 1000)
    scaled = knots * 1000 / 186.3
    np.testing.assert_allclose(phi, np.interp(r, scaled, model.fluence), atol=0.01)
    np.testing.assert_allclose(
        tacke.get_fluence(r / np.sqrt(2), r / np.sqrt(2), 1000), phi, rtol=1e-12
    )
    assert tacke.get_fluence(240.4, 0, 1000) < np.interp(240.4, scaled, model.fluence) - 0.01
    profile = tacke.get_fluence_profile(1000, 1)
    assert np.max(np.diff(profile[:, 0])) <= 1 + 1e-12 and profile[-1, 0] > scaled[-1]
    np.testing.assert_allclose(np.interp(r, profile[:, 0], profile[:, 1]), phi, atol=1e-3)
    for x, y, distance in (([0, 1], [0], 1000), (np.nan, 0, 1000), (0, 0, -1)):
        with pytest.raises(ValueError):
            tacke.get_fluence(x, y, distance)


def test_non_round_spot(context):
    model = validate_source_model(
        {**generic_source_models()["tacke"], "focalSpotFWHM": [1, 3]}, "tacke"
    )
    bound = model.bind(context)
    np.testing.assert_array_equal(bound.get_source_fwhm(), [1, 3])
    edge = bound.get_edge_penumbra_fwhm(460, 1000)
    np.testing.assert_allclose(edge, np.array([1, 3]) * 540 / 460)
    round_spot = validate_source_model(
        {**generic_source_models()["tacke"], "focalSpotFWHM": 2}, "tacke"
    ).bind(context)
    np.testing.assert_array_equal(
        bound.get_fluence([200, 250], [0, 0], 1000),
        round_spot.get_fluence([200, 250], [0, 0], 1000),
    )
    data = two_source_data()
    data["photonSources"]["fwhm"] = [np.array([1.0, 3.0]), 0]
    two = validate_source_model(data).bind(context)
    apertures = context.geometry.rectangular_field_apertures([-20, 20], [-20, 20])
    on_x = two.get_visible_source_mass(0, 20.5, 0, 1000, apertures)
    on_y = two.get_visible_source_mass(0, 0, 20.5, 1000, apertures)
    assert on_x != on_y


def test_tacke_output_correction(tacke):
    assert tacke.get_output_correction(100) == 1
    np.testing.assert_allclose(
        tacke.get_output_correction([2, 45, 1000]), [1.001, 0.961, 1.018], atol=1e-12
    )
    single = validate_source_model(
        {"outputCorrection": {"fieldSize": 100, "factor": 0.98}}, "tacke"
    ).bind(generic_context())
    np.testing.assert_allclose(single.get_output_correction([10, 100, 400]), 0.98)


def test_tacke_spectra(tacke):
    angles = np.degrees(np.arctan(np.array([0, 57, 113, 226]) / 1000))
    factor = tacke.get_terma_softening_factor(angles, [0, 100, 200])
    assert factor.shape == (4, 3)
    np.testing.assert_allclose(factor[0], 1, rtol=1e-12)
    assert np.all(np.diff(factor, axis=0) < 0) and np.all(np.diff(factor[1:], axis=1) < 0)
    np.testing.assert_allclose(factor[2:, 0], [0.90, 0.85], atol=0.02)
    assert tacke.get_binned_spectrum(angles[3]).mean_energy < tacke.get_spectrum().mean_energy(0)


def test_inferred_from_pencil_beam_data():
    context = generic_context(spectra={})
    bound = select_source_model({}, context, supported=["tacke"], engine_name="test engine")
    assert bound.inferred == (
        "fluence",
        "fluence_plane_distance",
        "fluence_radius",
        "fluence_type",
        "focal_spot_fwhm",
    )
    assert "inferred" in bound.message and "generic 6 MV flattened" in bound.message
    model = bound.model
    assert model.fluence_type == "dose" and model.fluence_plane_distance == 1000
    planes = context.geometry.beamlet_collimator_planes()
    blur = np.array([3.5, 0])
    np.testing.assert_allclose(
        model.focal_spot_fwhm,
        np.sqrt(25 - blur**2) / np.mean((1000 - planes) / planes),
        rtol=1e-12,
    )
    np.testing.assert_allclose(bound.get_beamlet_edge_fwhm(1000), 5, rtol=1e-12)
    r = np.linspace(0, 300, 61)
    np.testing.assert_allclose(
        bound.get_fluence(r, np.zeros(61), 1000),
        np.interp(r, _numbers(_PRIMARY_RADIUS), _numbers(_PRIMARY_VALUE)),
        atol=1e-14,
    )
    reference = bound.get_spectrum().get_reference_spectrum()
    at_angle = bound.get_binned_spectrum(10)
    np.testing.assert_array_equal(at_angle.fluence, reference.fluence)
    assert at_angle.off_axis_angle == 10
    np.testing.assert_allclose(bound.get_terma_softening_factor([0, 5, 10], [0, 100, 300]), 1)
    assert bound.model.electron_contamination is None
    with pytest.raises(ValueError, match="no electron contamination"):
        bound.get_electron_spectrum()


def test_inference_fallbacks():
    thin = BeamGeometry(1000, 460)
    bound = bind_source_model(None, generic_context(geometry=thin), "tacke")
    np.testing.assert_allclose(bound.model.focal_spot_fwhm, 5 * 460 / 540, rtol=1e-12)
    assert bound.model.spectrum == "total"

    bound = bind_source_model(None, generic_context(penumbra=None), "tacke")
    np.testing.assert_allclose(bound.get_beamlet_edge_fwhm(1000), 5, rtol=1e-12)
    assert "5 mm" in bound.message

    given = validate_source_model({"focalSpotFWHM": 2}, "tacke").bind(generic_context())
    np.testing.assert_array_equal(given.model.focal_spot_fwhm, [2, 2])
    assert "focal_spot_fwhm" not in given.inferred and len(given.inferred) == 4

    with pytest.raises(ValueError, match="must exceed the leaf edge blur"):
        bind_source_model(None, generic_context(penumbra=3.5), "tacke")
    with pytest.raises(ValueError, match="SCD or headGeometry.mlc"):
        bind_source_model(None, generic_context(geometry=BeamGeometry(1000)), "tacke")
    with pytest.raises(ValueError, match="primary fluence"):
        bind_source_model(None, generic_context(primary_fluence=None), "tacke")
    with pytest.raises(ValueError, match="describes photons machines"):
        bind_source_model(None, generic_context(radiation_mode="protons"), "tacke")


def test_spectrum_of_the_model(context):
    def bind(spectrum, **changes):
        model = TackeSourceModel(spectrum=spectrum)
        return model.bind(generic_context(**changes) if changes else context)

    bound = bind("primary")
    assert bound.get_spectrum().component == "primary"
    assert "primary photons only" in bound.message
    inline = bind({"energy": 2, "fluence": 1})
    np.testing.assert_array_equal(inline.get_spectrum().get_binned_spectrum().energy, [2])
    missing = bind("noSuchSpectrum")
    assert not missing.has_spectrum
    with pytest.raises(ValueError, match="contains no spectrum 'noSuchSpectrum'"):
        missing.get_spectrum()
    for invalid in ("extraFocal", "electronContamination"):
        with pytest.raises(ValueError, match="needs a photon spectrum of all photons"):
            bind(invalid)
    high = bind("total", spectra={}, energy=50)
    with pytest.raises(ValueError, match="No generic photon spectrum for 50 MV"):
        high.get_spectrum()
    spectra = generic_spectra()
    spectra["electronContamination"]["particle"] = "photon"
    with pytest.raises(ValueError, match="needs an electron spectrum"):
        bind_source_model(generic_source_models(), generic_context(spectra=spectra), "tacke")


def test_selection(models, context):
    for stored in (models, generic_source_models()):
        assert select_source_model(stored, context, supported=["tacke"]).type == "tacke"
        first = select_source_model(stored, context, supported=["twoSource", "tacke"])
        assert first.type == "twoSource"
    # a stored type goes before one that would be inferred
    only_two = {"twoSource": models["twoSource"]}
    assert (
        select_source_model(only_two, context, supported=["tacke", "twoSource"]).type
        == "twoSource"
    )
    only_tacke = {"tacke": models["tacke"]}
    assert (
        select_source_model(only_tacke, context, supported=["twoSource", "tacke"]).type == "tacke"
    )
    bound = select_source_model(models, context, "tacke", ["tacke"])
    np.testing.assert_array_equal(bound.model.focal_spot_fwhm, [1.75, 1.75])
    requested = {"type": "tacke", "focalSpotFWHM": [1, 2]}
    bound = select_source_model(models, context, requested, ["tacke"])
    np.testing.assert_array_equal(bound.model.focal_spot_fwhm, [1, 2])
    given = TackeSourceModel(focal_spot_fwhm=3)
    bound = select_source_model(models, context, given, ["tacke"])
    np.testing.assert_array_equal(bound.model.focal_spot_fwhm, [3, 3])


@pytest.mark.parametrize(
    "requested, supported, message",
    [
        ("noSuchModel", ["tacke"], "supports the virtual source models tacke, not"),
        ("tacke", ["twoSource"], "supports the virtual source models twoSource, not 'tacke'"),
        (None, [], "The test engine uses no virtual source model"),
        (42, ["tacke"], "must be a type, dictionary or model"),
        ("fippel", ["fippel"], "Unknown source model type"),
        (None, ["twoSource"], "No virtual source model of the test engine .*cannot be inferred"),
    ],
)
def test_selection_errors(context, requested, supported, message):
    with pytest.raises(ValueError, match=message):
        select_source_model({}, context, requested, supported, "test engine")


# Two-source model


def test_generic_two_source(two_source, context):
    assert two_source.messages == [] and two_source.inferred == ()
    assert two_source.primary_source_index == 0
    np.testing.assert_array_equal(two_source.get_source_fwhm(), [1.52, 1.52])
    assert two_source.has_spectrum and two_source.get_spectrum().component == "primary"
    assert two_source.get_spectrum().has_off_axis_model
    assert not two_source.get_source_spectrum(1).has_off_axis_model
    factor = two_source.get_terma_softening_factor([0, 10], 100)
    assert factor[0, 0] == pytest.approx(1, rel=1e-12) and factor[1, 0] < 1
    planes = context.geometry.beamlet_collimator_planes()
    np.testing.assert_allclose(
        two_source.get_edge_penumbra_fwhm(planes, 1000),
        1.52 * np.mean((1000 - planes) / planes),
        rtol=1e-12,
    )
    assert np.all(two_source.get_output_correction([50, 100]) == 1)
    for index in (2, -1, 0.5):
        with pytest.raises(ValueError, match="photon sources 0 to 1"):
            two_source.get_source_spectrum(index)


def test_in_air_head_scatter(two_source, context):
    def square(side):
        half = [-side / 2, side / 2]
        apertures = context.geometry.rectangular_field_apertures(half, half)
        return two_source.get_photon_fluence(0, 0, 1000, apertures)[0]

    sides = [20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400]
    share = [
        0.0078, 0.0168, 0.0280, 0.0404, 0.0532, 0.0772, 0.0965, 0.1250, 0.1365, 0.1419, 0.1422,
    ]  # fmt: skip
    scatter = [0.911, 0.919, 0.929, 0.942, 0.954, 0.979, 1.0, 1.033, 1.046, 1.053, 1.053]
    reference = square(100).sum()
    for side, expected_share, expected in zip(sides, share, scatter):
        phi = square(side)
        assert phi[1] / phi.sum() == pytest.approx(expected_share, abs=2e-4)
        assert phi.sum() / reference == pytest.approx(expected, abs=1.5e-3)
    np.testing.assert_allclose(
        two_source.get_photon_fluence(0, 0, 1000), [[1, 0.1325 * (1000 / 894) ** 2]], rtol=1e-12
    )
    assert two_source.get_photon_fluence([0, 1, 2], [0, 0, 0], 1000, sources=1).shape == (3, 1)
    with pytest.raises(ValueError, match="below its sources"):
        two_source.get_photon_fluence(0, 0, 100)


def test_visible_source_mass():
    geometry = BeamGeometry(1000, 460, {"mlc": 400})
    context = generic_context(geometry=geometry)
    bound = validate_source_model(two_source_data()).bind(context)
    apertures = geometry.rectangular_field_apertures([-20, 30], [-50, 50])
    assert len(apertures) == 1
    assert bound.get_visible_source_mass(0, 24, 0, 800, apertures) == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(
        bound.get_visible_source_mass(0, [0, 100], [0, 0], 800, apertures), [1, 0], atol=1e-9
    )
    mass = bound.get_visible_source_mass(0, [23, 25], [0, 0], 800, apertures)
    assert mass[0] > 0.5 > mass[1] and mass.sum() == pytest.approx(1, abs=1e-12)
    np.testing.assert_array_equal(bound.get_visible_source_mass(0, 24, 0, 800), 1)
    data = two_source_data()
    data["photonSources"]["fwhm"][0] = 0
    point = validate_source_model(data).bind(context)
    np.testing.assert_array_equal(
        point.get_visible_source_mass(0, [23, 24, 25], [0, 0, 0], 800, apertures), [1, 0.5, 0]
    )
    thin = BeamGeometry(1000, 460).rectangular_field_apertures([-10, 10], [-10, 10])
    np.testing.assert_array_equal(thin[0].planes, [460, 460])
    np.testing.assert_array_equal(thin[0].y, [-10, 10])
    full = BeamGeometry(1000, 460, head_geometry()).rectangular_field_apertures([-1, 1], [-2, 2])
    assert [(a.x is None, a.y is None) for a in full] == [(False, False), (True, False)]


def test_intensity_profile(two_source):
    intensity = two_source.model.photon_sources[0].intensity
    np.testing.assert_array_equal(
        two_source.get_source_intensity(0, intensity.radius), intensity.value
    )
    assert two_source.get_source_intensity(0, 400) == 0
    np.testing.assert_array_equal(two_source.get_source_intensity(1, [0, 300]), [1, 1])
    np.testing.assert_allclose(
        two_source.get_fluence([127.3 * 0.9, 0], [0, 0], 900), [1.269, 1], rtol=1e-12
    )
    profile = two_source.get_fluence_profile(1000, 5)
    np.testing.assert_array_equal(profile[-1], [350, 0])
    assert np.all(np.isin(intensity.radius, profile[:, 0]))
    assert np.max(np.diff(profile[:, 0])) <= 5

    table = TableIntensity(radius=[0, 100, 200], value=[1, 1.2, 0.8])
    np.testing.assert_allclose(table.evaluate([50, 250, 300, 500]), [1.1, 0.6, 0.4, 0])
    horn = HornIntensity(coefficients=-0.1, cutoff_radius=200)
    np.testing.assert_allclose(horn.evaluate([100, 200, 300, 400]), [0.9, 0.6, 0.2, 0])
    assert horn.zero_radius == pytest.approx(350)
    np.testing.assert_array_equal(evaluate_intensity(None, [0, 1000]), [1, 1])


def test_horn_and_missing_profile(context):
    horn = {"form": "horn", "coefficients": -0.1, "cutoffRadius": 200, "radius": _EMPTY}
    sources = source_list()
    sources[0]["intensity"] = horn
    bound = validate_source_model(two_source_data(photonSources=sources)).bind(context)
    assert isinstance(bound.model.photon_sources[0].intensity, HornIntensity)
    np.testing.assert_allclose(bound.get_fluence_profile(500, 10)[-1], [175, 0], atol=1e-9)
    sources[0]["intensity"] = None
    bound = validate_source_model(two_source_data(photonSources=sources)).bind(context)
    with pytest.raises(ValueError, match="no radial extent"):
        bound.get_fluence_profile(1000, 5)


def test_single_element_struct_arrays(context):
    data = two_source_data()
    data["photonSources"] = {
        "name": "primary",
        "planeDistance": 0,
        "fwhm": np.array([1.52, 1.52]),
        "weight": 1,
        "spectrum": "primary",
        "intensity": _EMPTY,
    }
    data["electronContamination"]["lateralParts"] = {
        "form": "apertureConvolution",
        "planeDistance": _EMPTY,
        "shape": _EMPTY,
        "radius": _EMPTY,
        "fwhm": 20,
        "aim": _EMPTY,
        "aimFWHM": _EMPTY,
        "weight": 1,
    }
    model = validate_source_model(data)
    assert len(model.photon_sources) == 1
    assert model.electron_contamination.lateral_parts[0].fwhm == 20
    assert model.bind(context).get_photon_fluence(0, 0, 1000).shape == (1, 1)


def test_not_inferable(models, context):
    stored = {"tacke": models["tacke"]}
    with pytest.raises(ValueError, match="cannot be inferred"):
        bind_source_model(stored, context, "twoSource")


def test_missing_spectra_are_reported_when_asked():
    bound = validate_source_model(two_source_data()).bind(generic_context(spectra={}))
    assert not bound.has_spectrum
    with pytest.raises(ValueError, match="extraFocal source .* has no photon spectrum"):
        bound.get_source_spectrum(1)
    with pytest.raises(ValueError, match="has no spectrum"):
        bound.get_electron_spectrum()


def _change(path, value):
    def apply(data):
        target = data
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return apply


@pytest.mark.parametrize(
    "change",
    [
        _change(("photonSources", "name", 0), "focal"),
        _change(("photonSources", "name", 1), "primary"),
        _change(("photonSources", "weight", 0), 0.9),
        _change(("photonSources", "fwhm", 1), -1),
        _change(("photonSources", "planeDistance", 1), -1),
        _change(("photonSources", "intensity", 0), {"form": "polynomial"}),
        _change(("photonSources", "intensity", 0, "value", 0), 1.02),
        _change(
            ("photonSources", "intensity", 0),
            {"form": "horn", "coefficients": 0.1, "cutoffRadius": 200},
        ),
        _change(
            ("photonSources", "intensity", 0),
            {"form": "table", "radius": [0, 100], "value": [1, 1]},
        ),
        _change(("electronContamination", "type"), "phaseSpace"),
        _change(("electronContamination", "lateralParts", "aim", 0), "nowhere"),
        _change(("electronContamination", "lateralParts", "form", 0), 1),
        _change(("electronContamination", "lateralParts", "weight"), [0, 0]),
        _change(("electronContamination", "particleRatio"), -1),
        _change(("electronContamination", "particleRatio"), _EMPTY),
        _change(("electronContamination", "spectrum"), 42),
        _change(("outputCorrection",), {"jawX": [50, 100], "jawY": [50, 100], "factor": [1, 1]}),
        _change(("outputCorrection",), {"fieldSize": [100, 50], "factor": [1, 1]}),
        _change(("provenance",), 42),
    ],
)
def test_invalid_two_source_parameters(change):
    data = copy.deepcopy(two_source_data())
    change(data)
    with pytest.raises(ValueError):
        validate_source_model(data)


@pytest.mark.parametrize(
    "parameters",
    [
        {"focalSpotFWHM": -1},
        {"focalSpotFWHM": [1, 2, 3]},
        {"spectrum": 42},
        {"fluence": [1, 1], "fluenceRadius": [0, 1]},
        {"fluencePlaneDistance": 100, "fluenceRadius": [1, 2], "fluence": [1, 1]},
        {"fluencePlaneDistance": 100, "fluenceRadius": [0, 1], "fluence": [0, 1]},
        {"fittedRadius": 0},
        {"fluenceType": "energy"},
        {"electronContamination": {"spectrum": "electrons"}},
        {"outputCorrection": {"jawX": [50], "jawY": [50], "factor": [1]}},
    ],
)
def test_invalid_tacke_parameters(parameters):
    with pytest.raises(ValueError):
        validate_source_model(parameters, "tacke")


def test_rejected_assignment_is_undone(models):
    model = models["tacke"].model_copy(deep=True)
    with pytest.raises(ValueError):
        model.fluence = None
    assert model == models["tacke"]


@pytest.mark.parametrize(
    "change, message",
    [
        (_change(("photonSources", "planeDistance", 1), 1200), "must lie above"),
        (_change(("photonSources", "spectrum", 0), "total"), "spectrum of the primary photons"),
        (_change(("photonSources", "spectrum", 1), "electronContamination"), "needs a photon"),
        (_change(("photonSources", "spectrum", 1), "primary"), "varies off axis"),
    ],
)
def test_two_source_binding_errors(context, change, message):
    data = two_source_data()
    change(data)
    model = validate_source_model(data)
    with pytest.raises(ValueError, match=message):
        model.bind(context)


def test_two_source_output_correction(context):
    def bind(correction):
        return validate_source_model(two_source_data(outputCorrection=correction)).bind(context)

    bound = bind({"fieldSize": [50, 100, 200], "factor": [0.98, 1, 1.01]})
    np.testing.assert_allclose(
        bound.get_output_correction([20, 75, 100, 400]), [0.98, 0.99, 1, 1.01], rtol=1e-12
    )
    np.testing.assert_allclose(
        bound.get_output_correction(50, 200), bound.get_output_correction(80), rtol=1e-12
    )
    jaws = {"jawX": [50, 100], "jawY": [50, 100, 200]}
    bound = bind({**jaws, "factor": np.array([[0.97, 0.98, 0.99], [0.99, 1, 1.02]])})
    np.testing.assert_allclose(
        bound.get_output_correction([50, 100, 75, 400], [50, 200, 150, 10]),
        [0.97, 1.02, 0.9975, 0.99],
        rtol=1e-12,
    )
    # a single jaw opening is squeezed by MATLAB files
    single = OutputCorrection.model_validate(
        {"jawX": 50.0, "jawY": np.array([50.0, 100.0]), "factor": np.array([0.9, 1.1])}
    )
    assert single.factor.shape == (1, 2)
    assert bind(single).get_output_correction(70, 75) == pytest.approx(1.0)
    assert validate_source_model(json.loads(bound.model.model_dump_json())) == bound.model


def test_radial_gaussian_blur():
    a, sigma = 5.0, 2.0
    knots = np.arange(1201) * 0.05
    q = np.arange(41) * 0.5
    phi = radial_gaussian_blur(knots, np.exp(-(knots**2) / (2 * a**2)), q, sigma)
    expected = a**2 / (a**2 + sigma**2) * np.exp(-(q**2) / (2 * (a**2 + sigma**2)))
    np.testing.assert_allclose(phi, expected, atol=1e-4)
    np.testing.assert_allclose(
        radial_gaussian_blur([0, 50], [1, 1], [0, 50, 70], 1), [1, 0.5, 0], atol=0.01
    )
    np.testing.assert_array_equal(radial_gaussian_blur([0, 10], [1, 0.5], [5, 20], 0), [0.75, 0])


@pytest.mark.parametrize("sigma", [40.0, 0.5, 0.02])
def test_blur_matches_quadrature_over_whole_table(sigma):
    knots = np.array([0.0, 3.0, 10.03, 60.0])
    values = np.array([1.0, 0.7, 0.9, 0.4])
    near_knots = (knots[:, None] + sigma * np.linspace(-10, 10, 41)).ravel()
    radius = np.concatenate([np.abs(near_knots), np.linspace(0, 70, 50)])

    nodes = np.union1d(knots, np.arange(0, knots[-1], sigma / 10))
    kernel = np.exp(-((radius[:, None] - nodes) ** 2) / (2 * sigma**2))
    kernel *= i0e(radius[:, None] * nodes / sigma**2)
    integrand = kernel * np.interp(nodes, knots, values) * nodes / sigma**2
    expected = np.sum(np.diff(nodes) * (integrand[:, 1:] + integrand[:, :-1]) / 2, axis=1)

    phi = radial_gaussian_blur(knots, values, radius.reshape(2, -1), sigma)
    np.testing.assert_allclose(phi.ravel(), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("offset", [1e-3, 1e-6, 1e-9, 1e-12])
def test_tacke_fluence_next_to_table_plane_needs_little_memory(offset):
    model = TackeSourceModel(
        focal_spot_fwhm=1, fluence_plane_distance=1000, fluence_radius=[0, 200], fluence=[1, 0]
    )
    bound = model.bind(generic_context())
    x = np.linspace(0, 210, 500)
    tracemalloc.start()
    try:
        fluence = bound.get_fluence(x, np.zeros_like(x), 1000 + offset)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100e6
    # The trapezoidal rule with 10 nodes per sigma is off by 1 / 1200 on the axis.
    np.testing.assert_allclose(fluence, np.interp(x, [0, 200], [1, 0]), atol=1e-3)


@pytest.mark.parametrize("fluence_type", ["photon", "dose"])
def test_tacke_spectrum_checks_off_axis_angle(context, fluence_type):
    model = TackeSourceModel(
        focal_spot_fwhm=1,
        fluence_plane_distance=1000,
        fluence_radius=[0, 200],
        fluence=[1, 0],
        fluence_type=fluence_type,
    )
    bound = model.bind(context)
    for angle in (-5, np.nan, [0, 5], "central"):
        with pytest.raises(ValueError, match="off-axis angle must be a scalar >= 0"):
            bound.get_binned_spectrum(angle)
    assert bound.get_binned_spectrum(5).off_axis_angle == 5
    assert bound.get_binned_spectrum(None).off_axis_angle == 0
    reference = bound.get_binned_spectrum("reference")
    np.testing.assert_array_equal(
        reference.fluence, bound.get_spectrum().get_binned_spectrum("reference").fluence
    )
