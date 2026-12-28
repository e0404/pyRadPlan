import copy
import json
import pickle
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from pyRadPlan.io import load_data, save_data
from pyRadPlan.machines import (
    BoundTackeSourceModel,
    BoundTwoSourceModel,
    FluenceSpectrumHistogram,
    HeadGeometry,
    PhotonBeamModel,
    PhotonLINAC,
    PhotonSpectrumAliRogers,
    PhotonSVDKernel,
    SourceModelContext,
    TackeSourceModel,
    find_machine_file,
    load_from_name,
    load_machine_from_mat,
    validate_machine,
)
from pyRadPlan.plan import create_pln

SPECTRUM_IDS = {"total", "primary", "extraFocal", "electronContamination"}


def _raw():
    return load_machine_from_mat(find_machine_file("photons", "Generic"))


def _legacy_raw(version=2):
    """Build the content of a machine file from before spectra and source models."""
    raw = _raw()
    for key in ("spectra", "sourceModels", "hasFlatteningFilter"):
        del raw["data"][key]
    del raw["meta"]["headGeometry"]
    raw["version"] = version
    return raw


@pytest.fixture(scope="module")
def machine():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return load_from_name("photons", "Generic")


def _two_energies():
    first = load_from_name("photons", "Generic").beam_models[6.0]
    kernel = first.pb_kernel.model_copy(update={"energy": 15.0, "m": 0.003})
    second = PhotonBeamModel(energy=15.0, pb_kernel=kernel, has_flattening_filter=False)
    return PhotonLINAC(sad=1000.0, scd=460.0, version=2, beam_models={6.0: first, 15.0: second})


def test_bundled_machine_holds_all_data(machine):
    beam_model = machine.get_beam_model(6)

    assert machine.scd == 460.0
    assert isinstance(machine.head_geometry, HeadGeometry)
    assert np.array_equal(machine.head_geometry.mlc, [357.0, 460.0])
    assert machine.head_geometry.jaws_x is None
    assert np.array_equal(machine.beam_geometry.beamlet_collimator_planes(), [357.0, 460.0])
    assert list(machine.beam_models) == [6.0]
    assert beam_model.has_flattening_filter is True
    assert isinstance(beam_model.pb_kernel, PhotonSVDKernel)
    assert set(beam_model.spectra) == SPECTRUM_IDS
    assert set(beam_model.source_models) == {"tacke", "twoSource"}


def test_pb_kernels_is_a_read_only_view(machine):
    assert machine.pb_kernels[6.0] is machine.beam_models[6.0].pb_kernel
    assert machine.get_kernel_by_index(0) is machine.pb_kernels[6.0]
    with pytest.raises(TypeError):
        machine.pb_kernels[6.0] = None
    with pytest.raises(AttributeError):
        machine.pb_kernels = None
    with pytest.raises(KeyError):
        machine.get_kernel_by_energy(15.0)


def test_get_beam_model_matches_within_tolerance(machine):
    assert machine.get_beam_model(6 + 1e-7) is machine.beam_models[6.0]
    with pytest.raises(KeyError, match="beam models for: 6"):
        machine.get_beam_model(6.001)


def test_spectra_and_source_models(machine):
    context = machine.source_model_context(6)

    assert isinstance(context, SourceModelContext)
    assert context.penumbra == 5.0
    assert np.array_equal(context.primary_fluence, machine.pb_kernels[6.0].primary_fluence)
    assert machine.get_spectrum(6) is machine.beam_models[6.0].spectra["total"]
    assert machine.get_spectrum(6, "primary").component == "primary"
    assert isinstance(machine.get_source_model(6, "tacke"), BoundTackeSourceModel)
    assert isinstance(machine.get_source_model(6, "twoSource"), BoundTwoSourceModel)
    with pytest.raises(ValueError, match="nope"):
        machine.get_spectrum(6, "nope")


def test_select_source_model(machine):
    assert machine.select_source_model(6).type == "tacke"
    assert machine.select_source_model(6, "twoSource").type == "twoSource"
    assert machine.select_source_model(6, supported=("twoSource", "tacke")).type == "twoSource"
    with pytest.raises(ValueError, match="my engine"):
        machine.select_source_model(6, "twoSource", supported=("tacke",), engine_name="my engine")


@pytest.mark.parametrize("version", [1, 2])
def test_file_without_spectra_and_source_models(machine, version):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        old = validate_machine(_legacy_raw(version))

    beam_model = old.get_beam_model(6)
    assert old.version == 2
    assert old.head_geometry is None
    assert beam_model.spectra == {} and beam_model.source_models == {}
    factor = 4.0 if version == 1 else 1.0
    assert np.array_equal(
        old.pb_kernels[6.0].kernel_data, factor * machine.pb_kernels[6.0].kernel_data
    )
    assert isinstance(old.get_spectrum(6), PhotonSpectrumAliRogers)

    bound = old.select_source_model(6)
    assert isinstance(bound, BoundTackeSourceModel)
    assert "focal_spot_fwhm" in bound.inferred and "fluence" in bound.inferred
    with pytest.raises(ValueError):
        old.get_source_model(6, "twoSource")


def test_version_1_kernels_are_rescaled_without_touching_shared_objects(machine):
    beam_model = machine.beam_models[6.0]
    before = beam_model.pb_kernel.kernel_data.copy()

    old = PhotonLINAC(sad=1000, scd=500, version=1, beam_models={6.0: beam_model})

    assert old.version == 2
    assert np.array_equal(old.pb_kernels[6.0].kernel_data, 4 * before)
    assert beam_model.pb_kernel.kernel_data is machine.pb_kernels[6.0].kernel_data
    assert np.array_equal(beam_model.pb_kernel.kernel_data, before)
    again = PhotonLINAC.model_validate(old.model_dump())
    assert np.array_equal(again.pb_kernels[6.0].kernel_data, 4 * before)


def test_legacy_energy_spectrum_becomes_total():
    raw = _legacy_raw()
    raw["data"]["energySpectrum"] = {"energy": [1.0, 2.0], "fluence": [1.0, 1.0]}

    old = validate_machine(raw)

    assert isinstance(old.get_spectrum(6), FluenceSpectrumHistogram)


def test_machine_without_kernel():
    raw = _raw()
    raw["data"] = {"energy": 6, "spectra": raw["data"]["spectra"]}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        without = validate_machine(raw)

    assert without.pb_kernels is None
    assert without.get_beam_model(6).pb_kernel is None
    assert set(without.get_beam_model(6).spectra) == SPECTRUM_IDS
    assert without.source_model_context(6).primary_fluence is None
    assert without.provided_quantities() == ["physical_dose"]
    with pytest.raises(ValueError, match="No pencil beam kernels"):
        without.get_kernel_by_index(0)
    with pytest.raises(ValueError, match="primary fluence"):
        without.get_source_model(6, "tacke")
    assert PhotonLINAC.model_validate(without.model_dump()).pb_kernels is None


@pytest.mark.parametrize("field", ["m", "betas", "kernel", "kernelPos", "primaryFluence"])
def test_incomplete_kernel_data_raises(field):
    raw = _raw()
    del raw["data"][field]

    with pytest.raises(ValidationError, match=f"missing: {field}"):
        validate_machine(raw)


def test_unknown_field_and_types_warn_and_are_skipped():
    raw = _raw()
    raw["data"]["somethingNew"] = 1
    raw["data"]["spectra"]["future"] = {"type": "futureSpectrum"}
    raw["data"]["sourceModels"]["futureModel"] = {"type": "futureModel"}

    with pytest.warns(UserWarning) as record:
        newer = validate_machine(raw)

    messages = " ".join(str(warning.message) for warning in record)
    for name in ("somethingNew", "futureSpectrum", "futureModel"):
        assert name in messages
    assert set(newer.get_beam_model(6).spectra) == SPECTRUM_IDS
    assert set(newer.get_beam_model(6).source_models) == {"tacke", "twoSource"}


@pytest.mark.parametrize(
    ("group", "name", "field", "value"),
    [
        ("spectra", "total", "electronEnergy", "high"),
        ("sourceModels", "tacke", "focalSpotFWHM", -1.0),
    ],
)
def test_invalid_data_of_a_known_type_raises(group, name, field, value):
    raw = _raw()
    raw["data"][group][name][field] = value

    with pytest.raises(ValidationError):
        validate_machine(raw)


@pytest.mark.parametrize(
    ("radiation_mode", "version"), [("photons", 1), ("photons", 2), ("protons", None)]
)
def test_input_is_not_mutated(radiation_mode, version):
    raw = load_machine_from_mat(find_machine_file(radiation_mode, "Generic"))
    if version is not None:
        raw["version"] = version
    original = pickle.dumps(raw)

    validate_machine(raw)
    validate_machine(raw)

    assert pickle.dumps(raw) == original


@pytest.mark.parametrize("by_alias", [False, True])
def test_pb_kernels_input(machine, by_alias):
    key = "pbKernels" if by_alias else "pb_kernels"
    data = {
        "sad": 1000,
        "scd": 500,
        "version": 2,
        "energies": [6.0],
        key: dict(machine.pb_kernels),
    }

    converted = PhotonLINAC.model_validate(data)

    assert converted.pb_kernels[6.0] is machine.pb_kernels[6.0]
    assert "beam_models" in converted.model_fields_set
    assert set(data) == {"sad", "scd", "version", "energies", key}


def test_pb_kernels_as_constructor_argument(machine):
    converted = PhotonLINAC(sad=1000, scd=500, version=2, pb_kernels=dict(machine.pb_kernels))
    assert np.array_equal(converted.energies, [6.0])

    raw = _raw()["data"]
    from_struct = PhotonLINAC(sad=1000, scd=500, version=2, energies=[6.0], pb_kernels=raw)
    assert np.array_equal(
        from_struct.pb_kernels[6.0].kernel_data, machine.pb_kernels[6.0].kernel_data
    )


def test_pb_kernels_and_beam_models_must_agree(machine):
    kernels = dict(machine.pb_kernels)
    models = dict(machine.beam_models)

    both = PhotonLINAC(sad=1000, scd=500, version=2, beam_models=models, pb_kernels=kernels)
    assert both.pb_kernels[6.0] is kernels[6.0]

    kernels[6.0] = kernels[6.0].model_copy(update={"m": 0.1})
    with pytest.raises(ValidationError, match="contradict"):
        PhotonLINAC(sad=1000, scd=500, beam_models=models, pb_kernels=kernels)


def test_beam_models_must_match_energies(machine):
    with pytest.raises(ValidationError, match="do not match"):
        PhotonLINAC(sad=1000, scd=500, energies=[15.0], beam_models=dict(machine.beam_models))

    changed = load_from_name("photons", "Generic")
    with pytest.raises(ValidationError, match="do not match"):
        changed.energies = np.array([6.0, 15.0])
    assert np.array_equal(changed.energies, [6.0])


def test_several_energies():
    machine = _two_energies()

    assert np.array_equal(machine.energies, [6.0, 15.0])
    assert list(machine.pb_kernels) == [6.0, 15.0]
    assert machine.get_kernel_by_index(1).m == 0.003
    assert machine.source_model_context(15).has_flattening_filter is False
    assert machine.get_spectrum(15) != machine.get_spectrum(6)
    assert machine.select_source_model(15).inferred
    restored = PhotonLINAC.model_validate_json(machine.model_dump_json())
    assert restored.beam_models == machine.beam_models


@pytest.mark.parametrize(
    "round_trip",
    [
        lambda m: PhotonLINAC.model_validate(m.model_dump()),
        lambda m: PhotonLINAC.model_validate(m.model_dump(by_alias=True)),
        lambda m: PhotonLINAC.model_validate(m.model_dump(exclude_unset=True)),
        lambda m: PhotonLINAC.model_validate_json(m.model_dump_json()),
        lambda m: PhotonLINAC.model_validate(m.model_dump(mode="json", by_alias=True)),
        lambda m: pickle.loads(pickle.dumps(m)),
        copy.deepcopy,
    ],
    ids=["python", "alias", "unset", "json", "json_alias", "pickle", "deepcopy"],
)
def test_round_trips(machine, round_trip):
    restored = round_trip(machine)
    # the default tissue properties are a list until validated, for any machine
    restored.__dict__["tissue_properties"] = machine.tissue_properties

    assert restored == machine
    assert restored.fingerprint() == machine.fingerprint()


def test_hdf5_round_trip(machine, tmp_path):
    plan = create_pln(radiation_mode="photons", machine=machine)
    path = tmp_path / "plan.h5"

    save_data({"pln": plan}, file_name=path)
    restored = load_data(path)["pln"]

    assert restored.machine == machine
    assert restored.machine.fingerprint() == machine.fingerprint()
    assert restored.to_matrad()["machine"] == "Generic"


def test_dumping_keeps_the_type_of_objects_built_in_python(machine):
    """Spectra and source models with a default type must survive exclude_unset dumps."""
    beam_model = PhotonBeamModel(
        energy=6,
        spectra={"total": PhotonSpectrumAliRogers.from_nominal_energy(6, True)},
        source_models={"tacke": TackeSourceModel()},
    )
    built = PhotonLINAC(sad=1000, scd=500, version=2, beam_models={6.0: beam_model})

    restored = PhotonLINAC.model_validate(
        json.loads(json.dumps(built.model_dump(mode="json", exclude_unset=True)))
    )

    assert restored.beam_models == built.beam_models


def test_unpickling_an_earlier_model_state(machine):
    """Pickles of versions that stored pb_kernels restore without validation."""
    state = machine.__getstate__()
    fields = dict(state["__dict__"])
    del fields["beam_models"], fields["head_geometry"]
    fields["pb_kernels"] = dict(machine.pb_kernels)
    fields_set = state["__pydantic_fields_set__"] - {"beam_models", "head_geometry"}
    old_state = {
        **state,
        "__dict__": fields,
        "__pydantic_fields_set__": fields_set | {"pb_kernels"},
    }

    restored = PhotonLINAC.__new__(PhotonLINAC)
    restored.__setstate__(old_state)

    assert restored.head_geometry is None
    assert restored.pb_kernels[6.0] is machine.pb_kernels[6.0]
    assert "beam_models" in restored.model_fields_set
    assert "pb_kernels" not in restored.model_fields_set
