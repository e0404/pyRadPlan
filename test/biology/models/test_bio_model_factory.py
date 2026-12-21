import copy
import json
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from pydantic import ValidationError

from pyRadPlan.biology.models import (
    MKM,
    BiologicalModel,
    ConstantRBEModel,
    EmptyModel,
    HeliumMairani,
    KernelBasedLQModel,
    LinearScaling,
    TabulatedAlphaBetaModel,
    Wedenberg,
    available_bio_models,
    create_bio_model,
    get_available_models,
    get_bio_model,
)
from pyRadPlan.biology.models._factory import BIO_MODELS
from pyRadPlan.biology.tissues import LEMTissueProperties
from pyRadPlan.dij import create_dij
from pyRadPlan.plan import IonPlan, create_pln

BUILT_IN_MODELS = sorted(set(BIO_MODELS.values()), key=lambda cls: cls.model)


def test_model_parameters_and_to_dict():
    assert ConstantRBEModel().to_dict() == {"model": "constant_rbe"}
    assert ConstantRBEModel(rbe=1.0).to_dict() == {"model": "constant_rbe", "rbe": 1.0}
    assert ConstantRBEModel(rbe=1.2).parameters == {"rbe": 1.2}
    assert Wedenberg(p1=0.5).to_dict() == {"model": "WED", "p1": 0.5}
    assert KernelBasedLQModel().to_dict() == {"model": "alpha_beta_kernels"}
    assert repr(ConstantRBEModel(rbe=1.2)) == "ConstantRBEModel(rbe=1.2)"


@pytest.mark.parametrize(
    ("old", "new", "cls"),
    [
        ("kernel_based_lq", "alpha_beta_kernels", KernelBasedLQModel),
        ("LEM", "alpha_beta_kernels", KernelBasedLQModel),
        ("dose_average_alpha_beta", "alpha_beta_tables", TabulatedAlphaBetaModel),
        ("MKM", "zstar_kernels", MKM),
        ("zs_based_lq", "zstar_kernels", MKM),
        ("constRBE", "constant_rbe", ConstantRBEModel),
    ],
)
def test_old_identifiers_create_the_renamed_formalisms(old, new, cls):
    """Plans, workspaces and dijs stored with the old identifiers keep loading."""
    model = create_bio_model({"model": old})
    assert type(model) is cls
    assert model.model == new
    assert model.to_dict()["model"] == new


@pytest.mark.parametrize(
    ("identifier", "matrad"),
    [
        ("alpha_beta_kernels", "LEM"),
        ("alpha_beta_tables", "dose_average_alpha_beta"),
        ("zstar_kernels", "MKM"),
        ("constant_rbe", "constRBE"),
    ],
)
def test_matrad_names_are_unchanged(identifier, matrad):
    assert create_bio_model(identifier).to_matrad() == matrad


def test_every_registered_model_has_a_display_name_and_description():
    expected = {
        "none": "None (physical dose)",
        "constant_rbe": "Constant RBE",
        "WED": "Wedenberg (LET)",
        "MCN": "McNamara (LET)",
        "CAR": "Carabe (LET)",
        "HEL": "Mairani (LET)",
        "LSM": "Linear scaling (LET)",
        "alpha_beta_kernels": "α/β kernels",
        "alpha_beta_tables": "α/β tables + fluence spectra",
        "zstar_kernels": "z* kernels",
    }
    classes = {cls.model: cls for cls in BIO_MODELS.values()}
    for identifier, name in expected.items():
        assert classes[identifier].name == name
        assert classes[identifier].description
        assert "\n" not in classes[identifier].description


def test_tissue_properties_type_is_deprecated():
    with pytest.warns(DeprecationWarning, match="tissue_properties_type"):
        assert KernelBasedLQModel().tissue_properties_type is LEMTissueProperties


def test_model_equality():
    assert ConstantRBEModel(rbe=1.1) == ConstantRBEModel(rbe=1.1)
    assert ConstantRBEModel(rbe=1.1) != ConstantRBEModel(rbe=1.0)
    assert ConstantRBEModel() != EmptyModel()
    frags = [[1.0, 1.0], [12.0, 6.0]]
    assert TabulatedAlphaBetaModel(fragments_to_include=frags) == TabulatedAlphaBetaModel(
        fragments_to_include=np.asarray(frags)
    )


def test_create_bio_model_from_name_dict_instance():
    assert isinstance(create_bio_model("none"), EmptyModel)
    assert isinstance(create_bio_model("LEM"), KernelBasedLQModel)  # alias

    model = create_bio_model({"model": "constant_rbe", "rbe": 1.0})
    assert isinstance(model, ConstantRBEModel) and model.rbe == 1.0
    assert create_bio_model({"name": "WED", "p1": 0.5}).p1 == 0.5

    instance = Wedenberg()
    assert create_bio_model(instance) is instance


def test_create_bio_model_errors():
    with pytest.raises(ValueError, match="Unknown biological model"):
        create_bio_model("WEDD")
    with pytest.raises(ValueError, match="needs a 'model' entry"):
        create_bio_model({"rbe": 1.0})
    with pytest.raises(ValueError, match="Accepted parameters: \\['rbe'\\]"):
        create_bio_model({"model": "constant_rbe", "rbee": 1.0})
    with pytest.raises(ValueError, match="does not support radiation mode 'protons'"):
        create_bio_model("HEL", radiation_mode="protons")
    with pytest.raises(ValueError, match="Cannot create a biological model from int"):
        create_bio_model(3)


def test_get_bio_model_checks_machine_quantities():
    model = get_bio_model({"model": "WED", "p1": 0.5}, "protons", ["physical_dose", "let"])
    assert model.p1 == 0.5
    with pytest.raises(ValueError, match="Required quantities.*let"):
        get_bio_model("WED", "protons", ["physical_dose"])
    with pytest.raises(ValueError, match="does not support radiation mode"):
        get_bio_model("WED", "carbon", ["physical_dose", "let"])


def test_get_available_models_filters():
    available = get_available_models("protons", ["physical_dose"])
    assert {"none", "constant_rbe"} <= set(available)
    assert "WED" not in available
    assert "WED" in get_available_models("protons", ["physical_dose", "let"])


def test_available_bio_models_by_radiation_mode():
    names = [cls.model for cls in available_bio_models("protons")]
    assert names[0] == "none"
    assert names[1:] == sorted(names[1:])
    assert "HEL" not in names and "LEM" not in names
    assert [cls.model for cls in available_bio_models("helium")].count("HEL") == 1


def _defaults(cls):
    return {
        name: info.get_default(call_default_factory=True)
        for name, info in cls.model_fields.items()
    }


@pytest.mark.parametrize("cls", BUILT_IN_MODELS, ids=lambda cls: cls.model)
def test_default_parameters_equal_explicit_values(cls):
    default, explicit = cls(), cls(**_defaults(cls))
    assert default == explicit
    assert default.fingerprint() == explicit.fingerprint()
    assert default.parameters == {} and set(explicit.parameters) == set(cls.model_fields)


def test_default_parameters_equal_explicit_values_for_the_reported_case():
    assert ConstantRBEModel() == ConstantRBEModel(rbe=1.1)
    assert Wedenberg() == Wedenberg(p0=1.0, p1=0.434, p2=1.0, quantity_variants={})
    assert TabulatedAlphaBetaModel() == TabulatedAlphaBetaModel(
        quantity_table_name=TabulatedAlphaBetaModel.DEFAULT_QUANTITY_TABLE
    )


@pytest.mark.parametrize(
    ("model", "changed"),
    [
        (ConstantRBEModel(), ConstantRBEModel(rbe=1.2)),
        (Wedenberg(), Wedenberg(p1=0.5)),
        (Wedenberg(), Wedenberg(quantity_variants={"let": "LETd"})),
        (LinearScaling(), LinearScaling(upper_let_threshold=20.0)),
        (KernelBasedLQModel(), KernelBasedLQModel(data_model="LEM_I")),
        (MKM(), MKM(kernel_set="other")),
        (TabulatedAlphaBetaModel(), TabulatedAlphaBetaModel(fragments_to_include=[[12.0, 6.0]])),
    ],
)
def test_a_changed_parameter_changes_equality_and_fingerprint(model, changed):
    assert model != changed
    assert model.fingerprint() != changed.fingerprint()


def test_models_of_different_classes_differ():
    assert EmptyModel() != ConstantRBEModel()
    assert KernelBasedLQModel() != MKM()
    assert EmptyModel() != "none"


def test_parameters_and_to_dict_hold_only_the_explicitly_set_fields():
    model = Wedenberg(p1=0.434, quantity_variants={"let": "LETd"})
    assert model.parameters == {"quantity_variants": {"let": "LETd"}, "p1": 0.434}
    assert model.to_dict() == {"model": "WED", **model.parameters}
    assert Wedenberg().parameters == {} and Wedenberg().to_dict() == {"model": "WED"}

    model.p2 = 2.0
    assert model.parameters["p2"] == 2.0

    # The table chosen for a data model is derived, not set by the user.
    assert TabulatedAlphaBetaModel(data_model="LEM_I").parameters == {"data_model": "LEM_I"}


def test_a_data_model_selects_a_table_unless_one_is_named():
    chosen = TabulatedAlphaBetaModel(data_model="LEM_I")
    named = TabulatedAlphaBetaModel(
        data_model="LEM_I", quantity_table_name=TabulatedAlphaBetaModel.DEFAULT_QUANTITY_TABLE
    )
    assert chosen.quantity_table_name == TabulatedAlphaBetaModel.DEFAULT_QUANTITY_TABLE
    assert chosen == named and chosen.parameters != named.parameters


@pytest.mark.parametrize(
    "model",
    [
        EmptyModel(),
        ConstantRBEModel(),
        ConstantRBEModel(rbe=1.3),
        Wedenberg(p1=0.5, quantity_variants={"let": "LETd"}),
        LinearScaling(lower_let_threshold=1.0),
        KernelBasedLQModel(data_model="LEM_I"),
        MKM(kernel_set="x", quantity_variants={"zs": "z1D_saturation_corrected"}),
        TabulatedAlphaBetaModel(fragments_to_include=[[1.0, 1.0], [12.0, 6.0]]),
        TabulatedAlphaBetaModel(data_model="LEM_I"),
    ],
    ids=repr,
)
def test_factory_round_trip_of_the_specification(model):
    assert create_bio_model(model.to_dict()) == model
    assert create_bio_model(model.to_dict()).to_dict().keys() == model.to_dict().keys()
    assert create_bio_model(model) is model


def test_a_class_accepts_its_own_specification():
    model = Wedenberg(p1=0.5)
    assert Wedenberg(**model.to_dict()) == model
    assert Wedenberg.model_validate(model.to_dict()) == model
    assert Wedenberg(**model.to_dict()).parameters == {"p1": 0.5}
    assert ConstantRBEModel.model_validate({"model": "constRBE"}) == ConstantRBEModel()
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ConstantRBEModel(model="WED")
    model.p2 = 2.0
    assert model.parameters == {"p1": 0.5, "p2": 2.0}


def test_camel_case_specification_keys_are_accepted():
    model = create_bio_model({"model": "LSM", "upperLetThreshold": 20.0})
    assert model == LinearScaling(upper_let_threshold=20.0)
    assert model.parameters == {"upper_let_threshold": 20.0}


def test_parameters_are_validated_when_the_model_is_created():
    with pytest.raises(ValidationError, match="Input should be a valid number"):
        ConstantRBEModel(rbe="high")
    with pytest.raises(ValidationError, match="must be positive"):
        ConstantRBEModel(rbe=-1.0)
    with pytest.raises(ValidationError, match="valid dictionary"):
        Wedenberg(quantity_variants="LETd")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ConstantRBEModel(rbee=1.0)
    with pytest.raises(ValidationError):
        EmptyModel(rbe=1.0)
    with pytest.raises(ValueError, match="Input should be a valid number"):
        create_bio_model({"model": "constant_rbe", "rbe": "high"})

    model = ConstantRBEModel()
    with pytest.raises(ValidationError, match="must be positive"):
        model.rbe = 0.0
    assert model.rbe == 1.1
    model.rbe = 1.3
    assert model == ConstantRBEModel(rbe=1.3)


def test_empty_quantity_variants_are_no_variants():
    assert Wedenberg(quantity_variants={}).quantity_variants is None
    assert MKM(quantity_variants={}) == MKM()
    variants = {"let": "LETd"}
    model = Wedenberg(quantity_variants=variants)
    variants["let"] = "LETt"
    assert model.quantity_variants == {"let": "LETd"}


def test_fragments_are_normalised_to_a_float_array():
    model = TabulatedAlphaBetaModel(fragments_to_include=[[1, 1], [12, 6]])
    assert isinstance(model.fragments_to_include, np.ndarray)
    assert model.fragments_to_include.dtype == float
    assert TabulatedAlphaBetaModel().fragments_to_include is None
    nan_model = TabulatedAlphaBetaModel(fragments_to_include=[[np.nan, 6.0]])
    assert nan_model == TabulatedAlphaBetaModel(fragments_to_include=[[np.nan, 6.0]])


def test_missing_tables_fail_at_creation_but_loaded_tables_wait_for_first_use(monkeypatch):
    with pytest.raises(FileNotFoundError, match="stopping power table 'nope.mat'"):
        TabulatedAlphaBetaModel(sp_table_name="nope.mat")

    loaded = []
    original = TabulatedAlphaBetaModel.load_sp_table

    def counting(self):
        loaded.append(self.sp_table_name)
        return original(self)

    monkeypatch.setattr(TabulatedAlphaBetaModel, "load_sp_table", counting)
    model = TabulatedAlphaBetaModel()
    assert loaded == []
    first = model._sp_table
    assert model._sp_table is first and loaded == ["SPtable.mat"]


def test_loaded_tables_are_no_part_of_equality_fingerprint_or_serialisation():
    used, untouched = TabulatedAlphaBetaModel(), TabulatedAlphaBetaModel()
    assert used.__pydantic_private__ == {"_sp_table_cache": None, "_q_table_cache": None}

    assert used.table_alpha_x.shape == used.table_beta_x.shape
    assert used._sp_table["dE_dx"].size and used._q_table["alpha"].size
    assert used.__pydantic_private__["_sp_table_cache"] is not None

    assert used == untouched and untouched == used
    assert used.fingerprint() == untouched.fingerprint()
    assert (
        used.model_dump().keys()
        == untouched.model_dump().keys()
        == set(TabulatedAlphaBetaModel.model_fields)
    )
    assert used.to_dict() == untouched.to_dict() == {"model": "alpha_beta_tables"}
    assert "alpha" not in used.model_dump_json()

    copied = copy.deepcopy(used)
    assert copied == used and copied._q_table is not used._q_table


def test_models_are_not_hashable():
    with pytest.raises(TypeError):
        hash(ConstantRBEModel())


def test_models_survive_copy_and_pickle():
    for model in (
        ConstantRBEModel(rbe=1.3),
        Wedenberg(quantity_variants={"let": "LETd"}),
        TabulatedAlphaBetaModel(fragments_to_include=[[12.0, 6.0]]),
    ):
        for clone in (copy.deepcopy(model), model.model_copy(), pickle.loads(pickle.dumps(model))):
            assert clone == model and clone.parameters.keys() == model.parameters.keys()


def test_models_pickled_before_they_were_pydantic_models_still_load():
    legacy_state = {"_parameters": {"rbe": 1.3}, "rbe": 1.3}
    model = ConstantRBEModel.__new__(ConstantRBEModel)
    model.__setstate__(legacy_state)
    assert model == ConstantRBEModel(rbe=1.3) and model.parameters == {"rbe": 1.3}

    model = TabulatedAlphaBetaModel.__new__(TabulatedAlphaBetaModel)
    model.__setstate__({"_parameters": {}, "_sp_table": {}, "_q_table": {}})
    assert model == TabulatedAlphaBetaModel() and model._sp_table["dE_dx"].size


@pytest.mark.parametrize("cls", BUILT_IN_MODELS, ids=lambda cls: cls.model)
def test_config_model_follows_the_fields(cls):
    config = cls.config_model()
    assert config is cls.config_model()
    assert list(config.model_fields) == list(cls.model_fields)
    for name, info in cls.model_fields.items():
        assert config.model_fields[name].annotation == info.annotation
        assert config.model_fields[name].default == info.default
    assert config.model_validate({}).model_fields_set == set()


def test_config_model_does_not_run_the_model_validators():
    config = TabulatedAlphaBetaModel.config_model()
    assert config.model_validate({"sp_table_name": "nope.mat"}).sp_table_name == "nope.mat"
    assert ConstantRBEModel.config_model().model_validate({"rbe": -1.0}).rbe == -1.0


def test_custom_class_level_declarations_must_be_class_variables():
    from pydantic import PydanticUserError

    with pytest.raises(PydanticUserError, match="non-annotated attribute"):

        class _Undeclared(BiologicalModel):
            model = "extension_test_undeclared"
            possible_radiation_modes = ("protons",)
            kernel_depths = (1, 2)

            def evaluator(self, machine, voxel_params):
                raise NotImplementedError


def _plan(bio_model):
    return IonPlan(radiation_mode="protons", machine="Generic", bio_model=bio_model)


def test_plans_compare_and_fingerprint_through_their_biological_model():
    explicit = _plan({"model": "constant_rbe", "rbe": 1.1})
    for default in (_plan("constant_rbe"), _plan(ConstantRBEModel()), _plan(None)):
        assert default == explicit and default.fingerprint() == explicit.fingerprint()
    other = _plan({"model": "constant_rbe", "rbe": 1.2})
    assert other != explicit and other.fingerprint() != explicit.fingerprint()
    assert _plan("WED") != _plan({"model": "WED", "p1": 0.5})
    assert _plan("WED").fingerprint() != _plan({"model": "WED", "p1": 0.5}).fingerprint()


def test_plan_serialisation_keeps_the_specification_short():
    pln = _plan({"model": "WED", "p1": 0.5})
    assert pln.model_dump()["bio_model"] == {"model": "WED", "p1": 0.5}
    assert pln.model_dump(mode="json")["bio_model"] == {"model": "WED", "p1": 0.5}
    assert create_pln(pln.model_dump(mode="json")) == pln
    assert pln.to_matrad()["bioModel"] == "WED"
    assert pln.to_matrad()["bioModelParameters"] == {"p1": 0.5}
    assert create_pln(pln.to_matrad()) == pln


def test_plan_round_trips_array_valued_parameters_through_json():
    pln = IonPlan(
        radiation_mode="carbon",
        machine="Generic",
        bio_model={
            "model": "alpha_beta_tables",
            "fragments_to_include": [[1.0, 1.0], [12.0, 6.0]],
        },
    )
    dumped = pln.model_dump_json()
    assert create_pln(json.loads(dumped)) == pln
    legacy = pln.model_dump()
    legacy["bio_model"]["fragments_to_include"] = [[1.0, 1.0], [12.0, 6.0]]
    assert create_pln(legacy) == pln


def test_plan_validates_the_biological_model_type():
    pln = _plan("constant_rbe")
    assert isinstance(pln.bio_model, ConstantRBEModel)
    with pytest.raises(ValueError, match="Cannot create a biological model from int"):
        pln.bio_model = 3
    with pytest.raises(ValueError, match="does not support radiation mode"):
        pln.bio_model = HeliumMairani()


def _dij(bio_model):
    grid = {
        "resolution": {"x": 3.0, "y": 3.0, "z": 3.0},
        "dimensions": (4, 4, 3),
        "num_of_voxels": 48,
    }
    return create_dij(
        ct_grid=grid,
        dose_grid=grid,
        physical_dose=[[[sp.csc_array(np.ones((48, 3)))]]],
        num_of_beams=1,
        total_num_of_bixels=3,
        bixel_num=np.ones(3),
        ray_num=np.ones(3),
        beam_num=np.ones(3),
        bio_model=bio_model,
    )


def test_dijs_compare_and_fingerprint_through_their_biological_model():
    explicit = _dij({"model": "constant_rbe", "rbe": 1.1})
    for default in (_dij("constant_rbe"), _dij(ConstantRBEModel())):
        assert isinstance(default.bio_model, ConstantRBEModel)
        assert default == explicit and default.fingerprint() == explicit.fingerprint()
    other = _dij({"model": "constant_rbe", "rbe": 1.2})
    assert other != explicit and other.fingerprint() != explicit.fingerprint()
    assert other.rbe == 1.2 and _dij(None).rbe is None
    assert _dij(None) != explicit and _dij(None) == _dij(None)
    assert explicit.model_dump(mode="json")["bio_model"] == {"model": "constant_rbe", "rbe": 1.1}
