import pytest

from pyRadPlan.optimization.objectives import (
    DoseUniformity,
    SquaredDeviation,
    SquaredMimicking,
    SquaredOverdosing,
    SquaredUnderdosing,
    EUD,
    MeanDose,
    MinDVH,
    MaxDVH,
    NTCPPOLO,
    HellingerPOLO,
    LogSumExpConvPOLO,
    HellingerConvPOLO,
    get_available_objectives,
    get_objective,
)

import array_api_strict as xp
import numpy as np
import SimpleITK as sitk
from pyRadPlan.core import Grid, xp_utils


def test_objective_availability():
    available_objectives = get_available_objectives()
    assert "Dose Uniformity" in available_objectives
    assert "Squared Deviation" in available_objectives
    assert "Squared Overdosing" in available_objectives
    assert "Squared Underdosing" in available_objectives
    assert "EUD" in available_objectives
    assert "Mean Dose" in available_objectives
    assert "Min DVH" in available_objectives
    assert "Max DVH" in available_objectives
    assert "NTCP POLO" in available_objectives
    assert "Hellinger POLO" in available_objectives
    assert "LogSumExp ConvPOLO" in available_objectives
    assert "Hellinger ConvPOLO" in available_objectives


def test_get_objective_str():
    dose_uni = get_objective("Dose Uniformity")
    assert isinstance(dose_uni, DoseUniformity)


def test_get_objective_dict():
    dose_uni = get_objective({"name": "Dose Uniformity", "priority": 10.0})
    assert isinstance(dose_uni, DoseUniformity)
    assert dose_uni.priority == 10.0


def test_get_objective_instance():
    dose_uni = DoseUniformity(priority=10.0)
    dose_uni2 = get_objective(dose_uni)
    assert dose_uni == dose_uni2


def test_get_objective_from_matrad_tg119(tg119_raw):
    _, cst = tg119_raw

    obj_mat_1 = cst[0][5]
    obj = get_objective(obj_mat_1)
    obj_mat_2 = cst[1][5]
    obj2 = get_objective(obj_mat_2)

    assert isinstance(obj, SquaredOverdosing)
    assert obj.priority == obj_mat_1["penalty"]
    assert obj.d_max == obj_mat_1["parameters"]

    assert isinstance(obj2, SquaredDeviation)
    assert obj2.priority == obj_mat_2["penalty"]
    assert obj2.d_ref == obj_mat_2["parameters"]


def test_get_objective_matrad_dict_not_mutated():
    """Validating a matRad objective struct must not consume its ``parameters``."""
    desc = {
        "className": "DoseObjectives.matRad_SquaredOverdosing",
        "parameters": [30.0],
        "penalty": 100.0,
    }
    first = get_objective(desc)
    second = get_objective(desc)  # must not raise
    assert isinstance(first, SquaredOverdosing) and isinstance(second, SquaredOverdosing)
    assert first.priority == second.priority == 100.0
    assert first.d_max == second.d_max == 30.0
    assert desc["parameters"] == [30.0]  # caller's input untouched


def test_get_objective_matrad_eud_without_f_diff():
    """The matRad EUD stores only ``EUD^{ref}`` and ``k``; ``f_diff`` keeps its default."""
    obj = get_objective(
        {"className": "DoseObjectives.matRad_EUD", "parameters": [0, 5], "penalty": 100}
    )
    assert isinstance(obj, EUD)
    assert obj.eud_ref == 0.0
    assert obj.k == 5.0
    assert obj.f_diff == "quadratic"
    assert obj.priority == 100.0


@pytest.mark.parametrize(
    "f_diff, expected",
    [(1, "linear"), (2.0, "quadratic"), (np.uint8(2), "quadratic"), ("Linear", "linear")],
)
def test_get_objective_matrad_choice_parameter(f_diff, expected):
    """Choice parameters are stored by matRad as one-based indices into their options."""
    obj = get_objective(
        {"className": "DoseObjectives.matRad_MeanDose", "parameters": [0, f_diff], "penalty": 1}
    )
    assert obj.f_diff == expected


@pytest.mark.parametrize(
    "params, d_ref, f_diff",
    [
        ([-5.0, 1], 0.0, "linear"),
        ([2.0, 3], 2.0, "quadratic"),
        ([2.0, 1.5], 2.0, "quadratic"),
        ([2.0, "cubic"], 2.0, "quadratic"),
        (["abc", 1], 0.0, "linear"),
    ],
)
def test_get_objective_matrad_invalid_parameter_uses_default(params, d_ref, f_diff, caplog):
    """An invalid matRad parameter value falls back to the field default with a warning."""
    obj = get_objective(
        {"className": "DoseObjectives.matRad_MeanDose", "parameters": params, "penalty": 1}
    )
    assert (obj.d_ref, obj.f_diff) == (d_ref, f_diff)
    assert "invalid value" in caplog.text


@pytest.mark.parametrize("f_diff, index", [("linear", 1), ("quadratic", 2)])
def test_to_matrad_choice_parameter_roundtrip(f_diff, index):
    """Choice parameters export as matRad indices and import back unchanged."""
    obj = MeanDose(d_ref=1.0, f_diff=f_diff)
    exported = obj.to_matrad()
    assert exported["parameters"] == [1.0, index]
    assert get_objective(exported).f_diff == f_diff


def test_get_objective_numpy_struct_scalar():
    """A scipy-loaded numpy structured scalar validates like a dict."""
    desc = np.array(
        [("DoseObjectives.matRad_SquaredOverdosing", 30.0, 100.0)],
        dtype=[("className", "O"), ("parameters", "O"), ("penalty", "O")],
    )[0]
    obj = get_objective({name: desc[name] for name in desc.dtype.names})
    assert isinstance(obj, SquaredOverdosing)
    assert obj.priority == 100.0


def test_DoseUniformity_constructor():
    doseUni = DoseUniformity()
    assert doseUni.name == "Dose Uniformity"
    assert doseUni.parameters == []
    assert doseUni.priority == 1.0


def test_DoseUniformity_compute_objective():
    doseUni = DoseUniformity()

    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    assert xp.abs(doseUni.compute_objective(dose) - 1) <= xp.finfo(xp.float32).eps


def test_DoseUniformity_compute_gradient():
    doseUni = DoseUniformity()
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    grad_expected = 1 / 2 * xp.asarray([-1, 0, 1], dtype=xp.float32)
    assert xp.all((doseUni.compute_gradient(dose) - grad_expected) <= xp.finfo(xp.float32).eps)


def test_SquaredDeviation_constructor():
    sq_dev = SquaredDeviation(d_ref=2, priority=100)
    assert sq_dev.parameters == [2.0]
    assert sq_dev.name == "Squared Deviation"
    assert sq_dev.d_ref == 2.0
    assert sq_dev.priority == 100.0


def test_SquaredDeviation_compute_objective():
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    sq_dev = SquaredDeviation(d_ref=2.0)
    assert sq_dev.compute_objective(dose) == 2 / 3


def test_SquaredDeviation_compute_gradient():
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    sq_dev = SquaredDeviation(d_ref=2.0)
    grad_expected = 2 / 3 * xp.asarray([-1, 0, 1], dtype=xp.float32)
    assert xp.all(sq_dev.compute_gradient(dose) == grad_expected)


def test_SquaredMimicking_image():
    image = sitk.GetImageFromArray(xp.full((5, 5, 5), 60.0))
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetSpacing((1.0, 1.0, 1.0))
    sq_mimic = SquaredMimicking(d_ref=image)
    assert isinstance(sq_mimic, SquaredMimicking)
    assert isinstance(sq_mimic.d_ref, sitk.Image)


def test_SquaredMimicking_array():
    array = xp.full((5, 5, 5), 60.0)
    grid = Grid(
        resolution={"x": 3.0, "y": 3.0, "z": 3.0}, dimensions=(5, 5, 5), origin=[0.0, 0.0, 0.0]
    )
    sq_mimic = SquaredMimicking(d_ref=(array, grid))
    assert isinstance(sq_mimic, SquaredMimicking)
    assert isinstance(sq_mimic.d_ref, tuple)
    assert isinstance(sq_mimic.d_ref[0], xp._array_object.Array)
    assert isinstance(sq_mimic.d_ref[1], Grid)


def test_SquaredMimicking_compute_objective():
    sq_mimic = SquaredMimicking()
    sq_mimic._resampled_image_reference_cache["d_ref"] = xp.full(8, 60.0)
    dose = xp.full(8, 60.0)
    assert float(sq_mimic.compute_objective(dose)) == 0.0


def test_SquaredMimicking_cache():
    array = xp.full((2, 2, 2), 60.0)
    grid = Grid(
        resolution={"x": 3.0, "y": 3.0, "z": 3.0}, dimensions=(2, 2, 2), origin=[0.0, 0.0, 0.0]
    )
    sq_mimic = SquaredMimicking(d_ref=(array, grid))
    sq_mimic.preprocess_image_reference_parameters(target_grid=grid, index_list=xp.arange(8))
    assert sq_mimic._resampled_image_reference_cache["d_ref"].shape == (8,)
    assert np.allclose(
        xp_utils.to_numpy(sq_mimic._resampled_image_reference_cache["d_ref"]),
        np.full(8, 60.0),
        atol=1e-10,
    )


def _preprocessed_mimicking():
    """SquaredMimicking whose cache was built with numpy, as in the planning problem."""
    image = sitk.Image(4, 4, 4, sitk.sitkFloat32)
    image += 2.0
    sq_mimic = SquaredMimicking(d_ref=image)
    sq_mimic.preprocess_image_reference_parameters(
        target_grid=Grid.from_sitk_image(image), index_list=np.arange(8)
    )
    assert isinstance(sq_mimic._resampled_image_reference_cache["d_ref"], np.ndarray)
    return sq_mimic


def test_SquaredMimicking_values_from_other_namespace():
    # the optimization backend (values) may differ from the numpy-built cache
    sq_mimic = _preprocessed_mimicking()
    dose = xp.full(8, 2.0, dtype=xp.float64)
    assert float(sq_mimic.compute_objective(dose)) == 0.0
    grad = sq_mimic.compute_gradient(dose)
    assert isinstance(grad, type(dose))


@pytest.mark.parametrize("backend", ["torch", "cupy"])
def test_SquaredMimicking_values_from_gpu_backends(backend):
    xpb = pytest.importorskip(backend)
    sq_mimic = _preprocessed_mimicking()
    dose = xpb.full((8,), 2.0)
    assert float(sq_mimic.compute_objective(dose)) == 0.0
    grad = sq_mimic.compute_gradient(dose)
    assert isinstance(grad, type(dose))


def test_SquaredOverdosing_constructor():
    sq_over = SquaredOverdosing(d_max=2, priority=100)
    assert sq_over.parameter_names == ["d_max"]
    # assert sq_over.parameter_types == ["dose"]
    assert sq_over.parameters == [2.0]
    assert sq_over.d_max == 2.0
    assert sq_over.priority == 100.0


def test_SquaredOverdosing_compute_objective():
    sq_over = SquaredOverdosing(d_max=2.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    assert sq_over.compute_objective(dose) == 1 / 3


def test_SquaredOverdosing_compute_gradient():
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    sq_over = SquaredOverdosing(d_max=2)
    grad_expected = 2 / 3 * xp.asarray([0, 0, 1], dtype=xp.float32)
    assert xp.all(sq_over.compute_gradient(dose) == grad_expected)


def test_SquaredUnderdosing_constructor():
    sq_under = SquaredUnderdosing(d_min=2, priority=100)
    assert sq_under.name == "Squared Underdosing"
    assert sq_under.parameter_names == ["d_min"]
    # assert sq_under.parameter_types == ["dose"]
    assert sq_under.parameters == [2.0]
    assert sq_under.d_min == 2.0
    assert sq_under.priority == 100.0


def test_SquaredUnderdosing_compute_objective():
    sq_under = SquaredUnderdosing(d_min=2.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    assert sq_under.compute_objective(dose) == 1.0 / 3.0


def test_SquaredUnderdosing_compute_gradient():
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    sq_under = SquaredUnderdosing(d_min=2.0)
    grad_expected = 2 / 3 * xp.asarray([-1, 0, 0], dtype=xp.float32)
    assert xp.all(sq_under.compute_gradient(dose) == grad_expected)


def test_EUD_constructor():
    eud = EUD(k=3, eud_ref=0.0, priority=100)
    assert eud.name == "EUD"
    assert eud.parameter_names == ["eud_ref", "k", "f_diff"]
    assert eud.parameter_types == ["reference", "numeric", ["linear", "quadratic"]]
    assert eud.parameters == [0.0, 3.0, "quadratic"]
    assert eud.priority == 100.0


def test_EUD_compute_objective():
    eud = EUD(k=3, EUD_ref=0.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    assert (eud.compute_objective(dose) - (1 / 3 * (1 + 2 ** (1 / 3) + 3 ** (1 / 3))) ** 6) < 1e-10

    eud.f_diff = "linear"
    assert (eud.compute_objective(dose) - (1 / 3 * (1 + 2 ** (1 / 3) + 3 ** (1 / 3))) ** 3) < 1e-10


def test_EUD_compute_gradient():
    eud_obj = EUD(k=3, EUD_ref=0.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    d_eud = (
        (1 + 2 ** (1 / 3) + 3 ** (1 / 3)) ** 2
        * xp.asarray([1, 2, 3], dtype=xp.float32) ** (-2 / 3)
        * 1
        / 3**3
    )
    eud = (1 / 3 * (1 + 2 ** (1 / 3) + 3 ** (1 / 3))) ** 3
    grad_expected = 2 * (eud - 0) * d_eud
    assert xp.all((eud_obj.compute_gradient(dose) - grad_expected) < 1e-10)

    eud_obj.f_diff = "linear"
    grad_expected = xp.sign(xp.asarray(eud - 0.0, dtype=xp.float32)) * d_eud
    assert xp.all((eud_obj.compute_gradient(dose) - grad_expected) < 1e-10)


def test_MeanDose_constructor():
    mean_dose = MeanDose(d_ref=2, priority=100)
    assert mean_dose.name == "Mean Dose"
    assert mean_dose.parameter_names == ["d_ref", "f_diff"]
    assert mean_dose.parameter_types == ["reference", ["linear", "quadratic"]]
    assert mean_dose.parameters == [2.0, "quadratic"]
    assert mean_dose.d_ref == 2.0
    assert mean_dose.f_diff == "quadratic"
    assert mean_dose.priority == 100.0


def test_MeanDose_compute_objective():
    mean_dose = MeanDose(d_ref=2.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    assert mean_dose.compute_objective(dose) == 0
    mean_dose.f_diff = "linear"
    mean_dose.d_ref = 1.0
    assert mean_dose.compute_objective(dose) == 1


def test_MeanDose_compute_gradient():
    mean_dose = MeanDose(d_ref=2.0)
    dose = xp.asarray([1, 2, 3], dtype=xp.float32)
    grad_expected = xp.zeros(3)
    assert xp.all(mean_dose.compute_gradient(dose) == grad_expected)

    mean_dose.f_diff = "linear"
    mean_dose.d_ref = 1.0
    grad_expected = xp.full(3, 1 / 3, dtype=xp.float32)
    assert xp.all(mean_dose.compute_gradient(dose) == grad_expected)


def test_MinDVH_constructor():
    min_dvh = MinDVH(d=2, v_min=3, priority=100)
    assert min_dvh.name == "Min DVH"
    assert min_dvh.parameter_names == ["d", "v_min"]
    assert min_dvh.parameter_types == ["reference", "relative_volume"]
    assert min_dvh.d == 2.0
    assert min_dvh.v_min == 3.0
    assert min_dvh.priority == 100.0
    assert min_dvh.parameters == [2.0, 3.0]


def test_MinDVH_compute_objective():
    min_dvh = MinDVH(d=30.0, v_min=95)
    dose = xp.ones(100)
    dose_2 = xp.ones(100) * 50
    assert min_dvh.compute_objective(dose) == 841
    assert min_dvh.compute_objective(dose_2) == 0


def test_MinDVH_compute_gradient():
    min_dvh = MinDVH(d=30.0, v_min=95)
    dose = xp.ones(100)
    dose_2 = xp.ones(100) * 50
    grad_expected = xp.ones(100) * -0.58
    grad_expected2 = xp.zeros(100)
    assert xp.all(min_dvh.compute_gradient(dose) == grad_expected)
    assert xp.all(min_dvh.compute_gradient(dose_2) == grad_expected2)


def test_MaxDVH_constructor():
    max_dvh = MaxDVH(d=30.0, v_max=50, priority=100)
    assert max_dvh.name == "Max DVH"
    assert max_dvh.parameter_names == ["d", "v_max"]
    assert max_dvh.parameter_types == ["reference", "relative_volume"]
    assert max_dvh.d == 30.0
    assert max_dvh.v_max == 50.0
    assert max_dvh.priority == 100.0
    assert max_dvh.parameters == [30.0, 50.0]


def test_MaxDVH_compute_objective():
    max_dvh = MaxDVH(d=30.0, v_max=50)
    dose = xp.ones(100)
    dose_2 = xp.ones(100) * 50
    assert max_dvh.compute_objective(dose) == 0
    assert max_dvh.compute_objective(dose_2) == 400


def test_MaxDVH_compute_gradient():
    max_dvh = MaxDVH(d=30.0, v_max=50)
    dose = xp.ones(100)
    dose_2 = xp.ones(100) * 50
    grad_expected = xp.zeros(100)
    grad_expected2 = xp.ones(100) * 0.4
    assert xp.all(max_dvh.compute_gradient(dose) == grad_expected)
    assert xp.all(max_dvh.compute_gradient(dose_2) == grad_expected2)


@pytest.mark.skipif(not xp_utils.cupy_available(), reason="CuPy / CUDA is not available.")
@pytest.mark.parametrize(
    "objective",
    [
        SquaredDeviation(d_ref=1.0),
        SquaredOverdosing(d_max=0.5),
        SquaredUnderdosing(d_min=1.5),
        MeanDose(),
        EUD(),
        MinDVH(),
        MaxDVH(),
        DoseUniformity(),
    ],
    ids=lambda obj: obj.name,
)
def test_objectives_keep_float32_on_cupy(objective):
    """cupy promotes ``float32 / <large int>`` to float64 (NumPy does not); normalize by floats."""
    import cupy as cp

    values = cp.linspace(0.0, 2.0, 200_000, dtype=cp.float32)
    assert objective.compute_objective(values).dtype == cp.float32
    assert objective.compute_gradient(values).dtype == cp.float32


@pytest.mark.skipif(not xp_utils.cupy_available(), reason="CuPy / CUDA is not available.")
def test_variance_keeps_float32_on_cupy():
    import cupy as cp

    from pyRadPlan.optimization.objectives import Variance

    values = cp.stack([cp.linspace(0.0, 2.0, 200_000, dtype=cp.float32) * s for s in (1, 2, 3)])
    assert Variance().compute_objective(values).dtype == cp.float32
    assert Variance().compute_gradient(values).dtype == cp.float32


@pytest.mark.parametrize("dtype", [xp.float32, xp.float64])
def test_SquaredOverdosing_value_gradient_and_dtype(dtype):
    dose = xp.asarray([10.0, 30.0, 35.0, 50.0], dtype=dtype)
    obj = SquaredOverdosing(d_max=30.0)

    value = obj.compute_objective(dose)
    gradient = obj.compute_gradient(dose)

    assert value.dtype == dtype
    assert gradient.dtype == dtype
    assert float(value) == pytest.approx((25.0 + 400.0) / 4)
    np.testing.assert_allclose(np.asarray(gradient), [0.0, 0.0, 2.5, 10.0])


@pytest.mark.parametrize("dtype", [xp.float32, xp.float64])
def test_SquaredUnderdosing_value_gradient_and_dtype(dtype):
    dose = xp.asarray([10.0, 55.0, 60.0, 80.0], dtype=dtype)
    obj = SquaredUnderdosing(d_min=60.0)

    value = obj.compute_objective(dose)
    gradient = obj.compute_gradient(dose)

    assert value.dtype == dtype
    assert gradient.dtype == dtype
    assert float(value) == pytest.approx((2500.0 + 25.0) / 4)
    np.testing.assert_allclose(np.asarray(gradient), [-25.0, -2.5, 0.0, 0.0])


def test_polo_objectives():
    vals = np.array([0.1, 0.2, 0.05], dtype=np.float64)

    # NTCPPOLO
    ntcp_obj = NTCPPOLO()
    assert ntcp_obj.quantity == "polo"
    res_ntcp = ntcp_obj.compute_objective(vals)
    grad_ntcp = ntcp_obj.compute_gradient(vals)
    assert np.isclose(res_ntcp, 0.316)
    assert np.allclose(grad_ntcp, [0.76, 0.855, 0.72])

    # HellingerPOLO
    h_obj = HellingerPOLO()
    assert h_obj.quantity == "polo"
    assert h_obj.compute_objective(vals) == np.sum(vals)
    assert np.all(h_obj.compute_gradient(vals) == 1.0)

    # LogSumExpConvPOLO
    lse_obj = LogSumExpConvPOLO()
    assert lse_obj.quantity == "linear_polo"
    assert np.isscalar(lse_obj.compute_objective(vals))

    # HellingerConvPOLO
    # HellingerConvPOLO: the sum of eta without the model's intercept of -26.3 per voxel
    hconv_obj = HellingerConvPOLO()
    assert hconv_obj.quantity == "linear_polo"
    assert np.isclose(hconv_obj.compute_objective(vals), np.sum(vals) + 3 * 26.3)
    assert np.all(hconv_obj.compute_gradient(vals) == 1.0)
    # Voxels outside the dose domain (-inf) add nothing, the intercept included.
    eta = np.array([-26.3, -25.3, -np.inf], dtype=np.float32)
    assert np.isclose(hconv_obj.compute_objective(eta), 1.0)


def test_polo_objectives_dose_threshold_defaults():
    # Objectives on the probability keep the 2 Gy filter of Ortkamp et al.; those on the
    # linear predictor drop it, since it makes them discontinuous in the fluence.
    for objective_cls, default in [
        (NTCPPOLO, 2.0),
        (HellingerPOLO, 2.0),
        (LogSumExpConvPOLO, 0.0),
        (HellingerConvPOLO, 0.0),
    ]:
        assert objective_cls().dose_threshold == default
        assert objective_cls(dose_threshold=1.0).dose_threshold == 1.0
        assert "dose_threshold" in objective_cls.quantity_params
        assert objective_cls().parameter_names == ["risk_voi_name", "dose_threshold"]
        assert objective_cls().parameter_types == ["voi_reference", "numeric"]
        with pytest.raises(ValueError):
            objective_cls(dose_threshold=-1.0)

    # A course dose threshold of the model, not a reference dose of the objective: the
    # conversion of total-dose objectives to dose per fraction must leave it alone.
    assert NTCPPOLO().normalize_to_fraction_num(30).dose_threshold == 2.0


def test_logsumexp_convpolo_without_voxels_in_domain():
    # Only reachable with dose_threshold > 0, where LinearPOLO marks excluded voxels as -inf.
    lse = LogSumExpConvPOLO(dose_threshold=2.0)
    vals = np.full(3, -np.inf)
    assert lse.compute_objective(vals) == 0.0
    assert np.all(lse.compute_gradient(vals) == 0.0)

    mixed = np.array([-np.inf, -25.0, -26.0])
    assert np.isclose(lse.compute_objective(mixed), np.log(np.exp(-25.0) + np.exp(-26.0)))
    grad = lse.compute_gradient(mixed)
    assert grad[0] == 0.0 and np.isclose(grad.sum(), 1.0)


def test_polo_objectives_custom_quantity_preservation():
    from pyRadPlan.optimization.objectives import Objective, SquaredDeviation

    sq_dev = SquaredDeviation()
    assert sq_dev.quantity == Objective.model_fields["quantity"].default  # "physical_dose"

    ntcp = NTCPPOLO()
    assert ntcp.quantity != Objective.model_fields["quantity"].default  # "polo" != "physical_dose"
    assert ntcp.quantity == "polo"

    lse = LogSumExpConvPOLO()
    assert (
        lse.quantity != Objective.model_fields["quantity"].default
    )  # "linear_polo" != "physical_dose"
    assert lse.quantity == "linear_polo"


def test_objective_quantity_compatibility():
    from pydantic import ValidationError

    from pyRadPlan.optimization.objectives import HellingerConvPOLO, SquaredDeviation

    generic = SquaredDeviation.compatible_quantities()
    assert "physical_dose" in generic and "rbe_x_dose" in generic
    assert "polo" not in generic and "linear_polo" not in generic
    assert NTCPPOLO.compatible_quantities() == ["polo"]
    assert HellingerConvPOLO.compatible_quantities() == ["linear_polo"]
    assert not SquaredDeviation.accepts_quantity("nope")

    # The POLO quantities need a risk structure, which only the POLO objectives forward.
    with pytest.raises(ValidationError, match="needs \\['risk_voi_name'\\]"):
        SquaredDeviation(quantity="polo")
    with pytest.raises(ValidationError, match="defined on \\['polo'\\] only"):
        NTCPPOLO(quantity="physical_dose")
    with pytest.raises(ValidationError, match="defined on \\['polo'\\] only"):
        NTCPPOLO(quantity="linear_polo")
    assert NTCPPOLO(quantity="polo").quantity == "polo"
    assert SquaredDeviation(quantity="rbe_x_dose").quantity == "rbe_x_dose"


def test_objectives_created_in_code_are_registered_but_not_selectable():
    from pyRadPlan.optimization.objectives import Objective, get_objectives_union

    created_in_code = {"Outcome Model", "Outcome LR", "Outcome scikit-learn"}
    available = get_available_objectives()
    selectable = get_available_objectives(selectable_only=True)
    assert Objective.selectable is True
    assert created_in_code <= set(available)
    assert set(available) - set(selectable) == created_in_code
    assert all(not available[name].selectable for name in created_in_code)

    def names(union):
        return {cls.model_fields["name"].default for cls in union.__args__[0].__args__}

    assert names(get_objectives_union()) == set(available)
    assert names(get_objectives_union(selectable_only=True)) == set(selectable)
    llm = names(get_objectives_union(exclude_image_references=True, selectable_only=True))
    assert llm == set(selectable) - {"Squared Mimicking"}


def test_llm_output_schema_leaves_out_objectives_created_in_code():
    agents = pytest.importorskip("pyRadPlan.ai.agents._cst_agents")

    schema = str(agents._create_output_model(("PTV",)).model_json_schema())
    assert "Squared Deviation" in schema
    assert "Outcome" not in schema
