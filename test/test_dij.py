import pytest
import SimpleITK as sitk
import numpy as np
import scipy.sparse as sp
from pyRadPlan.core import Grid
from pyRadPlan.dij import Dij, create_dij, validate_dij, compose_beam_dijs
from pyRadPlan.result import PlanResult

import array_api_strict
import array_api_compat


@pytest.fixture
def sample_dij_dict():
    dose_information = {
        "ct_grid": {
            "resolution": {"x": 1.5, "y": 1.5, "z": 1.5},
            "dimensions": (33, 33, 21),
            "num_of_voxels": 33 * 33 * 21,
        },
        "dose_grid": {
            "resolution": {"x": 3.0, "y": 3.0, "z": 3.0},
            "dimensions": (17, 17, 10),
            "num_of_voxels": 17 * 17 * 10,
        },
        "physical_dose": [[[sp.csc_array((17 * 17 * 10, 65), dtype=float)]]],
        "num_of_beams": 1,
        "total_num_of_bixels": 65,
        "bixel_num": np.ones(65),
        "ray_num": np.ones(65),
        "beam_num": np.ones(65),
        "alphax": np.ones((17 * 17 * 10, 1), dtype=np.float32),
        "betax": np.ones((17 * 17 * 10, 1), dtype=np.float32),
    }
    return dose_information


@pytest.fixture
def sample_dij_dict_camel():
    dose_information = {
        "ctGrid": {
            "resolution": {"x": 3.0, "y": 3.0, "z": 3.0},
            "dimensions": (17, 17, 10),
            "numOfVoxels": 17 * 17 * 10,
        },
        "doseGrid": {
            "resolution": {"x": 3.0, "y": 3.0, "z": 3.0},
            "dimensions": (17, 17, 10),
            "numOfVoxels": 17 * 17 * 10,
        },
        "physicalDose": [[[sp.csc_array((17 * 17 * 10, 65), dtype=float)]]],
        "numOfBeams": 1,
        "totalNumOfBixels": 65,
        "bixelNum": np.ones(65),
        "rayNum": np.ones(65),
        "beamNum": np.ones(65),
        "alphax": np.ones((17 * 17 * 10, 1), dtype=np.float32),
        "betax": np.ones((17 * 17 * 10, 1), dtype=np.float32),
    }
    return dose_information


def test_dij_creation_from_dict(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    assert isinstance(dij, Dij)
    assert isinstance(dij.dose_grid, Grid)
    assert isinstance(dij.ct_grid, Grid)
    assert isinstance(dij.physical_dose, np.ndarray)
    assert isinstance(dij.physical_dose.flat[0], sp.csc_array)
    assert dij.total_num_of_bixels == 65
    assert dij.num_of_voxels == 17 * 17 * 10
    assert dij.bixel_num.shape == (65,)
    assert dij.ray_num.shape == (65,)
    assert dij.beam_num.shape == (65,)


def test_dij_creation_from_camel_dict(sample_dij_dict_camel):
    dij = validate_dij(**sample_dij_dict_camel)
    assert isinstance(dij, Dij)
    assert isinstance(dij.dose_grid, Grid)
    assert isinstance(dij.ct_grid, Grid)
    assert isinstance(dij.physical_dose, np.ndarray)
    assert isinstance(dij.physical_dose.flat[0], sp.csc_array)
    assert dij.total_num_of_bixels == 65
    assert dij.num_of_voxels == 17 * 17 * 10


def test_dij_creation_invalid_physical_dose_shape(sample_dij_dict):
    sample_dij_dict["physical_dose"] = sp.csr_array((100, 4), dtype=float)  # Invalid shape
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


@pytest.mark.parametrize("shape", [(1,), (1, 1, 1), (2, 3)])
def test_dij_containers_of_any_dimension(sample_dij_dict, shape):
    container = np.empty(shape, dtype=object)
    container.flat[0] = sample_dij_dict["physical_dose"][0][0][0]
    sample_dij_dict["physical_dose"] = container
    assert create_dij(**sample_dij_dict).physical_dose.shape == shape


def test_dij_rejects_a_zero_dimensional_container(sample_dij_dict):
    container = np.empty((), dtype=object)
    container[()] = sample_dij_dict["physical_dose"][0][0][0]
    sample_dij_dict["physical_dose"] = container
    with pytest.raises(ValueError, match="at least one dimension"):
        create_dij(**sample_dij_dict)


def test_dij_creation_invalid_beam_num(sample_dij_dict):
    sample_dij_dict["beam_num"] = np.ones(5)  # Invalid shape
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


def test_dij_creation_invalid_ray_num(sample_dij_dict):
    sample_dij_dict["ray_num"] = np.ones(5)  # Invalid shape
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


def test_dij_creation_invalid_bixel_num(sample_dij_dict):
    sample_dij_dict["bixel_num"] = np.ones(5)  # Invalid shape
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


def test_dij_creation_invalid_unique_indices_in_beam_num(sample_dij_dict):
    # number_of_beams = 1
    sample_dij_dict["beam_num"][30:] = 2
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


def test_dij_creation_invalid_number_of_beams(sample_dij_dict):
    # beam_num only ones
    sample_dij_dict["num_of_beams"] = 2
    with pytest.raises(ValueError):
        create_dij(**sample_dij_dict)


def test_dij_to_matrad(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    matrad_dict = dij.to_matrad()
    assert isinstance(matrad_dict, dict)
    assert "ctGrid" in matrad_dict
    assert "doseGrid" in matrad_dict
    assert "totalNumOfBixels" in matrad_dict
    assert isinstance(matrad_dict["totalNumOfBixels"], int)
    assert isinstance(matrad_dict["ctGrid"], dict)
    assert isinstance(matrad_dict["doseGrid"], dict)
    assert matrad_dict["totalNumOfBixels"] == 65


def test_dij_primary_fluence_round_trips_through_matrad(sample_dij_dict):
    """matRad keeps the provenance it does not use; its None placeholder reads back as None."""
    dij = create_dij(**sample_dij_dict, primary_fluence="weighted")
    matrad_dict = dij.to_matrad()
    assert matrad_dict["primaryFluence"] == "weighted"
    restored = Dij.model_validate(matrad_dict, context={"from_matRad": True})
    assert restored.primary_fluence == "weighted"

    unknown = create_dij(**sample_dij_dict).to_matrad()
    assert Dij.model_validate(unknown, context={"from_matRad": True}).primary_fluence is None


def test_dij_to_matrad_from_csc_array(sample_dij_dict):
    sample_dij_dict2 = sample_dij_dict
    sample_dij_dict2["physical_dose"][0][0][0] = sp.csc_array((17 * 17 * 10, 65), dtype=float)
    dij = create_dij(**sample_dij_dict2)
    matrad_dict = dij.to_matrad()
    assert isinstance(matrad_dict, dict)
    assert isinstance(matrad_dict["physicalDose"].flat[0], sp.csc_array)


def test_dij_to_matrad_from_csc_array(sample_dij_dict):
    sample_dij_dict["physical_dose"][0][0][0] = sp.csc_array((17 * 17 * 10, 65), dtype=float)
    dij = create_dij(**sample_dij_dict)
    matrad_dict = dij.to_matrad()
    assert isinstance(matrad_dict, dict)
    assert isinstance(matrad_dict["physicalDose"].flat[0], sp.csc_matrix)


def test_dij_to_matrad_from_csr_array(sample_dij_dict):
    sample_dij_dict["physical_dose"][0][0][0] = sp.csr_array((17 * 17 * 10, 65), dtype=float)
    dij = create_dij(**sample_dij_dict)
    matrad_dict = dij.to_matrad()
    assert isinstance(matrad_dict, dict)
    assert isinstance(matrad_dict["physicalDose"].flat[0], sp.csc_matrix)


def test_create_dij_from_grids():
    ct_dict = {
        "resolution": {"x": 1, "y": 1, "z": 1},
        "dimensions": (17, 17, 10),
    }
    dose_dict = {
        "resolution": {"x": 1, "y": 1, "z": 1},
        "dimensions": (17, 17, 10),
    }
    ct_grid = Grid.model_validate(ct_dict)
    dose_grid = Grid.model_validate(dose_dict)

    sample_dij_dict = {
        "physical_dose": sp.csr_matrix((17 * 17 * 10, 65), dtype=float),
        "num_of_beams": 1,
        "total_num_of_bixels": 65,
        "bixelNum": np.ones(65),
        "rayNum": np.ones(65),
        "beamNum": np.ones(65),
    }
    create_dij(ct_grid=ct_grid, dose_grid=dose_grid, **sample_dij_dict)


def test_result_computation_physical_dose_dose_grid(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    f = np.ones((dij.total_num_of_bixels,), dtype=np.float32)
    result = dij.compute_result_dose_grid(f)
    assert isinstance(result, PlanResult)
    assert "physical_dose" in result
    assert isinstance(result.physical_dose.values, sitk.Image)
    assert result.physical_dose.values.GetSize() == dij.dose_grid.dimensions


def test_result_computation_physical_dose_ct_grid(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    f = np.ones((dij.total_num_of_bixels,), dtype=np.float32)
    result = dij.compute_result_ct_grid(f)
    assert isinstance(result, PlanResult)
    assert "physical_dose" in result.quantities
    assert isinstance(result.physical_dose.values, sitk.Image)
    assert result.physical_dose.values.GetSize() == dij.ct_grid.dimensions


def test_result_computation_let(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    f = np.zeros((dij.total_num_of_bixels,), dtype=np.float32)

    dij.let_dose = dij.physical_dose

    result = dij.compute_result_dose_grid(f)

    assert isinstance(result, PlanResult)
    assert "let" in result
    assert "physical_dose" in result
    assert isinstance(result.let.values, sitk.Image)
    assert isinstance(result.physical_dose.values, sitk.Image)
    assert result.let.values.GetSize() == dij.dose_grid.dimensions
    assert result.physical_dose.values.GetSize() == dij.dose_grid.dimensions

    with pytest.raises(ValueError):
        dij.physical_dose = None
        dij.compute_result_dose_grid(f)


def test_result_computation_biodose(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    f = np.zeros((dij.total_num_of_bixels,), dtype=np.float32)

    dij.alpha_dose = dij.physical_dose
    dij.sqrt_beta_dose = dij.physical_dose

    result = dij.compute_result_dose_grid(f)

    assert isinstance(result, PlanResult)
    assert "effect" in result
    assert "physical_dose" in result
    assert isinstance(result.effect.values, sitk.Image)
    assert isinstance(result.physical_dose.values, sitk.Image)
    assert result.effect.values.GetSize() == dij.dose_grid.dimensions
    assert result.physical_dose.values.GetSize() == dij.dose_grid.dimensions


def test_compose_beam_dijs(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    composed_dij = compose_beam_dijs([dij, dij])
    assert isinstance(composed_dij, Dij)
    assert composed_dij.num_of_beams == 2 * dij.num_of_beams
    assert composed_dij.total_num_of_bixels == 2 * dij.total_num_of_bixels
    assert composed_dij.beam_num.shape == (2 * dij.total_num_of_bixels,)
    assert composed_dij.ray_num.shape == (2 * dij.total_num_of_bixels,)
    assert composed_dij.bixel_num.shape == (2 * dij.total_num_of_bixels,)
    assert composed_dij.dose_grid == dij.dose_grid
    assert composed_dij.ct_grid == dij.ct_grid


def test_to_namespace_keepsparse(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    dij = dij.to_namespace(array_api_strict)
    for q in dij.quantities:
        q_container = getattr(dij, q)
        if q_container is not None:
            for i in range(q_container.size):
                assert isinstance(q_container.flat[i], sp.sparray)


def test_to_namespace_nosparse(sample_dij_dict):
    dij = create_dij(**sample_dij_dict)
    dij = dij.to_namespace(array_api_strict, keep_sparse_compat=False)
    for q in dij.quantities:
        q_container = getattr(dij, q)
        if q_container is not None:
            for i in range(q_container.size):
                assert array_api_compat.is_array_api_strict_namespace(
                    q_container.flat[i].__array_namespace__()
                )


@pytest.fixture
def sample_dij_shared_indices():
    """Dij whose physical_dose and let_dose share the same indices/indptr arrays."""
    n_vox = 17 * 17 * 10
    n_bix = 65

    rng = np.random.default_rng(42)
    nnz = 30

    data_phys = rng.random(nnz).astype(np.float32)
    data_let = rng.random(nnz).astype(np.float32)

    indices_input = np.arange(nnz, dtype=np.int32)
    indptr_input = np.zeros(n_bix + 1, dtype=np.int32)
    indptr_input[1 : nnz + 1] = np.arange(1, nnz + 1, dtype=np.int32)
    indptr_input[nnz + 1 :] = nnz

    phys = sp.csc_array((data_phys, indices_input, indptr_input), shape=(n_vox, n_bix))

    let_ = phys.copy()
    let_.data = data_let.copy()
    let_.indices = phys.indices
    let_.indptr = phys.indptr

    return (
        create_dij(
            ct_grid={"resolution": {"x": 1.5, "y": 1.5, "z": 1.5}, "dimensions": (33, 33, 21)},
            dose_grid={"resolution": {"x": 3.0, "y": 3.0, "z": 3.0}, "dimensions": (17, 17, 10)},
            physical_dose=[[[phys]]],
            let_dose=[[[let_]]],
            num_of_beams=1,
            bixel_num=np.ones(n_bix),
            ray_num=np.ones(n_bix),
            beam_num=np.ones(n_bix),
        ),
        data_phys,
        data_let,
        phys.indices.copy(),
    )


def test_to_namespace_shared_indices_values_correct(sample_dij_shared_indices):
    """Both quantities must have the correct values after shared-index conversion."""
    dij, data_phys, data_let, shared_indices = sample_dij_shared_indices

    dij_out = dij.to_namespace(array_api_strict)

    phys_out = dij_out.physical_dose.flat[0]
    let_out = dij_out.let_dose.flat[0]

    assert isinstance(phys_out, sp.csc_array)
    assert isinstance(let_out, sp.csc_array)

    np.testing.assert_array_equal(phys_out.data, data_phys)
    np.testing.assert_array_equal(let_out.data, data_let)
    np.testing.assert_array_equal(phys_out.indices, shared_indices)
    np.testing.assert_array_equal(let_out.indices, shared_indices)
    # check for shared memory
    assert phys_out.indices.ctypes.data == let_out.indices.ctypes.data


def test_to_namespace_shared_indices_jax(sample_dij_shared_indices):
    """Shared-index CSC matrices are rebuilt as JAX sparse arrays."""
    jnp = pytest.importorskip("jax.numpy")
    jsparse = pytest.importorskip("jax.experimental.sparse")

    dij, data_phys, data_let, _ = sample_dij_shared_indices

    dij_out = dij.to_namespace(jnp)

    for out, ref, data in (
        (dij_out.physical_dose.flat[0], dij.physical_dose.flat[0], data_phys),
        (dij_out.let_dose.flat[0], dij.let_dose.flat[0], data_let),
    ):
        assert isinstance(out, jsparse.CSC)
        np.testing.assert_array_equal(np.asarray(out.data), data)
        np.testing.assert_array_equal(np.asarray(out.todense()), ref.toarray())
