import copy
import datetime
import enum
import pathlib
import subprocess
import sys

import pytest

from typing import Any
import numpy as np
from numpydantic import NDArray
import array_api_strict as xp
import scipy.sparse as sp
import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, PrivateAttr

from pyRadPlan.core import PyRadPlanBaseModel, fingerprint_values
from pyRadPlan.core.xp_utils import Array
from pyRadPlan.core._units import ureg
from pyRadPlan.ct import create_ct
from pyRadPlan.cst import create_cst, create_voi
from pyRadPlan.optimization.objectives import SquaredDeviation
from pyRadPlan.plan import create_pln


class DummyModel(PyRadPlanBaseModel):
    value: int
    array: NDArray
    xp_array: Any
    nested: dict
    object_array: NDArray


@pytest.fixture
def dummy_instance():
    data = {
        "value": 10,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([None, np.array([3, 4])], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def another_dummy_instance():
    data = {
        "value": 10,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([None, np.array([3, 4])], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def different_dummy_instance_value():
    data = {
        "value": 11,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([None, np.array([3, 4])], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def different_dummy_instance_array():
    data = {
        "value": 11,
        "array": np.array([1, 2, 4]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([None, np.array([3, 4])], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def different_dummy_instance_object_array():
    data = {
        "value": 10,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([np.array([3, 4]), None], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def different_dummy_instance_xp_array():
    data = {
        "value": 10,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3, 4]),
        "nested": {"a": {"a_1": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([np.array([3, 4]), None], dtype=object),
    }
    return DummyModel.model_validate(data)


@pytest.fixture
def different_dummy_instance_nested():
    data = {
        "value": 10,
        "array": np.array([1, 2, 3]),
        "xp_array": xp.asarray([1, 2, 3]),
        "nested": {"a": {"a_2": np.array([1, 2, 3])}, "b": 2},
        "object_array": np.array([np.array([3, 4]), None], dtype=object),
    }
    return DummyModel.model_validate(data)


def test_operator_equality(dummy_instance, another_dummy_instance):
    assert dummy_instance == another_dummy_instance


def test_operator_inequality(
    dummy_instance,
    different_dummy_instance_value,
    different_dummy_instance_array,
    different_dummy_instance_object_array,
    different_dummy_instance_xp_array,
    different_dummy_instance_nested,
):
    assert dummy_instance != different_dummy_instance_value
    assert dummy_instance != different_dummy_instance_array
    assert dummy_instance != different_dummy_instance_object_array
    assert dummy_instance != different_dummy_instance_xp_array
    assert dummy_instance != different_dummy_instance_nested


class A(PyRadPlanBaseModel):
    x: Any = None
    y: Any = None


class B(PyRadPlanBaseModel):
    x: Any = None
    y: Any = None


class SubA(A):
    pass


class WithExtras(PyRadPlanBaseModel):
    model_config = ConfigDict(extra="allow")

    x: Any = None


class WithPrivate(PyRadPlanBaseModel):
    x: Any = None
    _cache: dict = PrivateAttr(default_factory=dict)


class Plain(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    x: Any = None


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Number(enum.IntEnum):
    ONE = 1


def make_image(value=1.0, shape=(2, 3, 4), dtype=np.float32, spacing=None, origin=None):
    image = sitk.GetImageFromArray(np.full(shape, value, dtype=dtype))
    if spacing is not None:
        image.SetSpacing(spacing)
    if origin is not None:
        image.SetOrigin(origin)
    return image


def with_direction(image, direction):
    image.SetDirection(direction)
    return image


def nan_with_payload(payload):
    return np.array([0x7FF8000000000000 | payload], dtype=np.uint64).view(np.float64)


def nan_image(payload):
    values = np.full((2, 3), 0x7FF8000000000000 | payload, dtype=np.uint64)
    return sitk.GetImageFromArray(values.view(np.float64))


@pytest.fixture
def structures():
    cube = sitk.GetImageFromArray(np.zeros((6, 8, 10), dtype=np.int16))
    cube.SetSpacing((2.0, 2.0, 3.0))
    cube.SetOrigin((-5.0, -5.0, -9.0))
    ct = create_ct(cube_hu=cube)
    vois = []
    for i, name in enumerate(["Target", "Cord"]):
        mask = np.zeros((6, 8, 10), dtype=np.uint8)
        mask[1 + i : 4 + i, 2:6, 3:8] = 1
        vois.append(
            create_voi(
                voi_type="TARGET" if i == 0 else "OAR",
                name=name,
                mask=sitk.GetImageFromArray(mask),
                grid=ct.grid,
                objectives=[SquaredDeviation(d_ref=60.0)],
            )
        )
    return ct, create_cst(vois, ct=ct)


EQUAL_CASES = {
    "list_of_arrays": (A(x=[np.ones(3)]), A(x=[np.ones(3)])),
    "list_of_arrays_with_image": (
        A(x=[np.ones(3)], y=make_image()),
        A(x=[np.ones(3)], y=make_image()),
    ),
    "dict_of_list_of_arrays": (A(x={"k": [np.ones(3)]}), A(x={"k": [np.ones(3)]})),
    "tuple_with_array": (A(x=(np.ones(3), 1)), A(x=(np.ones(3), 1))),
    "nan_array": (A(x=np.array([np.nan, 1.0])), A(x=np.array([np.nan, 1.0]))),
    "nan_complex_array": (
        A(x=np.array([complex(np.nan, 1)])),
        A(x=np.array([complex(np.nan, 1)])),
    ),
    "nan_image": (A(y=make_image(np.nan)), A(y=make_image(np.nan))),
    "nan_scalar": (A(x=float("nan")), A(x=float("nan"))),
    "nan_numpy_scalar": (A(x=np.float32("nan")), A(x=float("nan"))),
    "nan_in_list": (A(x=[float("nan"), 1]), A(x=[float("nan"), 1])),
    "nan_sparse": (
        A(x=sp.csr_matrix(np.array([[np.nan, 0.0], [0.0, 1.0]]))),
        A(x=sp.csr_matrix(np.array([[np.nan, 0.0], [0.0, 1.0]]))),
    ),
    "object_array_plain_values": (
        A(x=np.array([1, "a"], dtype=object)),
        A(x=np.array([1, "a"], dtype=object)),
    ),
    "object_array_with_sparse": (
        A(x=np.array([None, sp.eye(3, format="csr")], dtype=object)),
        A(x=np.array([None, sp.eye(3, format="csr")], dtype=object)),
    ),
    "int_vs_float_array": (A(x=np.array([1, 2, 3])), A(x=np.array([1.0, 2.0, 3.0]))),
    "numpy_scalar_vs_float": (A(x=np.float64(1.0)), A(x=1.0)),
    "dict_key_order": (A(x={"a": 1, "b": 2}), A(x={"b": 2, "a": 1})),
    "nested_models_with_images": (
        A(x=A(y=make_image(), x=[np.zeros(2)])),
        A(x=A(y=make_image(), x=[np.zeros(2)])),
    ),
    "plain_pydantic_model": (A(x=Plain(x=np.ones(2))), A(x=Plain(x=np.ones(2)))),
    "extras": (WithExtras(x=1, extra=np.ones(2)), WithExtras(x=1, extra=np.ones(2))),
    "private_attributes_ignored": (WithPrivate(x=1), WithPrivate(x=1)),
    "enum": (A(x=Color.RED), A(x=Color.RED)),
    "empty_arrays": (A(x=np.zeros((0, 3))), A(x=np.zeros((0, 3)))),
    "array_api_strict": (A(x=xp.asarray([1.0, xp.nan])), A(x=xp.asarray([1.0, xp.nan]))),
}


UNEQUAL_CASES = {
    "different_class_with_image": (A(x=1, y=make_image()), B(x=1, y=make_image())),
    "different_class_with_array": (A(x=np.ones(3)), B(x=np.ones(3))),
    "subclass": (A(x=1), SubA(x=1)),
    "array_vs_list": (A(x=np.ones(3)), A(x=[1.0, 1.0, 1.0])),
    "list_vs_array": (A(x=[1.0, 1.0, 1.0]), A(x=np.ones(3))),
    "array_vs_numpy_scalar": (A(x=np.ones(3)), A(x=np.float64(1.0))),
    "array_vs_none": (A(x=np.ones(3)), A(x=None)),
    "list_vs_tuple": (A(x=[1, 2]), A(x=(1, 2))),
    "list_length": (A(x=[np.ones(2)]), A(x=[np.ones(2), np.ones(2)])),
    "list_element": (A(x=[np.ones(3)]), A(x=[np.zeros(3)])),
    "tuple_element": (A(x=(np.ones(3), 1)), A(x=(np.ones(3), 2))),
    "dict_keys": (A(x={"a": np.ones(2)}), A(x={"b": np.ones(2)})),
    "dict_value": (A(x={"k": [np.ones(2)]}), A(x={"k": [np.zeros(2)]})),
    "array_shape": (A(x=np.ones(3)), A(x=np.ones(4))),
    "array_shape_same_size": (A(x=np.ones((2, 3))), A(x=np.ones((3, 2)))),
    "array_value": (A(x=np.array([1.0, 2.0])), A(x=np.array([1.0, 3.0]))),
    "nan_position": (A(x=np.array([np.nan, 1.0])), A(x=np.array([1.0, np.nan]))),
    "nan_vs_value": (A(x=np.array([np.nan])), A(x=np.array([0.0]))),
    "nan_vs_inf": (A(x=np.array([np.nan])), A(x=np.array([np.inf]))),
    "nan_scalar_vs_value": (A(x=float("nan")), A(x=1.0)),
    "image_spacing": (A(y=make_image()), A(y=make_image(spacing=(1.0, 1.0, 2.0)))),
    "image_origin": (A(y=make_image()), A(y=make_image(origin=(1.0, 0.0, 0.0)))),
    "image_size": (A(y=make_image()), A(y=make_image(shape=(2, 3, 5)))),
    "image_direction": (
        A(y=make_image()),
        A(y=with_direction(make_image(), (0, 1, 0, 1, 0, 0, 0, 0, 1))),
    ),
    "image_pixel_type": (A(y=make_image()), A(y=make_image(dtype=np.float64))),
    "image_value": (A(y=make_image()), A(y=make_image(2.0))),
    "image_vs_array": (A(y=make_image()), A(y=np.ones((2, 3, 4), dtype=np.float32))),
    "image_dimension": (A(y=make_image()), A(y=make_image(shape=(3, 4)))),
    "sparse_value": (A(x=sp.eye(3, format="csr")), A(x=2 * sp.eye(3, format="csr"))),
    "sparse_shape": (A(x=sp.eye(3, format="csr")), A(x=sp.eye(4, format="csr"))),
    "sparse_vs_dense": (A(x=sp.eye(3, format="csr")), A(x=np.eye(3))),
    "object_array_element": (
        A(x=np.array([1, "a"], dtype=object)),
        A(x=np.array([1, "b"], dtype=object)),
    ),
    "object_array_shape": (
        A(x=np.array([1, "a"], dtype=object)),
        A(x=np.array([1, "a", 2], dtype=object)),
    ),
    "extras": (WithExtras(x=1, extra=np.ones(2)), WithExtras(x=1, extra=np.zeros(2))),
    "extras_missing": (WithExtras(x=1, extra=1), WithExtras(x=1)),
    "plain_pydantic_model": (A(x=Plain(x=np.ones(2))), A(x=Plain(x=np.zeros(2)))),
    "enum": (A(x=Color.RED), A(x=Color.BLUE)),
    "array_api_strict": (A(x=xp.asarray([1.0, 2.0])), A(x=xp.asarray([1.0, 3.0]))),
    "numpy_vs_array_api_strict": (A(x=np.array([1.0, 2.0])), A(x=xp.asarray([1.0, 2.0]))),
}


@pytest.mark.parametrize("name", EQUAL_CASES)
def test_equality_of_equal_content(name):
    a, b = EQUAL_CASES[name]
    assert a == b
    assert not a != b
    assert b == a


@pytest.mark.parametrize("name", UNEQUAL_CASES)
def test_equality_of_different_content(name):
    a, b = UNEQUAL_CASES[name]
    assert not a == b
    assert a != b
    assert not b == a
    assert b != a


def test_equality_with_non_model_is_false():
    assert not A(x=1) == 1
    assert A(x=1) != 1
    assert not A(x=1) == {"x": 1, "y": None}
    assert not A(x=1) == None  # noqa: E711
    assert A(x=1) != "A"


def test_equality_of_identical_object_with_nan():
    model = A(x=np.array([np.nan]), y=make_image(np.nan))
    assert model == model  # noqa: PLR0124


def test_equality_does_not_modify_sparse_matrices():
    unsorted = sp.csr_matrix(
        (np.array([1.0, 2.0, 3.0, 0.0]), np.array([1, 1, 0, 2]), np.array([0, 2, 4, 4])),
        shape=(3, 3),
    )
    before = (unsorted.data.copy(), unsorted.indices.copy(), unsorted.indptr.copy())
    canonical = sp.csr_matrix(np.array([[0.0, 3.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert A(x=unsorted) == A(x=canonical)
    assert A(x=canonical) == A(x=unsorted)
    for part, expected in zip((unsorted.data, unsorted.indices, unsorted.indptr), before):
        np.testing.assert_array_equal(part, expected)


def test_equality_of_sparse_formats_and_explicit_zeros():
    dense = np.array([[0.0, 2.0], [0.0, 0.0]])
    with_zero = sp.csr_matrix(
        (np.array([2.0, 0.0]), np.array([1, 0]), np.array([0, 2, 2])), shape=(2, 2)
    )
    assert A(x=sp.coo_matrix(dense)) == A(x=sp.csr_matrix(dense))
    assert A(x=with_zero) == A(x=sp.csc_matrix(dense))


def test_equality_of_ct_with_nan_and_its_deepcopy(structures):
    ct, _ = structures
    array = sitk.GetArrayFromImage(ct.cube_hu).astype(np.float64)
    array[2, 3, 4] = np.nan
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(ct.cube_hu)
    nan_ct = A(x=image, y=ct)
    assert nan_ct == copy.deepcopy(nan_ct)


def test_structure_set_differs_by_one_voxel_or_objective_parameter(structures):
    _, cst = structures
    assert cst == copy.deepcopy(cst)

    voxel = copy.deepcopy(cst)
    voxel.vois[1].mask[0, 0, 0] = 1
    assert voxel != cst
    assert cst != voxel

    objective = copy.deepcopy(cst)
    objective.vois[1].objectives[0].d_ref = 61.0
    assert objective != cst


def test_equality_of_ct_and_grid(structures):
    ct, _ = structures
    other = create_ct(cube_hu=copy.deepcopy(ct.cube_hu))
    assert ct == other
    assert ct.grid == copy.deepcopy(ct.grid)
    spacing = copy.deepcopy(ct.cube_hu)
    spacing.SetSpacing((2.0, 2.0, 4.0))
    assert ct != create_ct(cube_hu=spacing)


def test_fingerprint_of_model_and_deepcopy_agree():
    model = A(
        x=[np.array([np.nan, 1.0]), {"k": (1, 2.5, "s", None, True)}],
        y=A(x=make_image(np.nan), y=sp.eye(3, format="csr")),
    )
    assert model.fingerprint() == copy.deepcopy(model).fingerprint()
    assert isinstance(model.fingerprint(), str)
    assert len(model.fingerprint()) == 32
    assert model.fingerprint() == model.fingerprint()


def test_fingerprint_changes_with_content(structures):
    _, cst = structures
    reference = cst.fingerprint()
    assert copy.deepcopy(cst).fingerprint() == reference

    voxel = copy.deepcopy(cst)
    voxel.vois[1].mask[0, 0, 0] = 1
    assert voxel.fingerprint() != reference

    objective = copy.deepcopy(cst)
    objective.vois[1].objectives[0].d_ref = 61.0
    assert objective.fingerprint() != reference


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (A(y=make_image()), A(y=make_image(spacing=(1.0, 1.0, 2.0)))),
        (A(y=make_image()), A(y=make_image(origin=(1.0, 0.0, 0.0)))),
        (A(y=make_image()), A(y=make_image(2.0))),
        (A(y=make_image()), A(y=make_image(dtype=np.float64))),
        (A(x=[1, 2, 3]), A(x=[1, 2, 4])),
        (A(x=[1, 2, 3]), A(x=[1, 2])),
        (A(x=[1, 2]), A(x=(1, 2))),
        (A(x=np.array([1.0, 2.0])), A(x=np.array([1.0, 3.0]))),
        (A(x=np.zeros((2, 3))), A(x=np.zeros((3, 2)))),
        (A(x=np.array([1.0])), A(x=np.array([1.0], dtype=np.float32))),
        (A(x=sp.eye(3, format="csr")), A(x=2 * sp.eye(3, format="csr"))),
        (A(x=np.array([1, "a"], dtype=object)), A(x=np.array([1, "b"], dtype=object))),
        (A(x={"a": 1}), A(x={"a": 2})),
        (A(x={"a": 1}), A(x={"b": 1})),
        (A(x=1, y=2), A(x=2, y=1)),
        (A(x=Color.RED), A(x=Color.BLUE)),
        (A(x=Color.RED), A(x="red")),
        (A(x=Number.ONE), A(x=1)),
        (A(x=pathlib.Path("a")), A(x=pathlib.Path("b"))),
        (A(x=pathlib.Path("a")), A(x="a")),
        (A(x=ureg.Gy), A(x=ureg.mm)),
        (A(x={1, 2}), A(x={1, 3})),
        (A(x=datetime.date(2020, 1, 1)), A(x=datetime.datetime(2020, 1, 1))),
        (WithExtras(x=1, extra=1), WithExtras(x=1, extra=2)),
    ],
)
def test_fingerprint_differs(a, b):
    assert a.fingerprint() != b.fingerprint()


def test_fingerprint_separates_scalar_types():
    values = [1, 1.0, True, "1", None, b"1", np.array([1]), [1], (1,), complex(1, 0)]
    fingerprints = {A(x=value).fingerprint() for value in values}
    assert len(fingerprints) == len(values)


def test_fingerprint_equal_for_equal_scalars_of_numpy_types():
    assert A(x=np.int64(3)).fingerprint() == A(x=3).fingerprint()
    assert A(x=np.float64(2.5)).fingerprint() == A(x=2.5).fingerprint()
    assert A(x=np.bool_(True)).fingerprint() == A(x=True).fingerprint()


def test_fingerprint_independent_of_dict_insertion_order():
    one = A(x={"a": np.ones(2), "b": [1, 2], 3: "c"})
    other = A(x={3: "c", "b": [1, 2], "a": np.ones(2)})
    assert one.fingerprint() == other.fingerprint()
    assert A(x={1, 2, 3}).fingerprint() == A(x={3, 2, 1}).fingerprint()


def test_fingerprint_differs_between_classes_with_same_fields():
    assert A(x=1, y=np.ones(2)).fingerprint() != B(x=1, y=np.ones(2)).fingerprint()
    assert A(x=1).fingerprint() != SubA(x=1).fingerprint()


def test_fingerprint_canonicalizes_nan_payloads():
    assert A(x=nan_with_payload(0)).fingerprint() == A(x=nan_with_payload(5)).fingerprint()
    assert A(x=nan_with_payload(0)).fingerprint() != A(x=np.array([0.0])).fingerprint()
    assert A(x=complex(np.nan, 1.0)).fingerprint() == A(x=complex(float("nan"), 1.0)).fingerprint()
    assert A(y=nan_image(0)).fingerprint() == A(y=nan_image(7)).fingerprint()
    assert A(y=nan_image(0)) == A(y=nan_image(7))


def test_fingerprint_does_not_modify_the_model():
    array = np.array([[np.nan, 1.0], [2.0, 3.0]])
    unsorted = sp.csr_matrix(
        (np.array([1.0, 2.0, 0.0]), np.array([1, 1, 0]), np.array([0, 2, 3])), shape=(2, 2)
    )
    model = A(x=array, y=unsorted)
    before = (array.copy(), unsorted.data.copy(), unsorted.indices.copy(), unsorted.indptr.copy())
    model.fingerprint()
    np.testing.assert_array_equal(array, before[0])
    for part, expected in zip((unsorted.data, unsorted.indices, unsorted.indptr), before[1:]):
        np.testing.assert_array_equal(part, expected)


def test_fingerprint_of_non_contiguous_and_byte_swapped_arrays():
    base = np.arange(12.0).reshape(3, 4)
    assert A(x=base.T).fingerprint() == A(x=np.ascontiguousarray(base.T)).fingerprint()
    assert A(x=base[:, ::2]).fingerprint() == A(x=np.ascontiguousarray(base[:, ::2])).fingerprint()
    assert A(x=base).fingerprint() != A(x=base.T).fingerprint()


def test_fingerprint_values_hashes_a_tuple_like_a_model_field():
    image = sitk.Image([2, 2, 2], sitk.sitkUInt8)
    values = (1, "a", np.arange(3.0), image, {"k": [None, True]})

    assert fingerprint_values(*values) == fingerprint_values(*values)
    assert fingerprint_values(*values) != fingerprint_values(*values[:-1])
    assert fingerprint_values(1, 2) != fingerprint_values(2, 1)
    assert fingerprint_values(np.arange(3.0)) != fingerprint_values(np.arange(3))
    assert fingerprint_values(np.arange(3.0)) == fingerprint_values(xp.asarray(np.arange(3.0)))
    assert len(fingerprint_values()) == 32
    with pytest.raises(TypeError, match="Cannot fingerprint"):
        fingerprint_values(object())


def test_fingerprint_ignores_private_attributes():
    one, other = WithPrivate(x=1), WithPrivate(x=1)
    other._cache["k"] = 1
    assert one.fingerprint() == other.fingerprint()


def test_fingerprint_of_values_without_content_hash_raises():
    class Opaque:
        pass

    with pytest.raises(TypeError, match=r"Opaque"):
        A(x=Opaque()).fingerprint()
    with pytest.raises(TypeError, match=r"Opaque"):
        A(x=[1, {"k": (Opaque(),)}]).fingerprint()
    with pytest.raises(TypeError, match=r"function"):
        A(x=lambda: 1).fingerprint()


def test_fingerprint_hook_for_objects_with_content():
    class Hooked:
        def __init__(self, value):
            self.value = value

        def _fingerprint_content(self):
            return {"value": self.value}

    assert A(x=Hooked(1)).fingerprint() == A(x=Hooked(1)).fingerprint()
    assert A(x=Hooked(1)).fingerprint() != A(x=Hooked(2)).fingerprint()


def test_fingerprint_of_array_api_strict_matches_numpy_content():
    assert (
        A(x=xp.asarray([1.0, xp.nan])).fingerprint() == A(x=np.array([1.0, np.nan])).fingerprint()
    )


def test_fingerprint_of_real_models(structures):
    ct, cst = structures
    pln = create_pln(radiation_mode="photons", machine="Generic")
    models = [ct, cst, ct.grid, pln]
    for model in models:
        fingerprint = model.fingerprint()
        assert fingerprint == copy.deepcopy(model).fingerprint()
        assert model == copy.deepcopy(model)
    assert len({model.fingerprint() for model in models}) == len(models)

    changed = copy.deepcopy(pln)
    changed.num_of_fractions = 31
    assert changed.fingerprint() != pln.fingerprint()
    assert changed != pln


def test_fingerprint_of_plan_with_biological_model():
    def plan(rbe):
        return create_pln(
            radiation_mode="protons",
            machine="Generic",
            bio_model={"model": "constRBE", "rbe": rbe},
        )

    assert plan(1.1).fingerprint() == plan(1.1).fingerprint()
    assert plan(1.1).fingerprint() != plan(1.2).fingerprint()
    assert plan(1.1) == plan(1.1)
    assert plan(1.1) != plan(1.2)


def test_fingerprint_of_plan_result():
    from pyRadPlan.result import create_result

    dose = make_image(2.0, dtype=np.float64)
    result = create_result({"physical_dose": dose}, info={"iterations": 3})
    other = create_result(
        {"physical_dose": make_image(3.0, dtype=np.float64)}, info={"iterations": 3}
    )
    assert result.fingerprint() == copy.deepcopy(result).fingerprint()
    assert result == copy.deepcopy(result)
    assert result.fingerprint() != other.fingerprint()
    assert result != other


def test_fingerprint_is_stable_across_processes():
    code = (
        "from pyRadPlan.core import Grid;"
        "g = Grid(resolution={'x': 2.0, 'y': 3.0, 'z': 4.0}, dimensions=(5, 6, 7));"
        "print(g.fingerprint())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(outputs) == 1
    assert len(outputs.pop()) == 32


def test_torch_arrays_in_models():
    torch = pytest.importorskip("torch")

    one = A(x=torch.tensor([1.0, float("nan")]), y=[torch.arange(3)])
    same = A(x=torch.tensor([1.0, float("nan")]), y=[torch.arange(3)])
    assert one == same
    assert one.fingerprint() == same.fingerprint()

    assert one != A(x=torch.tensor([1.0, 2.0]), y=[torch.arange(3)])
    assert one != A(x=torch.tensor([1.0, float("nan"), 3.0]), y=[torch.arange(3)])
    assert A(x=torch.tensor([1.0, 2.0])) != A(x=np.array([1.0, 2.0]))
    assert A(x=np.array([1.0, 2.0])) != A(x=torch.tensor([1.0, 2.0]))
    assert A(x=torch.tensor([1.0, 2.0])) != A(x=[1.0, 2.0])
    assert A(x=torch.tensor([1, 2])) == A(x=torch.tensor([1.0, 2.0]))
    assert (
        A(x=torch.tensor([1.0])).fingerprint()
        == A(x=np.array([1.0], dtype=np.float32)).fingerprint()
    )
    assert (
        A(x=torch.tensor([1.0, 2.0]).requires_grad_()).fingerprint()
        == A(x=np.array([1.0, 2.0], dtype=np.float32)).fingerprint()
    )


def test_fingerprint_of_units():
    from pyRadPlan.core._units import ureg

    assert A(x=ureg.gray).fingerprint() == A(x=ureg.gray).fingerprint()
    assert A(x=ureg.gray).fingerprint() != A(x=ureg.percent).fingerprint()


def test_fingerprint_tells_a_scalar_array_from_a_vector():
    assert A(x=np.array(1.0)).fingerprint() != A(x=np.array([1.0])).fingerprint()
    assert A(x=np.array(1.0)).fingerprint() == A(x=np.array(1.0)).fingerprint()


def test_fingerprint_ignores_the_order_of_extras():
    first, second = WithExtras(x=1, a=2, b=3), WithExtras(x=1, b=3, a=2)
    assert first == second
    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != WithExtras(x=1, a=3, b=2).fingerprint()


def test_models_are_not_hashable():
    with pytest.raises(TypeError):
        hash(A(x=1))
