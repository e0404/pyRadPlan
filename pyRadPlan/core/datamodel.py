"""Basic Model for all pyRadPlan Datastructures."""

from datetime import date, time, timedelta
from enum import Enum
import hashlib
import math
from pathlib import PurePath
import sys
from typing import Any, Union
import numpy as np
from pydantic import (
    AliasGenerator,
    BaseModel,
    ConfigDict,
)
from pydantic.alias_generators import to_camel
from copy import deepcopy
import json

import array_api_compat
import SimpleITK as sitk
import scipy.sparse as sp

from ._serialization import ARRAY_TAG, decode_tree, to_json_tree


def _has_array_tag(obj: Any) -> bool:
    """Whether a tree of dicts, lists and tuples contains a tagged array leaf.

    A subtree holding an array or image is native data (e.g. a python-mode dump), not a JSON
    dump, so the scan of that subtree stops there; this keeps validating large native trees
    cheap. The entries of a top-level dict or list are scanned separately, so a tree mixing
    native and JSON-encoded entries is still detected.
    """
    if isinstance(obj, dict):
        if ARRAY_TAG in obj:
            return True
        return any(_scan_array_tag(value) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_scan_array_tag(value) for value in obj)
    return False


def _scan_array_tag(obj: Any) -> bool:
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, (np.ndarray, sitk.Image)):
            return False
        if isinstance(item, dict):
            if ARRAY_TAG in item:
                return True
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


def decode_input(data: Any) -> Any:
    """Decode the tagged array leaves of a JSON-mode dump (see :meth:`model_dump`).

    Data without tagged leaves is returned unchanged. The ``validate_*`` factories and
    :meth:`PyRadPlanBaseModel.model_validate` call this; plain constructors do not.
    """
    return decode_tree(data) if _has_array_tag(data) else data


def _inexact(xp: Any, arr: Any) -> bool:
    return bool(xp.isdtype(arr.dtype, ("real floating", "complex floating")))


def _arrays_equal(a: Any, b: Any) -> bool:
    """Whether two arrays of one namespace have the same shape and values (NaN equal)."""
    if (
        isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
        and (a.dtype.kind == "O" or b.dtype.kind == "O")
    ):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and all(_values_equal(x, y) for x, y in zip(a.flat, b.flat))
        )
    try:
        xp = array_api_compat.array_namespace(a, b)
    except (TypeError, ValueError):
        return False
    if tuple(a.shape) != tuple(b.shape):
        return False
    try:
        equal = a == b
        if bool(xp.all(equal)):
            return True
        if _inexact(xp, a) and _inexact(xp, b):
            return bool(xp.all(equal | (xp.isnan(a) & xp.isnan(b))))
    except (TypeError, ValueError, RuntimeError):
        pass
    return False


def _images_equal(a: sitk.Image, b: sitk.Image) -> bool:
    """Whether two images share geometry, pixel type and voxel values (NaN equal)."""
    if (
        a.GetSize() != b.GetSize()
        or a.GetPixelID() != b.GetPixelID()
        or a.GetNumberOfComponentsPerPixel() != b.GetNumberOfComponentsPerPixel()
    ):
        return False
    if not (
        np.allclose(a.GetSpacing(), b.GetSpacing())
        and np.allclose(a.GetOrigin(), b.GetOrigin())
        and np.allclose(a.GetDirection(), b.GetDirection())
    ):
        return False
    return _arrays_equal(sitk.GetArrayViewFromImage(a), sitk.GetArrayViewFromImage(b))


def _canonical_csr(matrix: Any) -> Any:
    """Canonical CSR form (sorted, no duplicates, no stored zeros) without touching the input."""
    csr = matrix.tocsr()
    if not csr.has_canonical_format:
        csr = csr.copy() if csr is matrix else csr
        csr.sum_duplicates()
    if not np.all(csr.data != 0):
        csr = csr.copy() if csr is matrix else csr
        csr.eliminate_zeros()
    return csr


def _sparse_equal(a: Any, b: Any) -> bool:
    if a.shape != b.shape:
        return False
    a, b = _canonical_csr(a), _canonical_csr(b)
    return (
        a.nnz == b.nnz
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and _arrays_equal(a.data, b.data)
    )


def _is_array(value: Any) -> bool:
    return array_api_compat.is_array_api_obj(value) and not isinstance(value, np.generic)


def _is_float(value: Any) -> bool:
    return isinstance(value, (float, np.floating))


def _fields_of(model: BaseModel) -> dict[str, Any]:
    values = {
        name: model.__dict__[name] for name in type(model).model_fields if name in model.__dict__
    }
    if model.__pydantic_extra__:
        values.update(model.__pydantic_extra__)
    return values


def _values_equal(a: Any, b: Any) -> bool:
    """Compare two values recursively, NaN equal.

    Models, dicts, lists, tuples, images, sparse matrices and arrays of every array namespace
    are compared by content; scalars and other objects with ``==``.
    """
    if a is b:
        return True
    if isinstance(a, PyRadPlanBaseModel):
        return a == b
    if isinstance(a, BaseModel):
        if type(a) is not type(b):
            return False
        if type(a).__eq__ is not BaseModel.__eq__:
            return _fallback_equal(a, b)
        return _values_equal(_fields_of(a), _fields_of(b))
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_values_equal(value, b[key]) for key, value in a.items())
        )
    if isinstance(a, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_values_equal(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, sitk.Image) or isinstance(b, sitk.Image):
        return isinstance(a, sitk.Image) and isinstance(b, sitk.Image) and _images_equal(a, b)
    if sp.issparse(a) or sp.issparse(b):
        return sp.issparse(a) and sp.issparse(b) and _sparse_equal(a, b)
    if _is_float(a) and _is_float(b):
        return bool(a == b or (math.isnan(a) and math.isnan(b)))
    a_is_array, b_is_array = _is_array(a), _is_array(b)
    if a_is_array or b_is_array:
        return a_is_array and b_is_array and _arrays_equal(a, b)
    return _fallback_equal(a, b)


def _fallback_equal(a: Any, b: Any) -> bool:
    try:
        result = a == b
        return bool(result) if isinstance(result, (bool, np.bool_)) else bool(np.all(result))
    except Exception:
        return False


def _feed(hasher: Any, tag: bytes, payload: bytes = b"") -> None:
    hasher.update(tag)
    hasher.update(len(payload).to_bytes(8, "little"))
    hasher.update(payload)


def _feed_type(hasher: Any, cls: type) -> None:
    _feed(hasher, b"c", f"{cls.__module__}.{cls.__qualname__}".encode())


def _feed_float(hasher: Any, tag: bytes, value: float) -> None:
    _feed(hasher, tag, b"nan" if math.isnan(value) else repr(float(value)).encode())


def _feed_buffer(hasher: Any, arr: np.ndarray) -> None:
    # ascontiguousarray turns a 0-d array into shape (1,), so the shape is taken first.
    _feed(hasher, b"a", f"{arr.dtype}|{arr.shape}".encode())
    arr = np.ascontiguousarray(arr)
    if arr.dtype.kind in "fc" and arr.size and np.isnan(arr).any():
        arr = np.where(np.isnan(arr), np.nan, arr).astype(arr.dtype, copy=False)
    if arr.size:
        hasher.update(arr.reshape(-1).view(np.uint8))


def _feed_image(hasher: Any, image: sitk.Image) -> None:
    geometry = (
        image.GetSize(),
        image.GetSpacing(),
        image.GetOrigin(),
        image.GetDirection(),
        image.GetPixelID(),
        image.GetNumberOfComponentsPerPixel(),
    )
    _feed(hasher, b"i", repr(geometry).encode())
    _feed_buffer(hasher, sitk.GetArrayViewFromImage(image))


def _feed_sparse(hasher: Any, matrix: Any) -> None:
    csr = _canonical_csr(matrix)
    _feed(hasher, b"z", f"csr|{csr.shape}".encode())
    for part in (csr.data, csr.indices, csr.indptr):
        _feed_buffer(hasher, part)


def _feed_scalar(hasher: Any, value: Any) -> bool:
    """Feed a scalar-like value; return ``False`` for any other type."""
    if value is None:
        _feed(hasher, b"N")
    elif isinstance(value, Enum):
        _feed_type(hasher, type(value))
        _feed_value(hasher, value.value)
    elif isinstance(value, (bool, np.bool_)):
        _feed(hasher, b"B", b"1" if value else b"0")
    elif isinstance(value, (int, np.integer)):
        _feed(hasher, b"I", str(int(value)).encode())
    elif isinstance(value, (float, np.floating)):
        _feed_float(hasher, b"F", value)
    elif isinstance(value, (complex, np.complexfloating)):
        _feed_float(hasher, b"X", value.real)
        _feed_float(hasher, b"Y", value.imag)
    elif isinstance(value, str):
        _feed(hasher, b"S", value.encode())
    elif isinstance(value, (bytes, bytearray)):
        _feed(hasher, b"b", bytes(value))
    elif isinstance(value, PurePath):
        _feed(hasher, b"P", value.as_posix().encode())
    elif isinstance(value, (date, time)):
        _feed(hasher, b"t", f"{type(value).__name__}|{value.isoformat()}".encode())
    elif isinstance(value, timedelta):
        _feed(hasher, b"d", repr(value).encode())
    elif _is_pint_unit(value):
        _feed(hasher, b"u", str(value).encode())
    else:
        return False
    return True


def _is_pint_unit(value: Any) -> bool:
    # pint is imported only by the modules that use units, not with every model.
    pint = sys.modules.get("pint")
    return pint is not None and isinstance(value, pint.Unit)


def _feed_container(hasher: Any, value: Any) -> bool:
    """Feed a model, dictionary, list, tuple or set; return ``False`` for any other type."""
    if isinstance(value, BaseModel):
        _feed_type(hasher, type(value))
        fields = _fields_of(value)
        _feed(hasher, b"M", str(len(fields)).encode())
        # Sorted, so that extras set in another order hash alike.
        for name in sorted(fields):
            _feed(hasher, b"k", name.encode())
            _feed_value(hasher, fields[name])
    elif isinstance(value, dict):
        _feed(hasher, b"D", str(len(value)).encode())
        for key in sorted(value, key=repr):
            _feed_value(hasher, key)
            _feed_value(hasher, value[key])
    elif isinstance(value, (list, tuple)):
        _feed(hasher, b"L" if isinstance(value, list) else b"T", str(len(value)).encode())
        for item in value:
            _feed_value(hasher, item)
    elif isinstance(value, (set, frozenset)):
        digests = []
        for item in value:
            item_hasher = hashlib.blake2b(digest_size=16)
            _feed_value(item_hasher, item)
            digests.append(item_hasher.digest())
        _feed(hasher, b"Q", b"".join(sorted(digests)))
    else:
        return False
    return True


def _feed_value(hasher: Any, value: Any) -> None:
    """Feed a value into ``hasher`` with the type dispatch of :func:`_values_equal`."""
    if _feed_scalar(hasher, value) or _feed_container(hasher, value):
        return
    if isinstance(value, sitk.Image):
        _feed_image(hasher, value)
    elif sp.issparse(value):
        _feed_sparse(hasher, value)
    elif isinstance(value, np.ndarray) and value.dtype.kind == "O":
        _feed(hasher, b"O", str(value.shape).encode())
        for item in value.flat:
            _feed_value(hasher, item)
    elif array_api_compat.is_array_api_obj(value):
        from .xp_utils import to_numpy  # noqa: PLC0415 - circular import via settings

        _feed_buffer(hasher, to_numpy(value))
    elif callable(getattr(value, "_fingerprint_content", None)):
        _feed_type(hasher, type(value))
        _feed_value(hasher, value._fingerprint_content())
    else:
        raise TypeError(
            f"Cannot fingerprint a value of type {type(value).__module__}.{type(value).__qualname__}"
        )


def fingerprint_values(*values: Any) -> str:
    """
    Content hash of values, with the hashing of :meth:`PyRadPlanBaseModel.fingerprint`.

    Parameters
    ----------
    *values
        Any values :meth:`PyRadPlanBaseModel.fingerprint` can hash: ``None``, booleans, numbers,
        strings, bytes, enums, paths, dates and times, units, models, dictionaries, lists,
        tuples, sets, images, sparse matrices, arrays and objects defining
        ``_fingerprint_content()``. The values are hashed as a tuple, so their order and number
        matter.

    Returns
    -------
    str
        Hexadecimal digest (128 bit).

    Raises
    ------
    TypeError
        If a value cannot be hashed by content.
    """
    hasher = hashlib.blake2b(digest_size=16)
    _feed_value(hasher, values)
    return hasher.hexdigest()


class PyRadPlanBaseModel(BaseModel):
    """
    Base class for all pyRadPlan data structures.

    Especially useful for structures that should be matRad compatible.
    Extends Pydantic's BaseModel to use pydantic validation and serialization.

    Attributes
    ----------
    model_config : ConfigDict
        Configuration for the model, including alias generation, population by
        name, arbitrary types allowed, assignment validation, and attribute
        creation from dictionary.
    """

    model_config = ConfigDict(
        alias_generator=AliasGenerator(alias=to_camel),
        populate_by_name=True,  # Allows both snake_case and camelCase attributes
        arbitrary_types_allowed=True,  # Allows arbitrary types in the model (will be casted)
        validate_assignment=True,  # Validate assignment of values to fields
        # (not only during construction)
        from_attributes=True,  # Allows to create a model from a dictionary
    )

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> Any:
        """
        Validate an object, decoding the tagged array leaves of a JSON-mode dump first.

        See :meth:`pydantic.BaseModel.model_validate` for the arguments.
        """
        return super().model_validate(decode_input(obj), **kwargs)

    @classmethod
    def model_validate_json(cls, json_data: Union[str, bytes, bytearray], **kwargs: Any) -> Any:
        """
        Validate a JSON string written by :meth:`model_dump_json`.

        See :meth:`pydantic.BaseModel.model_validate_json` for the arguments.
        """
        return cls.model_validate(json.loads(json_data), **kwargs)

    def model_dump(self, *, mode: str = "python", **kwargs: Any) -> dict[str, Any]:
        """
        Dump the model to a dictionary.

        In ``mode="json"`` arrays, sparse matrices and images are replaced by tagged
        dictionaries (see :mod:`pyRadPlan.core._serialization`), so the result can be passed
        to :func:`json.dumps` and read back with ``model_validate``. All other arguments are
        those of :meth:`pydantic.BaseModel.model_dump`.
        """
        if mode != "json":
            return super().model_dump(mode=mode, **kwargs)
        return to_json_tree(super().model_dump(mode="python", **kwargs))

    def model_dump_json(self, *, indent: Union[int, None] = None, **kwargs: Any) -> str:
        """
        Dump the model to a standard JSON string (see :meth:`model_dump`).

        Non-finite floats are written as strings and tagged leaves, not as ``NaN`` constants.
        """
        return json.dumps(self.model_dump(mode="json", **kwargs), indent=indent, allow_nan=False)

    def __setstate__(self, state: dict[Any, Any]) -> None:
        """Restore a pickled model, with the defaults of fields its pickle does not have."""
        super().__setstate__(state)
        # Unpickling validates nothing, so the pickle of an earlier version lacks newer fields
        for name, field in type(self).model_fields.items():
            if name not in self.__dict__ and not field.is_required():
                self.__dict__[name] = field.get_default(
                    call_default_factory=True, validated_data=self.__dict__
                )

    def __eq__(self, other: Any) -> bool:
        """
        Compare two models by content.

        Models are equal if they are of the same class and all their fields are equal.
        Fields are compared recursively: nested models, dictionaries, lists and tuples
        elementwise, images by geometry, pixel type and voxel values, sparse matrices and
        arrays by shape and values. NaN equals NaN at the same position, integer and float
        arrays with the same values are equal, and arrays of different array namespaces
        (e.g. NumPy and torch) or an array and a list are not. Private attributes are
        ignored. Models are mutable and therefore not hashable; :meth:`fingerprint` identifies
        their content.
        """
        if self is other:
            return True
        if type(other) is not type(self):
            return False
        return _values_equal(_fields_of(self), _fields_of(other))

    __hash__ = None

    def __ne__(self, other: Any) -> bool:
        """Negation of :meth:`__eq__`."""
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def fingerprint(self) -> str:
        """
        Content hash of the model.

        Hashes the class and all fields recursively (arrays, images and sparse matrices by
        their dtype, shape and values) with BLAKE2b, to tell later whether data derived from
        the model, e.g. structures resampled onto a dose grid, still belongs to its current
        state.

        Returns
        -------
        str
            Hexadecimal digest (128 bit).

        Raises
        ------
        TypeError
            If a field holds an object that cannot be hashed by content. Supported are
            ``None``, booleans, numbers, strings, bytes, enums, paths, dates and times, units,
            models, dictionaries, lists, tuples, sets, images, sparse matrices, arrays of any
            array namespace and objects defining ``_fingerprint_content()``, which returns
            their content as a value of these types.

        Notes
        -----
        Equal fingerprints mean equal content: the same classes, fields, dtypes, shapes and
        values. Arrays are hashed by value whatever their array namespace or device, so a
        model holding a torch array has the fingerprint of its NumPy counterpart, although
        ``==`` tells them apart; models that compare equal across dtypes (e.g. an integer and
        a float array with the same values) have different fingerprints. All NaN values hash
        alike. Private attributes do not take part.

        The fingerprint is computed on demand and not cached, as models are mutable. It is
        stable across processes and sessions for the same pyRadPlan version. Hashing reads
        every voxel once, but does not copy images or contiguous arrays.
        """
        hasher = hashlib.blake2b(digest_size=16)
        _feed_value(hasher, self)
        return hasher.hexdigest()

    def to_matrad(self, context: Union[str, dict] = "mat-file") -> Any:
        """
        Perform matRad compatible serialization.

        Parameters
        ----------
        context : str, optional
            The context in which the datastructure should be serialized,
            by default 'mat-file'.

        Returns
        -------
        Any
            A datastructre compatible with matRad in the given context

        Notes
        -----
        Currently, the only supported context is 'mat-file'. In the future,
        this could be extended to support other contexts, such as direct
        calling via the matlab engine or oct2py.
        """
        self_copy = deepcopy(self)
        if isinstance(context, dict):
            if "matRad" not in context:
                context.update({"matRad": "mat-file"})
        else:
            context = {"matRad": context}

        if context["matRad"] != "mat-file":
            raise ValueError(f"Context {context} not supported")

        # Standard is a model_dump using above alias and context information
        return self_copy.model_dump(by_alias=True, context=context)
