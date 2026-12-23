"""Input normalization shared by the machine data models."""

import warnings
from typing import Any

import numpy as np
from pydantic import BaseModel, model_validator

from pyRadPlan.core import PyRadPlanBaseModel


def is_empty(value: Any) -> bool:
    """Whether a value is missing: ``None`` or empty (a MATLAB ``[]`` or ``''``)."""
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return value.size == 0
    return isinstance(value, (str, list, tuple, dict)) and len(value) == 0


def warn_unknown_fields(cls: type[BaseModel], data: Any) -> Any:
    """Warn about the keys of a dictionary that are no fields of a model; return the input."""
    if isinstance(data, dict):
        known = set(cls.model_fields) | {field.alias for field in cls.model_fields.values()}
        unknown = [str(key) for key in data if key not in known]
        if unknown:
            warnings.warn(f"{cls.__name__} ignores unknown fields: {', '.join(unknown)}.")
    return data


class MachineDataModel(PyRadPlanBaseModel):
    """Base of models of machine data: unknown fields warn, rejected assignments are undone."""

    @model_validator(mode="before")
    @classmethod
    def _warn_unknown_fields(cls, data: Any) -> Any:
        return warn_unknown_fields(cls, data)

    @model_validator(mode="after")
    def _keep_type(self) -> "MachineDataModel":
        # a dump with exclude_unset (as of a plan's machine) must keep the union discriminator
        if "type" in type(self).model_fields:
            self.__pydantic_fields_set__.add("type")
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in type(self).model_fields:
            super().__setattr__(name, value)
            return
        # pydantic keeps the new value if a validator of the whole model rejects it
        previous = dict(self.__dict__)
        try:
            super().__setattr__(name, value)
        except ValueError:
            object.__setattr__(self, "__dict__", previous)
            raise


def as_scalar(value: Any) -> Any:
    """Reduce a one-element array to a float; reject strings, booleans and arrays."""
    if is_empty(value):
        return None
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf":
        raise ValueError("Expected a real numeric scalar.")
    scalar = float(array.reshape(()))
    if not np.isfinite(scalar):
        raise ValueError("Expected a finite number.")
    return scalar


def as_vector(value: Any) -> np.ndarray:
    """Copy a scalar or vector into a finite, one-dimensional float array."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or sum(n > 1 for n in array.shape) > 1:
        raise ValueError("Expected a real numeric scalar or vector.")
    array = np.array(array, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(array)):
        raise ValueError("Expected finite numbers.")
    return array


def linspace(start: float, stop: float, num: int) -> np.ndarray:
    """``linspace`` rounded as MATLAB does, so that bins are subdivided as in matRad."""
    values = start + np.arange(num) * (stop - start) / (num - 1)
    values[0], values[-1] = start, stop
    return values
