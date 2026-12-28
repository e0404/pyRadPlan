"""Construction and selection of source models."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Optional, Union

from pydantic import BeforeValidator, Discriminator, Tag

from pyRadPlan.core.datamodel import decode_input

from .._common import is_empty
from ._base import BoundSourceModel, VirtualSourceModel
from ._context import SourceModelContext
from ._tacke import TackeSourceModel
from ._two_source import TwoSourceModel

_MODELS: dict[str, type[VirtualSourceModel]] = {
    "tacke": TackeSourceModel,
    "twoSource": TwoSourceModel,
}


def _model_type(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        return str(value.get("type"))
    return getattr(value, "type", None)


VirtualSourceModelUnion = Annotated[
    Union[Annotated[TackeSourceModel, Tag("tacke")], Annotated[TwoSourceModel, Tag("twoSource")]],
    Discriminator(_model_type),
]


def validate_source_model(data: Any, type: Optional[str] = None) -> VirtualSourceModel:
    """
    Create a source model, like ``matRad_VirtualSourceModel.create``.

    Parameters
    ----------
    data : VirtualSourceModel or dict
        A model (returned as is), or a dictionary of the fields of a model class. Camel case
        (matRad) and snake case keys are accepted; the input is not changed.
    type : str, optional
        ``"tacke"`` or ``"twoSource"``, for stored matRad structs without ``type``.

    Returns
    -------
    VirtualSourceModel

    Raises
    ------
    ValueError
        For invalid input or a ``type`` contradicting that of the data.
    """
    if isinstance(data, VirtualSourceModel):
        own = data.type
    elif isinstance(data, dict):
        data = decode_input(data)
        own = data.get("type")
        if is_empty(own):
            own = None
    else:
        raise ValueError("A source model must be given as source model object or dictionary.")
    if type is not None and own is not None and own != type:
        raise ValueError(f"The source model '{type}' holds a source model of type '{own}'.")
    model_type = own if own is not None else type
    if model_type not in _MODELS:
        raise ValueError(
            f"Unknown source model type '{model_type}'. Available: {', '.join(_MODELS)}."
        )
    if isinstance(data, VirtualSourceModel):
        return data
    return _MODELS[model_type].model_validate({**data, "type": model_type})


def validate_source_models(data: Any) -> dict[str, VirtualSourceModel]:
    """
    Create the source models of a machine, whose keys name the model types.

    Parameters
    ----------
    data : mapping of str to dict or VirtualSourceModel
        matRad's ``machine.data.sourceModels``; the input is not changed.

    Returns
    -------
    dict of str to VirtualSourceModel

    Raises
    ------
    ValueError
        For invalid models, unknown keys or a ``type`` contradicting its key.
    """
    if data is None or is_empty(data):
        return {}
    if not isinstance(data, Mapping):
        raise ValueError("The source models must be given as dictionary by type.")
    return {key: validate_source_model(value, type=key) for key, value in data.items()}


VirtualSourceModels = Annotated[
    dict[str, VirtualSourceModelUnion], BeforeValidator(validate_source_models)
]


def bind_source_model(
    source_models: Optional[Mapping[str, Any]], context: SourceModelContext, type: str
) -> BoundSourceModel:
    """
    Bind the source model of a type, like ``matRad_VirtualSourceModel.fromMachine``.

    Parameters
    ----------
    source_models : mapping of str to VirtualSourceModel or dict, optional
        Stored source models of the machine by type.
    context : SourceModelContext
        The machine data.
    type : str
        Model type; a type the machine does not contain is inferred where the model allows it.

    Returns
    -------
    BoundSourceModel
    """
    stored = source_models or {}
    data = stored[type] if type in stored else {}
    return validate_source_model(data, type=type).bind(context)


def select_source_model(
    source_models: Optional[Mapping[str, Any]],
    context: SourceModelContext,
    requested: Any = None,
    supported: Sequence[str] = (),
    engine_name: str = "dose engine",
) -> BoundSourceModel:
    """
    Select the source model of a dose engine, like ``matRad_VirtualSourceModel.select``.

    Parameters
    ----------
    source_models : mapping of str to VirtualSourceModel or dict, optional
        Stored source models of the machine by type.
    context : SourceModelContext
        The machine data.
    requested : str, dict or VirtualSourceModel, optional
        Empty (the first supported type the machine contains, else the first that can be
        inferred), a model type, a complete model dictionary with ``type`` or a model.
    supported : sequence of str
        Model types the engine can use, in the order of preference.
    engine_name : str, optional
        Name of the engine for messages.

    Returns
    -------
    BoundSourceModel
        Its ``messages`` report inferred parameters.

    Raises
    ------
    ValueError
        If no supported model is available or the requested one is not supported.
    """
    supported = list(supported)
    if not supported:
        raise ValueError(f"The {engine_name} uses no virtual source model.")

    if requested is None or is_empty(requested):
        stored = [name for name in supported if name in (source_models or {})]
        errors = []
        for name in stored + [name for name in supported if name not in stored]:
            try:
                return bind_source_model(source_models, context, name)
            except ValueError as error:
                errors.append(f"{name}: {error}")
        raise ValueError(
            f"No virtual source model of the {engine_name} ({', '.join(supported)}) available "
            f"for the machine. {' '.join(errors)}"
        )

    if isinstance(requested, str):
        model_type = requested
    elif isinstance(requested, VirtualSourceModel):
        model_type = requested.type
    elif isinstance(requested, dict) and "type" in requested:
        model_type = requested["type"]
    else:
        raise ValueError("The requested source model must be a type, dictionary or model.")
    if model_type not in supported:
        raise ValueError(
            f"The {engine_name} supports the virtual source models {', '.join(supported)}, not "
            f"'{model_type}'."
        )
    if isinstance(requested, str):
        return bind_source_model(source_models, context, model_type)
    return validate_source_model(requested).bind(context)
