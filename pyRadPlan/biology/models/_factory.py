from __future__ import annotations

import inspect
import logging
from typing import Any, Union

from pydantic import ValidationError
from pydantic.alias_generators import to_snake

from pyRadPlan.biology.models._base import BiologicalModel

BioModelSpec = Union[str, dict[str, Any], BiologicalModel]

BIO_MODELS: dict[str, type[BiologicalModel]] = {}

logger = logging.getLogger(__name__)

"""
Biological model registry for pyRadPlan.

This module maintains a global registry of available biological models and
provides utilities for registering, querying, and instantiating them.

The registry maps model names (and their aliases) to their corresponding
:class:`~pyRadPlan.biology.models._base.BiologicalModel` subclasses. Models
are registered via :func:`register_model` and can be retrieved by name using
:func:`get_bio_model`. Only models compatible with a given radiation mode and
the quantities provided by the dose engine are considered available.

Registry
--------
BIO_MODELS : dict[str, type[BiologicalModel]]
    Global mapping of model name / alias strings to model classes. Populated
    at import time as models are registered with :func:`register_model`.

Functions
---------
register_model
    Add a new biological model class to the registry.
get_available_models
    Filter the registry to models compatible with a given radiation mode and
    set of provided quantities.
get_bio_model
    Look up, instantiate and validate a biological model by name.
"""


def register_model(model_cls: type[BiologicalModel]) -> type[BiologicalModel]:
    """
    Register a concrete biological model class and return it unchanged.

    The return value makes the function usable as a class decorator. Registration is
    process-global and idempotent for the same class. A name already owned by another class
    raises before any canonical name or alias is added, so registration is all-or-nothing.

    Parameters
    ----------
    model_cls : type[BiologicalModel]
        Concrete biological model class. Its name, aliases, radiation modes and quantity
        declarations are validated during registration.

    Returns
    -------
    type[BiologicalModel]
        ``model_cls``, allowing ``@register_model`` decorator use.

    Raises
    ------
    TypeError
        The argument is not a biological model class or a tuple declaration has the wrong type.
    ValueError
        The class is abstract, a declaration is invalid, or a name belongs to another model.
    """
    if not isinstance(model_cls, type) or not issubclass(model_cls, BiologicalModel):
        raise TypeError("Model must be a BiologicalModel subclass.")
    if inspect.isabstract(model_cls):
        raise ValueError(f"Biological model '{model_cls.__name__}' must be concrete.")

    model_cls.validate_declarations()

    canonical_name = model_cls.model
    aliases = model_cls.model_aliases
    names = (canonical_name, *aliases)
    if len(set(names)) != len(names):
        raise ValueError(
            f"Biological model '{model_cls.__name__}' must use distinct canonical and alias names."
        )

    collisions = {
        name: BIO_MODELS[name]
        for name in names
        if name in BIO_MODELS and BIO_MODELS[name] is not model_cls
    }
    if collisions:
        details = ", ".join(
            f"{name!r} ({registered.__name__})" for name, registered in collisions.items()
        )
        raise ValueError(f"Biological model names already registered: {details}.")

    BIO_MODELS.update(dict.fromkeys(names, model_cls))
    return model_cls


def get_available_models(
    radiation_mode: str,
    provided_quantities: list[str],
) -> dict[str, type[BiologicalModel]]:
    """Return registered models matching the radiation mode and provided quantities."""
    result = {}
    for cls in set(BIO_MODELS.values()):
        if radiation_mode in cls.possible_radiation_modes and all(
            name in provided_quantities for name in cls.required_quantities
        ):
            result[cls.model] = cls
            for alias in cls.model_aliases:
                result[alias] = cls
    return result


def available_bio_models(radiation_mode: str) -> list[type[BiologicalModel]]:
    """
    Return registered model classes supporting a mode, independent of machine data.

    Canonical names only (no aliases), ``"none"`` first, then alphabetically.
    """
    classes = {
        cls for cls in BIO_MODELS.values() if radiation_mode in cls.possible_radiation_modes
    }
    return sorted(classes, key=lambda cls: (cls.model != "none", cls.model))


def create_bio_model(spec: BioModelSpec, radiation_mode: str | None = None) -> BiologicalModel:
    """
    Create a biological model from a name, a specification dict or an instance.

    Parameters
    ----------
    spec : str | dict | BiologicalModel
        Model name (``"constant_rbe"``, ``"WED"``, ...), a dict ``{"model": <name>,
        **parameters}`` (camelCase keys are accepted), or an existing model.
    radiation_mode : str, optional
        If given, the model must support this modality.

    Raises
    ------
    ValueError
        Unknown model name, unknown parameters, or a model that does not support
        ``radiation_mode``. An invalid value of a known parameter raises pydantic's
        ``ValidationError``, a ``ValueError`` as well.
    """
    if isinstance(spec, BiologicalModel):
        model = spec
    else:
        if isinstance(spec, str):
            name, kwargs = spec, {}
        elif isinstance(spec, dict):
            # camelCase keys -> snake_case; leave names like 'p1' untouched
            kwargs = {
                (to_snake(k) if any(c.isupper() for c in k) else k): v for k, v in spec.items()
            }
            name = kwargs.pop("model", None) or kwargs.pop("name", None)
            if name is None:
                raise ValueError(
                    "Biological model specification dict needs a 'model' entry, "
                    f"got keys {sorted(spec)}"
                )
        else:
            raise ValueError(
                f"Cannot create a biological model from {type(spec).__name__}; "
                "expected a name, a dict or a BiologicalModel."
            )

        if name not in BIO_MODELS:
            raise ValueError(
                f"Unknown biological model '{name}'. Registered models: {sorted(BIO_MODELS)}"
            )
        cls = BIO_MODELS[name]
        try:
            model = cls(**kwargs)
        except ValidationError as exc:
            if not any(error["type"] == "extra_forbidden" for error in exc.errors()):
                raise
            raise ValueError(
                f"Invalid parameters for biological model '{name}': {exc}. "
                f"Accepted parameters: {list(cls.model_fields)}"
            ) from exc

    type(model).validate_declarations()
    if radiation_mode is not None and radiation_mode not in model.possible_radiation_modes:
        raise ValueError(
            f"Biological model '{model.model}' does not support radiation mode "
            f"'{radiation_mode}' (supports {model.possible_radiation_modes})."
        )
    return model


def get_bio_model(
    spec: BioModelSpec, radiation_mode: str, provided_quantities: list[str]
) -> BiologicalModel:
    """
    Create a biological model and check it against a radiation mode and machine data.

    Raises
    ------
    ValueError
        If the model is unknown, its parameters are invalid, or it is not available for
        the given radiation mode / provided quantities.
    """
    model = create_bio_model(spec, radiation_mode)
    ok, msg = model.is_available(radiation_mode, provided_quantities)
    if not ok:
        raise ValueError(f"Biological model '{model.model}' not available: {msg}")
    return model


def bio_model_spec_from_matrad(spec: Any) -> BioModelSpec:
    """
    Normalise a matRad ``pln.bioModel`` entry into a pyRadPlan model specification.

    matRad stores either the model name or the model object as a struct whose fields include
    the model name (``model``) next to non-parameter metadata (``possibleRadiationModes``,
    ``requiredQuantities``, ...). Metadata fields are dropped; model parameters are
    kept (camelCase keys are converted to snake_case, e.g. ``RBE`` to ``rbe``).

    Parameters
    ----------
    spec : str, dict or BiologicalModel
        The matRad entry. Names may be matRad names (``"constRBE"``, ``"LEM"``).

    Returns
    -------
    str, dict or BiologicalModel
        A specification accepted by :func:`create_bio_model`.
    """
    if not isinstance(spec, dict):
        return spec
    spec = dict(spec)
    name = spec.pop("model", None) or spec.pop("name", None)
    if name is None:
        raise ValueError("A matRad bioModel struct needs a 'model' field.")
    if name not in BIO_MODELS:
        raise ValueError(
            f"Unknown biological model '{name}'. Registered models: {sorted(BIO_MODELS)}"
        )
    accepted = set(BIO_MODELS[name].model_fields)
    params, dropped = {}, []
    for key, value in spec.items():
        snake = to_snake(key) if any(c.isupper() for c in key) else key
        if snake in accepted:
            params[snake] = value
        else:
            dropped.append(key)
    if dropped:
        logger.info("Ignoring matRad bioModel fields %s for model '%s'.", dropped, name)
    return {"model": name, **params}
