"""
Contains the definition of the Plan class and its derived classes.

Available spezialized Plan classes are PhotonPlan and IonPlan.
"""

from abc import ABC
import warnings
from typing import Dict, Any, List, Union, ClassVar, Optional, Literal
from copy import deepcopy

from pydantic import (
    AliasChoices,
    Field,
    field_validator,
    field_serializer,
    SerializeAsAny,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_validator,
)
from pydantic.alias_generators import to_camel, to_snake
from pyRadPlan.core import PyRadPlanBaseModel, decode_input
from pyRadPlan.scenarios import ScenarioModel, create_scenario_model, validate_scenario_model
from pyRadPlan.biology.models import BiologicalModel, create_bio_model, bio_model_spec_from_matrad
from pyRadPlan.machines import Machine, validate_machine
from pyRadPlan.machines.base import get_machine

default_bio_models: dict[str, str] = {
    "photons": "none",
    "protons": "constant_rbe",
    "helium": "HEL",
    "carbon": "alpha_beta_kernels",
    "oxygen": "alpha_beta_kernels",
    "VHEE": "none",
}


class Plan(PyRadPlanBaseModel, ABC):
    """
    Base class representing a treatment plan.

    Attributes
    ----------
    prop_stf : Dict[str, Any]
        Properties of the stf.
    prop_opt : Dict[str, Any]
        Properties of the optimization.
    prop_dose_calc : Dict[str, Any]
        Properties of the dose calculation.
    prop_seq : Dict[str, Any]
        Properties for the sequencer
    num_of_fractions : int
        Number of fractions in the plan.
    machine : str, dict or Machine
        Machine used for the plan: the name of a machine in the base data search paths, or
        its (loaded) base data.
    dose_convention : {"per_fraction", "total"}
        Whether objective dose parameters and reported result doses refer to one fraction
        or to the total course. The dose influence matrix is always per fraction; with
        ``"total"`` objective references are converted to one fraction for optimization and
        results to the total course, each following its quantity's fraction scaling
        (``RTQuantity.total_course_factor``: doses and effects ``num_of_fractions``,
        ``sqrt_beta_dose`` its square root, LET none).
    prescribed_dose : float
        Prescribed dose for the plan. Serves mainly as normalization value.
    radiation_mode : str
        Will return the radiation modality (e.g. photons or protons).
    """

    prop_stf: Dict[str, Any] = Field(default_factory=dict)
    prop_opt: Dict[str, Any] = Field(default_factory=dict)
    prop_dose_calc: Dict[str, Any] = Field(default_factory=dict)
    prop_seq: Dict[str, Any] = Field(default_factory=dict)
    num_of_fractions: int = Field(default=30, gt=0)
    dose_convention: Literal["per_fraction", "total"] = Field(
        default="per_fraction",
        description="Convention for user-facing dose values: objective dose parameters are "
        "interpreted and result doses reported either per fraction or for the total course "
        "(num_of_fractions times the per-fraction dose of the influence matrix).",
    )
    machine: Union[Machine, Dict, str] = Field(default="Generic")
    prescribed_dose: float = Field(default=60.0, gt=0.0)
    scenarios: SerializeAsAny[ScenarioModel] = Field(
        default_factory=create_scenario_model,
        validation_alias=AliasChoices("scenarios", "mult_scen", "multScen"),
        serialization_alias="multScen",
        description="Uncertainty scenario model (name, {'model': name, **parameters}, model "
        "instance or ScenarioSet). ``mult_scen`` / ``multScen`` are accepted as aliases.",
    )
    bio_model: Optional[BiologicalModel] = Field(
        default=None,
        description="Biological model: name, {'model': name, **parameters} or instance. "
        "Defaults per radiation mode.",
    )

    radiation_mode: str

    @field_validator("radiation_mode", mode="after")
    @classmethod
    def validate_radiation_mode(cls, v: str) -> str:
        """
        Validate the radiation mode.

        Parameters
        ----------
        v : str
            The radiation mode value to be validated.

        Raises
        ------
        NotImplementedError
            This method should be overridden in derived classes.
        """
        raise NotImplementedError("This method should be overridden in derived classes")

    @field_validator("bio_model", mode="before")
    @classmethod
    def _resolve_bio_model(cls, v: Any) -> Optional[BiologicalModel]:
        return None if v is None else create_bio_model(v)

    @model_validator(mode="after")
    def validate_bio_model(self) -> "Plan":
        """
        Resolve ``bio_model`` into a :class:`BiologicalModel` instance.

        Accepts a model name, a ``{"model": name, **parameters}`` dict or an instance;
        falls back to the per-modality default. The model must support the plan's
        radiation mode; availability against the machine data is checked by the dose
        engine.
        """
        spec = self.bio_model
        if spec is None:
            spec = default_bio_models.get(self.radiation_mode, "none")
        if isinstance(spec, BiologicalModel):
            create_bio_model(spec, self.radiation_mode)  # radiation mode check only
        else:
            self.bio_model = create_bio_model(spec, self.radiation_mode)
        return self

    @field_serializer("bio_model")
    def _serialize_bio_model(self, value: Any, info: SerializationInfo) -> Any:
        if not isinstance(value, BiologicalModel):
            return value
        context = info.context or {}
        if context.get("matRad"):
            return value.to_matrad()
        return value.to_dict()

    @field_validator("machine", mode="before")
    @classmethod
    def _validate_machine(cls, v: Any) -> Any:
        """Rebuild a dumped machine as its registered class, chosen by its radiation mode."""
        if isinstance(v, dict) and "meta" not in v:
            radiation_mode = v.get("radiation_mode") or v.get("radiationMode")
            if isinstance(radiation_mode, str) and get_machine(radiation_mode) is not None:
                return validate_machine(v)
        return v

    @field_serializer("machine", mode="wrap")
    def _serialize_machine(
        self, value: Any, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> Any:
        if not isinstance(value, Machine):
            return handler(value)
        if (info.context or {}).get("matRad"):
            return value.name  # matRad's pln.machine names the base data file
        # The field's Machine schema would drop the subclass fields (kernels, energies, ...).
        # Only the explicitly set fields are kept so that validation restores the same
        # fields_set, which e.g. decides whether tissue classes are derived from the kernels.
        # The radiation mode is always kept, as validation picks the machine class by it.
        dumped = value.model_dump(
            mode=info.mode,
            by_alias=info.by_alias,
            exclude_unset=True,
            exclude_defaults=info.exclude_defaults,
            exclude_none=info.exclude_none,
            round_trip=info.round_trip,
            context=info.context,
        )
        mode_field = type(value).model_fields["radiation_mode"]
        mode_key = (mode_field.serialization_alias or mode_field.alias) if info.by_alias else None
        dumped.setdefault(mode_key or "radiation_mode", value.radiation_mode)
        return dumped

    @field_validator("scenarios", mode="before")
    @classmethod
    def _validate_scenarios(cls, v: Any) -> ScenarioModel:
        """
        Validate the scenario model (name, dictionary, model instance or ScenarioSet).

        Raises
        ------
        ValueError
            If the value is not a valid scenario model definition.
        """
        try:
            return validate_scenario_model(v)
        except ValueError as exc:
            raise ValueError(
                "scenarios must be a ScenarioModel, a ScenarioSet, a model name or a model "
                "dictionary"
            ) from exc

    @property
    def mult_scen(self) -> ScenarioModel:
        """Deprecated alias of :attr:`scenarios` (matRad name), kept for one release."""
        warnings.warn(
            "Plan.mult_scen is deprecated; use Plan.scenarios.", DeprecationWarning, stacklevel=2
        )
        return self.scenarios

    @mult_scen.setter
    def mult_scen(self, value: Any) -> None:
        warnings.warn(
            "Plan.mult_scen is deprecated; use Plan.scenarios.", DeprecationWarning, stacklevel=2
        )
        self.scenarios = value

    @field_validator("prop_stf", "prop_opt", "prop_dose_calc", "prop_seq", mode="before")
    @classmethod
    def _coerce_empty_prop(cls, v: Any) -> Dict[str, Any]:
        """Coerce missing/empty property blocks to an empty dict.

        MATLAB ``.mat`` round-trips turn an empty ``{}`` struct into ``None`` (or an
        empty array); accept those so a saved plan re-validates.
        """
        if v is None or (hasattr(v, "__len__") and len(v) == 0):
            return {}
        return v

    @field_validator("prop_stf", "prop_opt", "prop_dose_calc", "prop_seq", mode="after")
    @classmethod
    def validate_prop(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate the workflow property dictionaries.

        Will try to convert to snake_case if camelCase is used.

        Parameters
        ----------
        v : Dict[str, Any]
            The properties of the plan to be validated.

        Returns
        -------
        Dict[str, Any]
            The validated properties of the plan.
        """

        if not v:
            return {}

        # Convert camelCase to snake_case
        return {to_snake(k): v for k, v in v.items()}

    @property
    def result_dose_factor(self) -> int:
        """Factor from per-fraction (dij) doses to reported doses under ``dose_convention``."""
        return self.num_of_fractions if self.dose_convention == "total" else 1

    def to_matrad(self, context: str = "mat-file") -> Any:
        """
        Create a dictionary ready to save the Plan model to a mat-file.

        Returns
        -------
            Dict: A dictionary containing the data of the Plan model in a format suitable for
            saving to a mat-file.
        """

        pln_dict = super().to_matrad(context=context)
        pln_dict["numOfFractions"] = float(pln_dict["numOfFractions"])
        for key in ("propStf", "propOpt", "propDoseCalc", "propSeq"):
            pln_dict[key] = {to_camel(k): v for k, v in pln_dict[key].items()}
        if isinstance(self.bio_model, BiologicalModel) and self.bio_model.parameters:
            # Keep matRad's established string-valued bioModel field while retaining
            # pyRadPlan's model configuration for a lossless .mat round trip.
            pln_dict["bioModelParameters"] = self.bio_model.parameters
        return pln_dict


class PhotonPlan(Plan):
    """
    Class representing a photon treatment plan.

    Attributes
    ----------
    Inherits all attributes from Plan.

    Methods
    -------
    radiation_mode : str
        Returns the radiation mode as 'photons'.
    """

    radiation_mode: str = "photons"

    @field_validator("radiation_mode", mode="after")
    @classmethod
    def validate_radiation_mode(cls, v: str) -> str:
        """
        Validate the radiation mode for a PhotonPlan.

        Parameters
        ----------
        v : str
            The radiation mode to be validated.

        Returns
        -------
        str
            The validated radiation mode.

        Raises
        ------
        ValueError
            If the radiation mode is not "photons".
        """
        if v != "photons":
            raise ValueError('radiation_mode for PhotonPlan must be "photons"')
        return v


class IonPlan(Plan):
    """
    Class representing an ion treatment plan.

    Attributes
    ----------
    ionType : str
        Type of ion used in the plan.
    Inherits all other attributes from Plan.

    Methods
    -------
    radiation_mode : str
        Returns the radiation mode as the ion type.
    """

    available_radiation_modes: ClassVar[List[str]] = [
        "protons",
        "helium",
        "carbon",
        "oxygen",
        "VHEE",
    ]

    radiation_mode: str = Field(
        default="protons", pattern="^(protons|helium|carbon|oxygen|VHEE)$", validate_default=True
    )

    @field_validator("radiation_mode", mode="after")
    @classmethod
    def validate_radiation_mode(cls, v: str) -> str:
        """
        Validate the radiation mode for IonPlan.

        Parameters
        ----------
        cls : class
            The class object.
        v : str
            The radiation mode to be validated.

        Returns
        -------
        str
            The validated radiation mode.

        Raises
        ------
        ValueError
            If the radiation mode is not one of the available radiation modes.
        """
        if v not in cls.available_radiation_modes:
            raise ValueError(
                f"radiation_mode for IonPlan must be one of {cls.available_radiation_modes}"
            )
        return v


def create_pln(data: Union[Dict[str, Any], Plan, None] = None, **kwargs) -> Plan:
    """
    Create a Plan object (factory function).

    Parameters
    ----------
    data : Union[Dict[str, Any], None]
        Dictionary containing the data to create the Plan object.
    **kwargs
        Arbitrary keyword arguments.

    Returns
    -------
    Plan
        A Plan object.

    Raises
    ------
    ValueError
        If the radiation mode is unknown or empty.
    """
    data = deepcopy(decode_input(data))
    if data:
        # If data is already a Plan object, return it directly
        if isinstance(data, Plan):
            return data

        # obtain the radiation mode if we have a dictionary at our hands
        # (camelCase keys stem from matRad structs)
        radiation_mode = data.get("radiation_mode")
        if radiation_mode is None:
            radiation_mode = data.get("radiationMode")

        bio_model_parameters = data.pop("bioModelParameters", None)
        if "bioModel" in data:
            data["bio_model"] = bio_model_spec_from_matrad(data.pop("bioModel"))
        if bio_model_parameters:
            bio_model = data.get("bio_model")
            if isinstance(bio_model, str):
                data["bio_model"] = {"model": bio_model, **bio_model_parameters}
            elif isinstance(bio_model, dict):
                data["bio_model"] = {**bio_model, **bio_model_parameters}
        # None lets the plan pick the default of its (possibly defaulted) radiation mode
        data["bio_model"] = data.get("bio_model") or None

        if radiation_mode == "photons":
            return PhotonPlan.model_validate(data)
        # radiation_mode in ['protons', 'helium', 'carbon', 'oxygen']:
        return IonPlan.model_validate(data)
        # raise ValueError(f"Unknown radiation mode: {radiation_mode}")
    radiation_mode = kwargs.get("radiation_mode", "")
    if radiation_mode == "photons":
        return PhotonPlan(**kwargs)
    if radiation_mode in IonPlan.available_radiation_modes:
        return IonPlan(**kwargs)
    raise ValueError(f"Unknown radiation mode: {radiation_mode}")


def validate_pln(plan: Union[Dict[str, Any], Plan, None] = None, **kwargs) -> Plan:
    """
    Validate a Plan object.

    Synonym to create_pln but should be used in validation context.

    Parameters
    ----------
    plan : Union[Dict[str, Any], Plan, None], optional
        Dictionary containing the data to create the Plan object, by default None.
    **kwargs
        Arbitrary keyword arguments.

    Returns
    -------
    Plan
        A validated Plan object.

    Raises
    ------
    ValueError
        If the radiation mode is unknown or empty.
    """
    return create_pln(plan, **kwargs)
