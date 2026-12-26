"""Base class for outcome (e.g. NTCP) model objectives."""

from abc import abstractmethod
from copy import deepcopy
from typing import Any, ClassVar, Optional
import logging

import array_api_compat
import numpy as np
from pydantic import Field, PrivateAttr, ValidationInfo, model_validator

from pyRadPlan.core import xp_utils
from pyRadPlan.optimization.objectives._objective import Objective

from ._features import indices_on_device

logger = logging.getLogger(__name__)

#: ``model`` of an objective whose model was passed as an object.
PRELOADED = "<preloaded>"


class OutcomeObjective(Objective):
    """Objective returning a predicted outcome probability of the dose.

    The model sees the dose of the VOI the objective is attached to, with 0 Gy
    everywhere else. To feed it the full dose, attach it to a helper VOI covering the
    dose grid with ``overlap_handling="ignore"``.

    The optimizer works on per-fraction dose. For a model trained on total-course dose,
    pass ``num_of_fractions`` when the plan uses the per-fraction dose convention; with
    the total-dose convention it is taken from the plan unless given explicitly.

    Subclasses implement :meth:`_predict` and :meth:`_predict_with_gradient` on the
    full dose grid.

    Creating an objective with a model name or folder loads the model, which can run code.
    An objective read from data (:func:`get_objective` with a dictionary, a workspace file)
    therefore only keeps the reference until :meth:`load_model` is called.

    Parameters
    ----------
    monitor_only : bool
        Return 0 and a zero gradient, but still record the predicted probability.
    warmup_iterations : int
        Number of gradient evaluations during which the objective behaves like
        *monitor_only*. The gradient is zero for the first ``warmup_iterations`` gradient
        evaluations, and the value is 0 as long as fewer than ``warmup_iterations``
        gradient evaluations have completed. Value and gradient therefore agree for
        solvers that evaluate the objective before the gradient in each iteration, however
        often the objective is evaluated in between (line search).
    num_of_fractions : int, optional
        For models trained on total-course dose: the per-fraction dose is multiplied by
        this before it reaches the model.
    """

    has_hessian: ClassVar[bool] = False
    selectable: ClassVar[bool] = False
    #: Field that is set once the model is loaded, None if there is nothing to load.
    _loaded_field: ClassVar[Optional[str]] = None

    monitor_only: bool = Field(default=False)
    warmup_iterations: int = Field(default=0, ge=0)
    num_of_fractions: Optional[int] = Field(default=None, gt=0)

    _history: list[float] = PrivateAttr(default_factory=list)
    _final: Optional[float] = PrivateAttr(default=None)
    _iteration: int = PrivateAttr(default=0)
    # VOI voxel indices on the dose grid; None when the VOI covers the whole grid.
    _dose_index: Any = PrivateAttr(default=None)
    _dose_index_cache: dict = PrivateAttr(default_factory=dict)
    _dose_n: Optional[int] = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _load(cls, data: Any, info: ValidationInfo) -> Any:
        """Load the model, unless it is loaded already or the data must not decide that."""
        if cls._loaded_field is None or not isinstance(data, dict) or data.get("model") is None:
            return data
        # Assigning to a field validates all fields of the instance, loaded or not
        if cls._loaded_field in data:
            return data
        if isinstance(data["model"], str) and (info.context or {}).get("load_model") is False:
            return data
        return {**data, **cls._load_handles(data)}

    @classmethod
    def _load_handles(cls, data: dict) -> dict:
        """Load ``data["model"]`` and return the fields that hold it."""
        raise NotImplementedError

    @property
    def is_loaded(self) -> bool:
        """Whether the model is loaded; not after reading the objective from a file."""
        return self._loaded_field is None or getattr(self, self._loaded_field) is not None

    def load_model(self) -> None:
        """Load the model named by ``model`` of an objective that was read from data.

        This can run code from that model or folder, so check ``model`` first.
        """
        if self.is_loaded:
            return
        if self.model == PRELOADED:
            raise ValueError(
                f"The model of this {self.name} objective was passed as an object, which is not "
                "saved with a workspace. Create the objective again with the model."
            )
        data = {name: getattr(self, name) for name in type(self).model_fields}
        self.__dict__.update(self._load_handles(data))

    def setup(self, ct, cst) -> None:
        """Check that the model is loaded."""
        super().setup(ct, cst)
        if not self.is_loaded:
            raise RuntimeError(
                f"The model {self.model!r} of the {self.name} objective is not loaded, as the "
                "objective was read from data and loading can run the model's code. If you "
                "trust it, call the objective's load_model(); otherwise remove the objective."
            )

    def __deepcopy__(self, memo=None):
        """Copy the data fields, but share runtime handles (models, extractors).

        The handles, i.e. the fields excluded from serialization and the private
        attributes, don't deepcopy reliably.
        """
        data = {
            name: deepcopy(getattr(self, name), memo)
            for name, field in type(self).model_fields.items()
            if not field.exclude
        }
        copied = self.model_copy(update=data)
        copied._history = list(self._history)
        return copied

    def normalize_to_fraction_num(self, num_of_fractions: int):
        """Take the fraction number of a total-dose plan unless one was given explicitly."""
        if self.num_of_fractions is None:
            self.num_of_fractions = num_of_fractions
        return super().normalize_to_fraction_num(num_of_fractions)

    @property
    def history(self) -> list[float]:
        """Predicted probabilities of all objective evaluations of this optimization.

        With a robustness operator the objective is evaluated per scenario, so the entries
        of the scenarios follow each other and are not told apart.
        """
        return self._history

    @property
    def final_value(self) -> Optional[float]:
        """Predicted probability at the solution the optimizer returned, None if unknown."""
        return self._final

    @property
    def active(self) -> bool:
        """Whether the last gradient of this optimization steered the plan.

        False when *monitor_only* or when the optimization ended during the warmup.
        """
        warming_up = 0 < self.warmup_iterations and self._iteration <= self.warmup_iterations
        return not (self.monitor_only or warming_up)

    def take_final_evaluation(self, start: int) -> None:
        """Make the predictions recorded from *start* on the evaluation at the solution.

        They leave the history; the first one (of the first scenario) is
        :attr:`final_value`.
        """
        final = self._history[start:]
        del self._history[start:]
        self._final = final[0] if final else None

    def preprocess_image_reference_parameters(self, target_grid, index_list=None) -> None:
        """Set up the dose grid; called once per optimization."""
        super().preprocess_image_reference_parameters(target_grid, index_list)
        self._history = []
        self._final = None
        self._iteration = 0
        self._dose_n = int(np.prod(target_grid.dimensions))
        covers_grid = index_list is None or np.size(index_list) == self._dose_n
        self._dose_index = None if covers_grid else xp_utils.to_numpy(index_list)
        self._dose_index_cache = {}
        self._set_dose_grid(target_grid)

    def compute_objective(self, dose_values):
        """Compute the predicted probability; 0 when *monitor_only* or warming up."""
        xp = array_api_compat.array_namespace(dose_values)
        prob = self._predict(self._to_full_grid(dose_values, xp))
        self._history.append(prob)

        inactive = self.monitor_only or self._iteration < self.warmup_iterations
        value = 0.0 if inactive else prob
        return xp.asarray(
            value, dtype=dose_values.dtype, device=array_api_compat.device(dose_values)
        )

    def compute_gradient(self, dose_values):
        """Compute the gradient of the predicted probability w.r.t. dose."""
        xp = array_api_compat.array_namespace(dose_values)
        self._iteration += 1

        if self.monitor_only or self._iteration <= self.warmup_iterations:
            if self._iteration == self.warmup_iterations and not self.monitor_only:
                logger.info(
                    "%s warmup complete after %d iterations.", self.name, self.warmup_iterations
                )
            return xp.zeros(
                array_api_compat.size(dose_values),
                dtype=dose_values.dtype,
                device=array_api_compat.device(dose_values),
            )

        _, grad = self._predict_with_gradient(self._to_full_grid(dose_values, xp))
        return self._from_full_grid(grad * (self.num_of_fractions or 1), dose_values, xp)

    def report_info(self) -> dict:
        """Return the probability history of the last optimization and its final value.

        The final value comes with whether the objective was :attr:`active`.
        """
        info = {"history": list(self._history)} if self._history else {}
        if self._final is not None:
            info["value"] = self._final
            info["active"] = self.active
        return info

    def _set_dose_grid(self, dose_grid) -> None:
        """Set up model-specific dose grid handling."""

    @abstractmethod
    def _predict(self, dose) -> float:
        """Predict the probability for a full-grid dose."""

    @abstractmethod
    def _predict_with_gradient(self, dose) -> tuple[float, Any]:
        """Predict the probability and its full-grid gradient, in the namespace of ``dose``."""

    def _to_full_grid(self, dose_values, xp):
        """Scatter VOI dose onto the full dose grid and scale it to model dose."""
        if self._dose_index is not None:
            full = xp.zeros(
                self._dose_n, dtype=dose_values.dtype, device=array_api_compat.device(dose_values)
            )
            dose_values = xp_utils.scatter(full, self._device_dose_index(dose_values), dose_values)
        if self.num_of_fractions is not None:
            dose_values = dose_values * self.num_of_fractions
        return dose_values

    def _from_full_grid(self, grad_full, dose_values, xp):
        """Gather a full-grid gradient back to the VOI voxels."""
        if self._dose_index is None:
            return grad_full
        return xp.take(grad_full, self._device_dose_index(dose_values))

    def _device_dose_index(self, dose_values):
        return indices_on_device(self._dose_index_cache, self._dose_index, dose_values)
