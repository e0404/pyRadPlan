"""Constant relative biological effectiveness (RBE) model."""

from typing import Any, ClassVar

from pydantic import field_validator

from pyRadPlan.biology.models._base import BiologicalModel
from pyRadPlan.biology.models._evaluator import BioModelEvaluator, ParametricEvaluator


class ConstantRBEModel(BiologicalModel):
    """
    Biological model applying a single, spatially uniform RBE.

    RBE-weighted dose is ``rbe * physical_dose``; no LQ parameters are produced. The dose
    engine stores the model on the dij (``dij.bio_model``, exposed as ``dij.rbe``) so that
    quantities and results are derived from the physical dose influence matrix alone.

    Parameters
    ----------
    rbe : float, optional
        Constant RBE factor. Defaults to ``1.1``, the clinically adopted proton value.
    """

    model = "constant_rbe"
    name = "Constant RBE"
    description = "Physical dose weighted with one constant RBE (1.1 for protons)."
    model_aliases: ClassVar[tuple[str, ...]] = ("constRBE",)
    matrad_name: ClassVar[str] = "constRBE"
    required_quantities = ("physical_dose",)
    possible_radiation_modes = ("photons", "protons", "helium", "carbon", "oxygen", "VHEE")
    default_report_quantity = "rbe_x_dose"
    # RBE is applied through dij.rbe, not returned as an evaluator quantity.
    output_quantities = ()

    rbe: float = 1.1

    @field_validator("rbe")
    @classmethod
    def _rbe_is_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Constant RBE must be positive.")
        return value

    def evaluator(self, machine: Any, voxel_params: dict[str, Any]) -> BioModelEvaluator:
        """Create the evaluator of this model for this machine."""
        return ParametricEvaluator(self)
