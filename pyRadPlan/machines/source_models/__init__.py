"""Virtual source models of treatment heads, ported from matRad."""

from ._base import (
    BoundSourceModel,
    ElectronContamination,
    ElectronLateralPart,
    OutputCorrection,
    VirtualSourceModel,
)
from ._context import SourceModelContext
from ._factory import (
    VirtualSourceModels,
    VirtualSourceModelUnion,
    bind_source_model,
    select_source_model,
    validate_source_model,
    validate_source_models,
)
from ._head_geometry import (
    BeamGeometry,
    CollimatorAperture,
    HeadGeometry,
    check_collimator_planes,
)
from ._numerics import radial_gaussian_blur
from ._tacke import BoundTackeSourceModel, TackeSourceModel
from ._two_source import (
    BoundTwoSourceModel,
    HornIntensity,
    IntensityProfile,
    PhotonSource,
    TableIntensity,
    TwoSourceModel,
    evaluate_intensity,
)

__all__ = [
    "BeamGeometry",
    "BoundSourceModel",
    "BoundTackeSourceModel",
    "BoundTwoSourceModel",
    "CollimatorAperture",
    "ElectronContamination",
    "ElectronLateralPart",
    "HeadGeometry",
    "HornIntensity",
    "IntensityProfile",
    "OutputCorrection",
    "PhotonSource",
    "SourceModelContext",
    "TableIntensity",
    "TackeSourceModel",
    "TwoSourceModel",
    "VirtualSourceModel",
    "VirtualSourceModels",
    "VirtualSourceModelUnion",
    "bind_source_model",
    "check_collimator_planes",
    "evaluate_intensity",
    "radial_gaussian_blur",
    "select_source_model",
    "validate_source_model",
    "validate_source_models",
]
