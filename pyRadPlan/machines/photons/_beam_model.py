"""All data of one photon beam quality."""

import warnings
from collections.abc import Mapping
from typing import Any, Optional

from pydantic import Field, field_validator
from typing_extensions import Self

from .._common import MachineDataModel, as_scalar, is_empty
from ..source_models import VirtualSourceModels
from ..source_models._factory import _MODELS as _SOURCE_MODEL_TYPES
from ..spectra import FluenceSpectrumUnion
from ..spectra._factory import _SPECTRA as _SPECTRUM_TYPES
from ._svd_kernel import PhotonSVDKernel

# Fields of matRad's machine.data that belong to the pencil beam kernel ("energy" is shared)
_KERNEL_KEYS = frozenset(
    key
    for name, field in PhotonSVDKernel.model_fields.items()
    if name != "energy"
    for key in (name, field.alias)
) | {"kernel"}

# (accepted keys of which one is needed) for complete kernel data
_REQUIRED_KERNEL_KEYS = (
    ("m",),
    ("betas", "kernel_betas"),
    ("primaryFluence", "primary_fluence"),
    ("kernelPos", "kernel_pos"),
    ("kernel", "kernel_data"),
)


class PhotonBeamModel(MachineDataModel):
    """
    All data of one photon beam quality, i.e. of matRad's ``machine.data``.

    Attributes
    ----------
    energy : float
        Nominal energy [MV].
    has_flattening_filter : bool
        False for a flattening filter free beam.
    pb_kernel : PhotonSVDKernel, optional
        Pencil beam kernel data.
    spectra : dict of str to FluenceSpectrum
        Fluence spectra by id, e.g. ``"total"``, ``"primary"`` or ``"electronContamination"``.
    source_models : dict of str to VirtualSourceModel
        Virtual source models by their type, ``"tacke"`` or ``"twoSource"``.
    """

    energy: float = Field(ge=0.0, description="Nominal energy [MV]")
    has_flattening_filter: bool = True
    pb_kernel: Optional[PhotonSVDKernel] = None
    spectra: dict[str, FluenceSpectrumUnion] = Field(default_factory=dict)
    source_models: VirtualSourceModels = Field(default_factory=dict)

    @field_validator("has_flattening_filter", mode="before")
    @classmethod
    def _flattened_if_empty(cls, value: Any) -> Any:
        return True if is_empty(value) else value

    @field_validator("spectra", mode="before")
    @classmethod
    def _no_spectra_if_empty(cls, value: Any) -> Any:
        return {} if is_empty(value) else value

    @classmethod
    def from_matrad(cls, data: Mapping[str, Any]) -> Self:
        """
        Split matRad's ``machine.data`` of a photon machine.

        Spectra and source models of unknown types, as newer matRad files may hold, are
        skipped with a warning; unknown fields are ignored with a warning. A legacy
        ``energySpectrum`` is used as spectrum ``"total"`` if ``spectra`` has none.

        Parameters
        ----------
        data : mapping
            The struct of one beam quality; it is not changed. Without any pencil beam field
            ``pb_kernel`` is None.

        Returns
        -------
        PhotonBeamModel

        Raises
        ------
        ValueError
            For several energies, incomplete kernel data or invalid data of a known type.
        """
        if not isinstance(data, Mapping):
            raise ValueError("The photon machine data must be a struct / dictionary.")
        data = dict(data)
        try:
            energy = as_scalar(data.pop("energy", None))
        except ValueError:
            energy = None
        if energy is None:
            raise ValueError(
                "The photon machine data needs one nominal energy (one beam quality)."
            )

        kernel = {key: data.pop(key) for key in list(data) if key in _KERNEL_KEYS}
        if kernel:
            missing = [
                keys[0] for keys in _REQUIRED_KERNEL_KEYS if not any(key in kernel for key in keys)
            ]
            if missing:
                raise ValueError(
                    f"Incomplete pencil beam kernel data, missing: {', '.join(missing)}."
                )
            kernel = PhotonSVDKernel.from_matrad({"energy": energy, **kernel})

        spectra = data.pop("spectra", None)
        spectra = {} if is_empty(spectra) else spectra
        if isinstance(spectra, Mapping):
            spectra = {
                name: spectrum
                for name, spectrum in spectra.items()
                if _is_supported_spectrum(spectrum, name)
            }
        legacy = [data.pop(key) for key in ("energySpectrum", "energy_spectrum") if key in data]
        if (
            legacy
            and not is_empty(legacy[0])
            and isinstance(spectra, dict)
            and "total" not in spectra
            and _is_supported_spectrum(legacy[0], "total")
        ):
            spectra["total"] = legacy[0]

        source_models = [data.pop(key) for key in ("sourceModels", "source_models") if key in data]
        source_models = source_models[0] if source_models else {}
        if isinstance(source_models, Mapping):
            unknown = [key for key in source_models if key not in _SOURCE_MODEL_TYPES]
            if unknown:
                warnings.warn(
                    f"Skipping source models of unknown type: {', '.join(map(str, unknown))}."
                )
            source_models = {k: v for k, v in source_models.items() if k not in unknown}

        # what is left are the flattening filter flag and unknown fields, which warn
        return cls.model_validate(
            {
                **data,
                "energy": energy,
                "pb_kernel": kernel or None,
                "spectra": spectra,
                "source_models": source_models,
            }
        )


def _is_supported_spectrum(spectrum: Any, name: str) -> bool:
    """Whether a stored spectrum is of a known type; warns if not."""
    kind = spectrum.get("type") if isinstance(spectrum, Mapping) else None
    if isinstance(kind, str) and kind and kind not in _SPECTRUM_TYPES:
        warnings.warn(f"Skipping spectrum '{name}' of unknown type '{kind}'.")
        return False
    return True
