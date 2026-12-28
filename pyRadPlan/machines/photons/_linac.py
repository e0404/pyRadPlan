from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Optional, ClassVar, List, Union

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from pyRadPlan.machines.base import ExternalBeamMachine, MLC
from .._common import is_empty
from ..source_models import (
    BeamGeometry,
    BoundSourceModel,
    HeadGeometry,
    SourceModelContext,
    VirtualSourceModel,
    bind_source_model,
    select_source_model,
)
from ..spectra import FluenceSpectrum
from ._beam_model import PhotonBeamModel
from ._svd_kernel import PhotonSVDKernel

_ENERGY_TOLERANCE = 1e-6  # MV


class PhotonLINAC(ExternalBeamMachine):
    """
    Machine Model for Photon LINAC-like Machines.

    Defines minimum meta-data a photon LINAC machine must hold. The data of each beam quality
    is held in a :class:`PhotonBeamModel`: pencil beam kernels (SVD kernel data of Bortfeld
    1993, 10.1118/1.597070), fluence spectra and virtual source models.

    Attributes
    ----------
    scd : float
        The source-to-collimator distance of the machine
    beam_models : dict[float, PhotonBeamModel]
        Data of each beam quality by its nominal energy [MV]. The keys are the ``energies``.
    head_geometry : Optional[HeadGeometry]
        Distances of the components of the treatment head.
    pb_kernels : Mapping[float, PhotonSVDKernel] or None
        Read-only view of the pencil beam kernels of ``beam_models``.
    of : np.ndarray
        Output factor data
    tpr : np.ndarray
        Tissue-to-phantom ratio data
    mlc : Optional[MLC]
        Multi-leaf collimator of the machine (leaf width, number of leaf
        pairs)

    Notes
    -----
    Version-1 machine data is converted on validation: the pencil-beam kernels are rescaled
    by 4 to the version-2 convention and the machine then reports ``version == 2``, so that
    validating it or its dump again does not rescale the kernels a second time.

    Data holding ``pb_kernels`` instead of ``beam_models`` (dumps, workspaces and pickles of
    earlier pyRadPlan versions) is converted to ``beam_models``.
    """

    # Defining some naming properties (must keep type annotations when overriding pydantic fields)
    name: str = Field(default="Generic", alias="machine")
    key: str = "photon_linac_generic"
    radiation_mode: str = Field(default="photons", pattern="^(photons)$", validate_default=True)
    _possible_radiation_modes: ClassVar[List[str]] = ["photons"]

    # Machine geometry
    scd: float = Field(ge=0.0, description="Source to collimator distance", alias="SCD")
    head_geometry: Optional[HeadGeometry] = Field(
        default=None, description="Geometry of the treatment head."
    )

    # Data of the beam qualities
    beam_models: dict[float, PhotonBeamModel] = Field(default_factory=dict)

    # Commissioning data
    of: Optional[NDArray] = Field(default=None, description="Output Factor")
    tpr: Optional[NDArray] = Field(default=None, description="Tissue-to-phantom-Ratio")

    # Beam limiting device
    mlc: Optional[MLC] = Field(default=None, description="Multi-leaf collimator of the machine.")

    @classmethod
    def _parse_tabulated_energy_data_from_mat(
        cls, tabulated_energy_data: dict, returned_data: dict
    ):
        """Parse the tabulated energy data from a matRad machine file."""

        super(PhotonLINAC, cls)._parse_tabulated_energy_data_from_mat(
            tabulated_energy_data, returned_data
        )

        beam_model = PhotonBeamModel.from_matrad(tabulated_energy_data)
        returned_data["beam_models"] = {beam_model.energy: beam_model}

    @field_validator("head_geometry", mode="before")
    @classmethod
    def _no_head_geometry_if_empty(cls, value: Any) -> Any:
        return None if is_empty(value) else value

    @model_validator(mode="before")
    @classmethod
    def _beam_models_input(cls, data: Any) -> Any:
        """Convert ``pb_kernels`` input and fill missing ``energies`` from the beam models."""
        if not isinstance(data, dict) or ("meta" in data and "data" in data):
            return data
        legacy_keys = [key for key in ("pb_kernels", "pbKernels") if key in data]
        models_key = next((key for key in ("beam_models", "beamModels") if key in data), None)
        if not legacy_keys and (models_key is None or "energies" in data):
            return data

        data = dict(data)
        kernels = [data.pop(key) for key in legacy_keys]
        kernels = next((value for value in kernels if value is not None), None)
        if kernels is not None:
            converted = _beam_models_from_kernels(kernels)
            if models_key is None:
                if converted:
                    # beam qualities without kernel
                    for energy in _as_energies(data.get("energies")):
                        if _match_energy(converted, energy) is None:
                            converted[energy] = PhotonBeamModel(energy=energy)
                models_key = "beam_models"
                data[models_key] = converted
            else:
                _check_same_kernels(converted, data[models_key])
        if models_key is not None and "energies" not in data and data[models_key]:
            data["energies"] = np.array([float(key) for key in data[models_key]])
        return data

    @model_validator(mode="after")
    def _match_beam_models_to_energies(self) -> Self:
        """Check that the beam models are those of ``energies`` and key them by these."""
        if not self.beam_models:
            return self
        energies = dict.fromkeys(float(energy) for energy in np.ravel(self.energies))
        matched = {}
        for key, beam_model in self.beam_models.items():
            energy = _match_energy(energies, key)
            if energy is None or abs(beam_model.energy - key) > _ENERGY_TOLERANCE:
                break
            matched[energy] = beam_model
        if len(matched) != len(self.beam_models) or len(matched) != np.size(self.energies):
            raise ValueError(
                "The beam models (keys "
                f"{list(self.beam_models)}, energies "
                f"{[model.energy for model in self.beam_models.values()]}) do not match the "
                f"energies {list(energies)} of the machine."
            )
        if list(matched) != list(self.beam_models):
            # Written to __dict__: assignment validation would rerun this validator.
            self.__dict__["beam_models"] = matched
        return self

    @model_validator(mode="after")
    def _convert_legacy_kernels(self) -> Self:
        """
        Rescale version-1 pencil beam kernels to the version-2 convention, once.

        Version-1 kernels imply a hardcoded 2D convolution resolution of (0.5 mm)^2 and are
        multiplied by 4. The machine is then marked as version 2, so that validating it or its
        dump again does not rescale the kernels a second time. The kernels are replaced rather
        than modified in place, as they may be shared with the validated input.
        """
        if self.version < 2 and self.pb_kernels:
            rescaled = {}
            for energy, beam_model in self.beam_models.items():
                kernel = beam_model.pb_kernel
                if kernel is None:
                    rescaled[energy] = beam_model
                    continue
                kernel = kernel.model_copy(update={"kernel_data": 4.0 * kernel.kernel_data})
                rescaled[energy] = beam_model.model_copy(update={"pb_kernel": kernel})
            # Written to __dict__: assignment validation would rerun this validator.
            self.__dict__["beam_models"] = rescaled
            self.__dict__["version"] = 2
            self.__pydantic_fields_set__.add("version")
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("beam_models", "energies"):
            super().__setattr__(name, value)
            return
        # pydantic keeps the new value if a validator of the whole model rejects it
        previous = dict(self.__dict__)
        try:
            super().__setattr__(name, value)
        except ValueError:
            object.__setattr__(self, "__dict__", previous)
            raise

    def __setstate__(self, state: dict) -> None:
        """Restore a pickle, converting the ``pb_kernels`` of earlier pyRadPlan versions."""
        fields = state["__dict__"]
        if "pb_kernels" in fields:
            fields = dict(fields)
            beam_models = _beam_models_from_kernels(fields.pop("pb_kernels") or {})
            if beam_models:
                for energy in _as_energies(fields.get("energies")):
                    if _match_energy(beam_models, energy) is None:
                        beam_models[energy] = PhotonBeamModel(energy=energy)
            fields["beam_models"] = beam_models
            fields.setdefault("head_geometry", None)
            fields_set = set(state["__pydantic_fields_set__"])
            if "pb_kernels" in fields_set:
                fields_set = fields_set - {"pb_kernels"} | {"beam_models"}
            state = {**state, "__dict__": fields, "__pydantic_fields_set__": fields_set}
        super().__setstate__(state)

    @property
    def pb_kernels(self) -> Optional[Mapping[float, PhotonSVDKernel]]:
        """Pencil beam kernels by energy (read-only mapping); None without any."""
        kernels = {
            energy: beam_model.pb_kernel
            for energy, beam_model in self.beam_models.items()
            if beam_model.pb_kernel is not None
        }
        return MappingProxyType(kernels) if kernels else None

    @property
    def beam_geometry(self) -> BeamGeometry:
        """Distances of the beam line: SAD, SCD and head geometry."""
        return BeamGeometry(sad=self.sad, scd=self.scd, head_geometry=self.head_geometry)

    def get_kernel_by_index(self, ix_energy: int) -> PhotonSVDKernel:
        """Get the pencil beam kernel for a specific energy index.

        Parameters
        ----------
        ix_energy : int
            Index of the energy level in the stored data

        Returns
        -------
        IonPencilBeamKernel
            Pencil beam kernel data
        """
        return self.get_kernel_by_energy(self.energies[ix_energy])

    def get_kernel_by_energy(self, energy: float) -> PhotonSVDKernel:
        """Get the pencil beam kernel for a specific energy value.

        Parameters
        ----------
        energy : float
            Energy value to search for

        Returns
        -------
        IonPencilBeamKernel
            Pencil beam kernel data
        """
        kernels = self.pb_kernels
        if kernels is None:
            raise ValueError("No pencil beam kernels available for this machine.")
        return kernels[energy]

    def get_beam_model(self, energy: float) -> PhotonBeamModel:
        """
        Get the data of a beam quality.

        Parameters
        ----------
        energy : float
            Nominal energy [MV], matched within 1e-6.

        Returns
        -------
        PhotonBeamModel

        Raises
        ------
        KeyError
            If the machine has no beam model of this energy.
        """
        key = _match_energy(self.beam_models, energy)
        if key is None:
            available = ", ".join(f"{e:g}" for e in self.beam_models) or "none"
            raise KeyError(
                f"No beam model for energy {energy:g} MV; the machine has beam models for: "
                f"{available}."
            )
        return self.beam_models[key]

    def source_model_context(self, energy: float) -> SourceModelContext:
        """
        Machine data a source model of a beam quality is bound to.

        Primary fluence and penumbra are those of the pencil beam kernel, if there is one.

        Parameters
        ----------
        energy : float
            Nominal energy [MV].

        Returns
        -------
        SourceModelContext
        """
        beam_model = self.get_beam_model(energy)
        kernel = beam_model.pb_kernel
        penumbra = None
        # the default penumbra of a kernel is not a property of the machine
        if kernel is not None and "penumbra" in kernel.model_fields_set:
            penumbra = kernel.penumbra
        return SourceModelContext(
            geometry=self.beam_geometry,
            spectra=beam_model.spectra,
            primary_fluence=None if kernel is None else kernel.primary_fluence,
            penumbra=penumbra,
            energy=beam_model.energy,
            has_flattening_filter=beam_model.has_flattening_filter,
            radiation_mode=self.radiation_mode,
        )

    def get_spectrum(self, energy: float, spectrum_id: str = "total") -> FluenceSpectrum:
        """
        Get a fluence spectrum of a beam quality.

        Without a stored spectrum ``"total"`` the generic spectrum of Ali and Rogers for the
        nominal energy is returned (4 to 25 MV).

        Parameters
        ----------
        energy : float
            Nominal energy [MV].
        spectrum_id : str, optional
            Id of the spectrum.

        Returns
        -------
        FluenceSpectrum

        Raises
        ------
        ValueError
            If there is no such spectrum.
        """
        spectrum, message = self.source_model_context(energy).resolve_spectrum(spectrum_id)
        if spectrum is None:
            raise ValueError(message)
        return spectrum

    def get_source_model(self, energy: float, type: str) -> BoundSourceModel:
        """
        Get a source model of a beam quality, bound to the machine data.

        Parameters
        ----------
        energy : float
            Nominal energy [MV].
        type : str
            ``"tacke"`` or ``"twoSource"``. A Tacke model the machine does not hold is
            inferred from the pencil beam data.

        Returns
        -------
        BoundSourceModel

        Raises
        ------
        ValueError
            If the model cannot be used for the machine.
        """
        return bind_source_model(
            self.get_beam_model(energy).source_models, self.source_model_context(energy), type
        )

    def select_source_model(
        self,
        energy: float,
        requested: Union[str, dict, VirtualSourceModel, None] = None,
        supported: Sequence[str] = ("tacke", "twoSource"),
        engine_name: str = "dose engine",
    ) -> BoundSourceModel:
        """
        Select the source model of a dose engine for a beam quality.

        Parameters
        ----------
        energy : float
            Nominal energy [MV].
        requested : str, dict or VirtualSourceModel, optional
            Model type, complete model or None for the first supported type the machine
            holds, else the first that can be inferred.
        supported : sequence of str, optional
            Model types the engine can use, in the order of preference.
        engine_name : str, optional
            Name of the engine for messages.

        Returns
        -------
        BoundSourceModel

        See Also
        --------
        pyRadPlan.machines.select_source_model
        """
        return select_source_model(
            self.get_beam_model(energy).source_models,
            self.source_model_context(energy),
            requested=requested,
            supported=supported,
            engine_name=engine_name,
        )


def _match_energy(energies: Mapping[float, Any], energy: float) -> Optional[float]:
    """Find the key of ``energies`` equal to ``energy`` within the tolerance."""
    return next((key for key in energies if abs(key - energy) <= _ENERGY_TOLERANCE), None)


def _as_energies(energies: Any) -> list[float]:
    """Energies of unvalidated input; invalid values are left to the field validation."""
    if energies is None:
        return []
    return [float(energy) for energy in np.ravel(energies)]


def _beam_models_from_kernels(kernels: Any) -> dict[float, PhotonBeamModel]:
    """Turn ``pb_kernels`` (by energy, or matRad's data struct) into beam models."""
    if not isinstance(kernels, Mapping):
        raise ValueError("pb_kernels must be a dictionary of pencil beam kernels by energy.")
    if "kernel" in kernels and "energy" in kernels:
        beam_model = PhotonBeamModel.from_matrad(kernels)
        return {beam_model.energy: beam_model}
    return {
        float(energy): PhotonBeamModel(energy=float(energy), pb_kernel=kernel)
        for energy, kernel in kernels.items()
    }


def _check_same_kernels(from_kernels: dict[float, PhotonBeamModel], beam_models: Any) -> None:
    """Raise if ``pb_kernels`` and ``beam_models``, both given, hold different kernels."""
    kernels = {}
    for energy, beam_model in dict(beam_models).items():
        kernel = PhotonBeamModel.model_validate(beam_model).pb_kernel
        if kernel is not None:
            kernels[float(energy)] = kernel
    keys = [_match_energy(kernels, energy) for energy in from_kernels]
    if len(kernels) != len(from_kernels) or any(
        key is None or kernels[key] != model.pb_kernel
        for key, model in zip(keys, from_kernels.values())
    ):
        raise ValueError(
            "pb_kernels and beam_models contradict each other; give beam_models only."
        )
