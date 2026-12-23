from typing import Any, Optional, ClassVar, cast, List
import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from pydantic import (
    Field,
    field_validator,
    model_validator,
    ValidatorFunctionWrapHandler,
    ValidationError,
)

from pyRadPlan.machines.base import ExternalBeamMachine, MLC
from ._energy_spectrum import PhotonEnergySpectrum
from ._svd_kernel import PhotonSVDKernel


class PhotonLINAC(ExternalBeamMachine):
    """
    Machine Model for Photon LINAC-like Machines.

    Defines minimum meta-data a photon LINAC machine must hold
    Provides multiple data storage formats, currently supported
    - SVD Kernel Data (Bortfeld 1993, 10.1118/1.597070).

    Attributes
    ----------
    scd : float
        The source-to-collimator distance of the machine
    pb_kernels : dict[float, PhotonSVDKernel]
        Pencil-beam kernels for the machine
    energy_spectra : dict[float, PhotonEnergySpectrum], optional
        Photon energy spectra of the machine by energy [MV], from the ``energySpectrum`` of a
        matRad machine file (bin energies [MeV] and relative fluence). They weight the
        monoenergetic kernels of the collapsed cone engine.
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
    """

    # Defining some naming properties (must keep type annotations when overriding pydantic fields)
    name: str = Field(default="Generic", alias="machine")
    key: str = "photon_linac_generic"
    radiation_mode: str = Field(default="photons", pattern="^(photons)$", validate_default=True)
    _possible_radiation_modes: ClassVar[List[str]] = ["photons"]

    # Machine geometry
    scd: float = Field(ge=0.0, description="Source to collimator distance", alias="SCD")

    # Optionally we can have pencil-beam kernels
    pb_kernels: Optional[dict[float, PhotonSVDKernel]] = None

    # Photon energy spectra by machine energy
    energy_spectra: Optional[dict[float, PhotonEnergySpectrum]] = None

    # Commissioning data
    of: Optional[NDArray] = Field(default=None, description="Output Factor")
    tpr: Optional[NDArray] = Field(default=None, description="Tissue-to-phantom-Ratio")

    # Beam limiting device
    mlc: Optional[MLC] = Field(default=None, description="Multi-leaf collimator of the machine.")

    # TODO: Beam model descriptions for Monte Carlo

    @classmethod
    def _parse_tabulated_energy_data_from_mat(
        cls, tabulated_energy_data: dict, returned_data: dict
    ):
        """Parse the tabulated energy data from a matRad machine file."""

        super(PhotonLINAC, cls)._parse_tabulated_energy_data_from_mat(
            tabulated_energy_data, returned_data
        )

        # parse the energy spectrum, which belongs to the (single) energy of the file
        spectrum = tabulated_energy_data.pop("energySpectrum", None)
        if spectrum is not None:
            if returned_data["energies"].size != 1:
                raise ValueError("An energy spectrum needs a machine file with a single energy.")
            returned_data["energy_spectra"] = {float(returned_data["energies"][0]): spectrum}

        # parse kernel
        # returned_data["scd"] = tabulated_energy_data.get("scd", 0.0)
        returned_data["pb_kernels"] = tabulated_energy_data

    @field_validator("pb_kernels", mode="wrap")
    @classmethod
    def validate_pb_kernels(cls, v: Any, handler: ValidatorFunctionWrapHandler) -> PhotonSVDKernel:
        try:
            pb_kernels = handler(v)
        except ValidationError as err:
            # If we have a dict, we try to convert it to a PhotonSVDKernel object
            if isinstance(v, dict):
                # This check tries to check if we have a matRad kernel data set
                if "kernel" in v and "kernel_data" not in v:
                    try:
                        kernel = cast(dict, v["kernel"])
                        v["kernel_ssds"] = np.asarray(kernel.pop("SSD"), dtype=np.float64)
                        kernel_list = [
                            np.asarray(kernel.pop(f"kernel{i}"), dtype=np.float64)
                            for i in range(1, len(kernel) + 1)
                        ]
                        v["kernel_data"] = np.ascontiguousarray(
                            np.moveaxis(np.asarray(kernel_list), 0, 1)
                        )

                        # kernel dictionary by energy
                        v = {float(v["energy"]): v}
                    except Exception as exc:
                        raise ValueError("Could not parse matRad kernel data") from exc

                    pb_kernels = handler(v)
                else:
                    # Otherwise we don't know what to do
                    raise err
            else:
                raise err

        return cast(dict[float, PhotonSVDKernel], pb_kernels)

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
            # Written to __dict__: assignment validation would rerun this validator.
            self.__dict__["pb_kernels"] = {
                energy: kernel.model_copy(update={"kernel_data": 4.0 * kernel.kernel_data})
                for energy, kernel in self.pb_kernels.items()
            }
            self.__dict__["version"] = 2
            self.__pydantic_fields_set__.add("version")
        return self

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
        if self.pb_kernels is None:
            raise ValueError("No pencil beam kernels available for this machine.")
        return self.pb_kernels[energy]

    def get_energy_spectrum(self, energy: float) -> Optional[PhotonEnergySpectrum]:
        """Get the photon energy spectrum for a specific energy value.

        Parameters
        ----------
        energy : float
            Energy value to search for

        Returns
        -------
        PhotonEnergySpectrum or None
            The spectrum of the machine energy matching ``energy``, ``None`` if the machine
            has no spectrum for it
        """
        for key, spectrum in (self.energy_spectra or {}).items():
            if np.isclose(key, energy, rtol=0.0, atol=1e-6):
                return spectrum
        return None
