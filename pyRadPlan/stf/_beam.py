from typing import Any, Optional
import numpy as np
from pydantic import (
    Field,
    model_validator,
    field_validator,
    computed_field,
    field_serializer,
    SerializationInfo,
)

from numpydantic import NDArray, Shape

from pyRadPlan.stf._beamlet import Beamlet, IonSpot, PhotonBixel
from pyRadPlan.stf._ray import Ray
from pyRadPlan.stf._beamlet import FieldShape, FieldShapeAsBLD, FieldShapeComposite
from pyRadPlan.core import PyRadPlanBaseModel
from pyRadPlan.core.xp_utils import to_numpy
from pyRadPlan.geometry import lps
from pyRadPlan.util.helpers import models2recarray


_ION_MODES = frozenset({"protons", "helium", "carbon", "oxygen"})


class Beam(PyRadPlanBaseModel):
    """
    Class representing a single beam.

    This class extends PyRadPlanBaseModel (Pydantic) and provides functionality to
    handle the steering information, including properties like gantry angle, couch angle, etc.

    Attributes
    ----------
    gantry_angle :
        The gantry angle of the beam in (°).
    couch_angle :
        The couch angle of the beam in (°).
    bixel_width :
        The width of the bixels in (mm).
    radiation_mode :
        The radiation mode of the beam (e.g. photon, proton, carbon, oxygen).
    machine :
        The machine used for the beam. (e.g. 'Generic')
    sad :
        The source to axis distance in (mm).
    iso_center :
        The isocenter of the beam in (x, y, z) coordinates.
    num_of_rays :
        The number of rays in the beam.
    ray :
        dict containing the properties of each ray.
    source_point_bev :
        The source point in BEV coordinates.
    source_point :
        The source point in (x, y, z) coordinates.
    num_of_bixels_per_ray :
        The number of bixels per ray in an array (1 x num_of_rays).
    longitudinal_spot_spacing :
        The longitudinal spot spacing in (mm).
    use_given_eq_density_cube :
        Whether the generator took the equivalent density cube from the ct instead of
        converting cube_hu. ``None`` if the generator did not record it.
    ignore_outside_densities :
        Whether the generator zeroed densities outside the cst contours before
        determining the beam geometry. ``None`` if the generator did not record it.
    total_number_of_bixels :
        The total number of bixels in the beam.

    Methods
    -------
    create_beam():
        Validate and create a Beam object.
    validate_beam():
        Validate and create a Beam object.
    """

    gantry_angle: float = Field(default=0)
    couch_angle: float = Field(default=0)  # , gt=-100, lt=100)
    bixel_width: float = Field(default=5)
    radiation_mode: str = Field(default="protons")
    machine: str = Field(default="Generic")
    sad: float = Field(alias="SAD", default=100000)
    iso_center: NDArray[Shape["3"], np.float64]
    rays: list[Ray] = Field(
        alias="ray"
    )  # alias needed for matRad import. Can also be done in the model_validator

    source_point_bev: NDArray[Shape["3"], np.float64] = Field(
        alias="sourcePoint_bev", default=([0, -10000, 0]), validate_default=True
    )
    source_point: NDArray[Shape["3"], np.float64] = Field(
        default=([0, 0, 0]), validate_default=True
    )
    longitudinal_spot_spacing: float = Field(default=2.0)

    # Density assumptions the generator used to place the beam's beamlets / energy layers.
    # ``None`` means they were not recorded (e.g. an stf imported from matRad), so the dose
    # engine cannot verify them and warns for ion beams.
    use_given_eq_density_cube: Optional[bool] = Field(default=None)
    ignore_outside_densities: Optional[bool] = Field(default=None)

    @model_validator(mode="before")
    @classmethod
    def validate_model_input(cls, data: Any) -> Any:
        # isinstance needed to exclude integers
        if isinstance(data, dict):
            if "ray" in data and isinstance(data["ray"], dict):
                ray_dict = data["ray"]

                # these are computed properties in python. Can be removed
                if "totalNumOfBixels" in ray_dict:
                    ray_dict.pop("totalNumOfBixels")
                if "numOfBixelsPerRay" in ray_dict:
                    ray_dict.pop("numOfBixelsPerRay")
                if "numOfRays" in ray_dict:
                    ray_dict.pop("numOfRays")

                length_lists = [len(v) for v in ray_dict.values() if isinstance(v, list)]

                # a beam with a single ray comes from matRad as a plain struct, not as lists
                if not length_lists:
                    data.pop("ray")
                    data["rays"] = [ray_dict]
                    return data

                # TODO: This error message might be confusing in some cases
                if len(set(length_lists)) != 1:
                    raise ValueError(
                        "All values in the 'ray' dictionary must have the same length"
                    )

                if len(set(length_lists)) == 1:
                    ray_list = []

                    for i in range(length_lists[0]):
                        ray = []

                        for key in ray_dict.keys():
                            entry = [key, ray_dict[key][i]]
                            ray.append(entry)

                        ray_list.append(dict(ray))

                    data.pop("ray")
                    data["rays"] = ray_list
        return data

    @field_validator("source_point", "source_point_bev", "iso_center", mode="before")
    @classmethod
    def validate_nparray_dtype(cls, v: Any) -> Any:
        """Validate arrays to have floating point values."""
        # NOTE: This is needed due to to_numpy not being able
        # to convert lists to numpy. Only arrays.
        # This is happening during import.
        # Latter is making sure that array is present and the right dtype!
        if not isinstance(v, list):
            v = to_numpy(v)
        v = np.asarray(v, dtype=np.float64)
        return v.reshape((3,))

    @model_validator(mode="after")
    def derive_source_points(self) -> "Beam":
        """
        Derive source points from ``sad`` and the beam angles when not explicitly given.

        Mirrors the stf generators: ``source_point_bev = (0, -sad, 0)`` rotated into LPS
        for ``source_point``. The previous static defaults were mutually inconsistent
        with ``sad``. Writes bypass validation to not re-trigger validate_assignment.
        """
        if "source_point_bev" not in self.model_fields_set:
            self.__dict__["source_point_bev"] = np.array([0.0, -self.sad, 0.0])
        if "source_point" not in self.model_fields_set:
            rotation_matrix = lps.get_beam_rotation_matrix(self.gantry_angle, self.couch_angle)
            self.__dict__["source_point"] = rotation_matrix @ self.source_point_bev
        return self

    @model_validator(mode="after")
    def specialize_beamlets(self) -> "Beam":
        """
        Give plain beamlets the type of the beam's radiation mode.

        The subclasses ``IonSpot`` and ``PhotonBixel`` have the fields of ``Beamlet``, so a
        dump does not tell them apart. Ion beams hold ``IonSpot`` and photon beams
        ``PhotonBixel`` beamlets (field shapes are kept), whatever way the stf was created.
        The class is swapped in place (the subclasses add no fields), which is much cheaper
        than rebuilding every beamlet of a large stf.
        """
        if self.radiation_mode in _ION_MODES:
            target = IonSpot
        elif self.radiation_mode == "photons":
            target = PhotonBixel
        else:
            return self
        for ray in self.rays:
            for beamlet in ray.beamlets:
                if type(beamlet) is Beamlet:
                    object.__setattr__(beamlet, "__class__", target)
        return self

    @field_validator("rays", mode="after")
    @classmethod
    def validate_rays(cls, v: list[Ray]) -> list[Ray]:
        """
        Validate the rays attribute.

        Pydantic will validate that it is a list but will also allow list of dicts
        """
        try:
            return [Ray.model_validate(ray) for ray in v]
        except TypeError as e:
            raise ValueError(f"Error validating rays: {e}")

    @computed_field
    @property
    def num_of_bixels_per_ray(self) -> np.ndarray:
        return np.array([len(ray.beamlets) for ray in self.rays])

    @computed_field
    @property
    def num_of_rays(self) -> int:
        return len(self.rays)

    @computed_field(alias="totalNumOfBixels")
    @property
    def total_number_of_bixels(self) -> int:
        return int(sum(self.num_of_bixels_per_ray))

    @property
    def energies(self):
        energies = []

        for ray in self.rays:
            ray_energies = ray.energies.tolist()
            energies.append(ray_energies)

        return np.unique(np.concatenate(energies))

    @property
    def energy_layers(self):
        energy_dictionary = {}

        for r, ray in enumerate(self.rays):
            for b, beamlet in enumerate(ray.beamlets):
                if round(beamlet.energy, 2) not in energy_dictionary:
                    energy_dictionary[round(beamlet.energy, 2)] = {
                        "full_energy": beamlet.energy,
                        "rays_idx": [r],
                        "beamlet_idx": [b],
                    }
                else:
                    energy_dictionary[round(beamlet.energy, 2)]["rays_idx"].append(r)
                    energy_dictionary[round(beamlet.energy, 2)]["beamlet_idx"].append(b)

        energy_dictionary = {key: energy_dictionary[key] for key in sorted(energy_dictionary)}

        return energy_dictionary

    @property
    def bixel_ray_map(self) -> NDArray[Shape["1-*"], np.int64]:
        """Map providing ray index in the beam for each bixel."""
        return np.repeat(np.arange(len(self.rays)), self.num_of_bixels_per_ray)

    def collect_field_blds(self) -> list:
        """Collect the beam-limiting device settings of the beam's field-shape beamlets.

        Field-based beamlets (``FieldShapeAsBLD``, or ``FieldShapeComposite``
        of such) carry the configured devices: jaw positions and MLC leaf
        positions at the isocenter plane in BEV coordinates.

        Returns
        -------
        list[BeamLimitingDevice]
            The devices in beamlet order; empty for a plain bixel beam.

        Raises
        ------
        NotImplementedError
            If a field is given as a fluence mask, as the stf generator does for
            beams with several segments or moving leaves. Its devices are unknown.
        """
        blds = []
        for ray in self.rays:
            for beamlet in ray.beamlets:
                if not isinstance(beamlet, FieldShape):
                    continue
                shapes = beamlet.shapes if isinstance(beamlet, FieldShapeComposite) else [beamlet]
                if not all(isinstance(shape, FieldShapeAsBLD) for shape in shapes):
                    raise NotImplementedError(
                        "Simulating the treatment head needs the jaw and MLC positions of a "
                        "single static field per beam, but the stf holds a fluence mask "
                        "(several segments or moving leaves). Calculate the segments one by "
                        "one and add the doses."
                    )
                blds.extend(shape.bld for shape in shapes)
        return blds

    # serialization
    @field_serializer("rays")
    def custom_rays_serializer(self, v: list[Ray], info: SerializationInfo) -> Any:
        context = info.context
        if context and context.get("matRad") == "mat-file":
            helper_model = Ray.create_matrad_helper_model()
            override_types = {"range_shifter": np.recarray, "beamlets": None}
            rays_matrad = [helper_model.model_validate(ray) for ray in v]
            rays_recarray = models2recarray(
                rays_matrad, override_types=override_types, serialization_context=context
            )
            # override_types = get_type_hints(Beamlet)
            # rays_recarray = models2recarray(v, serialization_context=context)
            return rays_recarray
        return [ray.model_dump(by_alias=info.by_alias) for ray in v]


def create_beam():
    """Validate and create a Beam object."""
    # TODO
    pass


def validate_beam():
    """Validate and create a Beam object."""
    # TODO
    pass
