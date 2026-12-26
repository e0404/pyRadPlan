from typing import TypedDict, Annotated, ClassVar, Literal, Any, cast, Optional
import logging
import warnings

import numpy as np
import array_api_compat
from pydantic import Field


from pyRadPlan.plan import PhotonPlan
from pyRadPlan.stf import FieldShape

# from pyRadPlan.stf import Beam
from pyRadPlan.machines import PhotonLINAC, PhotonSVDKernel
from ._base_pencilbeam import PencilBeamEngineAbstract

from pyRadPlan.core.xp_utils import ArrayBackendGridInterpolator, grouped_max
from pyRadPlan.core.xp_utils.compat import array_meshgrid, _fft2, _ifft2, interp1d
from pyRadPlan.core.xp_utils.helpers import to_namespace
from pyRadPlan.core.xp_utils.typing import Array


logger = logging.getLogger(__name__)

BixelPrimaryFluence = Literal["uniform", "weighted", "convolved"]

_DEPRECATED_FLUENCE_KEYS = ("use_custom_primary_photon_fluence", "useCustomPrimaryPhotonFluence")
_DEPRECATED_FLUENCE_MESSAGE = (
    "use_custom_primary_photon_fluence is deprecated, use bixel_primary_fluence instead "
    "(True corresponds to 'convolved', False to 'uniform')."
)


class DijSamplingConfig(TypedDict, total=False):
    """Properties for Dij sampling configuration."""

    rel_dose_threshold: float
    lat_cut_off: float
    type: Literal["radius", "dose"]
    delta_rad_depth: float
    force_penumbra: Optional[float]
    force_uniform_fluence: bool


class PhotonPencilBeamSVDEngine(PencilBeamEngineAbstract):
    """
    Class representing a pencil beam dose calculation engine for photons.

    The implementation is based on the Singular-value decomposition (SVD)
    method by Bortfeld, Schlegel & Rhein (1993).

    Parameters
    ----------
    pln : PhotonPlan
        A photon plan object.

    Attributes
    ----------
    bixel_primary_fluence : {"uniform", "weighted", "convolved"}
        How the machine's primary fluence enters bixel-based dose calculation:

        - ``"weighted"`` (default): the kernel is convolved once per beam with a uniform
          bixel, and each bixel's dose is scaled by the mean primary fluence across its
          aperture. This gets the bixel's total fluence right, but not the fluence gradient
          across it.
        - ``"uniform"``: every bixel has a uniform unit fluence. The bixel weights are then
          not machine weights: accounting for the primary fluence (e.g. before sequencing)
          is left to the user.
        - ``"convolved"``: the primary fluence across each bixel's aperture is convolved
          with the kernel, which recomputes the kernel interpolators for every ray (slower).

        Field-based dose calculation always convolves the primary fluence.
        ``force_uniform_fluence`` replaces the primary fluence by a uniform one in both.
    use_custom_primary_photon_fluence : bool
        Deprecated, use ``bixel_primary_fluence``. ``True`` corresponds to ``"convolved"``,
        ``False`` to ``"uniform"``.
    kernel_cutoff : float
        Lateral cutoff of the kernel [mm]. Clipped to the tabulated range of each beam's
        kernel, so the default (``inf``) uses the full range. A warning is issued if it is
        smaller than ``geometric_lateral_cutoff``.
    random_seed : int
        Random seed used for dij sampling.
    int_conv_resolution : float
        Intensity convolution resolution [mm]. Grid spacing for the fluence,
        penumbra and kernel convolution (default: 0.5 mm).
    force_penumbra : float, optional
        Forced penumbra used instead of kernel's penumbra [mm].
    force_uniform_fluence : bool
        Uniform fluence used instead of the primary fluence. Fluence is only
        given by the field shape or the bixel mask. Overrides ``bixel_primary_fluence``.
    enable_dij_sampling : bool
        Enable Dij sampling. Resamples the low-dose tail of the bixel dose to
        sparsify the dose influence matrix.
    dij_sampling : DijSamplingConfig
        Dij sampling configuration.
    """

    short_name = "SVDPB"
    name = "SVD Pencil Beam"
    possible_radiation_modes = ["photons"]

    _dij_guarantee_canonical: ClassVar[bool] = True
    _dij_guarantee_nonzero: ClassVar[bool] = True

    bixel_primary_fluence: Annotated[
        BixelPrimaryFluence,
        Field(description="Primary fluence handling in bixel-based dose calculation"),
    ] = "weighted"
    kernel_cutoff: Annotated[float, Field(gt=0.0, description="Lateral kernel cutoff [mm]")] = (
        np.inf
    )
    random_seed: int = 0
    int_conv_resolution: Annotated[
        float, Field(gt=0.0, description="Intensity convolution resolution [mm]")
    ] = 0.5
    force_penumbra: Annotated[Optional[float], Field(gt=0.0)] = None
    force_uniform_fluence: bool = False
    enable_dij_sampling: bool = True
    dij_sampling: DijSamplingConfig = DijSamplingConfig(
        rel_dose_threshold=0.01, lat_cut_off=20, type="radius", delta_rad_depth=5
    )

    def __init__(self, pln: PhotonPlan = None):
        self._beam_primary_fluence: list[BixelPrimaryFluence] = []
        super().__init__(pln)
        self._rng = np.random.default_rng(self.random_seed)

    @property
    def use_custom_primary_photon_fluence(self) -> bool:
        """Deprecated, use ``bixel_primary_fluence``."""
        warnings.warn(_DEPRECATED_FLUENCE_MESSAGE, DeprecationWarning, stacklevel=2)
        return self.bixel_primary_fluence == "convolved"

    @use_custom_primary_photon_fluence.setter
    def use_custom_primary_photon_fluence(self, value: bool):
        warnings.warn(_DEPRECATED_FLUENCE_MESSAGE, DeprecationWarning, stacklevel=2)
        self.bixel_primary_fluence = "convolved" if value else "uniform"

    @classmethod
    def _migrate_config(cls, values: dict[str, Any]) -> dict[str, Any]:
        """
        Translate the deprecated primary fluence switch to ``bixel_primary_fluence``.

        A ``use_custom_primary_photon_fluence`` (or matRad's ``useCustomPrimaryPhotonFluence``)
        entry sets ``bixel_primary_fluence`` with a deprecation warning, unless
        ``bixel_primary_fluence`` is given as well.

        Parameters
        ----------
        values : dict[str, Any]
            Configuration entries (a copy).

        Returns
        -------
        dict[str, Any]
            The configuration without the deprecated entries.
        """
        values = super()._migrate_config(values)
        for key in _DEPRECATED_FLUENCE_KEYS:
            if key not in values:
                continue
            legacy = values.pop(key)
            warnings.warn(_DEPRECATED_FLUENCE_MESSAGE, DeprecationWarning, stacklevel=2)
            if "bixel_primary_fluence" not in values and "bixelPrimaryFluence" not in values:
                values["bixel_primary_fluence"] = "convolved" if legacy else "uniform"
        return values

    def _effective_bixel_primary_fluence(self) -> BixelPrimaryFluence:
        """Primary fluence handling of bixel-based beams after ``force_uniform_fluence``."""
        return "uniform" if self.force_uniform_fluence else self.bixel_primary_fluence

    def _init_dose_calc(self, ct, cst, stf) -> dict[str, Any]:
        dij = super()._init_dose_calc(ct, cst, stf)

        # dij = []

        # checks of values
        # matrad here tests the kernel cutoff against the tabulated kernels
        # pyRadPlan, however, is more flexible and allows energy-specific kernels,
        # so we can't check this here but only when we load the energy-kernel?
        if self.kernel_cutoff < self.geometric_lateral_cutoff:
            logger.warning(
                "Kernel cutoff smaller than the geometric lateral cutoff. Using geometric cutoff."
            )

        # matRad does the gaussian filter here, but can we do that here?
        # We should be as flexible as to allow beams with different energies / penumbras / kernels
        # moved the kernel filtering to beam initialization

        # Initialize random number generator for the dij sampling
        self._rng = np.random.default_rng(self.random_seed)
        self._beam_primary_fluence = []

        return dij

    def _finalize_dose(self, dij: dict):
        # A dij mixing beams records the coarsest primary fluence model among them
        recorded = set(getattr(self, "_beam_primary_fluence", ()))
        for mode in ("uniform", "weighted", "convolved"):
            if mode in recorded:
                dij["primary_fluence"] = mode
                break
        return super()._finalize_dose(dij)

    @staticmethod
    def _open_field_extent(beamlet: FieldShape) -> float:
        """Full width of a field shape."""

        mask = beamlet.mask
        grid = beamlet.grid
        rows, cols = np.where(mask > 0)
        if rows.size == 0:
            return 0.0
        return float(2 * max(np.abs(grid[rows]).max(), np.abs(grid[cols]).max()))

    def _init_beam(self, beam_info, ct, cst, stf, i):  # noqa: PLR0912, PLR0915
        """
        Initialize a beam for pencil beam dose calculation.

        Parameters
        ----------
        beam_info : dict
            Beam information struct.
        ct : np.ndarray
            MatRad CT struct.
        cst : np.ndarray
            MatRad steering information struct.
        stf : np.ndarray
            MatRad steering information struct.
        i : int
            Index of beam.

        Returns
        -------
        dict
            Updated beam information struct.
        """

        field_based_dose_calc = False
        field_width = 0
        field_shape_idx = []
        for j, ray in enumerate(stf.beams[i].rays):
            for k, beamlet in enumerate(ray.beamlets):
                if isinstance(beamlet, FieldShape):
                    field_shape_idx.append([j, k])
                    # field_based_dose_calc set to true if only one beamlet has a field shape
                    if not field_based_dose_calc:
                        field_based_dose_calc = True

                    field_width = max(self._open_field_extent(beamlet), field_width)

        if field_based_dose_calc:
            logger.debug("Enabling field-based dose calculation for beam %d!", i)
        else:
            logger.debug("Enabling bixel-based dose calculation for beam %d!", i)
            field_width = stf.beams[i].bixel_width

        # The half-diagonal of the field is added to the cutoff in both cases, since the
        # cutoff is measured from the central ray but dose is deposited across the field.
        self._effective_lateral_cutoff = self.geometric_lateral_cutoff + field_width / np.sqrt(2)

        beam_info = super()._init_beam(beam_info, ct, cst, stf, i)

        # Get current backend namespace
        xp = array_api_compat.array_namespace(beam_info["valid_coords_all"])

        beam_info["field_based_dose_calc"] = field_based_dose_calc
        if self.force_uniform_fluence:
            self._beam_primary_fluence.append("uniform")
        elif field_based_dose_calc:
            self._beam_primary_fluence.append("convolved")
        else:
            self._beam_primary_fluence.append(self.bixel_primary_fluence)
        beam_info["effective_lateral_cut_off"] = self._effective_lateral_cutoff

        field_limit = np.ceil(field_width / (2 * self.int_conv_resolution))
        if field_based_dose_calc:
            field_limit = max(field_limit, 1)  # a closed field still needs a grid
            field_grid = self.int_conv_resolution * np.arange(-field_limit, field_limit + 1)
        else:
            # Keeps the bixel centered on its ray for any number of pixels
            n = np.floor(field_width / self.int_conv_resolution).astype(int)
            field_grid = self.int_conv_resolution * (np.arange(n) - (n - 1) / 2)

        # The resampled field shapes go into this beam's dose calculation only; the stf
        # stays as the caller passed it
        # TODO: the model_dump here is unfortunate?
        for j, k in field_shape_idx:
            field_shape = stf.beams[i].rays[j].beamlets[k].resample(new_grid=field_grid)
            beam_info["beam"]["rays"][j]["beamlets"][k] = field_shape.model_dump()
            # TODO: add mask as computed field?
            # Field shape masks are indexed (z, x), like the BLD transmission masks with IEC Y
            # along the rows. Materialized because the mask is converted once per ray below.
            beam_info["beam"]["rays"][j]["beamlets"][k]["mask"] = np.ascontiguousarray(
                field_shape.mask.T
            )

        field_grid = xp.asarray(field_grid)
        # The kernel interpolators take (lat_x, lat_z) along the fluence axes 0 and 1, which is
        # why the field shapes are transposed above; f_x and f_z follow the same axes
        beam_info["f_x"], beam_info["f_z"] = array_meshgrid(field_grid, field_grid, indexing="ij")

        # Get the kernel
        beamlets = [beamlet for ray in beam_info["beam"]["rays"] for beamlet in ray["beamlets"]]

        energies = np.unique([beamlet["energy"] for beamlet in beamlets])

        if len(energies) > 1:
            raise ValueError("Different energies in one photon beam not supported yet.")

        energy = energies[0]

        kernel = cast(PhotonLINAC, self._machine).get_kernel_by_energy(energy)

        min_kernel_spacing = np.min(np.diff(kernel.kernel_pos))
        if self.int_conv_resolution > min_kernel_spacing:
            logger.warning(
                "Chosen kernel convolution resolution of %f mm is larger than minimum kernel "
                "spacing of %f mm. This can strongly affect absolute dosimetry.",
                self.int_conv_resolution,
                min_kernel_spacing,
            )

        if self.kernel_cutoff > kernel.kernel_pos[-1]:
            logger.info(
                "Kernel cutoff (%f mm) is larger than the beam's kernel range (%f mm)."
                " Using kernel range.",
                self.kernel_cutoff,
                kernel.kernel_pos[-1],
            )
            kernel_cutoff = kernel.kernel_pos[-1]
        else:
            kernel_cutoff = self.kernel_cutoff

        if self.force_penumbra is not None:
            penumbra = self.force_penumbra
            logger.info(
                "Using forced penumbra of %f mm for beam %d instead of kernel penumbra of %f mm.",
                penumbra,
                i,
                kernel.penumbra,
            )
        else:
            penumbra = kernel.penumbra
            logger.info("Kernel penumbra: %f mm for beam %d.", penumbra, i)

        sigma_gauss = float(penumbra / np.sqrt(8 * np.log(2)))  # [mm]

        # use 5 times sigma as the limits for the gaussian convolution
        gauss_limit = np.ceil(5 * sigma_gauss / self.int_conv_resolution)
        gauss_grid = self.int_conv_resolution * xp.arange(-gauss_limit, gauss_limit + 1)

        gauss_filter_x, gauss_filter_z = array_meshgrid(gauss_grid, gauss_grid, indexing="xy")
        # The Gaussian density [1/mm^2] is scaled with int_conv_resolution^2 [mm^2] for correct
        # normalization of the convolution (dx and dz in convolution integral), so the gauss
        # filter is dimensionless.
        gauss_filter = (
            self.int_conv_resolution**2
            / (2 * np.pi * sigma_gauss**2)
            * xp.exp(-(gauss_filter_x**2 + gauss_filter_z**2) / (2 * sigma_gauss**2))
        )

        # Full linear convolution of the field with the 2 * gauss_limit + 1 filter points
        gauss_conv_size = int(field_grid.shape[0] + 2 * int(gauss_limit))

        beam_info["gauss_conv_size"] = gauss_conv_size
        beam_info["gauss_filter"] = gauss_filter

        # get kernel size and distances
        kernel_limit = np.ceil(kernel_cutoff / self.int_conv_resolution)
        kernel_grid = self.int_conv_resolution * xp.arange(-kernel_limit, kernel_limit + 1)

        kernel_x, kernel_z = array_meshgrid(kernel_grid, kernel_grid, indexing="xy")

        # calculate also the total size and distance as we need this during convolution extensively
        kernel_conv_size = gauss_conv_size + 2 * int(kernel_limit)
        # The convolution output starts at the first field pixel minus both filter half-widths
        kernel_conv_grid = self.int_conv_resolution * (
            xp.arange(kernel_conv_size, dtype=xp.float64) - float(gauss_limit + kernel_limit)
        ) + float(field_grid[0])
        conv_mx_x, conv_mx_z = array_meshgrid(kernel_conv_grid, kernel_conv_grid, indexing="xy")

        # Gaussian penumbra convolution via FFT
        convolve_per_ray = self._effective_bixel_primary_fluence() == "convolved"
        if not field_based_dose_calc:
            f_pre = xp.ones_like(beam_info["f_x"], dtype=xp.float32)  # relative fluence

            if not convolve_per_ray:
                f_pre = _ifft2(
                    _fft2(f_pre, (gauss_conv_size, gauss_conv_size))
                    * _fft2(gauss_filter, (gauss_conv_size, gauss_conv_size))
                )
                f_pre = xp.real(f_pre)

        # Ray positions in BEV [mm] to find the ray closest to the central axis (center)
        # whose SSD (center_ssd) selects the kernel
        ray_pos_bev = xp.stack(
            [xp.asarray(ray["ray_pos_bev"]) for ray in beam_info["beam"]["rays"]]
        )
        center = int(xp.argmin(xp.sum(ray_pos_bev**2, axis=1)))
        center_ssd = beam_info["beam"]["rays"][center]["SSD"][self._reference_ct_phase]

        # Get correct kernel for given SSD at central ray [1/mm^2]
        kernels_at_ssd = xp.asarray(kernel.get_kernels_at_ssd(center_ssd))

        # Display console message
        logger.info(
            "Kernel SSD = %g mm using %d components", center_ssd, kernel.num_kernel_components
        )

        kernel_pos = xp.asarray(kernel.kernel_pos, dtype=kernels_at_ssd.dtype)
        kernel_mxs = self._kernel_matrices(
            kernel_pos, kernels_at_ssd, kernel_x, kernel_z, self.int_conv_resolution
        )

        beam_info["kernel"] = kernel
        # Shared by all rays/scenarios, discarded with this beam. Preparation is
        # lazy because scenario range adjustments can change the depth dtype.
        beam_info["kernel_depth_parameters"] = {}
        beam_info["kernel_mxs"] = kernel_mxs
        # beam_info["kernel_xz"] = (kernel_x.ravel(), kernel_z.ravel())
        # beam_info["conv_mx_xz"] = (conv_mx_x, conv_mx_z)
        beam_info["kernel_conv_grid"] = kernel_conv_grid
        beam_info["kernel_conv_size"] = kernel_conv_size

        if not field_based_dose_calc:
            beam_info["f_pre"] = f_pre
            if not convolve_per_ray:
                kernel_interpolators = self._get_kernel_interpolators(beam_info, f_pre)
                beam_info["kernel_interpolators"] = kernel_interpolators

        return beam_info

    @staticmethod
    def _kernel_matrices(
        kernel_pos: Array, kernels: Array, kernel_x: Array, kernel_z: Array, resolution: float
    ) -> Array:
        """Kernels sampled on the convolution grid, normalized for the convolution integral.

        The kernels [1/mm^2] are scaled with ``resolution**2`` [mm^2] (dx and dz of the
        convolution integral), so the matrices are dimensionless. If the kernels are tabulated
        from r = 0, their first entry is not a density but the kernel integrated over the central
        disc of radius ``kernel_pos[1]``, divided by ``kernel_pos[1]**2``: the kernel fit lumps
        the disc into one pixel of the tabulation grid. This weight is put on the central pixel
        whatever the resolution, and the kernels are zero elsewhere in the disc. On a grid with
        the tabulation spacing, this equals sampling the kernels directly.

        Parameters
        ----------
        kernel_pos : Array
            Radial positions of the tabulated kernels [mm], shape (n_positions,).
        kernels : Array
            Tabulated kernels [1/mm^2], shape (n_components, n_positions).
        kernel_x : Array
            Lateral x positions of the convolution grid [mm], symmetric around 0.
        kernel_z : Array
            Lateral z positions of the convolution grid [mm], symmetric around 0.
        resolution : float
            Resolution of the convolution grid [mm].

        Returns
        -------
        Array
            Kernel matrices, shape (n_components, *kernel_x.shape).
        """
        xp = array_api_compat.array_namespace(kernel_x)
        r = xp.sqrt(kernel_x**2 + kernel_z**2)
        kernel_mxs = resolution**2 * interp1d(r, kernel_pos, kernels, left=0.0, right=0.0)

        if kernel_pos.shape[0] > 1 and float(kernel_pos[0]) == 0.0:
            disc_radius = float(kernel_pos[1])
            disc_weight = xp.reshape(disc_radius**2 * kernels[:, 0], (-1, 1, 1))
            zeros = xp.zeros_like(kernel_mxs)
            kernel_mxs = xp.where(r < disc_radius, zeros, kernel_mxs)
            kernel_mxs = xp.where(r == xp.min(r), disc_weight + zeros, kernel_mxs)

        return kernel_mxs

    def _get_kernel_depth_parameters(self, curr_ray: dict, depths: Array) -> tuple:
        """Reuse depth constants for this beam's kernel, depth dtype and device."""
        xp = self.xp
        device = array_api_compat.device(depths)
        cache = curr_ray["kernel_depth_parameters"]
        # Array API devices need not be hashable (notably CuPy Device objects).
        for cached_device, parameters in cache.get(depths.dtype, ()):
            if cached_device == device:
                return parameters
        kernel = cast(PhotonSVDKernel, curr_ray["kernel"])
        betas = xp.reshape(
            xp.asarray(kernel.kernel_betas, dtype=depths.dtype, device=device), (-1, 1)
        )
        m = xp.asarray(kernel.m, dtype=depths.dtype, device=device)
        parameters = (betas, m, betas / (betas - m))
        cache.setdefault(depths.dtype, []).append((device, parameters))
        return parameters

    def _compute_bixel(self, curr_ray: dict[str], k: int) -> dict[str, Any]:
        """
        PyRadPlan photon dose calculation for a single bixel.

        The dose of a bixel is computed by summing the contributions of all kernel components
        (see ``PhotonSVDKernel``), which are the product of an analytical depth dose term and a
        lateral profile. The lateral profiles are the beamlet fluence convolved with a Gaussian
        penumbra and the kernel lateral profile (see ``_get_kernel_interpolators``), interpolated
        based on the voxel's position relative to the ray. The dose is scaled by the inverse
        square law to account for the distance from the source to the voxel. When
        ``enable_dij_sampling`` is True, the low-dose tail is resampled (see ``_sample_dij``)
        to sparsify the dose influence matrix.

        Parameters
        ----------
        curr_ray : dict
            Current ray information struct as prepared by ``_init_ray``. Keys used here:
            - ``rad_depths``: radiological depths (source to voxel) [mm].
            - ``kernel``: the photon SVD kernel (see ``PhotonSVDKernel``)
            - ``kernel_depth_parameters``: cached depth dose constants of the kernel (see
              ``_get_kernel_depth_parameters``)
            - ``kernel_interpolators``: the kernel lateral profiles in the isocenter
              plane (see ``_get_kernel_interpolators``)
            - ``iso_lat_dists``: (x,z) offsets from the ray to each voxel in the
              isocenter plane [mm]
            - ``geo_depths``: euclidean distances from source to voxel [mm]
            - ``sad``: source-axis distance [mm]
            - ``ix``: dose grid indices of the voxels
            - ``beamlets``: list of beamlet dicts, of which ``weight`` is used here
            - ``radial_dist_sq``: squared radial distances of the voxels to the current ray [mm^2]
            - ``bixel_width``: the width of the bixel [mm]
            - ``primary_fluence_weight`` (optional): mean primary fluence across the bixel
              (``bixel_primary_fluence="weighted"``)
        k : int
            Index of the beamlet on the ray.

        Returns
        -------
        dict
            The computed bixel dose. Keys:
            - ``physical_dose``: the physical dose values at voxels with indices ``ix``
            - ``weight``: the weight of the beamlet corresponding to the bixel
            - ``ix``: the dose grid indices of the voxels (with ``enable_dij_sampling``,
              only the kept voxels)
        """

        xp = self.xp
        bixel = {}

        rd = curr_ray["rad_depths"]
        betas, m_arr, coefficient = self._get_kernel_depth_parameters(curr_ray, rd)
        interpolators = cast(ArrayBackendGridInterpolator, curr_ray["kernel_interpolators"])
        iso_lat_dists = curr_ray["iso_lat_dists"]
        geo_depths = curr_ray["geo_depths"]
        sad = curr_ray["sad"]

        # Reshape for broadcasting: betas (n_components, 1), rd (1, n_voxels)
        rd = xp.reshape(rd, (1, -1))

        # Depth dose component at radiological depths rd for each kernel component
        dose_component = coefficient * (xp.exp(-m_arr * rd) - xp.exp(-betas * rd))

        # Lateral profiles of each kernel component at the lateral distances of each
        # voxel in the isocenter plane. Geometry already supplies queries on the
        # interpolator's namespace/device.
        interpolated_kernels = interpolators(iso_lat_dists)

        # Compute dose per kernel component from depth dose and lateral profile.
        # (Keep the depth dtype (e.g. float32) even if the interpolation returns higher
        # precision, so the dose and dij do not get promoted to float64)
        dose_component = xp.astype(
            dose_component * xp.permute_dims(interpolated_kernels, (1, 0)),
            dose_component.dtype,
            copy=False,
        )

        # Compute the total bixel dose at each voxel by summing the contributions from all kernel components.
        bixel_dose = xp.sum(dose_component, axis=0)
        # Scale dose by inverse square law
        bixel_dose = bixel_dose * ((sad / geo_depths) ** 2)
        if "primary_fluence_weight" in curr_ray:
            bixel_dose = bixel_dose * curr_ray["primary_fluence_weight"]

        bixel["physical_dose"] = bixel_dose
        # Weight of the beamlet corresponding to the bixel
        bixel["weight"] = curr_ray["beamlets"][k]["weight"]
        bixel["ix"] = curr_ray["ix"]

        if self.enable_dij_sampling:
            bixel["ix"], bixel["physical_dose"] = self._sample_dij(
                curr_ray["ix"],
                bixel_dose,
                curr_ray["rad_depths"],
                curr_ray["radial_dist_sq"],
                bixel_width=curr_ray["bixel_width"],
            )

        return bixel

    def _get_kernel_interpolators(
        self, beam_info: dict[str], f: Array
    ) -> ArrayBackendGridInterpolator:
        """Prepare one shared-grid interpolator for the convolved photon kernels.

        Parameters
        ----------
        beam_info : dict
            Beam information struct. Keys used here:
            - ``kernel``: the photon SVD kernel (see ``PhotonSVDKernel``)
            - ``kernel_mxs``: the kernel lateral profile matrices
            - ``kernel_conv_size``: the size of the convolution grid
            - ``kernel_conv_grid``: the convolution grid
        f : Array
            The fluence map (after convolution with Gaussian penumbra) for the beam.

        Returns
        -------
        ArrayBackendGridInterpolator
            One interpolator over the stacked convolved profiles (fluence convolved
            with kernel component) in the isocenter plane.
        """

        xp = self.xp

        num_kernels = cast(PhotonSVDKernel, beam_info["kernel"]).num_kernel_components
        conv_size = beam_info["kernel_conv_size"]

        f = to_namespace(xp, f, device=self.device)
        kernel_mxs = to_namespace(xp, beam_info["kernel_mxs"], device=self.device)
        conv_grid = to_namespace(xp, beam_info["kernel_conv_grid"], device=self.device)

        # Convolve the fluence with each kernel component's lateral profile via FFT,
        # where both inputs are zero-padded to the size of the kernel convolution grid.
        convolved_kernels = []
        for c in range(num_kernels):
            conv_mx = xp.real(
                _ifft2(
                    _fft2(f, s=(conv_size, conv_size))
                    * _fft2(kernel_mxs[c, ...], s=(conv_size, conv_size))
                )
            )

            convolved_kernels.append(conv_mx)

        # The trailing dimension shares query preparation across all components.
        # An out-of-grid query indicates incorrect convolution grid sizing.
        return ArrayBackendGridInterpolator(
            (conv_grid, conv_grid), xp.stack(convolved_kernels, axis=-1), bounds_error=True
        )

    def _sample_dij(
        self,
        ix: Array,
        bixel_dose: Array,
        rad_depth_v: Array,
        rad_distances_sq: Array,
        bixel_width: Optional[float] = None,
    ) -> tuple[Array, Array]:
        """
        Sample the lateral dose tail of a bixel to sparsify the dose influence matrix.

        Voxels inside the sampling core (either within a radius around the central ray or
        above a relative dose threshold) are kept untouched. The remaining voxels are
        clustered in radiological depth, and within each cluster a voxel is accepted with
        a probability proportional to its dose. An accepted voxel then carries the maximum
        dose of its cluster, which keeps the sampled tail dose unbiased in expectation
        while reducing the number of non-zeros [1]_.

        Parameters
        ----------
        ix : Array
            Linear indices (or a boolean mask) of the voxels the dose was computed on.
        bixel_dose : Array
            Dose at these voxels.
        rad_depth_v : Array
            Radiological depth at these voxels.
        rad_distances_sq : Array
            Squared radial distance of these voxels to the central ray.
        bixel_width : float, optional
            Bixel width [mm]. If given, half of the bixel diagonal is added to the
            sampling radius, since dose is deposited over the whole bixel and not only
            around its central ray.

        Returns
        -------
        tuple[Array, Array]
            The reduced voxel indices and their sampled dose values, in the order of the
            passed indices.

        References
        ----------
        .. [1] https://doi.org/10.1118/1.1469633
        """

        # Infer the array namespace and device from the dose vector
        xp = array_api_compat.array_namespace(bixel_dose)
        device = array_api_compat.device(bixel_dose)

        rel_dose_threshold = self.dij_sampling["rel_dose_threshold"]
        lat_cut_off = self.dij_sampling["lat_cut_off"]
        sample_type = self.dij_sampling["type"]
        delta_rad_depth = self.dij_sampling["delta_rad_depth"]

        # If the input index vector is boolean, convert it to linear indices
        if ix.dtype == xp.bool:
            ix = xp.nonzero(ix)[0]

        if bixel_dose.shape[0] == 0:
            return ix, bixel_dose

        # Increase sample cut-off by bixel width if given. Half of the bixel width diagonal
        # is the max. field size radius for sampling. Kept a Python float, since mixing a
        # backend scalar into the comparison below is not allowed for all namespaces.
        if bixel_width is not None:
            lat_cut_off = float(lat_cut_off + bixel_width / np.sqrt(2.0))

        # Identify core voxels
        if sample_type == "radius":
            ix_core = rad_distances_sq < lat_cut_off**2
        elif sample_type == "dose":
            ix_core = bixel_dose > rel_dose_threshold * xp.max(bixel_dose)
        else:
            raise ValueError(f"Dij Sampling mode '{sample_type}' not known!")

        # All voxels are in the core - exit with the unsampled dose
        if bool(xp.all(ix_core)):
            return ix, bixel_dose

        ix_tail = ~ix_core
        dose_tail = xp.where(ix_tail, bixel_dose, xp.zeros_like(bixel_dose))

        # Cluster the radiological depths to reduce computations. Clipping guards against
        # the negative depths range shift scenarios can produce, which would otherwise
        # give negative cluster indices.
        cluster = xp.astype(xp.clip(rad_depth_v, 0.0) / delta_rad_depth, xp.int64)
        num_clusters = int(xp.max(cluster)) + 1

        cluster_dose = grouped_max(dose_tail, cluster, num_clusters, initial=0.0)

        threshold_dose = xp.take(cluster_dose, cluster)

        # Get random samples. The Array API has no random number generation, so they are
        # drawn on the host and moved to the namespace of the dose.
        r = xp.asarray(
            self._rng.random(int(bixel_dose.shape[0])), dtype=bixel_dose.dtype, device=device
        )

        # r <= dose/threshold, as a product to not divide by a cluster without tail dose
        ix_samp = (r * threshold_dose <= dose_tail) & (threshold_dose > 0.0)

        # Masking the input instead of concatenating core and sampled tail keeps the
        # indices ascending, as promised by _dij_guarantee_canonical
        keep = ix_core | ix_samp

        selected = xp.nonzero(keep)[0]
        values = xp.where(ix_tail, threshold_dose, bixel_dose)
        return xp.take(ix, selected, axis=0), xp.take(values, selected, axis=0)

    def _init_ray(self, beam_info: dict[str], j: int) -> dict[str]:
        """Initialize the current ray.

        If the beam is field-based or ``bixel_primary_fluence`` is ``"convolved"``, the
        kernel interpolators are computed for the ray. Otherwise, the pre-computed kernel
        interpolators from the beam are used, and with ``"weighted"`` the ray carries the
        mean primary fluence across its bixel as ``primary_fluence_weight``.

        Parameters
        ----------
        beam_info : dict
            Beam information struct. Keys used here:
            - ``kernel``: the kernel (see ``PhotonSVDKernel``)
            - ``kernel_depth_parameters``: the kernel depth parameters (see ``_get_kernel_depth_parameters``)
            - ``kernel_interpolators``: the kernel interpolators (see ``_get_kernel_interpolators``)
            - ``field_based_dose_calc``: whether the dose calculation is field-based
              or bixel-based
            - ``f_pre``: the pre-convolution fluence
            - ``f_x``/``f_z``: the x-coordinates and z-coordinates of the fluence grid
            - ``gauss_conv_size``: the size of the Gaussian convolution grid
            - ``gauss_filter``: the Gaussian convolution filter (representing the penumbra)
        j : int
            The index of the current ray.
        """

        ray = super()._init_ray(beam_info, j)

        ray["kernel"] = beam_info["kernel"]
        ray["kernel_depth_parameters"] = beam_info["kernel_depth_parameters"]

        bixel_fluence = self._effective_bixel_primary_fluence()
        if bixel_fluence == "convolved" or beam_info["field_based_dose_calc"]:
            logger.debug("Calculating custom kernel interpolators for ray %d.", j)
            xp = self.xp

            # Get the fluence f for the ray. For field-based dose calculation, the
            # fluence is the product of the masks of all beamlets on the ray. For
            # bixel-based dose calculation, the fluence is the pre-convolution fluence
            # f_pre.
            if beam_info["field_based_dose_calc"]:
                # multiply masks of beamlets on a ray to get field mask for ray
                # TODO: ensure matching grids? should be handled in ersampling above
                f = to_namespace(xp, ray["beamlets"][0]["mask"], device=self.device)
                for beamlet in ray["beamlets"][1:]:
                    # Not in-place: f may alias the beamlet's stored mask
                    f = f * to_namespace(xp, beamlet["mask"], device=self.device)
            else:
                f = to_namespace(xp, beam_info["f_pre"], device=self.device)

            # Get the fluence grid coordinates for the ray (same for all rays in the beam).
            f_x = to_namespace(xp, beam_info["f_x"], device=self.device)
            f_z = to_namespace(xp, beam_info["f_z"], device=self.device)

            r = self._radial_distance_to_axis(ray, f_x, f_z)

            if not (f.shape == f_x.shape == f_z.shape == r.shape):
                raise ValueError("Shape mismatch in kernel interpolation!")

            # The fluence is either forced to be uniform (f) or modulated by multiplying
            # the primary fluence interpolated at the radial distances of the fluence grid.
            if self.force_uniform_fluence:
                fx = f
            else:
                fx = f * self._primary_fluence_at(beam_info, r)

            # Convolve the fluence with the Gaussian penumbra filter via FFT, where
            # both inputs are zero-padded to the size of the gaussian convolution grid.
            n = beam_info["gauss_conv_size"]
            gauss_filter = to_namespace(xp, beam_info["gauss_filter"], device=self.device)

            fx = xp.real(_ifft2(_fft2(fx, (n, n)) * _fft2(gauss_filter, (n, n))))

            ray["kernel_interpolators"] = self._get_kernel_interpolators(beam_info, fx)
        else:
            ray["kernel_interpolators"] = beam_info["kernel_interpolators"]
            if bixel_fluence == "weighted":
                # The mean over the bixel aperture keeps the bixel's total fluence equal to
                # the one of the "convolved" mode
                xp = self.xp
                f_x = to_namespace(xp, beam_info["f_x"], device=self.device)
                f_z = to_namespace(xp, beam_info["f_z"], device=self.device)
                r = self._radial_distance_to_axis(ray, f_x, f_z)
                ray["primary_fluence_weight"] = float(
                    xp.mean(self._primary_fluence_at(beam_info, r))
                )

        return ray

    @staticmethod
    def _radial_distance_to_axis(ray: dict, f_x: Array, f_z: Array) -> Array:
        """Radial distance [mm] of the fluence grid points of a ray to the central axis.

        ``f_x`` and ``f_z`` are lateral offsets from the ray in the beam's eye view.
        """
        xp = array_api_compat.array_namespace(f_x)
        return xp.sqrt(
            (f_x + float(ray["ray_pos_bev"][0])) ** 2 + (f_z + float(ray["ray_pos_bev"][2])) ** 2
        )

    def _primary_fluence_at(self, beam_info: dict, r: Array) -> Array:
        """Primary fluence of the beam's kernel interpolated at radial distances ``r`` [mm]."""
        xp = self.xp
        primary_fluence = cast(PhotonSVDKernel, beam_info["kernel"]).primary_fluence
        return interp1d(
            r,
            to_namespace(xp, primary_fluence[:, 0], device=self.device),
            to_namespace(xp, primary_fluence[:, 1], device=self.device),
        )
