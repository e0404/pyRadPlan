import pytest
import SimpleITK as sitk
import numpy as np

from pyRadPlan import PhotonPlan, generate_stf, load_tg119
from pyRadPlan.ct import create_ct
from pyRadPlan.cst import create_cst
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.dose.engines import PhotonPencilBeamSVDEngine, get_engine
from pyRadPlan.geometry import lps
from pyRadPlan.machines import MLC, create_bld, load_from_name
from pyRadPlan.result._beam_sequence import BeamSequence
from pyRadPlan.visualization._plot_slice import plot_slice


# test/data/photons_testData.mat is byte-identical to matRad's test/testData/photons_testData.mat;
# its reference dose is computed without dij sampling, which matRad's random numbers would
# make irreproducible here
def test_photons(test_data_photons):
    pln, ct, cst, stf, dij, result = test_data_photons
    pln.prop_dose_calc["enable_dij_sampling"] = False
    # matRad's reference applies no primary fluence to its bixels
    pln.prop_dose_calc["bixel_primary_fluence"] = "uniform"
    result_py = calc_dose_forward(ct, cst, stf, pln, weights=None)
    result_py = sitk.GetArrayFromImage(result_py.physical_dose.values)
    result_matRad = np.transpose(result["physicalDose"], (2, 0, 1))
    mask = (result_py > 0) & (result_matRad > 0)
    assert np.allclose(result_py[mask], result_matRad[mask], rtol=1e-2)


def test_photons_field_based():
    """Exercise the per-ray kernel interpolation path (_init_ray) on the configured backend.

    Field-based dose calculation is the one configuration that reaches ``_init_ray``'s
    custom fluence branch, which builds its own kernel interpolators via FFT convolution.
    The default configuration skips it entirely, so it needs its own coverage.
    """
    ct, cst = load_tg119()

    leaf_width = 5.0
    positions = [[-20.0, 20.0]] * 4
    boundaries = np.arange(-2 * leaf_width, 2 * leaf_width, leaf_width)

    mlc = create_bld(
        {
            "device_type": "MLC",
            "device_orientation": "X",
            "leaf_position_boundaries": boundaries,
            "leaf_positions": positions,
            "leaf_width": leaf_width,
            "leaf_leakage": 0.1,
        }
    )

    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {
        "gantry_angles": [0.0],
        "couch_angles": [0.0],
        "generator": "photonSingleBixel",
        "beam_sequences": [BeamSequence.from_shapes([mlc], [1.0])],
        "resolution": 2.0,
        "energy": 6.0,
    }
    pln.prop_dose_calc["dosimetric_lateral_cutoff"] = 0.995
    pln.prop_dose_calc["lateral_model"] = "single"

    stf = generate_stf(ct, cst, pln)
    masks = [b.mask.copy() for beam in stf.beams for ray in beam.rays for b in ray.beamlets]
    dose = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln).physical_dose.values)
    # Field shapes always carry the primary fluence, whatever the bixel setting
    assert calc_dose_influence(ct, cst, stf, pln).primary_fluence == "convolved"

    # The field shapes are resampled for the calculation only, not in the caller's stf
    after = [b.mask for beam in stf.beams for ray in beam.rays for b in ray.beamlets]
    assert all(np.array_equal(a, b) for a, b in zip(after, masks))

    assert np.all(np.isfinite(dose))
    assert np.all(dose >= 0.0)
    assert dose.max() > 0.0

    # Keeping this for debugging:
    # plot_slice(
    #     image_volume=ct,
    #     cst=cst,
    #     overlay=result_matRad_rot,#-result_matRad_rot,
    #     view_slice=5,
    #     plane="axial",
    #     overlay_unit="Gy",
    #     plt_show = True,
    #     use_global_max = False,
    # )


def _mlc(opening: float) -> MLC:
    boundaries = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    positions = np.tile([-opening, opening], (len(boundaries), 1))
    return MLC(
        device_type="MLCX",
        leaf_position_boundaries=boundaries,
        leaf_positions=positions,
        leaf_width=10.0,
    )


def _forward_dose(ct, cst, mlc_sequence, weights, extra_blds=None):
    pln = PhotonPlan(machine="Generic")
    beam_sequence = BeamSequence.from_shapes(mlc_sequence, weights, jaws=extra_blds)
    pln.prop_stf = {
        "gantry_angles": [0.0],
        "couch_angles": [0.0],
        "generator": "photonSingleBixel",
        "beam_sequences": [beam_sequence],
        "resolution": 1.0,
        "energy": 6.0,
    }
    # Lateral dij sampling randomizes the dose tail, which breaks dose linearity
    pln.prop_dose_calc["enable_dij_sampling"] = False
    stf = generate_stf(ct, cst, pln)
    result = calc_dose_forward(ct, cst, stf, pln)
    return sitk.GetArrayFromImage(result.physical_dose.values), stf


def test_grouped_shapes_dose_equals_sum_of_individual_shape_doses():
    ct, cst = load_tg119()

    mlc_a = _mlc(opening=15.0)
    mlc_b = _mlc(opening=8.0)
    weight_a, weight_b = 1.0, 0.6

    combined_dose, stf_combined = _forward_dose(ct, cst, [mlc_a, mlc_b], [weight_a, weight_b])
    assert len(stf_combined.beams[0].rays) == 1  # grouped into one ray

    dose_a, stf_a = _forward_dose(ct, cst, [mlc_a], [weight_a])
    dose_b, stf_b = _forward_dose(ct, cst, [mlc_b], [weight_b])
    assert len(stf_a.beams[0].rays) == 1
    assert len(stf_b.beams[0].rays) == 1

    np.testing.assert_allclose(combined_dose, dose_a + dose_b, rtol=1e-4, atol=1e-6)


def test_bixel_based_lateral_cutoff_includes_half_diagonal(test_data_photons):
    """matRad widens the lateral cutoff by bixelWidth/sqrt(2) for bixel-based dose too."""
    pln, ct, cst, stf, _, _ = test_data_photons

    engine = get_engine(pln)
    engine.calc_dose_forward(ct, cst, stf, None)

    expected = engine.geometric_lateral_cutoff + stf.beams[0].bixel_width / np.sqrt(2)
    assert engine._effective_lateral_cutoff == pytest.approx(expected)


def test_bixel_dose_is_mirror_symmetric(test_data_photons):
    """Opposed beams on the symmetric test data give a mirror-symmetric dose."""
    pln, ct, cst, stf, _, _ = test_data_photons
    pln.prop_dose_calc["enable_dij_sampling"] = False
    dose = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values)
    assert np.allclose(dose, dose[::-1, ::-1, ::-1], atol=1e-3 * dose.max())


@pytest.mark.parametrize("mode", ["weighted", "convolved"])
def test_bixel_based_primary_fluence(test_data_photons, mode):
    """A forced uniform fluence matches the uniform bixel dose, the primary fluence changes it."""
    pln, ct, cst, stf, _, _ = test_data_photons
    pln.prop_dose_calc["enable_dij_sampling"] = False
    pln.prop_dose_calc["bixel_primary_fluence"] = "uniform"
    default = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values)

    pln.prop_dose_calc["bixel_primary_fluence"] = mode
    pln.prop_dose_calc["force_uniform_fluence"] = True
    uniform = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values)
    assert np.allclose(uniform, default)

    pln.prop_dose_calc["force_uniform_fluence"] = False
    custom = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values)
    assert np.all(np.isfinite(custom))
    assert not np.allclose(custom, default)


@pytest.mark.parametrize(
    "key", ["use_custom_primary_photon_fluence", "useCustomPrimaryPhotonFluence"]
)
@pytest.mark.parametrize("legacy,expected", [(True, "convolved"), (False, "uniform")])
def test_use_custom_primary_photon_fluence_is_deprecated(key, legacy, expected):
    """The old switch, also in matRad's spelling, still configures bixel_primary_fluence."""
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {"engine": "SVDPB", key: legacy}
    with pytest.deprecated_call():
        engine = get_engine(pln)
    assert engine.bixel_primary_fluence == expected

    engine.bixel_primary_fluence = "weighted"
    with pytest.deprecated_call():
        assert engine.use_custom_primary_photon_fluence is False
    with pytest.deprecated_call():
        engine.use_custom_primary_photon_fluence = legacy
    assert engine.bixel_primary_fluence == expected


def test_bixel_primary_fluence_takes_precedence_over_deprecated_switch():
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {
        "engine": "SVDPB",
        "use_custom_primary_photon_fluence": True,
        "bixel_primary_fluence": "weighted",
    }
    with pytest.deprecated_call():
        engine = get_engine(pln)
    assert engine.bixel_primary_fluence == "weighted"


@pytest.mark.parametrize("legacy,expected", [(True, "convolved"), (False, "uniform")])
def test_config_forms_keep_deprecated_primary_fluence_switch(legacy, expected):
    """Forms validate stored settings through the config model; the old switch must survive."""
    from pyRadPlan.app._forms import valid_entries
    from pyRadPlan.dose.engines import PhotonPencilBeamSVDEngine

    stored = {"use_custom_primary_photon_fluence": legacy, "kernel_cutoff": 40.0}
    with pytest.deprecated_call():
        entries = valid_entries(PhotonPencilBeamSVDEngine.config_model(), stored)
    assert entries == {"bixel_primary_fluence": expected, "kernel_cutoff": 40.0}


def test_bixel_primary_fluence_defaults_to_weighted():
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {"engine": "SVDPB"}
    assert get_engine(pln).bixel_primary_fluence == "weighted"


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, "weighted"),
        ({"bixel_primary_fluence": "uniform"}, "uniform"),
        ({"bixel_primary_fluence": "convolved"}, "convolved"),
        ({"bixel_primary_fluence": "convolved", "force_uniform_fluence": True}, "uniform"),
    ],
)
def test_dij_records_primary_fluence(test_data_photons, settings, expected):
    """The dij states how the primary fluence entered its columns."""
    pln, ct, cst, stf, _, _ = test_data_photons
    pln.prop_dose_calc.update({"enable_dij_sampling": False, **settings})
    assert calc_dose_influence(ct, cst, stf, pln).primary_fluence == expected


def test_bixel_primary_fluence_rejects_unknown_mode():
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {"engine": "SVDPB"}
    engine = get_engine(pln)
    with pytest.raises(ValueError):
        engine.apply_config({"bixel_primary_fluence": "custom"}, strict=True)


def _water_cube(n, resolution, target_radius):
    """Water cube of n^3 voxels with a spherical target (radius in voxels) on the center voxel."""
    img = sitk.Image(n, n, n, sitk.sitkInt16)
    img.SetSpacing((resolution, resolution, resolution))
    ct = create_ct(cube_hu=img)

    c = (n - 1) / 2
    g = np.arange(n)
    yy, xx, zz = np.meshgrid(g, g, g, indexing="ij")
    target = (xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2 <= target_radius**2
    cst = create_cst(
        [
            [0, "Body", "OAR", np.arange(1, n**3 + 1, dtype=float), 2, []],
            [1, "Target", "TARGET", np.flatnonzero(target.ravel(order="F")) + 1.0, 1, []],
        ],
        ct=ct,
    )
    return ct, cst


@pytest.fixture(scope="module")
def water_sphere():
    """Water cube of 51^3 voxels at 2 mm with a centered spherical target of radius 34 mm."""
    return _water_cube(51, 2.0, 17)


@pytest.fixture(scope="module")
def ramp_fluence_machine():
    """Load the Generic photon machine with a primary fluence rising linearly off axis."""
    machine = load_from_name("photons", "Generic")
    r = np.arange(401.0)
    for kernel in machine.pb_kernels.values():
        kernel.primary_fluence = np.column_stack([r, r])
    return machine


def _single_bixel_dose(water_sphere, machine, gantry_angle, ray_pos_bev, fluence_mode):
    """Dose of the single 5 mm bixel at ray_pos_bev [mm] and the voxel centroid in world x, y, z."""
    ct, cst = water_sphere
    pln = PhotonPlan(machine=machine)
    pln.prop_stf = {
        "gantry_angles": [float(gantry_angle)],
        "couch_angles": [0.0],
        "bixel_width": 5.0,
    }
    pln.prop_dose_calc["enable_dij_sampling"] = False
    pln.prop_dose_calc["bixel_primary_fluence"] = fluence_mode
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 2.0, "y": 2.0, "z": 2.0}}

    stf = generate_stf(ct, cst, pln)
    beam = stf.beams[0]
    beam.rays = [r for r in beam.rays if np.allclose(r.ray_pos_bev, ray_pos_bev, atol=1e-6)]
    assert len(beam.rays) == 1

    image = calc_dose_forward(ct, cst, stf, pln, weights=np.ones(1))["physical_dose"].values
    dose = sitk.GetArrayFromImage(image)
    zyx = (np.indices(dose.shape).reshape(3, -1) @ dose.ravel()) / dose.sum()
    centroid = np.array(image.TransformContinuousIndexToPhysicalPoint(zyx[::-1].tolist()))
    return dose, centroid


@pytest.mark.parametrize(
    "ray_pos_bev", [[-30.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 0.0, -30.0], [0.0, 0.0, 30.0]]
)
def test_custom_primary_fluence_tilt_direction(water_sphere, ramp_fluence_machine, ray_pos_bev):
    """A fluence rising off axis pulls an off-axis bixel's dose outward, along its own offset.

    At gantry 0 the beam's eye view x and z are the world x and z.
    """
    _, uniform = _single_bixel_dose(water_sphere, ramp_fluence_machine, 0, ray_pos_bev, "uniform")
    _, custom = _single_bixel_dose(water_sphere, ramp_fluence_machine, 0, ray_pos_bev, "convolved")
    shift = custom - uniform

    axis = 0 if ray_pos_bev[0] != 0.0 else 2
    other = 2 - axis
    assert np.sign(shift[axis]) == np.sign(ray_pos_bev[axis])
    assert abs(shift[other]) < 1e-3 * abs(shift[axis])


@pytest.mark.parametrize("mode", ["weighted", "convolved"])
def test_custom_primary_fluence_gantry_invariance(water_sphere, ramp_fluence_machine, mode):
    """In a phantom symmetric under gantry rotation, an off-axis bixel's fluence is the same."""
    integral = [
        _single_bixel_dose(water_sphere, ramp_fluence_machine, g, [30.0, 0.0, 0.0], mode)[0].sum()
        for g in (0, 90, 180, 270)
    ]
    assert np.allclose(integral, integral[0], rtol=1e-3)


@pytest.mark.parametrize("ray_pos_bev", [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [-20.0, 0.0, 15.0]])
def test_weighted_primary_fluence_scales_uniform_bixel(
    water_sphere, ramp_fluence_machine, ray_pos_bev
):
    """A weighted bixel is the uniform bixel scaled by its mean primary fluence.

    The weight is the mean over the bixel, so the bixel carries the total fluence of the
    convolved bixel: their integral doses agree although the dose shapes do not.
    """
    args = (water_sphere, ramp_fluence_machine, 0, ray_pos_bev)
    uniform, _ = _single_bixel_dose(*args, "uniform")
    weighted, _ = _single_bixel_dose(*args, "weighted")
    convolved, _ = _single_bixel_dose(*args, "convolved")

    weight = weighted.sum() / uniform.sum()
    assert np.allclose(weighted, weight * uniform, rtol=1e-5, atol=1e-6 * weighted.max())
    # The ramp fluence equals the distance to the axis [mm]: average it over the 5 mm bixel
    # sampled at the default 0.5 mm convolution resolution
    g = 0.5 * (np.arange(10) - 4.5)
    gx, gz = np.meshgrid(g + ray_pos_bev[0], g + ray_pos_bev[2])
    assert weight == pytest.approx(np.hypot(gx, gz).mean(), rel=1e-4)
    assert weighted.sum() == pytest.approx(convolved.sum(), rel=1e-3)


def _generic_kernels():
    """Kernel positions [mm] and kernel components [1/mm^2] of the Generic photon machine."""
    machine = load_from_name("photons", "Generic")
    kernel = next(iter(machine.pb_kernels.values()))
    return kernel.kernel_pos, kernel.get_kernels_at_ssd(kernel.kernel_ssds[0])


def _kernel_matrices(kernel_pos, kernels, resolution, limit):
    grid = resolution * np.arange(-limit, limit + 1)
    x, z = np.meshgrid(grid, grid, indexing="xy")
    return PhotonPencilBeamSVDEngine._kernel_matrices(kernel_pos, kernels, x, z, resolution), x, z


def test_kernel_matrices_unchanged_at_tabulation_spacing():
    """At the tabulation spacing, the central disc weight equals sampling the kernels."""
    kernel_pos, kernels = _generic_kernels()
    resolution = kernel_pos[1] - kernel_pos[0]
    mxs, x, z = _kernel_matrices(kernel_pos, kernels, resolution, 40)
    r = np.sqrt(x**2 + z**2)
    for c in range(kernels.shape[0]):
        sampled = resolution**2 * np.interp(r, kernel_pos, kernels[c], left=0.0, right=0.0)
        np.testing.assert_allclose(mxs[c], sampled, rtol=0.0, atol=1e-12)


def test_kernel_matrices_integral_independent_of_resolution():
    """The first kernel entry is the integral over the central disc, not a density.

    Sampled like a density, it scaled the kernel integral with the resolution squared (about
    three times the integral at 1 mm).
    """
    kernel_pos, kernels = _generic_kernels()
    integrals = np.array(
        [
            _kernel_matrices(kernel_pos, kernels, res, int(np.ceil(kernel_pos[-1] / res)))[0].sum(
                axis=(1, 2)
            )
            for res in (0.1, 0.25, 0.5, 1.0)
        ]
    )
    # Within 1 % of the dominating first component, compared to the tabulation spacing (0.5 mm)
    np.testing.assert_allclose(
        integrals, np.tile(integrals[2], (4, 1)), rtol=0.0, atol=1e-2 * abs(integrals[2, 0])
    )


def test_open_field_dose_independent_of_convolution_resolution():
    """The central axis dose of an open field does not depend on int_conv_resolution."""
    ct, cst = _water_cube(31, 2.0, 5)
    pln = _plan_with_20mm_cutoffs(
        {"gantry_angles": [0.0], "couch_angles": [0.0], "bixel_width": 5.0}
    )
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 2.0, "y": 2.0, "z": 2.0}}
    stf = generate_stf(ct, cst, pln)

    axis_dose = []
    for res in (0.25, 0.5, 1.0):
        pln.prop_dose_calc["int_conv_resolution"] = res
        dose = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln).physical_dose.values)
        axis_dose.append(dose[15, 15, 15])
    np.testing.assert_allclose(axis_dose, axis_dose[1], rtol=1e-2)


def _plan_with_20mm_cutoffs(prop_stf):
    """Photon plan on a 1 mm dose grid with 20 mm kernel and lateral cutoffs, no dij sampling."""
    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = prop_stf
    pln.prop_dose_calc["enable_dij_sampling"] = False
    pln.prop_dose_calc["geometric_lateral_cutoff"] = 20.0
    pln.prop_dose_calc["kernel_cutoff"] = 20.0
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 1.0, "y": 1.0, "z": 1.0}}
    return pln


def _max_mirror_difference(dose):
    """Largest difference to the mirror image along x or z, relative to the maximum dose."""
    # Image arrays are (z, y, x)
    return max(np.abs(dose - dose[:, :, ::-1]).max(), np.abs(dose - dose[::-1]).max()) / dose.max()


def test_bixel_dose_mirror_symmetric_with_kernel_cutoff():
    """A cut-off kernel and the Gaussian penumbra filter are sampled symmetrically."""
    ct, cst = _water_cube(41, 1.0, 5)
    pln = _plan_with_20mm_cutoffs(
        {"gantry_angles": [0.0], "couch_angles": [0.0], "bixel_width": 5.0}
    )

    stf = generate_stf(ct, cst, pln)
    beam = stf.beams[0]
    beam.rays = [r for r in beam.rays if np.allclose(r.ray_pos_bev, 0.0)]
    assert len(beam.rays) == 1

    dose = calc_dose_forward(ct, cst, stf, pln, weights=np.ones(1))["physical_dose"].values
    assert _max_mirror_difference(sitk.GetArrayFromImage(dose)) < 1e-5


def test_field_dose_mirror_symmetric_with_kernel_cutoff():
    """The same holds for a symmetric 20 mm x 20 mm field in field-based dose calculation."""
    ct, cst = _water_cube(41, 1.0, 5)
    leaf_width = 5.0
    mlc = create_bld(
        {
            "device_type": "MLC",
            "device_orientation": "X",
            "leaf_position_boundaries": np.arange(-2 * leaf_width, 2 * leaf_width, leaf_width),
            "leaf_positions": [[-10.0, 10.0]] * 4,
            "leaf_width": leaf_width,
            "leaf_leakage": 0.0,
        }
    )
    pln = _plan_with_20mm_cutoffs(
        {
            "gantry_angles": [0.0],
            "couch_angles": [0.0],
            "generator": "photonSingleBixel",
            "beam_sequences": [BeamSequence.from_shapes([mlc], [1.0])],
            "resolution": 1.0,
            "energy": 6.0,
        }
    )

    stf = generate_stf(ct, cst, pln)
    dose = calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values
    assert _max_mirror_difference(sitk.GetArrayFromImage(dose)) < 1e-5


@pytest.mark.parametrize("gantry_angle", [0.0, 90.0, 225.0])
@pytest.mark.parametrize(
    ("open_half", "expected_shift"),
    [
        # Beam limiting devices are positioned in the beam's eye view frame of the ray matrix:
        # at gantry and couch angle 0, Y is LPS +z ...
        ("+Y", (0.0, 0.0, 1.0)),
        # ... and X is LPS +x. For a head-first supine patient these are IEC 61217 Y (toward
        # the gantry) and X (the patient's left) of DICOM RT, which agrees with the dose of a
        # planning system for single fields with asymmetric jaws and an MLC shape (XiO 4.64
        # phantom plans of the SlicerRtData repository).
        ("+X", (1.0, 0.0, 0.0)),
        # Jaws only, with the MLC fully open
        ("JAWX", (1.0, 0.0, 0.0)),
        ("JAWY", (0.0, 0.0, 1.0)),
    ],
)
def test_field_dose_follows_mlc_opening(water_sphere, open_half, expected_shift, gantry_angle):
    """The dose of a half-open MLC or jaw field lies on the side of the opening.

    The shift is given in the beam's eye view at gantry angle 0 and rotates with the gantry,
    so the field shape is applied in the beam's eye view, not in LPS.
    """
    ct, cst = water_sphere
    leaf_width = 5.0
    boundaries = np.arange(-20.0, 20.0, leaf_width)
    jaws = []
    if open_half == "+Y":
        positions = [[-20.0, 20.0] if b >= 0 else [0.0, 0.0] for b in boundaries]
    elif open_half == "+X":
        positions = [[0.0, 20.0]] * len(boundaries)
    else:
        positions = [[-20.0, 20.0]] * len(boundaries)
        jaws = [
            create_bld({"device_type": open_half, "positions": [0.0, 20.0], "field_width": 40.0})
        ]
    mlc = create_bld(
        {
            "device_type": "MLC",
            "device_orientation": "X",
            "leaf_position_boundaries": boundaries,
            "leaf_positions": positions,
            "leaf_width": leaf_width,
            "leaf_leakage": 0.0,
        }
    )
    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {
        "gantry_angles": [gantry_angle],
        "couch_angles": [0.0],
        "generator": "photonSingleBixel",
        "beam_sequences": [BeamSequence.from_shapes([mlc], [1.0], jaws=jaws)],
        "resolution": 1.0,
        "energy": 6.0,
    }
    pln.prop_dose_calc["enable_dij_sampling"] = False
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 2.0, "y": 2.0, "z": 2.0}}

    stf = generate_stf(ct, cst, pln)
    image = calc_dose_forward(ct, cst, stf, pln)["physical_dose"].values
    dose = sitk.GetArrayFromImage(image)
    zyx = (np.indices(dose.shape).reshape(3, -1) @ dose.ravel()) / dose.sum()
    centroid = np.array(image.TransformContinuousIndexToPhysicalPoint(zyx[::-1].tolist()))
    center = np.array(
        image.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in image.GetSize()])
    )
    shift = centroid - center

    # Lateral axes of the beam (ray_pos_bev x and z) in LPS; the depth axis is left out, as
    # the depth dose moves the centroid along the beam
    rotation = lps.get_beam_rotation_matrix(gantry_angle, 0.0)
    lateral = rotation[:, [0, 2]]
    shift_bev = lateral.T @ shift
    expected = np.asarray(expected_shift)[[0, 2]]
    # The centroid of the 20 mm wide half field lies about 10 mm off the central axis
    assert shift_bev @ expected > 5.0
    assert np.abs(shift_bev - (shift_bev @ expected) * expected).max() < 1.0


def test_dij_sampling_keeps_total_dose(test_data_photons):
    """Sampling drops tail voxels, but is unbiased: every tail voxel can be kept."""
    pln, ct, cst, stf, _, _ = test_data_photons
    pln.prop_dose_calc["enable_dij_sampling"] = False
    full = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]
    pln.prop_dose_calc["enable_dij_sampling"] = True
    sampled = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]

    assert sampled.nnz < full.nnz
    assert sampled.sum() == pytest.approx(full.sum(), rel=1.5e-3)


def test_closed_field_gives_leakage_dose_only():
    from pyRadPlan import load_tg119

    ct, cst = load_tg119()

    def dose(leakage: float) -> np.ndarray:
        mlc = _mlc(0.0).model_copy(update={"leaf_leakage": leakage})
        pln = PhotonPlan(machine="Generic")
        pln.prop_stf = {
            "gantry_angles": [0.0],
            "couch_angles": [0.0],
            "generator": "photonSingleBixel",
            "beam_sequences": [BeamSequence.from_shapes([mlc], [1.0])],
            "resolution": 2.0,
            "energy": 6.0,
        }
        pln.prop_dose_calc["dose_grid"] = {"resolution": [10.0, 10.0, 10.0]}
        result = calc_dose_forward(ct, cst, generate_stf(ct, cst, pln), pln)
        return sitk.GetArrayFromImage(result.physical_dose.values)

    assert not dose(0.0).any()
    transmitted = dose(1.0)
    assert transmitted.max() > 0
    np.testing.assert_allclose(dose(0.02), 0.02 * transmitted, rtol=1e-4, atol=1e-6)
