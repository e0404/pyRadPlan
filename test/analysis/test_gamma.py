import importlib
from types import SimpleNamespace

import array_api_compat
import numpy as np
import pytest
import SimpleITK as sitk

import pyRadPlan.analysis._gamma as gamma_module
from pyRadPlan.analysis import GammaResult, gamma_index
from pyRadPlan.core import ComputeCancelledError, ComputeControl, observe_control
from pyRadPlan.core.xp_utils import to_numpy


@pytest.fixture
def gaussian():
    z, y, x = np.meshgrid(*[np.arange(30)] * 3, indexing="ij")
    return 2.0 * np.exp(-((z - 15) ** 2 + (y - 15) ** 2 + (x - 15) ** 2) / (2 * 5.0**2))


def test_identical_and_uniformly_scaled_cubes(gaussian):
    result = gamma_index(gaussian, gaussian, (2, 2, 2))
    assert isinstance(result, GammaResult)
    assert np.nanmax(result.gamma) == 0.0
    assert result.pass_rate() == 100.0

    ref = np.ones((5, 5, 5))
    scaled = gamma_index(ref, ref * 1.02, (1, 1, 1), dta=1.0, dose_diff=3.0)
    np.testing.assert_allclose(scaled.values(), 2.0 / 3.0)


def test_threshold_excludes_low_dose(gaussian):
    result = gamma_index(gaussian, gaussian, (2, 2, 2), threshold=50.0)
    assert np.array_equal(result.evaluated, gaussian >= 0.5 * gaussian.max())
    assert np.isnan(result.gamma[0, 0, 0])


def test_shift_within_dta_passes(gaussian):
    shifted = np.roll(gaussian, 1, axis=2)
    # A step of DTA / 15 = 0.2 mm puts a search shell at the 2 mm shift.
    result = gamma_index(gaussian, shifted, (2, 2, 2), dta=3.0, dose_diff=0.5, interp_fraction=15)
    assert np.nanmax(result.gamma) == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert result.pass_rate() == 100.0


def test_shift_beyond_dta_fails(gaussian):
    shifted = np.roll(gaussian, 2, axis=0)
    result = gamma_index(gaussian, shifted, (3, 1, 1), dta=1.0, dose_diff=1.0)
    assert result.pass_rate() < 100.0


def test_local_criterion_is_relative_to_local_dose():
    ref = np.ones((6, 5, 5))
    ref[3:, :, :] = 0.5
    local = gamma_index(ref, ref * 1.03, (1, 1, 1), dta=0.1, dose_diff=3.0, local=True)
    glob = gamma_index(ref, ref * 1.03, (1, 1, 1), dta=0.1, dose_diff=3.0)
    # Away from the dose step, where the search cannot find a closer dose.
    np.testing.assert_allclose(local.gamma[[0, 5]], 1.0, atol=1e-9)
    np.testing.assert_allclose(glob.gamma[5], 0.5, atol=1e-9)


def test_subvoxel_interpolation_finds_half_voxel_shift():
    x = np.linspace(0.0, 1.0, 11)
    ref = np.broadcast_to(x, (3, 3, 11)).copy()
    ev = ref + 0.05
    coarse = gamma_index(
        ref, ev, (1, 1, 1), dta=1.0, dose_diff=1.0, threshold=0, interp_fraction=1
    )
    fine = gamma_index(ref, ev, (1, 1, 1), dta=1.0, dose_diff=1.0, threshold=0, interp_fraction=4)
    assert np.nanmean(fine.gamma) < np.nanmean(coarse.gamma)


def test_invalid_input_raises(gaussian):
    with pytest.raises(ValueError):
        gamma_index(gaussian, gaussian[:-1], (1, 1, 1))
    with pytest.raises(ValueError):
        gamma_index(gaussian, gaussian, (1, 1, 0))
    with pytest.raises(ValueError):
        gamma_index(gaussian, gaussian, (1, 1, 1), normalization_dose=0.0)
    with pytest.raises(ValueError):
        gamma_index(gaussian, gaussian, (1, 1, 1), evaluated_resolution=(1, -1, 1))


def test_sphere_shells_leave_no_gap_larger_than_the_step():
    step = 0.3
    shells = gamma_module._sphere_shells(3.0, step)
    assert [d for d, _ in shells] == pytest.approx(np.arange(len(shells)) * step)
    assert shells[-1][0] <= 3.0 + 1e-9
    for distance, points in shells[1:]:
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), distance)
        # Every direction lies within one step of a point on the sphere.
        rng = np.random.default_rng(0)
        probes = rng.normal(size=(2000, 3))
        probes *= distance / np.linalg.norm(probes, axis=1, keepdims=True)
        gaps = np.min(np.linalg.norm(probes[:, None] - points[None], axis=2), axis=1)
        assert gaps.max() <= step


def test_normalization_dose_sets_criterion_and_threshold():
    ref = np.ones((5, 5, 5))
    result = gamma_index(
        ref, ref * 1.02, (1, 1, 1), dta=1.0, dose_diff=3.0, normalization_dose=2.0
    )
    assert result.normalization_dose == 2.0
    # 0.02 Gy of 3 % of 2 Gy.
    np.testing.assert_allclose(result.values(), 1.0 / 3.0)
    ref[0] = 0.4
    assert gamma_index(ref, ref, (1, 1, 1), normalization_dose=2.0).evaluated.all()
    above = gamma_index(ref, ref, (1, 1, 1), threshold=30.0, normalization_dose=2.0)
    assert not above.evaluated[0].any()
    assert above.evaluated[1:].all()
    assert gamma_index(ref, ref, (1, 1, 1)).normalization_dose == 1.0


def _linear_dose(shape, resolution, offset=(0.0, 0.0, 0.0)):
    grids = np.meshgrid(
        *[o + np.arange(n) * r for n, r, o in zip(shape, resolution, offset)], indexing="ij"
    )
    return 1.0 + 0.02 * grids[0] - 0.01 * grids[1] + 0.03 * grids[2]


@pytest.mark.parametrize(
    ("ev_resolution", "ev_offset"),
    [
        ((2.0, 2.0, 2.0), (0.0, 0.0, 0.0)),
        ((2.0, 1.5, 3.0), (1.0, -0.5, 0.5)),
    ],
)
def test_evaluated_dose_on_another_grid(ev_resolution, ev_offset):
    ref = _linear_dose((20, 20, 20), (1.0, 1.0, 1.0))
    ev_shape = tuple(int(10 / r) + 1 for r in ev_resolution)
    ev = _linear_dose(ev_shape, ev_resolution, ev_offset)
    result = gamma_index(
        ref,
        ev,
        (1, 1, 1),
        threshold=0,
        evaluated_resolution=ev_resolution,
        evaluated_offset=ev_offset,
    )
    assert result.gamma.shape == ref.shape
    # Trilinear interpolation reproduces a linear dose, so every voxel within the
    # evaluated grid agrees exactly; the others are not evaluated.
    positions = np.stack(np.meshgrid(*[np.arange(20.0)] * 3, indexing="ij"), axis=-1)
    ev_end = np.asarray(ev_offset) + (np.asarray(ev_shape) - 1) * np.asarray(ev_resolution)
    inside = np.all((positions >= np.asarray(ev_offset) - 1e-9) & (positions <= ev_end + 1e-9), -1)
    np.testing.assert_array_equal(result.evaluated, inside)
    np.testing.assert_allclose(result.values(), 0.0, atol=1e-6)


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.0, 2.0, 0.0)])
def test_offset_can_be_a_numpy_vector(gaussian, offset):
    results = [
        gamma_index(gaussian, gaussian, (2.0, 2.0, 2.0), evaluated_offset=o, interp_fraction=3)
        for o in (offset, np.array(offset))
    ]
    np.testing.assert_array_equal(results[0].gamma, results[1].gamma)


def test_grouped_and_pointwise_search_agree(gaussian, monkeypatch):
    ev = 1.02 * gaussian[::2, ::2, ::2]
    kwargs = {"evaluated_resolution": (4.0, 4.0, 4.0), "evaluated_offset": (0.0, 2.0, 0.0)}
    grouped = gamma_index(gaussian, ev, (2, 2, 2), dta=2.0, dose_diff=2.0, **kwargs)
    monkeypatch.setattr(gamma_module, "_MAX_GROUPS", 0)
    pointwise = gamma_index(gaussian, ev, (2, 2, 2), dta=2.0, dose_diff=2.0, **kwargs)
    assert np.count_nonzero(grouped.evaluated) > 100
    np.testing.assert_allclose(pointwise.gamma, grouped.gamma, atol=1e-12, equal_nan=True)


def test_gamma_per_structure_from_masks(gaussian):
    ev = np.roll(gaussian, 2, axis=0) * 1.02
    core = np.zeros(gaussian.shape, dtype=bool)
    core[12:18, 12:18, 12:18] = True
    rim = np.zeros(gaussian.shape, dtype=np.uint8)
    rim[:, 13:16, :] = 1
    masks = {"core": core, "rim": rim, "empty": np.zeros(gaussian.shape, dtype=bool)}

    result = gamma_index(gaussian, ev, (2, 2, 2), dta=2.0, dose_diff=2.0, cst=masks)

    assert list(result.voi_masks) == ["core", "rim", "empty"]
    rates = result.voi_pass_rates()
    assert rates["core"] == result.pass_rate(core)
    assert rates["rim"] == result.pass_rate(rim)
    assert np.isnan(rates["empty"])
    np.testing.assert_array_equal(result.voi_values()["core"], result.values(core))
    assert gamma_index(gaussian, ev, (2, 2, 2)).voi_pass_rates() == {}

    # A StructureSet's masks are SimpleITK images in the (z, y, x) order of the arrays.
    structure_set = SimpleNamespace(
        vois=[SimpleNamespace(name="core", mask=sitk.GetImageFromArray(core.astype(np.uint8)))]
    )
    from_set = gamma_index(gaussian, ev, (2, 2, 2), dta=2.0, dose_diff=2.0, cst=structure_set)
    assert from_set.voi_pass_rates() == {"core": rates["core"]}
    with pytest.raises(ValueError, match="reference grid"):
        gamma_index(gaussian[1:], ev[1:], (2, 2, 2), cst=structure_set)


def _linear_image(size, spacing, origin, direction=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
    """Image of a dose linear in the physical position, sampled at the voxel centres."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), axis=-1)
    points = np.asarray(origin) + (index * np.asarray(spacing)) @ np.reshape(direction, (3, 3)).T
    dose = 2.0 + 0.02 * points[..., 0] - 0.01 * points[..., 1] + 0.015 * points[..., 2]
    image = sitk.GetImageFromArray(np.transpose(dose, (2, 1, 0)))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    return image


def test_images_on_the_same_grid_match_arrays():
    reference = _linear_image((12, 10, 8), (2.0, 3.0, 2.5), (-5.0, 4.0, 1.0))
    evaluated = sitk.GetImageFromArray(1.02 * sitk.GetArrayFromImage(reference))
    evaluated.CopyInformation(reference)

    result = gamma_index(reference, evaluated, dta=2.0, dose_diff=2.0)
    arrays = gamma_index(
        sitk.GetArrayFromImage(reference),
        sitk.GetArrayFromImage(evaluated),
        (2.5, 3.0, 2.0),
        dta=2.0,
        dose_diff=2.0,
    )

    np.testing.assert_array_equal(result.gamma, arrays.gamma)
    image = result.image()
    assert image.GetSize() == reference.GetSize()
    assert image.GetOrigin() == reference.GetOrigin()
    assert image.GetSpacing() == reference.GetSpacing()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), result.gamma)


def test_images_on_different_grids_are_placed_by_their_geometry():
    direction = (0, 1, 0, -1, 0, 0, 0, 0, 1)
    reference = _linear_image((16, 14, 12), (2.0, 2.0, 2.5), (0.0, 0.0, 0.0), direction)
    shift = np.reshape(direction, (3, 3)) @ np.array([1.0, -0.5, 0.75])
    evaluated = _linear_image((11, 10, 11), (3.0, 3.1, 2.7), tuple(shift), direction)

    result = gamma_index(reference, evaluated, threshold=0.0)

    # Linear doses interpolate exactly, so wherever the grids overlap gamma is 0.
    assert np.count_nonzero(result.evaluated) > 500
    np.testing.assert_allclose(result.values(), 0.0, atol=1e-6)
    assert not result.evaluated.all()  # the evaluated grid does not cover every voxel
    assert result.image().GetDirection() == reference.GetDirection()

    misaligned = _linear_image((11, 10, 11), (3.0, 3.1, 2.7), tuple(shift))
    with pytest.raises(ValueError, match="same direction"):
        gamma_index(reference, misaligned)


def test_image_input_errors():
    image = _linear_image((6, 6, 6), (2.0, 2.0, 2.0), (0.0, 0.0, 0.0))
    array = sitk.GetArrayFromImage(image)
    with pytest.raises(ValueError, match="omit resolution"):
        gamma_index(image, image, (2.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="reference as an image"):
        gamma_index(array, image, (2.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="omit evaluated_resolution"):
        gamma_index(image, image, evaluated_offset=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="resolution is required"):
        gamma_index(array, array)
    from_arrays = gamma_index(array, array, (2.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="no geometry"):
        from_arrays.image()
    assert from_arrays.image(image).GetSpacing() == image.GetSpacing()
    # A reference image with an evaluated array on the same grid works.
    assert gamma_index(image, array).pass_rate() == 100.0


def test_result_keeps_interp_fraction(gaussian):
    assert gamma_index(gaussian, gaussian, (2, 2, 2)).interp_fraction == 10
    assert gamma_index(gaussian, gaussian, (2, 2, 2), interp_fraction=5).interp_fraction == 5


def test_stop_request_cancels_the_search(gaussian):
    shifted = np.roll(gaussian, 1, axis=2)
    control = ComputeControl()
    control.request_stop()
    with observe_control(control), pytest.raises(ComputeCancelledError):
        gamma_index(gaussian, shifted, (2, 2, 2))
    assert gamma_index(gaussian, shifted, (2, 2, 2)).pass_rate() > 0


@pytest.fixture(params=["numpy", "array_api_strict", "torch", "jax.numpy"])
def backend(request):
    """Load optional backends only for their own cases."""
    module = pytest.importorskip(request.param)
    if request.param == "jax.numpy":
        jax = importlib.import_module("jax")
        previous = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        try:
            yield array_api_compat.array_namespace(module.asarray([0.0]))
        finally:
            jax.config.update("jax_enable_x64", previous)
    else:
        yield array_api_compat.array_namespace(module.asarray([0.0]))


def _backend_case(name, gaussian):
    shifted = np.roll(gaussian, 1, axis=2) * 1.01
    if name == "global":
        return gaussian, shifted, {}
    if name == "local":
        return gaussian, shifted, {"local": True}
    if name == "threshold":
        return gaussian, shifted, {"threshold": 60.0}
    return (
        gaussian[::2, ::2, ::2],
        shifted[:, 1:],
        {"evaluated_resolution": (1.0, 1.5, 1.0), "evaluated_offset": (0.3, -0.4, 0.2)},
    )


@pytest.mark.parametrize("case", ["global", "local", "threshold", "other_grid"])
def test_array_backends_match_numpy(backend, gaussian, case):
    reference, evaluated, options = _backend_case(case, gaussian)
    # Few search shells: eager jax compiles every operation per array shape, new in each shell.
    options["interp_fraction"] = 3
    expected = gamma_index(reference, evaluated, (2, 2, 2), **options)
    result = gamma_index(
        backend.asarray(reference), backend.asarray(evaluated), (2, 2, 2), **options
    )
    assert array_api_compat.array_namespace(result.gamma) == backend
    np.testing.assert_allclose(to_numpy(result.gamma), expected.gamma, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.isnan(to_numpy(result.gamma)), np.isnan(expected.gamma))
    assert result.pass_rate() == expected.pass_rate()


@pytest.mark.parametrize("max_gamma", [0.0, 0.5, float("nan")])
def test_search_radius_must_reach_the_dta(max_gamma):
    """A shorter search would count passing voxels as failures."""
    dose = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="max_gamma"):
        gamma_index(dose, dose, (1.0, 1.0, 1.0), max_gamma=max_gamma)
