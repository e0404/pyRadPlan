"""Backend image resampling agrees with SimpleITK, including invalid depths."""

import importlib

import array_api_compat
import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.core import Grid
from pyRadPlan.core.resample import ArrayBackendGridResampler
from pyRadPlan.core.resample import resample_image
from pyRadPlan.core.xp_utils import to_numpy
from pyRadPlan.core.xp_utils._image_interpolation import interpolate_image_linear


@pytest.fixture(params=["numpy", "array_api_strict", "torch", "cupy", "jax.numpy"])
def xp(request):
    """Provide a real (also immutable) backend or the strict Array API reference."""
    module = pytest.importorskip(request.param)
    if request.param == "cupy" and not module.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if request.param == "jax.numpy":
        jax = importlib.import_module("jax")
        previous = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        try:
            yield array_api_compat.get_namespace(module.asarray([0.0]))
        finally:
            jax.config.update("jax_enable_x64", previous)
    else:
        yield array_api_compat.get_namespace(module.asarray([0.0]))


@pytest.mark.parametrize("shape", [(5, 6, 7), (1, 6, 7)])
@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("oblique", [False, True])
def test_resampler_matches_sitk(xp, shape, with_nan, oblique):
    """Compare finite values and NaN footprints on different physical grids."""
    values = np.random.default_rng(23).normal(size=shape).astype(np.float32)
    if with_nan:
        values.ravel()[::7] = np.nan
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((3.2, -5.7, 0.3))
    image.SetSpacing((1.3, 2.1, 3.4))
    if oblique:
        a = 0.3
        image.SetDirection((np.cos(a), -np.sin(a), 0.0, np.sin(a), np.cos(a), 0.0, 0.0, 0.0, 1.0))
    source = Grid.from_sitk_image(image)
    target = Grid(
        resolution=dict(x=0.9, y=1.7, z=2.3),
        dimensions=(13, 10, 9),
        origin=np.array([-0.5, -7.1, -2.1]),
    )
    expected = sitk.GetArrayFromImage(
        resample_image(image, interpolator=sitk.sitkLinear, target_grid=target)
    ).ravel()
    # Includes arbitrary order, duplicate indices and small chunk boundaries.
    indices = np.concatenate((np.arange(target.num_voxels)[::-1], [0, 3, 0]))
    sample = ArrayBackendGridResampler(source, target, xp.asarray(indices), chunk_size=37)
    actual = to_numpy(sample(xp.asarray(values)))
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected[indices]))
    np.testing.assert_allclose(actual, expected[indices], rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize(
    "point",
    [
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        (-0.5, 1.2, 1.3),
        (-0.5001, 1.2, 1.3),
        (2.5, 1.2, 1.3),
        (2.4999, 1.2, 1.3),
        (1.0, 0.2, 0.3),
    ],
)
def test_nan_neighbors_and_half_voxel_boundaries(xp, point):
    """Preserve exact samples and nearest extrapolation at image boundaries."""
    values = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    values[2, 2, 2] = np.nan
    image = sitk.GetImageFromArray(values)
    target = Grid(
        resolution=dict(x=1.0, y=1.0, z=1.0), dimensions=(1, 1, 1), origin=np.array(point)
    )
    expected = sitk.GetArrayFromImage(
        resample_image(image, interpolator=sitk.sitkLinear, target_grid=target)
    ).ravel()
    actual = interpolate_image_linear(xp.asarray(values), xp.asarray([point], dtype=xp.float64))
    np.testing.assert_allclose(to_numpy(actual), expected, rtol=1e-6, atol=1e-6)


def test_matching_grid_and_empty_selection(xp):
    """Gather exact samples on an unchanged grid, including empty selections."""
    grid = Grid(resolution=dict(x=1.0, y=1.0, z=1.0), dimensions=(3, 3, 3))
    values = xp.reshape(xp.arange(27, dtype=xp.float32), (3, 3, 3))
    for indices in ([26, 0, 3, 3], []):
        sample = ArrayBackendGridResampler(grid, grid, xp.asarray(indices, dtype=xp.int64))
        np.testing.assert_array_equal(to_numpy(sample(values)), np.array(indices))


def test_empty_selection_on_different_grid(xp):
    """An empty selection yields an empty result of the image dtype without interpolating."""
    source = Grid(resolution=dict(x=1.0, y=1.0, z=1.0), dimensions=(3, 3, 3))
    target = source.resample(dict(x=0.7, y=1.3, z=0.9))
    values = xp.reshape(xp.arange(27, dtype=xp.float32), (3, 3, 3))
    sample = ArrayBackendGridResampler(source, target, xp.asarray([], dtype=xp.int64))
    actual = sample(values)
    assert actual.shape == (0,)
    assert actual.dtype == values.dtype
    assert array_api_compat.array_namespace(actual) == xp


@pytest.mark.parametrize("indices", [[-1], [27]])
def test_resampler_rejects_invalid_indices(xp, indices):
    """Do not let invalid target offsets wrap into a different physical location."""
    grid = Grid(resolution=dict(x=1.0, y=1.0, z=1.0), dimensions=(3, 3, 3))
    with pytest.raises(ValueError, match="outside"):
        ArrayBackendGridResampler(grid, grid, xp.asarray(indices, dtype=xp.int64))


@pytest.mark.parametrize("angle", [0.2, 0.7])
def test_resampled_oblique_grid_preserves_nan_footprint(xp, angle, assert_resampled_like_sitk):
    """Grid-aligned queries must retain the image resampler's NaN boundary behavior."""
    values = np.random.default_rng(11).normal(size=(7, 8, 9)).astype(np.float32)
    values.ravel()[::13] = np.nan
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((1.3, 2.1, 1.7))
    image.SetOrigin((-3.0, 8.0, -2.0))
    image.SetDirection(
        (np.cos(angle), -np.sin(angle), 0.0, np.sin(angle), np.cos(angle), 0.0, 0.0, 0.0, 1.0)
    )
    source = Grid.from_sitk_image(image)
    target = source.resample(dict(x=2.1, y=2.9, z=3.1))
    expected = sitk.GetArrayFromImage(
        resample_image(image, interpolator=sitk.sitkLinear, target_grid=target)
    ).ravel()
    indices = np.arange(target.num_voxels)
    sample = ArrayBackendGridResampler(source, target, xp.asarray(indices))
    actual = to_numpy(sample(xp.asarray(values)))
    assert_resampled_like_sitk(actual, expected, source, target, indices, rtol=2e-6, atol=2e-6)


def _aligned_case(flip, with_nan):
    values = np.random.default_rng(5).normal(size=(6, 7, 8))
    if with_nan:
        values.ravel()[::5] = np.nan
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((1.1, -2.3, 0.7))
    image.SetSpacing((1.9, 1.6, 2.2))
    if flip:
        image.SetDirection((1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0))
    target = Grid(
        resolution=dict(x=0.7, y=0.9, z=1.3),
        dimensions=(21, 17, 11),
        origin=np.array([-0.4, -3.0, -1.6]) if not flip else np.array([-0.4, -12.0, -11.0]),
    )
    return values, Grid.from_sitk_image(image), target


_SELECTIONS = {
    "full": lambda n: np.arange(n),
    "slab": lambda n: np.arange(2 * 21 * 17, 5 * 21 * 17),
    "box": lambda n: (
        (np.arange(3, 8)[:, None, None] * 17 + np.arange(2, 15)[None, :, None]) * 21
        + np.arange(4, 19)[None, None, :]
    ).ravel(),
    "scattered": lambda n: np.random.default_rng(2).permutation(n)[: n // 3],
}


@pytest.mark.parametrize("selection", _SELECTIONS)
@pytest.mark.parametrize("interpolator", [sitk.sitkLinear, sitk.sitkNearestNeighbor])
@pytest.mark.parametrize("extrapolate", ["nearest", -2.5])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_aligned_grids_match_the_general_evaluation(
    xp, selection, interpolator, extrapolate, flip, dtype
):
    """Per-axis weights reproduce the scanline evaluation; linear boxes to rounding."""
    values, source, target = _aligned_case(flip, with_nan=interpolator == sitk.sitkLinear)
    indices = xp.asarray(_SELECTIONS[selection](target.num_voxels))
    options = dict(interpolator=interpolator, extrapolate=extrapolate, chunk_size=300)
    fast = ArrayBackendGridResampler(source, target, indices, **options)
    assert fast._axes is not None
    assert (fast._box is not None) == (selection != "scattered")
    general = ArrayBackendGridResampler(source, target, indices, **options)
    general._axes = general._box = None
    image = xp.asarray(values.astype(dtype))
    actual, expected = to_numpy(fast(image)), to_numpy(general(image))
    assert actual.dtype == expected.dtype
    if interpolator == sitk.sitkNearestNeighbor or selection == "scattered":
        np.testing.assert_array_equal(actual, expected)
        return
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    tolerance = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_a_box_without_nan_matches_the_general_evaluation(xp):
    """Images with finite values skip the NaN guard of the blends."""
    values, source, target = _aligned_case(flip=False, with_nan=False)
    indices = xp.asarray(_SELECTIONS["full"](target.num_voxels))
    fast = ArrayBackendGridResampler(source, target, indices)
    general = ArrayBackendGridResampler(source, target, indices)
    general._axes = general._box = None
    image = xp.asarray(values)
    np.testing.assert_allclose(
        to_numpy(fast(image)), to_numpy(general(image)), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("selection", ["full", "scattered"])
@pytest.mark.parametrize("oblique", [False, True])
def test_stacked_images_are_resampled_alike(xp, selection, oblique):
    """Leading dimensions hold images that are resampled with the same geometry."""
    values, source, target = _aligned_case(flip=False, with_nan=False)
    if oblique:
        source = Grid(
            resolution=source.resolution,
            dimensions=source.dimensions,
            origin=source.origin,
            direction=np.array(
                [[np.cos(0.4), -np.sin(0.4), 0.0], [np.sin(0.4), np.cos(0.4), 0.0], [0, 0, 1.0]]
            ),
        )
    stack = np.stack([values * (i + 1) for i in range(6)]).reshape(2, 3, *values.shape)
    indices = xp.asarray(_SELECTIONS[selection](target.num_voxels))
    sample = ArrayBackendGridResampler(source, target, indices, chunk_size=500)
    actual = to_numpy(sample(xp.asarray(stack)))
    assert actual.shape == (2, 3, indices.shape[0])
    for i in range(2):
        for j in range(3):
            np.testing.assert_array_equal(actual[i, j], to_numpy(sample(xp.asarray(stack[i, j]))))


def test_a_box_out_of_order_is_resampled_by_voxel(xp):
    """A selection covering a box in another order still yields its values in that order."""
    values, source, target = _aligned_case(flip=False, with_nan=False)
    indices = np.arange(target.num_voxels)
    shuffled = np.random.default_rng(4).permutation(indices)
    box = ArrayBackendGridResampler(source, target, xp.asarray(indices))
    sample = ArrayBackendGridResampler(source, target, xp.asarray(shuffled))
    assert sample._box is None
    np.testing.assert_allclose(
        to_numpy(sample(xp.asarray(values))),
        to_numpy(box(xp.asarray(values)))[shuffled],
        rtol=1e-12,
        atol=1e-12,
    )


def test_a_box_is_verified_slab_by_slab(xp):
    """A box in C order is recognized, and a deviation from it in the last slab is not."""
    values, source, target = _aligned_case(flip=False, with_nan=False)
    indices = np.arange(target.num_voxels)
    assert ArrayBackendGridResampler(source, target, xp.asarray(indices), chunk_size=64)._box
    swapped = indices.copy()
    swapped[[-1, -2]] = swapped[[-2, -1]]
    sample = ArrayBackendGridResampler(source, target, xp.asarray(swapped), chunk_size=64)
    assert sample._box is None
    reverse = ArrayBackendGridResampler(source, target, xp.asarray(indices[::-1].copy()))
    assert reverse._box is None
    expected = ArrayBackendGridResampler(source, target, xp.asarray(indices))(xp.asarray(values))
    np.testing.assert_allclose(
        to_numpy(sample(xp.asarray(values))), to_numpy(expected)[swapped], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("extrapolate", ["nearest", -2.5])
@pytest.mark.parametrize("oblique", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_retained_weights_match_the_default_evaluation(xp, extrapolate, oblique, dtype):
    """The sparse weight matrix gives the default values to rounding, NaN footprint included."""
    values, source, target = _aligned_case(flip=True, with_nan=True)
    if oblique:
        source = Grid(
            resolution=source.resolution,
            dimensions=source.dimensions,
            origin=source.origin,
            direction=np.array(
                [[1.0, 0, 0], [0, np.cos(0.3), -np.sin(0.3)], [0, np.sin(0.3), np.cos(0.3)]]
            ),
        )
    stack = np.stack([values, 2 * values, values[::-1]]).astype(dtype)
    indices = xp.asarray(_SELECTIONS["scattered"](target.num_voxels))
    options = dict(extrapolate=extrapolate, chunk_size=400)
    default = ArrayBackendGridResampler(source, target, indices, **options)
    retained = ArrayBackendGridResampler(source, target, indices, retain_weights=True, **options)
    expected = to_numpy(default(xp.asarray(stack)))
    if retained._matrix is None:
        pytest.skip("No sparse matrices in this backend")
    actual = to_numpy(retained(xp.asarray(stack)))
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    tolerance = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_retained_weights_leave_nearest_and_integer_images_to_the_default(xp):
    """Integer images and nearest neighbor interpolation keep their exact evaluation."""
    values, source, target = _aligned_case(flip=False, with_nan=False)
    labels = xp.asarray((values > 0).astype(np.int16))
    indices = xp.asarray(_SELECTIONS["scattered"](target.num_voxels))
    nearest = ArrayBackendGridResampler(
        source, target, indices, interpolator=sitk.sitkNearestNeighbor, retain_weights=True
    )
    assert nearest._matrix is None
    plain = ArrayBackendGridResampler(
        source, target, indices, interpolator=sitk.sitkNearestNeighbor
    )
    np.testing.assert_array_equal(to_numpy(nearest(labels)), to_numpy(plain(labels)))


def test_retained_weights_with_an_empty_selection(xp):
    """An empty selection builds no weight matrix and yields an empty result."""
    source = Grid(resolution=dict(x=1.0, y=1.0, z=1.0), dimensions=(3, 3, 3))
    target = source.resample(dict(x=0.7, y=1.3, z=0.9))
    values = xp.reshape(xp.arange(27, dtype=xp.float32), (3, 3, 3))
    sample = ArrayBackendGridResampler(
        source, target, xp.asarray([], dtype=xp.int64), retain_weights=True
    )
    assert sample._matrix is None
    actual = sample(values)
    assert actual.shape == (0,)
    assert actual.dtype == values.dtype
