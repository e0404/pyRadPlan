"""Image / Grid Resampling."""

import itertools
from typing import Literal, Union

import warnings

import array_api_compat
import numpy as np
import SimpleITK as sitk
from ._grids import Grid
from .xp_utils.helpers import to_numpy, to_namespace
from .xp_utils.typing import Array
from .xp_utils._image_interpolation import (
    blend,
    boundary_value,
    constant_like,
    interpolate_image_linear,
    interpolate_image_nearest,
    linear_axis_stencil,
    nearest_axis,
    sample_linear,
    sample_nearest,
)


def resample_image(
    input_image: sitk.Image,
    interpolator=sitk.sitkBSpline,
    target_image: sitk.Image = None,
    target_grid_spacing: tuple[float, float, float] = None,
    target_grid: Grid = None,
    extrapolate: Union[float, int, bool, Literal["nearest"]] = "nearest",
) -> sitk.Image:  # also accept sitk images and grid points. Can be dealt with with kwargs
    """
    Resample an sitk Image.

    Use target resolution, reference image, dimensions, or Grid as input.

    Parameters
    ----------
    input_image : sitk.Image
        The input image to be resampled.
    interpolator : sitk.InterpolatorEnum, optional
        The interpolator to use for resampling. Default is sitk.sitkBSpline.
    extrapolate : Union[float, int, bool, Literal["nearest"], None], optional
        The value to use for extrapolation outside the image boundaries. Default is "nearest".
    target_image : sitk.Image, optional
        The reference image to resample to. Default is None.
    target_grid_spacing : tuple[float,float,float], optional
        The target grid spacing to resample to. Default is None.
    target_grid : Grid, optional
        The target grid to resample to. Default is None.

    Returns
    -------
    sitk.Image
        The resampled image.

    Notes
    -----
    Exactly one of target_image, target_grid_spacing, or target_grid must be provided.
    """

    if [target_image, target_grid_spacing, target_grid].count(None) != 2:
        raise TypeError(
            "Only one of target_image, target_grid_spacing, or target_grid must be provided."
        )

    image_grid = Grid.from_sitk_image(input_image)

    if target_image is not None:
        target_grid = Grid.from_sitk_image(target_image)
    elif target_grid_spacing is not None:
        target_grid = image_grid.resample(target_grid_spacing)

    # BSpline (order 3) requires >= 4 voxels per dimension; fall back to linear for small images
    if interpolator == sitk.sitkBSpline and any(s < 4 for s in input_image.GetSize()):
        interpolator = sitk.sitkLinear

    resample = sitk.ResampleImageFilter()
    resample.UseNearestNeighborExtrapolatorOff()
    if extrapolate == "nearest":
        resample.UseNearestNeighborExtrapolatorOn()
    elif isinstance(extrapolate, (int, float)):
        resample.SetDefaultPixelValue(extrapolate)
    elif extrapolate is False:
        resample.SetDefaultPixelValue(0)
    elif extrapolate is True:
        resample.SetDefaultPixelValue(1)
    else:
        raise ValueError("Invalid value for 'extrapolate' parameter.")

    resample.SetOutputSpacing(target_grid.resolution_vector)
    resample.SetSize(target_grid.dimensions)
    resample.SetOutputDirection(target_grid.direction.ravel())
    resample.SetOutputOrigin(target_grid.origin)
    resample.SetInterpolator(interpolator)
    resampled_image = resample.Execute(input_image)

    return resampled_image


def resample_array(
    input_array: Array,
    reference_image: sitk.Image = None,
    reference_grid: Grid = None,
    interpolator=sitk.sitkBSpline,
    target_image: sitk.Image = None,
    target_grid_spacing: tuple[float, float, float] = None,
    target_grid: Grid = None,
    extrapolate: Union[float, int, bool, Literal["nearest"]] = "nearest",
    *,
    prefer_native: bool = True,
) -> Array:
    """Resample an array while preserving its namespace, device and dtype.

    Parameters
    ----------
    input_array : Array
        Scalar image in NumPy axis order, (z, y, x) for a 3D image.
    reference_image : SimpleITK.Image, optional
        Image supplying the input array's spatial metadata.
    reference_grid : Grid, optional
        Input spatial metadata, as an alternative to reference_image.
    interpolator : SimpleITK interpolator enum, optional
        Interpolation method, default sitkBSpline. Enums select semantics,
        independently of which library executes the interpolation.
    target_image : SimpleITK.Image, optional
        Image supplying the output geometry.
    target_grid_spacing : tuple[float, float, float], optional
        Output spacing; derive the remaining geometry from the input grid.
    target_grid : Grid, optional
        Explicit output geometry.
    extrapolate : float, int, bool or "nearest", optional
        Nearest-pixel extrapolation (default), or a constant outside the image.
    prefer_native : bool, optional
        Prefer SimpleITK for full NumPy/CuPy volumes (default True), including
        transfers for CuPy. False requests the Array API implementation and
        raises NotImplementedError for unsupported modes/dtypes/dimensions.

    Returns
    -------
    Array
        Resampled volume on the input namespace/device, in reversed grid-axis
        order and with the input dtype.

    Notes
    -----
    Supply exactly one reference and one target specification. With
    prefer_native=True, NumPy/CuPy use SimpleITK; other namespaces evaluate
    supported 3D linear/nearest interpolation on their own device and use
    SimpleITK for unsupported cases. A SimpleITK fallback involves a host round
    trip for device arrays. The requested interpolation mode is never replaced
    with linear, except for the existing small-image BSpline fallback in
    resample_image.

    For repeated geometry or selected target voxels, use
    :class:`ArrayBackendGridResampler` to retain backend mapping preparation.
    """
    if sum(x is not None for x in (reference_image, reference_grid)) != 1:
        raise TypeError("Only one of reference_image or reference_grid must be provided.")
    if sum(x is not None for x in (target_image, target_grid_spacing, target_grid)) != 1:
        raise TypeError(
            "Only one of target_image, target_grid_spacing, or target_grid must be provided."
        )
    if reference_image is not None:
        reference_grid = Grid.from_sitk_image(reference_image)
    xp = array_api_compat.array_namespace(input_array)
    device = array_api_compat.device(input_array)
    # Native full-volume execution is faster in the measured NumPy/CuPy workloads.
    # Prepared selected-voxel evaluation remains backend-resident.
    supported = (
        input_array.ndim == 3
        and len(reference_grid.dimensions) == 3
        and (target_image is None or target_image.GetDimension() == 3)
        and (target_grid is None or len(target_grid.dimensions) == 3)
        and _backend_interpolation_supported(xp, input_array.dtype, interpolator, extrapolate)
    )
    if not prefer_native and not supported:
        raise NotImplementedError(
            "Backend resampling does not support this mode/dtype/dimensionality; "
            "use prefer_native=True for SimpleITK fallback."
        )
    native_namespace = array_api_compat.is_numpy_namespace(
        xp
    ) or array_api_compat.is_cupy_namespace(xp)
    if prefer_native and (native_namespace or not supported):
        result = _resample_numpy_sitk(
            to_numpy(input_array),
            reference_grid=reference_grid,
            interpolator=interpolator,
            target_image=target_image,
            target_grid_spacing=target_grid_spacing,
            target_grid=target_grid,
            extrapolate=extrapolate,
        )
        return to_namespace(xp, result, device=device)
    if target_image is not None:
        target_grid = Grid.from_sitk_image(target_image)
    elif target_grid_spacing is not None:
        target_grid = reference_grid.resample(target_grid_spacing)
    indices = xp.arange(target_grid.num_voxels, dtype=xp.int64, device=device)
    prepared = ArrayBackendGridResampler(
        reference_grid, target_grid, indices, interpolator=interpolator, extrapolate=extrapolate
    )
    return xp.reshape(prepared(input_array), tuple(reversed(target_grid.dimensions)))


def _backend_interpolation_supported(xp, dtype, interpolator, extrapolate):
    """Select only image semantics implemented exactly by the Array API evaluator."""
    if interpolator not in (sitk.sitkLinear, sitk.sitkNearestNeighbor):
        return False
    if xp.isdtype(dtype, "real floating"):
        return dtype in (xp.float32, xp.float64)
    # Integer nearest-neighbor sampling must not convert labels through floats.
    # Constant casting outside the integer range is delegated to SimpleITK.
    if interpolator == sitk.sitkNearestNeighbor and xp.isdtype(dtype, "integral"):
        if extrapolate == "nearest":
            return True
        if isinstance(extrapolate, (int, float)):
            info = xp.iinfo(dtype)
            return info.min <= extrapolate <= info.max
    return False


def resample_numpy_array(
    input_array: np.ndarray,
    reference_image: sitk.Image = None,
    reference_grid: Grid = None,
    interpolator=sitk.sitkBSpline,
    target_image: sitk.Image = None,
    target_grid_spacing: tuple[float, float, float] = None,
    target_grid: Grid = None,
    extrapolate: Union[float, int, bool, Literal["nearest"]] = "nearest",
) -> np.ndarray:
    """Resample a NumPy volume; deprecated in favor of :func:`resample_array`.

    All positional arguments and SimpleITK interpolation semantics are retained.
    """
    warnings.warn(
        "resample_numpy_array is deprecated; use resample_array instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return resample_array(
        input_array,
        reference_image,
        reference_grid,
        interpolator,
        target_image,
        target_grid_spacing,
        target_grid,
        extrapolate,
    )


def _resample_numpy_sitk(
    input_array: np.ndarray,
    reference_image: sitk.Image = None,
    reference_grid: Grid = None,
    interpolator=sitk.sitkBSpline,
    target_image: sitk.Image = None,
    target_grid_spacing: tuple[float, float, float] = None,
    target_grid: Grid = None,
    extrapolate: Union[float, int, bool, Literal["nearest"]] = "nearest",
) -> np.ndarray:
    """Execute native image resampling on a host array."""
    if [reference_image, reference_grid].count(None) != 1:
        raise TypeError("Only one of reference_image or reference_grid must be provided.")

    if reference_image is not None:
        reference_grid = Grid.from_sitk_image(reference_image)

    array_sitk = sitk.GetImageFromArray(input_array)
    array_sitk.SetOrigin(reference_grid.origin)
    array_sitk.SetSpacing(reference_grid.resolution_vector)
    array_sitk.SetDirection(reference_grid.direction.ravel())

    resampled_array_sitk = resample_image(
        input_image=array_sitk,
        interpolator=interpolator,
        target_image=target_image,
        target_grid_spacing=target_grid_spacing,
        target_grid=target_grid,
        extrapolate=extrapolate,
    )

    return sitk.GetArrayFromImage(resampled_array_sitk)


class ArrayBackendGridResampler:
    """Prepare backend image resampling, optionally only at selected target voxels.

    Parameters
    ----------
    source_grid, target_grid : Grid
        Physical image geometry. Only 3D scalar images are supported.
    target_indices : Array
        Flat C-order indices in the target (z, y, x) volume. Their namespace and
        device determine execution placement. Use all target indices for a full
        volume, or a selection to avoid resampling unused voxels.
    interpolator : SimpleITK interpolator enum, optional
        sitkLinear (default) or sitkNearestNeighbor. Other methods are supported
        through the one-shot resample_array interface's native fallback.
    extrapolate : float, int, bool or "nearest", optional
        Nearest-pixel extrapolation (default), or a constant outside the image.
    chunk_size : int, optional
        Maximum query count per interpolation call, bounding temporary storage.
    retain_weights : bool, optional
        Build a sparse matrix of the linear interpolation weights of the selected
        voxels at creation and resample float images by multiplying it with them
        (default False). Much faster for many images (stacked in leading
        dimensions) on CPU, at about 70 bytes per selected voxel and a copy per
        image dtype in the backend; values agree
        with the default evaluation to rounding. Needs sparse matrices in the
        backend (NumPy with SciPy, CuPy, PyTorch or JAX); other backends, nearest
        neighbor interpolation and integer images use the default evaluation.

    Notes
    -----
    Retains selected indices and scanline endpoint maps, not full coordinate grids
    or eight neighbor arrays. Grid metadata is snapshotted at creation. Values
    must use the same namespace/device. Do not mutate retained target indices.
    Output is a 1D array in selection order; images stacked in leading dimensions,
    ``(..., z, y, x)``, are resampled alike into ``(..., N)``.

    When neither grid is rotated (diagonal direction matrices, flips allowed), the
    interpolation weights of each axis are computed once at creation, and other
    selections look their weights up. A selection that forms a box of the target
    grid in C order (a full volume, slices) is resampled one axis at a time, in the
    order that writes least and in slabs of at most ``chunk_size`` voxels per image.
    Linear interpolation of a box computes in the image dtype and agrees with the
    general evaluation to its rounding; all other evaluations accumulate in float64.
    Boundary and extrapolation semantics match SimpleITK image resampling.
    Float64 coordinate arithmetic preserves physical geometry independently of
    the image value precision.
    """

    def __init__(
        self,
        source_grid: Grid,
        target_grid: Grid,
        target_indices,
        *,
        interpolator=sitk.sitkLinear,
        extrapolate="nearest",
        chunk_size=262144,
        retain_weights=False,
    ):
        if interpolator not in (sitk.sitkLinear, sitk.sitkNearestNeighbor):
            raise NotImplementedError(
                "Prepared backend resampling supports linear and nearest neighbor."
            )
        if extrapolate != "nearest" and not isinstance(extrapolate, (int, float)):
            raise ValueError("Invalid value for 'extrapolate' parameter.")
        self.interpolator = interpolator
        self.extrapolate = extrapolate
        if len(source_grid.dimensions) != 3 or len(target_grid.dimensions) != 3:
            raise ValueError("Array image resampling requires 3D grids.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        xp = array_api_compat.array_namespace(target_indices)
        if target_indices.ndim != 1 or not xp.isdtype(target_indices.dtype, "integral"):
            raise ValueError("Target indices must be a one-dimensional integer array.")
        if bool(xp.any((target_indices < 0) | (target_indices >= target_grid.num_voxels))):
            raise ValueError("Target indices are outside the target grid.")
        self.xp = xp
        self.device = array_api_compat.device(target_indices)
        self.indices = target_indices
        self.chunk_size = chunk_size
        self.source_shape = tuple(reversed(source_grid.dimensions))
        self.target_dimensions = target_grid.dimensions
        self.same_grid = source_grid == target_grid
        source_matrix = source_grid.direction * source_grid.resolution_vector
        target_matrix = target_grid.direction * target_grid.resolution_vector
        inverse = xp.asarray(np.linalg.inv(source_matrix), dtype=xp.float64, device=self.device)
        matrix = xp.asarray(target_matrix, dtype=xp.float64, device=self.device)
        origin = xp.asarray(target_grid.origin, dtype=xp.float64, device=self.device)
        source_origin = xp.asarray(source_grid.origin, dtype=xp.float64, device=self.device)
        nx, ny, nz = self.target_dimensions
        rows = xp.arange(ny * nz, dtype=xp.int64, device=self.device)
        y = xp.astype(rows % ny, xp.float64)[:, None]
        z = xp.astype(rows // ny, xp.float64)[:, None]

        def transform(x):
            # Preserve image-transform and scanline arithmetic order. Collapsing
            # the affine map can change tiny weights at exact voxel boundaries,
            # which matters when neighboring radiological depths are NaN.
            point = origin + x * matrix[None, :, 0]
            point = point + y * matrix[None, :, 1]
            point = point + z * matrix[None, :, 2]
            delta = point - source_origin
            return (
                delta[:, 0:1] * inverse[None, :, 0]
                + delta[:, 1:2] * inverse[None, :, 1]
                + delta[:, 2:3] * inverse[None, :, 2]
            )

        self.start = transform(0.0)
        self.vector = transform(float(nx)) - self.start
        self._axes = None
        self._box = None
        if all(
            _is_diagonal(m) for m in (source_matrix, target_matrix, np.linalg.inv(source_matrix))
        ):
            self._prepare_axes()
        self._matrix = None
        self._matrices = {}
        if (
            retain_weights
            and interpolator == sitk.sitkLinear
            and not self.same_grid
            and target_indices.shape[0] > 0
            and _has_sparse_matrices(xp)
        ):
            self._matrix = self._weight_matrix()

    def _linear_stencils(self, indices):
        """Per-axis linear stencils ``(x, y, z)`` of selected target voxels."""
        xp = self.xp
        nx, ny, _ = self.target_dimensions
        if self._axes is not None:
            voxels = (indices % nx, (indices // nx) % ny, indices // (nx * ny))
            return [
                tuple(xp.take(a, v, axis=0) for a in axis) for axis, v in zip(self._axes, voxels)
            ]
        row = indices // nx
        fraction = xp.astype(indices % nx, xp.float64)[:, None] / float(nx)
        queries = xp.take(self.start, row, axis=0) + fraction * xp.take(self.vector, row, axis=0)
        sizes = tuple(reversed(self.source_shape))
        return [linear_axis_stencil(xp, queries[:, axis], sizes[axis]) for axis in range(3)]

    def _weight_matrix(self):
        """Build the (selected voxels x source voxels) matrix of interpolation weights."""
        from scipy import sparse  # noqa: PLC0415

        sz, sy, sx = self.source_shape
        rows, cols, weights, outside = [], [], [], []
        for start in range(0, self.indices.shape[0], self.chunk_size):
            stop = min(start + self.chunk_size, self.indices.shape[0])
            axes = [
                [to_numpy(a) for a in axis]
                for axis in self._linear_stencils(self.indices[start:stop])
            ]
            (lo_x, hi_x, w_x, n_x, o_x), (lo_y, hi_y, w_y, n_y, o_y) = axes[:2]
            lo_z, hi_z, w_z, n_z, o_z = axes[2]
            out = o_x | o_y | o_z
            inside = np.flatnonzero(~out)
            for z, wz in ((lo_z, 1.0 - w_z), (hi_z, w_z)):
                for y, wy in ((lo_y, 1.0 - w_y), (hi_y, w_y)):
                    for x, wx in ((lo_x, 1.0 - w_x), (hi_x, w_x)):
                        rows.append(start + inside)
                        cols.append(((z * sy + y) * sx + x)[inside])
                        weights.append((wz * wy * wx)[inside])
            if self.extrapolate == "nearest":
                border = np.flatnonzero(out)
                rows.append(start + border)
                cols.append(((n_z * sy + n_y) * sx + n_x)[border])
                weights.append(np.ones(border.size))
            outside.append(out)
        rows, cols, weights = (np.concatenate(a) for a in (rows, cols, weights))
        # A neighbor of zero weight must not contribute, not even a NaN.
        kept = weights != 0
        matrix = sparse.csr_array(
            (weights[kept], (rows[kept], cols[kept])),
            shape=(self.indices.shape[0], sz * sy * sx),
        )
        if self.extrapolate != "nearest":
            self._matrix_outside = to_namespace(
                self.xp, np.concatenate(outside), device=self.device
            )
        return matrix

    def _resample_matrix(self, values):
        """Resample by multiplying the weight matrix with the images."""
        xp = self.xp
        dtype = np.float32 if values.dtype == xp.float32 else np.float64
        if dtype not in self._matrices:
            self._matrices[dtype] = to_namespace(
                xp, self._matrix.astype(dtype), device=self.device
            )
        lead = values.shape[:-3]
        flat = xp.reshape(values, (-1, int(np.prod(self.source_shape))))
        result = self._matrices[dtype] @ xp.permute_dims(flat, (1, 0))
        if self.extrapolate != "nearest":
            constant = xp.asarray(self.extrapolate, dtype=values.dtype, device=self.device)
            result = xp.where(xp.reshape(self._matrix_outside, (-1, 1)), constant, result)
        return xp.reshape(xp.permute_dims(result, (1, 0)), lead + (self.indices.shape[0],))

    def _prepare_axes(self):
        """Prepare per-axis weights for grids without rotation, and detect box selections."""
        xp = self.xp
        nx, ny, nz = self.target_dimensions
        source_sizes = tuple(reversed(self.source_shape))
        fraction = xp.astype(xp.arange(nx, dtype=xp.int64, device=self.device), xp.float64)
        # The same arithmetic as the scanline evaluation in __call__: along a scanline only
        # x varies, and the cross terms of diagonal grids are exact zeros.
        queries = (
            self.start[0, 0] + fraction / float(nx) * self.vector[0, 0],
            self.start[:ny, 1],
            self.start[::ny, 2],
        )
        if self.interpolator == sitk.sitkLinear:
            self._axes = tuple(
                linear_axis_stencil(xp, q, size) for q, size in zip(queries, source_sizes)
            )
        else:
            self._axes = tuple(nearest_axis(xp, q, size) for q, size in zip(queries, source_sizes))

        box = self._find_box()
        if box is not None:
            self._box = self._prepare_box(*box)

    def _find_box(self):
        """Bounds ``(lower, upper)`` per axis if the selection is a box in C order, else None."""
        xp = self.xp
        nx, ny, _ = self.target_dimensions
        count = self.indices.shape[0]
        if count == 0:
            return None
        # In C order, a box starts at its lower and ends at its upper corner.
        first, last = int(self.indices[0]), int(self.indices[count - 1])
        lower = [first % nx, (first // nx) % ny, first // (nx * ny)]
        upper = [last % nx + 1, (last // nx) % ny + 1, last // (nx * ny) + 1]
        nbx, nby, nbz = (u - lo for lo, u in zip(lower, upper))
        if min(nbx, nby, nbz) <= 0 or nbx * nby * nbz != count:
            return None
        ranges = [
            xp.arange(lo, u, dtype=xp.int64, device=self.device) for lo, u in zip(lower, upper)
        ]
        per_slab = max(1, self.chunk_size // (nbx * nby))
        for z in range(0, nbz, per_slab):
            stop = min(z + per_slab, nbz)
            expected = (
                xp.reshape(ranges[2][z:stop], (-1, 1, 1)) * ny + xp.reshape(ranges[1], (1, -1, 1))
            ) * nx + xp.reshape(ranges[0], (1, 1, -1))
            actual = self.indices[z * nbx * nby : stop * nbx * nby]
            if not bool(xp.all(xp.reshape(expected, (-1,)) == actual)):
                return None
        return lower, upper

    def _prepare_box(self, lower, upper):
        """Restrict the per-axis weights to a box and plan its slabs along z."""
        xp = self.xp
        # Positions of the source index arrays in a stencil: lower, upper and nearest
        # neighbors for linear interpolation, the nearest neighbors otherwise.
        linear = self.interpolator == sitk.sitkLinear
        slots = (0, 1, 3) if linear else (0,)
        axes = [tuple(a[lo:u] for a in axis) for axis, lo, u in zip(self._axes, lower, upper)]
        # Elementwise extremes of the source indices; along an axis without rotation they
        # are monotonic, so the range of a run of voxels follows from its ends.
        extremes = []
        for axis in axes:
            low = high = axis[slots[0]]
            for i in slots[1:]:
                low, high = xp.minimum(low, axis[i]), xp.maximum(high, axis[i])
            extremes.append((low, high))

        def span(axis, start, stop):
            low, high = extremes[axis]
            ends = (start, stop - 1)
            return min(int(low[i]) for i in ends), max(int(high[i]) for i in ends) + 1

        nbz, nby, nbx = (u - lo for lo, u in zip(reversed(lower), reversed(upper)))
        x0, x1 = span(0, 0, nbx)
        y0, y1 = span(1, 0, nby)
        z0, z1 = span(2, 0, nbz)
        per_slab = max(1, self.chunk_size // (nby * nbx))
        slabs = [
            (start, min(start + per_slab, nbz), *span(2, start, min(start + per_slab, nbz)))
            for start in range(0, nbz, per_slab)
        ]
        return {
            "axes": (
                _shift_slots(axes[0], x0, linear),
                _shift_slots(axes[1], y0, linear),
                axes[2],
            ),
            "x": (x0, x1),
            "y": (y0, y1),
            "slabs": slabs,
            "outside": any(bool(xp.any(axis[-1])) for axis in axes),
            "order": _cheapest_order((x1 - x0, y1 - y0, z1 - z0), (nbx, nby, nbz)),
        }

    def __call__(self, values):
        """Resample a backend array without constructing or downloading an image."""
        xp = self.xp
        if (
            array_api_compat.array_namespace(values) != xp
            or array_api_compat.device(values) != self.device
        ):
            raise ValueError("Image and target indices must share namespace and device.")
        if values.ndim < 3 or values.shape[-3:] != self.source_shape:
            raise ValueError("Expected an image with the source grid shape.")
        if not _backend_interpolation_supported(
            xp, values.dtype, self.interpolator, self.extrapolate
        ):
            raise ValueError(
                "Unsupported image dtype or extrapolation; use resample_array for native fallback."
            )
        lead = values.shape[:-3]
        if self.same_grid:
            flat = xp.reshape(values, lead + (-1,))
            return xp.take(flat, self.indices, axis=flat.ndim - 1)
        if self.indices.shape[0] == 0:
            return xp.empty(lead + (0,), dtype=values.dtype, device=self.device)
        if self._matrix is not None and xp.isdtype(values.dtype, "real floating"):
            return self._resample_matrix(values)
        if self._box is not None:
            return self._resample_box(values)
        nx = self.target_dimensions[0]
        evaluate = (
            interpolate_image_linear
            if self.interpolator == sitk.sitkLinear
            else interpolate_image_nearest
        )
        # Concatenate chunks rather than writing into a preallocated result, which
        # immutable backends such as JAX do not support.
        chunks = []
        for start in range(0, self.indices.shape[0], self.chunk_size):
            stop = min(start + self.chunk_size, self.indices.shape[0])
            indices = self.indices[start:stop]
            if self._axes is not None:
                chunks.append(self._resample_aligned(values, indices))
                continue
            row = indices // nx
            fraction = xp.astype(indices % nx, xp.float64)[:, None] / float(nx)
            queries = xp.take(self.start, row, axis=0) + fraction * xp.take(
                self.vector, row, axis=0
            )
            chunks.append(evaluate(values, queries, extrapolate=self.extrapolate))
        return chunks[0] if len(chunks) == 1 else xp.concat(chunks, axis=len(lead))

    def _resample_aligned(self, values, indices):
        """Resample selected voxels with the per-axis weights of grids without rotation."""
        xp = self.xp
        if self.interpolator == sitk.sitkLinear:
            axes = self._linear_stencils(indices)
            return sample_linear(values, axes, extrapolate=self.extrapolate, dtype=xp.float64)
        nx, ny, _ = self.target_dimensions
        voxels = (indices % nx, (indices // nx) % ny, indices // (nx * ny))
        axes = [tuple(xp.take(a, v, axis=0) for a in axis) for axis, v in zip(self._axes, voxels)]
        outside = axes[0][1] | axes[1][1] | axes[2][1]
        return sample_nearest(
            values, tuple(axis[0] for axis in axes), outside, extrapolate=self.extrapolate
        )

    def _resample_box(self, values):
        """Resample a box of the target grid one axis at a time, slab by slab along z."""
        xp = self.xp
        box = self._box
        axes = (values.ndim - 1, values.ndim - 2, values.ndim - 3)
        (x0, x1), (y0, y1) = box["x"], box["y"]
        source = values[..., y0:y1, x0:x1]
        linear = self.interpolator == sitk.sitkLinear
        # A neighbor of zero weight must not spread NaN or infinity; guarding every blend
        # costs time, so only images with such values are guarded.
        guard = linear and not bool(xp.all(xp.isfinite(source)))
        slabs = []
        for start, stop, z0, z1 in box["slabs"]:
            raw = source[..., z0:z1, :, :]
            stencils = (
                box["axes"][0],
                box["axes"][1],
                _shift_slots(tuple(a[start:stop] for a in box["axes"][2]), z0, linear),
            )
            nearest = tuple(stencil[3 if linear else 0] for stencil in stencils)
            outside = _outside(xp, *(stencil[-1] for stencil in stencils))
            if not linear:
                result = _take_axes(xp, raw, nearest, axes)
                if box["outside"] and self.extrapolate != "nearest":
                    result = xp.where(outside, constant_like(xp, values, self.extrapolate), result)
                slabs.append(result)
                continue
            result = raw
            for axis in box["order"]:
                lower, upper, weight = stencils[axis][:3]
                weight = xp.reshape(xp.astype(weight, values.dtype), (-1,) + (1,) * axis)
                a = xp.take(result, lower, axis=axes[axis])
                b = xp.take(result, upper, axis=axes[axis])
                result = blend(xp, a, b, weight) if guard else a + (b - a) * weight
            if box["outside"]:
                boundary = boundary_value(
                    xp,
                    self.extrapolate,
                    values.dtype,
                    self.device,
                    lambda raw=raw, nearest=nearest: _take_axes(xp, raw, nearest, axes),
                )
                result = xp.where(outside, boundary, result)
            slabs.append(result)
        result = slabs[0] if len(slabs) == 1 else xp.concat(slabs, axis=axes[2])
        return xp.reshape(result, values.shape[:-3] + (self.indices.shape[0],))


def _has_sparse_matrices(xp) -> bool:
    return any(
        check(xp)
        for check in (
            array_api_compat.is_numpy_namespace,
            array_api_compat.is_cupy_namespace,
            array_api_compat.is_torch_namespace,
            array_api_compat.is_jax_namespace,
        )
    )


def _is_diagonal(matrix: np.ndarray) -> bool:
    return not np.any(matrix[~np.eye(matrix.shape[0], dtype=bool)])


def _cheapest_order(source, target):
    """Order of the axes (0 = x, 1 = y, 2 = z) whose one-axis-at-a-time passes write least."""

    def written(order):
        sizes, total = list(source), 0
        for axis in order:
            sizes[axis] = target[axis]
            total += int(np.prod(sizes))
        return total

    return min(itertools.permutations(range(3)), key=written)


def _shift_slots(stencil, offset, linear):
    """Shift the source indices of a stencil (see ``_prepare_box``) by -*offset*."""
    slots = (0, 1, 3) if linear else (0,)
    return tuple(a - offset if i in slots else a for i, a in enumerate(stencil))


def _take_axes(xp, values, indices, axes):
    """Select *indices* along each of *axes* in turn."""
    for index, axis in zip(indices, axes):
        values = xp.take(values, index, axis=axis)
    return values


def _outside(xp, o_x, o_y, o_z):
    """Combine per-axis outside masks into a ``(z, y, x)`` mask."""
    return xp.reshape(o_z, (-1, 1, 1)) | xp.reshape(o_y, (1, -1, 1)) | xp.reshape(o_x, (1, 1, -1))
