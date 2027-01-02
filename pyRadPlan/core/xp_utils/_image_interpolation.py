"""Array API image interpolation with nearest boundary extrapolation."""

import array_api_compat


def linear_axis_stencil(xp, q, size):
    """Return ``(lower, upper, weight, nearest, outside)`` of continuous indices *q* on one axis.

    Points within the half-voxel extent are clamped to the edge voxels; ``outside`` marks
    the others, which take the boundary value.
    """
    outside = (q < -0.5) | (q >= size - 0.5)
    q = xp.clip(q, 0.0, float(size - 1))
    lower = xp.astype(xp.floor(q), xp.int64)
    upper = xp.clip(lower + 1, 0, size - 1)
    weight = q - xp.astype(lower, q.dtype)
    nearest = xp.astype(xp.floor(q + 0.5), xp.int64)
    return lower, upper, weight, nearest, outside


def blend(xp, a, b, t):
    """Linearly blend *a* to *b* at *t*, ignoring *b* where ``t == 0``."""
    # Do not let an unused NaN neighbor invalidate an exact pixel sample.
    return xp.where(t == 0, a, a + (b - a) * t)


def boundary_value(xp, extrapolate, dtype, device, nearest):
    """Return the value outside the image: *nearest* voxel values, or the constant."""
    if extrapolate == "nearest":
        return xp.astype(nearest(), dtype)
    return xp.asarray(extrapolate, dtype=dtype, device=device)


def sample_linear(values, axes, *, extrapolate="nearest", dtype=None):
    """Sample ``(..., z, y, x)`` images at voxels given by the stencils of the x, y and z axes.

    *axes* holds one :func:`linear_axis_stencil` tuple per axis, x first, each of shape
    ``(N,)``. Leading dimensions of *values* are images sampled alike; the result has shape
    ``(..., N)``, accumulated in *dtype* (default: the weight dtype) and returned in the
    image dtype.
    """
    xp = array_api_compat.array_namespace(values)
    (lo_x, hi_x, w_x, n_x, o_x), (lo_y, hi_y, w_y, n_y, o_y), (lo_z, hi_z, w_z, n_z, o_z) = axes
    dtype = w_x.dtype if dtype is None else dtype
    nz, ny, nx = values.shape[-3:]
    flat = xp.reshape(values, values.shape[:-3] + (nz * ny * nx,))
    axis = flat.ndim - 1

    def gather(x, y, z):
        return xp.astype(xp.take(flat, (z * ny + y) * nx + x, axis=axis), dtype)

    planes = []
    for z in (lo_z, hi_z):
        rows = [blend(xp, gather(lo_x, y, z), gather(hi_x, y, z), w_x) for y in (lo_y, hi_y)]
        planes.append(blend(xp, rows[0], rows[1], w_y))
    linear = blend(xp, planes[0], planes[1], w_z)
    boundary = boundary_value(
        xp,
        extrapolate,
        dtype,
        array_api_compat.device(values),
        lambda: gather(n_x, n_y, n_z),
    )
    result = xp.where(o_x | o_y | o_z, boundary, linear)
    return xp.astype(result, values.dtype)


def sample_nearest(values, voxels, outside, *, extrapolate="nearest"):
    """Sample ``(..., z, y, x)`` images at the voxels ``(x, y, z)``; see :func:`sample_linear`."""
    xp = array_api_compat.array_namespace(values)
    nz, ny, nx = values.shape[-3:]
    x, y, z = voxels
    flat = xp.reshape(values, values.shape[:-3] + (nz * ny * nx,))
    result = xp.take(flat, (z * ny + y) * nx + x, axis=flat.ndim - 1)
    if extrapolate != "nearest":
        result = xp.where(outside, constant_like(xp, values, extrapolate), result)
    return result


def constant_like(xp, values, extrapolate):
    constant = int(extrapolate) if xp.isdtype(values.dtype, "integral") else extrapolate
    return xp.asarray(constant, dtype=values.dtype, device=array_api_compat.device(values))


def nearest_axis(xp, q, size):
    """Return ``(nearest, outside)`` of continuous indices *q* on one axis."""
    outside = (q < -0.5) | (q >= size - 0.5)
    return xp.astype(xp.floor(xp.clip(q, 0.0, float(size - 1)) + 0.5), xp.int64), outside


def interpolate_image_linear(values, coordinates, *, extrapolate="nearest"):
    """Sample a 3D (z, y, x) image at continuous (x, y, z) indices.

    Match image interpolation semantics: use nearest-pixel extrapolation outside
    the half-voxel image extent, and edge replication within it. Zero-weight
    neighbors do not contribute NaNs. Accumulate in the coordinate precision,
    then return the image dtype. Singleton axes are supported. Leading dimensions
    of *values* are images sampled alike: the result has shape ``(..., N)``.
    """
    xp = array_api_compat.array_namespace(values, coordinates)
    nz, ny, nx = values.shape[-3:]
    axes = [
        linear_axis_stencil(xp, coordinates[:, axis], size)
        for axis, size in enumerate((nx, ny, nz))
    ]
    return sample_linear(values, axes, extrapolate=extrapolate, dtype=coordinates.dtype)


def interpolate_image_nearest(values, coordinates, *, extrapolate="nearest"):
    """Sample nearest voxels without converting integer labels to floating point."""
    xp = array_api_compat.array_namespace(values, coordinates)
    nz, ny, nx = values.shape[-3:]
    axes = [nearest_axis(xp, coordinates[:, axis], size) for axis, size in enumerate((nx, ny, nz))]
    outside = axes[0][1] | axes[1][1] | axes[2][1]
    return sample_nearest(
        values, tuple(axis[0] for axis in axes), outside, extrapolate=extrapolate
    )
