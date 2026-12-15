"""
Collapsed cone convolution transport with Array API operations only.

Port of the plane-sweep formulation of matRad's ``matRad_collapsedConeTransportBatched``; it
runs unchanged on NumPy, CuPy, PyTorch and array-api-strict. JAX arrays are transported with
NumPy on the host.

References
----------
.. [1] Ahnesjo, Med. Phys. 16, 577 (1989)
"""

import array_api_compat
import numpy as np

from ....core.xp_utils import to_numpy
from ....core.xp_utils.typing import Array, ArrayNamespace

_TINY = 1e-30
# Taylor coefficients of 1 - (1 - exp(-x)) / x = sum_k (-1)^(k + 1) x^k / (k + 1)!, truncated
# after x^5 / 6!: relative truncation error 2 x^5 / 7!, i.e. 4e-9 at the single and 4e-14 at the
# double precision limit of the optical depth, where the direct formula has a cancellation
# error of the same order
_SERIES = np.array([1 / 2, -1 / 6, 1 / 24, -1 / 120, 1 / 720])
# Largest number of elements of the coefficient arrays of a chunk of planes: on the host the
# arrays should stay in the cache, on a device they amortize the kernel launches
_CHUNK_ELEMENTS_HOST = 1 << 16
_CHUNK_ELEMENTS_DEVICE = 1 << 22


def transport(
    terma: Array,
    rho: Array,
    voxel_size,
    dirs: np.ndarray,
    weights: np.ndarray,
    att: np.ndarray,
    origin=(0, 0, 0),
) -> Array:
    """
    Collapsed cone convolution transport of the TERMA.

    Port of matRad's ``matRad_collapsedConeTransportBatched``. Every direction traverses
    the volume plane by plane along its dominant axis on a sheared lattice, so that every
    voxel is visited exactly once per direction, and along each lattice line the recursion
    of [1]_ is applied to every exponential kernel component with the radiological step
    ``rho * step length``. The lattice is anchored to a global grid through ``origin``, so
    that sub-volumes of the same grid give consistent results.

    With the optical depth ``x = att * rho * step length`` of a step, a voxel receives the
    fraction ``g = (1 - exp(-x)) / x`` of the incoming flow and the fraction ``1 - g`` of its
    own source ``TERMA * weight``. Below ``x = 0.1`` (single) or ``0.01`` (double precision),
    ``1 - g`` is evaluated with its Taylor series to avoid cancellation, so that small voxels,
    low densities and weakly attenuated components keep their relative accuracy. Voxels
    without density (``rho <= 0`` or NaN) and components without attenuation have ``x = 0``,
    deposit nothing and pass the flow on unchanged.

    All directions (and kernel components) with the same dominant axis and sign are
    transported together in one plane sweep: their flow is kept aligned to the voxels of
    the current plane and shifted by one voxel whenever the lattice shift of a direction
    changes between two planes. Planes are processed with slicing and broadcasting only
    and voxels the flow has not reached yet are skipped. The coefficients of the recursion
    do not depend on the flow and are computed for chunks of planes at once, which saves most
    of the array operations of a sweep. The arrays may belong to any
    Array API namespace (NumPy, CuPy, PyTorch, array-api-strict); the dose is computed in
    the namespace and on the device of ``terma``, in its floating point precision
    (double for other dtypes). JAX arrays are the exception: they are immutable and every new
    slice shape is compiled, so they are transported with NumPy on the host and the dose is
    returned on their device.

    Parameters
    ----------
    terma : Array
        3D array of TERMA.
    rho : Array
        3D array of relative electron densities (same shape, namespace and device). Negative
        and NaN densities are treated as void.
    voxel_size : array_like
        Voxel size along the three array axes [mm].
    dirs : np.ndarray
        ``(3, n_dirs)`` unit transport directions in array axes.
    weights, att : np.ndarray
        ``(n_components, n_dirs)`` kernel weights and attenuation coefficients [1/mm water].
    origin : array_like
        Zero based index of the first voxel of the arrays in the global grid.

    Returns
    -------
    Array
        Deposited dose (same shape as ``terma``).

    References
    ----------
    .. [1] Ahnesjo, Med. Phys. 16, 577 (1989)
    """
    xp = array_api_compat.array_namespace(terma, rho)
    if terma.ndim != 3 or tuple(terma.shape) != tuple(rho.shape):
        raise ValueError("TERMA and density must be 3D arrays of the same shape.")
    if array_api_compat.is_jax_array(terma):
        dose = transport(
            to_numpy(terma), to_numpy(rho), voxel_size, dirs, weights, att, origin=origin
        )
        return xp.asarray(dose, device=array_api_compat.device(terma))
    dirs = np.asarray(dirs, dtype=np.float64).reshape(3, -1)
    weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    att = np.atleast_2d(np.asarray(att, dtype=np.float64))
    if weights.shape != att.shape or weights.shape[1] != dirs.shape[1]:
        raise ValueError(
            "Kernel weights and attenuation coefficients must be n_components x n_dirs arrays."
        )
    voxel_size = np.asarray(voxel_size, dtype=np.float64).ravel()
    origin = np.asarray(origin, dtype=np.int64).ravel()

    device = array_api_compat.device(terma)
    dtype = terma.dtype if terma.dtype in (xp.float32, xp.float64) else xp.float64
    terma = xp.astype(terma, dtype, copy=False)
    rho = xp.astype(rho, dtype, copy=False)
    rho = xp.where(rho > 0, rho, 0.0)
    shape = tuple(int(n) for n in terma.shape)
    dose = xp.zeros(shape, dtype=dtype, device=device)
    if not bool(xp.any(terma != 0)):
        return dose

    # Dominant axis of every direction (the first one on a tie) and the sign along it
    num_dirs = dirs.shape[1]
    dominant = np.argmax(np.abs(dirs) / voxel_size[:, None], axis=0)
    forward = dirs[dominant, np.arange(num_dirs)] > 0

    for k in range(3):
        if not np.any(dominant == k):
            continue
        # Transverse axes first and the dominant axis last, so that planes are slices
        perm = ((k + 1) % 3, (k + 2) % 3, k)
        terma_perm = xp.permute_dims(terma, perm)
        rho_perm = xp.permute_dims(rho, perm)
        # Rows and columns of each plane with TERMA, on the host so that the plane loop needs
        # no device queries
        nonzero = terma_perm != 0
        occupancy = {
            "rows": to_numpy(xp.any(nonzero, axis=1)),
            "cols": to_numpy(xp.any(nonzero, axis=0)),
        }
        dose_perm = xp.zeros(tuple(shape[a] for a in perm), dtype=dtype, device=device)
        for direction_forward in (True, False):
            sel = (dominant == k) & (forward == direction_forward)
            if np.any(sel):
                dose_perm = _transport_group(
                    dose_perm,
                    terma_perm,
                    rho_perm,
                    occupancy,
                    voxel_size[list(perm)],
                    origin[list(perm)],
                    dirs[list(perm)][:, sel],
                    weights[:, sel],
                    att[:, sel],
                    direction_forward,
                )
        dose = dose + xp.permute_dims(dose_perm, tuple(int(a) for a in np.argsort(perm)))
    return dose


def _column_blocks(signs: np.ndarray, start: int = 0) -> list[tuple[int, int, int]]:
    """Contiguous ``(start, stop, sign)`` ranges of a sorted sign vector, without sign 0."""
    blocks = []
    for sign in (-1, 1):
        cols = np.flatnonzero(signs == sign)
        if cols.size:
            blocks.append((start + int(cols[0]), start + int(cols[-1]) + 1, sign))
    return blocks


def _transport_group(
    dose: Array,
    terma: Array,
    rho: Array,
    occupancy: dict[str, np.ndarray],
    s: np.ndarray,
    origin: np.ndarray,
    dirs: np.ndarray,
    weights: np.ndarray,
    att: np.ndarray,
    forward: bool,
) -> Array:
    """
    Transport all directions of a group with the same dominant axis and sign.

    The arrays are permuted so that the dominant axis is the last one; ``dirs``, ``s`` and
    ``origin`` are permuted accordingly (transverse axis 1, transverse axis 2, dominant
    axis).

    Parameters
    ----------
    dose : Array
        Permuted dose array, the deposited dose is added to it.
    terma, rho : Array
        Permuted arrays of TERMA and relative electron density (not negative or NaN).
    occupancy : dict
        Host arrays ``rows`` ``(n1, nk)`` and ``cols`` ``(n2, nk)`` of the rows and
        columns with TERMA per plane.
    s : np.ndarray
        Voxel size along the permuted axes [mm].
    origin : np.ndarray
        Zero based index of the first voxel in the global grid along the permuted axes.
    dirs : np.ndarray
        ``(3, n_dirs)`` directions of the group along the permuted axes.
    weights, att : np.ndarray
        ``(n_components, n_dirs)`` kernel weights and attenuation coefficients.
    forward : bool
        Whether the directions point along the increasing dominant axis.

    Returns
    -------
    Array
        The dose array with the deposited dose added.
    """
    xp = array_api_compat.array_namespace(dose)
    device = array_api_compat.device(dose)
    dtype = dose.dtype
    n1, n2, nk = (int(n) for n in terma.shape)

    # Lattice shifts per plane and direction, rounded on the global grid. Only their change
    # between planes is used, so the offset by the origin of the transverse axes drops out
    step = s[2] / np.abs(dirs[2])
    sigma1 = dirs[0] * s[2] / (dirs[2] * s[0])
    sigma2 = dirs[1] * s[2] / (dirs[2] * s[1])
    global_plane = (np.arange(nk) + origin[2]).astype(np.float64)[:, None]
    sh1 = np.floor(global_plane * sigma1 + 0.5).astype(np.int64)
    sh2 = np.floor(global_plane * sigma2 + 0.5).astype(np.int64)

    # One column per direction and component with non-zero weight. The columns are sorted
    # by the signs of their shifts (against the shear for a backward sweep), so that the
    # columns shifting the same way along a transverse axis are slices
    comp, col_dir = np.nonzero(weights != 0)
    if col_dir.size == 0:
        return dose
    sweep = 1 if forward else -1
    sign1 = sweep * np.sign(sigma1[col_dir]).astype(np.int64)
    sign2 = sweep * np.sign(sigma2[col_dir]).astype(np.int64)
    order = np.lexsort((sign2, sign1))
    comp, col_dir, sign1, sign2 = comp[order], col_dir[order], sign1[order], sign2[order]
    blocks1 = _column_blocks(sign1)
    blocks2 = []
    for value in (-1, 0, 1):
        cols = np.flatnonzero(sign1 == value)
        if cols.size:
            blocks2 += _column_blocks(sign2[cols], int(cols[0]))
    neg_att_step = -att[comp, col_dir] * step[col_dir]
    weights_dev = xp.asarray(weights[comp, col_dir], dtype=dtype, device=device)
    neg_att_step_dev = xp.asarray(neg_att_step, dtype=dtype, device=device)
    # Coefficients of the series in the density: x^k = rho^k (att * step)^k
    series = _SERIES[:, None] * (-neg_att_step) ** np.arange(1, _SERIES.size + 1)[:, None]
    series_dev = xp.asarray(series, dtype=dtype, device=device)
    series_limit = 0.1 if dtype == xp.float32 else 0.01

    # Shift of every column between consecutive planes of the sweep (-1, 0 or 1)
    planes = np.arange(nk) if forward else np.arange(nk - 1, -1, -1)
    d1 = np.zeros((nk, col_dir.size), dtype=np.int64)
    d2 = np.zeros_like(d1)
    d1[1:] = np.diff(sh1[planes][:, col_dir], axis=0)
    d2[1:] = np.diff(sh2[planes][:, col_dir], axis=0)
    if np.any(np.abs(d1) > 1) or np.any(np.abs(d2) > 1):
        raise ValueError("Lattice shifts of more than one voxel per plane.")
    moves1 = xp.asarray(d1 != 0, device=device)
    moves2 = xp.asarray(d2 != 0, device=device)

    # The flow carries a border of one voxel that stays zero, so that shifts move zeros in
    # at the edges of the volume
    flow = xp.zeros((n1 + 2, n2 + 2, col_dir.size), dtype=dtype, device=device)

    steps = _plan_sweep(planes, d1, d2, occupancy, n1, n2)
    budget = _CHUNK_ELEMENTS_HOST if "cpu" in str(device).lower() else _CHUNK_ELEMENTS_DEVICE
    for chunk, (c_lo1, c_hi1, c_lo2, c_hi2) in _chunk_steps(steps, col_dir.size, budget):
        # The coefficients of the recursion do not depend on the flow: they are computed for
        # a chunk of consecutive planes at once, which saves most of the array operations
        first = min(entry[1] for entry in chunk)
        last = max(entry[1] for entry in chunk)
        c1 = slice(c_lo1, c_hi1 + 1)
        c2 = slice(c_lo2, c_hi2 + 1)
        g, neg_e, source, source_dose = _chunk_coefficients(
            xp,
            terma[c1, c2, first : last + 1],
            rho[c1, c2, first : last + 1],
            neg_att_step_dev,
            series_dev,
            weights_dev,
            series_limit,
        )
        dose[c1, c2, first : last + 1] = dose[c1, c2, first : last + 1] + source_dose

        for q, plane, moved, (lo1, hi1, lo2, hi2) in chunk:
            if moved is not None:
                # Move the flow to the voxels the lattice lines hit in this plane. The
                # destination covers the box plus one voxel, its source is zero outside the box
                r, c = moved
                for a, b, sign in blocks1:
                    src = (slice(r.start - sign, r.stop - sign), c, slice(a, b))
                    flow = _shift_columns(
                        xp, flow, (r, c, slice(a, b)), src, d1[q, a:b], moves1[q, a:b]
                    )
                for a, b, sign in blocks2:
                    src = (r, slice(c.start - sign, c.stop - sign), slice(a, b))
                    flow = _shift_columns(
                        xp, flow, (r, c, slice(a, b)), src, d2[q, a:b], moves2[q, a:b]
                    )

            # The flow is deposited with the fraction g and attenuated, the source of the
            # voxel itself was deposited with the chunk
            box = (slice(lo1 + 1, hi1 + 2), slice(lo2 + 1, hi2 + 2), slice(None))
            local = (
                slice(lo1 - c_lo1, hi1 - c_lo1 + 1),
                slice(lo2 - c_lo2, hi2 - c_lo2 + 1),
                plane - first,
                slice(None),
            )
            flow_box = flow[box]
            i1 = slice(lo1, hi1 + 1)
            i2 = slice(lo2, hi2 + 1)
            dose[i1, i2, plane] = dose[i1, i2, plane] + xp.sum(flow_box * g[local], axis=-1)
            flow[box] = flow_box + (flow_box - source[local]) * neg_e[local]
    return dose


def _plan_sweep(
    planes: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    occupancy: dict[str, np.ndarray],
    n1: int,
    n2: int,
) -> list[tuple]:
    """
    Plan a plane sweep on the host, so that the sweep needs no device queries.

    Tracks the bounding box ``(lo1, hi1, lo2, hi2)`` of the non-zero flow, in voxel indices
    and empty at the start, which is moved by the lattice shifts and extended by the TERMA
    of every plane.

    Returns
    -------
    list of tuple
        ``(q, plane, moved, box)`` of the planes with flow or TERMA: the position ``q`` of the
        plane in the sweep, the ``(rows, cols)`` slices of the flow array to shift when the
        sweep moves on to it (None if there is no flow yet) and the box of the plane.
    """
    steps = []
    lo1, hi1, lo2, hi2 = n1, -1, n2, -1
    for q, plane in enumerate(planes.tolist()):
        moved = None
        if q > 0 and hi1 >= lo1 and hi2 >= lo2:
            moved = (
                slice(max(lo1 - 1, 0) + 1, min(hi1 + 1, n1 - 1) + 2),
                slice(max(lo2 - 1, 0) + 1, min(hi2 + 1, n2 - 1) + 2),
            )
            lo1 = max(lo1 + int(d1[q].min()), 0)
            hi1 = min(hi1 + int(d1[q].max()), n1 - 1)
            lo2 = max(lo2 + int(d2[q].min()), 0)
            hi2 = min(hi2 + int(d2[q].max()), n2 - 1)

        rows = np.flatnonzero(occupancy["rows"][:, plane])
        if rows.size:
            cols = np.flatnonzero(occupancy["cols"][:, plane])
            lo1, hi1 = min(lo1, int(rows[0])), max(hi1, int(rows[-1]))
            lo2, hi2 = min(lo2, int(cols[0])), max(hi2, int(cols[-1]))
        if hi1 >= lo1 and hi2 >= lo2:
            steps.append((q, plane, moved, (lo1, hi1, lo2, hi2)))
    return steps


def _chunk_steps(
    steps: list[tuple], num_columns: int, budget: int
) -> list[tuple[list[tuple], tuple]]:
    """
    Split the steps of a sweep into chunks of consecutive planes.

    A chunk ends when the coefficients of its planes on the union of their boxes would exceed
    ``budget`` elements (a chunk has at least one plane).

    Returns
    -------
    list of tuple
        ``(steps, box)`` of every chunk with the union box of its planes.
    """
    chunks = []
    start = 0
    while start < len(steps):
        stop = start + 1
        union = steps[start][3]
        while stop < len(steps) and steps[stop][0] == steps[stop - 1][0] + 1:
            box = steps[stop][3]
            grown = (min(union[0], box[0]), max(union[1], box[1]))
            grown += (min(union[2], box[2]), max(union[3], box[3]))
            size = (grown[1] - grown[0] + 1) * (grown[3] - grown[2] + 1)
            if size * (stop - start + 1) * num_columns > budget:
                break
            union = grown
            stop += 1
        chunks.append((steps[start:stop], union))
        start = stop
    return chunks


def _chunk_coefficients(
    xp: ArrayNamespace,
    terma: Array,
    rho: Array,
    neg_att_step: Array,
    series: Array,
    weights: Array,
    series_limit: float,
) -> tuple[Array, Array, Array, Array]:
    """
    Coefficients of Ahnesjo's recursion for a chunk of planes and all columns.

    With the optical depth ``x`` and ``g = (1 - exp(-x)) / x`` of a voxel, the flow is
    deposited with the fraction ``g``, a voxel deposits ``source * (1 - g)`` of its own
    source ``TERMA * weight`` and the new flow is ``flow * exp(-x) + source * (1 - exp(-x))``.
    Below the optical depth ``series_limit``, ``1 - g`` is evaluated with its Taylor series
    to avoid cancellation, as a matrix product of the powers of the density with the
    coefficients ``series`` of the columns.

    Parameters
    ----------
    terma, rho : Array
        ``(n1, n2, n_planes)`` TERMA and (non-negative) density of the chunk.
    neg_att_step, weights : Array
        ``(n_columns,)`` negative optical depth per unit density and kernel weight.
    series : Array
        ``(n_terms, n_columns)`` coefficients of the powers of the density in the series.
    series_limit : float
        Optical depth below which the series is used.

    Returns
    -------
    g, neg_e, source : Array
        ``(n1, n2, n_planes, n_columns)`` fraction ``g`` of the flow that is deposited,
        ``-(1 - exp(-x))`` and the source. The new flow is ``flow + (flow - source) * neg_e``.
    source_dose : Array
        ``(n1, n2, n_planes)`` dose deposited by the sources, summed over the columns.
    """
    neg_x = xp.expand_dims(rho, axis=-1) * neg_att_step
    neg_e = xp.expm1(neg_x)
    # The shift moves 0 / 0 for voxels without attenuation to g = 1, any other value is unchanged
    g = (neg_e - _TINY) / (neg_x - _TINY)
    rho_flat = xp.reshape(rho, (-1,))
    powers = [rho_flat]
    for _ in range(series.shape[0] - 1):
        powers.append(powers[-1] * rho_flat)
    one_minus_g_series = xp.reshape(
        xp.matmul(xp.stack(powers, axis=-1), series), (*rho.shape, series.shape[1])
    )
    one_minus_g = xp.where(neg_x > -series_limit, one_minus_g_series, 1 - g)
    source = xp.expand_dims(terma, axis=-1) * weights
    return g, neg_e, source, xp.sum(source * one_minus_g, axis=-1)


def _shift_columns(
    xp: ArrayNamespace,
    flow: Array,
    dst: tuple[slice, ...],
    src: tuple[slice, ...],
    shifts: np.ndarray,
    moves: Array,
) -> Array:
    """Shift the columns of ``flow[dst]`` with a non-zero host shift from ``flow[src]``."""
    moving = shifts != 0
    if not np.any(moving):
        return flow
    if np.all(moving):
        # A copy, since source and destination overlap
        flow[dst] = xp.asarray(flow[src], copy=True)
    else:
        flow[dst] = xp.where(moves, flow[src], flow[dst])
    return flow
