"""Lateral tail sampling of pencil beam engines."""

from collections.abc import Callable, Hashable, Iterable

import numpy as np

from ...core.xp_utils.typing import Array
from .kernels._tail_sampling_kernel import (
    GOLDEN_RATIO_FRACTION,
    select_tail_samples,
    thin_tail_candidates,
)


class LateralTailSampler:
    """
    Sample the lateral tail of pencil beams instead of cutting it off.

    One sampler serves one dose calculation. It holds the random numbers of the dose
    grid and works in two steps: :meth:`thin_ray` drops, once per ray, the voxels none of
    its bixels can accept, and :meth:`select` picks the voxels of one bixel among the
    remaining ones and returns the weights that keep its dose unbiased.

    The sampler only needs radial distances, radiological depths and per-depth sampling
    tables (core radius, fall-off, tail factor), not the lateral model they derive from.

    Parameters
    ----------
    num_voxels : int
        Number of voxels of the dose grid.
    min_probability : float
        Smallest acceptance probability; sampling ends where it is reached.
    seed : int
        Seed of the per-voxel random numbers.
    range_shifts : iterable of (float, float)
        Absolute and relative range shifts ``(abs, rel)`` of the scenarios. The rays are
        thinned once for all of them; the nominal range is always included.
    xp : array namespace
        Namespace the ray quantities live in.
    device : optional
        Device the ray quantities live on.
    """

    # Per-voxel quantities of a ray that are compacted when the ray is thinned
    RAY_FIELDS = ("ix", "radial_dist_sq", "lat_dists", "iso_lat_dists", "geo_depths", "rad_depths")

    def __init__(
        self,
        num_voxels: int,
        *,
        min_probability: float,
        seed: int = 0,
        range_shifts: Iterable[tuple[float, float]] = (),
        xp,
        device=None,
    ):
        self.min_probability = float(min_probability)
        self._xp = xp
        self._device = device
        # The Array API has no random number generation: drawn once on the host
        rng = np.random.default_rng(seed)
        self._offsets = xp.asarray(rng.random(num_voxels, dtype=np.float32), device=device)
        shifts = {(0.0, 0.0)} | {(float(shift), float(rel)) for shift, rel in range_shifts}
        shifts = np.asarray(sorted(shifts), dtype=np.float64)
        self._depth_scale = xp.asarray(1.0 + shifts[:, 1], dtype=xp.float64, device=device)
        self._depth_shift = xp.asarray(shifts[:, 0], dtype=xp.float64, device=device)
        self._num_rays = 0
        self._envelopes: dict[frozenset, tuple[Array, Array, Array]] = {}

    def clear_tables(self) -> None:
        """Forget the cached envelopes, e.g. when the sampling tables are recomputed."""
        self._envelopes.clear()

    def thin_ray(
        self,
        ray: dict,
        table_keys: Iterable[Hashable],
        tables_of: Callable[[Hashable], tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """
        Draw the sampling numbers of a ray and drop voxels no bixel on it can accept.

        The bixels of a ray share one random number per voxel. A voxel can only be
        accepted by a bixel if this number is below the envelope of the acceptance
        probabilities of all bixels on the ray (largest core radius and slowest
        fall-off per depth). Voxels above the envelope are removed once, so the bixels
        only handle a set of about the size of a hard cut-off cone.

        Parameters
        ----------
        ray : dict
            Ray with one array per CT phase under :attr:`RAY_FIELDS` and the offset of
            the radiological depth per phase under ``"rad_depth_offset"``. Thinned in
            place; gains ``"tail_v"`` (sampling numbers) and ``"tail_envelope"``.
        table_keys : iterable of hashable
            One key per distinct set of sampling tables among the bixels of the ray.
        tables_of : callable
            Returns the depth nodes (without the offset of the ray), the core radius and
            the fall-off of a key as NumPy arrays. Only called for unknown sets of keys.
        """
        xp = self._xp
        envelope_tables = self._envelope_tables(frozenset(table_keys), tables_of)

        # Per-voxel offsets rotated by the golden ratio from ray to ray: the acceptances
        # of a voxel spread evenly over the rays reaching it, which lowers the noise
        # compared to independent draws.
        self._num_rays += 1
        rotation = (self._num_rays * GOLDEN_RATIO_FRACTION) % 1.0
        ray["tail_v"] = []
        ray["tail_envelope"] = []
        for phase in range(len(ray["ix"])):
            keep, numbers, envelope = thin_tail_candidates(
                self._offsets,
                ray["ix"][phase],
                ray["rad_depths"][phase],
                ray["radial_dist_sq"][phase],
                *envelope_tables,
                self._depth_scale,
                self._depth_shift,
                float(ray["rad_depth_offset"][phase]),
                rotation,
                self.min_probability,
            )
            ray["tail_v"].append(numbers)
            ray["tail_envelope"].append(envelope)
            for key in self.RAY_FIELDS:
                if key in ray:
                    ray[key][phase] = xp.take(ray[key][phase], keep, axis=0)

    def select(  # noqa: PLR0913, PLR0917 - one bixel of one ray
        self,
        ray: dict,
        tables: dict,
        query_shift: float,
        bixel_index: int,
        depth_min: float,
        depth_max: float,
    ) -> tuple[Array, Array]:
        """
        Select the voxels of a thinned ray that one bixel computes.

        The decision only needs the radial distance and the depth, so rejected voxels
        never reach the kernel evaluation. The bixels decide with numbers rotated from
        bixel to bixel, which decorrelates the energies of a ray.

        Parameters
        ----------
        ray : dict
            Ray of one scenario after :meth:`thin_ray` (arrays, not lists per phase).
        tables : dict
            Sampling tables of the bixel: depth nodes ``"grid"``, squared core radius
            ``"core_sq"``, fall-off ``"slope"`` and tail factor ``"fac"``.
        query_shift : float
            Added to the radiological depths to obtain the table coordinate.
        bixel_index : int
            Running index of the bixel; rotates the sampling numbers.
        depth_min, depth_max : float
            Limits of the radiological depth the bixel covers.

        Returns
        -------
        tuple[Array, Array]
            Ascending indices of the selected voxels of the ray and the weights their
            influence has to be multiplied with (1 inside the core).
        """
        return select_tail_samples(
            ray["rad_depths"],
            ray["radial_dist_sq"],
            ray["tail_v"],
            ray["tail_envelope"],
            tables["grid"],
            tables["core_sq"],
            tables["slope"],
            tables["fac"],
            query_shift,
            (bixel_index * GOLDEN_RATIO_FRACTION) % 1.0,
            self.min_probability,
            depth_min,
            depth_max,
        )

    def _envelope_tables(self, keys: frozenset, tables_of: Callable) -> tuple[Array, Array, Array]:
        envelope = self._envelopes.get(keys)
        if envelope is not None:
            return envelope
        axes = [tables_of(key) for key in keys]
        # On the union of all nodes the interpolated maximum (minimum) of the piecewise
        # linear tables bounds every single table from above (below)
        grid = np.unique(np.concatenate([depths for depths, _, _ in axes]))
        core_sq = np.zeros_like(grid)
        slope = np.full_like(grid, 1e30)
        for depths, core, table_slope in axes:
            core_sq = np.maximum(core_sq, np.interp(grid, depths, core**2, left=0.0, right=0.0))
            slope = np.minimum(slope, np.interp(grid, depths, table_slope, left=1e30, right=1e30))
        xp = self._xp
        envelope = tuple(
            xp.asarray(table, dtype=xp.float64, device=self._device)
            for table in (grid, core_sq, slope)
        )
        self._envelopes[keys] = envelope
        return envelope
