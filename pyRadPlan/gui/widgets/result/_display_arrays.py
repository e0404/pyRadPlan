"""Viewer arrays of the quantities of results, converted when they are read.

A result stores its quantities on the dose grid by default, while the viewer shows them in the
voxel index space of the CT, with the axes ordered ``(z, x, y)``. Converting every component
(each beam and each scenario of each quantity) up front would take memory and time for cubes
that are never looked at, so :class:`DisplayArrays` converts a component when it is first read
and :class:`DisplayCache` keeps the converted arrays by the identity of their image.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple, Optional

import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import same_grid
from pyRadPlan.core.resample import resample_image

#: Memory the converted arrays of a viewer may occupy; the least recently read ones are dropped
#: beyond it (the one read last is always kept) and converted again when read again.
DISPLAY_CACHE_BYTES = 1 << 30


def on_grid(image: sitk.Image, reference: sitk.Image, nearest: bool = False) -> sitk.Image:
    """Return *image* on the grid of *reference*, resampling it if the grids differ.

    Values are interpolated linearly (``nearest=False``) or taken from the nearest voxel of
    *image*, so that each of its voxels shows as a block; zero outside *image*.
    """
    if image is reference or same_grid(image, reference):
        return image
    return resample_image(
        image,
        interpolator=sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
        target_image=reference,
        extrapolate=0,
    )


class Placement(NamedTuple):
    """Where an array on its own grid lies in the viewer's voxel space of the CT.

    Per viewer axis ``(z, x, y)``: voxel ``i`` of the array covers ``offset + scale * i`` to
    ``offset + scale * (i + 1)``, where voxel ``j`` of the CT covers ``j`` to ``j + 1``.
    """

    scale: tuple[float, float, float]
    offset: tuple[float, float, float]
    shape: tuple[int, int, int]

    def index(self, axis: int, ct_index: int) -> Optional[int]:
        """Return the voxel holding the center of a CT voxel along *axis*, ``None`` outside."""
        # A center on the border of two voxels belongs to the upper one, despite rounding.
        index = int(np.floor((ct_index + 0.5 - self.offset[axis]) / self.scale[axis] + 1e-6))
        return index if 0 <= index < self.shape[axis] else None


def placement(image: sitk.Image, reference: sitk.Image) -> Optional[Placement]:
    """Return where the voxels of *image* lie on *reference*, ``None`` if its axes differ."""
    direction = np.reshape(reference.GetDirection(), (3, 3))
    if not np.allclose(np.reshape(image.GetDirection(), (3, 3)), direction, rtol=0.0, atol=1e-4):
        return None
    spacing = np.asarray(reference.GetSpacing())
    scale = np.asarray(image.GetSpacing()) / spacing
    shift = direction.T @ (np.asarray(image.GetOrigin()) - np.asarray(reference.GetOrigin()))
    # The origins are voxel centers, which lie half a voxel inside.
    offset = shift / spacing + 0.5 - 0.5 * scale
    order = [2, 0, 1]
    return Placement(
        tuple(scale[order].tolist()),
        tuple(offset[order].tolist()),
        tuple(int(image.GetSize()[axis]) for axis in order),
    )


def viewer_array(
    image: sitk.Image, reference: Optional[sitk.Image] = None, nearest: bool = False
) -> np.ndarray:
    """Return the array of *image* in the viewer's ``(z, x, y)`` order on the grid of *reference*.

    With *nearest* it stays on its own grid if that can be placed on the one of *reference*
    (see :func:`placement`); only an image with other axes is resampled then.
    """
    if reference is not None and not (nearest and placement(image, reference) is not None):
        image = on_grid(image, reference, nearest)
    return np.transpose(sitk.GetArrayFromImage(image), (0, 2, 1))


class DisplayCache:
    """Converted viewer arrays by the identity of their image, bounded in memory.

    An entry is valid for one image, one reference grid and one way of interpolating; images
    already on the reference grid are converted once whatever way is asked for. The cache keeps
    the images it converted, so that the identity of an image cannot be taken by another one.
    """

    def __init__(self, limit_bytes: Optional[int] = None) -> None:
        self.limit_bytes = DISPLAY_CACHE_BYTES if limit_bytes is None else int(limit_bytes)
        self._entries: OrderedDict[tuple, tuple[sitk.Image, sitk.Image, np.ndarray]] = (
            OrderedDict()
        )
        self._lock = threading.RLock()
        #: How many images were converted so far.
        self.conversions = 0

    @staticmethod
    def _key(image: sitk.Image, reference: sitk.Image, nearest: bool) -> tuple:
        return (id(image), id(reference), bool(nearest) and not same_grid(image, reference))

    def array(self, image: sitk.Image, reference: sitk.Image, nearest: bool = False) -> np.ndarray:
        """Return the :func:`viewer_array` of *image*, converted if not cached."""
        key = self._key(image, reference, nearest)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and hit[0] is image and hit[1] is reference:
                self._entries.move_to_end(key)
                return hit[2]
        array = viewer_array(image, reference, nearest)
        with self._lock:
            self.conversions += 1
            self._entries[key] = (image, reference, array)
            self._entries.move_to_end(key)
            total = sum(entry[2].nbytes for entry in self._entries.values())
            while len(self._entries) > 1 and total > self.limit_bytes:
                _, (_, _, dropped) = self._entries.popitem(last=False)
                total -= dropped.nbytes
        return array

    def is_loaded(self, image: sitk.Image, reference: sitk.Image, nearest: bool = False) -> bool:
        """Whether the array of *image* is cached."""
        with self._lock:
            hit = self._entries.get(self._key(image, reference, nearest))
            return hit is not None and hit[0] is image and hit[1] is reference

    def retain(self, images: Iterable[sitk.Image], reference: Optional[sitk.Image]) -> None:
        """Drop the arrays of other images than *images* or of another reference grid."""
        keep = {id(image) for image in images}
        with self._lock:
            for key, (image, ref, _) in list(self._entries.items()):
                if id(image) not in keep or ref is not reference:
                    del self._entries[key]

    def clear(self) -> None:
        """Drop all arrays."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class DisplayArrays(Mapping):
    """The components of results by key as viewer arrays, converted when first read.

    Maps the keys of result components (``"physical_dose"``, ``"physical_dose_beam 0"``,
    ``"saved/physical_dose_scenario 3"``, see :func:`pyRadPlan.app._results.result_components`)
    to arrays on the grid of *reference* in the viewer's ``(z, x, y)`` order; with *nearest* to
    arrays on their own grid, which :meth:`placement` locates on the reference. Only reading an
    item converts it (through the shared :class:`DisplayCache`); looking at the keys does not.

    Parameters
    ----------
    images
        The stored image of each component.
    reference
        The image (the CT) whose grid the arrays are given on.
    cache
        Where converted arrays are kept.
    nearest
        Show an image on another grid than *reference* as blocks of its own voxels instead of
        interpolating it linearly.
    """

    #: Reading an item may convert it, see :meth:`is_loaded`.
    lazy = True

    def __init__(
        self,
        images: Mapping[str, sitk.Image],
        reference: sitk.Image,
        cache: Optional[DisplayCache] = None,
        nearest: bool = False,
    ) -> None:
        self._images = dict(images)
        self._reference = reference
        self._cache = DisplayCache() if cache is None else cache
        self._nearest = bool(nearest)

    def __getitem__(self, key: str) -> np.ndarray:
        return self._cache.array(self._images[key], self._reference, self._nearest)

    def __iter__(self) -> Iterator[str]:
        return iter(self._images)

    def __len__(self) -> int:
        return len(self._images)

    def __contains__(self, key: object) -> bool:
        return key in self._images

    @property
    def nearest(self) -> bool:
        """Whether images on another grid show as blocks of their voxels."""
        return self._nearest

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape ``(z, x, y)`` of the reference, and of every array on its grid."""
        x, y, z = self._reference.GetSize()[:3]
        return int(z), int(x), int(y)

    def image(self, key: str) -> sitk.Image:
        """Return the stored image of a component."""
        return self._images[key]

    def images(self) -> list[sitk.Image]:
        """Return the stored images of all components."""
        return list(self._images.values())

    def with_mode(self, nearest: bool) -> DisplayArrays:
        """Return the same components shown with the other way of interpolating."""
        return DisplayArrays(self._images, self._reference, self._cache, nearest)

    def on_reference_grid(self, key: str) -> bool:
        """Whether the component is stored on the grid of the reference (the CT)."""
        image = self._images[key]
        return image is self._reference or same_grid(image, self._reference)

    def placement(self, key: str) -> Optional[Placement]:
        """Where the array of a component lies on the reference, ``None`` if it is on its grid."""
        if not self._nearest or self.on_reference_grid(key):
            return None
        return placement(self._images[key], self._reference)

    def is_loaded(self, key: str) -> bool:
        """Whether the array of a component has been converted and is still cached."""
        return self._cache.is_loaded(self._images[key], self._reference, self._nearest)

    def value_at(self, key: str, index: tuple[int, int, int]) -> float:
        """Return the value of a component at the viewer index ``(iz, ix, iy)``.

        Read from the array if it is loaded, else from the stored image at the position of the
        voxel, with the interpolation the array would have, without converting the component.
        """
        iz, ix, iy = index
        image = self._images[key]
        placed = self.placement(key)
        if placed is not None:
            own = [placed.index(axis, i) for axis, i in enumerate(index)]
            if None in own:
                return 0.0
            return float(sitk.GetArrayViewFromImage(image)[own[0], own[2], own[1]])
        if self.is_loaded(key):
            return float(self[key][iz, ix, iy])
        if self.on_reference_grid(key):
            return float(sitk.GetArrayViewFromImage(image)[iz, iy, ix])
        point = self._reference.TransformIndexToPhysicalPoint((int(ix), int(iy), int(iz)))
        interpolator = sitk.sitkNearestNeighbor if self._nearest else sitk.sitkLinear
        try:
            return float(image.EvaluateAtPhysicalPoint(point, interpolator))
        except RuntimeError:
            return 0.0  # outside the image, where the arrays are zero
