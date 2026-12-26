"""Geometry of Voxelplan images, plan cubes and label grids.

Voxelplan "image coordinates" are in mm with pixel ``(i, j)`` centred at
``((i + 0.5) * pixel_size, (j + 0.5) * pixel_size)`` and slice ``k`` at ``z_table[k]``. World
(LPS) coordinates follow as ``world = image + offset``. All images built here have an
identity direction.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import SimpleITK as sitk

logger = logging.getLogger(__name__)

_Z_TOLERANCE = 1e-3
_MAX_DOWNSAMPLE = 16


def image_offset(hed: dict, xml: Optional[dict] = None) -> np.ndarray:
    """Offset ``world - image`` of a series.

    With a ``.hed.xml`` it places the centre of pixel (0, 0) of slice 1 at the XML position;
    without, the offset is zero.

    Raises
    ------
    NotImplementedError
        If the XML orientation is not the identity.
    """
    if xml is None or not len(xml.get("positions", [])):
        return np.zeros(3)
    for key, axis in (("orientation_x", (1.0, 0.0, 0.0)), ("orientation_y", (0.0, 1.0, 0.0))):
        orientation = xml.get(key)
        if orientation is not None and not np.allclose(orientation, axis, atol=1e-6):
            raise NotImplementedError(
                f"Image series with a rotated orientation ({key} = {orientation}) are not "
                "supported."
            )
    ps = float(hed["pixel_size"])
    z0 = float(hed["z_table"][0, 1])
    px, py, pz = xml["positions"][0]
    return np.array([px - 0.5 * ps, py - 0.5 * ps, pz - z0])


def patient_position(hed: dict, xml: Optional[dict] = None) -> str:
    """Patient position of a series (XML, else ``creation_info``, else ``"HFS"`` with a warning)."""
    if xml is not None and xml.get("patient_position"):
        return str(xml["patient_position"]).strip().upper()
    marker = "InitPatientPosition:"
    info = str(hed.get("creation_info", ""))
    if marker in info:
        return info.split(marker, 1)[1].split(";", 1)[0].strip().upper()
    warnings.warn("No patient position found in the image series; assuming HFS.", stacklevel=2)
    return "HFS"


def slice_spacing(z_positions: np.ndarray, default: float = 1.0) -> float:
    """Positive spacing of increasing slices; warn and use the median if nonuniform.

    Descending or unordered slices are unsupported: accepting them would also require
    reordering the label grids and the voxel indices of dose influence matrices.
    """
    if len(z_positions) < 2:
        if not np.isfinite(default) or default <= 0:
            raise ValueError("The slice distance must be finite and positive.")
        return default
    steps = np.diff(z_positions)
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        raise ValueError(
            "Slice positions must be finite and strictly increasing; descending, duplicate "
            "or unordered slices are not supported."
        )
    median = float(np.median(steps))
    if not np.allclose(steps, median, atol=_Z_TOLERANCE):
        warnings.warn(
            "The slice positions are not uniformly spaced; using the median spacing "
            f"{median:g} mm.",
            stacklevel=2,
        )
    return median


def make_image(array_zyx: np.ndarray, spacing, origin) -> sitk.Image:
    """Create an identity-direction image from a ``(z, y, x)`` array."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(array_zyx))
    image.SetSpacing(tuple(float(s) for s in spacing))
    image.SetOrigin(tuple(float(o) for o in origin))
    return image


def ct_grid(hed: dict, offset: np.ndarray) -> dict:
    """Grid of a ``.ctx`` cube from its header: the voxels are not needed.

    Returns ``size`` ``(x, y, z)``, ``spacing`` and ``origin`` (world position of voxel
    (0, 0, 0), the pixel centre) as tuples and the identity ``direction``; :func:`ct_image` has
    exactly this grid.
    """
    ps = float(hed["pixel_size"])
    z_table = hed["z_table"]
    z0 = float(z_table[0, 1]) if len(z_table) else 0.0
    dz = slice_spacing(z_table[:, 1], float(hed.get("slice_distance", 1.0)))
    origin = np.array([0.5 * ps, 0.5 * ps, z0]) + offset
    return {
        "size": tuple(int(hed[key]) for key in ("dimx", "dimy", "dimz")),
        "spacing": (ps, ps, dz),
        "origin": tuple(float(o) for o in origin),
        "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    }


def grid_matches(grid: dict, image: sitk.Image, tolerance: float = 1e-3) -> bool:
    """Whether a grid of :func:`ct_grid` is that of a 3D *image*.

    The size and the direction must agree (direction to 1e-6); spacing and origin may differ
    by *tolerance* (mm).
    """
    if image.GetDimension() != 3 or tuple(image.GetSize()) != tuple(grid["size"]):
        return False
    return (
        np.allclose(image.GetSpacing(), grid["spacing"], rtol=0.0, atol=tolerance)
        and np.allclose(image.GetOrigin(), grid["origin"], rtol=0.0, atol=tolerance)
        and np.allclose(image.GetDirection(), grid["direction"], rtol=0.0, atol=1e-6)
    )


def ct_image(cube_zyx: np.ndarray, hed: dict, offset: np.ndarray) -> sitk.Image:
    """Image of a ``.ctx`` cube: the world position of voxel (0, 0, 0) is the pixel centre."""
    grid = ct_grid(hed, offset)
    return make_image(cube_zyx.astype(np.float32), grid["spacing"], grid["origin"])


def cube_dimensions(attrs: dict) -> dict:
    """Voxel counts of a plan cube: ``neg`` and ``pos`` per axis (x, y, z) and the resolution."""
    neg = tuple(int(round(attrs[f"Number-Of-Voxels-Neg-{a}"])) for a in "XYZ")
    pos = tuple(int(round(attrs[f"Number-Of-Voxels-Pos-{a}"])) for a in "XYZ")
    res = tuple(float(attrs[f"Resolution-Of-Voxels-{a}"]) for a in "XYZ")
    return {
        "neg": neg,
        "pos": pos,
        "res": res,
        "shape_xyz": tuple(n + p + 1 for n, p in zip(neg, pos)),
    }


def dif_to_attrs(dif: dict) -> dict:
    """Express the geometry of a ``.dif`` file like the attributes of a plan cube.

    The isocenter position is not part of a ``.dif``; it must come from the plan.
    """
    attrs = {}
    for a in "XYZ":
        neg = int(dif[f"ISO-Index-CT-{a}"])
        dim = int(dif[f"Dimension-CT-{a}"])
        attrs[f"Number-Of-Voxels-Neg-{a}"] = float(neg)
        attrs[f"Number-Of-Voxels-Pos-{a}"] = float(dim - 1 - neg)
        attrs[f"Resolution-Of-Voxels-{a}"] = float(dif[f"Delta-{a}"])
    attrs["Number-Of-Voxels-in-CT-Cube-Z"] = float(dif["Dimension-CT-Z"])
    return attrs


def cube_isocenter_from_attrs(attrs: dict, z_edge0: Optional[float] = None) -> np.ndarray:
    """Isocenter in image coordinates from the attributes of a plan cube (no ``.pln``).

    ``z_edge0`` is the lower edge of the first CT slice; without it ``z`` is only relative
    and a warning is issued.
    """
    if "Pos-Isocenter-X" not in attrs:
        raise ValueError("The plan cube has no isocenter position; a .pln file is needed.")
    res = float(attrs["Resolution-Of-Voxels-Z"])
    n_z = float(attrs["Number-Of-Voxels-in-CT-Cube-Z"])
    if z_edge0 is None:
        warnings.warn(
            "No plan file or CT header to place the plan cube in z; z positions are relative "
            "to the lower edge of the first slice.",
            stacklevel=2,
        )
        z_edge0 = 0.0
    return np.array(
        [
            attrs["Pos-Isocenter-X"],
            n_z * res - attrs["Pos-Isocenter-Z"],
            attrs["Pos-Isocenter-Y"] + z_edge0,
        ]
    )


def cube_to_zyx(cube: np.ndarray) -> np.ndarray:
    """Convert a plan cube ``(nZ, nY, nX)`` to image order ``(z, y, x)``.

    The cube axes are x = image x, y = image z and z = minus image y.
    """
    return np.ascontiguousarray(cube.transpose(1, 0, 2)[:, ::-1, :])


def cube_origin_image(attrs: dict, iso_image: np.ndarray) -> np.ndarray:
    """Image coordinates of the centre of voxel 0 of the converted plan cube."""
    dims = cube_dimensions(attrs)
    res = dims["res"]
    return np.array(
        [
            iso_image[0] - dims["neg"][0] * res[0],
            iso_image[1] - dims["pos"][2] * res[2],
            iso_image[2] - dims["neg"][1] * res[1],
        ]
    )


def plan_cube_image(
    cube: np.ndarray, attrs: dict, iso_image: np.ndarray, offset: np.ndarray
) -> sitk.Image:
    """Identity-direction image of a plan cube (``_ct.h5``, ``_dc.h5``, ...) in world space."""
    dims = cube_dimensions(attrs)
    expected = dims["shape_xyz"][::-1]
    if tuple(cube.shape) != expected:
        raise ValueError(f"Plan cube of shape {cube.shape} does not match its header {expected}.")
    origin = cube_origin_image(attrs, np.asarray(iso_image, dtype=float)) + offset
    res = dims["res"]
    return make_image(cube_to_zyx(cube), (res[0], res[2], res[1]), origin)


def deduce_label_grid(num_values: int, hed: dict) -> tuple[tuple[int, int, int], int]:
    """Shape ``(z, y, x)`` and in-plane downsampling factor of a patient-level label file."""
    dim_x, dim_y, dim_z = int(hed["dimx"]), int(hed["dimy"]), int(hed["dimz"])
    for factor in range(1, _MAX_DOWNSAMPLE + 1):
        if dim_x % factor or dim_y % factor:
            continue
        shape = (dim_z, dim_y // factor, dim_x // factor)
        if int(np.prod(shape)) == num_values:
            return shape, factor
    raise ValueError(
        f"A label file with {num_values} voxels does not match the CT grid "
        f"({dim_x} x {dim_y} x {dim_z}), also not downsampled in-plane."
    )


def label_grid_geometry(shape_zyx: tuple, hed: dict, offset: np.ndarray) -> tuple:
    """Spacing and origin of a patient-level label grid that is a downsampled CT grid."""
    dim_x, dim_y, dim_z = int(hed["dimx"]), int(hed["dimy"]), int(hed["dimz"])
    if shape_zyx[0] != dim_z or dim_x % shape_zyx[2] or dim_y % shape_zyx[1]:
        raise ValueError(
            f"Label grid {shape_zyx} does not match the CT ({dim_z}, {dim_y}, {dim_x})."
        )
    fx, fy = dim_x // shape_zyx[2], dim_y // shape_zyx[1]
    ps = float(hed["pixel_size"])
    z_table = hed["z_table"]
    dz = slice_spacing(z_table[:, 1], float(hed.get("slice_distance", 1.0)))
    spacing = (ps * fx, ps * fy, dz)
    origin = np.array([0.5 * spacing[0], 0.5 * spacing[1], float(z_table[0, 1])]) + offset
    return spacing, origin


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    """Whether two 3D images share size, spacing and origin (direction is identity here)."""
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing())
        and np.allclose(a.GetOrigin(), b.GetOrigin())
    )


def resample_nearest(image: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resampling of a mask onto the grid of *reference* (0 outside)."""
    if same_grid(image, reference):
        return image
    return sitk.Resample(image, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)


def mask_to_ct_cube(mask_zyx: np.ndarray, spacing, origin, reference: sitk.Image) -> np.ndarray:
    """Place a boolean ``(z, y, x)`` mask on the grid of *reference* and return it as (x, y, z)."""
    image = make_image(mask_zyx.astype(np.uint8), spacing, origin)
    resampled = resample_nearest(image, reference)
    return np.transpose(sitk.GetArrayViewFromImage(resampled), (2, 1, 0)) > 0
