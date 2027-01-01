"""Pixel data of DICOM images (CT series, RTDOSE) read with pydicom.

The images are returned as ``SimpleITK.Image`` with the geometry SimpleITK's GDCM reader gives
them: origin at the first slice's ``ImagePositionPatient``, x and y along the row and column
directions of ``ImageOrientationPatient`` and z along the slice order (the slice normal, or its
opposite when the slices run against it). Pixel decoding is pydicom's: uncompressed, deflated
and RLE data work everywhere; JPEG, JPEG-LS and JPEG 2000 need one of pydicom's pixel data
plugins, e.g. ``python-gdcm`` from the ``dicom-codecs`` extra (``pip install "pyRadPlan[dicom-codecs]"``,
built into the standalone app). The browser runtime has none; there, and natively without a
plugin, such files raise :class:`DicomDecoderMissingError`.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import pydicom
import SimpleITK as sitk

logger = logging.getLogger(__name__)


class DicomDecoderMissingError(RuntimeError):
    """Compressed DICOM pixel data that no installed pydicom plugin decodes."""


def _decoder_missing_message(syntax: pydicom.uid.UID, path: Optional[str]) -> str:
    where = f"{os.path.basename(path)} is" if path else "The pixel data is"
    head = f"{where} compressed ({syntax.name}), and no installed decoder reads it."
    if sys.platform == "emscripten":
        return (
            f"{head} The web version reads uncompressed and RLE DICOM only: decompress the "
            "files first (e.g. `gdcmconv --raw`) or import them in the desktop version."
        )
    return (
        f"{head} Install the decoder of pyRadPlan's 'dicom-codecs' extra "
        '(pip install "pyRadPlan[dicom-codecs]", which adds python-gdcm) or decompress the files '
        "first (e.g. `gdcmconv --raw`)."
    )


def check_decodable(ds: pydicom.Dataset, path: Optional[str] = None) -> None:
    """Raise :class:`DicomDecoderMissingError` if no installed plugin decodes *ds*'s pixels."""
    syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    if syntax is None or not syntax.is_compressed:
        return
    from pydicom.pixels import get_decoder  # noqa: PLC0415

    try:
        available = get_decoder(syntax).is_available
    except NotImplementedError:
        available = False
    if not available:
        raise DicomDecoderMissingError(_decoder_missing_message(syntax, path))


def _orientation(ds: pydicom.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is None or len(iop) != 6:
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    row = np.asarray(iop[:3], dtype=float)
    col = np.asarray(iop[3:], dtype=float)
    return row, col, np.cross(row, col)


def _position(ds: pydicom.Dataset) -> np.ndarray:
    ipp = getattr(ds, "ImagePositionPatient", None)
    return np.zeros(3) if ipp is None else np.asarray(ipp, dtype=float)


def _pixel_spacing(ds: pydicom.Dataset) -> tuple[float, float]:
    spacing = getattr(ds, "PixelSpacing", None) or [1.0, 1.0]
    # PixelSpacing is (between rows, between columns) = (y, x).
    return float(spacing[1]), float(spacing[0])


def _slice_thickness(ds: pydicom.Dataset) -> float:
    for key in ("SpacingBetweenSlices", "SliceThickness"):
        value = getattr(ds, key, None)
        if value not in (None, "") and float(value) > 0:
            return float(value)
    return 1.0


def _image(array: np.ndarray, origin, spacing, x, y, z) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.SetOrigin(tuple(float(v) for v in origin))
    image.SetSpacing(tuple(float(v) for v in spacing))
    direction = np.column_stack([x, y, z])
    image.SetDirection(tuple(float(v) for v in direction.ravel()))
    return image


def reorient_to_lps(image: sitk.Image) -> sitk.Image:
    """Permute and flip the axes of a 3D image so that they point to +x, +y and +z (LPS).

    Every voxel keeps its position in space; an oblique image stays oblique. The dose
    engines assume this axis order and orientation, which e.g. prone and feet-first
    series do not have.
    """
    direction = np.reshape(image.GetDirection(), (3, 3))
    world_axis = np.argmax(np.abs(direction), axis=0)  # of each image axis
    signs = np.sign(direction[world_axis, np.arange(3)])
    if len(set(world_axis)) != 3 or (np.all(world_axis == np.arange(3)) and np.all(signs > 0)):
        return image

    size = np.array(image.GetSize())
    spacing = np.array(image.GetSpacing())
    origin = np.array(image.GetOrigin())
    array = sitk.GetArrayFromImage(image)  # (z, y, x)
    for axis in np.flatnonzero(signs < 0):
        origin = origin + (size[axis] - 1) * spacing[axis] * direction[:, axis]
        array = np.flip(array, axis=2 - axis)
    order = np.argsort(world_axis)  # the image axes that become x, y and z
    array = np.ascontiguousarray(np.transpose(array, tuple(2 - order[::-1])))
    return _image(array, origin, spacing[order], *(direction * signs)[:, order].T)


def slice_offsets(datasets: Sequence[pydicom.Dataset]) -> np.ndarray:
    """Return the positions of slices along the normal of the first one, relative to it."""
    if not datasets:
        return np.zeros(0)
    _, _, normal = _orientation(datasets[0])
    start = _position(datasets[0])
    return np.array([np.dot(normal, _position(ds) - start) for ds in datasets])


def pixel_array(ds: pydicom.Dataset, path: Optional[str] = None) -> np.ndarray:
    """Decode the stored pixel values of *ds* (see :func:`check_decodable`)."""
    check_decodable(ds, path)
    return ds.pixel_array


def sort_slices(
    files: Sequence[str], headers: Optional[Mapping[str, pydicom.Dataset]] = None
) -> list[str]:
    """Return the files of the first file's series, sorted along the slice normal.

    The order of SimpleITK's ``GetGDCMSeriesFileNames`` for a single series: increasing
    position along the normal of ``ImageOrientationPatient`` (``InstanceNumber`` without
    positions). Files of other series are left out with a warning.
    """
    headers = headers or {}

    def header(path: str) -> pydicom.Dataset:
        ds = headers.get(path)
        return ds if ds is not None else pydicom.dcmread(path, stop_before_pixels=True)

    if not files:
        return []
    datasets = {f: header(f) for f in files}
    uid = str(getattr(datasets[files[0]], "SeriesInstanceUID", ""))
    selected = [f for f in files if str(getattr(datasets[f], "SeriesInstanceUID", "")) == uid]
    if len(selected) < len(files):
        warnings.warn(
            f"Multiple CT series given; using the first ({len(selected)} of {len(files)} slices).",
            stacklevel=3,
        )
    _, _, normal = _orientation(datasets[selected[0]])

    def key(path: str):
        ds = datasets[path]
        if getattr(ds, "ImagePositionPatient", None) is not None:
            return (0, float(np.dot(normal, _position(ds))), path)
        return (1, float(getattr(ds, "InstanceNumber", 0) or 0), path)

    return sorted(selected, key=key)


def even_slice_positions(positions: np.ndarray) -> Optional[np.ndarray]:
    """Return evenly spaced positions for unevenly spaced slices, ``None`` for even ones.

    Deviations up to 0.1 mm (at most a tenth of the spacing), e.g. from rounded positions,
    count as even. The new spacing is the finest one the series uses regularly, and the new
    positions coincide with the slices of the longest section that has it: a CT with slices
    every 3 mm around the target and every 5 mm elsewhere gets slices every 3 mm. They stay
    within the range of the old ones.

    Parameters
    ----------
    positions : np.ndarray
        Increasing slice positions in mm.
    """
    positions = np.asarray(positions, dtype=float)
    if len(positions) < 3:
        return None
    even = np.linspace(positions[0], positions[-1], len(positions))
    tolerance = min(0.1, 0.1 * (even[1] - even[0]))
    # The margin is for decimal positions, which binary floats do not represent exactly
    if np.max(np.abs(positions - even)) <= tolerance + 1e-6:
        return None

    gaps = np.diff(positions)
    candidates = np.sort(gaps[gaps > tolerance])
    counts = [np.count_nonzero(np.abs(gaps - gap) <= 0.15 * gap) for gap in candidates]
    # Regularly: a single odd pair of slices must not set the spacing
    regular = np.flatnonzero(np.array(counts) >= max(2, 0.1 * len(gaps)))
    finest = candidates[regular[0] if len(regular) else 0]
    is_fine = np.abs(gaps - finest) <= 0.15 * finest
    spacing = round(float(gaps[is_fine].mean()), 6)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], is_fine, [False]])))
    starts, stops = edges[::2], edges[1::2]
    anchor = positions[starts[np.argmax(stops - starts)]]
    first = np.ceil((positions[0] - anchor) / spacing - 1e-6)
    last = np.floor((positions[-1] - anchor) / spacing + 1e-6)
    return anchor + spacing * np.arange(first, last + 1)


def _stack_slices(
    slices: Sequence[np.ndarray], offsets: np.ndarray, what: str
) -> tuple[np.ndarray, float, float]:
    """Stack slices at *offsets* along the normal, interpolating uneven ones to even spacing.

    Returns the volume, the offset of its first slice and the signed slice spacing.
    """
    extent = offsets[-1] - offsets[0]
    if extent == 0:
        raise ValueError(f"All {what}s have the same position.")
    sign = np.sign(extent)
    order = np.argsort(sign * offsets, kind="stable")
    positions = (sign * offsets)[order]
    new_positions = even_slice_positions(positions)
    if new_positions is None:
        return np.stack(slices), offsets[0], extent / (len(slices) - 1)

    gaps = np.diff(positions)
    distinct = np.concatenate([[True], gaps > 1e-6])
    order, positions = order[distinct], positions[distinct]
    spacing = new_positions[1] - new_positions[0]
    warnings.warn(
        f"Uneven {what} spacing ({gaps.min():.4g} to {gaps.max():.4g} mm); interpolated the "
        f"{len(slices)} {what}s to {len(new_positions)} every {spacing:.4g} mm.",
        stacklevel=3,
    )
    volume = np.empty((len(new_positions), *slices[0].shape), dtype=np.float32)
    upper = np.clip(np.searchsorted(positions, new_positions), 1, len(positions) - 1)
    weights = (new_positions - positions[upper - 1]) / (positions[upper] - positions[upper - 1])
    for k, (u, weight) in enumerate(zip(upper, weights)):
        w = np.float32(min(max(weight, 0.0), 1.0))
        volume[k] = (1 - w) * slices[order[u - 1]] + w * slices[order[u]]
    return volume, sign * new_positions[0], sign * spacing


def read_series(
    files: Sequence[str], on_slice: Optional[Callable[[int], None]] = None
) -> sitk.Image:
    """Read a sorted list of single-frame slices as one float32 volume (rescaled values).

    The slices are stacked in the given order, as SimpleITK's ``ImageSeriesReader`` does with
    ``SetFileNames``. ``RescaleSlope`` / ``RescaleIntercept`` are applied per slice. The slice
    spacing is the distance of the first and last slice along the normal over the number of
    gaps. Unevenly spaced slices are interpolated linearly to even spacing with a warning (see
    :func:`even_slice_positions`); SimpleITK would misplace them.
    """
    if not files:
        raise ValueError("No slices provided.")
    slices = []
    positions = []
    first = None
    for i, path in enumerate(files):
        ds = pydicom.dcmread(path)
        if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
            raise NotImplementedError(
                f"{os.path.basename(path)} is a multi-frame image (e.g. Enhanced CT); only "
                "series of single-frame slices are supported."
            )
        if first is None:
            first = ds
        elif (ds.Rows, ds.Columns) != (first.Rows, first.Columns):
            raise ValueError(
                f"{os.path.basename(path)} has {ds.Rows}x{ds.Columns} pixels, the first slice "
                f"{first.Rows}x{first.Columns}."
            )
        values = pixel_array(ds, path).astype(np.float64)
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        slices.append((values * slope + intercept).astype(np.float32))
        positions.append(_position(ds))
        if on_slice is not None:
            on_slice(i + 1)

    x, y, normal = _orientation(first)
    sx, sy = _pixel_spacing(first)
    if len(files) > 1:
        offsets = np.array([np.dot(normal, p - positions[0]) for p in positions])
        volume, start, dz = _stack_slices(slices, offsets, "slice")
        origin = positions[0] + start * normal
        z = normal if dz > 0 else -normal
        sz = abs(dz)
    else:
        volume, origin = np.stack(slices), positions[0]
        z, sz = normal, _slice_thickness(first)
    return _image(volume, origin, (sx, sy, sz), x, y, z)


def read_dose(path: str) -> sitk.Image:
    """Read an RTDOSE file as a float32 image in Gy (``DoseGridScaling`` applied).

    The frames lie at ``GridFrameOffsetVector`` along the slice normal, relative to
    ``ImagePositionPatient`` (or as absolute positions when the first offset equals the
    position along the normal). Unevenly spaced frames are interpolated as in
    :func:`read_series`.
    """
    ds = pydicom.dcmread(path)
    values = pixel_array(ds, path)
    if values.ndim == 2:
        values = values[np.newaxis]
    x, y, normal = _orientation(ds)
    sx, sy = _pixel_spacing(ds)
    origin = _position(ds)
    frames = values.shape[0]
    offsets = getattr(ds, "GridFrameOffsetVector", None)
    if frames > 1 and offsets is not None and len(offsets) == frames:
        offsets = np.asarray(offsets, dtype=float)
        start = offsets[0]
        if abs(start) > 1e-6 and abs(start - np.dot(normal, origin)) > 1e-3:
            origin = origin + start * normal
        values, shift, dz = _stack_slices(values, offsets - offsets[0], "dose frame")
        origin = origin + shift * normal
        z, sz = (normal if dz > 0 else -normal), abs(dz)
    else:
        z, sz = normal, _slice_thickness(ds)
    scaling = np.float32(float(getattr(ds, "DoseGridScaling", 1.0) or 1.0))
    dose = values.astype(np.float32)
    if scaling != 1:
        dose = dose * scaling
    return _image(dose, origin, (sx, sy, sz), x, y, z)
