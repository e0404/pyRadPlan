"""Import a CT image from a DICOM series."""

import logging
import os
from typing import Optional

import pydicom

from pyRadPlan.core import ProgressReporter
from pyRadPlan.ct import validate_ct, CT, DicomInfo

from ._pixels import read_series, sort_slices

logger = logging.getLogger(__name__)


def import_ct(
    directory: str,
    ct_files: list[str],
    reporter: Optional[ProgressReporter] = None,
    headers: Optional[dict[str, pydicom.Dataset]] = None,
) -> CT:
    """
    Read a CT DICOM series into a pyRadPlan :class:`CT`.

    The slices of the first file's series are sorted along the slice normal and read with
    pydicom (:func:`~pyRadPlan.io.dicom._pixels.read_series`), which sets origin, spacing
    and direction (orientation) from the DICOM headers as SimpleITK's GDCM reader does.

    Parameters
    ----------
    directory : str
        Directory containing the DICOM files.
    ct_files : list[str]
        The CT image files found in the directory.
    reporter : ProgressReporter, optional
        Reporter used to publish the slice-reading progress. Defaults to a
        private reporter, which still reaches context-scoped observers.
    headers : dict[str, pydicom.Dataset], optional
        Pixel-free headers already read, keyed by file path. Slices missing
        here are read from disk.

    Returns
    -------
    CT
        The imported CT object.
    """
    if not ct_files:
        raise ValueError("No CT slices provided.")

    reporter = reporter if reporter is not None else ProgressReporter()
    cached = {os.path.normcase(os.path.normpath(p)): ds for p, ds in (headers or {}).items()}

    def _header(path: str) -> pydicom.Dataset:
        ds = cached.get(os.path.normcase(os.path.normpath(path)))
        return ds if ds is not None else pydicom.dcmread(path, stop_before_pixels=True)

    slice_headers = {f: _header(f) for f in ct_files}
    file_names = sort_slices(list(ct_files), slice_headers)

    num_slices = len(file_names)
    logger.info("Reading %d CT slice(s) from %s.", num_slices, directory)
    with reporter.progress("Reading CT slices", total=num_slices) as step:
        image = read_series(file_names, on_slice=step.update)

    ordered = [slice_headers[f] for f in file_names]
    dicom_info = DicomInfo.model_validate(ordered[0])
    dicom_info.sop_instance_uids = [str(ds.SOPInstanceUID) for ds in ordered]

    return validate_ct(cube_hu=image, dicom_info=dicom_info)
