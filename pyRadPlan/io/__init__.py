"""Data input/output and file handling.

This package provides a small, extensible import/export framework.

Top-level API
-------------
- :func:`load_patient` -- load a CT and StructureSet from a file or DICOM folder.
- :func:`load_data` -- load everything available (ct, cst, dose, ...) into a dict.
- :func:`save_data` -- save pyRadPlan objects, format chosen from extension/argument.
- :class:`ExportBundle` -- typed container of a workspace's objects for saving and loading.
- :func:`load_tg119` -- load the bundled TG119 phantom.
- :func:`phantom_path` / :func:`available_phantoms` / :func:`list_phantoms` -- locate the
  phantoms (shipped, the user's and shared ones) by name.
- :func:`provided_phantoms` -- the curated phantoms: shipped ones and those of
  ``settings.provided_phantoms_path``.

Low-level handlers
------------------
Per-format handlers (:class:`MatlabHandler`, :class:`DicomHandler`, :class:`NpzHandler`,
:class:`PickleHandler`, :class:`Hdf5Handler`, :class:`NiftiHandler`, :class:`NrrdHandler`,
:class:`MetaImageHandler`) bundle an importer and exporter and can be used directly::

    handler = DicomHandler(path)
    ct = handler.load_ct()
    cst = handler.load_cst(ct)
    handler.save(ct=ct, cst=cst)

The individual ``*Importer`` / ``*Exporter`` classes are available from the backend
submodules (e.g. ``from pyRadPlan.io.dicom import DicomExporter``).

Legacy DKFZ Voxelplan / KonRad folders (import only) are read by :class:`VoxelplanImporter`,
also through :func:`load_patient` and :func:`load_data`.

:func:`read_egsnrc_spectrum` reads a binned photon energy spectrum in the EGSnrc spectrum file
format.
"""

from .base import BaseImporter, BaseExporter
from .matlab import MatlabHandler, validate_matrad_patient
from .dicom import DicomHandler
from .voxelplan import VoxelplanImporter
from .npz import NpzHandler
from .pickle import PickleHandler
from .hdf5 import Hdf5Handler
from .sitk_based import (
    NiftiHandler,
    NrrdHandler,
    MetaImageHandler,
    load_binary_patient,
    list_image_files,
)
from .mc import TopasExporter, FredExporter
from .egsnrc import read_egsnrc_spectrum
from ._bundle import ExportBundle
from ._factory import (
    register_importer,
    register_exporter,
    get_importer,
    get_exporter,
    get_available_formats,
)
from ._load_save import (
    load_patient,
    load_data,
    save_data,
    load_tg119,
    phantom_path,
    available_phantoms,
    list_phantoms,
    provided_phantoms,
    ProvidedPhantom,
)

__all__ = [
    "load_patient",
    "load_data",
    "save_data",
    "ExportBundle",
    "load_tg119",
    "phantom_path",
    "available_phantoms",
    "list_phantoms",
    "provided_phantoms",
    "ProvidedPhantom",
    "load_binary_patient",
    "list_image_files",
    "BaseImporter",
    "BaseExporter",
    "MatlabHandler",
    "DicomHandler",
    "VoxelplanImporter",
    "NpzHandler",
    "PickleHandler",
    "Hdf5Handler",
    "NiftiHandler",
    "NrrdHandler",
    "MetaImageHandler",
    "TopasExporter",
    "FredExporter",
    "read_egsnrc_spectrum",
    "validate_matrad_patient",
    "register_importer",
    "register_exporter",
    "get_importer",
    "get_exporter",
    "get_available_formats",
]
