"""Example datasets whose cases pyRadPlan downloads on request.

Each dataset is described by an :class:`ExampleDataset` in a module of this package, e.g.
``cort.py``, and registered below. Its cases are then downloaded by name with
:func:`download_case`, listed by :func:`pyRadPlan.io.provided_phantoms` and offered in a group of
their own by *Load Example Case…* of the GUIs. ``docs/development/example_datasets.md``
describes how to contribute one.
"""

from ._model import DownloadableCase, ExampleCase, ExampleDataset
from ._registry import (
    available_datasets,
    download_case,
    downloadable_cases,
    get_case,
    get_dataset,
    register_dataset,
)
from ._sources import DatasetSource, HuggingFaceSource, WebSource
from .cort import CORT

register_dataset(CORT)

__all__ = [
    "CORT",
    "DatasetSource",
    "DownloadableCase",
    "ExampleCase",
    "ExampleDataset",
    "HuggingFaceSource",
    "WebSource",
    "available_datasets",
    "download_case",
    "downloadable_cases",
    "get_case",
    "get_dataset",
    "register_dataset",
]
