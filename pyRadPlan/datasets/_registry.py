"""The example datasets pyRadPlan knows."""

from pathlib import Path

from pyRadPlan._settings import get_settings

from ._model import DownloadableCase, ExampleDataset

_DATASETS: dict[str, ExampleDataset] = {}


def register_dataset(dataset: ExampleDataset) -> None:
    """Add a dataset, whose cases are then offered as example cases.

    Raises
    ------
    ValueError
        If another dataset has the same name.
    """
    for other in _DATASETS.values():
        if other.name.casefold() == dataset.name.casefold():
            if other == dataset:
                return
            raise ValueError(f"There is already a dataset named {other.name!r}.")
    _DATASETS[dataset.name] = dataset


def available_datasets() -> tuple[ExampleDataset, ...]:
    """Return the registered datasets in the order of their registration."""
    return tuple(_DATASETS.values())


def get_dataset(name: str) -> ExampleDataset:
    """Return a dataset by name, ignoring case."""
    for dataset in _DATASETS.values():
        if dataset.name.casefold() == name.casefold():
            return dataset
    raise KeyError(f"No dataset named {name!r}; available: {', '.join(_DATASETS)}")


def get_case(name: str) -> DownloadableCase:
    """Return a case by its name ``"<dataset>/<case>"``, ignoring case. Downloads nothing."""
    cases = [case for dataset in _DATASETS.values() for case in dataset.downloadable()]
    for case in cases:
        if case.name.casefold() == name.casefold():
            return case
    raise KeyError(f"No case named {name!r}; available: {', '.join(c.name for c in cases)}")


def download_case(name: str) -> Path:
    """Download a case of an example dataset, unless it is already on this computer.

    Parameters
    ----------
    name : str
        ``"<dataset>/<case>"``, e.g. ``"CORT/PROSTATE"``, ignoring case.

    Returns
    -------
    Path
        The file, to be loaded with :func:`pyRadPlan.io.load_patient`.

    Raises
    ------
    KeyError
        If there is no such case.
    FileNotFoundError
        If the case cannot be downloaded, e.g. in offline mode.
    ValueError
        If the content of the file is not the expected one.
    """
    return get_case(name).download()


def downloadable_cases() -> tuple[DownloadableCase, ...]:
    """Return the cases of all datasets that can be loaded here.

    Touches no network. In offline mode only those downloaded before, and none of a source that
    does not work in this installation, e.g. without ``huggingface_hub``.
    """
    cases = [
        case
        for dataset in _DATASETS.values()
        if dataset.source.available()
        for case in dataset.downloadable()
    ]
    if get_settings().ai.modelhub_offline:
        cases = [case for case in cases if case.cached() is not None]
    return tuple(cases)
