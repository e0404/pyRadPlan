"""The example datasets pyRadPlan knows."""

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
