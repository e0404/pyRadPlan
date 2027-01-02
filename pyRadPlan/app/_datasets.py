"""Example datasets and which of their cases are on this computer (protocol ``datasets.*``).

What both frontends show on the *Example Datasets* tab of the Base Data dialog, on
:mod:`pyRadPlan.datasets`. Cases are downloaded one per call: a frontend downloads a whole
dataset case by case, so that it can show the progress and stop in between.
"""

from __future__ import annotations

from typing import Any, Optional

from ._session import PreconditionError


def _blocked(dataset: Any) -> Optional[str]:
    """Why nothing can be downloaded from a dataset, ``None`` if it can."""
    from pyRadPlan._settings import get_settings  # noqa: PLC0415

    if not dataset.source.available():
        return "This version of pyRadPlan cannot download example datasets."
    if get_settings().ai.modelhub_offline:
        return "Offline mode is enabled in the AI settings, so nothing is downloaded."
    return None


def hidden_cases_note() -> Optional[str]:
    """Why Load Example Case… does not list all cases of the datasets, ``None`` if it does."""
    from pyRadPlan._settings import get_settings  # noqa: PLC0415
    from pyRadPlan.datasets import available_datasets  # noqa: PLC0415

    cases = [case for dataset in available_datasets() for case in dataset.downloadable()]
    if not get_settings().ai.modelhub_offline or all(case.cached() for case in cases):
        return None
    return (
        "Offline mode is enabled in the AI settings: example cases that must be downloaded first "
        "are not listed."
    )


def _describe_case(case: Any) -> dict[str, Any]:
    return {
        "name": case.name,
        "label": case.case.name,
        "description": case.case.description,
        "license": case.license,
        "citation": case.citation,
        "size": case.size,
        "downloaded": case.cached() is not None,
        "path": str(case.path),
    }


def list_datasets() -> dict[str, Any]:
    """Datasets with their cases, and whether each case was downloaded. Touches no network."""
    from pyRadPlan.datasets import available_datasets  # noqa: PLC0415

    return {
        "datasets": [
            {
                "name": dataset.name,
                "description": dataset.description,
                "license": dataset.license,
                "citation": dataset.citation,
                "homepage": dataset.homepage,
                "source": dataset.source.kind,
                "version": dataset.source.version,
                "folder": str(dataset.folder),
                "blocked": _blocked(dataset),
                "cases": [_describe_case(case) for case in dataset.downloadable()],
            }
            for dataset in available_datasets()
        ]
    }


def _find(name: str) -> list:
    """Return the case called ``"<dataset>/<case>"``, or all cases of the dataset *name*."""
    from pyRadPlan.datasets import available_datasets  # noqa: PLC0415

    for dataset in available_datasets():
        cases = dataset.downloadable()
        if dataset.name.casefold() == name.casefold():
            return cases
        for case in cases:
            if case.name.casefold() == name.casefold():
                return [case]
    raise FileNotFoundError(f"No example dataset or case named {name!r}")


def download(name: str) -> dict[str, Any]:
    """Download the case *name* unless it was downloaded before; returns its description."""
    cases = _find(name)
    if len(cases) != 1 or cases[0].name.casefold() != name.casefold():
        raise ValueError(f"{name!r} is a dataset; download its cases one by one")
    case = cases[0]
    if case.cached() is None and (reason := _blocked(case.dataset)):
        raise PreconditionError(reason, "not_available")
    case.download()
    return _describe_case(case)


def remove(name: str) -> dict[str, Any]:
    """Delete the downloaded file of a case, or those of all cases of a dataset."""
    for case in _find(name):
        case.remove()
    return {}
