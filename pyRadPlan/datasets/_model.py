"""Description of an example dataset and its cases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, field_validator

from pyRadPlan.core import get_data_subdir

from ._sources import FOLDER_NAME, DatasetSource


class ExampleCase(BaseModel):
    """A case of an example dataset: one file with a CT and its structures.

    Attributes
    ----------
    name : str
        Unique in its dataset. The case is loaded as ``"<dataset>/<name>"``.
    file : str
        Path of the file at the source of the dataset, in a format of
        :func:`pyRadPlan.io.load_patient` that is a single file, e.g. ``.mat`` or ``.npz``.
    size : int
        Size of the file in bytes.
    sha256 : str
        SHA-256 of the file. A file with another content is refused.
    description : str
        A short description, e.g. the site and the resolution.
    license, citation : str, optional
        License and citation of this case, if they differ from those of the dataset.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=FOLDER_NAME)
    file: str
    size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    description: str = ""
    license: Optional[str] = None
    citation: Optional[str] = None

    @field_validator("file")
    @classmethod
    def _check_file(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.suffix or set("\\:") & set(value):
            raise ValueError(f"Not a relative path of a file: {value!r}")
        if path.suffix.lower() in (".pkl", ".pickle"):
            raise ValueError("Pickle files can run code when loaded and are not allowed.")
        return value


class ExampleDataset(BaseModel):
    """An example dataset: what it is, how to cite it and where its cases are.

    Attributes
    ----------
    name : str
        Short name: the group of its cases in the GUI, the first part of their names and their
        folder on this computer.
    description : str
        What the dataset contains, in a sentence.
    license : str
        License of the data, preferably its SPDX identifier.
    citation : str
        What users are asked to cite, with a DOI if there is one.
    homepage : str
        Web page of the dataset.
    source : DatasetSource
        Where the files are, see :class:`HuggingFaceSource` and :class:`WebSource`.
    cases : tuple of ExampleCase
        The cases in the order they are listed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=FOLDER_NAME)
    description: str = Field(min_length=1)
    license: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    homepage: str = Field(pattern=r"^https://")
    source: SerializeAsAny[DatasetSource]
    cases: tuple[ExampleCase, ...] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def _check_cases(cls, value: tuple[ExampleCase, ...]) -> tuple[ExampleCase, ...]:
        names = [case.name.casefold() for case in value]
        if len(set(names)) != len(names):
            raise ValueError("The names of the cases must be unique.")
        return value

    @property
    def folder(self) -> Path:
        """Where downloaded files are kept: ``<data dir>/datasets/<dataset>/<version>``."""
        return get_data_subdir("datasets", create=False) / self.name / self.source.version

    def downloadable(self) -> list[DownloadableCase]:
        """Return the cases with the means to download them."""
        return [DownloadableCase(self, case) for case in self.cases]


@dataclass(frozen=True)
class DownloadableCase:
    """A case together with the dataset it belongs to."""

    dataset: ExampleDataset
    case: ExampleCase

    @property
    def name(self) -> str:
        """Name to load the case by, ``"<dataset>/<case>"``."""
        return f"{self.dataset.name}/{self.case.name}"

    @property
    def size(self) -> int:
        """Size of the file in bytes."""
        return self.case.size

    @property
    def license(self) -> str:
        """License of the case."""
        return self.case.license or self.dataset.license

    @property
    def citation(self) -> str:
        """What to cite when using the case."""
        return self.case.citation or self.dataset.citation

    @property
    def path(self) -> Path:
        """Where the file is kept: its path at the source, below the folder of the dataset."""
        return self.dataset.folder / self.case.file

    def cached(self) -> Optional[Path]:
        """Return the file if it was downloaded before, else ``None``."""
        return self.path if self.path.is_file() else None

    def download(self) -> Path:
        """Download the file, unless it was downloaded before, and return it."""
        return self.dataset.source.download(
            self.case.file, self.path, self.case.size, self.case.sha256
        )

    def remove(self) -> None:
        """Delete the downloaded file, if there is one, and the folders it leaves empty."""
        self.path.unlink(missing_ok=True)
        root = get_data_subdir("datasets", create=False)
        for folder in self.path.relative_to(root).parents:
            try:
                (root / folder).rmdir()
            except OSError:  # not empty, or was not there
                break
