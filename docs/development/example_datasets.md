---
orphan: true
---

# Contributing example datasets

*Load Example Case…* in both GUIs offers cases that pyRadPlan downloads when they are first
loaded, and `pyRadPlan.datasets.download_case` downloads them in scripts. They come from the
datasets described in the package `pyRadPlan/datasets`, one module per dataset. To contribute
one, add such a module in a pull request: its cases then appear in a group with the name of the
dataset, together with their license, citation and size, and *Base Data → Example Datasets…*
lists them for download. Nothing else has to change, neither in the GUIs nor in the loaders.

The files themselves are not part of the pull request. Host them where they stay available and
do not change, e.g. on HuggingFace or Zenodo.

## Before you start

- **License.** You must be allowed to publish the data, and its license must allow others to
  download and use it. State it in the definition. If a case comes from another source than the
  rest, give the case its own `license` and `citation`.
- **Patient data** must be anonymized: neither the files nor their names may identify a person.
  Check DICOM headers including private tags, dates, structure names and free text, and burned-in
  annotations in the images.
- **File format.** Each case is a single file that `pyRadPlan.io.load_patient` reads, e.g. `.mat`
  (also for matRad) or `.npz`. Pickle files are refused, as loading them can run code. DICOM
  folders cannot be loaded this way; offer them next to the case files for other users.
- **Size.** A case should load on a normal computer. Consider a variant on a coarser grid, as
  CORT does with the ending `_LOWRES`.

## Preparing a case

A case should give a sensible plan without further settings:

- Give every structure its type: `TARGET`, `OAR`, `EXTERNAL` for the body contour and `HELPER`
  for planning structures. matRad has no `HELPER`; use `OAR` in files meant for both.
- Set overlap priorities that form a hierarchy. Where structures with objectives overlap, a
  voxel belongs to the one with the lowest number; with the same number it belongs to both.
  pyRadPlan's defaults are 0 for targets, 5 for organs at risk, 10 for helpers and 15 for the
  body contour. Refine them where structures contain each other: the target with the highest
  dose first (GTV, then CTV, then PTV), and an organ before its planning risk volume.
- Add objectives and, if there are any, clinical goals, and say which prescription and number of
  fractions they are meant for. State whether they are total doses or doses per fraction.

To write a file, load or build the `ct` and `cst` and save them:

```python
from pyRadPlan.io import load_patient, save_data

ct, cst = load_patient("path/to/dicom")
# ... set voi_type, overlap_priority and functions of the structures in cst.vois ...
save_data(file_name="PROSTATE.mat", ct=ct, cst=cst)
```

Optimize at least one plan with the finished file.

## Describing the dataset

Print the entries of the finished files, with their size and SHA-256:

```bash
python -m pyRadPlan.datasets describe PROSTATE.mat LUNG.mat
```

and put them into a new module, e.g. `pyRadPlan/datasets/mydata.py`:

```python
"""The MYDATA dataset."""

from ._model import ExampleCase, ExampleDataset
from ._sources import HuggingFaceSource

MYDATA = ExampleDataset(
    name="MYDATA",
    description="Two anonymized cases for photon and proton planning.",
    license="CC-BY-4.0",
    citation="Doe et al., My dataset, 2026, doi:10.1234/5678.",
    homepage="https://huggingface.co/datasets/my-org/mydata",
    source=HuggingFaceSource(repo_id="my-org/mydata", version="v1.0"),
    cases=(
        ExampleCase(
            name="PROSTATE",
            file="mat/PROSTATE.mat",  # path at the source
            size=12345678,
            sha256="...",
            description="Prostate, 3 x 3 x 3 mm",
        ),
    ),
)
```

Then register it in `pyRadPlan/datasets/__init__.py`, after the others:

```python
from .mydata import MYDATA

register_dataset(MYDATA)
```

Cases are named `<dataset>/<case>`, here `MYDATA/PROSTATE`, so their names need no prefix. Keep
the name of the dataset short, as it is also the group in the GUI and the folder of the files.
`pyRadPlan/datasets/cort.py` is a complete example.

To try a dataset without changing pyRadPlan, or to offer one from another package, call
`pyRadPlan.datasets.register_dataset` in your own script.

## Sources

| Source | Use it for | Arguments |
|---|---|---|
| `HuggingFaceSource` | dataset repositories on HuggingFace | `repo_id`, `version` (tag or commit) |
| `WebSource` | files with a fixed address, e.g. of a Zenodo record or a GitHub release | `base_url`, to which `file` is appended, and `version` |

Both download only the file of the case that is loaded, compare its content with `sha256`, and
respect the offline mode (`pyRadPlan.settings.ai.modelhub_offline`). The files are kept in the data
directory under the path they have at the source:

```
~/.pyradplan/datasets/<dataset>/<version>/<file>
~/.pyradplan/datasets/MYDATA/v1.0/mat/PROSTATE.mat
```

Point to a version that does not change: a tag or commit on HuggingFace, a versioned record or a
release elsewhere. If a file changes, publish it under a new version and update `version`,
`size`, `sha256` and, for a web source, `base_url` together. Otherwise pyRadPlan refuses the file.

For example, for files attached to a GitHub release:

```python
source=WebSource(
    base_url="https://github.com/my-org/mydata/releases/download/v1.0", version="v1.0"
)
```

Another kind of source is a subclass of `DatasetSource` in `pyRadPlan/datasets/_sources.py`. It
implements `url` and `_download`, which reports the bytes received to its argument `progress`; the folders, the offline mode and the check of the content are
handled by the base class.

The version of the GUI that runs entirely in the browser downloads from the address `url` returns,
for every kind of source. The browser only allows this if the server sends CORS headers. Hugging Face
does, files attached to GitHub releases do not. Files are requested in parts to show the progress; a
server that ignores this sends the whole file at once. Downloads there last until the page is closed, and
large cases may exceed the memory of the browser.

## Checking it

```bash
python -m pyRadPlan.datasets check MYDATA   # downloads and loads every case
pytest test/datasets
```

The tests never download anything, so run `check` yourself and say so in the pull request. Also
look at the cases in *Load Example Case…* of the GUI.

## Checklist for the pull request

- [ ] The license allows publication, and the citation names the original source
- [ ] Patient data are anonymized
- [ ] The source is a fixed version, and `python -m pyRadPlan.datasets check <NAME>` passes
- [ ] A plan was optimized with each case
- [ ] `CHANGELOG.md` mentions the dataset under `[Unreleased]`
