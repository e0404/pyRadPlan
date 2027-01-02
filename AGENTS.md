# Agent Guide — pyRadPlan

pyRadPlan is a Python radiotherapy treatment planning toolkit, interoperable with matRad. It supports photon and ion (proton/carbon) planning via a Python Array API-compliant backend (numpy, cupy, pytorch).

## Setup

```bash
pip install -e .[dev]
pre-commit install
```

## Branch Naming

| Prefix | Purpose |
|---|---|
| `main` | stable releases only |
| `develop` | integration branch |
| `feature/*` | new functionality |
| `bugfix/*` | non-critical fixes |
| `hotfix/*` | critical fixes targeting main |
| `refactor/*` | internal restructuring |
| `interface/*` | API/interface changes |
| `devops/*` | CI, tooling, docs |
| `dev/*` | experimental |
| `rc/X.Y.Z` | release candidate, branched from `develop`, merged into `main` |
| `internal/*` | confidential work, only on the internal GitLab; never push these to GitHub |

Always branch from `develop` (not `main`) for regular work.

GitHub (remote `github`) is the primary repository: pull requests, CI, releases and issues live there. `main`, `develop` and tags reach the internal GitLab through the workflow `mirror.yml`, so never push them to GitLab directly.

## Code Style

- **Formatter/linter**: `ruff` (enforced via pre-commit)
- **Line length**: 99 characters
- **Docstrings**: NumPy convention

## Testing

```bash
pytest                        # run all tests
pytest --cov=pyRadPlan        # with coverage
```

GitHub CI runs on Python 3.10–3.14 for pull requests into `main` and `develop` and for pushes to `main`, `develop`, `rc/*` and `devops/*`, plus Windows, macOS and the torch and JAX backends on 3.13. GitLab CI only tests `internal/*` and `devops/*` branches: 3.13 for every push, and 3.10, 3.14 and the backends on `devops/*` and for open merge requests. Do not reduce existing coverage.

Performance work lives in `benchmark/`, never in `test/`. `testpaths` is set to `test`,
so a bare `pytest` run never collects it — invoke it explicitly:

```bash
pytest benchmark/benchmark_interp1d.py                 # one harness ([dev])
pytest benchmark/ -o python_files="benchmark_*.py"     # all of them
python benchmark/profile_pencilbeam_photon_forward_lineprof.py  # line_profiler ([profiling])
```

Keep the `benchmark_*.py` / `profile_*.py` prefixes when adding new performance work.

## Changelog

Update [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]` following [Keep a Changelog](https://keepachangelog.com/) conventions. Categories: `Added`, `Changed`, `Fixed`, `Removed`, `Deprecated`, `Security`.

## Commits

Keep commit messages short: one header line in the imperative (at most ~72 characters), then optionally a blank line and at most 2–3 lines on why, followed by any `Co-Authored-By` lines. Details belong in the PR description and the changelog, not in the commit message.

## Dependencies

Every dependency in `pyproject.toml` has an upper bound, so a new release reaches users only after Dependabot's pull request raising the bound has passed CI:

- Next major release (`scipy>=1.13.0,<2`) by default.
- Next minor release for 0.x packages (`numba>=0.61.0,<0.69`), PySide6 (it follows Qt's version numbers, and Qt minor releases change behavior), numpy (removes deprecated API in minor releases; numba and cupy follow it closely) and pydantic.
- No bound for regex (calendar versions) and matlabengine (its version follows the installed MATLAB release).

Set a new bound above the newest release that CI tests. Do not add bounds to `dev`. Keep the Qt, numba and python-gdcm entries of `packaging/briefcase/pyproject.toml` identical to the extras (`test/packaging/test_briefcase.py`). CI does not catch everything: the PySide6 6.12.0 crash at interpreter exit passed CI because `test/conftest.py` ends the run with `os._exit`, so check GUI dependency updates with a normal exit too.

## PR Checklist

- [ ] All existing tests pass; new behaviour has tests
- [ ] Coverage not reduced
- [ ] CHANGELOG.md updated under `[Unreleased]`
- [ ] Branch targets `develop` (not `main`)
- [ ] Changes to data structures or algorithm calling APIs checked for GUI compatibility (`pyRadPlan/gui/` usages, `pytest test/gui`)
- [ ] GUI changes: shared logic lives in `pyRadPlan/app`; both frontends (Qt, web) updated, or the gap noted in `web/docs/parity.md`

## Releases

Releases are cut from a release candidate branch, never from `develop` directly, so `develop`
stays open for regular work while the candidate is stabilised:

1. Branch `rc/X.Y.Z` from `develop` and open the release PR from `rc/X.Y.Z` into `main`
   (`gh pr create --base main --template release.md`). Draft its release summary from the
   changelog: a short, plain-language overview for users that later becomes the tag annotation
   and the top of the GitHub release, because the changelog alone is too detailed for most users.
2. Review `rc/X.Y.Z` and the release summary, and address the remaining concerns on it.
3. Once the review is addressed and approved and CI is green, update the executed example
   notebooks, which stay tracked in `docs/tutorials/examples/` from the last release:
   `python docs/execute_examples.py --release [name ...]` runs the examples and stages them.
   Rerun an example if its script or its results changed; otherwise its notebook stays valid.
4. Bump the version only now that the release code is final: `pyproject.toml`, `CHANGELOG.md`
   (`[Unreleased]` becomes `[X.Y.Z] - YYYY-MM-DD`), `CITATION.cff`. This is the last commit
   before merging.
5. Merge `rc/X.Y.Z` into `main`.
6. After merging, tag `vX.Y.Z` on `main` with the release summary as its annotation
   (`git tag -a vX.Y.Z --cleanup=verbatim -F <file>`), verify the published release and the
   PyPI upload, merge `main` back into `develop`, and delete `rc/X.Y.Z`.

When proposing or preparing a release, follow
[.github/PULL_REQUEST_TEMPLATE/release.md](.github/PULL_REQUEST_TEMPLATE/release.md) — it is
the authoritative checklist for both the pre-merge and post-merge steps. Do not tag, publish, or
push a release without explicit confirmation.

## Documentation
If the changes are complex, consider adding or suggesting an addition or change to the user guide (in docs/user_guide).
If you add documentation, you can run multiple builds of the documentation and iterate through the sphinx-build errors to make clean edits.

The scripts in `examples/` are jupytext percent notebooks rendered in the docs "Tutorials" section, and the source of the examples. `docs/tutorials/examples/` keeps the executed notebooks of the last release tracked on all branches; they only change on `rc/X.Y.Z`, written and staged by `python docs/execute_examples.py --release`. Never commit other `.ipynb` files or changes to these notebooks on `develop` or feature branches. The docs build renders an executed notebook as is while its script is unchanged (it records the script hash) and otherwise replaces it by a conversion without outputs with a warning; `git restore docs/tutorials/examples` undoes that locally, and the next release updates the notebook. All other examples are converted there without outputs (git-ignored); neither CI nor Read the Docs ever executes them. Examples needing external tools (`SKIP` in `docs/execute_examples.py`) are never executed. Check that changed examples run with `python docs/execute_examples.py [name ...]` (writes to `docs/_build/executed_examples`); `PYRADPLAN_DOCS_NB_EXECUTION=cache` is a local opt-in to execute them during a docs build.

## Key Architecture Notes

- Data models use **pydantic** for validation.
- Geometry / image handling via **SimpleITK**.
- Both GUIs (Qt in `pyRadPlan/gui/`, browser in `web/`) run on the Qt-free session layer `pyRadPlan/app` (`docs/development/app_layer.md`); frontends hold presentation only.
- Dose engines are modality-specific; photon and proton engines live under `pyRadPlan/engines/`.
- The Array API abstraction (`array_api_compat`) lets algorithms run on numpy, cupy, or torch without code changes — keep new numerical code array-backend-agnostic where possible.
- Example datasets that are downloaded on demand are described in `pyRadPlan/datasets`, one module per dataset (`docs/development/example_datasets.md`).
- DICOM I/O via **pydicom**; matRad interop via HDF5 (**h5py**).

## Project-Specific Coding Rules

- Keep numerical code Array API-compatible where practical; avoid NumPy-only APIs in backend-agnostic paths.
- Preserve matRad interoperability when changing serialized data models or HDF5 import/export.
- Be careful with physical units, coordinate systems, voxel ordering, and SimpleITK image metadata.
- Prefer focused tests for geometry, dose, and serialization changes because regressions can be subtle.
- Treat dose engine changes as high-risk and validate against existing fixtures where possible.
- The GUI (`pyRadPlan/gui/`) binds directly to the pydantic data models and to algorithm calling APIs: widgets read/write model fields (e.g. `VOI` metadata, objectives, plan properties) and invoke dose engines, stf generators, and optimizers through their public interfaces. When changing a data structure or an algorithm's calling API, search `pyRadPlan/gui/` for usages, update the affected widgets, and run the GUI tests (`pytest test/gui`).
