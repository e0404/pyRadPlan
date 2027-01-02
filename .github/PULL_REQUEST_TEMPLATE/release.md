## Release

<!-- Pull request to cut a new release of pyRadPlan into `main`, opened with
     `gh pr create --base main --template release.md`.
     Releases are cut from a release candidate branch `rc/X.Y.Z` branched off `develop`,
     never from `develop` directly: that keeps `develop` open for regular work while the
     candidate is stabilised, reviewed and version-bumped. -->

Version: `vX.Y.Z`

## Type of Release

<!-- Check one. Follows Semantic Versioning (https://semver.org). -->

- [ ] Major (`X.0.0`) — incompatible API changes
- [ ] Minor (`X.Y.0`) — new functionality, backwards compatible
- [ ] Patch (`X.Y.Z`) — backwards compatible bug fixes
- [ ] Pre-release (e.g. `X.Y.Z-rc1`, not uploaded to PyPI)

## Release summary

<!-- Written for users, not developers: it becomes the annotation of the tag vX.Y.Z and the top
     of the GitHub release, above the full changelog. Draft it from the [Unreleased] section of
     CHANGELOG.md when opening this PR and keep it current through the review.
     - First line: "pyRadPlan X.Y.Z: <the two or three most important changes>" (the tag subject).
     - One or two sentences on what the release is about.
     - **Highlights**: a few bullets in plain language, saying what changes for the user rather
       than how it was implemented. Leave out internal fixes.
     - **Before you upgrade**: changed results, things to recalculate, deprecations and removals.
       Leave it out if there is nothing to watch.
     - End with "The full list of changes follows below."
     Use bold labels instead of "#" headings. -->


## Checklist

<!-- All items must be checked before this PR can be merged. -->

- [ ] This PR targets the `main` branch from `rc/X.Y.Z` (not from `develop`), and `rc/X.Y.Z` was branched from `develop`.
- [ ] Review performed, all resulting fixes applied or explicitly approved, and no open threads remain.
- [ ] Full test suite passes locally (`pytest test`).
- [ ] Documentation builds without errors.
- [ ] The desktop installers build: the "Desktop installers" workflow (all three platforms) is green.
- [ ] No outstanding deprecations are due to be removed in this version (or they have been removed).
- [ ] The default LLM (`agents_model` in `pyRadPlan/_settings.py`) and the suggested ones (`pyRadPlan/ai/agents/_models.py`) are still offered by their providers and not about to be retired.
- [ ] The pre-commit hook has been run and all files are formatted (`ruff`).
- [ ] Executed example notebooks up to date on `rc/X.Y.Z` once the review is addressed and CI is green (examples are never executed in CI or on Read the Docs). They stay tracked in `docs/tutorials/examples/` from the last release: for every example whose script or results changed, `python docs/execute_examples.py --release <name>` executes it without errors and stages it (`git add -f`, the folder is git-ignored; without a name it runs all runnable examples); commit them on `rc/X.Y.Z`. A local docs build shows their outputs and no "older than its script" warning.
- [ ] The release summary above is final and covers the user-facing changes of `CHANGELOG.md`.
- [ ] Last commit before merging, once the release code is final: version bumped in `pyproject.toml`, `CHANGELOG.md` `[Unreleased]` section renamed to `[X.Y.Z] - YYYY-MM-DD` with a fresh empty `[Unreleased]` section added on top, and `CITATION.cff` updated (version, date-released, authors if applicable).

## Post-Merge Actions

<!-- Steps to perform after the PR is merged into `main`. -->

- [ ] Tag the merge commit on `main` with an annotated tag whose message is the release summary: save the summary to a file and run `git tag -a vX.Y.Z --cleanup=verbatim -F <file>`. The workflow `release.yml` puts it above the changelog in the release notes.
- [ ] Push the tag to GitHub to trigger the workflows `release.yml`, `publish.yml` (PyPI), `installers.yml` and `container.yml`.
- [ ] Verify the release was published with the correct notes from `CHANGELOG.md` and the tag annotation.
- [ ] Once the "Desktop installers" workflow of the tag has finished, verify the GitHub release carries the Windows (`.msi`), macOS (`.dmg`) and Linux (`.deb`) installers.
- [ ] Once the "Publish" workflow of the tag has finished, verify the PyPI release: version `X.Y.Z` is listed, the sdist and wheel are present, and `pip install pyRadPlan==X.Y.Z` resolves in a clean environment.
- [ ] Verify Read the Docs built the release (`stable` / `vX.Y.Z`) with the example outputs.
- [ ] Merge `main` back into `develop` to keep branches in sync, including the executed notebooks.
- [ ] Delete the `rc/X.Y.Z` branch.

## Additional Notes

<!-- Breaking changes, migration notes for users, known issues, or anything else worth flagging. -->
