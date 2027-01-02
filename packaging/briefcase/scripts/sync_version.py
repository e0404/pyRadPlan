"""Copy the pyRadPlan version and changelog from the repository root into the Briefcase project.

The version goes into the Briefcase ``pyproject.toml``. The changelog is copied next to it
as the git-ignored ``CHANGELOG.md``, because Briefcase takes the changelog of a Linux system
package (``.deb``) from the directory of its own ``pyproject.toml`` and has no setting to
point elsewhere.

``--local-version LABEL`` marks a build of a commit between two releases: it appends the PEP
440 local version ``+LABEL`` to the version, in the root ``pyproject.toml`` as well, so that the
pyRadPlan wheel inside the app (and with it the About dialog) carries the label as the
installer's file name does. The installer's own version stays ``MAJOR.MINOR.PATCH``. This edits
the root ``pyproject.toml``: use it in a throwaway checkout, as a CI job would, and never commit
the result.

Usage (from anywhere)::

    python packaging/briefcase/scripts/sync_version.py          # rewrite
    python packaging/briefcase/scripts/sync_version.py --check  # exit 1 if the version is out of sync
    python packaging/briefcase/scripts/sync_version.py --local-version develop.ab071a47
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, where pytest brings tomli
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
BRIEFCASE_PYPROJECT = HERE.parent / "pyproject.toml"
ROOT_PYPROJECT = HERE.parents[2] / "pyproject.toml"
ROOT_CHANGELOG = HERE.parents[2] / "CHANGELOG.md"
BRIEFCASE_CHANGELOG = HERE.parent / "CHANGELOG.md"

LOCAL_LABEL = re.compile(r"[A-Za-z0-9]+(\.[A-Za-z0-9]+)*")


def _set_version(path: Path, version: str) -> None:
    """Replace the first ``version = "..."`` line of a ``pyproject.toml``, keeping its bytes."""
    text = path.read_bytes().decode("utf-8")
    new_text, n = re.subn(
        r'^version = "[^"]*"', f'version = "{version}"', text, count=1, flags=re.M
    )
    assert n == 1
    path.write_bytes(new_text.encode("utf-8"))


def main(argv: list[str]) -> int:
    """Synchronize the app version and changelog, or check the version with ``--check``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only verify the version")
    mode.add_argument(
        "--local-version",
        metavar="LABEL",
        help="append +LABEL (letters, digits and dots) to the version, in both pyproject.toml files",
    )
    args = parser.parse_args(argv)
    if args.local_version is not None and not LOCAL_LABEL.fullmatch(args.local_version):
        parser.error("--local-version takes letters, digits and dots, e.g. develop.ab071a47")

    root_version = tomllib.loads(ROOT_PYPROJECT.read_text("utf-8"))["project"]["version"]
    if args.local_version is not None:
        stamped = f"{root_version.partition('+')[0]}+{args.local_version}"
        if stamped != root_version:
            _set_version(ROOT_PYPROJECT, stamped)
            print(f"pyRadPlan version {root_version} -> {stamped}")
        root_version = stamped

    text = BRIEFCASE_PYPROJECT.read_text("utf-8")
    current = tomllib.loads(text)["tool"]["briefcase"]["version"]
    if current == root_version:
        print(f"briefcase version already {root_version}")
    elif args.check:
        print(f"briefcase version {current} != pyRadPlan {root_version}", file=sys.stderr)
        return 1
    else:
        _set_version(BRIEFCASE_PYPROJECT, root_version)
        print(f"briefcase version {current} -> {root_version}")

    if not args.check:
        shutil.copyfile(ROOT_CHANGELOG, BRIEFCASE_CHANGELOG)
        print(f"changelog copied to {BRIEFCASE_CHANGELOG.relative_to(HERE.parents[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
