"""Tools for contributors of example datasets.

``python -m pyRadPlan.datasets describe FILE...`` prints the :class:`ExampleCase` entries of
files, and ``python -m pyRadPlan.datasets check NAME`` downloads and loads every case of a
registered dataset.
"""

import argparse
import sys
from pathlib import Path

from . import available_datasets, get_dataset
from ._sources import sha256_of


def describe(files: list[str]) -> None:
    """Print the entries of *files*, to be completed with the path at the source."""
    for path in map(Path, files):
        print(
            "ExampleCase(\n"
            f'    name="{path.stem}",\n'
            f'    file="{path.name}",\n'
            f"    size={path.stat().st_size},\n"
            f'    sha256="{sha256_of(path)}",\n'
            "),"
        )


def check(name: str) -> int:
    """Download and load every case of the dataset *name*. Return the number of failures."""
    from pyRadPlan.io import load_patient  # noqa: PLC0415

    dataset = get_dataset(name)
    failures = 0
    for case in dataset.downloadable():
        try:
            ct, cst = load_patient(case.download())
        except Exception as exc:  # noqa: BLE001 - report every case
            failures += 1
            print(f"FAILED  {case.name}: {exc}")
            continue
        print(f"ok      {case.name}: CT {ct.cube_hu.GetSize()}, {len(cst.vois)} structures")
    return failures


def main() -> int:
    """Run the command line tool."""
    parser = argparse.ArgumentParser(prog="python -m pyRadPlan.datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="print the entries of files").add_argument(
        "files", nargs="+"
    )
    commands.add_parser("check", help="download and load all cases of a dataset").add_argument(
        "name", choices=[dataset.name for dataset in available_datasets()]
    )
    args = parser.parse_args()
    if args.command == "check":
        return min(check(args.name), 1)
    describe(args.files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
