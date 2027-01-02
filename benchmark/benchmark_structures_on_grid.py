"""Time the structures on the dose grid: the former optimization setup against the record.

The former setup resampled the CT, applied the overlap priorities on the CT grid and
resampled the structures; ``StructureSet.on_grid`` does the same without copying the
structure set once more, and ``StructuresOnGrid`` stores the result per structure so that
an unchanged structure is rebuilt from its voxel indices instead.

    python benchmark/benchmark_structures_on_grid.py --shape 200 512 512 --oars 10
    python benchmark/benchmark_structures_on_grid.py --tg119
"""

import argparse
import logging
import statistics
import time

import numpy as np
import SimpleITK as sitk

from pyRadPlan import load_tg119
from pyRadPlan.core import Grid
from pyRadPlan.cst import StructureSet, StructuresOnGrid, create_voi
from pyRadPlan.ct import CT


def make_phantom(shape, oars, spacing=(1.0, 1.0, 2.5)):
    """Ellipsoidal body with a target and ``oars`` random structures, every third without
    objectives."""
    nz, ny, nx = shape
    z, y, x = np.ogrid[:nz, :ny, :nx]

    def ellipsoid(c, r):
        return (((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2) < 1

    centre = (nz / 2, ny / 2, nx / 2)
    body = ellipsoid(centre, (nz * 0.45, ny * 0.35, nx * 0.40))
    cube = np.where(body, 0.0, -1000.0).astype(np.float32)
    image = sitk.GetImageFromArray(cube)
    image.SetSpacing(spacing)
    image.SetOrigin((-nx * spacing[0] / 2, -ny * spacing[1] / 2, -nz * spacing[2] / 2))
    ct = CT(cube_hu=image)

    def voi(name, voi_type, mask, objectives):
        return create_voi(
            name=name,
            voi_type=voi_type,
            mask=mask.astype(np.uint8),
            ct_image=ct,
            objectives=objectives,
        )

    vois = [
        voi("BODY", "EXTERNAL", body, []),
        voi(
            "PTV",
            "TARGET",
            ellipsoid(centre, (nz * 0.12, ny * 0.10, nx * 0.10)),
            [{"name": "Squared Deviation", "d_ref": 60.0}],
        ),
    ]
    rng = np.random.default_rng(1)
    for i in range(oars):
        c = (
            nz / 2 + rng.uniform(-30, 30),
            ny / 2 + rng.uniform(-60, 60),
            nx / 2 + rng.uniform(-80, 80),
        )
        r = (rng.uniform(10, 40), rng.uniform(15, 50), rng.uniform(15, 50))
        objectives = [{"name": "Squared Overdosing", "d_max": 20.0 + i}] if i % 3 else []
        vois.append(voi(f"OAR{i}", "OAR", ellipsoid(c, r), objectives))
    return ct, StructureSet(vois=vois, ct_image=ct)


def timed(function, repeats):
    """Median wall time of ``function`` in milliseconds and its last result."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times), result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shape", type=int, nargs=3, default=(200, 512, 512))
    parser.add_argument("--oars", type=int, default=10)
    parser.add_argument("--resolution", type=float, default=3.0, help="dose grid in mm")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tg119", action="store_true", help="use the TG119 phantom")
    args = parser.parse_args()
    logging.getLogger("pyRadPlan").setLevel(logging.ERROR)

    if args.tg119:
        ct, cst = load_tg119()
    else:
        ct, cst = make_phantom(tuple(args.shape), args.oars)
    grid = Grid.from_sitk_image(ct.cube_hu).resample(
        {"x": args.resolution, "y": args.resolution, "z": args.resolution}
    )
    print(f"CT {ct.cube_hu.GetSize()}, {len(cst.vois)} structures, dose grid {grid.dimensions}")

    def former():
        return cst.apply_overlap_priorities().resample_on_new_ct(ct.resample_to_grid(grid))

    t_former, expected = timed(former, args.repeats)
    t_on_grid, on_grid = timed(lambda: cst.on_grid(grid), args.repeats)
    t_build, record = timed(lambda: StructuresOnGrid.from_structure_set(cst, grid), args.repeats)
    t_valid, valid = timed(lambda: record.valid_vois(cst), args.repeats)
    t_reuse, reused = timed(lambda: record.structure_set(cst), args.repeats)

    assert on_grid == expected
    assert reused == expected
    assert all(valid)
    megabytes = sum(v.nbytes for entry in record.vois for v in entry.voxels) / 1e6
    print(f"former path (CT resample, overlap, resample)  {t_former:8.1f} ms")
    print(f"StructureSet.on_grid                          {t_on_grid:8.1f} ms")
    print(f"StructuresOnGrid.from_structure_set (stored)  {t_build:8.1f} ms")
    print(f"StructuresOnGrid.valid_vois                   {t_valid:8.1f} ms")
    print(f"StructuresOnGrid.structure_set (all valid)    {t_reuse:8.1f} ms")
    print(f"record size {megabytes:.1f} MB")


if __name__ == "__main__":
    main()
