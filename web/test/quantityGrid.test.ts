import { describe, expect, it } from "vitest";
import cases from "../src/api/mock/fixtures/grid_resample.json";
import { IsolineCache } from "../src/renderer/contours";
import { extractSlice, sliceLayout, type VolumeGeometry } from "../src/renderer/geometry";
import { marchingSquares } from "../src/renderer/marchingSquares";
import { quantityMap, quantityMappable, resampleSlice, resampleVolume, sameGrid, sampleQuantity } from "../src/renderer/quantityGrid";

/**
 * The fixture is recorded from `pyRadPlan` (`scripts/gen_mock_fixtures.py`): a stored grid, a CT
 * grid, and what `view.volume` (linear) and the nearest-neighbour resampling give on the CT grid.
 */
interface Case {
  ct: VolumeGeometry;
  stored: VolumeGeometry;
  values: number[];
  linear: number[];
  nearest: number[];
}
const fixture = cases as unknown as Record<string, Case>;

const f32 = (values: number[]) => Float32Array.from(values);

describe("quantity on its own grid", () => {
  for (const name of ["offset", "halves", "flipped", "same_grid"]) {
    it(`reproduces pyRadPlan's linear and nearest resampling onto the CT grid: ${name}`, () => {
      const c = fixture[name];
      const map = quantityMap(c.ct, c.stored)!;
      expect(map).not.toBeNull();
      const stored = f32(c.values);
      const linear = resampleVolume(map, stored, "linear");
      const nearest = resampleVolume(map, stored, "nearest");
      expect(linear.length).toBe(c.linear.length);
      linear.forEach((v, n) => expect(v, `linear voxel ${n}`).toBeCloseTo(c.linear[n], 4));
      expect([...nearest]).toEqual(c.nearest);
    });
  }

  it("covers voxels inside, within half a voxel of the outer voxel centres, and outside", () => {
    const c = fixture.offset;
    const map = quantityMap(c.ct, c.stored)!;
    const [nx, ny, nz] = map.ctSize;
    let inside = 0;
    let clamped = 0;
    let outside = 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const o = map.stencils[0].outside[i] || map.stencils[1].outside[j] || map.stencils[2].outside[k];
          const q = [i, j, k].map((v, a) => v * map.ratio[a] + map.bias[a]);
          if (o) outside++;
          else if (q.some((v, a) => v < 0 || v > map.size[a] - 1)) clamped++;
          else inside++;
        }
    expect(inside).toBeGreaterThan(100);
    expect(clamped).toBeGreaterThan(100);
    expect(outside).toBeGreaterThan(100);
    // Outside the half-voxel extent the value is 0, whatever the stored values are.
    const stored = f32(c.values.map(() => 7));
    const volume = resampleVolume(map, stored, "linear");
    expect(new Set(volume)).toEqual(new Set([0, 7]));
    expect(volume.filter((v) => v === 0).length).toBe(outside);
  });

  it("clamps within half a voxel and gives 0 beyond, on one axis", () => {
    // Stored voxel centres at x = 0, 2, 4 (values 10, 20, 30), extent -1 <= x < 5 including the half voxels.
    const stored: VolumeGeometry = { shape: [1, 1, 3], spacing: [2, 2, 2], origin: [0, 0, 0] };
    const ct: VolumeGeometry = { shape: [1, 1, 6], spacing: [1, 1, 1], origin: [0, 0, 0] };
    const values = f32([10, 20, 30]);
    // q = -0.55, -0.45, 0, 2, 2.45, 2.55
    const xs = [-1.1, -0.9, 0, 4, 4.9, 5.1];
    const expected = [0, 10, 10, 30, 30, 0];
    for (const [i, x] of xs.entries()) {
      const map = quantityMap({ ...ct, origin: [x - i, 0, 0] }, stored)!;
      for (const interpolation of ["linear", "nearest"] as const) {
        expect(sampleQuantity(map, values, i, 0, 0, interpolation), `${interpolation} at x = ${x}`).toBeCloseTo(expected[i], 5);
      }
    }
  });

  it("rounds halves of the nearest voxel up and the linear weights follow the fixture", () => {
    const stored: VolumeGeometry = { shape: [1, 1, 3], spacing: [2, 2, 2], origin: [0, 0, 0] };
    const ct: VolumeGeometry = { shape: [1, 1, 5], spacing: [1, 1, 1], origin: [0, 0, 0] };
    const map = quantityMap(ct, stored)!;
    const values = f32([10, 20, 30]);
    expect([...resampleVolume(map, values, "nearest")]).toEqual([10, 20, 20, 30, 30]);
    expect([...resampleVolume(map, values, "linear")]).toEqual([10, 15, 20, 25, 30]);
  });

  it("does not map a stored grid of another direction", () => {
    const c = fixture.rotated;
    expect(quantityMap(c.ct, c.stored)).toBeNull();
    expect(quantityMappable(c.ct, c.stored)).toBe(false);
    expect(quantityMappable(fixture.offset.ct, fixture.offset.stored)).toBe(true);
  });

  it("treats the same grid as the identity, within np.allclose", () => {
    const c = fixture.same_grid;
    const map = quantityMap(c.ct, c.stored)!;
    expect(map.identity).toBe(true);
    const nudged: VolumeGeometry = { ...c.stored, origin: [c.stored.origin[0] * (1 + 1e-7), c.stored.origin[1] * (1 + 1e-7), c.stored.origin[2] * (1 + 1e-7)] };
    expect(sameGrid(c.ct, nudged)).toBe(true);
    expect(sameGrid(c.ct, { ...c.stored, origin: [c.stored.origin[0] + 0.01, 0, 0] })).toBe(false);
    const stored = f32(c.values);
    expect([...resampleVolume(map, stored, "linear")]).toEqual([...stored]);
  });

  it("caches the map by the identity of the two geometries", () => {
    const c = fixture.offset;
    expect(quantityMap(c.ct, c.stored)).toBe(quantityMap(c.ct, c.stored));
  });

  for (const plane of ["axial", "sagittal", "coronal"] as const) {
    it(`resamples a ${plane} slice like the corresponding slice of the volume`, () => {
      const c = fixture.offset;
      const map = quantityMap(c.ct, c.stored)!;
      const stored = f32(c.values);
      for (const interpolation of ["linear", "nearest"] as const) {
        const volume = resampleVolume(map, stored, interpolation);
        for (const convention of ["pyradplan", "radiological"] as const) {
          const layout = sliceLayout(c.ct, plane, convention);
          for (const index of [0, Math.floor(layout.count / 2), layout.count - 1]) {
            const expected = extractSlice(volume, c.ct, layout, index, Float32Array);
            const slice = resampleSlice(map, stored, layout, index, interpolation);
            expect([...slice.values]).toEqual([...expected.values]);
            expect([slice.width, slice.height]).toEqual([layout.nh, layout.nv]);
          }
        }
      }
    });
  }

  it("traces isolines on the CT voxels of the resampled quantity", () => {
    const c = fixture.offset;
    const map = quantityMap(c.ct, c.stored)!;
    const stored = f32(c.values);
    const layout = sliceLayout(c.ct, "axial");
    const cache = new IsolineCache();
    cache.setVolume(stored, c.ct, (l, index) => resampleSlice(map, stored, l, index, "linear"));
    const slice = resampleSlice(map, stored, layout, 5, "linear");
    const level = 25;
    expect(cache.isolines("axial", 5, level)).toEqual(marchingSquares(slice.values, slice.width, slice.height, level));
    expect(cache.isolines("axial", 5, level).length).toBeGreaterThan(0);
    // The nearest-neighbour display has its own isolines.
    cache.setVolume(stored, c.ct, (l, index) => resampleSlice(map, stored, l, index, "nearest"));
    const blocks = resampleSlice(map, stored, layout, 5, "nearest");
    expect(cache.isolines("axial", 5, level)).toEqual(marchingSquares(blocks.values, blocks.width, blocks.height, level));
  });
});
