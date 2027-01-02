/**
 * Quantities on their own grid. A plan result is stored on the dose grid (PROTOCOL.md amendment
 * 38), which is coarser than the CT grid and, like every computed result, has the CT's direction.
 * The viewer shows slices of the CT, so every CT voxel needs the quantity at its centre: along each
 * axis the continuous index into the quantity is `c * ratio + bias`.
 *
 * The sampling follows `pyRadPlan.core.resample` (SimpleITK semantics) so that the viewer shows
 * what `view.volume` with `grid: "ct"` would have sent:
 *
 * - `linear`: trilinear interpolation of the 8 neighbours, `blend(a, b, t) = a` for `t == 0`;
 * - `nearest`: the voxel `floor(q + 0.5)` (halves round up);
 * - a point is outside when `q < -0.5` or `q >= size - 0.5` on any axis and takes the value 0;
 *   within half a voxel beyond the outer voxel centres the edge voxel is replicated.
 */
import { dim, sliceVoxel, type SliceData, type SliceLayout, type VolumeGeometry } from "./geometry";

export type QuantityInterpolation = "linear" | "nearest";

const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1] as const;

/** `numpy.allclose` with its defaults (`rtol = 1e-5`, `atol = 1e-8`). */
function close(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-8 + 1e-5 * Math.abs(b);
}

function directionOf(geom: VolumeGeometry): readonly number[] {
  return geom.direction && geom.direction.length === 9 ? geom.direction : IDENTITY;
}

/** Whether two geometries are the same grid (size, spacing, origin and direction, `np.allclose`). */
export function sameGrid(a: VolumeGeometry, b: VolumeGeometry): boolean {
  if (a === b) return true;
  const da = directionOf(a);
  const db = directionOf(b);
  return (
    a.shape.every((v, i) => v === b.shape[i]) &&
    a.spacing.every((v, i) => close(v, b.spacing[i])) &&
    a.origin.every((v, i) => close(v, b.origin[i])) &&
    da.every((v, i) => close(v, db[i]))
  );
}

/** Stencil of every CT index along one axis (`linear_axis_stencil` of `core.xp_utils`). */
interface AxisStencil {
  lo: Int32Array;
  hi: Int32Array;
  /** Weight of `hi`. */
  w: Float64Array;
  /** `floor(q + 0.5)` of the clamped index. */
  near: Int32Array;
  outside: Uint8Array;
}

function axisStencil(count: number, size: number, ratio: number, bias: number): AxisStencil {
  const lo = new Int32Array(count);
  const hi = new Int32Array(count);
  const w = new Float64Array(count);
  const near = new Int32Array(count);
  const outside = new Uint8Array(count);
  for (let c = 0; c < count; c++) {
    const q = c * ratio + bias;
    outside[c] = q < -0.5 || q >= size - 0.5 ? 1 : 0;
    const clamped = Math.min(size - 1, Math.max(0, q));
    const floor = Math.floor(clamped);
    lo[c] = floor;
    hi[c] = Math.min(size - 1, floor + 1);
    w[c] = clamped - floor;
    near[c] = Math.floor(clamped + 0.5);
  }
  return { lo, hi, w, near, outside };
}

/**
 * Mapping of the CT voxels onto a quantity volume: `q = c * ratio + bias` per axis `(x, y, z)`,
 * `c` the CT voxel index and `q` the continuous voxel index in the quantity.
 */
export interface QuantityMap {
  /** The quantity lies on the CT grid: `q = c`, no interpolation. */
  identity: boolean;
  ratio: [number, number, number];
  bias: [number, number, number];
  /** Quantity voxels along `(x, y, z)`. */
  size: [number, number, number];
  /** CT voxels along `(x, y, z)`. */
  ctSize: [number, number, number];
  /** Stencils per axis `(x, y, z)`, indexed by the CT voxel index. */
  stencils: [AxisStencil, AxisStencil, AxisStencil];
}

const maps = new WeakMap<VolumeGeometry, WeakMap<VolumeGeometry, QuantityMap | null>>();

/**
 * Map of the voxels of `target` (the display grid, normally the CT) onto the quantity volume
 * `source`; `null` when the grids do not share their direction (a rotated or oblique stored grid),
 * which cannot be mapped axis by axis. Cached by the identity of the geometries.
 */
export function quantityMap(target: VolumeGeometry, source: VolumeGeometry): QuantityMap | null {
  let inner = maps.get(target);
  if (!inner) maps.set(target, (inner = new WeakMap()));
  if (inner.has(source)) return inner.get(source) ?? null;
  const map = buildMap(target, source);
  inner.set(source, map);
  return map;
}

function buildMap(target: VolumeGeometry, source: VolumeGeometry): QuantityMap | null {
  const ctSize: [number, number, number] = [dim(target, 0), dim(target, 1), dim(target, 2)];
  const size: [number, number, number] = [dim(source, 0), dim(source, 1), dim(source, 2)];
  const identity = sameGrid(target, source);
  const dt = directionOf(target);
  const ds = directionOf(source);
  if (!identity && !ds.every((v, i) => Math.abs(v - dt[i]) <= 1e-6)) return null;
  const ratio: [number, number, number] = [1, 1, 1];
  const bias: [number, number, number] = [0, 0, 0];
  if (!identity) {
    // q = (D^T (o_t - o_s) + s_t * c) / s_s, D the shared direction (columns are the axes).
    const d = [target.origin[0] - source.origin[0], target.origin[1] - source.origin[1], target.origin[2] - source.origin[2]];
    for (let a = 0; a < 3; a++) {
      const offset = dt[a] * d[0] + dt[3 + a] * d[1] + dt[6 + a] * d[2];
      ratio[a] = target.spacing[a] / source.spacing[a];
      bias[a] = offset / source.spacing[a];
    }
  }
  const stencils = [0, 1, 2].map((a) => axisStencil(ctSize[a], size[a], ratio[a], bias[a])) as QuantityMap["stencils"];
  return { identity, ratio, bias, size, ctSize, stencils };
}

type Samples = ArrayLike<number>;

function blend(a: number, b: number, t: number): number {
  return t === 0 ? a : a + (b - a) * t;
}

/** The quantity at the centre of CT voxel `[i, j, k]` (x, y, z indices), 0 outside its volume. */
export function sampleQuantity(map: QuantityMap, data: Samples, i: number, j: number, k: number, interpolation: QuantityInterpolation): number {
  const [nx, ny] = map.size;
  if (map.identity) return data[(k * ny + j) * nx + i];
  const [sx, sy, sz] = map.stencils;
  if (sx.outside[i] || sy.outside[j] || sz.outside[k]) return 0;
  if (interpolation === "nearest") return data[(sz.near[k] * ny + sy.near[j]) * nx + sx.near[i]];
  const plane = (z: number): number => {
    const row = (y: number) => {
      const base = (z * ny + y) * nx;
      return blend(data[base + sx.lo[i]], data[base + sx.hi[i]], sx.w[i]);
    };
    return blend(row(sy.lo[j]), row(sy.hi[j]), sy.w[j]);
  };
  return blend(plane(sz.lo[k]), plane(sz.hi[k]), sz.w[k]);
}

/**
 * Slice `index` of a layout of the display grid with the quantity at each of its voxels
 * (`values[iv * width + iu]`, as `extractSlice`).
 */
export function resampleSlice(
  map: QuantityMap,
  data: Samples,
  layout: SliceLayout,
  index: number,
  interpolation: QuantityInterpolation,
): SliceData<Float32Array> {
  const { nh, nv } = layout;
  const values = new Float32Array(nh * nv);
  let o = 0;
  for (let v = 0; v < nv; v++) {
    for (let u = 0; u < nh; u++) {
      const [i, j, k] = sliceVoxel(layout, u, v, index);
      values[o++] = sampleQuantity(map, data, i, j, k, interpolation);
    }
  }
  return { values, width: nh, height: nv };
}

/** The whole quantity on the display grid in `(nz, ny, nx)` order (what `view.volume` sends with `grid: "ct"`). */
export function resampleVolume<T extends Float32Array | Uint8Array = Float32Array>(
  map: QuantityMap,
  data: Samples,
  interpolation: QuantityInterpolation,
  ctor: new (n: number) => T = Float32Array as unknown as new (n: number) => T,
): T {
  const [nx, ny, nz] = map.ctSize;
  const out = new ctor(nx * ny * nz);
  let o = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[o++] = sampleQuantity(map, data, i, j, k, interpolation);
  return out;
}

/** Whether a quantity on `source` can be shown over `target`: it has the same direction (`quantityMap` exists). */
export function quantityMappable(target: VolumeGeometry, source: VolumeGeometry): boolean {
  return quantityMap(target, source) !== null;
}
