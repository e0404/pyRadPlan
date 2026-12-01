/**
 * Mock `analysis.gamma` (amendment 31): the gamma index searched on the grid points within
 * `max_gamma * dta`, without the sub-voxel interpolation of `pyRadPlan.analysis.gamma_index`,
 * and the region statistics and histograms of `pyRadPlan.app._analysis`.
 */
import type { Grid } from "../protocol";
import type { GammaCriteria, GammaRegion } from "../protocol/viewer";
import { MethodError } from "./mockBackend";

export const GAMMA_DEFAULTS = { dta: 3, dose_diff: 3, threshold: 10, max_gamma: 2, interp_fraction: 10 };
export const GAMMA_HIST_BIN_WIDTH = 0.05;
export const GAMMA_ALL_REGION = "All evaluated voxels";

export interface MockGammaInput {
  dta: number;
  dose_diff: number;
  threshold: number;
  local: boolean;
  normalization_dose: number | null;
  interp_fraction: number;
}

/** Validate the request like `gamma_index` (ValueError) and fill in the defaults. */
export function gammaInput(params: Record<string, unknown>): MockGammaInput {
  const num = (key: keyof typeof GAMMA_DEFAULTS) => (params[key] === undefined || params[key] === null ? GAMMA_DEFAULTS[key] : Number(params[key]));
  const input = {
    dta: num("dta"),
    dose_diff: num("dose_diff"),
    threshold: num("threshold"),
    local: Boolean(params.local),
    normalization_dose: params.normalization_dose === undefined || params.normalization_dose === null ? null : Number(params.normalization_dose),
    interp_fraction: num("interp_fraction"),
  };
  if (!(input.dta > 0 && input.dose_diff > 0 && input.interp_fraction > 0)) {
    throw new MethodError("ValueError", "DTA, dose difference, max_gamma and interp_fraction must be positive.");
  }
  if (!(input.threshold >= 0)) throw new MethodError("ValueError", `The threshold must not be negative, got ${input.threshold}.`);
  if (input.normalization_dose !== null && !(Number.isFinite(input.normalization_dose) && input.normalization_dose > 0)) {
    throw new MethodError("ValueError", `The normalization dose must be positive, got ${input.normalization_dose}.`);
  }
  return input;
}

/** Gamma map (NaN where not evaluated) and the normalization dose used. */
export function mockGammaMap(reference: Float32Array, evaluated: Float32Array, grid: Grid, input: MockGammaInput): { gamma: Float32Array; norm: number } {
  const [nz, ny, nx] = grid.shape;
  const [sx, sy, sz] = grid.spacing;
  let peak = 0;
  for (const v of reference) if (v > peak) peak = v;
  const norm = input.normalization_dose ?? peak;
  const gamma = new Float32Array(reference.length).fill(NaN);
  if (!(norm > 0)) return { gamma, norm };

  const radius = GAMMA_DEFAULTS.max_gamma * input.dta;
  const reach = [Math.floor(radius / sz), Math.floor(radius / sy), Math.floor(radius / sx)];
  const offsets: { dz: number; dy: number; dx: number; term: number }[] = [];
  for (let dz = -reach[0]; dz <= reach[0]; dz++) {
    for (let dy = -reach[1]; dy <= reach[1]; dy++) {
      for (let dx = -reach[2]; dx <= reach[2]; dx++) {
        const d2 = (dz * sz) ** 2 + (dy * sy) ** 2 + (dx * sx) ** 2;
        if (d2 <= radius * radius) offsets.push({ dz, dy, dx, term: d2 / input.dta ** 2 });
      }
    }
  }
  offsets.sort((a, b) => a.term - b.term);

  const cutoff = (input.threshold / 100) * norm;
  let i = 0;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, i++) {
        const r = reference[i];
        if (!(r >= cutoff)) continue;
        const tolerance = (input.dose_diff / 100) * (input.local ? r : norm);
        if (!(tolerance > 0)) continue;
        let best = Infinity;
        for (const o of offsets) {
          if (o.term >= best) break;
          const zz = z + o.dz;
          const yy = y + o.dy;
          const xx = x + o.dx;
          if (zz < 0 || yy < 0 || xx < 0 || zz >= nz || yy >= ny || xx >= nx) continue;
          const diff = (evaluated[(zz * ny + yy) * nx + xx] - r) / tolerance;
          const g2 = o.term + diff * diff;
          if (g2 < best) best = g2;
        }
        gamma[i] = Math.sqrt(best);
      }
    }
  }
  return { gamma, norm };
}

export function gammaHistogramEdges(maxGamma: number): number[] {
  const top = Math.max(maxGamma, 2);
  const count = Math.round(top / GAMMA_HIST_BIN_WIDTH);
  return Array.from({ length: count + 1 }, (_, k) => k * GAMMA_HIST_BIN_WIDTH);
}

/** `gamma_region_stats` and `gamma_histogram` of the voxels in `mask` (all without one). */
export function gammaRegion(gamma: Float32Array, mask: Uint8Array | null, maxGamma: number, edges: number[]): Omit<GammaRegion, "index" | "name" | "color"> {
  const bins = new Array<number>(edges.length - 1).fill(0);
  let count = 0;
  let passed = 0;
  let sum = 0;
  let max = 0;
  let capped = false;
  for (let i = 0; i < gamma.length; i++) {
    const g = gamma[i];
    if (Number.isNaN(g) || (mask && !mask[i])) continue;
    count++;
    if (g <= 1) passed++;
    if (g > maxGamma) capped = true;
    const c = Math.min(g, maxGamma);
    sum += c;
    if (c > max) max = c;
    bins[Math.min(bins.length - 1, Math.max(0, Math.floor(g / GAMMA_HIST_BIN_WIDTH)))]++;
  }
  if (!count) return { pass_rate: null, mean: null, max: null, capped: false, voxels: 0, histogram: bins };
  return {
    pass_rate: (100 * passed) / count,
    mean: sum / count,
    max,
    capped,
    voxels: count,
    histogram: bins.map((b) => (100 * b) / count),
  };
}

export function criteriaLabel(c: Pick<GammaCriteria, "dta" | "dose_diff" | "threshold" | "local">): string {
  const g = (v: number) => String(+v.toPrecision(6));
  return `${g(c.dose_diff)} % / ${g(c.dta)} mm (${c.local ? "local" : "global"}, ${g(c.threshold)} % threshold)`;
}
