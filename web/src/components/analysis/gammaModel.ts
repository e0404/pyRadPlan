/** Pure helpers of the gamma tab (Qt `gui/widgets/analysis/_gamma.py`). */
import type { GammaAnalysis, GammaParams } from "../../api/protocol/viewer";
import { LUT_SIZE, registerColormap } from "../../renderer/colormaps";
import type { Plane, PlaneConvention, VolumeGeometry } from "../../renderer/geometry";
import { sliceLayout } from "../../renderer/geometry";

export const GAMMA_COLORMAP = "gamma";
/** Red (evaluated higher) - white - blue (evaluated lower), centred on 0. */
export const DIFF_COLORMAP = "bwr";
export const GAMMA_RANGE: [number, number] = [0, 2];
export const GAMMA_OPACITY = 0.8;
export const ALL_REGION = "All evaluated voxels";

/** Qt `GAMMA_COLORMAP` over [0, 2]: navy to white for passing voxels, yellow to red above 1. */
const GAMMA_STOPS: [number, [number, number, number]][] = [
  [0, [25, 25, 112]],
  [0.5, [255, 255, 255]],
  [0.5 + 1e-6, [255, 240, 0]],
  [0.75, [255, 140, 0]],
  [1, [220, 20, 0]],
];

/** Color of normalized value `t` in [0, 1] (linear between the stops, as `pg.ColorMap`). */
export function gammaColor(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  for (let k = 1; k < GAMMA_STOPS.length; k++) {
    const [p1, c1] = GAMMA_STOPS[k];
    if (x <= p1) {
      const [p0, c0] = GAMMA_STOPS[k - 1];
      const f = p1 > p0 ? (x - p0) / (p1 - p0) : 0;
      return [0, 1, 2].map((i) => Math.round(c0[i] + f * (c1[i] - c0[i]))) as [number, number, number];
    }
  }
  return GAMMA_STOPS[GAMMA_STOPS.length - 1][1];
}

export function gammaLut(): Uint8Array {
  const lut = new Uint8Array(LUT_SIZE * 3);
  for (let i = 0; i < LUT_SIZE; i++) lut.set(gammaColor((i + 0.5) / LUT_SIZE), 3 * i);
  return lut;
}

registerColormap(GAMMA_COLORMAP, gammaLut());

export type Normalization = "global" | "local";
export type NormMode = "max" | "custom";

/** Every control the result depends on (Qt `_tracked_fields`). */
export interface GammaSettings {
  reference: string | null;
  evaluated: string | null;
  dta: number;
  doseDiff: number;
  threshold: number;
  normalization: Normalization;
  normMode: NormMode;
  normDose: number;
  interpFraction: number;
}

/**
 * Search step DTA / 3 instead of the library's DTA / 10: the browser computes single-threaded
 * and the finer step takes about ten times longer (TG119 on the CT grid natively: 7 s vs 69 s).
 */
export const WEB_INTERP_FRACTION = 3;

export const DEFAULT_SETTINGS: Omit<GammaSettings, "reference" | "evaluated"> = {
  dta: 3,
  doseDiff: 3,
  threshold: 10,
  normalization: "global",
  normMode: "max",
  normDose: 1,
  interpFraction: WEB_INTERP_FRACTION,
};

export function requestParams(s: GammaSettings, names?: number[]): GammaParams | null {
  if (!s.reference || !s.evaluated) return null;
  return {
    reference: s.reference,
    evaluated: s.evaluated,
    dta: s.dta,
    dose_diff: s.doseDiff,
    threshold: s.threshold,
    local: s.normalization === "local",
    normalization_dose: s.normMode === "custom" ? s.normDose : null,
    interp_fraction: s.interpFraction,
    ...(names ? { names } : {}),
  };
}

/** Controls that differ from the settings the shown result was computed with (orange frames). */
export function changedSettings(current: GammaSettings, computed: GammaSettings | null): Set<keyof GammaSettings> {
  const changed = new Set<keyof GammaSettings>();
  if (!computed) return changed;
  for (const key of Object.keys(current) as (keyof GammaSettings)[]) {
    if (key === "normDose" && current.normMode !== "custom" && computed.normMode !== "custom") continue;
    if (current[key] !== computed[key]) changed.add(key);
  }
  return changed;
}

/** Settings of a received result, so that a result computed elsewhere sets the controls. */
export function settingsOf(result: GammaAnalysis, previous: GammaSettings): GammaSettings {
  const c = result.criteria;
  return {
    reference: result.reference,
    evaluated: result.evaluated,
    dta: c.dta,
    doseDiff: c.dose_diff,
    threshold: c.threshold,
    normalization: c.local ? "local" : "global",
    normMode: c.custom_normalization ? "custom" : "max",
    normDose: c.custom_normalization && c.normalization_dose !== null ? c.normalization_dose : previous.normDose,
    interpFraction: c.interp_fraction,
  };
}

/** Evaluated minus reference, NaN (transparent) where both are zero. */
export function doseDifference(reference: ArrayLike<number>, evaluated: ArrayLike<number>): Float32Array {
  const out = new Float32Array(reference.length);
  for (let i = 0; i < out.length; i++) {
    const r = reference[i];
    const e = evaluated[i];
    out[i] = r === 0 && e === 0 ? NaN : e - r;
  }
  return out;
}

/** Window centred on 0 that holds every finite value (`[-1, 1]` without one). */
export function symmetricWindow(values: ArrayLike<number>): [number, number] {
  let limit = 0;
  for (let i = 0; i < values.length; i++) {
    const a = Math.abs(values[i]);
    if (a > limit && Number.isFinite(a)) limit = a;
  }
  return limit > 0 ? [-limit, limit] : [-1, 1];
}

/**
 * Gamma map or dose difference for display: the slice shader draws zero as transparent, but a
 * gamma or difference of 0 is perfect agreement, so zeros are nudged to a tiny positive value
 * (the same LUT entry; float32 and GPUs flush denormals to zero, so not the smallest float).
 * Voxels not to be drawn are NaN.
 */
export const DISPLAY_ZERO = 1e-6;

export function displayGamma(gamma: Float32Array): Float32Array {
  const out = Float32Array.from(gamma);
  for (let i = 0; i < out.length; i++) if (out[i] === 0) out[i] = DISPLAY_ZERO;
  return out;
}

/** Slice of `plane` with the most evaluated (finite) voxels; `null` without any. */
export function busiestSlice(gamma: ArrayLike<number>, geom: VolumeGeometry, plane: Plane, convention?: PlaneConvention): number | null {
  const layout = sliceLayout(geom, plane, convention);
  const [nz, ny, nx] = geom.shape;
  const counts = new Array<number>(layout.count).fill(0);
  const axis = layout.axes.slice;
  let i = 0;
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let c = 0; c < nx; c++, i++) {
        if (Number.isFinite(gamma[i])) counts[axis === 0 ? c : axis === 1 ? j : k]++;
      }
    }
  }
  let best = -1;
  let bestCount = 0;
  counts.forEach((n, s) => {
    if (n > bestCount) {
      best = s;
      bestCount = n;
    }
  });
  return best < 0 ? null : best;
}

export function formatRate(rate: number | null | undefined): string {
  return rate === null || rate === undefined || Number.isNaN(rate) ? "–" : `${rate.toFixed(1)} %`;
}

/** Table cells of a region: pass rate, mean and max gamma ("≥" when capped), voxels. */
export function regionCells(region: GammaAnalysis["regions"][number] | undefined): string[] {
  if (!region) return ["–", "–", "–", "–"];
  if (!region.voxels || region.mean === null || region.max === null) return ["–", "–", "–", "0"];
  const prefix = region.capped ? "≥ " : "";
  return [formatRate(region.pass_rate), `${prefix}${region.mean.toFixed(3)}`, `${prefix}${region.max.toFixed(3)}`, String(region.voxels)];
}

/** Region identifier of the table: `"all"` or the structure's position. */
export function regionId(index: number | null): string {
  return index === null ? "all" : String(index);
}

/** Reference maximum label of the normalization choice, e.g. "Reference max (2 Gy)". */
export function referenceMaxLabel(peak: number | null, unit: string): string {
  if (peak === null || !(peak > 0)) return "Reference max";
  return `Reference max (${+peak.toPrecision(3)}${unit ? ` ${unit}` : ""})`;
}

/** Step of the custom dose: about 1 % of the maximum, rounded to a power of ten. */
export function normDoseStep(peak: number | null): number {
  return peak !== null && peak > 0 ? 10 ** Math.floor(Math.log10(peak / 100)) : 0.01;
}

/** Status lines under the pass rate (Qt `_update_status`). */
export function statusLines(result: GammaAnalysis | null, stale: boolean, error: string | null): string[] {
  if (error) return [error];
  if (stale) return ["Settings changed; press Compute to update."];
  if (!result) return ["Choose the distributions and criteria, then Compute."];
  const lines = [`γ ≤ 1 for ${result.criteria_label}.`];
  const norm = result.criteria.normalization_dose;
  if (result.criteria.custom_normalization && norm !== null) lines.push(`Relative to ${norm}${result.unit ? ` ${result.unit}` : ""}.`);
  for (const w of result.warnings) lines.push(`Warning: ${w}`);
  return lines;
}
