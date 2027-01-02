import { describe, expect, it } from "vitest";
import { BackendError } from "../src/api/backend";
import { gammaRegion, mockGammaMap } from "../src/api/mock/gamma";
import { MockBackend } from "../src/api/mock/mockBackend";
import type { Grid } from "../src/api/protocol";
import type { GammaAnalysis } from "../src/api/protocol/viewer";
import { colormapRGB } from "../src/renderer/colormaps";
import {
  DEFAULT_SETTINGS,
  DISPLAY_ZERO,
  GAMMA_COLORMAP,
  WEB_INTERP_FRACTION,
  busiestSlice,
  changedSettings,
  displayGamma,
  doseDifference,
  gammaColor,
  referenceMaxLabel,
  regionCells,
  sortRegions,
  requestParams,
  statusLines,
  symmetricWindow,
  type GammaSettings,
} from "../src/components/analysis/gammaModel";

const SETTINGS: GammaSettings = { ...DEFAULT_SETTINGS, reference: "physical_dose", evaluated: "physical_dose_beam 0" };
const GRID: Grid = { shape: [2, 3, 4], spacing: [1, 1, 1], origin: [0, 0, 0], direction: [1, 0, 0, 0, 1, 0, 0, 0, 1] };

describe("gamma model", () => {
  it("starts the browser with the coarser search step", () => {
    expect(WEB_INTERP_FRACTION).toBe(3);
    expect(requestParams(SETTINGS)).toEqual({
      reference: "physical_dose",
      evaluated: "physical_dose_beam 0",
      dta: 3,
      dose_diff: 3,
      threshold: 10,
      local: false,
      normalization_dose: null,
      interp_fraction: 3,
    });
    expect(requestParams({ ...SETTINGS, evaluated: null })).toBeNull();
    expect(requestParams({ ...SETTINGS, normMode: "custom", normDose: 2 })?.normalization_dose).toBe(2);
  });

  it("uses the Qt gamma colours: navy to white below 1, yellow to red above", () => {
    expect(gammaColor(0)).toEqual([25, 25, 112]);
    expect(gammaColor(0.5)).toEqual([255, 255, 255]);
    const [r, g, b] = gammaColor(0.51);
    expect([r, b]).toEqual([255, 0]);
    expect(g).toBeGreaterThan(140);
    expect(g).toBeLessThanOrEqual(240);
    expect(gammaColor(1)).toEqual([220, 20, 0]);
    const lut = colormapRGB(GAMMA_COLORMAP);
    expect([...lut.slice(0, 3)]).toEqual(gammaColor(0.5 / 256));
    expect([...lut.slice(-3)]).toEqual(gammaColor(255.5 / 256));
  });

  it("marks the controls changed since the last computation", () => {
    expect(changedSettings(SETTINGS, null).size).toBe(0);
    expect([...changedSettings({ ...SETTINGS, dta: 2, normalization: "local" }, SETTINGS)]).toEqual(["dta", "normalization"]);
    // The custom dose only counts while a custom normalization is chosen.
    expect(changedSettings({ ...SETTINGS, normDose: 5 }, SETTINGS).size).toBe(0);
    expect([...changedSettings({ ...SETTINGS, normMode: "custom", normDose: 5 }, SETTINGS)]).toEqual(["normMode", "normDose"]);
  });

  it("computes the dose difference and its symmetric window", () => {
    const diff = doseDifference([0, 1, 2, 0], [0, 1.5, 1, 3]);
    expect(Number.isNaN(diff[0])).toBe(true);
    expect([...diff.slice(1)]).toEqual([0.5, -1, 3]);
    expect(symmetricWindow(diff)).toEqual([-3, 3]);
    expect(symmetricWindow([NaN, 0])).toEqual([-1, 1]);
  });

  it("keeps a gamma of zero visible", () => {
    const shown = displayGamma(new Float32Array([0, NaN, 1.5]));
    expect(shown[0]).toBeCloseTo(DISPLAY_ZERO);
    expect(shown[0]).toBeGreaterThan(0);
    expect(Number.isNaN(shown[1])).toBe(true);
  });

  it("finds the slice with the most evaluated voxels", () => {
    const gamma = new Float32Array(24).fill(NaN);
    gamma[12 + 5] = 1;
    gamma[12 + 6] = 1;
    expect(busiestSlice(gamma, GRID, "axial")).toBe(1);
    expect(busiestSlice(new Float32Array(24).fill(NaN), GRID, "axial")).toBeNull();
  });

  it("formats the table and the status like Qt", () => {
    expect(regionCells({ index: null, name: "x", color: null, pass_rate: 97.25, mean: 0.4, max: 2, capped: true, voxels: 10, histogram: [] })).toEqual([
      "97.3 %",
      "≥ 0.400",
      "≥ 2.000",
      "10",
    ]);
    expect(regionCells({ index: 1, name: "x", color: null, pass_rate: null, mean: null, max: null, capped: false, voxels: 0, histogram: [] })).toEqual(["–", "–", "–", "0"]);
    expect(referenceMaxLabel(2.04567, "Gy")).toBe("Reference max (2.05 Gy)");
    expect(referenceMaxLabel(null, "Gy")).toBe("Reference max");
    expect(statusLines(null, false, null)).toEqual(["Choose the distributions and criteria, then Compute."]);
    expect(statusLines(null, true, null)).toEqual(["Settings changed; press Compute to update."]);
  });
});

describe("mock gamma", () => {
  it("is zero for identical doses and positive where they differ", () => {
    const ref = new Float32Array(24).fill(1);
    const { gamma, norm } = mockGammaMap(ref, ref, GRID, { dta: 3, dose_diff: 3, threshold: 10, local: false, normalization_dose: null, interp_fraction: 3 });
    expect(norm).toBe(1);
    expect([...gamma].every((g) => g === 0)).toBe(true);
    const shifted = Float32Array.from(ref, (v) => v * 1.06);
    const worse = mockGammaMap(ref, shifted, GRID, { dta: 3, dose_diff: 3, threshold: 10, local: false, normalization_dose: null, interp_fraction: 3 });
    expect(worse.gamma[0]).toBeCloseTo(2, 5);
    const region = gammaRegion(worse.gamma, null, 2, [0, 1, 2, 3].map((x) => x * 0.05));
    expect(region.pass_rate).toBe(0);
  });
});

describe("mock backend, analysis.gamma", () => {
  async function optimized() {
    const backend = new MockBackend({ speed: 0 });
    await backend.ready();
    const { session } = await backend.request("session.create", {});
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("plan.set", { gantry_angles: [0, 120, 240], couch_angles: [0, 0, 0], bixel_width: 5 }, session);
    await backend.request("workflow.calc_dose_influence", {}, session);
    await backend.request("workflow.optimize", { max_iter: 5 }, session);
    return { backend, session };
  }

  it("lists the structures alphabetically ignoring case after all voxels", () => {
    const regions = [
      { index: 0, name: "ptv" },
      { index: null, name: "All evaluated voxels" },
      { index: 1, name: "Bladder" },
      { index: 2, name: "body" },
      { index: 3, name: "Aorta" },
    ];
    expect(sortRegions(regions).map((r) => r.name)).toEqual(["All evaluated voxels", "Aorta", "Bladder", "body", "ptv"]);
  });

  it("compares two quantities and reports each structure", async () => {
    const { backend, session } = await optimized();
    expect((await backend.request("app.info", {})).methods).toContain("analysis.gamma");
    const same = (await backend.request("analysis.gamma", { reference: "physical_dose", evaluated: "physical_dose", interp_fraction: 3 }, session)) as GammaAnalysis;
    expect(same.regions[0].pass_rate).toBe(100);
    expect(same.criteria_label).toBe("3 % / 3 mm (global, 10 % threshold)");
    expect(same.gamma.data.shape).toEqual(same.gamma.grid.shape);
    expect(same.regions.slice(1).map((r) => r.index)).toEqual(same.regions.slice(1).map((_, i) => i));
    expect(same.histogram_edges).toHaveLength(41);
    expect(same.regions[0].histogram[0]).toBeCloseTo(100);

    const beam = (await backend.request("analysis.gamma", { reference: "physical_dose", evaluated: "physical_dose_beam 0", local: true, normalization_dose: 1 }, session)) as GammaAnalysis;
    expect(beam.regions[0].pass_rate!).toBeLessThan(100);
    expect(beam.criteria).toMatchObject({ local: true, custom_normalization: true, normalization_dose: 1, interp_fraction: 10 });
  });

  it("refuses invalid criteria and unknown quantities", async () => {
    const { backend, session } = await optimized();
    const bad = (await backend.request("analysis.gamma", { reference: "physical_dose", evaluated: "physical_dose", dta: 0 }, session).catch((e: unknown) => e)) as BackendError;
    expect(bad).toBeInstanceOf(BackendError);
    expect(bad.type).toBe("ValueError");
    const unknown = (await backend.request("analysis.gamma", { reference: "nope", evaluated: "physical_dose" }, session).catch((e: unknown) => e)) as BackendError;
    expect(unknown.type).toBe("KeyError");
  });
});
