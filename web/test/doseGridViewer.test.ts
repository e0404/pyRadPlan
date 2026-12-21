import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Volume } from "../src/api";
import { MockBackend } from "../src/api/mock/mockBackend";
import { mockDoseGrid } from "../src/api/mock/viewer";
import { gridLabel, fetchDvhSets } from "../src/components/analysis/AnalysisWindow";
import { DoseGridToggle } from "../src/components/VisualizationWidget";
import { doseGridSwitch, quantityInterpolation } from "../src/components/viewerModel";
import { sameGrid } from "../src/renderer/quantityGrid";
import { connect, useApp } from "../src/store/appStore";
import { MAX_HELD_QUANTITIES, selectQuantity, syncViews } from "../src/store/revisions";

// SliceViewer registers its store handles on `window` when imported; the node environment has none.
vi.hoisted(() => {
  (globalThis as { window?: unknown }).window ??= globalThis;
});

interface Recorded {
  method: string;
  params: Record<string, unknown>;
  bytes: number;
}

/** A connected mock session with a plan result; every request and the bytes of every volume are recorded. */
async function ready(plan: Record<string, unknown> = {}, speed = 0) {
  const backend = new MockBackend({ speed });
  const requests: Recorded[] = [];
  const original = backend.request.bind(backend) as (m: string, p: unknown, s?: string) => Promise<unknown>;
  (backend as { request: unknown }).request = async (method: string, params: Record<string, unknown>, session?: string) => {
    const result = await original(method, params, session);
    const data = (result as Volume | undefined)?.data?.data;
    requests.push({ method, params, bytes: method === "view.volume" && data ? data.byteLength : 0 });
    return result;
  };
  await connect(backend);
  const session = useApp.getState().session!;
  await backend.request("data.load_phantom", { name: "TG119" }, session);
  await backend.request("plan.set", { gantry_angles: [0, 120, 240], couch_angles: [0, 0, 0], ...plan }, session);
  await backend.request("workflow.run_all", {}, session);
  useApp.setState({ state: await backend.request("session.state", {}, session) });
  await syncViews();
  await resetViews();
  requests.length = 0;
  await syncViews("all");
  return { backend, session, requests };
}

/** Forget what the store holds, so the next sync fetches everything it needs. */
function resetViews() {
  useApp.setState({ ct: null, maskSet: null, quantities: {}, loadingQuantity: null });
  return Promise.resolve();
}

const volumeRequests = (requests: Recorded[]) => requests.filter((r) => r.method === "view.volume");

describe("sync of the quantities on their stored grid", () => {
  beforeEach(() => {
    useApp.setState({ ct: null, maskSet: null, quantities: {}, state: null, loadingQuantity: null });
  });

  it("fetches the CT and only the shown quantity, the latter on its stored grid", async () => {
    const { requests } = await ready({ radiation_mode: "protons", machine: "Generic" });
    const state = useApp.getState();
    // Protons give two full quantities; the result also has per-beam components.
    expect(state.state!.quantities.length).toBeGreaterThan(1);
    expect(Object.keys(state.quantities)).toEqual([state.viewer.activeQuantity]);
    const volumes = volumeRequests(requests);
    expect(volumes.map((r) => r.params.name)).toEqual(["ct", state.viewer.activeQuantity]);
    expect(volumes[0].params.grid).toBeUndefined();
    expect(volumes[1].params.grid).toBe("stored");
    const quantity = state.quantities[state.viewer.activeQuantity!];
    expect(quantity.grid).toEqual(mockDoseGrid(state.ct!.grid));
    expect(sameGrid(quantity.grid, state.ct!.grid)).toBe(false);
    expect(quantity.data.data.length).toBeLessThan(state.ct!.data.data.length / 4);
  });

  it("fetches another quantity when it is selected, with a loading state, and holds it", async () => {
    const { requests } = await ready({ radiation_mode: "protons", machine: "Generic" });
    const other = useApp.getState().state!.quantities.find((k) => k !== useApp.getState().viewer.activeQuantity)!;
    requests.length = 0;
    const done = selectQuantity(other);
    expect(useApp.getState().loadingQuantity).toBe(other);
    // The shown quantity stays until the new one is there.
    expect(useApp.getState().viewer.activeQuantity).not.toBe(other);
    await done;
    expect(useApp.getState().loadingQuantity).toBeNull();
    expect(useApp.getState().viewer.activeQuantity).toBe(other);
    expect(volumeRequests(requests).map((r) => [r.params.name, r.params.grid])).toEqual([[other, "stored"]]);
    // A second selection of a held quantity is free.
    requests.length = 0;
    await selectQuantity(other);
    expect(volumeRequests(requests)).toEqual([]);
  });

  it("shows only the last of several selections made while one is fetched", async () => {
    await ready({ gantry_angles: [0, 120, 240], couch_angles: [0, 0, 0] });
    const first = selectQuantity("physical_dose_beam 0");
    await selectQuantity("physical_dose_beam 1");
    await first;
    expect(useApp.getState().viewer.activeQuantity).toBe("physical_dose_beam 1");
    expect(useApp.getState().loadingQuantity).toBeNull();
  });

  it("keeps a bounded number of quantities, never the shown one", async () => {
    const angles = Array.from({ length: 12 }, (_, i) => i * 30);
    await ready({ gantry_angles: angles, couch_angles: angles.map(() => 0) });
    for (let i = 0; i < 12; i++) await selectQuantity(`physical_dose_beam ${i}`);
    const held = Object.keys(useApp.getState().quantities);
    expect(held.length).toBe(MAX_HELD_QUANTITIES);
    expect(held).toContain("physical_dose_beam 11");
    expect(held).not.toContain("physical_dose_beam 0");
    expect(useApp.getState().appliedRevisions.volumes["physical_dose_beam 0"]).toBeUndefined();
    // An evicted quantity is fetched again when it is shown again.
    await selectQuantity("physical_dose_beam 0");
    expect(useApp.getState().quantities["physical_dose_beam 0"]).toBeDefined();
  });

  it("requests the CT grid for a stored grid the viewer cannot map onto the CT", async () => {
    const backend = new MockBackend({ speed: 0 });
    const original = backend.request.bind(backend) as (m: string, p: Record<string, unknown>, s?: string) => Promise<unknown>;
    const calls: Array<Record<string, unknown>> = [];
    (backend as { request: unknown }).request = async (method: string, params: Record<string, unknown>, session?: string) => {
      const result = await original(method, params, session);
      if (method === "view.volume" && params.grid === "stored") {
        calls.push(params);
        // A rotated stored grid.
        const volume = result as Volume;
        return { ...volume, grid: { ...volume.grid, direction: [0, -1, 0, 1, 0, 0, 0, 0, 1] } };
      }
      if (method === "view.volume") calls.push(params);
      return result;
    };
    await connect(backend);
    const session = useApp.getState().session!;
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    useApp.setState({ state: await backend.request("session.state", {}, session) });
    await syncViews();
    await resetViews();
    calls.length = 0;
    await syncViews("all");
    const key = useApp.getState().viewer.activeQuantity!;
    expect(calls.filter((p) => p.name === key).map((p) => p.grid)).toEqual(["stored", "ct"]);
    expect(sameGrid(useApp.getState().quantities[key].grid, useApp.getState().ct!.grid)).toBe(true);
  });

  it("holds quantities on the CT grid for results stored there, and a stored result is smaller than its CT cube", async () => {
    const { backend, session } = await ready();
    const key = useApp.getState().viewer.activeQuantity!;
    const stored = useApp.getState().quantities[key];
    const onCt = (await backend.request("view.volume", { name: key }, session)) as Volume;
    expect(onCt.data.data.byteLength).toBeGreaterThan(4 * stored.data.data.byteLength);
    expect(doseGridSwitch(useApp.getState().ct, stored).available).toBe(true);
    expect(doseGridSwitch(useApp.getState().ct, onCt).available).toBe(false);
  });

  it("transfers a fraction of the bytes the CT-grid cubes of every quantity took", async () => {
    const { backend, session, requests } = await ready({ radiation_mode: "protons", machine: "Generic" });
    const after = volumeRequests(requests).filter((r) => r.params.name !== "ct");
    const afterBytes = after.reduce((sum, r) => sum + r.bytes, 0);
    // Before: the CT-grid cube of every full quantity was fetched eagerly.
    let before = 0;
    for (const key of useApp.getState().state!.quantities) {
      before += ((await backend.request("view.volume", { name: key }, session)) as Volume).data.data.byteLength;
    }
    expect(after).toHaveLength(1);
    expect(before / afterBytes).toBeGreaterThan(useApp.getState().state!.quantities.length * 6);
  });
});

describe("result grid setting", () => {
  afterEach(async () => {
    const backend = useApp.getState().backend!;
    await backend.request("app.settings_set", { section: "general", values: { result_grid: "dose_grid" } });
  });

  it("stores a result on the CT grid with result_grid ct_grid", async () => {
    const backend = new MockBackend({ speed: 0 });
    await connect(backend);
    await backend.request("app.settings_set", { section: "general", values: { result_grid: "ct_grid" } });
    const session = useApp.getState().session!;
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    useApp.setState({ ct: null, quantities: {}, state: await backend.request("session.state", {}, session) });
    await syncViews();
    const { ct, quantities, viewer } = useApp.getState();
    const quantity = quantities[viewer.activeQuantity!];
    expect(sameGrid(quantity.grid, ct!.grid)).toBe(true);
    expect(doseGridSwitch(ct, quantity)).toMatchObject({ available: false });
    expect(doseGridSwitch(ct, quantity).reason).toMatch(/stored on the CT grid/);
  });
});

describe("Dose grid voxels switch", () => {
  const grid = { shape: [4, 4, 4] as [number, number, number], spacing: [1, 1, 1] as [number, number, number], origin: [0, 0, 0] as [number, number, number] };
  const volume = (spacing: number): Volume => ({
    name: "physical_dose",
    unit: "Gy",
    data: { dtype: "float32", shape: [4, 4, 4], data: new Float32Array(64) },
    grid: { ...grid, spacing: [spacing, spacing, spacing] },
    range: [0, 1],
  });

  it("applies to a quantity on another grid than the CT only", () => {
    const ct = volume(1);
    expect(doseGridSwitch(ct, volume(3))).toEqual({ available: true, reason: expect.stringContaining("blocks of its own (dose grid)") });
    expect(doseGridSwitch(ct, volume(1))).toEqual({ available: false, reason: expect.stringContaining("stored on the CT grid") });
    expect(doseGridSwitch(ct, null)).toEqual({ available: false, reason: "No result to show" });
    expect(doseGridSwitch(null, volume(3))).toMatchObject({ available: false });
  });

  it("chooses the interpolation of the shown quantity", () => {
    expect(quantityInterpolation({ doseGridVoxels: false })).toBe("linear");
    expect(quantityInterpolation({ doseGridVoxels: true })).toBe("nearest");
  });

  it("renders disabled with the reason as tooltip, keeping the choice", () => {
    const off = renderToStaticMarkup(
      createElement(DoseGridToggle, { available: false, reason: "stored on the CT grid:\nnothing to show", checked: true, onChange: () => {} }),
    );
    expect(off).toContain("disabled");
    expect(off).toContain("checked");
    expect(off).toContain('data-testid="toggle-dose-grid"');
    expect(off).toContain("stored on the CT grid:");
    expect(off).toContain("Dose grid voxels");
    const on = renderToStaticMarkup(
      createElement(DoseGridToggle, { available: true, reason: "blocks", checked: false, onChange: () => {} }),
    );
    expect(on).not.toContain("disabled");
    expect(on).not.toContain("checked");
  });
});

describe("analysis on the dose grid", () => {
  it("requests the grid and reports the one used, falling back to the CT grid", async () => {
    const backend = new MockBackend({ speed: 0 });
    const original = backend.request.bind(backend) as (m: string, p: Record<string, unknown>, s?: string) => Promise<unknown>;
    const params: Array<Record<string, unknown>> = [];
    (backend as { request: unknown }).request = (method: string, p: Record<string, unknown>, session?: string) => {
      if (method === "analysis.dvh") params.push(p);
      return original(method, p, session);
    };
    await connect(backend);
    const session = useApp.getState().session!;
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    // An imported dose is stored on the CT grid.
    const file = { dtype: "uint8" as const, shape: [4], data: new Uint8Array([1, 2, 3, 4]) };
    await backend.request("data.load_file", { filename: "reference dose.npz", data: file }, session);

    const keys = ["physical_dose", "reference_dose/physical_dose"];
    const onDose = await fetchDvhSets(keys, "dose");
    expect(params.at(-1)).toMatchObject({ keys, grid: "dose" });
    expect(onDose.map((s) => s.grid)).toEqual(["dose", "ct"]);
    const onCt = await fetchDvhSets(keys, "ct");
    expect(params.at(-1)).toMatchObject({ grid: "ct" });
    expect(onCt.map((s) => s.grid)).toEqual(["ct", "ct"]);

    // The dose grid results use the full structures on the coarse grid: another voxel count than on the CT grid.
    const voxels = (sets: typeof onDose) => sets[0].curves.map((c) => c.stats?.max);
    expect(voxels(onDose)).not.toEqual(voxels(onCt));

    const qi = (grid: "ct" | "dose") => backend.request("analysis.qi", { quantity: "physical_dose", grid }, session);
    expect((await qi("dose")).grid).toBe("dose");
    expect((await qi("ct")).grid).toBe("ct");
    await expect(backend.request("analysis.qi", { quantity: "physical_dose", grid: "both" as never }, session)).rejects.toMatchObject({ type: "ValueError" });
  });

  it("says which grid each quantity was analysed on", () => {
    expect(
      gridLabel([
        { role: "Primary", grid: "dose", spacing: [3, 3, 2.5] },
        { role: "Compare", grid: "ct" },
      ]),
    ).toBe("Primary: dose grid (3 x 3 x 2.5 mm)\nCompare: CT grid (the quantity is stored there)");
    expect(gridLabel([{ role: "Primary", grid: "dose", spacing: null }])).toBe("Primary: dose grid");
    expect(gridLabel([{ role: "Primary", grid: undefined }])).toBe("");
  });
});

describe("view.volume of the mock", () => {
  it("sends the CT-grid values by default and the stored grid on request", async () => {
    const backend = new MockBackend({ speed: 0 });
    await backend.ready();
    const { session } = await backend.request("session.create", {});
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    const ct = (await backend.request("view.volume", { name: "ct" }, session)) as Volume;
    const stored = (await backend.request("view.volume", { name: "physical_dose", grid: "stored" }, session)) as Volume;
    const onCt = (await backend.request("view.volume", { name: "physical_dose" }, session)) as Volume;
    const explicit = (await backend.request("view.volume", { name: "physical_dose", grid: "ct" }, session)) as Volume;
    expect(onCt.grid).toEqual(ct.grid);
    expect(explicit.data.data).toEqual(onCt.data.data);
    expect(stored.grid).toEqual(mockDoseGrid(ct.grid));
    expect(stored.data.shape).toEqual(stored.grid.shape);
    expect(stored.range[1]).toBeGreaterThan(0);
    // The CT-grid cube interpolates the stored one, so it cannot exceed it.
    expect(onCt.range[1]!).toBeLessThanOrEqual(stored.range[1]! * 1.0001 + 1e-3);
    expect(onCt.range[1]!).toBeGreaterThan(0.5 * stored.range[1]!);
    // The CT of "stored" is the CT.
    expect(((await backend.request("view.volume", { name: "ct", grid: "stored" }, session)) as Volume).grid).toEqual(ct.grid);
    await expect(backend.request("view.volume", { name: "physical_dose", grid: "both" as never }, session)).rejects.toMatchObject({ type: "ValueError" });
  });
});
