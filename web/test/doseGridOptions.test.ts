import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
// The mock backend module comes first: `mock/io.ts` and `mock/mockBackend.ts` import each other.
import { MockBackend } from "../src/api/mock/mockBackend";
import { ndarray } from "../src/api/codec";
import type { Volume } from "../src/api";
import type { DicomCatalog, ExportKindSpec, VoxelplanCatalog } from "../src/api/protocol/io";
import { mockDoseGrid } from "../src/api/mock/viewer";
import { askImportDicom } from "../src/components/io/DicomImportDialog";
import { askImportVoxelplan } from "../src/components/io/VoxelplanImportDialog";
import { askSaveResult } from "../src/components/io/SaveDialogs";
import { askExportParts, defaultExportSelection, exportOptionEnabled } from "../src/components/io/ExportDialogs";
import { dicomGridOptions, EXPORT_DOSE_GRID_HINT, EXPORT_DOSE_GRID_LABEL, OWN_GRID_HINT } from "../src/components/io/doseGridOptions";
import { useDialogs } from "../src/store/dialogStore";
import { saveResult } from "../src/store/ioActions";
import { connect, useApp } from "../src/store/appStore";

// SliceViewer registers its store handles on `window` when imported; the node environment has none.
vi.hoisted(() => {
  (globalThis as { window?: unknown }).window ??= globalThis;
});

const dicomBytes = () => {
  const bytes = new Uint8Array(200);
  bytes.set([0x44, 0x49, 0x43, 0x4d], 128);
  return bytes;
};

async function newSession() {
  const backend = new MockBackend({ speed: 0 });
  await backend.ready();
  const { session } = await backend.request("session.create", {});
  return { backend, session };
}

/** Scan a folder of a CT series, structure set and dose on the mock. */
async function scanned(withDose = true) {
  const { backend, session } = await newSession();
  const names = ["CT_0001.dcm", "CT_0002.dcm", "RTSTRUCT.dcm", ...(withDose ? ["RTDOSE.dcm"] : [])];
  await backend.request("data.scan_dicom", { files: names.map((name) => ({ name, data: ndarray(dicomBytes(), [200]) })) }, session);
  return { backend, session };
}

const spacingOf = (g: { spacing: number[] }) => g.spacing;

describe("grid options of the DICOM import on the mock", () => {
  it("keeps the dose on its own grid by default: stored on the dose grid, linear on the CT grid", async () => {
    const { backend, session } = await scanned();
    const state = await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: true, dose_file: null }, session);
    expect(state.results?.names).toEqual(["imported"]);
    const ct = (await backend.request("view.volume", { name: "ct" }, session)) as Volume;
    const stored = (await backend.request("view.volume", { name: "imported/physical_dose", grid: "stored" }, session)) as Volume;
    expect(stored.grid).toEqual(mockDoseGrid(ct.grid));
    const onCt = (await backend.request("view.volume", { name: "imported/physical_dose" }, session)) as Volume;
    expect(onCt.grid.shape).toEqual(ct.grid.shape);
    // The plan keeps its dose grid.
    expect(state.plan?.dose_grid_resolution).toEqual([3, 3, 3]);
  });

  it("resamples onto the CT grid without own_grid: the stored grid is the CT grid", async () => {
    const { backend, session } = await scanned();
    await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: true, own_grid: false }, session);
    const ct = (await backend.request("view.volume", { name: "ct" }, session)) as Volume;
    const stored = (await backend.request("view.volume", { name: "imported/physical_dose", grid: "stored" }, session)) as Volume;
    expect(stored.grid).toEqual(ct.grid);
  });

  it("takes the grid of the dose for the plan on request, which outdates the dose influence", async () => {
    const { backend, session } = await newSession();
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    const before = await backend.request("workflow.run_all", {}, session);
    expect(before.has.dij).toBe(true);
    await backend.request("data.scan_dicom", { files: ["CT_0001.dcm", "RTSTRUCT.dcm", "RTDOSE.dcm"].map((name) => ({ name, data: ndarray(dicomBytes(), [200]) })) }, session);
    const state = await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: true, own_grid: true, adopt_dose_grid: true }, session);
    const ct = (await backend.request("view.volume", { name: "ct" }, session)) as Volume;
    // The voxel size of the mock's dose grid, in x, y, z.
    expect(state.plan?.dose_grid_resolution).toEqual(spacingOf(mockDoseGrid(ct.grid)));
    expect(state.plan?.dose_grid_resolution).not.toEqual([3, 3, 3]);
  });

  it("changes nothing of the plan when the dose is on the CT grid or no dose is loaded", async () => {
    const { backend, session } = await scanned();
    let state = await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: true, own_grid: false, adopt_dose_grid: true }, session);
    expect(state.plan?.dose_grid_resolution).toEqual([3, 3, 3]);
    await backend.request("data.scan_dicom", { files: ["CT_0001.dcm", "RTSTRUCT.dcm", "RTDOSE.dcm"].map((name) => ({ name, data: ndarray(dicomBytes(), [200]) })) }, session);
    state = await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: false, adopt_dose_grid: true }, session);
    expect(state.plan?.dose_grid_resolution).toEqual([3, 3, 3]);
    expect(state.results?.names ?? []).toEqual([]);
  });

  it("refuses options that are not booleans", async () => {
    const { backend, session } = await scanned();
    await expect(backend.request("data.import_dicom", { own_grid: "yes" } as never, session)).rejects.toMatchObject({ type: "ValueError" });
    await expect(backend.request("data.import_dicom", { adopt_dose_grid: 1 } as never, session)).rejects.toMatchObject({ type: "ValueError" });
    // The refused import left the scanned folder in place.
    await expect(backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm" }, session)).resolves.toBeDefined();
  });
});

describe("dose grid option of the exports on the mock", () => {
  const spec = (kinds: ExportKindSpec[], kind: string) => kinds.find((k) => k.kind === kind)!;

  async function withResult() {
    const { backend, session } = await newSession();
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    return { backend, session };
  }

  it("offers `dose_grid` (ticked) after the first choice of the DICOM and binary kinds, not for workspaces", async () => {
    const { backend, session } = await withResult();
    const { kinds } = await backend.request("export.options", {}, session);
    const option = { id: "dose_grid", label: "Export doses on the dose grid", type: "bool", value: true };
    expect(spec(kinds, "dicom").options.map((o) => o.id)).toEqual(["structure_format", "dose_grid", "dvh", "anonymize"]);
    expect(spec(kinds, "binary").options.map((o) => o.id)).toEqual(["format", "dose_grid"]);
    expect(spec(kinds, "workspace").options.map((o) => o.id)).toEqual(["format"]);
    for (const kind of ["dicom", "binary"]) {
      const found = spec(kinds, kind).options.find((o) => o.id === "dose_grid");
      expect(found).toMatchObject(option);
      expect(found && "tooltip" in found && found.tooltip).toMatch(/resampled onto the CT grid/);
    }
    expect(defaultExportSelection(spec(kinds, "dicom")).options).toMatchObject({ dose_grid: true });
  });

  it("takes `dose_grid` in the options of export.bundle and refuses other values than booleans", async () => {
    const { backend, session } = await withResult();
    for (const dose_grid of [true, false]) {
      const out = await backend.request("export.bundle", { kind: "dicom", parts: ["doses"], options: { dose_grid } }, session);
      expect(out.files).toContain("RTDOSE_physical_dose.dcm");
    }
    await expect(backend.request("export.bundle", { kind: "dicom", parts: ["doses"], options: { dose_grid: "no" } as never }, session)).rejects.toMatchObject({ type: "ValueError" });
  });

  it("takes `dose_grid` in export.save of a result", async () => {
    const { backend, session } = await withResult();
    for (const dose_grid of [true, false, undefined]) {
      const out = await backend.request("export.save", { object: "result", format: "npz", quantities: ["physical_dose"], ...(dose_grid === undefined ? {} : { dose_grid }) }, session);
      expect(out.filename).toBe("physical_dose.npz");
    }
    await expect(backend.request("export.save", { object: "result", format: "npz", dose_grid: "no" } as never, session)).rejects.toMatchObject({ type: "ValueError" });
  });
});

describe("export dialog", () => {
  it("applies the grid of the doses only with the doses part", () => {
    expect(exportOptionEnabled("dose_grid", { parts: ["ct", "doses"] })).toBe(true);
    expect(exportOptionEnabled("dose_grid", { parts: ["ct", "cst"] })).toBe(false);
    expect(exportOptionEnabled("dvh", { parts: [] })).toBe(true);
    expect(exportOptionEnabled("format", { parts: [] })).toBe(true);
  });
});

/** The element a dialog pushed onto the stack, rendered to markup; the dialog stays open. */
function topMarkup(): string {
  const entry = useDialogs.getState().stack.at(-1);
  expect(entry).toBeDefined();
  return renderToStaticMarkup(entry!.render() as ReactElement);
}

/** The `close` of the view on top of the dialog stack (as the OK button calls it). */
function topClose<T>(): (value: T) => void {
  const entry = useDialogs.getState().stack.at(-1)!;
  return (entry.render() as ReactElement<{ close: (value: T) => void }>).props.close;
}

/** State of the checkbox with the test id in the markup: `null` when there is none. */
function checkbox(markup: string, testId: string): { checked: boolean; disabled: boolean } | null {
  const tag = markup.match(new RegExp(`<input[^>]*data-testid="${testId}"[^>]*>`))?.[0];
  return tag ? { checked: /\schecked(=|\s|\/|>)/.test(tag), disabled: /\sdisabled(=|\s|\/|>)/.test(tag) } : null;
}

describe("dialogs", () => {
  afterEach(() => useDialogs.setState({ stack: [] }));

  const catalog: DicomCatalog = {
    series: [{ series_uid: "1.2.3", description: "CT", num_slices: 10 }],
    structs: [{ file: "RS.dcm", modality: "RTSTRUCT", label: "Plan", structure_names: ["BODY"] }],
    doses: [{ file: "RD.dcm", summation: "PLAN", description: "physical" }],
  };

  it("DICOM import: keeps the dose on its own grid, does not change the dose grid of the plan, both disabled without a dose", async () => {
    const asked = askImportDicom(catalog);
    const markup = topMarkup();
    expect(checkbox(markup, "dicom-own-grid")).toEqual({ checked: true, disabled: false });
    expect(checkbox(markup, "dicom-adopt-grid")).toEqual({ checked: false, disabled: false });
    expect(markup).toContain("Keep dose on its own grid");
    expect(markup).toContain("Use the grid of the dose for the dose calculation");
    expect(markup).toContain(OWN_GRID_HINT.slice(0, 40));
    topClose<null>()(null);
    expect(await asked).toBeNull();

    const without = askImportDicom({ ...catalog, doses: [] });
    const markupWithout = topMarkup();
    expect(checkbox(markupWithout, "dicom-own-grid")).toEqual({ checked: true, disabled: true });
    expect(checkbox(markupWithout, "dicom-adopt-grid")).toEqual({ checked: false, disabled: true });
    topClose<null>()(null);
    await without;
  });

  it("DICOM import: the selection carries adopt_dose_grid only with a dose on its own grid", () => {
    expect(dicomGridOptions({ loadDose: true, ownGrid: true, adopt: true })).toMatchObject({ own_grid: true, adopt_dose_grid: true, ownGridEnabled: true, adoptEnabled: true });
    expect(dicomGridOptions({ loadDose: true, ownGrid: true, adopt: false })).toMatchObject({ adopt_dose_grid: false });
    expect(dicomGridOptions({ loadDose: true, ownGrid: false, adopt: true })).toMatchObject({ own_grid: false, adopt_dose_grid: false, adoptEnabled: false });
    expect(dicomGridOptions({ loadDose: false, ownGrid: true, adopt: true })).toMatchObject({ adopt_dose_grid: false, ownGridEnabled: false, adoptEnabled: false });
  });

  it("Voxelplan import: own grid ticked, the plan's dose grid disabled until a dose is checked", async () => {
    const voxelplan: VoxelplanCatalog = {
      patient: "synth",
      patients: [
        {
          patient: "synth",
          series: [{ series: "000", has_cst: false, has_vdx: true, size: [8, 8, 4], matches_ct: false }],
          plans: [],
          structures: [],
          constraints: [],
          doses: [],
        },
      ],
    };
    const asked = askImportVoxelplan(voxelplan, { budget_bytes: 2 ** 30, basis: "heap", used_bytes: null, capacity_bytes: null, reserve_bytes: null });
    const markup = topMarkup();
    expect(checkbox(markup, "voxelplan-own-grid")).toEqual({ checked: true, disabled: false });
    expect(checkbox(markup, "voxelplan-adopt-grid")).toEqual({ checked: false, disabled: true });
    expect(markup).toContain("Keep dose on its own grid");
    topClose<null>()(null);
    expect(await asked).toBeNull();
  });

  it("Save Result: the dose grid box is ticked", async () => {
    const asked = askSaveResult([{ key: "physical_dose", text: "dose (physical_dose)" }]);
    const markup = topMarkup();
    expect(checkbox(markup, "save-result-dose-grid")).toEqual({ checked: true, disabled: false });
    expect(markup).toContain(EXPORT_DOSE_GRID_LABEL);
    expect(markup).toContain(EXPORT_DOSE_GRID_HINT.slice(0, 40));
    topClose<null>()(null);
    expect(await asked).toBeNull();
  });

  it("Export: the dose grid option is disabled while the doses part is unchecked", async () => {
    const part = (id: string, label: string, on: boolean) => ({ id, label, available: true, reason: null, default: on, locked: false });
    const make = (doses: boolean): ExportKindSpec => ({
      kind: "binary",
      label: "Binary images",
      description: "",
      available: true,
      reason: null,
      parts: [part("ct", "CT image", true), part("doses", "Doses", doses)],
      doses: [{ key: "physical_dose", label: "dose", result: "current" }],
      options: [{ id: "dose_grid", label: "Export doses on the dose grid", type: "bool", value: true }],
    });
    const on = askExportParts(make(true));
    expect(checkbox(topMarkup(), "export-option-dose_grid")).toEqual({ checked: true, disabled: false });
    topClose<null>()(null);
    await on;
    const off = askExportParts(make(false));
    expect(checkbox(topMarkup(), "export-option-dose_grid")).toEqual({ checked: true, disabled: true });
    topClose<null>()(null);
    await off;
  });
});

describe("Save Result sends dose_grid", () => {
  beforeEach(() => {
    useApp.setState({ ct: null, maskSet: null, quantities: {}, state: null, loadingQuantity: null });
    // The download goes through an anchor of the page, which the node environment lacks.
    const anchor = { href: "", download: "", style: { display: "" }, click: () => {}, remove: () => {} };
    vi.stubGlobal("document", { createElement: () => anchor, body: { appendChild: () => {} } });
    vi.stubGlobal("URL", { createObjectURL: () => "blob:fake", revokeObjectURL: () => {} });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    (globalThis as { window?: unknown }).window ??= globalThis;
    useDialogs.setState({ stack: [] });
  });

  async function saved(doseGrid: boolean): Promise<Record<string, unknown>> {
    const backend = new MockBackend({ speed: 0 });
    const original = backend.request.bind(backend) as (m: string, p: Record<string, unknown>, s?: string) => Promise<unknown>;
    const params: Array<Record<string, unknown>> = [];
    (backend as { request: unknown }).request = (method: string, p: Record<string, unknown>, session?: string) => {
      if (method === "export.save") params.push(p);
      return original(method, p, session);
    };
    await connect(backend);
    const session = useApp.getState().session!;
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    useApp.setState({ state: await backend.request("session.state", {}, session) });
    const done = saveResult();
    await vi.waitFor(() => expect(useDialogs.getState().stack.length).toBe(1));
    topClose<{ keys: string[]; doseGrid: boolean }>()({ keys: ["physical_dose"], doseGrid });
    await vi.waitFor(() => expect(useDialogs.getState().stack.length).toBe(1));
    const formats = (useDialogs.getState().stack.at(-1)!.render() as ReactElement<{ formats: Array<{ format: string; available: boolean }> }>).props.formats;
    const format = formats.find((f) => f.available)!;
    topClose<{ format: unknown; basename: string }>()({ format, basename: "dose" });
    await vi.waitFor(() => expect(params.length).toBe(1));
    useDialogs.setState({ stack: [] });
    void done;
    return params[0];
  }

  it("passes the choice of the checkbox to export.save", async () => {
    expect(await saved(true)).toMatchObject({ object: "result", quantities: ["physical_dose"], dose_grid: true });
    expect(await saved(false)).toMatchObject({ object: "result", quantities: ["physical_dose"], dose_grid: false });
  });
});
