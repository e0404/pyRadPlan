import { describe, expect, it } from "vitest";
// The mock backend module comes first: `mock/io.ts` and `mock/mockBackend.ts` import each other.
import { MockBackend } from "../src/api/mock/mockBackend";
import { BackendError } from "../src/api/backend";
import { ndarray } from "../src/api/codec";
import type { AppInfo, BackendEvent, FileResult, SessionState } from "../src/api/protocol";
import type { LicenseDetail, LicenseRow, SettingsResult, VoxelplanFiles } from "../src/api/protocol/io";
import { createIoHandlers, mockCapabilities } from "../src/api/mock/io";
import { crc32, zip } from "../src/api/mock/zip";
import { exportBlockedReason, feature, folderImport, loadAccept, structureFormatOf, unavailableImport } from "../src/components/io/capabilities";
import { defaultDicomSelection, seriesLabel } from "../src/components/io/DicomImportDialog";
import { defaultExportSelection, exportSelectionProblem } from "../src/components/io/ExportDialogs";
import { askFolderKind, folderHasDicom, folderRoute, hasVoxelplanData, isDicomBytes, noFolderDataMessage, supportsVoxelplanFolders, VOXELPLAN_MAX_FILES, loadFile, type VoxelplanProbe } from "../src/store/ioActions";
import { useDialogs } from "../src/store/dialogStore";
import type { ReactElement } from "react";
import { describeDownload, downloadFile, safeFilename, type DownloadEnv } from "../src/components/io/download";
import { buildMenus, canSave, findEntry, type MenuInput } from "../src/components/io/menuModel";
import type { ExampleCase, ExampleDataset } from "../src/api/protocol/io";
import { findSelection, missingCases, sizeText, totalSize } from "../src/components/basedata/DatasetTab";
import { phantomGroups, phantomLabel, phantomTooltip } from "../src/components/io/PhantomDialog";
import { baseNameOf, formatLogLine, sanitizeTag, splashPhase, statusWithFurtherResults, visibleLogs } from "../src/components/io/models";
import { editableValues, orderSections } from "../src/components/settings/model";
import { lockedByUiMode } from "../src/store/uiMode";

function fakeEnv() {
  const calls: string[] = [];
  const anchor = {
    href: "",
    download: "",
    style: { display: "" },
    click: () => calls.push(`click ${anchor.download} ${anchor.href}`),
    remove: () => calls.push("remove"),
  };
  const deferred: Array<() => void> = [];
  const env: DownloadEnv = {
    createObjectURL: (blob) => {
      calls.push(`url ${blob.type} ${blob.size}`);
      return "blob:fake";
    },
    revokeObjectURL: (url) => calls.push(`revoke ${url}`),
    createAnchor: () => anchor,
    append: () => calls.push("append"),
    defer: (fn) => void deferred.push(fn),
  };
  return { env, calls, anchor, deferred };
}

function fileResult(filename: string, bytes: Uint8Array, mime = "application/octet-stream", files?: string[]): FileResult {
  return { filename, mime, data: ndarray(bytes, [bytes.length]), ...(files ? { files } : {}) };
}

describe("downloadFile", () => {
  it("offers the bytes through an anchor with the download attribute", () => {
    const { env, calls, anchor, deferred } = fakeEnv();
    const saved = downloadFile(fileResult("plan.mat", new Uint8Array([1, 2, 3]), "application/x-matlab-data"), env);
    expect(saved).toEqual({ filename: "plan.mat", mime: "application/x-matlab-data", bytes: 3 });
    expect(anchor.download).toBe("plan.mat");
    expect(anchor.href).toBe("blob:fake");
    expect(calls).toEqual(["url application/x-matlab-data 3", "append", "click plan.mat blob:fake", "remove"]);
    deferred[0]();
    expect(calls.at(-1)).toBe("revoke blob:fake");
  });

  it("strips directories and forbidden characters from the file name", () => {
    expect(safeFilename("../../etc/passwd")).toBe("passwd");
    expect(safeFilename("C:\\temp\\a<b>.zip")).toBe("a_b_.zip");
    expect(safeFilename("")).toBe("download");
  });

  it("describes archives with their member count", () => {
    const zipped = fileResult("result.zip", new Uint8Array(2), "application/zip", ["a.npz", "b.npz"]);
    expect(describeDownload(zipped, { filename: "result.zip", mime: "application/zip", bytes: 2 })).toBe("result.zip (2 files)");
    const single = fileResult("pln.mat", new Uint8Array(2));
    expect(describeDownload(single, { filename: "pln.mat", mime: "", bytes: 2 })).toBe("pln.mat");
  });
});

describe("zip writer", () => {
  it("writes a readable stored archive", () => {
    const data = zip([{ name: "a.txt", data: new TextEncoder().encode("hello") }]);
    expect(String.fromCharCode(data[0], data[1])).toBe("PK");
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
    const eocd = new DataView(data.buffer, data.byteLength - 22, 22);
    expect(eocd.getUint32(0, true)).toBe(0x06054b50);
    expect(eocd.getUint16(10, true)).toBe(1);
  });
});

const web = mockCapabilities("pyodide");
const native = mockCapabilities("native");

function info(capabilities = web, extra: Partial<AppInfo> = {}): AppInfo {
  return {
    version: "0.9.0",
    python: "3.12.1",
    backend: "mock",
    phantoms: ["TG119", "Liver"],
    machines: {},
    solvers: [],
    engines: {},
    capabilities,
    ...extra,
  };
}

function session(has: Partial<SessionState["has"]> = {}, actions: Record<string, boolean> = {}): SessionState {
  return {
    session: "s1",
    has: { ct: false, cst: false, pln: false, stf: false, dij: false, result: false, ...has },
    stages: { data: "missing", plan: "missing", stf: "missing", dij: "missing", optimization: "missing" },
    actions: { generate_stf: false, calc_dose_influence: false, optimize: false, recalc: false, ...actions },
    ct: null,
    plan: null,
    quantities: [],
    structures: [],
    status: "",
  } as SessionState;
}

function menuInput(overrides: Partial<MenuInput> = {}): MenuInput {
  return { info: info(), state: session(), busy: null, phantoms: null, uiMode: "default", dark: false, showLog: true, ...overrides };
}

const fileMenu = (input: MenuInput) => buildMenus(input).find((m) => m.id === "file")!;

describe("start hint", () => {
  it("highlights File > Open Example Case > TG119 only while no CT is loaded", () => {
    const input = menuInput();
    const empty = { ...input, state: { ...input.state!, has: { ...input.state!.has, ct: false } } };
    const loaded = { ...input, state: { ...input.state!, has: { ...input.state!.has, ct: true } } };
    const hinted = (i: MenuInput, id: string) => (findEntry(fileMenu(i).entries, id) as { highlight?: boolean }).highlight === true;
    expect(fileMenu(empty).highlight).toBe(true);
    expect(hinted(empty, "phantoms")).toBe(true);
    expect(hinted(empty, "load_file")).toBe(false);
    expect(fileMenu(loaded).highlight).toBe(false);
    expect(hinted(loaded, "phantoms")).toBe(false);
  });
});
const enabled = (input: MenuInput, id: string) => {
  const entry = findEntry(buildMenus(input).flatMap((m) => m.entries), id);
  return entry && entry.kind !== "separator" ? entry.enabled : undefined;
};

describe("menu model", () => {
  it("has the Qt menus in order", () => {
    expect(buildMenus(menuInput()).map((m) => m.title)).toEqual(["&File", "&View", "&Base Data", "&Settings", "&Help"]);
  });

  it("enables the save entries from the session actions", () => {
    const state = session({ ct: true, cst: true, pln: true }, { save_pln: true, save_cst: true, save_workspace: true, save_dij: false, save_result: false });
    const input = menuInput({ state });
    expect(enabled(input, "save_pln")).toBe(true);
    expect(enabled(input, "save_cst")).toBe(true);
    expect(enabled(input, "save_workspace")).toBe(true);
    expect(enabled(input, "save_dij")).toBe(false);
    expect(enabled(input, "save_result")).toBe(false);
  });

  it("falls back to `has` when the backend sends no save actions", () => {
    expect(canSave(session({ pln: true }), "save_pln", "pln")).toBe(true);
    expect(canSave(session({ ct: true }), "save_workspace", "workspace")).toBe(true);
    expect(canSave(session({ ct: true }), "save_dij", "dij")).toBe(false);
    expect(canSave(null, "save_pln", "pln")).toBe(false);
  });

  it("locks the File menu while busy, like Qt, but not Base Data and Settings", () => {
    const state = session({ ct: true, cst: true, pln: true }, { save_pln: true });
    const input = menuInput({ state, busy: "Optimization" });
    expect(fileMenu(input).enabled).toBe(false);
    expect(enabled(input, "save_pln")).toBe(false);
    expect(enabled(input, "load_file")).toBe(false);
    expect(enabled(input, "show_base_data")).toBe(true);
    expect(enabled(input, "preferences")).toBe(true);
    expect(buildMenus(input).find((m) => m.id === "base_data")!.enabled).toBe(true);
  });

  it("disables loading and saving without a session", () => {
    expect(enabled(menuInput({ state: null }), "load_file")).toBe(false);
    expect(enabled(menuInput({ state: null }), "phantoms")).toBe(false);
  });

  it("enables Load Folder for DICOM when the backend imports it, with the reason otherwise", () => {
    expect(enabled(menuInput(), "load_folder")).toBe(true);
    expect(enabled(menuInput({ busy: "Optimization" }), "load_folder")).toBe(false);
    const noDicom = structuredClone(web);
    noDicom.features.dicom_import = { available: false, reason: "no ITK-Wasm reader" };
    const blocked = findEntry(fileMenu(menuInput({ info: info(noDicom) })).entries, "load_folder");
    expect(blocked?.kind === "item" && blocked.enabled).toBe(false);
    expect(blocked?.kind === "item" && blocked.tooltip).toContain("no ITK-Wasm reader");
    const oldBackend = info(web, { methods: ["data.load_file"] });
    expect(folderImport(oldBackend)).toEqual({ available: false, reason: "This backend cannot import folders." });
    expect(folderImport(info(web, { methods: ["data.scan_dicom", "data.import_dicom"] })).available).toBe(true);
  });

  it("shows capability reasons on the stubs", () => {
    const input = menuInput();
    const phantomFolder = findEntry(fileMenu(input).entries, "open_phantom_folder");
    expect(phantomFolder?.kind === "item" && phantomFolder.enabled).toBe(false);
    expect(phantomFolder?.kind === "item" && phantomFolder.tooltip).toContain("browser cannot open folders");
    const nativeInput = menuInput({ info: info(native) });
    const nativeFolder = findEntry(fileMenu(nativeInput).entries, "open_phantom_folder");
    expect(nativeFolder?.kind === "item" && nativeFolder.enabled).toBe(true);
  });

  it("disables a save entry whose formats are all unavailable and says why", () => {
    const blocked = structuredClone(web);
    blocked.formats.export = blocked.formats.export.map((f) => (f.object === "dij" ? { ...f, available: false, reason: "no writer" } : f));
    const input = menuInput({ info: info(blocked), state: session({ dij: true }, { save_dij: true }) });
    const entry = findEntry(fileMenu(input).entries, "save_dij");
    expect(entry?.kind === "item" && entry.enabled).toBe(false);
    expect(entry?.kind === "item" && entry.tooltip).toContain("no writer");
  });

  it("treats a backend without capabilities as unable to export", () => {
    const v0 = { ...info(), capabilities: undefined } as AppInfo;
    expect(exportBlockedReason(v0, "pln")).toContain("does not export");
    expect(enabled(menuInput({ info: v0, state: session({ pln: true }, { save_pln: true }) }), "save_pln")).toBe(false);
    expect(feature(v0, "ai").available).toBe(true);
  });

  it("lists the phantoms grouped by source with Qt tooltips", () => {
    const phantoms = {
      rows: [
        { name: "TG119", file: "TG119.mat", source: "bundled" as const, removable: false },
        { name: "Mine", file: "Mine.mat", source: "user" as const, removable: true },
      ],
      folders: [{ source: "user" as const, label: "Added by you", path: "/data/phantoms" }],
    };
    const menu = findEntry(fileMenu(menuInput({ phantoms })).entries, "phantoms");
    expect(menu?.kind).toBe("submenu");
    const entries = menu?.kind === "submenu" ? menu.entries : [];
    expect(entries.map((e) => e.id)).toEqual(["phantom:TG119", "phantom-sep-user", "phantom:Mine", "phantom-sep-folder", "open_phantom_folder"]);
    const tg = entries[0];
    expect(tg.kind === "item" && tg.tooltip).toBe("Shipped with pyRadPlan");
    const mine = entries[2];
    expect(mine.kind === "item" && mine.tooltip).toBe("/data/phantoms/Mine.mat");
  });

  it("falls back to info.phantoms without a listing", () => {
    const menu = findEntry(fileMenu(menuInput()).entries, "phantoms");
    const names = menu?.kind === "submenu" ? menu.entries.filter((e) => e.kind === "item" && e.action === "loadPhantom").map((e) => e.id) : [];
    expect(names).toEqual(["phantom:TG119", "phantom:Liver"]);
  });

  it("labels the curated phantoms of Load Example Case… with their location", async () => {
    const backend = new MockBackend({ speed: 0 });
    const { phantoms } = await backend.request("data.provided_phantoms", {});
    expect(phantoms.map(phantomLabel)).toEqual(["TG119 (local)", "BOXPHANTOM (local)", "LIVER (download, 66 MB)"]);
    expect(phantoms.map(phantomTooltip)).toEqual([
      "Shipped with pyRadPlan",
      "/opt/pyradplan/data/phantoms/BOXPHANTOM.mat",
      "https://huggingface.co/datasets/DKFZ-RadOpt/CORT",
    ]);
  });

  it("groups the curated phantoms by dataset, also those of an older backend", async () => {
    const { phantoms } = await new MockBackend({ speed: 0 }).request("data.provided_phantoms", {});
    expect(phantomGroups(phantoms).map((g) => [g.group, g.phantoms.map((p) => p.name)])).toEqual([
      ["Shipped with pyRadPlan", ["TG119"]],
      ["Provided with this installation", ["BOXPHANTOM"]],
      ["CORT", ["CORT/LIVER"]],
    ]);
    const old = phantoms.map(({ name, source, location, path }) => ({ name, source, location, path }));
    expect(phantomGroups(old)).toEqual([{ group: "", phantoms: old }]);
  });

  it("offers only downloaded example cases in offline mode, which the browser version can change", async () => {
    const backend = new MockBackend({ speed: 0 });
    expect((await backend.request("data.provided_phantoms", {})).note).toBeNull();
    const { sections } = await backend.request("app.settings_set", { section: "ai", values: { modelhub_offline: true } });
    const fields = sections.find((s) => s.id === "ai")!.form.fields;
    expect(fields.filter((f) => f.editable !== false).map((f) => f.name)).toContain("modelhub_offline");
    expect(fields.every((f) => f.description)).toBe(true);

    const { phantoms, note } = await backend.request("data.provided_phantoms", {});
    expect(phantoms.map((p) => p.name)).toEqual(["TG119", "BOXPHANTOM"]);
    expect(note).toContain("Offline mode");
    expect((await backend.request("datasets.list", {})).datasets[0].blocked).toContain("Offline mode");
    await expect(backend.request("datasets.download", { name: "CORT/LIVER" })).rejects.toMatchObject({ code: "not_available" });
    await backend.request("app.settings_set", { section: "ai", values: { modelhub_offline: false } });
  });

  it("downloads example datasets case by case and removes them", async () => {
    const handlers = createIoHandlers("native");
    const events: BackendEvent[] = [];
    const context = { sleep: async () => {}, emit: (event: BackendEvent) => events.push(event) };
    const request = async (method: string, params: Record<string, unknown> = {}) => handlers[method](params, context as never) as never;
    const list = async () => (await (request("datasets.list") as Promise<{ datasets: ExampleDataset[] }>)).datasets;
    const [before] = await list();
    expect(missingCases(before)).toHaveLength(3);
    expect(sizeText(totalSize(before.cases))).toBe("123 MB");
    expect(sizeText(2.5e9)).toBe("2.5 GB");
    expect(findSelection([before], "CORT").single).toBeNull();
    expect(findSelection([before], "CORT/LIVER").single?.label).toBe("LIVER");
    expect(findSelection([before], "nope").dataset).toBeNull();

    expect((await (request("datasets.download", { name: "CORT/LIVER" }) as Promise<ExampleCase>)).downloaded).toBe(true);
    expect(events.at(-1)).toMatchObject({ session: null, fraction: 1, detail: "Downloaded 66/66 MB" });
    expect(missingCases((await list())[0]).map((c) => c.label)).toEqual(["TG119", "PROSTATE"]);
    await request("datasets.remove", { name: "CORT" });
    expect(missingCases((await list())[0])).toHaveLength(3);
    await expect(request("datasets.download", { name: "CORT/NOPE" })).rejects.toMatchObject({ type: "FileNotFoundError" });

    const browser = new MockBackend({ speed: 0 });
    expect((await browser.request("datasets.list", {})).datasets[0].blocked).toBeNull();
    expect((await browser.request("datasets.download", { name: "CORT/LIVER" })).downloaded).toBe(true);
  });

  it("checks the UI mode, dark mode and log panel entries", () => {
    const input = menuInput({ uiMode: "educational", dark: true, showLog: false });
    const modes = findEntry(fileMenu(input).entries, "ui_mode");
    const checked = modes?.kind === "submenu" ? modes.entries.filter((e) => e.kind === "item" && e.checked).map((e) => e.id) : [];
    expect(checked).toEqual(["ui_mode:educational"]);
    const view = buildMenus(input).find((m) => m.id === "view")!;
    expect(view.entries.find((e) => e.id === "dark_mode")).toMatchObject({ checked: true });
    expect(view.entries.find((e) => e.id === "log_panel")).toMatchObject({ checked: false });
    expect(view.entries.filter((e) => e.kind === "item" && !e.enabled).length).toBe(7);
  });
});

describe("capabilities helpers", () => {
  it("builds the load accept list from available import formats", () => {
    expect(loadAccept(info(web))).toBe(".mat,.npz,.h5,.hdf5");
    expect(loadAccept(info(native))).toContain(".nii.gz");
    expect(loadAccept(info(native))).toContain(".pkl");
    expect(loadAccept(info(native))).not.toContain(".dcm");
    expect(loadAccept(null)).toBe(".mat");
  });

  it("refuses a pickle where the backend cannot load it, with the backend's reason", () => {
    expect(web.features.pickle_load).toMatchObject({ available: false });
    expect(unavailableImport(info(web), "case.PKL")).toMatchObject({ format: "pickle", reason: web.features.pickle_load!.reason });
    expect(unavailableImport(info(web), "case.pickle")?.format).toBe("pickle");
    expect(unavailableImport(info(web), "case.mat")).toBeUndefined();
    expect(unavailableImport(info(native), "case.pkl")).toBeUndefined();
    expect(unavailableImport(null, "case.pkl")).toBeUndefined();
  });

  it("derives the structure format of the two DICOM entries", () => {
    const dcm = web.formats.export.filter((f) => f.object === "cst" && f.format === "dcm");
    expect(dcm.map(structureFormatOf)).toEqual(["rtstruct", "seg"]);
    expect(structureFormatOf({ ...dcm[0], label: "DICOM something", structure_format: "seg" } as never)).toBe("seg");
    expect(structureFormatOf({ ...dcm[1], label: "DICOM RTSTRUCT" })).toBe("seg");
    expect(structureFormatOf(web.formats.export.find((f) => f.object === "pln")!)).toBeUndefined();
    const nrrd = web.formats.export.filter((f) => f.object === "cst" && f.format === "nrrd");
    expect(nrrd.map(structureFormatOf)).toEqual([undefined, "layers"]);
  });

  it("strips a typed extension from the base name", () => {
    expect(baseNameOf("plan.mat", ".mat")).toBe("plan");
    expect(baseNameOf(" plan ", ".mat")).toBe("plan");
    expect(baseNameOf("result.zip", ".zip")).toBe("result");
  });
});

describe("small helpers", () => {
  it("sanitizes snapshot names like Qt", () => {
    expect(sanitizeTag("  my snap! ")).toBe("my_snap");
    expect(sanitizeTag("__a--b__")).toBe("a_b");
    expect(sanitizeTag("  ")).toBe("");
  });

  it("appends the number of further results to the result status", () => {
    expect(statusWithFurtherResults("Optimization result available", ["a"])).toBe("Optimization result available · 1 further result");
    expect(statusWithFurtherResults("Optimization result available", ["a", "b"])).toBe("Optimization result available · 2 further results");
    expect(statusWithFurtherResults("Ready for optimization", ["a"])).toBe("Ready for optimization");
    expect(statusWithFurtherResults("Optimization result available", [])).toBe("Optimization result available");
    expect(statusWithFurtherResults("Optimization result available · 1 further result", ["a"])).toBe("Optimization result available · 1 further result");
  });

  it("locks advanced fields only in the educational mode", () => {
    expect(lockedByUiMode({ advanced: true }, "educational")).toBe(true);
    expect(lockedByUiMode({ advanced: true }, "default")).toBe(false);
    expect(lockedByUiMode({}, "educational")).toBe(false);
  });

  it("formats and filters log lines like the Qt console", () => {
    const t = new Date(2026, 0, 5, 7, 8, 9);
    expect(formatLogLine({ time: t, level: "warning", message: "x", logger: "pyRadPlan.dose" })).toBe("07:08:09 [WARNING] pyRadPlan.dose: x");
    expect(formatLogLine({ time: t, level: "info", message: "x" })).toBe("07:08:09 [INFO] x");
    const logs = (["debug", "info", "warning", "error", "critical"] as const).map((level, id) => ({ id, time: t, level, message: level }));
    expect(visibleLogs(logs, "warning").map((l) => l.level)).toEqual(["warning", "error", "critical"]);
    expect(visibleLogs(logs, "debug")).toHaveLength(5);
  });

  it("maps boot stages to the Qt splash phases", () => {
    const boot = (message: string, fraction: number | null) => ({ phase: "starting" as const, message, fraction });
    expect(splashPhase(boot("Loading Python runtime…", 0.02), false, null, false)).toMatchObject({ message: "Loading Python runtime…", step: 1, total: 5 });
    expect(splashPhase(boot("Loading numpy, scipy and the other Pyodide packages…", 0.3), false, null, false)).toMatchObject({ message: "Loading core…", step: 2 });
    expect(splashPhase(boot("Importing pyRadPlan…", 0.9), false, null, false)).toMatchObject({ message: "Loading pyRadPlan…", step: 3 });
    expect(splashPhase({ phase: "ready", message: "", fraction: 1 }, false, null, false).message).toBe("Building main window…");
    expect(splashPhase({ phase: "ready", message: "", fraction: 1 }, true, "TG119", true)).toMatchObject({ message: "Loading patient TG119…", total: 6 });
  });

  it("orders the settings sections like the Qt tabs", () => {
    const section = (id: "general" | "xp" | "ai" | "gui") => ({
      id,
      title: id,
      form: { id: `settings:${id}`, title: id, fields: [{ name: "a", label: "A", type: "bool" as const }, { name: "b", label: "B", type: "bool" as const, editable: false }], values: { a: false, b: false }, explicit: [] },
    });
    const ordered = orderSections([section("ai"), section("xp"), section("general")], "educational");
    expect(ordered.map((s) => s.id)).toEqual(["general", "xp", "ai", "gui"]);
    expect(ordered[3].form.values.ui_mode).toBe("educational");
    expect(editableValues(section("ai"), { a: true, b: false })).toEqual({ a: true });
  });
});

async function newSession(search = "") {
  void search;
  const backend = new MockBackend({ speed: 0 });
  await backend.ready();
  const { session } = await backend.request("session.create", {});
  return { backend, session };
}

describe("DICOM folder upload", () => {
  const dicomBytes = () => {
    const bytes = new Uint8Array(200);
    bytes.set([0x44, 0x49, 0x43, 0x4d], 128);
    return bytes;
  };

  it("recognizes DICOM files by their preamble", () => {
    expect(isDicomBytes(dicomBytes())).toBe(true);
    expect(isDicomBytes(new Uint8Array(200))).toBe(false);
    expect(isDicomBytes(new TextEncoder().encode("DICM"))).toBe(false);
  });

  it("finds DICOM by a .dcm name or the preamble, whatever else the folder holds", async () => {
    const voxelplan = [new File(["dimx 1"], "synth000.hed"), new File([new Uint8Array(64)], "synth000.ctx")];
    expect(await folderHasDicom(voxelplan)).toBe(false);
    expect(await folderHasDicom([...voxelplan, new File([dicomBytes()], "IM0001")])).toBe(true);
    expect(await folderHasDicom([...voxelplan, new File([], "CT.1.dcm")])).toBe(true);
    expect(await folderHasDicom([new File([dicomBytes()], ".hidden")])).toBe(false);
  });

  it("preselects as Qt: first series and structure set, the plan's dose", () => {
    const catalog = {
      series: [{ series_uid: "1.2.3.4.5.6.7.8.9.10.11.12.13", description: "", num_slices: 129 }],
      structs: [{ file: "RS.dcm", modality: "RTSTRUCT", label: "Plan", structure_names: ["BODY"] }],
      doses: [{ file: "RD.dcm", summation: "PLAN", description: "physical" }],
    };
    expect(defaultDicomSelection(catalog)).toEqual({ series_uid: catalog.series[0].series_uid, struct_file: "RS.dcm", load_dose: true, dose_file: null, own_grid: true, adopt_dose_grid: false });
    expect(defaultDicomSelection({ ...catalog, structs: [], doses: [] })).toEqual({ series_uid: catalog.series[0].series_uid, struct_file: null, load_dose: false, dose_file: null, own_grid: true, adopt_dose_grid: false });
    expect(seriesLabel(catalog.series[0])).toBe("1.2.3.4.5.6.  (129 slices)");
  });

  it("scans, imports and discards on the mock backend", async () => {
    const { backend, session } = await newSession();
    const file = (name: string) => ({ name: `patient/${name}`, data: ndarray(dicomBytes(), [200]) });
    const files = ["CT_0001.dcm", "CT_0002.dcm", "RTSTRUCT.dcm", "RTDOSE.dcm"].map(file);
    const catalog = await backend.request("data.scan_dicom", { files }, session);
    expect(catalog.series[0].num_slices).toBe(2);
    expect(catalog.structs.map((s) => s.file)).toEqual(["RTSTRUCT.dcm"]);
    expect(catalog.doses.map((d) => d.file)).toEqual(["RTDOSE.dcm"]);
    const state = await backend.request("data.import_dicom", { struct_file: "RTSTRUCT.dcm", load_dose: true, dose_file: null }, session);
    expect(state.has.ct && state.has.cst).toBe(true);
    await expect(backend.request("data.import_dicom", {}, session)).rejects.toMatchObject({ code: "no_dicom_upload" });
    await backend.request("data.scan_dicom", { files }, session);
    await backend.request("data.discard_dicom", {}, session);
    await expect(backend.request("data.import_dicom", {}, session)).rejects.toMatchObject({ code: "no_dicom_upload" });
    await expect(backend.request("data.scan_dicom", { files: [file("notes.txt")] }, session)).rejects.toMatchObject({ code: "no_dicom" });
    await backend.request("data.scan_dicom", { files: [file("CT_jpeg_0001.dcm"), file("CT_jpeg_0002.dcm")] }, session);
    await expect(backend.request("data.import_dicom", {}, session)).rejects.toMatchObject({ code: "dicom_decoder_missing" });
  });
});

describe("Load Folder routing", () => {
  const row = (index: number, name: string, patient: string) => ({ index, name, size: 10, kind: name.split(".").pop() ?? "", patient, default: true, blocked: false });
  const classified = (rows: ReturnType<typeof row>[], nested: string[] = []): VoxelplanFiles => ({ files: rows, ignored: 0, large_bytes: 128 * 2 ** 20, nested_voxelplan: nested });
  const synth = classified([row(0, "synth000.hed", "synth"), row(1, "synth000.ctx", "synth")]);
  const probe = (over: Partial<VoxelplanProbe> = {}): VoxelplanProbe => ({ supported: true, files: classified([]), tooMany: false, ...over });

  it("imports a folder of only one kind without asking", () => {
    expect(folderRoute(probe({ files: synth }), false)).toEqual({ action: "voxelplan", files: synth });
    expect(folderRoute(probe(), true)).toEqual({ action: "dicom" });
  });

  it("asks which to import when a folder holds DICOM and Voxelplan data (a stray .dcm included)", () => {
    expect(folderRoute(probe({ files: synth }), true)).toEqual({ action: "ask", files: synth });
  });

  it("does not take a lone hand-named dose for a Voxelplan folder", () => {
    const lone = classified([row(0, "mine.dos", ""), row(1, "mine.hed", "")]);
    expect(hasVoxelplanData(probe({ files: lone }))).toBe(false);
    expect(folderRoute(probe({ files: lone }), false).action).toBe("none");
    expect(folderRoute(probe({ files: lone }), true)).toEqual({ action: "dicom" });
    expect(hasVoxelplanData(probe({ files: synth }))).toBe(true);
    expect(hasVoxelplanData(probe({ supported: false, files: null }))).toBe(false);
  });

  it("explains a folder with neither instead of falling back to the DICOM warning", () => {
    const route = folderRoute(probe(), false);
    expect(route.action).toBe("none");
    const message = route.action === "none" ? route.message : "";
    expect(message).toMatch(/No DICOM series or Voxelplan \/ KonRad data/);
    expect(message).toMatch(/only read directly in the chosen folder, not from subfolders/);
    expect(message).not.toMatch(/No DICOM data was found/);
  });

  it("names the subfolders that hold Voxelplan files, to choose one of them instead", () => {
    const one = noFolderDataMessage(probe({ files: classified([], ["patient1"]) }));
    expect(one).toMatch(/subfolder "patient1"/);
    expect(one).toMatch(/choose that folder instead/);
    const several = noFolderDataMessage(probe({ files: classified([], ["a", "b/deeper"]) }));
    expect(several).toMatch(/subfolders "a", "b\/deeper"/);
    expect(several).toMatch(/choose one of these folders instead/);
    expect(folderRoute(probe({ files: classified([], ["a"]) }), true)).toEqual({ action: "dicom" });
  });

  it("says that a backend without Voxelplan support has none, unless the folder is DICOM", () => {
    const unsupported = probe({ supported: false, files: null });
    const route = folderRoute(unsupported, false);
    expect(route.action === "none" && route.message).toMatch(/Voxelplan \/ KonRad folders are not supported by this backend/);
    expect(folderRoute(unsupported, true)).toEqual({ action: "dicom" });
  });

  it("does not classify a folder with too many files, which can still be DICOM", () => {
    const tooMany = probe({ files: null, tooMany: true });
    const route = folderRoute(tooMany, false);
    expect(route.action === "none" && route.message).toContain(VOXELPLAN_MAX_FILES.toLocaleString("en-US"));
    expect(folderRoute(tooMany, true)).toEqual({ action: "dicom" });
  });

  /** The message box on top of the dialog stack, and a way to click one of its buttons. */
  const topBox = () => {
    const entry = useDialogs.getState().stack.at(-1);
    expect(entry).toBeDefined();
    return (entry!.render() as ReactElement<{ title: string; text: string; buttons?: { id: string; label: string; primary?: boolean; reject?: boolean }[]; close: (id: string) => void }>).props;
  };

  it("asks like Qt: DICOM is the default (the more common format), Voxelplan / KonRad the other choice, Cancel rejects", async () => {
    const answer = askFolderKind();
    const box = topBox();
    expect(box.text).toMatch(/DICOM files and Voxelplan \/ KonRad data/);
    expect(box.buttons?.map((b) => b.label)).toEqual(["DICOM", "Voxelplan / KonRad", "Cancel"]);
    expect(box.buttons?.find((b) => b.primary)?.id).toBe("dicom");
    expect(box.buttons?.find((b) => b.reject)?.id).toBe("cancel");
    box.close("dicom");
    expect(await answer).toBe("dicom");
    const second = askFolderKind();
    topBox().close("voxelplan");
    expect(await second).toBe("voxelplan");
    const third = askFolderKind();
    topBox().close("cancel");
    expect(await third).toBeNull();
  });

  it("Load File opens no import for a single .pln, .hed or .dos, in any case, and points to Load Folder", async () => {
    for (const name of ["synth105.pln", "SYNTH000.HED", "synth105.dos"]) {
      const loading = loadFile(new File([], name));
      const box = topBox();
      expect(box.title).toBe("Voxelplan / KonRad");
      expect(box.text).toMatch(/Load Folder/);
      if (name.endsWith(".dos")) expect(box.text).toMatch(/Current CT/);
      box.close("ok");
      expect(await loading).toBe(false);
    }
  });

  it("needs local mounts and the classification method", () => {
    const mount = { mountFiles: async () => "/d", unmountFiles: async () => undefined };
    const info = { methods: ["data.scan_dicom", "data.voxelplan_files"] };
    expect(supportsVoxelplanFolders(mount, info)).toBe(true);
    expect(supportsVoxelplanFolders({}, info)).toBe(false);
    expect(supportsVoxelplanFolders({ mountFiles: mount.mountFiles }, info)).toBe(false);
    expect(supportsVoxelplanFolders(mount, { methods: ["data.scan_dicom"] })).toBe(false);
    expect(supportsVoxelplanFolders(mount, {})).toBe(false);
    expect(supportsVoxelplanFolders(null, info)).toBe(false);
  });
});

describe("export (DICOM, binary images, workspace)", () => {
  it("adds Export DICOM… and Export Binary… after Save Workspace, binary off in the browser", () => {
    const state = session({ ct: true, cst: true });
    const labels = fileMenu(menuInput({ state })).entries.map((e) => e.id);
    const at = labels.indexOf("save_workspace");
    expect(labels.slice(at + 1, at + 3)).toEqual(["export_dicom", "export_binary"]);
    expect(enabled(menuInput({ state }), "export_dicom")).toBe(true);
    const binary = findEntry(fileMenu(menuInput({ state })).entries, "export_binary");
    expect(binary?.kind === "item" && binary.enabled).toBe(false);
    expect(binary?.kind === "item" && binary.tooltip).toContain("SimpleITK");
    expect(enabled(menuInput({ state, info: info(native) }), "export_binary")).toBe(true);
    expect(enabled(menuInput({ state: session() }), "export_dicom")).toBe(false);
    expect(enabled(menuInput({ state, info: info(web, { methods: ["export.save"] }) }), "export_dicom")).toBe(false);
  });

  it("describes the kinds and bundles the chosen parts on the mock backend", async () => {
    const { backend, session: id } = await newSession();
    let kinds = (await backend.request("export.options", {}, id)).kinds;
    expect(kinds.map((k) => [k.kind, k.available])).toEqual([
      ["dicom", false],
      ["binary", false],
      ["workspace", false],
    ]);
    await backend.request("data.load_phantom", { name: "TG119" }, id);
    kinds = (await backend.request("export.options", {}, id)).kinds;
    const dicom = kinds.find((k) => k.kind === "dicom")!;
    expect(dicom.available).toBe(true);
    expect(dicom.parts.find((p) => p.id === "plan")?.available).toBe(false);
    expect(kinds.find((k) => k.kind === "binary")?.reason).toContain("SimpleITK");
    const selection = defaultExportSelection(dicom);
    expect(selection.parts).toEqual(["ct", "cst"]);
    const zip = await backend.request("export.bundle", { ...selection, options: { ...selection.options, structure_format: "seg" }, basename: "p" }, id);
    expect(zip.filename).toBe("p.zip");
    expect(zip.files).toEqual(["CT_0001.dcm", "SEG.dcm"]);
    const ws = await backend.request("export.bundle", { kind: "workspace", parts: ["cst"] }, id);
    expect(ws.filename).toBe("workspace.h5");
    await expect(backend.request("export.bundle", { kind: "dicom", parts: ["plan"] }, id)).rejects.toMatchObject({ code: "not_available" });
    await expect(backend.request("export.bundle", { kind: "binary", parts: ["ct"] }, id)).rejects.toMatchObject({ code: "not_available" });
    await expect(backend.request("export.bundle", { kind: "dicom", parts: [] }, id)).rejects.toMatchObject({ code: "no_data" });
  });

  it("needs a part, and doses only count with a dose", () => {
    const base = { kind: "dicom" as const, parts: ["doses"], doses: [] as string[], options: {} };
    expect(exportSelectionProblem(base)).toContain("at least one part");
    expect(exportSelectionProblem({ ...base, doses: ["physical_dose"] })).toBeNull();
    expect(exportSelectionProblem({ ...base, parts: ["ct"] })).toBeNull();
  });
});

describe("mock handlers of package C", () => {
  it("adds capabilities to app.info and lists its methods", async () => {
    const { backend } = await newSession();
    const result = await backend.request("app.info", {});
    expect(result.runtime).toBe("pyodide");
    expect(result.capabilities?.features.image_file_io?.available).toBe(false);
    expect(result.methods).toEqual(expect.arrayContaining(["export.save", "base_data.list", "app.settings", "app.licenses", "session.log_level", "data.load_dij"]));
  });

  it("flags the save actions from the session objects", async () => {
    const { backend, session } = await newSession();
    let state = await backend.request("session.state", {}, session);
    expect(state.actions).toMatchObject({ load_dij: true, save_pln: false, save_cst: false, save_workspace: false, save_result: false });
    state = await backend.request("data.load_phantom", { name: "TG119" }, session);
    expect(state.actions).toMatchObject({ save_pln: true, save_cst: true, save_workspace: true, save_dij: false, save_result: false });
    state = await backend.request("workflow.run_all", {}, session);
    expect(state.actions).toMatchObject({ save_dij: true, save_result: true, snapshot: true });
  });

  it("exports small real files and refuses unavailable formats", async () => {
    const { backend, session } = await newSession();
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await backend.request("workflow.run_all", {}, session);
    const mat = await backend.request("export.save", { object: "pln", format: "mat" }, session);
    expect(mat.filename).toBe("pln.mat");
    expect(new TextDecoder().decode(mat.data.data.subarray(0, 15))).toBe("MATLAB 5.0 MAT-");
    const named = await backend.request("export.save", { object: "workspace", format: "pickle", basename: "case" }, session);
    expect(named.filename).toBe("case.pkl");
    expect(named.data.data[0]).toBe(0x80);
    const dicom = await backend.request("export.save", { object: "cst", format: "dcm", structure_format: "seg" }, session);
    expect(dicom.mime).toBe("application/zip");
    expect(dicom.files).toContain("SEG.dcm");
    const rts = await backend.request("export.save", { object: "cst", format: "dcm", structure_format: "rtstruct" }, session);
    expect(rts.files).toContain("RTSTRUCT.dcm");
    const resultMat = await backend.request("export.save", { object: "result", format: "mat", quantities: ["physical_dose"] }, session);
    expect(resultMat.filename).toBe("physical_dose.mat");
    const result = await backend.request("export.save", { object: "result", format: "npz", quantities: ["physical_dose"] }, session);
    expect(result.filename).toBe("physical_dose.npz");
    await expect(backend.request("export.save", { object: "result", format: "nifti" }, session)).rejects.toMatchObject({ type: "PreconditionError", code: "not_available" });
    await expect(backend.request("export.save", { object: "result", format: "npz", quantities: [] }, session)).rejects.toBeInstanceOf(BackendError);
  });

  it("refuses to export what the session lacks", async () => {
    const { backend, session } = await newSession();
    await expect(backend.request("export.save", { object: "pln", format: "mat" }, session)).rejects.toMatchObject({ code: "no_data" });
  });

  it("loads a dij and reports a file without one", async () => {
    const { backend, session } = await newSession();
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    const bytes = new Uint8Array([1, 2, 3]);
    await expect(backend.request("data.load_dij", { filename: "nodij.mat", data: ndarray(bytes, [3]) }, session)).rejects.toMatchObject({ code: "no_dij" });
    const state = await backend.request("data.load_dij", { filename: "dij.mat", data: ndarray(bytes, [3]) }, session);
    expect(state.stages.dij).toBe("done");
    expect(state.has.stf).toBe(true);
  });

  it("refuses image files without image IO and unknown extensions", async () => {
    const { backend, session } = await newSession();
    const data = ndarray(new Uint8Array([1]), [1]);
    await expect(backend.request("data.load_file", { filename: "ct.nii.gz", data }, session)).rejects.toMatchObject({ code: "not_available" });
    await expect(backend.request("data.load_file", { filename: "case.mat", data, kind: "dose" }, session)).rejects.toMatchObject({ code: "not_available" });
    await expect(backend.request("data.load_file", { filename: "notes.txt", data }, session)).rejects.toMatchObject({ type: "ValueError" });
    await expect(backend.request("data.load_file", { filename: "case.pkl", data }, session)).rejects.toMatchObject({ type: "PreconditionError", code: "not_available" });
    const state = await backend.request("data.load_file", { filename: "case.mat", data }, session);
    expect(state.has.ct).toBe(true);
  });

  it("lists, adds, clashes and removes base data", async () => {
    const { backend, session } = await newSession();
    const machines = await backend.request("base_data.list", { kind: "machines" }, session);
    expect(machines.rows.map((r) => r.file)).toContain("photons_Generic.mat");
    expect(machines.folders.map((f) => f.source)).toEqual(["bundled", "user"]);
    const data = ndarray(new Uint8Array([1, 2]), [2]);
    const probe = await backend.request("base_data.add", { kind: "machines", filename: "photons_Generic.mat", data, dry_run: true }, session);
    expect(probe).toMatchObject({ suggested_name: "Generic", radiation_mode: "photons", clash: { file: "photons_Generic.mat", source: "bundled" } });
    await expect(backend.request("base_data.add", { kind: "machines", filename: "photons_Generic.mat", data }, session)).rejects.toMatchObject({ code: "name_clash" });
    const added = await backend.request("base_data.add", { kind: "machines", filename: "photons_Generic.mat", data, name: "UnitTestLinac" }, session);
    expect(added.row).toMatchObject({ file: "photons_UnitTestLinac.mat", source: "user", removable: true });
    await expect(backend.request("base_data.add", { kind: "machines", filename: "x.mat", data, name: "UnitTestLinac", radiation_mode: "photons" }, session)).rejects.toMatchObject({ code: "name_clash" });
    const replaced = await backend.request("base_data.add", { kind: "machines", filename: "x.mat", data, name: "UnitTestLinac", radiation_mode: "photons", overwrite: true }, session);
    expect(replaced.row?.file).toBe("photons_UnitTestLinac.mat");
    await expect(backend.request("base_data.remove", { kind: "machines", file: "photons_Generic.mat" }, session)).rejects.toMatchObject({ code: "not_removable" });
    await backend.request("base_data.remove", { kind: "machines", file: "photons_UnitTestLinac.mat" }, session);
    const after = await backend.request("base_data.list", { kind: "machines" }, session);
    expect(after.rows.some((r) => r.file === "photons_UnitTestLinac.mat")).toBe(false);
    await expect(backend.request("base_data.add", { kind: "machines", filename: "broken.mat", data, dry_run: true }, session)).rejects.toMatchObject({ type: "ValueError" });
  });

  it("serves settings with locked fields and validates writes", async () => {
    const { backend, session } = await newSession();
    const { sections } = (await backend.request("app.settings", {}, session)) as SettingsResult;
    expect(sections.map((s) => s.id)).toEqual(["general", "xp", "ai", "gui"]);
    const xp = sections.find((s) => s.id === "xp")!;
    expect(xp.form.fields.every((f) => f.editable === false && f.reason)).toBe(true);
    const gui = sections.find((s) => s.id === "gui")!;
    expect(gui.form.fields[0].choices?.map((c) => c.value)).toEqual(["default", "educational"]);
    const set = await backend.request("app.settings_set", { section: "gui", values: { ui_mode: "educational" } }, session);
    expect(set.sections.find((s) => s.id === "gui")?.form.values.ui_mode).toBe("educational");
    await expect(backend.request("app.settings_set", { section: "xp", values: { prefer_gpu: false } }, session)).rejects.toMatchObject({ type: "ValidationError", code: "invalid" });
    await expect(backend.request("app.settings_set", { section: "gui", values: { ui_mode: "bogus" } }, session)).rejects.toMatchObject({ type: "ValidationError" });
    await backend.request("app.settings_set", { section: "gui", values: { ui_mode: "default" } }, session);
  });

  it("serves licenses with and without text", async () => {
    const { backend, session } = await newSession();
    const rows = (await backend.request("app.licenses", {}, session)) as LicenseRow[];
    expect(rows.find((r) => r.name === "numpy")).toMatchObject({ license: "BSD-3-Clause" });
    const numpy = (await backend.request("app.licenses", { name: "numpy" }, session)) as LicenseDetail;
    expect(numpy.text).toContain("BSD");
    const tqdm = (await backend.request("app.licenses", { name: "tqdm" }, session)) as LicenseDetail;
    expect(tqdm.text).toBeNull();
    await expect(backend.request("app.licenses", { name: "nope" }, session)).rejects.toMatchObject({ type: "KeyError" });
  });

  it("filters log events by the session level and replays them as history", async () => {
    const { backend, session } = await newSession();
    const seen: number[] = [];
    backend.subscribe((e) => {
      if (e.event === "log") seen.push((e as { seq?: number }).seq ?? -1);
    });
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((s) => s > 0)).toBe(true);
    const all = await backend.request("session.history", {}, session);
    expect(all.log.length).toBe(seen.length);
    const since = await backend.request("session.history", { since: seen[0] }, session);
    expect(since.log.length).toBe(seen.length - 1);
    await backend.request("session.log_level", { level: "warning" }, session);
    const before = seen.length;
    await backend.request("workflow.run_all", {}, session);
    expect(seen.length).toBe(before);
    await expect(backend.request("session.log_level", { level: "loud" as never }, session)).rejects.toMatchObject({ type: "ValueError" });
  });

  it("snapshots the active result under a sanitized name and refuses the name of the active result", async () => {
    const { backend, session } = await newSession();
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    await expect(backend.request("workflow.snapshot", { tag: "x" }, session)).rejects.toBeInstanceOf(BackendError);
    await backend.request("workflow.run_all", {}, session);
    const out = await backend.request("workflow.snapshot", { tag: " my snap " }, session);
    expect(out.tag).toBe("my_snap");
    expect(out.state.results?.tags).toEqual(["my_snap"]);
    await expect(backend.request("workflow.snapshot", { tag: "current" }, session)).rejects.toMatchObject({ type: "ValueError" });
    expect((await backend.request("workflow.snapshot", { tag: "scenario" }, session)).tag).toBe("scenario");
  });

  it("adds a loaded dose as a result of its own, without an active result", async () => {
    const { backend, session } = await newSession();
    const data = { dtype: "uint8" as const, shape: [4], data: new Uint8Array([1, 2, 3, 4]) };
    await backend.request("data.load_phantom", { name: "TG119" }, session);
    let state = await backend.request("data.load_file", { filename: "reference dose.npz", data }, session);
    // The patient stays; the dose is a result next to the (missing) active one.
    expect(state.has).toMatchObject({ ct: true, result: false });
    expect(state.results).toMatchObject({ names: ["reference_dose"], active: "current", tags: ["reference_dose"], default: "reference_dose/physical_dose" });
    expect(state.results?.groups.map((g) => [g.label, g.tag])).toEqual([["dose (reference_dose)", "reference_dose"]]);
    expect(state.actions).toMatchObject({ snapshot: false, recalc: false, save_result: true });
    await expect(backend.request("workflow.snapshot", { tag: "x" }, session)).rejects.toMatchObject({ type: "PreconditionError" });
    const volume = await backend.request("view.volume", { name: "reference_dose/physical_dose" }, session);
    expect(volume.unit).toBe("Gy");
    // The name is made unique.
    state = await backend.request("data.load_file", { filename: "reference dose.npz", data }, session);
    expect(state.results?.names).toEqual(["reference_dose", "reference_dose_2"]);
    // Export offers the full quantities of all results by their keys.
    const saved = await backend.request("export.save", { object: "result", format: "npz" }, session);
    expect(saved.files).toEqual(["reference_dose_physical_dose.npz", "reference_dose_2_physical_dose.npz"]);
    // Optimizing adds the active result and keeps the imported doses.
    state = await backend.request("workflow.run_all", {}, session);
    expect(state.results).toMatchObject({ names: ["reference_dose", "reference_dose_2", "current"], tags: ["reference_dose", "reference_dose_2"], default: "physical_dose" });
    expect(state.results?.groups[0].tag).toBe("");
    expect(state.actions).toMatchObject({ snapshot: true, save_result: true });
    // The doses of all results can be referenced by objectives.
    const catalog = await backend.request("objectives.catalog", {}, session);
    expect(catalog.reference_images.map((c) => c.value)).toEqual(["physical_dose", "reference_dose/physical_dose", "reference_dose_2/physical_dose"]);
    // A new patient replaces all results.
    state = await backend.request("data.load_phantom", { name: "TG119" }, session);
    expect(state.results).toMatchObject({ names: [], tags: [], groups: [], default: null });
  });
});
