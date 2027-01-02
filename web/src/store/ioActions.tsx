/**
 * Flows of package C: loading files, saving objects (download), snapshots, base data, log level,
 * UI mode, and the window-level hooks (warnings after a run, close-while-busy prompt).
 * The Qt counterparts are named in each function.
 */
import { BackendError, type AppInfo, type Backend, type ExportFormat, type ExportObject, type SessionState } from "../api";
import { ndarray } from "../api/codec";
import type { BaseDataKind, BaseDataAddResult, ExportKind, ExportKindSpec, ExportSaveParams, LoadKind, VoxelplanFiles } from "../api/protocol/io";
import { exportFormats, feature, isImageFile, loadAccept, structureFormatOf, unavailableImport } from "../components/io/capabilities";
import { describeDownload, downloadFile } from "../components/io/download";
import { askImportDicom, askLocalFolder } from "../components/io/DicomImportDialog";
import { askImportVoxelplan, askVoxelplanFiles } from "../components/io/VoxelplanImportDialog";
import { askExportKind, askExportParts } from "../components/io/ExportDialogs";
import { askImportImage } from "../components/io/ImportImageDialog";
import { canSave } from "../components/io/menuModel";
import { askPhantom } from "../components/io/PhantomDialog";
import { askYesNo, messageBox, promptText, showCritical, showInfo, showWarning } from "../components/io/messageBox";
import { sanitizeTag } from "../components/io/models";
import { askSaveFile, askSaveResult, type QuantityChoice } from "../components/io/SaveDialogs";
import { actions, log, storeInternals, useApp, type LogEntry } from "./appStore";
import { bumpBaseData, useIo, type LogThreshold } from "./ioStore";
import { resolvePendingChanges } from "./pendingChanges";
import { setUiMode, type UiMode } from "./uiMode";
import { useMemory } from "./memoryStore";

const { call, reportError } = storeInternals;

/** These are capacity hints; the worker supplies fresh allocator use at import time. */
function importMemoryHints() {
  const device = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return { probe_bytes: useMemory.getState().probeBytes, device_bytes: device ? device * 1024 ** 3 : null };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

type RunResult<T> = { ok: true; value: T } | { ok: false };

/**
 * Busy/progress wrapper like the store's `run` (which only reports success): the value of `fn` is
 * returned, `handled` may consume an error before the generic error dialog.
 */
async function runIo<T>(label: string, fn: () => Promise<T>, handled?: (err: unknown) => boolean): Promise<RunResult<T>> {
  if (useApp.getState().busy) return { ok: false };
  useApp.setState({ busy: label, progress: { label, fraction: null }, statusMessage: `${label}…` });
  const started = performance.now();
  try {
    const value = await fn();
    useApp.setState({ statusMessage: `${label} finished (${((performance.now() - started) / 1000).toFixed(1)} s)` });
    return { ok: true, value };
  } catch (err) {
    if (!handled?.(err)) reportError(label, err);
    return { ok: false };
  } finally {
    useApp.setState({ busy: null, progress: null });
  }
}

const errorText = (err: unknown): string => (err instanceof Error ? err.message : String(err));

/** Open the browser's file chooser; resolves with the file, or `null` when cancelled. Needs a user gesture. */
export function pickFile(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.style.display = "none";
    input.dataset.testid = "file-picker";
    const finish = (file: File | null) => {
      input.remove();
      resolve(file);
    };
    input.addEventListener("change", () => finish(input.files?.[0] ?? null));
    input.addEventListener("cancel", () => finish(null));
    document.body.appendChild(input);
    input.click();
  });
}

async function fileBytes(file: File) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  return ndarray(bytes, [bytes.length]);
}

// ---------------------------------------------------------------------------
// Loading (File menu, Workflow widget)
// ---------------------------------------------------------------------------

/** Qt `WorkflowWidget._on_load_file` after the file dialog. */
export async function loadFile(file: File): Promise<boolean> {
  const { info, state } = useApp.getState();
  let kind: LoadKind | undefined;
  let name: string | undefined;
  if (/\.(pln|hed|dos)$/i.test(file.name)) {
    await showInfo(
      "Voxelplan / KonRad",
      "The browser only gets this single file. Use Load Folder and choose the folder of this file, with its CT, structure and plan files. A dose (.dos, with its .hed header) can then be added to the patient that is already loaded: select \"Current CT\" in the import dialog.",
    );
    return false;
  }
  if (/\.dcm$/i.test(file.name)) {
    await showWarning("Load", "DICOM data is imported as a folder: use Load Folder and choose the folder with the CT slices.", "dicom-file-warning");
    return false;
  }
  const blocked = unavailableImport(info, file.name);
  if (blocked) {
    await showWarning("Load", blocked.reason ?? `${blocked.label} files cannot be loaded by this backend.`);
    return false;
  }
  if (isImageFile(file.name)) {
    const io = feature(info, "image_file_io");
    if (!io.available) {
      await showWarning("Load", io.reason ?? "Image files cannot be loaded by this backend.");
      return false;
    }
    const choice = await askImportImage(file.name, Boolean(state?.has.ct));
    if (!choice) return false;
    kind = choice.kind;
    // A dose becomes a result of its own, named by the dialog (the backend makes the name unique).
    name = choice.name;
  }
  const data = await fileBytes(file);
  log("info", `Reading ${file.name} (${(data.data.length / 1024).toFixed(0)} KiB) into the Python runtime of this browser tab`);
  return storeInternals.run(
    `Loading ${file.name}`,
    "data.load_file",
    { filename: file.name, data, ...(kind ? { kind } : {}), ...(kind === "dose" && name ? { name } : {}) },
    "data",
  );
}

/** The File menu / Load File button: file chooser, then {@link loadFile}. */
export async function chooseAndLoadFile(): Promise<boolean> {
  const file = await pickFile(loadAccept(useApp.getState().info));
  return file ? loadFile(file) : false;
}

/** Open the browser's folder chooser; resolves with its files (subfolders included), `[]` when cancelled. */
export function pickFolder(): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.webkitdirectory = true;
    input.style.display = "none";
    input.dataset.testid = "folder-picker";
    const finish = (files: File[]) => {
      input.remove();
      resolve(files);
    };
    input.addEventListener("change", () => finish(Array.from(input.files ?? [])));
    input.addEventListener("cancel", () => finish([]));
    document.body.appendChild(input);
    input.click();
  });
}

/** Whether `bytes` start like a DICOM Part 10 file (128-byte preamble, then "DICM"). */
export function isDicomBytes(bytes: Uint8Array): boolean {
  return bytes.length >= 132 && bytes[128] === 0x44 && bytes[129] === 0x49 && bytes[130] === 0x43 && bytes[131] === 0x4d;
}

/** Uploads above this size ask first: the browser runtime holds them in its 4 GB memory while importing. */
export const DICOM_UPLOAD_WARN_BYTES = 1024 ** 3;

/**
 * Qt `_open_dicom_import_dialog` for files of a chosen folder: upload the DICOM files among them
 * (others are left out), scan, ask what to import (Import DICOM dialog) and import it.
 */
export async function loadDicomFolder(files: File[]): Promise<boolean> {
  const title = "Load Folder";
  const { info } = useApp.getState();
  const dicom = feature(info, "dicom_import");
  if (!dicom.available) {
    await showWarning(title, dicom.reason ?? "DICOM folders cannot be imported by this backend.");
    return false;
  }
  const visible = files.filter((f) => !f.name.startsWith("."));
  const total = visible.reduce((sum, f) => sum + f.size, 0);
  if (total > DICOM_UPLOAD_WARN_BYTES && !(await askYesNo(title, `The folder holds ${(total / 1024 ** 3).toFixed(1)} GB. Importing it may exceed the memory of the browser runtime. Continue?`, "dicom-size-question"))) {
    return false;
  }
  let noDicom = false;
  const scan = await runIo(
    "Scanning DICOM folder",
    async () => {
      const upload = [];
      for (const file of visible) {
        // The preamble first, so large non-DICOM files of the folder are never read.
        if (!isDicomBytes(new Uint8Array(await file.slice(0, 132).arrayBuffer()))) continue;
        const bytes = new Uint8Array(await file.arrayBuffer());
        upload.push({ name: file.webkitRelativePath || file.name, data: ndarray(bytes, [bytes.length]) });
      }
      if (!upload.length) {
        noDicom = true;
        return null;
      }
      const mib = upload.reduce((sum, f) => sum + f.data.data.length, 0) / 1024 ** 2;
      log("info", `Reading ${upload.length} DICOM file(s) (${mib.toFixed(1)} MiB) into the Python runtime of this browser tab`);
      return call("data.scan_dicom", { files: upload });
    },
    (err) => (noDicom = err instanceof BackendError && err.code === "no_dicom"),
  );
  if (noDicom) {
    await showWarning(
      title,
      "No DICOM data was found in this folder. Folders of image files (CT and binary masks) can only be imported in the desktop GUI.",
      "dicom-none-warning",
    );
    return false;
  }
  if (!scan.ok || scan.value === null) return false;
  const catalog = scan.value;
  if (!catalog.series.length) {
    void call("data.discard_dicom", {}).catch(() => undefined);
    await showWarning("Import DICOM", "No CT series found in this folder.", "dicom-no-ct-warning");
    return false;
  }
  const selection = await askImportDicom(catalog);
  if (!selection) {
    void call("data.discard_dicom", {}).catch(() => undefined);
    return false;
  }
  return storeInternals.run("Importing DICOM", "data.import_dicom", selection, "data", (err) => {
    if (!(err instanceof BackendError && err.code === "dicom_decoder_missing")) return false;
    log("warning", `Import DICOM: ${err.message}`);
    void showWarning("Import DICOM", err.message, "dicom-decoder-warning");
    return true;
  });
}

/** Most files a folder may hold for the Voxelplan classification (`browser_files` of the backend refuses more). */
export const VOXELPLAN_MAX_FILES = 10000;

/** Local Voxelplan files bypass the byte-array upload path entirely. */
export async function loadVoxelplanFolder(files: File[], classified: VoxelplanFiles): Promise<boolean> {
  const title = "Voxelplan / KonRad";
  const { backend } = useApp.getState();
  if (!backend?.mountFiles || !backend.unmountFiles) return false;
  const selected = await askVoxelplanFiles(classified);
  if (!selected) return false;
  // The scan compares the series of the folder with the CT of the workspace at this moment.
  const hasCt = Boolean(useApp.getState().state?.has.ct);
  let directory: string | null = null;
  try {
    const scan = await runIo("Scanning Voxelplan headers", async () => {
      directory = await backend.mountFiles!(selected.map((index) => files[index]!));
      return call("data.scan_voxelplan", { directory });
    });
    if (!scan.ok) return false;
    if (!scan.value.patients.length) {
      await showWarning(title, "No patient found in the selected files.");
      return false;
    }
    const budget = await call("data.voxelplan_memory", { memory_context: importMemoryHints() });
    const selection = await askImportVoxelplan(scan.value, budget, hasCt);
    if (!selection) return false;
    return await storeInternals.run("Importing Voxelplan", "data.import_voxelplan", { selection, memory_context: importMemoryHints() }, "data", (err) => {
      // Structures or a plan onto a CT of another grid (the dialog only offers them if a series matches).
      if (!(err instanceof BackendError && err.code === "grid_mismatch")) return false;
      log("warning", `Import Voxelplan: ${err.message}`);
      useApp.setState({ statusMessage: "Importing Voxelplan failed" });
      void showWarning(title, err.message, "voxelplan-import-warning");
      return true;
    });
  } finally {
    try { await call("data.discard_voxelplan", {}); }
    finally { if (directory) await backend.unmountFiles(directory); }
  }
}

let localFolderNoticeShown = false;

/**
 * Whether a chosen folder holds DICOM, as the desktop's `folder_kind` decides: a `.dcm` file or
 * a file with the DICOM preamble. Only the first 132 bytes of each file are read.
 */
export async function folderHasDicom(files: File[]): Promise<boolean> {
  const visible = files.filter((f) => !f.name.startsWith("."));
  if (visible.some((f) => /\.dcm$/i.test(f.name))) return true;
  for (const file of visible) {
    if (isDicomBytes(new Uint8Array(await file.slice(0, 132).arrayBuffer()))) return true;
  }
  return false;
}

/** Whether the backend reads Voxelplan folders: local mounts and the method that classifies the file names. */
export function supportsVoxelplanFolders(backend: Pick<Backend, "mountFiles" | "unmountFiles"> | null | undefined, info: Pick<AppInfo, "methods"> | null | undefined): boolean {
  return Boolean(backend?.mountFiles && backend.unmountFiles && info?.methods?.includes("data.voxelplan_files"));
}

/** What is known of the Voxelplan files of a chosen folder (from the file names only). */
export interface VoxelplanProbe {
  /** The backend reads Voxelplan folders at all. */
  supported: boolean;
  /** Classification of the files, `null` if the backend cannot or the folder has too many files to classify. */
  files: VoxelplanFiles | null;
  tooMany: boolean;
}

/** A Voxelplan folder has files named after a patient; a lone `.hed` / `.dos` of another name is only a dose. */
export function hasVoxelplanData(probe: VoxelplanProbe): boolean {
  return probe.files?.files.some((f) => f.patient !== "") ?? false;
}

/** What Load Folder does with a folder (Qt `_on_load_folder`: the kinds it matches, asking if several). */
export type FolderRoute =
  | { action: "voxelplan"; files: VoxelplanFiles }
  | { action: "dicom" }
  | { action: "ask"; files: VoxelplanFiles }
  | { action: "none"; message: string };

const IMAGE_FOLDER_NOTE = "Folders of image files (CT and binary masks) can only be imported in the desktop GUI.";

/** Why a folder with neither DICOM nor Voxelplan data cannot be imported, and what to do instead. */
export function noFolderDataMessage(probe: VoxelplanProbe): string {
  if (!probe.supported) {
    return `No DICOM data was found in this folder. Voxelplan / KonRad folders are not supported by this backend. ${IMAGE_FOLDER_NOTE}`;
  }
  if (probe.tooMany) {
    return `No DICOM data was found in this folder, and it holds more than ${VOXELPLAN_MAX_FILES.toLocaleString("en-US")} files, too many to look for Voxelplan / KonRad data. Choose the folder of one patient.`;
  }
  const nested = probe.files?.nested_voxelplan ?? [];
  if (nested.length) {
    const folders = nested.map((name) => `"${name}"`).join(", ");
    return `No DICOM or Voxelplan / KonRad data was found directly in this folder. Voxelplan / KonRad files were found in ${nested.length === 1 ? "the subfolder" : "the subfolders"} ${folders}. Only files directly in the chosen folder are read, so choose ${nested.length === 1 ? "that folder" : "one of these folders"} instead.`;
  }
  return `No DICOM series or Voxelplan / KonRad data was found in this folder. Voxelplan / KonRad files are only read directly in the chosen folder, not from subfolders. ${IMAGE_FOLDER_NOTE}`;
}

/** Decide what to do with a chosen folder. Both kinds: the user is asked; neither: no silent fallback. */
export function folderRoute(probe: VoxelplanProbe, hasDicom: boolean): FolderRoute {
  const voxelplan = hasVoxelplanData(probe) ? probe.files : null;
  if (voxelplan && hasDicom) return { action: "ask", files: voxelplan };
  if (voxelplan) return { action: "voxelplan", files: voxelplan };
  if (hasDicom) return { action: "dicom" };
  return { action: "none", message: noFolderDataMessage(probe) };
}

/** Classify the Voxelplan files of a folder by name (before any bytes are read); `null` if that failed. */
async function probeVoxelplan(files: File[]): Promise<VoxelplanProbe | null> {
  const { backend, info } = useApp.getState();
  if (!supportsVoxelplanFolders(backend, info)) return { supported: false, files: null, tooMany: false };
  if (files.length > VOXELPLAN_MAX_FILES) return { supported: true, files: null, tooMany: true };
  const classified = await runIo("Checking folder file types", () => call("data.voxelplan_files", {
    files: files.map((f) => ({ name: f.webkitRelativePath || f.name, size: f.size })),
  }));
  return classified.ok ? { supported: true, files: classified.value, tooMany: false } : null;
}

/**
 * Qt `_ask_folder_kind`: the kinds ordered by how common the format is, so DICOM (the default)
 * before the in-house Voxelplan / KonRad format; `null` when cancelled.
 */
export async function askFolderKind(): Promise<"voxelplan" | "dicom" | null> {
  const answer = await messageBox({
    title: "Load Folder",
    icon: "question",
    text: "This folder holds DICOM files and Voxelplan / KonRad data. Which should be imported?",
    buttons: [
      { id: "dicom", label: "DICOM", primary: true },
      { id: "voxelplan", label: "Voxelplan / KonRad" },
      { id: "cancel", label: "Cancel", reject: true },
    ],
    testId: "folder-kind-question",
  });
  return answer === "voxelplan" || answer === "dicom" ? answer : null;
}

/**
 * Explain local access before the first picker, then import the folder as Qt's Load Folder does:
 * the Voxelplan / KonRad files are classified by name first (no bytes are read), DICOM by its
 * preamble. Both kinds ask which to import; a folder with neither explains why (no fallback to
 * the DICOM import, whose "no DICOM data" warning is only for folders that look like DICOM).
 */
export async function chooseAndLoadFolder(): Promise<boolean> {
  let files: File[];
  if (localFolderNoticeShown) {
    files = await pickFolder();
  } else {
    const picked = await askLocalFolder(pickFolder);
    if (picked === null) return false;
    localFolderNoticeShown = true;
    files = await picked.files;
  }
  if (!files.length) return false;
  try {
    const probe = await probeVoxelplan(files);
    if (!probe) return false;
    const route = folderRoute(probe, await folderHasDicom(files));
    if (route.action === "none") {
      await showWarning("Load Folder", route.message, "folder-none-warning");
      return false;
    }
    if (route.action === "dicom") return await loadDicomFolder(files);
    const kind = route.action === "ask" ? await askFolderKind() : "voxelplan";
    if (!kind) return false;
    return kind === "dicom" ? await loadDicomFolder(files) : await loadVoxelplanFolder(files, route.files);
  } catch (error) {
    reportError("Load Folder", error);
    return false;
  }
}

/** Qt `_on_load_dij` after the file dialog. */
export async function loadDijFile(file: File): Promise<boolean> {
  const data = await fileBytes(file);
  const result = await runIo(
    "Loading dose influence",
    () => call("data.load_dij", { filename: file.name, data }),
    (err) => {
      if (err instanceof BackendError && err.code === "no_dij") {
        void showWarning("Load Dij", "No dose-influence matrix found in the file.");
        return true;
      }
      return false;
    },
  );
  if (!result.ok) return false;
  useApp.setState({ state: result.value });
  return true;
}

export async function chooseAndLoadDij(): Promise<boolean> {
  const file = await pickFile(".mat");
  return file ? loadDijFile(file) : false;
}

// ---------------------------------------------------------------------------
// Saving (File menu; Qt `_workflow_widget.py:1489-1701`)
// ---------------------------------------------------------------------------

async function performSave(title: string, params: ExportSaveParams): Promise<boolean> {
  const out = await runIo(`${title}`, async () => {
    const result = await call("export.save", params);
    return { result, saved: downloadFile(result) };
  });
  if (!out.ok) return false;
  const text = describeDownload(out.value.result, out.value.saved);
  log("info", `${title}: saved ${text}`);
  useApp.setState({ statusMessage: `${title}: saved ${text}` });
  void showInfo(title, `Saved:\n${text}`, "saved-dialog");
  return true;
}

function formatsFor(object: ExportObject): ExportFormat[] {
  return exportFormats(useApp.getState().info, object);
}

export async function savePlan(): Promise<boolean> {
  const title = "Save Plan";
  if (!useApp.getState().state?.has.pln) {
    await showWarning(title, "No pln available to save.");
    return false;
  }
  if (!(await resolvePendingChanges(title))) return false;
  const choice = await askSaveFile({ title, formats: formatsFor("pln"), basename: "pln" });
  return choice ? performSave(title, { object: "pln", format: choice.format.format, basename: choice.basename }) : false;
}

export async function saveDij(): Promise<boolean> {
  const title = "Save Dij";
  if (!useApp.getState().state?.has.dij) {
    await showWarning(title, "No dij available to save.");
    return false;
  }
  const choice = await askSaveFile({ title, formats: formatsFor("dij"), basename: "dij" });
  return choice ? performSave(title, { object: "dij", format: choice.format.format, basename: choice.basename }) : false;
}

export async function saveCst(): Promise<boolean> {
  const title = "Save CST";
  const state = useApp.getState().state;
  if (!state?.has.cst) {
    await showWarning(title, "No cst available to save.");
    return false;
  }
  const choice = await askSaveFile({ title, formats: formatsFor("cst"), basename: "cst" });
  if (!choice) return false;
  const hasObjectives = state.structures.some((s) => (s.num_objectives ?? 0) > 0);
  if (hasObjectives && choice.format.keeps_objectives === false) {
    const answer = await messageBox({
      title,
      icon: "warning",
      text: `The ${choice.format.label} format cannot store objectives; only the structure masks will be exported. Continue?`,
      buttons: [
        { id: "ok", label: "OK", primary: true },
        { id: "cancel", label: "Cancel", reject: true },
      ],
      testId: "objectives-warning",
    });
    if (answer !== "ok") return false;
  }
  const structure_format = structureFormatOf(choice.format);
  return performSave(title, {
    object: "cst",
    format: choice.format.format,
    ...(structure_format ? { structure_format } : {}),
    basename: choice.basename,
  });
}

/**
 * Exportable quantities: the full quantities of every result by their component keys,
 * "<label> (<key>)" like Qt's Save Result checklist.
 */
export function resultQuantityChoices(state: SessionState | null): QuantityChoice[] {
  if (!state) return [];
  const groups = state.results?.groups;
  if (groups) {
    return groups.flatMap((g) =>
      g.components
        .filter((c) => c.kind === "full")
        .map((c) => ({ key: c.key, text: g.tag ? c.key : `${g.meta_label} (${c.key})` })),
    );
  }
  return state.quantities.map((key) => ({ key, text: key }));
}

/** How several quantities are packed (PROTOCOL.md v1 amendment 3): `mat` is one `resultGUI`, the others zip. */
function resultArchiveNote(format: ExportFormat): string {
  return format.format === "mat"
    ? "All selected quantities are written into one resultGUI file."
    : "Several quantities are saved together in a zip archive.";
}

export async function saveResult(): Promise<boolean> {
  const title = "Save Result";
  const state = useApp.getState().state;
  // Any result can be saved, also without an active one (`actions.save_result`).
  if (!state || !canSave(state, "save_result", "result")) {
    await showWarning(title, "No result available to save.");
    return false;
  }
  const quantities = resultQuantityChoices(state);
  if (!quantities.length) {
    await showWarning(title, "The result has no exportable image quantities.");
    return false;
  }
  const picked = await askSaveResult(quantities);
  if (!picked) return false;
  const { keys, doseGrid } = picked;
  const choice = await askSaveFile({
    title,
    formats: formatsFor("result"),
    basename: keys.length === 1 ? keys[0].replace(/\//g, "_") : "result",
    note: keys.length > 1 ? resultArchiveNote : undefined,
  });
  return choice
    ? performSave(title, { object: "result", format: choice.format.format, quantities: keys, dose_grid: doseGrid, basename: choice.basename })
    : false;
}

export async function saveWorkspace(): Promise<boolean> {
  const title = "Save Workspace";
  if (!useApp.getState().state?.has.ct) {
    await showWarning(title, "Load a CT before saving a workspace.");
    return false;
  }
  if (!(await resolvePendingChanges(title))) return false;
  const choice = await askSaveFile({ title, formats: formatsFor("workspace"), basename: "workspace" });
  return choice ? performSave(title, { object: "workspace", format: choice.format.format, basename: choice.basename }) : false;
}

// ---------------------------------------------------------------------------
// Export (Qt `WorkflowWidget.export` / `export_kind`): DICOM, binary images, workspace
// ---------------------------------------------------------------------------

async function exportKinds(title: string): Promise<ExportKindSpec[] | null> {
  try {
    return (await call("export.options", {})).kinds;
  } catch (err) {
    reportError(title, err);
    return null;
  }
}

/** The workflow's Export…: ask what to export, then {@link exportKind}. */
export async function exportPatient(): Promise<boolean> {
  const kinds = await exportKinds("Export");
  if (!kinds) return false;
  const kind = await askExportKind(kinds);
  return kind ? exportKind(kind, kinds) : false;
}

/** File > Export DICOM… / Export Binary…, and the second step of Export…: parts, then download. */
export async function exportKind(kind: ExportKind, known?: ExportKindSpec[]): Promise<boolean> {
  const kinds = known ?? (await exportKinds("Export"));
  const spec = kinds?.find((k) => k.kind === kind);
  if (!spec) return false;
  const title = `Export ${spec.label}`;
  if (!spec.available) {
    await showWarning(title, `Not available: ${spec.reason}`);
    return false;
  }
  // The plan form's edits belong to the exported plan (as for Save Workspace).
  if (!(await resolvePendingChanges(title))) return false;
  const choice = await askExportParts(spec);
  if (!choice) return false;
  const out = await runIo(title, async () => {
    const result = await call("export.bundle", { ...choice.selection, basename: choice.basename });
    return { result, saved: downloadFile(result) };
  });
  if (!out.ok) return false;
  const text = describeDownload(out.value.result, out.value.saved);
  log("info", `${title}: saved ${text}`);
  useApp.setState({ statusMessage: `${title}: saved ${text}` });
  void showInfo(title, `Saved:\n${text}`, "saved-dialog");
  return true;
}

// ---------------------------------------------------------------------------
// Snapshot Result (Qt `_on_save_result`)
// ---------------------------------------------------------------------------

export async function snapshotResult(): Promise<boolean> {
  const title = "Snapshot Result";
  const { state } = useApp.getState();
  const plan = state?.plan;
  const fallback = plan ? `${plan.radiation_mode}_${plan.num_of_fractions}fx` : "result";
  const text = await promptText({
    title,
    label: "Name for this result snapshot:",
    value: state?.results?.default_tag || fallback,
  });
  if (text === null) return false;
  const tag = sanitizeTag(text);
  if (!tag) return false;
  // A snapshot is a result of its own; the active result cannot be snapshotted onto itself.
  if (state?.results && tag === state.results.active) {
    await showWarning(title, `'${tag}' is the name of the active result and cannot be used as a snapshot name.`);
    return false;
  }
  const out = await runIo(title, () => call("workflow.snapshot", { tag }));
  if (!out.ok) return false;
  useApp.setState({ state: out.value.state });
  log("info", `Saved result snapshot '${out.value.tag}'`);
  await storeInternals.reloadQuantities();
  return true;
}

// ---------------------------------------------------------------------------
// Base data (Qt `menus/_base_data.py`)
// ---------------------------------------------------------------------------

export const BASE_DATA_LABELS: Record<Exclude<BaseDataKind, "phantoms">, string> = {
  machines: "machine",
  rbe_tables: "RBE table",
  stopping_power_tables: "stopping power table",
};

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Base data was added or removed (Qt `base_data_changed`): the plan widgets refetch their options. */
async function baseDataChanged(): Promise<void> {
  bumpBaseData();
  try {
    // `state.revisions.base_data` is what the plan widgets watch.
    useApp.setState({ state: await call("session.state", {}) });
  } catch {
    /* the next state event carries it */
  }
}

/**
 * Qt `add_base_data_interactively`: validate the file, resolve name clashes by asking, add it.
 * Resolves with the added row, or `null` when cancelled or invalid.
 */
export async function addBaseDataFile(kind: Exclude<BaseDataKind, "phantoms">, file: File): Promise<BaseDataAddResult | null> {
  const label = BASE_DATA_LABELS[kind];
  const title = `Add ${capitalize(label)}`;
  const data = await fileBytes(file);
  let probe: BaseDataAddResult;
  try {
    probe = await call("base_data.add", { kind, filename: file.name, data, dry_run: true });
  } catch (err) {
    await showCritical(title, `Could not read a ${label} from\n${file.name}\n\n${errorText(err)}`);
    return null;
  }
  let name = probe.suggested_name;
  let overwrite = false;
  for (;;) {
    try {
      const added = await call("base_data.add", {
        kind,
        filename: file.name,
        data,
        name,
        radiation_mode: probe.radiation_mode,
        overwrite,
      });
      await baseDataChanged();
      return added;
    } catch (err) {
      if (!(err instanceof BackendError && err.code === "name_clash")) {
        await showCritical(title, errorText(err));
        return null;
      }
    }
    const clash = (await call("base_data.add", { kind, filename: file.name, data, name, radiation_mode: probe.radiation_mode, dry_run: true })).clash;
    let prompt: string;
    if (clash?.source === "user") {
      const answer = await messageBox({
        title,
        icon: "question",
        text: `A ${label} named '${name}' was already added.\nReplace it?`,
        buttons: [
          { id: "yes", label: "Yes" },
          { id: "no", label: "No", primary: true },
          { id: "cancel", label: "Cancel", reject: true },
        ],
        testId: "replace-dialog",
      });
      if (answer === "cancel") return null;
      if (answer === "yes") {
        overwrite = true;
        continue;
      }
      prompt = `Name to add the ${label} under:`;
    } else {
      prompt = `A ${label} named '${name}' ships with pyRadPlan.\nName to add the ${label} under:`;
    }
    const entered = await promptText({ title, label: <PromptLines text={prompt} />, value: name });
    const trimmed = entered?.trim();
    if (!trimmed) return null;
    name = trimmed;
    overwrite = false;
  }
}

/** The Base Data menu's Add entries: file chooser, add, confirmation (Qt `BaseDataMenu.add`). */
export async function chooseAndAddBaseData(kind: Exclude<BaseDataKind, "phantoms">): Promise<boolean> {
  const file = await pickFile(".mat");
  if (!file) return false;
  const added = await addBaseDataFile(kind, file);
  if (!added) return false;
  await showInfo("Base Data", `Added the ${BASE_DATA_LABELS[kind]} '${added.row?.file ?? added.suggested_name}'.`, "base-data-added");
  return true;
}

export async function removeBaseDataFile(kind: Exclude<BaseDataKind, "phantoms">, file: string, name: string): Promise<boolean> {
  const confirmed = await askYesNo(
    "Remove Base Data",
    `Remove the ${BASE_DATA_LABELS[kind]} '${name}'?\nIts file is deleted from your base data folder.`,
    "remove-dialog",
  );
  if (!confirmed) return false;
  try {
    await call("base_data.remove", { kind, file });
  } catch (err) {
    await showCritical("Remove Base Data", errorText(err));
    return false;
  }
  await baseDataChanged();
  return true;
}

/**
 * Download example cases one after the other. `next` is told each case before it starts and ends the
 * run by returning false. Resolves with the error that stopped it, else `null`.
 */
export async function downloadCases(names: string[], next: (name: string, index: number) => boolean): Promise<string | null> {
  let error: string | null = null;
  const run = await runIo(
    "Downloading example data",
    async () => {
      for (const [index, name] of names.entries()) {
        if (!next(name, index)) return;
        useApp.setState({ progress: { label: `Downloading ${name}`, fraction: null } });
        await call("datasets.download", { name });
      }
    },
    (err) => {
      error = errorText(err);
      return true;
    },
  );
  return run.ok ? null : (error ?? "Another task is running.");
}

/** Delete the downloaded files of a case or dataset *name*, after asking (Qt `DatasetTab.remove_selected`). */
export async function removeExampleData(name: string, count: number, size: string): Promise<boolean> {
  const what = count === 1 ? `'${name}'` : `${count} cases of '${name}'`;
  if (!(await askYesNo("Remove Example Data", `Delete the downloaded files of ${what} (${size})?\nThey can be downloaded again.`, "remove-dialog"))) return false;
  try {
    await call("datasets.remove", { name });
  } catch (err) {
    await showCritical("Remove Example Data", errorText(err));
    return false;
  }
  return true;
}

/** Fetch the phantom list for the File menu (a v0 backend falls back to `info.phantoms`). */
export async function refreshPhantoms(): Promise<void> {
  const { backend, session, info } = useApp.getState();
  if (!backend || !session || !info?.capabilities) return;
  try {
    const listing = await call("base_data.list", { kind: "phantoms" });
    useIo.setState({ phantoms: { rows: listing.rows, folders: listing.folders } });
  } catch {
    useIo.setState({ phantoms: null });
  }
}

/** Qt `WorkflowWidget._on_load_phantom`: choose one of the curated phantoms, then load it. */
export async function chooseAndLoadPhantom(): Promise<boolean> {
  let listing;
  try {
    listing = await call("data.provided_phantoms", {});
  } catch (err) {
    reportError("Load Example Case", err);
    return false;
  }
  const name = await askPhantom(listing.phantoms, listing.note);
  if (name === null) return false;
  return actions.loadPhantom(name);
}

// ---------------------------------------------------------------------------
// UI mode, log level, settings
// ---------------------------------------------------------------------------

/** Qt `FileMenu._on_ui_mode`: set the mode and mirror it to the backend's `gui.ui_mode`. */
export async function chooseUiMode(mode: UiMode): Promise<void> {
  setUiMode(mode);
  const { backend, session, info } = useApp.getState();
  if (!backend || !session || !info?.capabilities) return;
  try {
    await call("app.settings_set", { section: "gui", values: { ui_mode: mode } });
  } catch {
    /* the mode is held by the frontend; a backend without a gui section does not matter */
  }
}

/** Qt log combo: filter the console and set the backend's `pyRadPlan` logger level. */
export async function setLogLevel(level: LogThreshold): Promise<void> {
  useIo.setState({ logLevel: level });
  const { session, info } = useApp.getState();
  if (!session || !info?.methods?.includes("session.log_level")) return;
  try {
    await call("session.log_level", { level });
  } catch (err) {
    log("warning", `Could not set the log level: ${errorText(err)}`);
  }
}

/** Merge the backend's log records after the newest one the console has (`session.history`). */
export async function fetchLogHistory(): Promise<void> {
  const { session, info, logs } = useApp.getState();
  if (!session || !info?.methods?.includes("session.history")) return;
  const since = logs.reduce((m, l) => Math.max(m, l.seq ?? 0), 0);
  try {
    const history = await call("session.history", { since });
    if (!history.log.length) return;
    const known = new Set(logs.map((l) => l.seq).filter((s): s is number => s !== undefined));
    const entries: LogEntry[] = history.log
      .filter((r) => r.seq !== undefined && !known.has(r.seq) && !r.repeat)
      .map((r) => ({ id: -1_000_000 - (r.seq ?? 0), time: new Date(), level: r.level, message: r.message, logger: r.logger, seq: r.seq }));
    if (entries.length) useApp.setState((s) => ({ logs: [...entries, ...s.logs].slice(-2000) }));
  } catch {
    /* history is a convenience */
  }
}

/** Adopt the backend's `gui.ui_mode` (a configured native backend may start in the educational mode). */
export async function adoptBackendUiMode(): Promise<void> {
  const { info, session } = useApp.getState();
  if (!session || !info?.methods?.includes("app.settings")) return;
  try {
    const { sections } = await call("app.settings", {});
    const mode = sections.find((s) => s.id === "gui")?.form.values.ui_mode;
    if (mode === "default" || mode === "educational") setUiMode(mode);
  } catch {
    /* keep the frontend default */
  }
}

// ---------------------------------------------------------------------------
// Window-level hooks
// ---------------------------------------------------------------------------

/**
 * Warnings the backend logs while an operation runs are shown once afterwards (Qt
 * `_show_pending_warnings`), and the browser asks before the page is closed while busy (Qt
 * `closeEvent`: "Computation running … Quit anyway?"). Returns the cleanup function.
 */
export function installWindowHooks(): () => void {
  const pending: string[] = [];
  let attached: unknown = null;
  let detach: () => void = () => {};

  const attach = (backend: ReturnType<typeof useApp.getState>["backend"]) => {
    if (backend === attached) return;
    detach();
    attached = backend;
    detach = backend
      ? backend.subscribe((event) => {
          // Only algorithm warning reports, as Qt's WarningReport (not every logged warning).
          if (event.event === "log" && event.report && useApp.getState().busy !== null && !pending.includes(event.message)) {
            pending.push(event.message);
          }
        })
      : () => {};
  };
  attach(useApp.getState().backend);

  const checkSession = (s: ReturnType<typeof useApp.getState>) => {
    if (s.session && s.info && s.session !== handledSession) {
      handledSession = s.session;
      void onSession();
    }
  };
  const unsubscribe = useApp.subscribe((s, prev) => {
    attach(s.backend);
    if (prev.busy === null && s.busy !== null) pending.length = 0;
    if (prev.busy !== null && s.busy === null && pending.length) {
      void showWarning("Warning", pending.splice(0).join("\n\n"), "run-warnings");
    }
    checkSession(s);
  });
  checkSession(useApp.getState());

  const beforeUnload = (event: BeforeUnloadEvent) => {
    if (useApp.getState().busy === null) return;
    event.preventDefault();
    event.returnValue = "A computation is still running. Quit anyway?";
  };
  window.addEventListener("beforeunload", beforeUnload);

  return () => {
    unsubscribe();
    detach();
    window.removeEventListener("beforeunload", beforeUnload);
  };
}

let handledSession: string | null = null;

/** Work to do once per session: log level, history, phantom list, backend UI mode. */
async function onSession(): Promise<void> {
  await setLogLevel(useIo.getState().logLevel);
  await Promise.all([fetchLogHistory(), refreshPhantoms(), adoptBackendUiMode()]);
}

function PromptLines(props: { text: string }) {
  return <span style={{ whiteSpace: "pre-wrap" }}>{props.text}</span>;
}
