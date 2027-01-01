/**
 * v1 protocol types of package C: files, base data, settings, licenses, log level and
 * snapshots (PROTOCOL.md "v1", sections App, Session, Data and files, Base data, Workflow).
 */

import type {
  ExportObject,
  FileResult,
  FormSchema,
  LogHistoryEntry,
  LogLevel,
  NDArray,
  SessionState,
} from "../protocol";

// ---------------------------------------------------------------------------
// app.licenses / app.settings
// ---------------------------------------------------------------------------

export interface LicenseRow {
  name: string;
  version: string;
  license: string;
}

export interface LicenseDetail extends LicenseRow {
  /** `null`: no license text shipped with the distribution. */
  text: string | null;
}

export type SettingsSectionId = "general" | "xp" | "ai" | "gui";

export interface SettingsSection {
  id: SettingsSectionId;
  title: string;
  form: FormSchema;
}

export interface SettingsResult {
  sections: SettingsSection[];
}

// ---------------------------------------------------------------------------
// export.save / data.load_*
// ---------------------------------------------------------------------------

export interface ExportSaveParams {
  object: ExportObject;
  format: string;
  /** Component keys, `object: "result"` only; default all full quantities. */
  quantities?: string[];
  structure_format?: "rtstruct" | "seg" | "layers";
  basename?: string;
  /**
   * `object: "result"` only (v1 amendment 39), default `true`: write the quantities on the grid
   * they are stored on (the dose grid of a plan result); `false` resamples them onto the CT grid.
   * A quantity stored on the CT grid, and the `mat` format (always CT grid), ignore it.
   */
  dose_grid?: boolean;
}

export type LoadKind = "auto" | "ct_new" | "ct_replace" | "structures" | "dose";

export interface LoadFileParams {
  filename: string;
  data: NDArray<Uint8Array>;
  kind?: LoadKind;
  /** Result name of a dose import (`kind: "dose"`); default: the file stem. */
  name?: string;
}

// ---------------------------------------------------------------------------
// base_data.*
// ---------------------------------------------------------------------------

export type BaseDataKind = "machines" | "rbe_tables" | "stopping_power_tables" | "phantoms";
export type BaseDataSource = "bundled" | "user" | "shared";

export interface BaseDataFolder {
  source: BaseDataSource;
  label: string;
  path: string;
}

/** A curated phantom of `data.provided_phantoms` (Python `pyRadPlan.io.ProvidedPhantom`). */
export interface ProvidedPhantom {
  name: string;
  /** Shipped with pyRadPlan, in a folder of `settings.provided_phantoms_path`, or of an example dataset. */
  source: "bundled" | "provided" | "dataset";
  /** On the computer of the backend, or to be downloaded by it first. */
  location: "local" | "download";
  /** The file, or the web page of the dataset if it must be downloaded first. */
  path: string;
  /** Size of the download in bytes. This and the fields below are absent before amendment 41. */
  size?: number | null;
  /** Heading to list it under, e.g. the name of the dataset. */
  group?: string;
  description?: string;
  license?: string;
  citation?: string;
  homepage?: string;
}

/** A case of `datasets.list` (Python `pyRadPlan.datasets.DownloadableCase`). */
export interface ExampleCase {
  /** `"<dataset>/<label>"`, for `datasets.download`, `datasets.remove` and `data.load_phantom`. */
  name: string;
  label: string;
  description: string;
  license: string;
  citation: string;
  /** Bytes. */
  size: number;
  /** Whether the backend has the file. */
  downloaded: boolean;
  path: string;
}

/** An example dataset of `datasets.list` (Python `pyRadPlan.datasets.ExampleDataset`). */
export interface ExampleDataset {
  name: string;
  description: string;
  license: string;
  citation: string;
  homepage: string;
  /** Kind of source, e.g. `"HuggingFace"`. */
  source: string;
  version: string;
  folder: string;
  /** Why nothing can be downloaded, `null` if it can. */
  blocked: string | null;
  cases: ExampleCase[];
}

export interface BaseDataRow {
  name: string;
  file: string;
  source: BaseDataSource;
  removable: boolean;
  radiation_mode?: string;
  model?: string;
  tissue_classes?: string;
  reference?: string;
  /** Why the file is unreadable (the row is listed in orange). */
  problem?: string | null;
  /** Absolute path of the file (the row tooltip). */
  path?: string;
}

export interface BaseDataList {
  kind: BaseDataKind;
  folders: BaseDataFolder[];
  rows: BaseDataRow[];
}

// ---------------------------------------------------------------------------
// data.scan_dicom / data.import_dicom (v1 amendment 32)
// ---------------------------------------------------------------------------

export interface DicomUploadFile {
  /** File name, may carry the relative path within the chosen folder. */
  name: string;
  data: NDArray<Uint8Array>;
}

export interface DicomSeriesEntry {
  series_uid: string;
  description: string;
  num_slices: number;
}

export interface DicomStructEntry {
  /** File name in the upload, passed back as `struct_file`. */
  file: string;
  modality: string;
  label: string;
  structure_names: string[];
}

export interface DicomDoseEntry {
  /** File name in the upload, passed back as `dose_file`. */
  file: string;
  summation: string;
  description: string;
}

export interface DicomCatalog {
  series: DicomSeriesEntry[];
  structs: DicomStructEntry[];
  doses: DicomDoseEntry[];
}

export interface DicomSelection {
  /** `null`: the importer's choice. */
  series_uid?: string | null;
  /** `null` skips the structures. */
  struct_file?: string | null;
  load_dose?: boolean;
  /** `null`: the plan's physical dose (importer's choice). */
  dose_file?: string | null;
  /**
   * Keep the dose on the grid of its file (default `true`, v1 amendment 39) instead of resampling
   * it onto the CT grid; a dose whose axes are rotated against the CT is resampled either way.
   */
  own_grid?: boolean;
  /**
   * The plan takes the grid of the dose as its dose grid (default `false`); only with `own_grid`.
   * Only the voxel size is taken if the grid does not cover the structures with objectives.
   */
  adopt_dose_grid?: boolean;
}

// ---------------------------------------------------------------------------
// export.options / export.bundle (v1 amendment 33)
// ---------------------------------------------------------------------------

export type ExportKind = "dicom" | "binary" | "workspace";

export interface ExportPart {
  id: string;
  label: string;
  available: boolean;
  reason: string | null;
  /** Checked when the dialog opens. */
  default: boolean;
  /** Always exported (the CT of a workspace). */
  locked: boolean;
}

export interface ExportDose {
  /** Result component key, e.g. `physical_dose` or `first/rbe_x_dose`. */
  key: string;
  label: string;
  result: string;
}

export interface ExportChoice {
  value: string;
  label: string;
  available: boolean;
  reason: string | null;
}

export type ExportOption =
  | { id: string; label: string; type: "bool"; value: boolean; tooltip?: string }
  | { id: string; label: string; type: "choice"; value: string; choices: ExportChoice[] };

export interface ExportKindSpec {
  kind: ExportKind;
  label: string;
  description: string;
  available: boolean;
  reason: string | null;
  parts: ExportPart[];
  doses: ExportDose[];
  options: ExportOption[];
}

export interface ExportSelection {
  kind: ExportKind;
  parts: string[];
  /** Dose keys (default: all offered); only with the `doses` part. */
  doses?: string[];
  /** Option values by id; the `dicom` and `binary` kinds have the bool `dose_grid` (v1 amendment 39). */
  options?: Record<string, string | boolean>;
}

export interface BaseDataAddParams {
  kind: BaseDataKind;
  filename: string;
  data: NDArray<Uint8Array>;
  name?: string;
  radiation_mode?: string;
  overwrite?: boolean;
  dry_run?: boolean;
}

export interface BaseDataAddResult {
  /** `null` for a `dry_run`. */
  row: BaseDataRow | null;
  suggested_name: string;
  radiation_mode: string;
  clash: { file: string; source: BaseDataSource } | null;
}

export interface IoMethods {
  "data.voxelplan_files": { params: { files: { name: string; size: number }[] }; result: VoxelplanFiles };
  "data.scan_voxelplan": { params: { directory: string }; result: VoxelplanCatalog };
  "data.import_voxelplan": { params: { selection: VoxelplanSelection; memory_context?: BrowserMemoryHints }; result: SessionState };
  "data.voxelplan_memory": { params: { memory_context?: BrowserMemoryHints }; result: ImportMemoryBudget };
  "data.discard_voxelplan": { params: Record<string, never>; result: Record<string, never> };
  "app.licenses": { params: { name?: string }; result: LicenseRow[] | LicenseDetail };
  "app.settings": { params: Record<string, never>; result: SettingsResult };
  "app.settings_set": {
    params: { section: SettingsSectionId; values: Record<string, unknown> };
    result: SettingsResult;
  };
  "data.load_file": { params: LoadFileParams; result: SessionState };
  "data.load_dij": { params: { filename: string; data: NDArray<Uint8Array> }; result: SessionState };
  "data.scan_dicom": { params: { files: DicomUploadFile[] }; result: DicomCatalog };
  "data.import_dicom": { params: DicomSelection; result: SessionState };
  "data.discard_dicom": { params: Record<string, never>; result: Record<string, never> };
  "data.provided_phantoms": { params: Record<string, never>; result: { phantoms: ProvidedPhantom[]; note?: string | null } };
  "export.save": { params: ExportSaveParams; result: FileResult };
  "export.options": { params: Record<string, never>; result: { kinds: ExportKindSpec[] } };
  "export.bundle": { params: ExportSelection & { basename?: string }; result: FileResult };
  "base_data.list": { params: { kind: BaseDataKind }; result: BaseDataList };
  "base_data.add": { params: BaseDataAddParams; result: BaseDataAddResult };
  "base_data.remove": { params: { kind: BaseDataKind; file: string }; result: Record<string, never> };
  "datasets.list": { params: Record<string, never>; result: { datasets: ExampleDataset[] } };
  "datasets.download": { params: { name: string }; result: ExampleCase };
  "datasets.remove": { params: { name: string }; result: Record<string, never> };
  "session.log_level": { params: { level: Exclude<LogLevel, "critical"> }; result: { level: string } };
  "workflow.snapshot": { params: { tag?: string }; result: { state: SessionState; tag: string } };
}

export type { LogHistoryEntry };

/** One readable file of a picked folder (`pyRadPlan.app._voxelplan_browser.browser_files`). */
export interface VoxelplanFile {
  /** Position in the `files` of the request. */
  index: number;
  name: string;
  size: number;
  kind: string;
  /** The patient the name gives; `""` for a `.hed` / `.dos` of any other name, which belongs to every patient. */
  patient: string;
  /** Checked at first: below `large_bytes`, not a dose-influence file, not blocked. */
  default: boolean;
  blocked: boolean;
}

export interface VoxelplanFiles {
  files: VoxelplanFile[];
  /** Files directly in the folder that are not offered, and every file below it. */
  ignored: number;
  large_bytes: number;
  /** Directories below the picked folder (`"sub"`, `"sub/deeper"`, at most 5) with files named like a patient's; they are not read. */
  nested_voxelplan: string[];
}

export interface BrowserMemoryHints {
  probe_bytes: number | null;
  device_bytes: number | null;
}

export interface ImportMemoryBudget {
  budget_bytes: number;
  basis: "allocator" | "heap" | "fallback";
  used_bytes: number | null;
  capacity_bytes: number | null;
  reserve_bytes: number | null;
}

/** A plan of a patient in the catalog (`_plan_entry` of `pyRadPlan.app._io`). */
export interface VoxelplanPlan {
  plan: string;
  has_pln: boolean;
  /** Number of `.stf` / `.bwf` files (fields). */
  stf: number;
  bwf: number;
  has_steering: boolean;
  /** Number of `.dij` files, whether they cover every field, and their size. */
  dij: number;
  has_dij: boolean;
  dij_mb: number;
  machines: string[];
  /** The plan has a dose cube or `.dos` of its own (listed in the patient's `doses`). */
  has_dose: boolean;
  has_dvh: boolean;
  has_cst: boolean;
  has_voi: boolean;
  complete: boolean;
}

/** A CT series of a patient (`_series_entry`), listed only if its `.hed` and `.ctx` are present. */
export interface VoxelplanSeries {
  series: string;
  has_cst: boolean;
  has_vdx: boolean;
  size: number[] | null;
  /** Its CT grid (from the header) is that of the CT of the workspace: structures, plan and matrix fit onto it. `false` without a CT. */
  matches_ct: boolean;
}

/** A dose file of a patient: a dose cube (`dc`, `bc_dc`, `wc_dc`) or a `.dos` (`dos`). */
export interface VoxelplanDose {
  /** Path in the worker's mount; the selection names doses by it. */
  path: string;
  label: string;
  kind: "dc" | "bc_dc" | "wc_dc" | "dos";
  /** Number of the plan it belongs to, `null` for a `.dos` of no plan. */
  plan: string | null;
  /** File name without ending: names the result of the import. */
  name: string;
  /** The nominal dose of its plan. */
  primary: boolean;
}

export interface VoxelplanPatient {
  patient: string;
  series: VoxelplanSeries[];
  plans: VoxelplanPlan[];
  structures: { path: string; label: string; kind: string; origin: string }[];
  constraints: { path: string; label: string; origin: string }[];
  doses: VoxelplanDose[];
}

export interface VoxelplanCatalog {
  patient: string | null;
  patients: VoxelplanPatient[];
}

export interface VoxelplanSelection {
  patient: string;
  /** With `keep_ct`: the first series that matches the CT of the workspace, `null` if none does (doses only). */
  series: string | null;
  plan: string | null;
  /** `"auto"`, a structure file or `null` (no structures; with `keep_ct`: keep those of the workspace). */
  structures: string | null;
  constraints: string | null;
  load_plan: boolean;
  load_dij: boolean;
  /** Paths of the checked `doses` of the catalog, each becoming a result named by its file. */
  doses: string[];
  isocenter: "auto" | "pln";
  /** Import onto the CT of the workspace (the doses always, structures / plan / matrix if `series` matches it). */
  keep_ct?: boolean;
  /** Keep the doses on the grid of their files (default `true`, v1 amendment 39) instead of resampling them onto the CT grid. */
  own_grid?: boolean;
  /**
   * The imported (or existing) plan takes the grid of the dose as its dose grid (default `false`);
   * not with `own_grid: false`, nor with `load_dij` (the matrix lies on the CT grid).
   */
  adopt_dose_grid?: boolean;
}
