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
  "export.save": { params: ExportSaveParams; result: FileResult };
  "export.options": { params: Record<string, never>; result: { kinds: ExportKindSpec[] } };
  "export.bundle": { params: ExportSelection & { basename?: string }; result: FileResult };
  "base_data.list": { params: { kind: BaseDataKind }; result: BaseDataList };
  "base_data.add": { params: BaseDataAddParams; result: BaseDataAddResult };
  "base_data.remove": { params: { kind: BaseDataKind; file: string }; result: Record<string, never> };
  "session.log_level": { params: { level: Exclude<LogLevel, "critical"> }; result: { level: string } };
  "workflow.snapshot": { params: { tag?: string }; result: { state: SessionState; tag: string } };
}

export type { LogHistoryEntry };

export interface VoxelplanFiles {
  files: { index: number; name: string; size: number; kind: string; patient: string; default: boolean; blocked: boolean }[];
  ignored: number;
  large_bytes: number;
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

export interface VoxelplanCatalog {
  patient: string | null;
  patients: {
    patient: string;
    series: { series: string; size: number[] | null }[];
    plans: { plan: string; complete: boolean; has_steering: boolean; has_dij: boolean; doses: string[] }[];
    structures: { path: string; label: string; kind: string }[];
    constraints: { path: string; label: string }[];
  }[];
}

export interface VoxelplanSelection {
  patient: string;
  series: string | null;
  plan: string | null;
  structures: string | null;
  constraints: string | null;
  load_plan: boolean;
  load_dij: boolean;
  doses: string[];
  isocenter: "auto" | "pln";
}
