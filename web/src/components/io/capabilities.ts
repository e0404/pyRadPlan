/** Helpers over `app.info.capabilities` (PROTOCOL.md "capabilities"). */
import type { AppInfo, ExportFormat, ExportObject, FeatureId, FeatureStatus, ImportFormat } from "../../api";

/** Feature status; a backend that reports no capabilities (protocol v0) is treated as capable. */
export function feature(info: AppInfo | null | undefined, id: FeatureId): FeatureStatus {
  return info?.capabilities?.features[id] ?? { available: true, reason: null };
}

export function exportFormats(info: AppInfo | null | undefined, object: ExportObject): ExportFormat[] {
  return (info?.capabilities?.formats.export ?? []).filter((f) => f.object === object);
}

/** Why none of an object's formats can be written, or `null` when at least one can. */
export function exportBlockedReason(info: AppInfo | null | undefined, object: ExportObject): string | null {
  if (!info) return null;
  if (!info.capabilities) return "This backend does not export files.";
  const formats = exportFormats(info, object);
  if (formats.some((f) => f.available)) return null;
  return formats[0]?.reason ?? "This object cannot be exported by this backend.";
}

/** Import formats of the backend; a v0 backend loads `.mat` files. */
export function importFormats(info: AppInfo | null | undefined): ImportFormat[] {
  const formats = info?.capabilities?.formats.import;
  if (formats) return formats;
  return [{ format: "mat", label: "matRad MATLAB", extensions: [".mat"], objects: [], available: true, reason: null }];
}

/** The import format that reads a file name but is unavailable in this runtime (with the reason), if any. */
export function unavailableImport(info: AppInfo | null | undefined, filename: string): ImportFormat | undefined {
  const lower = filename.toLowerCase();
  return importFormats(info).find((f) => !f.available && f.extensions.some((ext) => lower.endsWith(ext)));
}

export const IMAGE_EXTENSIONS = [".nii.gz", ".nii", ".nrrd", ".mha", ".mhd"] as const;

export function isImageFile(name: string): boolean {
  const lower = name.toLowerCase();
  return IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** `accept` attribute of the Load File picker: every extension an available format reads (DICOM is a folder: Load Folder). */
export function loadAccept(info: AppInfo | null | undefined): string {
  const extensions = importFormats(info)
    .filter((f) => f.available && f.format !== "dcm")
    .flatMap((f) => f.extensions);
  return [...new Set(extensions)].join(",");
}

/** The structure-set variant of an export entry (`structure_format` of `export.save`). */
export function structureFormatOf(format: ExportFormat): "rtstruct" | "seg" | "layers" | undefined {
  const explicit = (format as ExportFormat & { structure_format?: string }).structure_format;
  if (explicit === "seg" || explicit === "rtstruct" || explicit === "layers") return explicit;
  if (format.format !== "dcm" || format.object !== "cst") return undefined;
  return /\bseg\b/i.test(format.label) ? "seg" : "rtstruct";
}

export const FOLDER_IMPORT_TIP = "Import a folder of DICOM data (CT series, structure set and dose). The files are read locally in this browser; nothing is sent to a server.";

export const LOAD_FILE_TIP = "Load a patient file (.mat, .npz, .h5). It is read locally in this browser; nothing is sent to a server.";

/**
 * Load Folder (menu and Workflow widget): DICOM folders through `data.scan_dicom` /
 * `data.import_dicom` when the backend offers them. Image folders (CT + binary masks) need
 * methods the protocol does not have yet.
 */
export function folderImport(info: AppInfo | null | undefined): FeatureStatus {
  if (info?.methods && !info.methods.includes("data.scan_dicom")) {
    return { available: false, reason: "This backend cannot import folders." };
  }
  const dicom = feature(info, "dicom_import");
  return dicom.available ? { available: true, reason: null } : dicom;
}
