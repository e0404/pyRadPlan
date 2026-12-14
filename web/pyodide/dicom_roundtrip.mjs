// DICOM import under Pyodide (pydicom): load a DICOM folder (e.g. a native
// `save_data(format="dcm")` export) with pyRadPlan.load_data, optionally compare it with a
// native reference, then export it again from Pyodide and re-import that export natively.
//
//   node dicom_roundtrip.mjs --dicom DIR [--reference ref.npz] [--export-to DIR]
//
// The reference is written by tests/_dicom_reference.py (native pyRadPlan).

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { loadPyodide } from "pyodide";

import { installPyRadPlan, PYRADPLAN_ENV } from "./bootstrap.js";

const here = dirname(fileURLToPath(import.meta.url));
const { values: args } = parseArgs({
  options: {
    dicom: { type: "string" },
    reference: { type: "string" },
    "export-to": { type: "string" },
  },
});
if (!args.dicom) {
  console.error("--dicom DIR is required");
  process.exit(2);
}

const artifactDir = join(here, "..", "public", "pyrp");
const manifest = JSON.parse(readFileSync(join(artifactDir, "manifest.json"), "utf8"));
const source = (file) => ({ name: file.split("/").pop(), bytes: readFileSync(join(artifactDir, file)) });

const pyodide = await loadPyodide({
  packageCacheDir: join(here, ".cache", "packages"),
  env: { ...PYRADPLAN_ENV, HOME: "/home/pyodide" },
  stdout: (line) => console.log(line),
  stderr: (line) => !/(\d+%\||it\/s|r\/s|b\/s)/.test(line) && console.error(line),
});
await installPyRadPlan(pyodide, {
  wheel: source(manifest.pyradplan.file),
  shimWheel: source(manifest.sitk_shim.file),
  pureWheels: manifest.pure_wheels.map((w) => source(w.file)),
});
const heapAfterInstall = pyodide._module.HEAPU8.buffer.byteLength;

pyodide.FS.mkdirTree("/data/dicom");
let inputBytes = 0;
for (const name of readdirSync(args.dicom)) {
  const bytes = readFileSync(join(args.dicom, name));
  inputBytes += bytes.length;
  pyodide.FS.writeFile(`/data/dicom/${name}`, bytes);
}
if (args.reference) pyodide.FS.writeFile("/data/ref.npz", readFileSync(args.reference));

let t0 = performance.now();
const out = pyodide.runPython(`
import json, time, warnings
import numpy as np
import SimpleITK as sitk
from pyRadPlan import load_data

warnings.simplefilter("ignore")
t = time.perf_counter()
data = load_data("/data/dicom")
load_s = time.perf_counter() - t
report = {"loaded": sorted(data), "load_s": load_s}
ct = data["ct"].cube_hu
report["ct"] = {"size": ct.GetSize(), "spacing": ct.GetSpacing(), "origin": ct.GetOrigin(),
                "direction": ct.GetDirection()}
dose = data.get("dose")
if isinstance(dose, dict):
    report["dose_keys"] = sorted(dose)
    dose = next(iter(dose.values()))
cmp = {}
try:
    ref = np.load("/data/ref.npz")
except FileNotFoundError:
    ref = None
if ref is not None:
    a = sitk.GetArrayFromImage(ct)
    cmp["ct_max_abs"] = float(np.abs(a - ref["ct"]).max())
    cmp["ct_geometry_equal"] = bool(
        np.allclose(ct.GetOrigin(), ref["ct_origin"]) and np.allclose(ct.GetSpacing(), ref["ct_spacing"])
        and np.allclose(ct.GetDirection(), ref["ct_direction"]))
    if dose is not None:
        d = sitk.GetArrayFromImage(dose)
        cmp["dose_max_rel"] = float(np.abs(d - ref["dose"]).max() / ref["dose"].max())
    for voi in data["cst"].vois:
        key = "mask_" + voi.name
        if key in ref.files:
            m = sitk.GetArrayFromImage(voi.mask)
            cmp[key + "_mismatch_voxels"] = int((m != ref[key]).sum())
report["compare"] = cmp
if "pln" in data:
    report["pln"] = type(data["pln"]).__name__
from pyRadPlan.app._settings import feature_reasons
report["dicom_import_unavailable_reason"] = feature_reasons()["dicom_import"]
json.dumps(report)
`);
const pyS = (performance.now() - t0) / 1000;
const report = JSON.parse(out);
report.input_mb = inputBytes / 1e6;
report.pyodide_heap_mb = { after_install: heapAfterInstall / 2 ** 20, after_import: pyodide._module.HEAPU8.buffer.byteLength / 2 ** 20 };
report.total_import_s = pyS;

if (args["export-to"]) {
  t0 = performance.now();
  pyodide.runPython(`
from pyRadPlan import save_data
save_data(file_name="/data/export", format="dcm", ct=data["ct"], cst=data["cst"],
          dose=dose, exporter_options={"dvh": False})
`);
  report.export_s = (performance.now() - t0) / 1000;
  mkdirSync(args["export-to"], { recursive: true });
  for (const name of pyodide.FS.readdir("/data/export")) {
    if (name === "." || name === "..") continue;
    writeFileSync(join(args["export-to"], name), pyodide.FS.readFile(`/data/export/${name}`));
  }
  report.exported_files = readdirSync(args["export-to"]).length;
  report.exported_mb = readdirSync(args["export-to"]).reduce((s, f) => s + statSync(join(args["export-to"], f)).size, 0) / 1e6;
}
console.log(JSON.stringify(report, null, 1));
