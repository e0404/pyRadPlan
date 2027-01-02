import { describe, expect, it, vi } from "vitest";
import type { PyodideAPI } from "pyodide";
import { LocalFiles } from "../src/api/pyodide/localFiles";
import {
  CURRENT_CT,
  currentCtHint,
  currentCtLabel,
  defaultVoxelplanFiles,
  matchingSeries,
  planImportOptions,
  primaryDoses,
  voxelplanPatients,
  voxelplanRows,
  voxelplanSelection,
  type VoxelplanForm,
} from "../src/components/io/VoxelplanImportDialog";
import { voxelplanAdopt } from "../src/components/io/doseGridOptions";
import type { VoxelplanDose, VoxelplanFiles, VoxelplanPatient, VoxelplanPlan, VoxelplanSeries } from "../src/api/protocol/io";

const plan = (over: Partial<VoxelplanPlan> = {}): VoxelplanPlan => ({
  plan: "105", has_pln: true, stf: 1, bwf: 1, has_steering: true, dij: 0, has_dij: false, dij_mb: 0, machines: [],
  has_dose: false, has_dvh: false, has_cst: false, has_voi: false, complete: true, ...over,
});
const series = (number: string, matches_ct: boolean): VoxelplanSeries => ({ series: number, has_cst: false, has_vdx: true, size: [8, 8, 4], matches_ct });
const dose = (label: string, over: Partial<VoxelplanDose> = {}): VoxelplanDose => ({
  path: `/voxelplan-local-1/${label}`, label, kind: "dos", plan: null, name: label.replace(/\.[^.]+$/, ""), primary: false, ...over,
});
const patient = (over: Partial<VoxelplanPatient> = {}): VoxelplanPatient => ({
  patient: "synth", series: [series("000", false)], plans: [plan()], structures: [{ path: "/m/synth000.vdx", label: "synth000.vdx", kind: "vdx", origin: "series 000" }],
  constraints: [{ path: "/m/synth105.cst", label: "synth105.cst", origin: "plan 105" }], doses: [], ...over,
});
const form = (over: Partial<VoxelplanForm> = {}): VoxelplanForm => ({
  series: "000", plan: "", structures: "", constraints: "", loadPlan: true, dij: false, doses: new Set(), ...over,
});

describe("local Voxelplan files", () => {
  it("mounts File references without reading contents and releases the mount", () => {
    const FS = { mkdir: vi.fn(), mount: vi.fn(), unmount: vi.fn(), rmdir: vi.fn(), filesystems: { WORKERFS: {} } };
    const py = { FS } as unknown as PyodideAPI;
    const files = [new File(["header"], "patient000.hed")];
    const read = vi.spyOn(files[0]!, "arrayBuffer");
    const mounts = new LocalFiles();
    const directory = mounts.mount(py, files);
    expect(FS.mount).toHaveBeenCalledWith(FS.filesystems.WORKERFS, { files }, directory);
    expect(read).not.toHaveBeenCalled();
    mounts.unmount(py, directory);
    expect(FS.unmount).toHaveBeenCalledWith(directory);
    expect(FS.rmdir).toHaveBeenCalledWith(directory);
    expect(() => mounts.unmount(py, "/")).toThrow("Unknown");
  });

  it("rejects colliding basenames instead of silently replacing files", () => {
    const mounts = new LocalFiles();
    expect(() => mounts.mount({} as PyodideAPI, [new File([], "same.hed"), new File([], "same.hed")])).toThrow("unique");
  });

  it("cleans up failed mounts", () => {
    const FS = { mkdir: vi.fn(), mount: vi.fn(() => { throw new Error("failed"); }), rmdir: vi.fn(), filesystems: { WORKERFS: {} } };
    expect(() => new LocalFiles().mount({ FS } as unknown as PyodideAPI, [new File([], "a.hed")])).toThrow("failed");
    expect(FS.rmdir).toHaveBeenCalledWith("/voxelplan-local-1");
  });

  it("honors the shared defaults and limits selection to one patient", () => {
    const files = [
      { index: 0, patient: "a", default: true, blocked: false },
      { index: 1, patient: "a", default: false, blocked: false },
      { index: 2, patient: "b", default: true, blocked: false },
      { index: 3, patient: "a", default: true, blocked: true },
    ];
    expect([...defaultVoxelplanFiles({ files } as VoxelplanFiles, "a")]).toEqual([0]);
  });

  it("offers the files of no patient (hand-named .hed / .dos) with every patient", () => {
    const row = (index: number, name: string, patient: string, over: object = {}) => ({ index, name, size: 10, kind: "dos", patient, default: true, blocked: false, ...over });
    const catalog = {
      files: [
        row(0, "a000.hed", "a"), row(1, "b000.hed", "b"), row(2, "mine.dos", ""), row(3, "mine.hed", ""),
        row(4, "huge.dos", "", { default: false }), row(5, "big.hed", "", { blocked: true }),
      ],
      ignored: 0, large_bytes: 128 * 2 ** 20, nested_voxelplan: [],
    } as VoxelplanFiles;
    // A patient list never has an empty name, though the rows of no patient have one.
    expect(voxelplanPatients(catalog)).toEqual(["a", "b"]);
    const rows = voxelplanRows(catalog, "b");
    expect(rows.own.map((f) => f.name)).toEqual(["b000.hed"]);
    expect(rows.shared.map((f) => f.name)).toEqual(["mine.dos", "mine.hed", "huge.dos", "big.hed"]);
    // Large or blocked ones stay unchecked, small ones are checked for each patient (nothing is read by mounting).
    expect([...defaultVoxelplanFiles(catalog, "a")]).toEqual([0, 2, 3]);
    expect([...defaultVoxelplanFiles(catalog, "b")]).toEqual([1, 2, 3]);
  });

  it("imports plans with steering but no .pln, as Qt does", () => {
    const dijOnly = plan({ plan: "111", complete: false, has_pln: false, has_steering: true, has_dij: true });
    expect(planImportOptions(dijOnly, true, true)).toEqual({ canPlan: true, canDij: true, load_plan: true, load_dij: true });
    expect(planImportOptions(dijOnly, false, true)).toMatchObject({ canDij: false, load_plan: false, load_dij: false });
    const doseOnly = plan({ plan: "112", complete: false, has_pln: false, has_steering: false, has_dij: false, has_dose: true });
    expect(planImportOptions(doseOnly, true, true)).toMatchObject({ canPlan: false, load_plan: false, load_dij: false });
    expect(planImportOptions(undefined, true, false).load_plan).toBe(false);
  });

  it("offers no plan or matrix onto a CT of another grid", () => {
    const withDij = plan({ has_dij: true });
    expect(planImportOptions(withDij, true, true, false)).toEqual({ canPlan: false, canDij: false, load_plan: false, load_dij: false });
    expect(planImportOptions(withDij, true, true, true)).toMatchObject({ load_plan: true, load_dij: true });
  });
});

describe("Voxelplan dose table", () => {
  const doses = [
    dose("synth105_dc.h5", { kind: "dc", plan: "105", primary: true }),
    dose("synth105_bc_dc.h5", { kind: "bc_dc", plan: "105" }),
    dose("synth106.dos", { plan: "106", primary: true }),
    dose("mine.dos"),
  ];

  it("starts unchecked and selects the checked doses by path in table order", () => {
    const p = patient({ doses });
    expect(voxelplanSelection(p, false, form()).doses).toEqual([]);
    const checked = new Set([doses[3]!.path, doses[0]!.path, "/gone/other.dos"]);
    expect(voxelplanSelection(p, false, form({ doses: checked })).doses).toEqual([doses[0]!.path, doses[3]!.path]);
  });

  it("is independent of the chosen plan", () => {
    const p = patient({ doses });
    const checked = new Set([doses[2]!.path]);
    for (const chosen of ["", "105", "106"]) {
      expect(voxelplanSelection(p, false, form({ plan: chosen, doses: checked })).doses).toEqual([doses[2]!.path]);
    }
  });

  it("finds the nominal dose of a plan for the check button", () => {
    const p = patient({ doses });
    expect(primaryDoses(p, "105").map((d) => d.label)).toEqual(["synth105_dc.h5"]);
    expect(primaryDoses(p, "106").map((d) => d.label)).toEqual(["synth106.dos"]);
    expect(primaryDoses(p, "")).toEqual([]);
    expect(primaryDoses(p, "999")).toEqual([]);
  });
});

describe("Voxelplan selection", () => {
  it("imports a new patient as before: no keep_ct, the chosen series, plan and structures", () => {
    const p = patient({ plans: [plan({ has_dij: true })] });
    const selection = voxelplanSelection(p, false, form({ plan: "105", structures: "/m/synth000.vdx", dij: true }));
    expect(selection).toEqual({
      patient: "synth", series: "000", plan: "105", structures: "/m/synth000.vdx", constraints: null,
      load_plan: true, load_dij: true, doses: [], isocenter: "auto", keep_ct: false, own_grid: true, adopt_dose_grid: false,
    });
    expect(voxelplanSelection(p, false, form({ series: "", structures: "auto" }))).toMatchObject({ series: null, structures: "auto", plan: null, load_plan: false });
    // The workspace CT does not matter unless "Current CT" is chosen.
    expect(voxelplanSelection(p, true, form({ series: "000" }))).toMatchObject({ series: "000", keep_ct: false });
  });

  it("keeps the patient on a matching series: its first match, structures kept unless chosen", () => {
    const p = patient({ series: [series("000", false), series("001", true), series("002", true)], plans: [plan({ has_dij: true })] });
    expect(matchingSeries(p)).toBe("001");
    expect(currentCtLabel(p)).toBe("Current CT (keep patient)");
    expect(currentCtHint(p)).toBeNull();
    const kept = voxelplanSelection(p, true, form({ series: CURRENT_CT, plan: "105", dij: true, constraints: "/m/synth105.cst" }));
    expect(kept).toEqual({
      patient: "synth", series: "001", plan: "105", structures: null, constraints: "/m/synth105.cst",
      load_plan: true, load_dij: true, doses: [], isocenter: "auto", keep_ct: true, own_grid: true, adopt_dose_grid: false,
    });
    expect(voxelplanSelection(p, true, form({ series: CURRENT_CT, structures: "/m/synth000.vdx" }))).toMatchObject({ series: "001", structures: "/m/synth000.vdx", keep_ct: true });
  });

  it("imports only doses onto a CT of another grid", () => {
    const d = dose("synth105_dc.h5", { kind: "dc", plan: "105", primary: true });
    const p = patient({ plans: [plan({ has_dij: true })], doses: [d] });
    expect(matchingSeries(p)).toBeNull();
    expect(currentCtLabel(p)).toBe("Current CT (import doses only)");
    expect(currentCtHint(p)).toMatch(/grid of the loaded CT differs/);
    const selection = voxelplanSelection(p, true, form({
      series: CURRENT_CT, plan: "105", structures: "/m/synth000.vdx", constraints: "/m/synth105.cst", dij: true, doses: new Set([d.path]),
    }));
    expect(selection).toEqual({
      patient: "synth", series: null, plan: null, structures: null, constraints: null,
      load_plan: false, load_dij: false, doses: [d.path], isocenter: "auto", keep_ct: true, own_grid: true, adopt_dose_grid: false,
    });
  });

  it("explains a folder without a CT series (its .hed or .ctx was not made available)", () => {
    const p = patient({ series: [] });
    expect(currentCtLabel(p)).toBe("Current CT (import doses only)");
    expect(currentCtHint(p)).toMatch(/no CT image series.*\.hed and \.ctx/);
    expect(voxelplanSelection(p, true, form({ series: CURRENT_CT, plan: "105" }))).toMatchObject({ series: null, plan: null, keep_ct: true });
  });
});

describe("Voxelplan dose grid choices", () => {
  const d = dose("synth105_dc.h5", { kind: "dc", plan: "105", primary: true });
  const p = patient({ plans: [plan({ has_dij: true })], doses: [d] });
  const checked = new Set([d.path]);

  it("keeps the doses on their own grid by default and takes the dose grid of the plan only when asked", () => {
    expect(voxelplanSelection(p, false, form({ plan: "105", doses: checked, adopt: false }))).toMatchObject({ own_grid: true, adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ ownGrid: false, doses: checked }))).toMatchObject({ own_grid: false, adopt_dose_grid: false });
  });

  it("ticks the dose grid of the plan at first while a plan is imported with a dose, until the user decides", () => {
    // Plan and dose: ticked (as Qt's `_update_adopt`).
    expect(voxelplanSelection(p, false, form({ plan: "105", doses: checked }))).toMatchObject({ load_plan: true, own_grid: true, adopt_dose_grid: true });
    // A dose alone, or a plan alone, does not tick it.
    expect(voxelplanSelection(p, false, form({ doses: checked }))).toMatchObject({ adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ plan: "105" }))).toMatchObject({ adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ plan: "105", loadPlan: false, doses: checked }))).toMatchObject({ load_plan: false, adopt_dose_grid: false });
    // The user's choice stays, in both directions.
    expect(voxelplanSelection(p, false, form({ plan: "105", doses: checked, adopt: false }))).toMatchObject({ adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ doses: checked, adopt: true }))).toMatchObject({ adopt_dose_grid: true });
  });

  it("offers it only with a dose on its own grid and without the matrix of the plan", () => {
    const base = { withDose: true, ownGrid: true, dij: false, plan: true, choice: null };
    expect(voxelplanAdopt(base)).toEqual({ enabled: true, checked: true, adopt_dose_grid: true });
    expect(voxelplanAdopt({ ...base, withDose: false })).toEqual({ enabled: false, checked: false, adopt_dose_grid: false });
    expect(voxelplanAdopt({ ...base, ownGrid: false })).toEqual({ enabled: false, checked: false, adopt_dose_grid: false });
    expect(voxelplanAdopt({ ...base, dij: true })).toEqual({ enabled: false, checked: false, adopt_dose_grid: false });
    // A choice made earlier is kept while the box is disabled, but is not sent.
    expect(voxelplanAdopt({ ...base, ownGrid: false, choice: true })).toEqual({ enabled: false, checked: true, adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ plan: "105", dij: true, doses: checked }))).toMatchObject({ load_dij: true, adopt_dose_grid: false });
    expect(voxelplanSelection(p, false, form({ plan: "105", doses: checked, ownGrid: false }))).toMatchObject({ own_grid: false, adopt_dose_grid: false });
  });
});
