/**
 * Voxelplan / KonRad import (Qt `_voxelplan_import_dialog.py`): the files of a picked folder to
 * make available to the importer (read on demand from the local disk), then what to import from
 * them. The browser cannot add files from elsewhere, so the dose table lists the doses of the
 * files checked in the first dialog.
 */
import { useState } from "react";
import type {
  ImportMemoryBudget,
  VoxelplanCatalog,
  VoxelplanDose,
  VoxelplanFile,
  VoxelplanFiles,
  VoxelplanPatient,
  VoxelplanPlan,
  VoxelplanSelection,
} from "../../api/protocol/io";
import { showDialog } from "../../store/dialogStore";
import { Dialog } from "../common";
import { ADOPT_GRID_HINT, ADOPT_GRID_LABEL, OWN_GRID_HINT, OWN_GRID_LABEL, voxelplanAdopt } from "./doseGridOptions";
import "./io.css";

const mib = (bytes: number) => `${(bytes / 1024 ** 2).toFixed(1)} MiB`;

// ---------------------------------------------------------------------------
// Files of the folder
// ---------------------------------------------------------------------------

/** The patients that files are named after; a `.hed` / `.dos` of another name (`patient === ""`) has none. */
export function voxelplanPatients(catalog: VoxelplanFiles): string[] {
  return [...new Set(catalog.files.map((f) => f.patient).filter((name) => name !== ""))];
}

/** The rows of a patient: the files named after it, and the ones of no patient, which every patient may use (a dose and its header). */
export function voxelplanRows(catalog: VoxelplanFiles, patient: string): { own: VoxelplanFile[]; shared: VoxelplanFile[] } {
  return {
    own: catalog.files.filter((f) => f.patient === patient),
    shared: catalog.files.filter((f) => f.patient === ""),
  };
}

/**
 * Checked at first: what the backend marks `default` (small, not a dose-influence file, readable).
 * Mounting reads nothing, and the doses start unchecked in the next dialog, so the shared
 * `.dos` / `.hed` files follow the same rule.
 */
export function defaultVoxelplanFiles(catalog: VoxelplanFiles, patient: string): Set<number> {
  const { own, shared } = voxelplanRows(catalog, patient);
  return new Set([...own, ...shared].filter((f) => f.default && !f.blocked).map((f) => f.index));
}

function FileRow({ file, checked, onChange }: { file: VoxelplanFile; checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label style={{ display: "block", marginBottom: 6 }}>
      <input type="checkbox" data-testid={`voxelplan-file-${file.name}`} checked={checked} disabled={file.blocked} onChange={(e) => onChange(e.target.checked)} /> {file.name} — {mib(file.size)}
      {file.blocked ? " (text file too large)" : ""}
    </label>
  );
}

function FilesView({ catalog, close }: { catalog: VoxelplanFiles; close: (value: number[] | null) => void }) {
  const patients = voxelplanPatients(catalog);
  const [patient, setPatient] = useState(patients[0] ?? "");
  const [selected, setSelected] = useState(() => defaultVoxelplanFiles(catalog, patient));
  const { own, shared } = voxelplanRows(catalog, patient);
  const toggle = (file: VoxelplanFile, on: boolean) => {
    const next = new Set(selected);
    if (on) next.add(file.index);
    else next.delete(file.index);
    setSelected(next);
  };
  const nested = catalog.nested_voxelplan ?? [];
  return <Dialog title="Voxelplan / KonRad files" testId="voxelplan-files-dialog" onClose={() => close(null)} buttons={<>
    <button className="btn primary" data-testid="voxelplan-files-ok" disabled={!selected.size} onClick={() => close([...selected])}>Continue</button>
    <button className="btn" onClick={() => close(null)}>Cancel</button>
  </>}>
    <p>Only checked files will be read, locally on this computer. {catalog.ignored} unsupported or nested files ignored.</p>
    {nested.length > 0 && <p data-testid="voxelplan-nested-note">Only files directly in the chosen folder are read. Subfolders with Voxelplan / KonRad files: {nested.join(", ")}.</p>}
    <p>Files of {mib(catalog.large_bytes)} or more and all dose-influence files start unchecked. A checked .dij can supply plan geometry; loading its full matrix is a separate option.</p>
    <label>Patient: <select data-testid="voxelplan-file-patient" value={patient} onChange={(e) => {
      setPatient(e.target.value); setSelected(defaultVoxelplanFiles(catalog, e.target.value));
    }}>{patients.map((p) => <option key={p}>{p}</option>)}</select></label>
    <div style={{ maxHeight: "45vh", overflow: "auto", margin: "12px 0" }}>
      {own.map((f) => <FileRow key={f.index} file={f} checked={selected.has(f.index)} onChange={(on) => toggle(f, on)} />)}
      {shared.length > 0 && <div data-testid="voxelplan-shared-files">
        <p className="dim" style={{ margin: "8px 0 6px" }}>Other .hed and .dos files of the folder, whose names give no patient (e.g. a dose named by hand with its header). Every patient may use them.</p>
        {shared.map((f) => <FileRow key={f.index} file={f} checked={selected.has(f.index)} onChange={(on) => toggle(f, on)} />)}
      </div>}
    </div>
    <p>{selected.size} files selected ({mib([...own, ...shared].filter((f) => selected.has(f.index)).reduce((n, f) => n + f.size, 0))} on disk). Files are read on demand; decoded data must still fit in memory.</p>
  </Dialog>;
}

export function askVoxelplanFiles(catalog: VoxelplanFiles): Promise<number[] | null> {
  return showDialog(({ close }) => <FilesView catalog={catalog} close={close} />);
}

// ---------------------------------------------------------------------------
// What to import
// ---------------------------------------------------------------------------

/** Value of the CT series choice that keeps the CT of the workspace (`keep_ct`). */
export const CURRENT_CT = "__current_ct__";

/**
 * As Qt: a plan with steering files (also `.dij` only, without `.pln`) can be imported; its matrix only with it.
 * `usable` is false onto a CT of another grid than the folder's (only doses can be imported then).
 */
export function planImportOptions(entry: VoxelplanPlan | undefined, loadPlan: boolean, dij: boolean, usable = true) {
  const canPlan = usable && !!entry?.has_steering;
  const canDij = canPlan && loadPlan && !!entry?.has_dij;
  return { canPlan, canDij, load_plan: canPlan && loadPlan, load_dij: canDij && dij };
}

/** The first series of the patient whose CT grid is that of the CT of the workspace (`matches_ct`). */
export function matchingSeries(patient: VoxelplanPatient): string | null {
  return patient.series.find((s) => s.matches_ct)?.series ?? null;
}

/** The entry of the series choice that keeps the CT of the workspace. */
export function currentCtLabel(patient: VoxelplanPatient): string {
  return `Current CT (${matchingSeries(patient) ? "keep patient" : "import doses only"})`;
}

/** Why only doses can be imported onto the current CT, `null` if the folder has a series of its grid. */
export function currentCtHint(patient: VoxelplanPatient): string | null {
  if (matchingSeries(patient)) return null;
  return patient.series.length
    ? "The grid of the loaded CT differs from the CT of this folder, so only doses can be imported onto it."
    : "This folder has no CT image series to compare with the loaded CT (a series needs its .hed and .ctx files, checked in the preceding dialog), so only doses can be imported onto it.";
}

const DOSE_TYPES: Record<VoxelplanDose["kind"], string> = {
  dc: "Nominal (_dc.h5)",
  bc_dc: "Best case (_bc_dc.h5)",
  wc_dc: "Worst case (_wc_dc.h5)",
  dos: "Dose cube (.dos)",
};

/** The nominal dose of a plan (`primary`), if the patient's files hold one. */
export function primaryDoses(patient: VoxelplanPatient, plan: string): VoxelplanDose[] {
  return plan ? patient.doses.filter((d) => d.plan === plan && d.primary) : [];
}

/** The choices of the import dialog; `doses` are the paths of the checked rows of the table. */
export interface VoxelplanForm {
  /** A series number, {@link CURRENT_CT}, or `""` (the cube of the plan). */
  series: string;
  plan: string;
  structures: string;
  constraints: string;
  loadPlan: boolean;
  dij: boolean;
  doses: ReadonlySet<string>;
  /** Keep the doses on their own grids (default). */
  ownGrid?: boolean;
  /** What the user chose for the plan's dose grid, `null` (default) until the checkbox is clicked. */
  adopt?: boolean | null;
}

/**
 * The selection of `data.import_voxelplan` for the choices of the dialog, as Qt's `selection()`.
 * Onto the current CT (`hasCt`), structures, plan and matrix are imported only if a series has
 * its grid: then with that series (first one that matches) and the structures `null` keep those
 * of the workspace. Otherwise only the doses are: `series`, `plan` and `structures` are `null`.
 */
export function voxelplanSelection(patient: VoxelplanPatient, hasCt: boolean, form: VoxelplanForm): VoxelplanSelection {
  const keepCt = hasCt && form.series === CURRENT_CT;
  const matching = matchingSeries(patient);
  const usable = !keepCt || matching !== null;
  const options = planImportOptions(patient.plans.find((p) => p.plan === form.plan), form.loadPlan, form.dij, usable);
  const doses = patient.doses.filter((d) => form.doses.has(d.path)).map((d) => d.path);
  const ownGrid = form.ownGrid ?? true;
  const adopt = voxelplanAdopt({ withDose: doses.length > 0, ownGrid, dij: options.load_dij, plan: options.load_plan, choice: form.adopt ?? null });
  return {
    patient: patient.patient,
    series: keepCt ? matching : form.series || null,
    plan: usable ? form.plan || null : null,
    structures: usable ? form.structures || null : null,
    constraints: usable ? form.constraints || null : null,
    load_plan: options.load_plan,
    load_dij: options.load_dij,
    doses,
    isocenter: "auto",
    keep_ct: keepCt,
    own_grid: ownGrid,
    adopt_dose_grid: adopt.adopt_dose_grid,
  };
}

function DoseTable({ patient, checked, setChecked, plan }: { patient: VoxelplanPatient; checked: ReadonlySet<string>; setChecked: (next: Set<string>) => void; plan: string }) {
  const primary = primaryDoses(patient, plan);
  const toggle = (path: string, on: boolean) => {
    const next = new Set(checked);
    if (on) next.add(path);
    else next.delete(path);
    setChecked(next);
  };
  return <div data-testid="voxelplan-doses">
    <div className="table-wrap voxelplan-dose-table">
      <table className="qt">
        <thead><tr><th></th><th>File</th><th>Plan</th><th>Type</th></tr></thead>
        <tbody>
          {patient.doses.map((dose) => <tr key={dose.path} title={`${dose.path}\nImported as the result '${dose.name}'`}>
            <td><input type="checkbox" aria-label={`Import ${dose.label}`} data-testid={`voxelplan-dose-${dose.label}`} checked={checked.has(dose.path)} onChange={(e) => toggle(dose.path, e.target.checked)} /></td>
            <td>{dose.label}</td><td>{dose.plan ?? "—"}</td><td>{DOSE_TYPES[dose.kind]}</td>
          </tr>)}
          {!patient.doses.length && <tr><td colSpan={4} className="dim">No dose files among the files made available in the preceding dialog.</td></tr>}
        </tbody>
      </table>
    </div>
    <div className="row" style={{ marginTop: 4 }}>
      <button className="btn" data-testid="voxelplan-dose-primary" disabled={!primary.length} onClick={() => setChecked(new Set([...checked, ...primary.map((d) => d.path)]))}>Check the nominal dose of the plan</button>
    </div>
  </div>;
}

function ImportView({ catalog, budget, hasCt, close }: { catalog: VoxelplanCatalog; budget: ImportMemoryBudget; hasCt: boolean; close: (value: VoxelplanSelection | null) => void }) {
  // The preceding file dialog mounts only one patient.
  const patient = catalog.patients.find((p) => p.patient === catalog.patient) ?? catalog.patients[0]!;
  const [series, setSeries] = useState(patient.series[0]?.series ?? "");
  const [plan, setPlan] = useState("");
  const [structures, setStructures] = useState("");
  const [constraints, setConstraints] = useState("");
  const [loadPlan, setLoadPlan] = useState(true);
  const [dij, setDij] = useState(false);
  const [doses, setDoses] = useState<ReadonlySet<string>>(new Set());
  const [ownGrid, setOwnGrid] = useState(true);
  const [adoptChoice, setAdoptChoice] = useState<boolean | null>(null);
  const keepCt = hasCt && series === CURRENT_CT;
  const hint = keepCt ? currentCtHint(patient) : null;
  const usable = hint === null;
  const entry = patient.plans.find((p) => p.plan === plan);
  const options = planImportOptions(entry, loadPlan, dij, usable);
  const adopt = voxelplanAdopt({ withDose: doses.size > 0, ownGrid, dij: options.load_dij, plan: options.load_plan, choice: adoptChoice });
  const accept = () => close(voxelplanSelection(patient, hasCt, { series, plan, structures, constraints, loadPlan, dij, doses, ownGrid, adopt: adoptChoice }));
  return <Dialog title="Import Voxelplan / KonRad" testId="voxelplan-import-dialog" onClose={() => close(null)} buttons={<>
    <button className="btn primary" data-testid="voxelplan-import-ok" onClick={accept}>Import</button>
    <button className="btn" onClick={() => close(null)}>Cancel</button>
  </>}>
    <p>{patient.patient}. Only the files checked in the preceding dialog are available.</p>
    <div className="form-rows">
      <label htmlFor="voxelplan-series">CT series:</label>
      <select id="voxelplan-series" data-testid="voxelplan-series" value={series} onChange={(e) => setSeries(e.target.value)}>
        {hasCt && <option value={CURRENT_CT}>{currentCtLabel(patient)}</option>}
        {!patient.series.length && <option value="">First available plan CT cube</option>}
        {patient.series.map((s) => <option key={s.series} value={s.series}>{s.series} ({s.size?.join(" × ") ?? "unknown size"})</option>)}
      </select>
      {hint && <p className="dim" style={{ gridColumn: "1 / -1", margin: 0 }} data-testid="voxelplan-current-ct-hint">{hint}</p>}
      <label htmlFor="voxelplan-plan">Plan / dose source:</label>
      <select id="voxelplan-plan" data-testid="voxelplan-plan" value={plan} disabled={!usable} onChange={(e) => { setPlan(e.target.value); setDij(false); }}>
        <option value="">None</option>{patient.plans.map((p) => <option key={p.plan}>{p.plan}</option>)}
      </select>
      <label htmlFor="voxelplan-structures">Structures:</label>
      <select id="voxelplan-structures" data-testid="voxelplan-structures" value={structures} disabled={!usable} onChange={(e) => setStructures(e.target.value)}>
        <option value="">{keepCt && usable ? "Keep current structures" : "None"}</option>
        <option value="auto">Auto</option>
        {patient.structures.map((s) => <option key={s.path} value={s.path}>{s.label}</option>)}
      </select>
      <label htmlFor="voxelplan-constraints">Constraints:</label>
      <select id="voxelplan-constraints" data-testid="voxelplan-constraints" value={constraints} disabled={!usable} onChange={(e) => setConstraints(e.target.value)}>
        <option value="">From plan, if available</option>{patient.constraints.map((s) => <option key={s.path} value={s.path}>{s.label}</option>)}
      </select>
    </div>
    <label style={{ display: "block" }}><input type="checkbox" data-testid="voxelplan-load-plan" checked={options.load_plan} disabled={!options.canPlan} onChange={(e) => setLoadPlan(e.target.checked)} /> Import plan and steering</label>
    <label style={{ display: "block" }}><input type="checkbox" data-testid="voxelplan-dij" checked={options.load_dij} disabled={!options.canDij} onChange={(e) => setDij(e.target.checked)} /> Load full dose-influence matrix{entry?.has_dij ? ` (~${entry.dij_mb} MB; can require substantial memory)` : " (can require substantial memory)"}</label>
    <p style={{ margin: "10px 0 4px" }}>Doses: each checked file becomes a result named by the file. Only the doses among the files checked in the preceding dialog are listed; a browser cannot add .dos files from elsewhere (the desktop GUI can).</p>
    <DoseTable patient={patient} checked={doses} setChecked={setDoses} plan={plan} />
    <label className="check" title={OWN_GRID_HINT}><input type="checkbox" data-testid="voxelplan-own-grid" checked={ownGrid} onChange={(e) => setOwnGrid(e.target.checked)} /> {OWN_GRID_LABEL}</label>
    <label className="check" title={ADOPT_GRID_HINT}><input type="checkbox" data-testid="voxelplan-adopt-grid" checked={adopt.checked} disabled={!adopt.enabled} onChange={(e) => setAdoptChoice(e.target.checked)} /> {ADOPT_GRID_LABEL}</label>
    <p data-testid="voxelplan-memory-budget">Doses and matrices start unchecked. Estimated import budget: {mib(budget.budget_bytes)}.
      {budget.basis === "fallback" ? " Runtime memory information is unavailable; a conservative fallback is in use." : " Based on current runtime use and browser capacity hints, with headroom reserved."}
      {" "}This is checked again before import and is not a measurement of free system RAM.</p>
    {entry && usable && !entry.has_dij && <p>No complete .dij set selected: automatic isocenter recovery may be unavailable; the importer can fall back to the plan target.</p>}
  </Dialog>;
}

/** `hasCt`: the workspace has a CT, which "Current CT" keeps (the catalog's `matches_ct` compare with it). */
export function askImportVoxelplan(catalog: VoxelplanCatalog, budget: ImportMemoryBudget, hasCt = false): Promise<VoxelplanSelection | null> {
  return showDialog(({ close }) => <ImportView catalog={catalog} budget={budget} hasCt={hasCt} close={close} />);
}
