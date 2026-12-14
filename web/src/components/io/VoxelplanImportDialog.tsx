import { useState } from "react";
import type { VoxelplanCatalog, VoxelplanFiles, VoxelplanSelection, ImportMemoryBudget } from "../../api/protocol/io";
import { showDialog } from "../../store/dialogStore";
import { Dialog } from "../common";
import "./io.css";

const mib = (bytes: number) => `${(bytes / 1024 ** 2).toFixed(1)} MiB`;

export function defaultVoxelplanFiles(catalog: VoxelplanFiles, patient: string): Set<number> {
  return new Set(catalog.files.filter((f) => f.patient === patient && f.default && !f.blocked).map((f) => f.index));
}

function FilesView({ catalog, close }: { catalog: VoxelplanFiles; close: (value: number[] | null) => void }) {
  const patients = [...new Set(catalog.files.map((f) => f.patient))];
  const [patient, setPatient] = useState(patients[0] ?? "");
  const [selected, setSelected] = useState(() => defaultVoxelplanFiles(catalog, patient));
  const rows = catalog.files.filter((f) => f.patient === patient);
  return <Dialog title="Voxelplan / KonRad files" testId="voxelplan-files-dialog" onClose={() => close(null)} buttons={<>
    <button className="btn primary" data-testid="voxelplan-files-ok" disabled={!selected.size} onClick={() => close([...selected])}>Continue</button>
    <button className="btn" onClick={() => close(null)}>Cancel</button>
  </>}>
    <p>Only checked files will be read, locally on this computer. {catalog.ignored} unsupported or nested files ignored.</p>
    <p>Files of {mib(catalog.large_bytes)} or more and all dose-influence files start unchecked. A checked .dij can supply plan geometry; loading its full matrix is a separate option.</p>
    <label>Patient: <select data-testid="voxelplan-file-patient" value={patient} onChange={(e) => {
      setPatient(e.target.value); setSelected(defaultVoxelplanFiles(catalog, e.target.value));
    }}>{patients.map((p) => <option key={p}>{p}</option>)}</select></label>
    <div style={{ maxHeight: "45vh", overflow: "auto", margin: "12px 0" }}>
      {rows.map((f) => <label key={f.index} style={{ display: "block", marginBottom: 6 }}>
        <input type="checkbox" data-testid={`voxelplan-file-${f.name}`} checked={selected.has(f.index)} disabled={f.blocked} onChange={(e) => {
          const next = new Set(selected); if (e.target.checked) next.add(f.index); else next.delete(f.index); setSelected(next);
        }} /> {f.name} — {mib(f.size)}{f.blocked ? " (text file too large)" : ""}
      </label>)}
    </div>
    <p>{selected.size} files selected ({mib(rows.filter((f) => selected.has(f.index)).reduce((n, f) => n + f.size, 0))} on disk). Files are read on demand; decoded data must still fit in memory.</p>
  </Dialog>;
}

export function askVoxelplanFiles(catalog: VoxelplanFiles): Promise<number[] | null> {
  return showDialog(({ close }) => <FilesView catalog={catalog} close={close} />);
}

type PlanEntry = VoxelplanCatalog["patients"][number]["plans"][number];

/** As Qt: a plan with steering files (also `.dij` only, without `.pln`) can be imported; its matrix only with it. */
export function planImportOptions(entry: PlanEntry | undefined, loadPlan: boolean, dij: boolean) {
  const canPlan = !!entry?.has_steering;
  const canDij = canPlan && loadPlan && !!entry?.has_dij;
  return { canPlan, canDij, load_plan: canPlan && loadPlan, load_dij: canDij && dij };
}

function ImportView({ catalog, budget, close }: { catalog: VoxelplanCatalog; budget: ImportMemoryBudget; close: (value: VoxelplanSelection | null) => void }) {
  // The preceding file dialog mounts only one patient.
  const patient = catalog.patients.find((p) => p.patient === catalog.patient) ?? catalog.patients[0]!;
  const [series, setSeries] = useState(patient.series[0]?.series ?? "");
  const [plan, setPlan] = useState("");
  const [structures, setStructures] = useState("");
  const [constraints, setConstraints] = useState("");
  const [loadPlan, setLoadPlan] = useState(true);
  const [dij, setDij] = useState(false);
  const [doses, setDoses] = useState<string[]>([]);
  const entry = patient.plans.find((p) => p.plan === plan);
  const options = planImportOptions(entry, loadPlan, dij);
  const accept = () => close({ patient: patient.patient, series: series || null, plan: plan || null,
    structures: structures || null, constraints: constraints || null, load_plan: options.load_plan,
    load_dij: options.load_dij, doses, isocenter: "auto" });
  return <Dialog title="Import Voxelplan / KonRad" testId="voxelplan-import-dialog" onClose={() => close(null)} buttons={<>
    <button className="btn primary" data-testid="voxelplan-import-ok" onClick={accept}>Import</button>
    <button className="btn" onClick={() => close(null)}>Cancel</button>
  </>}>
    <p>{patient.patient}. Only the files checked in the preceding dialog are available.</p>
    <div className="form-rows">
      <label htmlFor="voxelplan-series">CT series:</label>
      <select id="voxelplan-series" value={series} onChange={(e) => setSeries(e.target.value)}>
        {!patient.series.length && <option value="">First available plan CT cube</option>}
        {patient.series.map((s) => <option key={s.series} value={s.series}>{s.series} ({s.size?.join(" × ") ?? "unknown size"})</option>)}
      </select>
      <label htmlFor="voxelplan-plan">Plan / dose source:</label>
      <select id="voxelplan-plan" value={plan} onChange={(e) => { setPlan(e.target.value); setDij(false); setDoses([]); }}>
        <option value="">None</option>{patient.plans.map((p) => <option key={p.plan}>{p.plan}</option>)}
      </select>
      <label htmlFor="voxelplan-structures">Structures:</label>
      <select id="voxelplan-structures" value={structures} onChange={(e) => setStructures(e.target.value)}>
        <option value="">None</option>{patient.structures.map((s) => <option key={s.path} value={s.path}>{s.label}</option>)}
      </select>
      <label htmlFor="voxelplan-constraints">Constraints:</label>
      <select id="voxelplan-constraints" value={constraints} onChange={(e) => setConstraints(e.target.value)}>
        <option value="">From plan, if available</option>{patient.constraints.map((s) => <option key={s.path} value={s.path}>{s.label}</option>)}
      </select>
    </div>
    <label style={{ display: "block" }}><input type="checkbox" checked={options.load_plan} disabled={!options.canPlan} onChange={(e) => setLoadPlan(e.target.checked)} /> Import plan and steering</label>
    <label style={{ display: "block" }}><input type="checkbox" data-testid="voxelplan-dij" checked={dij} disabled={!options.canDij} onChange={(e) => setDij(e.target.checked)} /> Load full dose-influence matrix (can require substantial memory)</label>
    {entry?.doses.map((dose) => <label key={dose} style={{ display: "block" }}><input type="checkbox" checked={doses.includes(dose)} onChange={(e) => setDoses(e.target.checked ? [...doses, dose] : doses.filter((d) => d !== dose))} /> Import {dose} dose</label>)}
    <p data-testid="voxelplan-memory-budget">Doses and matrices start unchecked. Estimated import budget: {mib(budget.budget_bytes)}.
      {budget.basis === "fallback" ? " Runtime memory information is unavailable; a conservative fallback is in use." : " Based on current runtime use and browser capacity hints, with headroom reserved."}
      {" "}This is checked again before import and is not a measurement of free system RAM.</p>
    {entry && !entry.has_dij && <p>No complete .dij set selected: automatic isocenter recovery may be unavailable; the importer can fall back to the plan target.</p>}
  </Dialog>;
}

export function askImportVoxelplan(catalog: VoxelplanCatalog, budget: ImportMemoryBudget): Promise<VoxelplanSelection | null> {
  return showDialog(({ close }) => <ImportView catalog={catalog} budget={budget} close={close} />);
}
