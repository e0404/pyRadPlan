import { useRef } from "react";
import type { StageStatus } from "../api";
import { actions, useApp, type Progress } from "../store/appStore";
import { chooseAndLoadDij, chooseAndLoadFolder, chooseAndLoadPhantom, exportPatient, loadFile, snapshotResult } from "../store/ioActions";
import { resolvePendingChanges } from "../store/pendingChanges";
import { FOLDER_IMPORT_TIP, folderImport, LOAD_FILE_TIP, loadAccept } from "./io/capabilities";
import { START_HINT_TIP } from "./io/menuModel";
import { statusWithFurtherResults } from "./io/models";
import { ProgressBar } from "./common";

const DOT_TOOLTIP: Record<StageStatus, string> = {
  missing: "Not yet computed",
  done: "Up to date",
  stale: "Outdated — inputs changed since this was computed",
};

function StageDot(props: { status: StageStatus; testId: string }) {
  return (
    <span className={`dot ${props.status}`} title={DOT_TOOLTIP[props.status]} data-testid={props.testId} data-status={props.status}>
      {props.status === "missing" ? "○" : "●"}
    </span>
  );
}

function worst(...statuses: StageStatus[]): StageStatus {
  if (statuses.includes("stale")) return "stale";
  if (statuses.every((s) => s === "done")) return "done";
  return statuses.includes("done") ? "stale" : "missing";
}

/** Status line while busy: the progress label, then its detail and fraction (Qt shows the progress levels there). */
export function busyStatusText(busy: string, progress: Progress | null): string {
  if (!progress?.label) return `${busy}…`;
  const parts = [progress.label];
  if (progress.detail) parts.push(progress.detail);
  if (progress.fraction !== null && progress.fraction !== undefined) parts.push(`${Math.round(progress.fraction * 100)} %`);
  return parts.length > 1 ? parts.join(" · ") : `${progress.label}…`;
}

const LOAD_PHANTOM_TIP =
  "Choose an example patient or phantom provided with pyRadPlan (e.g. TG119) and load it";

const SNAPSHOT_TIP =
  "Keep a copy of the current result in the workspace. Use File > Save Result… to write it to disk.";

/**
 * Mirror of `pyRadPlan.gui.widgets.workflow.WorkflowWidget`: status row, busy bar and the stage
 * grid with the Qt buttons in the Qt places. Phantoms are opened from Load Example Case… or from
 * File > Open Example Case, as in Qt.
 */
export function WorkflowWidget() {
  const state = useApp((s) => s.state);
  const info = useApp((s) => s.info);
  const busy = useApp((s) => s.busy);
  const progress = useApp((s) => s.progress);
  const backend = useApp((s) => s.backend);
  const fileInput = useRef<HTMLInputElement>(null);

  const connected = state !== null;
  /** Where to start while nothing is loaded, like File > Open Example Case. */
  const startHint = connected && !state.has.ct;
  const idle = connected && busy === null;
  const can = (key: string) => idle && Boolean(state?.actions[key]);
  const hasMethod = (m: string) => !info?.methods || info.methods.includes(m);

  const stages = state?.stages;
  const loadStage: StageStatus = stages ? worst(stages.data) : "missing";
  const dijStage: StageStatus = stages ? (stages.dij === "missing" ? "missing" : worst(stages.stf, stages.dij)) : "missing";
  const resultStage: StageStatus = stages ? stages.optimization : "missing";

  const statusText = busy ? busyStatusText(busy, progress) : statusWithFurtherResults(state?.status ?? "Connecting…", state?.results?.tags);

  const folder = folderImport(info);
  const dijSupported = hasMethod("data.load_dij");
  const dijEnabled = idle && dijSupported && state?.actions.load_dij !== false;
  const snapshotEnabled = idle && hasMethod("workflow.snapshot") && Boolean(state?.actions.snapshot);
  const sequencing = state?.sequencing;
  const sequencingSupported = hasMethod("workflow.sequence") && (!connected || sequencing !== undefined);
  const sequenceTip = !sequencingSupported ? "This backend cannot run sequencing." : sequencing?.available ? undefined : (sequencing?.reason ?? undefined);

  /** Qt resolves unapplied plan edits before these steps (optimize and recalc outdate the dij). */
  const guarded = (step: string, outdatesInput: boolean, run: () => unknown) => async () => {
    if (await resolvePendingChanges(step, outdatesInput)) await run();
  };

  return (
    <div className="workflow" data-testid="workflow">
      <div className="status-row">
        <span>Status:</span>
        <span className="status-text" data-testid="workflow-status" title={statusText}>
          {statusText}
        </span>
        <button className="btn" disabled={!idle} onClick={() => void actions.refresh()}>
          Refresh
        </button>
        <button
          className="btn"
          disabled={busy === null || !backend?.canCancel}
          title={
            backend?.canCancel
              ? "Stop the running calculation.\nAn optimization stops after its current iteration and keeps the last iterate (Stop again discards it).\nOther calculations are discarded at the next Python bytecode check."
              : "Stopping needs SharedArrayBuffer (cross-origin isolation)"
          }
          onClick={() => actions.stop()}
          data-testid="btn-stop"
        >
          Stop
        </button>
      </div>
      {busy !== null && <ProgressBar fraction={progress?.fraction ?? null} testId="workflow-progress" />}

      <div className="wf-grid">
        <div className="wf-head">
          <StageDot status={loadStage} testId="dot-load" />
          Loading
        </div>
        <div className="wf-head">
          <StageDot status={dijStage} testId="dot-dij" />
          Dose Influence
        </div>
        <div className="wf-head">
          <StageDot status={resultStage} testId="dot-result" />
          Result Computation
        </div>
        <div className="wf-head">Export / Save</div>

        <button className="btn" disabled={!idle} title={LOAD_FILE_TIP} onClick={() => fileInput.current?.click()} data-testid="btn-load-file">
          Load File
        </button>
        <button
          className="btn"
          disabled={!can("calc_dose_influence")}
          onClick={() => void guarded("Calculate Dose Influence", false, () => actions.calcDoseInfluence())()}
          data-testid="btn-dij"
        >
          Calc. Dose Influence
        </button>
        <button
          className="btn"
          disabled={!can("optimize")}
          onClick={() => void guarded("Optimize", true, () => actions.optimize())()}
          data-testid="btn-optimize"
        >
          Optimize
        </button>
        <button
          className="btn"
          disabled={!snapshotEnabled}
          title={SNAPSHOT_TIP}
          onClick={() => void snapshotResult()}
          data-testid="btn-snapshot"
        >
          Snapshot Result
        </button>

        <button
          className="btn"
          disabled={!idle || !folder.available}
          title={folder.available ? FOLDER_IMPORT_TIP : `${FOLDER_IMPORT_TIP}\n\nNot available: ${folder.reason}`}
          onClick={() => void chooseAndLoadFolder()}
          data-testid="btn-load-folder"
        >
          Load Folder
        </button>
        <button
          className="btn"
          disabled={!dijEnabled}
          title={dijSupported ? "Load a precomputed dose-influence matrix (.mat)" : "This backend cannot load a dose-influence matrix."}
          onClick={() => void chooseAndLoadDij()}
          data-testid="btn-load-dij"
        >
          Load Dij
        </button>
        <button
          className="btn"
          disabled={!can("recalc") || !hasMethod("workflow.recalc")}
          title="Recalculate the dose of the current weights with the current plan"
          onClick={() => void guarded("Recalculate Dose", true, () => actions.recalc())()}
          data-testid="btn-recalc"
        >
          Recalculate Dose
        </button>
        <button
          className="btn"
          disabled={!idle || !state?.has.ct || !hasMethod("export.bundle")}
          title="Export the patient as DICOM, as binary images or as a workspace file"
          onClick={() => void exportPatient()}
          data-testid="btn-export"
        >
          Export…
        </button>

        <button
          className={`btn ${startHint ? "start-hint" : ""}`}
          disabled={!idle || !hasMethod("data.provided_phantoms")}
          title={
            hasMethod("data.provided_phantoms")
              ? startHint
                ? `${START_HINT_TIP}\n${LOAD_PHANTOM_TIP}`
                : LOAD_PHANTOM_TIP
              : "This backend lists no provided phantoms."
          }
          onClick={() => void chooseAndLoadPhantom()}
          data-testid="btn-load-phantom"
        >
          Load Example Case…
        </button>
        <span />
        <button
          className="btn"
          disabled={!idle || !sequencingSupported || !sequencing?.available}
          title={sequenceTip}
          onClick={() => void guarded("Run Sequencing", false, () => actions.sequence())()}
          data-testid="btn-sequence"
        >
          Run Sequencing
        </button>
        <span />
      </div>

      <input
        ref={fileInput}
        type="file"
        hidden
        accept={loadAccept(info)}
        data-testid="file-input"
        onChange={(e) => {
          const file = e.currentTarget.files?.[0];
          e.currentTarget.value = "";
          if (file) void loadFile(file);
        }}
      />
    </div>
  );
}
