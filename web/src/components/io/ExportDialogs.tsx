/**
 * Export dialogs (Qt `_export_dialog.py`): the kind (DICOM, binary images, workspace), then the
 * parts, doses and options of that kind, all from `export.options`. Unavailable entries are shown
 * disabled with the reason.
 */
import { useState } from "react";
import { showDialog } from "../../store/dialogStore";
import type { ExportKind, ExportKindSpec, ExportSelection } from "../../api/protocol/io";
import { Dialog } from "../common";
import "./io.css";

/** The selection the dialog opens with: all available parts and doses, the default options. */
export function defaultExportSelection(spec: ExportKindSpec): Required<ExportSelection> {
  return {
    kind: spec.kind,
    parts: spec.parts.filter((p) => p.default).map((p) => p.id),
    doses: spec.doses.map((d) => d.key),
    options: Object.fromEntries(spec.options.map((o) => [o.id, o.value])),
  };
}

/** Why the selection cannot be exported, `null` when it can (at least one part, doses with doses). */
export function exportSelectionProblem(selection: Required<ExportSelection>): string | null {
  const parts = selection.parts.filter((p) => p !== "doses" || selection.doses.length > 0);
  return parts.length ? null : "Select at least one part to export.";
}

/** Whether an option of the export dialog applies: the grid of the doses (`dose_grid`) matters only with the doses part. */
export function exportOptionEnabled(optionId: string, selection: Pick<Required<ExportSelection>, "parts">): boolean {
  return optionId !== "dose_grid" || selection.parts.includes("doses");
}

function ExportKindView(props: { kinds: ExportKindSpec[]; close: (value: ExportKind | null) => void; isTop: () => boolean }) {
  const first = props.kinds.find((k) => k.available)?.kind ?? null;
  const [kind, setKind] = useState<ExportKind | null>(first);
  return (
    <Dialog
      title="Export"
      testId="export-kind-dialog"
      onClose={() => props.isTop() && props.close(null)}
      buttons={
        <>
          <button className="btn primary" disabled={kind === null} data-testid="export-kind-next" onClick={() => props.close(kind)}>
            Next…
          </button>
          <button className="btn" onClick={() => props.close(null)}>
            Cancel
          </button>
        </>
      }
    >
      <div>What do you want to export?</div>
      {props.kinds.map((k) => (
        <div key={k.kind}>
          <label className={`check radio ${k.available ? "" : "disabled"}`} title={k.available ? k.description : `Not available: ${k.reason}`}>
            <input type="radio" name="export-kind" checked={kind === k.kind} disabled={!k.available} data-testid={`export-kind-${k.kind}`} onChange={() => setKind(k.kind)} />
            {k.label}
          </label>
          <div className="dim indented">{k.available ? k.description : k.reason}</div>
        </div>
      ))}
    </Dialog>
  );
}

/** Ask what to export (the workflow's Export…). */
export function askExportKind(kinds: ExportKindSpec[]): Promise<ExportKind | null> {
  return showDialog<ExportKind | null>(({ close, isTop }) => <ExportKindView kinds={kinds} close={close} isTop={isTop} />);
}

export interface ExportChoiceResult {
  selection: Required<ExportSelection>;
  basename: string;
}

function ExportPartsView(props: { spec: ExportKindSpec; close: (value: ExportChoiceResult | null) => void; isTop: () => boolean }) {
  const { spec } = props;
  const [selection, setSelection] = useState(() => defaultExportSelection(spec));
  const [name, setName] = useState(spec.kind === "workspace" ? "workspace" : `patient_${spec.kind}`);
  const toggle = (list: string[], id: string, on: boolean) => (on ? [...list, id] : list.filter((x) => x !== id));
  const problem = exportSelectionProblem(selection) ?? (name.trim() && !/[\\/]/.test(name) ? null : "Enter a file name without slashes.");
  const dosesOn = selection.parts.includes("doses");
  const submit = () => {
    if (!problem) props.close({ selection, basename: name.trim() });
  };
  return (
    <Dialog
      title={`Export ${spec.label}`}
      testId="export-dialog"
      onClose={() => props.isTop() && props.close(null)}
      buttons={
        <>
          <button className="btn primary" disabled={problem !== null} data-testid="export-ok" onClick={submit}>
            Export
          </button>
          <button className="btn" onClick={() => props.close(null)} data-testid="export-cancel">
            Cancel
          </button>
        </>
      }
    >
      <fieldset className="group">
        <legend>Export</legend>
        {spec.parts.map((part) => (
          <div key={part.id}>
            <label
              className={`check ${part.available && !part.locked ? "" : "disabled"}`}
              title={!part.available ? `Not available: ${part.reason}` : part.locked ? "Always part of this export" : undefined}
            >
              <input
                type="checkbox"
                checked={selection.parts.includes(part.id)}
                disabled={!part.available || part.locked}
                data-testid={`export-part-${part.id}`}
                onChange={(e) => {
                  const on = e.currentTarget.checked;
                  setSelection((s) => ({ ...s, parts: toggle(s.parts, part.id, on) }));
                }}
              />
              {part.label}
            </label>
            {part.id === "doses" &&
              spec.doses.map((dose) => (
                <label key={dose.key} className={`check indented ${dosesOn ? "" : "disabled"}`} title={dose.key}>
                  <input
                    type="checkbox"
                    checked={selection.doses.includes(dose.key)}
                    disabled={!dosesOn}
                    data-testid={`export-dose-${dose.key}`}
                    onChange={(e) => {
                      const on = e.currentTarget.checked;
                      setSelection((s) => ({ ...s, doses: toggle(s.doses, dose.key, on) }));
                    }}
                  />
                  {dose.label}
                </label>
              ))}
          </div>
        ))}
      </fieldset>
      {spec.options.length > 0 && (
        <fieldset className="group">
          <legend>Options</legend>
          <div className="form-rows">
            {spec.options.map((option) =>
              option.type === "bool" ? (
                <label key={option.id} className={`check span2 ${exportOptionEnabled(option.id, selection) ? "" : "disabled"}`} title={option.tooltip}>
                  <input
                    type="checkbox"
                    checked={Boolean(selection.options[option.id])}
                    disabled={!exportOptionEnabled(option.id, selection)}
                    data-testid={`export-option-${option.id}`}
                    onChange={(e) => {
                      const on = e.currentTarget.checked;
                      setSelection((s) => ({ ...s, options: { ...s.options, [option.id]: on } }));
                    }}
                  />
                  {option.label}
                </label>
              ) : (
                [
                  <label key={`${option.id}-label`} htmlFor={`export-option-${option.id}`}>
                    {option.label}:
                  </label>,
                  <select
                    key={option.id}
                    id={`export-option-${option.id}`}
                    value={String(selection.options[option.id])}
                    data-testid={`export-option-${option.id}`}
                    onChange={(e) => {
                      const value = e.currentTarget.value;
                      setSelection((s) => ({ ...s, options: { ...s.options, [option.id]: value } }));
                    }}
                  >
                    {option.choices.map((c) => (
                      <option key={c.value} value={c.value} disabled={!c.available} title={c.reason ?? undefined}>
                        {c.available ? c.label : `${c.label} (not available)`}
                      </option>
                    ))}
                  </select>,
                ]
              ),
            )}
          </div>
        </fieldset>
      )}
      <div className="form-rows">
        <label htmlFor="export-name">File name:</label>
        <input id="export-name" type="text" value={name} data-testid="export-name" onChange={(e) => setName(e.currentTarget.value)} onKeyDown={(e) => e.key === "Enter" && submit()} />
      </div>
      {problem && <div className="form-error">{problem}</div>}
      <div className="dim">{spec.kind === "workspace" ? "The file is saved through your browser's download." : "The files are saved as one zip archive through your browser's download."}</div>
    </Dialog>
  );
}

/** Ask for the parts, doses, options and file name of an export of one kind. */
export function askExportParts(spec: ExportKindSpec): Promise<ExportChoiceResult | null> {
  return showDialog<ExportChoiceResult | null>(({ close, isTop }) => <ExportPartsView spec={spec} close={close} isTop={isTop} />);
}
