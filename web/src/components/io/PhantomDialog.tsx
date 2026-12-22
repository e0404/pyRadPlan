/**
 * Load Example Case… (Qt `_phantom_dialog.py`): choose one of the curated phantoms of
 * `data.provided_phantoms` (those shipped with pyRadPlan, then those of
 * `settings.provided_phantoms_path`), each listed with where it comes from (`local`, or
 * `download` for one that must be fetched first).
 */
import { useState } from "react";
import type { ProvidedPhantom } from "../../api/protocol/io";
import { showDialog } from "../../store/dialogStore";
import { Dialog } from "../common";
import "./io.css";

/** Entry of the dropdown, e.g. "TG119 (local)". */
export function phantomLabel(phantom: ProvidedPhantom): string {
  return `${phantom.name} (${phantom.location})`;
}

/** Tooltip of a dropdown entry: where the phantom comes from. */
export function phantomTooltip(phantom: ProvidedPhantom): string {
  return phantom.source === "bundled" ? "Shipped with pyRadPlan" : phantom.path;
}

function PhantomView({ phantoms, close }: { phantoms: ProvidedPhantom[]; close: (value: string | null) => void }) {
  const [name, setName] = useState(phantoms[0]?.name ?? "");
  const chosen = phantoms.find((p) => p.name === name);
  return (
    <Dialog
      title="Load Example Case"
      testId="phantom-dialog"
      onClose={() => close(null)}
      buttons={
        <>
          <button className="btn primary" data-testid="phantom-dialog-ok" disabled={!phantoms.length} onClick={() => close(name)}>
            Load
          </button>
          <button className="btn" onClick={() => close(null)}>
            Cancel
          </button>
        </>
      }
    >
      <p>Load one of the example cases provided with pyRadPlan.</p>
      {phantoms.length ? (
        <div className="form-rows">
          <label htmlFor="phantom-choice">Phantom:</label>
          <select id="phantom-choice" data-testid="phantom-choice" value={name} title={chosen && phantomTooltip(chosen)} onChange={(e) => setName(e.target.value)}>
            {phantoms.map((p) => (
              <option key={p.name} value={p.name} title={phantomTooltip(p)}>
                {phantomLabel(p)}
              </option>
            ))}
          </select>
        </div>
      ) : (
        <p data-testid="phantom-dialog-empty">No example cases are available.</p>
      )}
    </Dialog>
  );
}

/** The name of the chosen phantom, `null` if cancelled. */
export function askPhantom(phantoms: ProvidedPhantom[]): Promise<string | null> {
  return showDialog(({ close }) => <PhantomView phantoms={phantoms} close={close} />);
}
