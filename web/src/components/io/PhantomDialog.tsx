/**
 * Load Phantom… (Qt `_phantom_dialog.py`): choose one of the provided phantoms, each listed with
 * where it comes from (`local`, or `download` for one that must be fetched first).
 */
import { useState } from "react";
import { showDialog } from "../../store/dialogStore";
import { Dialog } from "../common";
import { phantomChoiceLabel, type PhantomChoice } from "./menuModel";
import "./io.css";

function PhantomView({ choices, close }: { choices: PhantomChoice[]; close: (value: string | null) => void }) {
  const [name, setName] = useState(choices[0]?.name ?? "");
  const tooltip = choices.find((c) => c.name === name)?.tooltip;
  return (
    <Dialog
      title="Load Phantom"
      testId="phantom-dialog"
      onClose={() => close(null)}
      buttons={
        <>
          <button className="btn primary" data-testid="phantom-dialog-ok" disabled={!choices.length} onClick={() => close(name)}>
            Load
          </button>
          <button className="btn" onClick={() => close(null)}>
            Cancel
          </button>
        </>
      }
    >
      <p>Load one of the phantoms provided with pyRadPlan or in your phantom folder. The current patient is replaced.</p>
      {choices.length ? (
        <div className="form-rows">
          <label htmlFor="phantom-choice">Phantom:</label>
          <select id="phantom-choice" data-testid="phantom-choice" value={name} title={tooltip} onChange={(e) => setName(e.target.value)}>
            {choices.map((c) => (
              <option key={c.name} value={c.name} title={c.tooltip}>
                {phantomChoiceLabel(c)}
              </option>
            ))}
          </select>
        </div>
      ) : (
        <p data-testid="phantom-dialog-empty">No phantoms are available.</p>
      )}
    </Dialog>
  );
}

/** The name of the chosen phantom, `null` if cancelled. */
export function askPhantom(choices: PhantomChoice[]): Promise<string | null> {
  return showDialog(({ close }) => <PhantomView choices={choices} close={close} />);
}
