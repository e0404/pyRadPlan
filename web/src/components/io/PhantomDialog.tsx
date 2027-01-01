/**
 * Load Example Case… (Qt `_phantom_dialog.py`): choose one of the curated phantoms of
 * `data.provided_phantoms` (those shipped with pyRadPlan, those of
 * `settings.provided_phantoms_path`, then the downloadable ones), each listed with where it
 * comes from (`local`, or `download` and its size for one that must be fetched first) and
 * under the heading of its group, e.g. its dataset, whose license and citation are shown.
 */
import { useState } from "react";
import type { ProvidedPhantom } from "../../api/protocol/io";
import { showDialog } from "../../store/dialogStore";
import { Dialog } from "../common";
import "./io.css";

/** Entry of the dropdown, e.g. "TG119 (local)" or "LIVER (download, 66 MB)". */
export function phantomLabel(phantom: ProvidedPhantom): string {
  const size = phantom.size == null ? "" : `, ${(phantom.size / 1e6).toFixed(0)} MB`;
  // Datasets name their cases "<group>/<case>", and the group is the heading
  const name = phantom.group && phantom.name.startsWith(`${phantom.group}/`) ? phantom.name.slice(phantom.group.length + 1) : phantom.name;
  return `${name} (${phantom.location}${size})`;
}

/** Tooltip of a dropdown entry: where the phantom comes from. */
export function phantomTooltip(phantom: ProvidedPhantom): string {
  return phantom.source === "bundled" ? "Shipped with pyRadPlan" : phantom.path;
}

/** The phantoms by group, in the order in which the groups first appear. */
export function phantomGroups(phantoms: ProvidedPhantom[]): { group: string; phantoms: ProvidedPhantom[] }[] {
  const groups = new Map<string, ProvidedPhantom[]>();
  for (const phantom of phantoms) {
    const group = phantom.group ?? "";
    groups.set(group, [...(groups.get(group) ?? []), phantom]);
  }
  return [...groups].map(([group, members]) => ({ group, phantoms: members }));
}

/** What the chosen phantom is, its license, what to cite and a link to its web page. */
function PhantomDetails({ phantom }: { phantom: ProvidedPhantom }) {
  const { description, license, citation, homepage } = phantom;
  if (!(description || license || citation || homepage)) return null;
  return (
    <div className="phantom-details" data-testid="phantom-details">
      {description && <p>{description}</p>}
      {license && <p>License: {license}</p>}
      {citation && <p>Please cite: {citation}</p>}
      {homepage?.startsWith("https://") && (
        <p>
          <a href={homepage} target="_blank" rel="noreferrer noopener">
            {homepage}
          </a>
        </p>
      )}
    </div>
  );
}

function PhantomView({ phantoms, note, close }: { phantoms: ProvidedPhantom[]; note?: string | null; close: (value: string | null) => void }) {
  const [name, setName] = useState(phantoms[0]?.name ?? "");
  const chosen = phantoms.find((p) => p.name === name);
  const groups = phantomGroups(phantoms);
  const option = (p: ProvidedPhantom) => (
    <option key={p.name} value={p.name} title={phantomTooltip(p)}>
      {phantomLabel(p)}
    </option>
  );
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
            {groups.map(({ group, phantoms: members }) =>
              groups.length > 1 && group ? (
                <optgroup key={group} label={group}>
                  {members.map(option)}
                </optgroup>
              ) : (
                members.map(option)
              ),
            )}
          </select>
        </div>
      ) : (
        <p data-testid="phantom-dialog-empty">No example cases are available.</p>
      )}
      {chosen && <PhantomDetails phantom={chosen} />}
      {note && <p data-testid="phantom-dialog-note">{note}</p>}
    </Dialog>
  );
}

/** The name of the chosen phantom, `null` if cancelled. `note` says why some are not listed. */
export function askPhantom(phantoms: ProvidedPhantom[], note?: string | null): Promise<string | null> {
  return showDialog(({ close }) => <PhantomView phantoms={phantoms} note={note} close={close} />);
}
