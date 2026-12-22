/**
 * Import DICOM dialog (Qt `_dicom_import_dialog.py`): which CT series, structure set and dose of
 * an uploaded folder to import. Same entries and defaults as Qt: the first structure set and the
 * plan's physical dose ("Auto") are preselected.
 */
import { useState } from "react";
import { showDialog } from "../../store/dialogStore";
import type { DicomCatalog, DicomSelection } from "../../api/protocol/io";
import { Dialog } from "../common";
import { ADOPT_GRID_HINT, ADOPT_GRID_LABEL, OWN_GRID_HINT, OWN_GRID_LABEL, dicomGridOptions } from "./doseGridOptions";
import "./io.css";

const NO_DOSE = "__none__";
const AUTO_DOSE = "__auto__";
const NO_STRUCT = "__none__";

export function seriesLabel(s: DicomCatalog["series"][number]): string {
  return `${s.description || s.series_uid.slice(0, 12)}  (${s.num_slices} slices)`;
}

export function defaultDicomSelection(catalog: DicomCatalog): DicomSelection {
  return {
    series_uid: catalog.series[0]?.series_uid ?? null,
    struct_file: catalog.structs[0]?.file ?? null,
    load_dose: catalog.doses.length > 0,
    dose_file: null,
    own_grid: true,
    adopt_dose_grid: false,
  };
}

function DicomImportView(props: { catalog: DicomCatalog; close: (value: DicomSelection | null) => void; isTop: () => boolean }) {
  const { catalog } = props;
  const initial = defaultDicomSelection(catalog);
  const [series, setSeries] = useState(initial.series_uid ?? "");
  const [struct, setStruct] = useState(initial.struct_file ?? NO_STRUCT);
  const [dose, setDose] = useState(catalog.doses.length ? AUTO_DOSE : NO_DOSE);
  const [ownGrid, setOwnGrid] = useState(initial.own_grid ?? true);
  const [adopt, setAdopt] = useState(initial.adopt_dose_grid ?? false);
  const grid = dicomGridOptions({ loadDose: dose !== NO_DOSE, ownGrid, adopt });
  const accept = () =>
    props.close({
      series_uid: series || null,
      struct_file: struct === NO_STRUCT ? null : struct,
      load_dose: dose !== NO_DOSE,
      dose_file: dose === NO_DOSE || dose === AUTO_DOSE ? null : dose,
      own_grid: grid.own_grid,
      adopt_dose_grid: grid.adopt_dose_grid,
    });
  return (
    <Dialog
      title="Import DICOM"
      testId="dicom-import-dialog"
      onClose={() => props.isTop() && props.close(null)}
      buttons={
        <>
          <button className="btn primary" data-testid="dicom-import-ok" onClick={accept}>
            OK
          </button>
          <button className="btn" data-testid="dicom-import-cancel" onClick={() => props.close(null)}>
            Cancel
          </button>
        </>
      }
    >
      <div className="dim" data-testid="dicom-local-note">
        {LOCAL_READ_NOTE}
      </div>
      <div className="form-rows">
        <label htmlFor="dicom-series">CT series:</label>
        <select id="dicom-series" value={series} data-testid="dicom-series" onChange={(e) => setSeries(e.currentTarget.value)}>
          {catalog.series.map((s) => (
            <option key={s.series_uid} value={s.series_uid}>
              {seriesLabel(s)}
            </option>
          ))}
        </select>
        <label htmlFor="dicom-struct">Structure set:</label>
        <select id="dicom-struct" value={struct} data-testid="dicom-struct" onChange={(e) => setStruct(e.currentTarget.value)}>
          <option value={NO_STRUCT}>None</option>
          {catalog.structs.map((s) => (
            <option key={s.file} value={s.file}>
              {`${s.label}  [${s.modality}, ${s.structure_names.length} structures]`}
            </option>
          ))}
        </select>
        <label htmlFor="dicom-dose">Dose:</label>
        <select id="dicom-dose" value={dose} data-testid="dicom-dose" onChange={(e) => setDose(e.currentTarget.value)}>
          <option value={NO_DOSE}>None</option>
          {catalog.doses.length > 0 && <option value={AUTO_DOSE}>Auto (plan physical dose)</option>}
          {catalog.doses.map((d) => (
            <option key={d.file} value={d.file}>
              {`${d.description || d.file}  [${d.summation}]`}
            </option>
          ))}
        </select>
      </div>
      <label className="check" title={OWN_GRID_HINT}>
        <input type="checkbox" checked={ownGrid} disabled={!grid.ownGridEnabled} data-testid="dicom-own-grid" onChange={(e) => setOwnGrid(e.currentTarget.checked)} />
        {OWN_GRID_LABEL}
      </label>
      <label className="check" title={ADOPT_GRID_HINT}>
        <input type="checkbox" checked={adopt} disabled={!grid.adoptEnabled} data-testid="dicom-adopt-grid" onChange={(e) => setAdopt(e.currentTarget.checked)} />
        {ADOPT_GRID_LABEL}
      </label>
    </Dialog>
  );
}

/** Shown in the Import DICOM dialog: the scanned files never left the browser. */
export const LOCAL_READ_NOTE = "The files were read locally in this browser tab. Nothing has been sent to a server.";

function LocalFolderView(props: { pick: () => Promise<File[]>; close: (value: PickedFolder | null) => void; isTop: () => boolean }) {
  return (
    <Dialog
      title="Load Folder"
      testId="local-folder-notice"
      onClose={() => props.isTop() && props.close(null)}
      buttons={
        <>
          {/* The picker opens in this click handler: browsers open file choosers on user gestures only. */}
          <button className="btn primary" data-testid="local-folder-choose" onClick={() => props.close({ files: props.pick() })}>
            Choose Folder…
          </button>
          <button className="btn" data-testid="local-folder-cancel" onClick={() => props.close(null)}>
            Cancel
          </button>
        </>
      }
    >
      <p>
        Imported files and folders are read <b>locally in this browser tab</b>. They stay on your computer: nothing is sent to a server or uploaded to a remote location.
      </p>
      <p className="dim">
        Your browser will next ask whether to &ldquo;upload&rdquo; the folder to this site. That is the browser&rsquo;s wording for letting this page read
        the files; they are not transferred anywhere.
      </p>
    </Dialog>
  );
}

/** The picker opened from the note: its files arrive once the user has chosen a folder. */
export interface PickedFolder {
  files: Promise<File[]>;
}

/** The note before the folder picker; `null` when cancelled. */
export function askLocalFolder(pick: () => Promise<File[]>): Promise<PickedFolder | null> {
  return showDialog<PickedFolder | null>(({ close, isTop }) => <LocalFolderView pick={pick} close={close} isTop={isTop} />);
}

export function askImportDicom(catalog: DicomCatalog): Promise<DicomSelection | null> {
  return showDialog<DicomSelection | null>(({ close, isTop }) => <DicomImportView catalog={catalog} close={close} isTop={isTop} />);
}
