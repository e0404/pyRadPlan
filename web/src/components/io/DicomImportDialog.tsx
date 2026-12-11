/**
 * Import DICOM dialog (Qt `_dicom_import_dialog.py`): which CT series, structure set and dose of
 * an uploaded folder to import. Same entries and defaults as Qt: the first structure set and the
 * plan's physical dose ("Auto") are preselected.
 */
import { useState } from "react";
import { showDialog } from "../../store/dialogStore";
import type { DicomCatalog, DicomSelection } from "../../api/protocol/io";
import { Dialog } from "../common";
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
  };
}

function DicomImportView(props: { catalog: DicomCatalog; close: (value: DicomSelection | null) => void; isTop: () => boolean }) {
  const { catalog } = props;
  const initial = defaultDicomSelection(catalog);
  const [series, setSeries] = useState(initial.series_uid ?? "");
  const [struct, setStruct] = useState(initial.struct_file ?? NO_STRUCT);
  const [dose, setDose] = useState(catalog.doses.length ? AUTO_DOSE : NO_DOSE);
  const accept = () =>
    props.close({
      series_uid: series || null,
      struct_file: struct === NO_STRUCT ? null : struct,
      load_dose: dose !== NO_DOSE,
      dose_file: dose === NO_DOSE || dose === AUTO_DOSE ? null : dose,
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
    </Dialog>
  );
}

export function askImportDicom(catalog: DicomCatalog): Promise<DicomSelection | null> {
  return showDialog<DicomSelection | null>(({ close, isTop }) => <DicomImportView catalog={catalog} close={close} isTop={isTop} />);
}
