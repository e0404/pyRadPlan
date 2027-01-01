/**
 * Example Datasets tab of the Base Data dialog (Qt `menus/_datasets.py`): the datasets of
 * `datasets.list` with their cases, which of them the backend has already downloaded, and
 * downloading or removing a case or all cases of a dataset.
 */
import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import type { ExampleCase, ExampleDataset } from "../../api/protocol/io";
import { storeInternals, useApp } from "../../store/appStore";
import { ProgressBar } from "../common";
import { downloadCases, removeExampleData } from "../../store/ioActions";
import { feature } from "../io/capabilities";

/** Size of files for the user, e.g. "66 MB". */
export function sizeText(size: number): string {
  return size >= 1e9 ? `${(size / 1e9).toFixed(1)} GB` : `${Math.max(size / 1e6, 1).toFixed(0)} MB`;
}

export const totalSize = (cases: ExampleCase[]): number => cases.reduce((sum, c) => sum + c.size, 0);

export const missingCases = (dataset: ExampleDataset): ExampleCase[] => dataset.cases.filter((c) => !c.downloaded);

/** The dataset of a selected name and the selected case, `null` if the dataset itself is selected. */
export function findSelection(datasets: ExampleDataset[], name: string | null): { dataset: ExampleDataset | null; single: ExampleCase | null } {
  for (const dataset of datasets) {
    if (dataset.name === name) return { dataset, single: null };
    const single = dataset.cases.find((c) => c.name === name);
    if (single) return { dataset, single };
  }
  return { dataset: null, single: null };
}

export function DatasetTab() {
  const info = useApp((s) => s.info);
  const busy = useApp((s) => s.busy);
  const progress = useApp((s) => s.progress);
  const openFolder = feature(info, "open_folder");
  const persistence = feature(info, "base_data_persistence");
  const [datasets, setDatasets] = useState<ExampleDataset[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [status, setStatus] = useState<{ text: string; error?: boolean } | null>(null);
  const [running, setRunning] = useState<{ name: string; last: boolean } | null>(null);
  const stop = useRef(false);

  const load = useCallback(async () => {
    try {
      const listed = (await storeInternals.call("datasets.list", {})).datasets;
      setDatasets(listed);
      setSelected((name) => (findSelection(listed, name).dataset ? name : (listed[0]?.name ?? null)));
    } catch (err) {
      setStatus({ text: err instanceof Error ? err.message : String(err), error: true });
    }
  }, []);

  useEffect(() => {
    void load();
    // Closing the dialog ends the downloads after the running case
    return () => {
      stop.current = true;
    };
  }, [load]);

  const { dataset, single } = findSelection(datasets, selected);
  const missing = dataset ? missingCases(dataset) : [];
  const present = (single ? [single] : (dataset?.cases ?? [])).filter((c) => c.downloaded);
  const canDownload = !busy && dataset !== null && !dataset.blocked;
  const shown = single ?? dataset;

  const start = async (cases: ExampleCase[]) => {
    stop.current = false;
    const error = await downloadCases(
      cases.map((c) => c.name),
      (name, index) => {
        if (stop.current) return false;
        setRunning({ name, last: index === cases.length - 1 });
        setStatus({ text: `Downloading ${name}${cases.length > 1 ? ` (${index + 1} of ${cases.length})` : ""}` });
        if (index > 0) void load();
        return true;
      },
    );
    setRunning(null);
    setStatus(error === null ? { text: "Download finished." } : { text: error, error: true });
    await load();
  };
  const remove = async () => {
    if (dataset && (await removeExampleData(single?.name ?? dataset.name, present.length, sizeText(totalSize(present))))) {
      setStatus(null);
      await load();
    }
  };

  const row = (name: string, className: string, cells: string[], tooltip: string) => (
    <tr key={name} className={`${className} ${selected === name ? "selected" : ""}`} title={tooltip} onClick={() => setSelected(name)} data-testid={`dataset-row-${name}`}>
      {cells.map((text, i) => (
        <td key={i}>{text}</td>
      ))}
    </tr>
  );
  const state = (c: ExampleCase) => (running?.name === c.name ? "Downloading…" : c.downloaded ? "Downloaded" : "Not downloaded");

  return (
    <div className="kind-tab" data-testid="base-data-tab-datasets">
      <div>The cases of these open datasets are offered by Load Example Case. pyRadPlan downloads a case when it is first loaded, or here in advance.</div>
      <div className="table-wrap base-data-table">
        <table className="qt selectable">
          <thead>
            <tr>
              {["Case", "Description", "Size", "Status"].map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {datasets.map((d) => (
              <Fragment key={d.name}>
                {row(d.name, "dataset-row", [d.name, d.description, sizeText(totalSize(d.cases)), `${d.cases.length - missingCases(d).length} of ${d.cases.length} downloaded`], d.description)}
                {d.cases.map((c) => row(c.name, "case-row", [c.label, c.description, sizeText(c.size), state(c)], c.downloaded ? c.path : c.description))}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
      {dataset && shown && (
        <div className="phantom-details" data-testid="dataset-details">
          <p>License: {shown.license}</p>
          <p>Please cite: {shown.citation}</p>
          {dataset.homepage.startsWith("https://") && (
            <p>
              <a href={dataset.homepage} target="_blank" rel="noreferrer noopener">
                {dataset.homepage}
              </a>
            </p>
          )}
          {persistence.available ? (
            <p>Folder: {dataset.folder}</p>
          ) : (
            <p data-testid="dataset-note">Downloaded cases last until the page is closed. The browser has limited memory, so prefer small cases (LOWRES).</p>
          )}
          {dataset.blocked && <p data-testid="dataset-blocked">{dataset.blocked}</p>}
        </div>
      )}
      {status && (
        <div className={status.error ? "form-error" : ""} data-testid="dataset-status">
          {status.text}
          {running && (progress?.detail ? ` · ${progress.detail}` : "…")}
        </div>
      )}
      {running && <ProgressBar fraction={progress?.fraction ?? null} testId="dataset-progress" />}
      <div className="row">
        <button className="btn" disabled={!canDownload || !single || single.downloaded} onClick={() => single && void start([single])} data-testid="dataset-download">
          Download
        </button>
        <button className="btn" disabled={!canDownload || !missing.length} title={`Download all cases of ${dataset?.name ?? ""} that are missing here`} onClick={() => void start(missing)} data-testid="dataset-download-all">
          Download all{missing.length ? ` (${sizeText(totalSize(missing))})` : ""}
        </button>
        <button
          className="btn"
          disabled={!running || running.last}
          title="Stop after the case that is being downloaded"
          onClick={() => {
            stop.current = true;
          }}
          data-testid="dataset-stop"
        >
          Stop
        </button>
        <button className="btn" disabled={!!busy || !present.length} title="Delete the downloaded files of the case or dataset" onClick={() => void remove()} data-testid="dataset-remove">
          Remove
        </button>
        <span className="spacer" />
        <button className="btn" disabled={!openFolder.available} title={openFolder.reason ?? dataset?.folder} data-testid="dataset-open">
          Open folder
        </button>
      </div>
    </div>
  );
}
