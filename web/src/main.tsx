import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { backendKindFromUrl, createBackend } from "./api";
import { App } from "./App";
import { noticeAcknowledged } from "./components/help/notice";
import { connect, log } from "./store/appStore";
import { lowMemoryWarning, probeMemory, startMemoryPolling, useMemory } from "./store/memoryStore";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

const kind = backendKindFromUrl();
// Measured before the backend starts, so the probe's allocation is gone when Pyodide grows its heap.
const probed = probeMemory();
// Nothing is downloaded (Pyodide, the wheels, jsDelivr) before the first-visit notice is acknowledged.
noticeAcknowledged()
  .then(() => probed)
  .then(() => {
    log("info", `Starting ${kind} backend${globalThis.crossOriginIsolated ? "" : " (not cross-origin isolated: Stop is unavailable)"}`);
    return createBackend(kind, undefined, { retryOutOfMemory: !lowMemoryWarning(useMemory.getState().probeBytes) });
  })
  .then(async (backend) => {
    await connect(backend);
    startMemoryPolling(backend);
  })
  .catch((err: unknown) => log("error", `Backend failed: ${err instanceof Error ? err.message : String(err)}`));
