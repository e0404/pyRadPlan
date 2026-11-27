/**
 * Memory figures shown on the splash screen and in the status bar.
 *
 * Browsers do not report free memory, so three things are measured: the largest WebAssembly
 * memory a throw-away worker can still allocate (`probeBytes`, all browsers), the size of the
 * Python runtime's heap (`wasmBytes`, Pyodide backend) and, where the browser offers it
 * (Chromium, cross-origin isolated), the memory of the whole tab (`tabBytes`).
 */
import { create } from "zustand";
import type { Backend } from "../api";

interface MemoryState {
  /** Largest WebAssembly memory that could be allocated; 0 when even the smallest failed, null while unknown. */
  probeBytes: number | null;
  wasmBytes: number | null;
  tabBytes: number | null;
}

export const useMemory = create<MemoryState>(() => ({ probeBytes: null, wasmBytes: null, tabBytes: null }));

const PROBE_TIMEOUT_MS = 5000;

/** Run the allocation probe in a worker that is terminated afterwards; never rejects. */
export function probeMemory(): Promise<void> {
  return new Promise<void>((resolve) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL("../memoryProbe.worker.ts", import.meta.url), { type: "module" });
    } catch {
      resolve();
      return;
    }
    const done = (bytes: number | null) => {
      clearTimeout(timer);
      worker.terminate();
      if (bytes !== null) useMemory.setState({ probeBytes: bytes });
      resolve();
    };
    const timer = setTimeout(() => done(null), PROBE_TIMEOUT_MS);
    worker.onmessage = (ev: MessageEvent<number>) => done(ev.data);
    worker.onerror = () => done(null);
  });
}

interface TabMemoryApi {
  measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }>;
}

const POLL_MS = 3000;
let polling = false;

/** Poll the memory figures of `backend` for the rest of the page's life (once). */
export function startMemoryPolling(backend: Backend): void {
  if (polling) return;
  polling = true;
  const wasmMemory = (backend as { wasmMemory?: () => Promise<number | null> }).wasmMemory?.bind(backend);
  const tabApi = performance as unknown as TabMemoryApi;
  const canMeasureTab = globalThis.crossOriginIsolated && typeof tabApi.measureUserAgentSpecificMemory === "function";
  const tick = async () => {
    try {
      const [wasmBytes, tabBytes] = await Promise.all([
        wasmMemory ? wasmMemory() : Promise.resolve(null),
        canMeasureTab ? tabApi.measureUserAgentSpecificMemory!().then((r) => r.bytes) : Promise.resolve(null),
      ]);
      useMemory.setState((s) => ({ wasmBytes: wasmBytes ?? s.wasmBytes, tabBytes: tabBytes ?? s.tabBytes }));
    } catch {
      // unsupported or the tab is hidden: keep the last values
    }
    setTimeout(() => void tick(), POLL_MS);
  };
  void tick();
}

const MB = 1 << 20;

export function formatBytes(bytes: number): string {
  return bytes >= 1024 * MB ? `${(bytes / (1024 * MB)).toFixed(bytes >= 10 * 1024 * MB ? 0 : 1)} GB` : `${Math.round(bytes / MB)} MB`;
}

/** Splash line for the probe result, or null while it is unknown. */
export function probeLabel(probeBytes: number | null): string | null {
  if (probeBytes === null) return null;
  if (probeBytes === 0) return "Memory: less than 256 MB can be allocated in this tab; pyRadPlan will probably run out of memory";
  return `Memory: this tab can allocate at least ${formatBytes(probeBytes)} of WebAssembly memory`;
}

/** Status bar text and whether it warns, or null when nothing is known yet. */
export function memoryStatus(s: MemoryState): { text: string; warn: boolean } | null {
  if (s.wasmBytes === null && s.tabBytes === null) return null;
  const parts: string[] = [];
  let warn = false;
  if (s.wasmBytes !== null) {
    const limit = s.probeBytes && s.probeBytes > 0 ? s.probeBytes : 4096 * MB;
    parts.push(`Python ${formatBytes(s.wasmBytes)} of ${s.probeBytes && s.probeBytes < 4096 * MB ? "≥ " : "up to "}${formatBytes(limit)}`);
    warn = s.wasmBytes > 0.75 * limit;
  }
  if (s.tabBytes !== null) parts.push(`tab ${formatBytes(s.tabBytes)}`);
  return { text: `Memory: ${parts.join(" · ")}`, warn };
}
