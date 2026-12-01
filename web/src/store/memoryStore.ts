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
import { OOM_FAILED_ADVICE } from "../api/pyodide/outOfMemory";

interface MemoryState {
  /** Largest WebAssembly memory that could be allocated; 0 when even the smallest failed, null while unknown. */
  probeBytes: number | null;
  wasmBytes: number | null;
  tabBytes: number | null;
  /** Native libraries loaded by the Python runtime and the size of their WebAssembly. */
  libraries: { count: number; bytes: number } | null;
}

export const useMemory = create<MemoryState>(() => ({ probeBytes: null, wasmBytes: null, tabBytes: null, libraries: null }));

const PROBE_TIMEOUT_MS = 5000;

/** Run the allocation probe in a worker that is terminated afterwards; never rejects. */
export function probeMemory(): Promise<void> {
  return new Promise<void>((resolve) => {
    // ?simulateProbeMb=N: pretend the probe found N MB (development server only).
    const simulated = import.meta.env.DEV ? new URLSearchParams(globalThis.location?.search ?? "").get("simulateProbeMb") : null;
    if (simulated !== null && Number.isFinite(Number(simulated))) {
      useMemory.setState({ probeBytes: Number(simulated) * MB });
      resolve();
      return;
    }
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
  type Info = { wasmBytes: number | null; libraries: MemoryState["libraries"] } | null;
  const memoryInfo = (backend as { memoryInfo?: () => Promise<Info> }).memoryInfo?.bind(backend);
  const tabApi = performance as unknown as TabMemoryApi;
  const canMeasureTab = globalThis.crossOriginIsolated && typeof tabApi.measureUserAgentSpecificMemory === "function";
  const tick = async () => {
    try {
      const [info, tabBytes] = await Promise.all([
        memoryInfo ? memoryInfo() : Promise.resolve(null),
        canMeasureTab ? tabApi.measureUserAgentSpecificMemory!().then((r) => r.bytes) : Promise.resolve(null),
      ]);
      useMemory.setState((s) => ({
        wasmBytes: info?.wasmBytes ?? s.wasmBytes,
        libraries: info?.libraries ?? s.libraries,
        tabBytes: tabBytes ?? s.tabBytes,
      }));
    } catch {
      // unsupported or the tab is hidden: keep the last values
    }
    setTimeout(() => void tick(), POLL_MS);
  };
  void tick();
}

const MB = 1 << 20;

export const MEMORY_TOOLTIP = [
  "Python: the WebAssembly heap of the Python runtime (it only grows) and what this tab could allocate at startup.",
  "Libraries: native libraries loaded so far and the size of their WebAssembly; the browser compiles them into machine code, which needs memory of its own.",
  "Tab: the whole tab, where the browser reports it (Chromium).",
].join("\n");

export function formatBytes(bytes: number): string {
  return bytes >= 1024 * MB ? `${(bytes / (1024 * MB)).toFixed(bytes >= 10 * 1024 * MB ? 0 : 1)} GB` : `${Math.round(bytes / MB)} MB`;
}

/**
 * Below this, the tab cannot hold a typical session. 64-bit browsers allocate the full 4 GB of
 * WebAssembly memory; a 32-bit browser (4 GB address space for everything, fragmented) gets far less
 * and also has a small cap on compiled code, which loading scipy exceeds.
 */
export const LOW_MEMORY_BYTES = 2048 * MB;

const USE_64_BIT = "Please use a 64-bit browser (e.g. the 64-bit Firefox or Chrome).";

function lowMemoryReason(probeBytes: number | null): string | null {
  if (probeBytes === null || probeBytes >= LOW_MEMORY_BYTES) return null;
  const amount = probeBytes === 0 ? "less than 256 MB" : `only about ${formatBytes(probeBytes)}`;
  return `This browser can give pyRadPlan ${amount} of memory, probably because it is a 32-bit browser.`;
}

/** Warning about a probe result too small for pyRadPlan, or null. */
export function lowMemoryWarning(probeBytes: number | null): string | null {
  const reason = lowMemoryReason(probeBytes);
  return reason && `${reason} pyRadPlan may fail to load or run out of memory. ${USE_64_BIT}`;
}

/** Advice after the boot ran out of memory: a 64-bit browser if the probe was low, else closing tabs. */
export function outOfMemoryAdvice(probeBytes: number | null): string {
  const reason = lowMemoryReason(probeBytes);
  return reason ? `${reason} ${USE_64_BIT}` : OOM_FAILED_ADVICE;
}

/** Splash line for the probe result, or null while it is unknown. */
export function probeLabel(probeBytes: number | null): string | null {
  if (probeBytes === null) return null;
  if (probeBytes === 0) return "Memory: this tab can allocate less than 256 MB of WebAssembly memory";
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
  if (s.libraries && s.libraries.count > 1) parts.push(`libraries ${s.libraries.count} (${formatBytes(s.libraries.bytes)})`);
  if (s.tabBytes !== null) parts.push(`tab ${formatBytes(s.tabBytes)}`);
  return { text: `Memory: ${parts.join(" · ")}`, warn };
}
