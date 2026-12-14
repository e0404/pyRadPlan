/**
 * Module web worker hosting Pyodide + pyRadPlan.
 *
 * Boot: load the Pyodide runtime (self-hosted from the npm package, see vite.config.ts),
 * install pyRadPlan with `installPyRadPlan` from `web/pyodide/bootstrap.js` using the wheels
 * listed in `<pyrp>/manifest.json`, then import `pyRadPlan.app` through `glue.py`.
 * Requests are forwarded one at a time to `pyRadPlan.app.dispatch(request, emit)`; events
 * stream back while a request runs.
 */
import type { PyodideAPI } from "pyodide";
import type { BackendEvent, WireResponse } from "../protocol";
import type { BootStatus } from "../backend";
import type { MainToWorker, WorkerConfig, WorkerToMain, LocalFileRequest } from "./messages";
import { LocalFiles } from "./localFiles";
import { heapMemory } from "./heapMemory";
import glueSource from "./glue.py?raw";
import { OOM_FAILED_MESSAGE, isLibraryLoadFailure, isOutOfMemory } from "./outOfMemory";

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent) => void) | null;
}
const scope = self as unknown as WorkerScope;

/** The parts of `web/pyodide/bootstrap.js` used here. */
interface WheelSources {
  wheel: string;
  shimWheel: string;
  pureWheels: string[];
}

interface InstallProgress {
  stage: string;
  fraction: number;
  detail?: string;
}

interface BootstrapModule {
  installPyRadPlan: (
    pyodide: PyodideAPI,
    options: WheelSources & { plotting?: boolean; onProgress?: (event: InstallProgress) => void },
  ) => Promise<{ version: string; timings: Record<string, number> }>;
  wheelsFromManifest: (manifest: unknown, baseUrl: string) => WheelSources;
}

// Resolved at build time (bundled into the worker); empty when bootstrap.js is missing.
const bootstrapModules = import.meta.glob<BootstrapModule>("../../../pyodide/bootstrap.js");

const STAGE_LABEL: Record<string, string> = {
  "pyodide-packages": "Loading numpy, scipy and the other Pyodide packages…",
  "pure-wheels": "Installing pure-Python dependencies…",
  pyradplan: "Installing the pyRadPlan wheel…",
  import: "Importing pyRadPlan…",
  ready: "pyRadPlan installed",
};

let dispatchFn: ((req: string, buffers: Uint8Array[], emit: (json: string) => void) => Promise<unknown>) | null =
  null;
let interrupt: Int32Array | null = null;
/** The loaded runtime (wasm memory size requests). */
let runtime: PyodideAPI | null = null;
const localFiles = new LocalFiles();

interface PyodideModule {
  HEAPU8?: Uint8Array;
  LDSO?: { loadedLibsByName: Record<string, unknown> };
  FS: { stat(path: string): { size: number } };
}

const librarySizes = new Map<string, number>();

/** Native libraries (side modules) loaded so far and the size of their WebAssembly. */
function nativeLibraries(module: PyodideModule): { count: number; bytes: number } | null {
  if (!module.LDSO) return null;
  const names = Object.keys(module.LDSO.loadedLibsByName);
  let bytes = 0;
  for (const name of names) {
    if (!librarySizes.has(name)) {
      let size = 0;
      try {
        size = module.FS.stat(name).size;
      } catch {
        // not a file path (the main module)
      }
      librarySizes.set(name, size);
    }
    bytes += librarySizes.get(name)!;
  }
  return { count: names.length, bytes };
}
let booting: Promise<void> | null = null;
/**
 * Whether the boot reported running out of memory. A library that fails to load only logs a
 * warning; the import that needs it fails later with an unrelated-looking error.
 */
let sawOutOfMemory = false;
const queue: LocalFileRequest[] = [];
let running = false;

function post(message: WorkerToMain, transfer: Transferable[] = []): void {
  scope.postMessage(message, transfer);
}

function boot(status: BootStatus): void {
  post({ type: "boot", status });
}

function progress(message: string, fraction: number | null): void {
  boot({ phase: "starting", message, fraction });
}

async function loadBootstrap(): Promise<BootstrapModule> {
  const loader = Object.values(bootstrapModules)[0];
  if (!loader) throw new Error("web/pyodide/bootstrap.js was not found at build time");
  return loader();
}

async function initialize(config: WorkerConfig): Promise<void> {
  progress("Loading Python runtime…", 0.02);
  if (config.simulateOutOfMemory) throw new RangeError("WebAssembly.Memory(): could not allocate memory (simulated)");
  const [bootstrap, manifest] = await Promise.all([
    loadBootstrap(),
    fetch(new URL("manifest.json", config.pyrpBaseUrl)).then((res) => {
      if (!res.ok) throw new Error(`pyRadPlan wheel manifest not found (${res.status} ${res.url})`);
      return res.json() as Promise<unknown>;
    }),
  ]);
  const mod = (await import(/* @vite-ignore */ new URL("pyodide.mjs", config.indexURL).href)) as {
    loadPyodide: (options: Record<string, unknown>) => Promise<PyodideAPI>;
  };
  const py = (runtime = await mod.loadPyodide({
    indexURL: config.indexURL,
    packageBaseUrl: config.packageBaseUrl,
    stdout: (text: string) => post({ type: "stdio", stream: "stdout", text }),
    stderr: (text: string) => {
      if (isOutOfMemory(text)) sawOutOfMemory = true;
      post({ type: "stdio", stream: "stderr", text });
    },
  }));
  if (config.interruptBuffer) {
    interrupt = new Int32Array(config.interruptBuffer);
    py.setInterruptBuffer(interrupt);
  }
  progress(`Python ${py.runPython("import sys; sys.version.split()[0]")} ready`, 0.2);

  const wheels = bootstrap.wheelsFromManifest(manifest, config.pyrpBaseUrl);
  const { version, timings } = await bootstrap.installPyRadPlan(py, {
    ...wheels,
    onProgress: (event) => {
      const label = STAGE_LABEL[event.stage] ?? event.stage;
      progress(event.detail ? `${label} (${event.detail})` : label, 0.2 + 0.7 * event.fraction);
    },
  });
  post({
    type: "stdio",
    stream: "stdout",
    text: `pyRadPlan ${version} installed: ${Object.entries(timings)
      .map(([k, v]) => `${k} ${v.toFixed(1)} s`)
      .join(", ")}`,
  });

  progress("Importing pyRadPlan.app…", 0.93);
  const glue = py.toPy({});
  py.runPython(glueSource, { globals: glue });
  dispatchFn = glue.get("web_dispatch");
  boot({ phase: "ready", message: `pyRadPlan ${version} ready`, fraction: 1 });
}

function errorResponse(id: number, err: unknown): WireResponse {
  const e = err instanceof Error ? err : new Error(String(err));
  return { id, ok: false, error: { type: e.name || "Error", message: e.message, traceback: e.stack } };
}

async function handle(request: LocalFileRequest): Promise<void> {
  try {
    if (booting) await booting;
    if (!dispatchFn) throw new Error("pyRadPlan is not loaded");
    if (request.method === "browser.mount") {
      const directory = localFiles.mount(runtime!, request.localFiles ?? []);
      post({ type: "response", response: { id: request.id, ok: true, result: directory } });
      return;
    }
    if (request.method === "browser.unmount") {
      localFiles.unmount(runtime!, (request.params as { directory: string }).directory);
      post({ type: "response", response: { id: request.id, ok: true, result: {} } });
      return;
    }
    if (interrupt) Atomics.store(interrupt, 0, 0);
    if (["data.voxelplan_memory", "data.import_voxelplan"].includes(request.method)) {
      const params = request.params as Record<string, unknown>;
      const memory = heapMemory((runtime as unknown as { _module: PyodideModule })._module);
      request = { ...request, params: { ...params, memory_context: {
        ...(params.memory_context as object ?? {}),
        heap_used_bytes: memory.heapUsedBytes,
        heap_limit_bytes: memory.heapLimitBytes,
        allocator_measured: memory.allocatorMeasured,
      } } };
    }
    const { buffers = [], ...rest } = request;
    const emit = (json: string) => post({ type: "event", event: JSON.parse(json) as BackendEvent });
    const proxy = (await dispatchFn(
      JSON.stringify(rest),
      buffers.map((b) => new Uint8Array(b)),
      emit,
    )) as unknown;
    // `to_js([json, *buffers])` yields a JS array (or a proxy of one in older Pyodide).
    const parts = (Array.isArray(proxy) ? proxy : Array.from(proxy as Iterable<unknown>)) as [string, ...Uint8Array[]];
    const [json, ...arrays] = parts;
    const response = JSON.parse(json) as WireResponse;
    const transfer: ArrayBuffer[] = arrays.map((a) =>
      a.byteOffset === 0 && a.byteLength === a.buffer.byteLength
        ? (a.buffer as ArrayBuffer)
        : (a.slice().buffer as ArrayBuffer),
    );
    if (response.ok) response.buffers = transfer;
    post({ type: "response", response }, transfer);
  } catch (err) {
    post({ type: "response", response: errorResponse(request.id, err) });
  }
}

async function pump(): Promise<void> {
  if (running) return;
  running = true;
  try {
    while (queue.length) await handle(queue.shift()!);
  } finally {
    running = false;
  }
}

scope.onmessage = (ev: MessageEvent<MainToWorker>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    booting = initialize(msg.config).catch((err: unknown) => {
      const e = err instanceof Error ? err : new Error(String(err));
      const detail = e.stack?.includes(e.message) ? e.stack : `${e.name}: ${e.message}
${e.stack ?? ""}`;
      post({ type: "stdio", stream: "stderr", text: detail });
      // The traceback of a failed package load is long; the splash shows a short explanation.
      if (sawOutOfMemory || isOutOfMemory(detail) || isLibraryLoadFailure(detail)) boot({ phase: "failed", message: OOM_FAILED_MESSAGE, fraction: null, reason: "memory" });
      else boot({ phase: "failed", message: e.message, fraction: null });
      throw e;
    });
    booting.catch(() => undefined);
  } else if (msg.type === "memory") {
    // Size of the wasm heap; it only grows, so this is the peak so far.
    const module = (runtime as unknown as { _module?: PyodideModule } | null)?._module;
    post({ type: "memory", ...heapMemory(module ?? null), libraries: module ? nativeLibraries(module) : null });
  } else if (msg.type === "request") {
    queue.push(msg.request);
    void pump();
  }
};
