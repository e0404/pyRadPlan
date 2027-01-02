import { devDependencies } from "../../../package.json";
import { BaseBackend, BackendError, type BootStatus } from "../backend";
import type { WireResponse } from "../protocol";
import type { MainToWorker, WorkerConfig, WorkerMemory, WorkerToMain, LocalFileRequest } from "./messages";
import {
  MAX_BOOT_ATTEMPTS,
  OOM_FAILED_MESSAGE,
  OOM_RETRY_NOTICE,
  RETRY_DELAY_MS,
  isOutOfMemory,
} from "./outOfMemory";

export interface PyodideBackendOptions {
  /** Pyodide runtime base URL; defaults to the self-hosted copy at `/pyodide-runtime/`. */
  indexURL?: string;
  /** Package wheel base URL; defaults to the jsDelivr CDN of the same Pyodide version. */
  packageBaseUrl?: string;
  /** pyRadPlan wheel + manifest directory; defaults to `/pyrp/`. */
  pyrpBaseUrl?: string;
  /** Number of boot attempts that fail with a simulated out-of-memory error (development and e2e only). */
  simulateOutOfMemory?: number;
  /**
   * Retry an out-of-memory boot failure once (default). Pointless in a tab that can allocate
   * little memory: the retry runs in the same process before the first worker's code is freed.
   */
  retryOutOfMemory?: boolean;
}

/** Pyodide version of the npm package (`web/package.json`); the CDN path for package wheels depends on it. */
export const PYODIDE_VERSION: string = devDependencies.pyodide;
export const PYODIDE_CDN = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

function absolute(url: string): string {
  return new URL(url, globalThis.location?.href ?? "http://localhost/").href;
}

/** Backend running `pyRadPlan.app` in Pyodide inside a module web worker. */
export class PyodideBackend extends BaseBackend {
  readonly kind = "pyodide" as const;

  private worker!: Worker;
  private readonly config: WorkerConfig;
  private readonly simulateOutOfMemory: number;
  private readonly maxAttempts: number;
  /** Boot attempts so far; an out-of-memory failure is retried with a new worker. */
  private attempt = 0;
  private readonly pending = new Map<number, (response: WireResponse) => void>();
  /** Why the worker is gone (it crashed or was disposed): every request fails with it. */
  private lost: string | null = null;
  private readonly memoryWaiters: ((memory: WorkerMemory | null) => void)[] = [];
  private readonly interrupt: Int32Array | null;
  private readonly booted: Promise<void>;
  private resolveReady!: () => void;
  private rejectReady!: (err: Error) => void;
  /** The boot finished: an out-of-memory crash from now on loses the session and is not retried. */
  private isReady = false;
  private inFlight = 0;
  private nextFileRequest = -1;

  async mountFiles(files: File[]): Promise<string> {
    const response = await this.transmit({ id: this.nextFileRequest--, method: "browser.mount", params: {}, localFiles: files }, []);
    if (!response.ok) throw new BackendError("browser.mount", response.error);
    return response.result as string;
  }

  async unmountFiles(directory: string): Promise<void> {
    const response = await this.transmit({ id: this.nextFileRequest--, method: "browser.unmount", params: { directory } }, []);
    if (!response.ok) throw new BackendError("browser.unmount", response.error);
  }
  /** Last stderr output of the worker: the technical details of a failed boot. */
  private lastStderr = "";

  constructor(options: PyodideBackendOptions = {}) {
    super();
    const base = import.meta.env.BASE_URL;
    this.config = {
      indexURL: absolute(options.indexURL ?? `${base}pyodide-runtime/`),
      packageBaseUrl: absolute(options.packageBaseUrl ?? PYODIDE_CDN),
      pyrpBaseUrl: absolute(options.pyrpBaseUrl ?? `${base}pyrp/`),
    };
    this.simulateOutOfMemory = options.simulateOutOfMemory ?? 0;
    this.maxAttempts = options.retryOutOfMemory === false ? 1 : MAX_BOOT_ATTEMPTS;
    if (globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined") {
      this.config.interruptBuffer = new SharedArrayBuffer(4);
      this.interrupt = new Int32Array(this.config.interruptBuffer);
    } else {
      this.interrupt = null;
    }
    this.booted = new Promise<void>((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });
    this.booted.catch(() => undefined);
    this.startWorker();
  }

  private startWorker(): void {
    this.attempt++;
    const worker = new Worker(new URL("./pyodide.worker.ts", import.meta.url), {
      type: "module",
      name: "pyradplan-pyodide",
    });
    this.worker = worker;
    worker.onmessage = (ev: MessageEvent<WorkerToMain>) => {
      if (worker === this.worker) this.receive(ev.data);
    };
    worker.onerror = (ev) => {
      if (worker !== this.worker) return;
      const message = ev.message || "Worker failed to start";
      if (!this.isReady && isOutOfMemory(message)) {
        this.logStderr(message);
        const status: BootStatus = { phase: "failed", message: OOM_FAILED_MESSAGE, fraction: null, reason: "memory" };
        if (!this.bootFailed(status)) this.failAll(`The Pyodide worker stopped: ${message}`);
        return;
      }
      this.setBoot({ phase: "failed", message, fraction: null });
      this.rejectReady(new Error(message));
      this.failAll(`The Pyodide worker stopped: ${message}`);
    };
    worker.onmessageerror = () => {
      if (worker === this.worker) this.failAll("The Pyodide worker sent a message that could not be read");
    };
    this.post({ type: "init", config: { ...this.config, simulateOutOfMemory: this.attempt <= this.simulateOutOfMemory } });
  }

  private receive(msg: WorkerToMain): void {
    switch (msg.type) {
      case "boot":
        if (msg.status.phase === "failed") {
          this.bootFailed(msg.status);
        } else {
          // Keep the retry warning visible during the whole second attempt.
          this.setBoot(this.attempt > 1 && msg.status.phase === "starting" ? { ...msg.status, notice: OOM_RETRY_NOTICE } : msg.status);
          if (msg.status.phase === "ready") {
            this.isReady = true;
            this.resolveReady();
          }
        }
        break;
      case "response": {
        const resolve = this.pending.get(msg.response.id);
        this.pending.delete(msg.response.id);
        this.inFlight = Math.max(0, this.inFlight - 1);
        resolve?.(msg.response);
        break;
      }
      case "event":
        this.emit(msg.event);
        break;
      case "memory":
        for (const resolve of this.memoryWaiters.splice(0)) resolve({ wasmBytes: msg.wasmBytes, libraries: msg.libraries, heapUsedBytes: msg.heapUsedBytes, heapLimitBytes: msg.heapLimitBytes, allocatorMeasured: msg.allocatorMeasured });
        break;
      case "stdio":
        if (msg.stream === "stderr") this.logStderr(msg.text);
        else this.emit({ event: "log", session: "", level: "info", message: msg.text });
        break;
    }
  }

  private logStderr(message: string): void {
    this.lastStderr = message;
    this.emit({ event: "log", session: "", level: "warning", message });
  }

  /**
   * A failed boot: retry an out-of-memory failure once with a new worker (returns true), else
   * give up.
   */
  private bootFailed(status: BootStatus): boolean {
    if (status.reason === "memory" && !this.isReady && this.attempt < this.maxAttempts && this.lost === null) {
      this.worker.terminate();
      // The terminated worker never answers what was sent to it.
      for (const [id, resolve] of this.pending) resolve(this.failure(id, "The Pyodide worker was restarted"));
      this.pending.clear();
      this.inFlight = 0;
      for (const resolve of this.memoryWaiters.splice(0)) resolve(null);
      this.emit({ event: "log", session: "", level: "warning", message: `Boot attempt ${this.attempt} ran out of memory; retrying with a new worker` });
      this.setBoot({ phase: "starting", message: "Retrying…", fraction: 0, notice: OOM_RETRY_NOTICE });
      setTimeout(() => {
        if (this.lost === null) this.startWorker();
      }, RETRY_DELAY_MS);
      return true;
    }
    this.setBoot(status);
    const err = new Error(status.message);
    // The technical error for the dialog's details; the message stays short.
    if (status.reason === "memory") err.stack = this.lastStderr || err.stack;
    this.rejectReady(err);
    return false;
  }

  get canCancel(): boolean {
    return this.interrupt !== null;
  }

  ready(): Promise<void> {
    return this.booted;
  }

  cancel(): boolean {
    if (!this.interrupt || this.inFlight === 0) return false;
    // 2 = SIGINT: raises KeyboardInterrupt at the next bytecode check in Python.
    Atomics.store(this.interrupt, 0, 2);
    return true;
  }

  protected transmit(request: LocalFileRequest, _transfer: ArrayBuffer[]): Promise<WireResponse> {
    return new Promise((resolve) => {
      if (this.lost !== null) {
        resolve(this.failure(request.id, this.lost));
        return;
      }
      this.pending.set(request.id, resolve);
      this.inFlight++;
      // Request buffers (uploads) are copied, not transferred: callers may send the same file
      // twice (e.g. base_data.add dry run, then the real add).
      this.post({ type: "request", request });
    });
  }

  /** Size of the worker's wasm memory in bytes (the peak so far; answered between requests). */
  async wasmMemory(): Promise<number | null> {
    return (await this.memoryInfo())?.wasmBytes ?? null;
  }

  /** Wasm heap size and loaded native libraries (answered between requests). */
  memoryInfo(): Promise<WorkerMemory | null> {
    return new Promise((resolve) => {
      if (this.lost !== null) {
        resolve(null);
        return;
      }
      this.memoryWaiters.push(resolve);
      this.post({ type: "memory" });
    });
  }

  private post(message: MainToWorker, transfer: Transferable[] = []): void {
    this.worker.postMessage(message, transfer);
  }

  private failure(id: number, message: string): WireResponse {
    return { id, ok: false, error: { type: "RuntimeError", message } };
  }

  /** Fail every pending request and every later one: a dead worker never answers. */
  private failAll(message: string): void {
    this.lost ??= message;
    for (const [id, resolve] of this.pending) resolve(this.failure(id, message));
    this.pending.clear();
    this.inFlight = 0;
    for (const resolve of this.memoryWaiters.splice(0)) resolve(null);
  }

  dispose(): void {
    super.dispose();
    this.worker.terminate();
    this.failAll("Backend disposed");
  }
}
