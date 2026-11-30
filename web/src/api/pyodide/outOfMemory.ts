/**
 * Recognising out-of-memory failures of the Pyodide boot and the texts shown for them.
 * Loading numpy / scipy is the peak of the tab's memory use; a failure there is often transient
 * (memory of an earlier page load not yet released), so the backend retries once with a new worker.
 */

/** How the browsers and Python report an exhausted heap (Firefox, Chromium, Safari, Pyodide). */
const OUT_OF_MEMORY = [
  /\bout of memory\b/i,
  /could not allocate memory/i,
  /cannot allocate wasm memory/i,
  /maximum memory size exceeded/i,
  /array buffer allocation failed/i,
  /\bMemoryError\b/,
];

export function isOutOfMemory(text: string | null | undefined): boolean {
  return !!text && OUT_OF_MEMORY.some((re) => re.test(text));
}

/**
 * A native library of a Pyodide package failed to load. With the distribution's tested wheels
 * the cause is the browser refusing memory for the compiled code: Firefox reports it as "out of
 * memory" when Pyodide loads the library at install, but a library loaded on import (or a
 * half-loaded one) fails with these messages only.
 */
const LIBRARY_LOAD_FAILURE = [/could not load dynamic lib/i, /dynamic module does not define module export function/i];

export function isLibraryLoadFailure(text: string | null | undefined): boolean {
  return !!text && LIBRARY_LOAD_FAILURE.some((re) => re.test(text));
}

/** Boot attempts before giving up on an out-of-memory failure (one retry). */
export const MAX_BOOT_ATTEMPTS = 2;
/** Pause before the retry, so the browser can release the terminated worker's memory. */
export const RETRY_DELAY_MS = 1500;

export const OOM_RETRY_NOTICE =
  "Loading ran out of memory in this browser tab, retrying once. If this happens again, close other tabs (especially other pyRadPlan tabs) and reload the page.";
export const OOM_FAILED_MESSAGE = "pyRadPlan could not be loaded: the browser tab ran out of memory.";
export const OOM_FAILED_ADVICE =
  "Close other tabs (especially other pyRadPlan tabs) or restart the browser, then reload this page.";
