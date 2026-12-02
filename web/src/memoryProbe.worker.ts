/**
 * Short-lived worker that finds how much WebAssembly memory this browser still hands out.
 * It runs in its own worker so that terminating it frees the probe allocation at once
 * (the main thread's garbage collector would hold it while Pyodide starts).
 */
const MB = 1 << 20;
const PAGE = 65536;
const STEPS_MB = [4096, 3072, 2048, 1536, 1024, 768, 512, 256];

let found = 0;
for (const mb of STEPS_MB) {
  try {
    const memory = new WebAssembly.Memory({ initial: (mb * MB) / PAGE });
    found = memory.buffer.byteLength;
    break;
  } catch {
    // too large: try the next smaller size
  }
}
(self as unknown as { postMessage(message: number): void }).postMessage(found);
