/** Memory figures from the pinned Pyodide/Emscripten wasm32 allocator. */
interface AllocatorModule {
  HEAPU8?: Uint8Array;
  HEAPU32?: Uint32Array;
  _malloc?: (size: number) => number;
  _free?: (pointer: number) => void;
  _mallinfo?: (result: number) => void;
  _sbrk?: (increment: number) => number;
  _emscripten_get_heap_max?: () => number;
}

export function heapMemory(module: AllocatorModule | null) {
  const wasmBytes = module?.HEAPU8?.byteLength ?? null;
  let heapUsedBytes = wasmBytes;
  let heapLimitBytes = 2 ** 32 - 65536; // wasm32 ceiling of the pinned runtime.
  let allocatorMeasured = false;
  if (module?._emscripten_get_heap_max) heapLimitBytes = module._emscripten_get_heap_max() >>> 0;
  if (module?.HEAPU32 && module._malloc && module._free && module._mallinfo && module._sbrk) {
    // mallinfo is ten uint32 fields; Emscripten returns this C struct through its first arg.
    const pointer = module._malloc(40) >>> 0;
    if (pointer) {
      try {
        module._mallinfo(pointer);
        const freeBytes = module.HEAPU32[(pointer >>> 2) + 8]!; // fordblks
        const allocatedEnd = module._sbrk(0) >>> 0;
        const used = allocatedEnd - freeBytes;
        if (used >= 0 && wasmBytes !== null && used <= module.HEAPU8!.byteLength) {
          heapUsedBytes = used;
          allocatorMeasured = true;
        }
      } catch {
        // Optional allocator API: conservatively use the full heap if it changes.
        heapUsedBytes = module.HEAPU8?.byteLength ?? wasmBytes;
      } finally {
        module._free(pointer);
      }
    }
  }
  return { wasmBytes: module?.HEAPU8?.byteLength ?? wasmBytes, heapUsedBytes, heapLimitBytes, allocatorMeasured };
}
