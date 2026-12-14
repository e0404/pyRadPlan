import { describe, expect, it, vi } from "vitest";
import { heapMemory } from "../src/api/pyodide/heapMemory";

describe("live Pyodide allocator memory", () => {
  it("counts reusable free space instead of treating the grown heap as entirely used", () => {
    const HEAPU32 = new Uint32Array(32);
    const free = vi.fn();
    const snapshot = heapMemory({
      HEAPU8: new Uint8Array(4096), HEAPU32,
      _malloc: () => 16, _free: free,
      _mallinfo: (p) => { HEAPU32[(p >>> 2) + 8] = 1024; },
      _sbrk: () => 3072, _emscripten_get_heap_max: () => -65536,
    });
    expect(snapshot).toEqual({ wasmBytes: 4096, heapUsedBytes: 2048,
      heapLimitBytes: 2 ** 32 - 65536, allocatorMeasured: true });
    expect(free).toHaveBeenCalledWith(16);
  });

  it("falls back to the heap size when allocator counters are missing or invalid", () => {
    expect(heapMemory({ HEAPU8: new Uint8Array(4096) }).heapUsedBytes).toBe(4096);
    expect(heapMemory(null).heapUsedBytes).toBeNull();
    const result = heapMemory({ HEAPU8: new Uint8Array(4096), HEAPU32: new Uint32Array(32),
      _malloc: () => 16, _free: vi.fn(), _mallinfo: () => { throw new Error("unsupported"); }, _sbrk: () => 3072 });
    expect(result.allocatorMeasured).toBe(false);
    expect(result.heapUsedBytes).toBe(4096);
  });
});
