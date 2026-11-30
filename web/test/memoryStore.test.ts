import { describe, expect, it } from "vitest";
import { formatBytes, lowMemoryWarning, memoryStatus, outOfMemoryAdvice, probeLabel } from "../src/store/memoryStore";

const MB = 1 << 20;

describe("memory labels", () => {
  it("formats sizes", () => {
    expect(formatBytes(512 * MB)).toBe("512 MB");
    expect(formatBytes(2048 * MB)).toBe("2.0 GB");
  });

  it("describes the probe, including the failure case", () => {
    expect(probeLabel(null)).toBeNull();
    expect(probeLabel(4096 * MB)).toContain("at least 4.0 GB");
    expect(probeLabel(0)).toContain("less than 256 MB");
  });

  it("warns below 2 GB of allocatable memory (32-bit browsers)", () => {
    expect(lowMemoryWarning(null)).toBeNull();
    expect(lowMemoryWarning(4096 * MB)).toBeNull();
    expect(lowMemoryWarning(2048 * MB)).toBeNull();
    expect(lowMemoryWarning(512 * MB)).toContain("only about 512 MB");
    expect(lowMemoryWarning(0)).toContain("less than 256 MB");
    expect(outOfMemoryAdvice(512 * MB)).toContain("64-bit browser");
    expect(outOfMemoryAdvice(4096 * MB)).toContain("Close other tabs");
  });

  it("shows nothing until the heap or the tab was measured", () => {
    expect(memoryStatus({ probeBytes: 4096 * MB, wasmBytes: null, tabBytes: null, libraries: null })).toBeNull();
  });

  it("compares the Python heap with the probed limit and warns above 75 %", () => {
    const ok = memoryStatus({ probeBytes: 2048 * MB, wasmBytes: 512 * MB, tabBytes: 900 * MB, libraries: { count: 44, bytes: 18 * MB } });
    expect(ok).toEqual({ text: "Memory: Python 512 MB of ≥ 2.0 GB · libraries 44 (18 MB) · tab 900 MB", warn: false });
    expect(memoryStatus({ probeBytes: 2048 * MB, wasmBytes: 1700 * MB, tabBytes: null, libraries: null })?.warn).toBe(true);
  });

  it("falls back to the 4 GB WebAssembly limit without a probe", () => {
    expect(memoryStatus({ probeBytes: null, wasmBytes: 300 * MB, tabBytes: null, libraries: null })?.text).toBe("Memory: Python 300 MB of up to 4.0 GB");
  });
});
