import { describe, expect, it, vi } from "vitest";
import type { PyodideAPI } from "pyodide";
import { LocalFiles } from "../src/api/pyodide/localFiles";
import { defaultVoxelplanFiles, planImportOptions } from "../src/components/io/VoxelplanImportDialog";
import type { VoxelplanFiles } from "../src/api/protocol/io";

describe("local Voxelplan files", () => {
  it("mounts File references without reading contents and releases the mount", () => {
    const FS = { mkdir: vi.fn(), mount: vi.fn(), unmount: vi.fn(), rmdir: vi.fn(), filesystems: { WORKERFS: {} } };
    const py = { FS } as unknown as PyodideAPI;
    const files = [new File(["header"], "patient000.hed")];
    const read = vi.spyOn(files[0]!, "arrayBuffer");
    const mounts = new LocalFiles();
    const directory = mounts.mount(py, files);
    expect(FS.mount).toHaveBeenCalledWith(FS.filesystems.WORKERFS, { files }, directory);
    expect(read).not.toHaveBeenCalled();
    mounts.unmount(py, directory);
    expect(FS.unmount).toHaveBeenCalledWith(directory);
    expect(FS.rmdir).toHaveBeenCalledWith(directory);
    expect(() => mounts.unmount(py, "/")).toThrow("Unknown");
  });

  it("rejects colliding basenames instead of silently replacing files", () => {
    const mounts = new LocalFiles();
    expect(() => mounts.mount({} as PyodideAPI, [new File([], "same.hed"), new File([], "same.hed")])).toThrow("unique");
  });

  it("cleans up failed mounts", () => {
    const FS = { mkdir: vi.fn(), mount: vi.fn(() => { throw new Error("failed"); }), rmdir: vi.fn(), filesystems: { WORKERFS: {} } };
    expect(() => new LocalFiles().mount({ FS } as unknown as PyodideAPI, [new File([], "a.hed")])).toThrow("failed");
    expect(FS.rmdir).toHaveBeenCalledWith("/voxelplan-local-1");
  });

  it("honors the shared defaults and limits selection to one patient", () => {
    const files = [
      { index: 0, patient: "a", default: true, blocked: false },
      { index: 1, patient: "a", default: false, blocked: false },
      { index: 2, patient: "b", default: true, blocked: false },
      { index: 3, patient: "a", default: true, blocked: true },
    ];
    expect([...defaultVoxelplanFiles({ files } as VoxelplanFiles, "a")]).toEqual([0]);
  });

  it("imports plans with steering but no .pln, as Qt does", () => {
    const dijOnly = { plan: "111", complete: false, has_steering: true, has_dij: true, doses: [] };
    expect(planImportOptions(dijOnly, true, true)).toEqual({ canPlan: true, canDij: true, load_plan: true, load_dij: true });
    expect(planImportOptions(dijOnly, false, true)).toMatchObject({ canDij: false, load_plan: false, load_dij: false });
    const doseOnly = { plan: "112", complete: false, has_steering: false, has_dij: false, doses: ["dc"] };
    expect(planImportOptions(doseOnly, true, true)).toMatchObject({ canPlan: false, load_plan: false, load_dij: false });
    expect(planImportOptions(undefined, true, false).load_plan).toBe(false);
  });
});
