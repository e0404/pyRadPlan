import type { PyodideAPI } from "pyodide";

/** Owns only the read-only mounts it creates. No file contents are read here. */
export class LocalFiles {
  private nextId = 0;
  private readonly mounted = new Set<string>();

  mount(py: PyodideAPI, files: File[]): string {
    if (!files.length || files.length > 10000) throw new Error("Choose between 1 and 10,000 files.");
    const names = new Set<string>();
    for (const file of files) {
      if (!file.name || /[/\\]/.test(file.name) || [".", ".."].includes(file.name) || names.has(file.name)) {
        throw new Error("The selection must have unique, flat file names.");
      }
      names.add(file.name);
    }
    const directory = `/voxelplan-local-${++this.nextId}`;
    py.FS.mkdir(directory);
    try {
      py.FS.mount(py.FS.filesystems.WORKERFS, { files }, directory);
      this.mounted.add(directory);
      return directory;
    } catch (error) {
      py.FS.rmdir(directory);
      throw error;
    }
  }

  unmount(py: PyodideAPI, directory: string): void {
    if (!this.mounted.has(directory)) throw new Error("Unknown local file mount.");
    py.FS.unmount(directory);
    py.FS.rmdir(directory);
    this.mounted.delete(directory);
  }
}
