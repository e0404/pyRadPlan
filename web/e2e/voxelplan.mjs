// Real browser / WORKERFS regression. Build wheels first; set PYTHON to the native test Python.
// Run from web/: node e2e/voxelplan.mjs (Edge, headless).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, unlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";
import { acknowledgeNotice } from "./notice.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(root, "..");
const output = join(root, "e2e/screenshots/voxelplan");
const folder = join(output, "input");
mkdirSync(folder, { recursive: true });
const fixture = spawnSync(process.env.PYTHON || "python", ["-c", `
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'test'))
import numpy as np
import h5py
from voxelplan_synthetic import write_dataset, write_dij_only_plan
p = write_dataset(Path(sys.argv[2]))
write_dij_only_plan(p, np.array([-10., -33., -1.]))
with (p / 'synth999.ctx').open('wb') as f:
    f.truncate(128 * 2**20)
(p / 'unrelated.bin').write_bytes(b'ignored')
oversize = p.parent / 'oversize'
oversize.mkdir(exist_ok=True)
with h5py.File(oversize / 'synth000_ct.h5', 'w') as f:
    f.create_dataset('cube', shape=(1024, 1024, 1024), dtype='int16', chunks=True)
`, repo, folder], { cwd: repo, encoding: "utf8" });
assert.equal(fixture.status, 0, fixture.stderr);
console.log("Synthetic folder ready");
const server = await createServer({ root, server: { port: 5199, strictPort: false }, logLevel: "warn" });
await server.listen();
const base = server.resolvedUrls.local[0];
console.log(`Serving ${base}`);
const browser = await chromium.launch({ channel: "msedge", headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
console.log("Browser launched");
await acknowledgeNotice(context, base);
const page = await context.newPage();
page.on("pageerror", (e) => console.error(e));
page.on("console", (msg) => { if (msg.type() === "error") console.error(msg.text()); });
const tid = (id) => page.getByTestId(id);
try {
  await page.goto(`${base}?backend=pyodide`);
  await page.waitForFunction(() => window.__pyrpApp?.useApp.getState().session, null, { timeout: 240000 });
  console.log("Pyodide ready");
  const liveBudget = await page.evaluate(async () => {
    const { backend, session } = window.__pyrpApp.useApp.getState();
    const info = await backend.memoryInfo();
    if (!info.allocatorMeasured) throw new Error("Allocator measurement unavailable");
    if (info.heapUsedBytes > info.wasmBytes) throw new Error("Invalid allocator measurement");
    return backend.request("data.voxelplan_memory", { memory_context: {
      probe_bytes: 2 ** 32, device_bytes: 8 * 2 ** 30,
      heap_used_bytes: 2 ** 32, // The worker must replace client-supplied runtime counters.
    } }, session);
  });
  assert.equal(liveBudget.basis, "allocator");
  assert.ok(liveBudget.budget_bytes > 2 * 2 ** 30, JSON.stringify(liveBudget));
  console.log(`Live import budget: ${Math.round(liveBudget.budget_bytes / 2 ** 20)} MiB`);
  // Observe mount cleanup and forbid eager File.arrayBuffer reads in the frontend.
  await page.evaluate(() => {
    File.prototype.arrayBuffer = () => { throw new Error("Eager file read forbidden by test"); };
    const backend = window.__pyrpApp.useApp.getState().backend;
    const unmount = backend.unmountFiles.bind(backend);
    window.__voxelUnmounts = 0;
    backend.unmountFiles = async (directory) => { await unmount(directory); window.__voxelUnmounts++; };
  });
  let firstFolder = true;
  async function choose() {
    const chooser = page.waitForEvent("filechooser");
    await tid("btn-load-folder").click();
    if (firstFolder) {
      await tid("local-folder-notice").waitFor();
      assert.match(await tid("local-folder-notice").innerText(), /nothing is sent to a server/);
      assert.doesNotMatch(await tid("local-folder-notice").innerText(), /DICOM|Voxelplan|KonRad/);
      await tid("local-folder-choose").click();
      firstFolder = false;
    }
    await (await chooser).setFiles(folder);
    await tid("voxelplan-files-dialog").waitFor();
    assert.equal(await tid("voxelplan-file-synth999.ctx").isChecked(), false);
    assert.equal(await tid("voxelplan-file-unrelated.bin").count(), 0);
    const matrices = page.locator('[data-testid^="voxelplan-file-"][data-testid$=".dij"]');
    assert.ok(await matrices.count() > 0);
    for (const checkbox of await matrices.all()) assert.equal(await checkbox.isChecked(), false);
    return matrices;
  }
  await choose();
  await tid("voxelplan-files-ok").click();
  await tid("voxelplan-import-dialog").waitFor();
  assert.match(await tid("voxelplan-memory-budget").innerText(), /current runtime use/);
  await tid("voxelplan-import-dialog").getByRole("button", { name: "Cancel", exact: true }).click();
  await page.waitForFunction(() => window.__voxelUnmounts === 1);
  console.log("Default exclusions and cancellation cleanup passed");

  for (const loadMatrix of [false, true]) {
    const matrices = await choose();
    // Explicitly expose small fixture matrices; full matrix loading stays off until requested.
    for (const checkbox of await matrices.all()) await checkbox.check();
    await tid("voxelplan-files-ok").click();
    await tid("voxelplan-import-dialog").waitFor();
    await page.locator("#voxelplan-plan").selectOption(loadMatrix ? "111" : "105");
    await page.locator("#voxelplan-structures").selectOption({ label: "synth000.vdx" });
    assert.equal(await tid("voxelplan-dij").isChecked(), false);
    if (loadMatrix) await tid("voxelplan-dij").check();
    if (!loadMatrix) await tid("voxelplan-import-dialog").getByLabel("Import dc dose", { exact: true }).check();
    await page.screenshot({ path: join(output, `selection-${loadMatrix}.png`) });
    await tid("voxelplan-import-ok").click();
    await page.waitForFunction((n) => window.__voxelUnmounts === n, loadMatrix ? 3 : 2, { timeout: 90000 });
    const state = await page.evaluate(() => window.__pyrpApp.useApp.getState().state);
    assert.ok(state.has.ct && state.has.cst && state.has.stf && state.has.pln, JSON.stringify(state.has));
    assert.equal(state.has.dij, loadMatrix);
    if (!loadMatrix) assert.ok(state.results.names.some((name) => /KonRad.*dose/i.test(name)), JSON.stringify(state.results));
    await page.screenshot({ path: join(output, `import-${loadMatrix}.png`) });
    console.log(`CT, contours and plan imported; full matrix=${loadMatrix}`);
    if (loadMatrix) await page.getByRole("button", { name: "OK", exact: true }).click();
  }
  const chooser = page.waitForEvent("filechooser");
  await tid("btn-load-folder").click();
  await (await chooser).setFiles(join(output, "oversize"));
  await tid("voxelplan-files-ok").click();
  await tid("voxelplan-import-ok").click();
  await page.waitForFunction(() => window.__voxelUnmounts === 4);
  const error = await page.evaluate(() => window.__pyrpApp.useApp.getState().error);
  assert.match(error.message, /working memory/);
  assert.ok(await page.evaluate(() => window.__pyrpApp.useApp.getState().state.has.dij));
  console.log("Oversized decoded HDF5 refused; mount released and existing session preserved");
} catch (error) {
  await page.screenshot({ path: join(output, "failure.png") });
  console.error(await page.locator("body").innerText());
  throw error;
} finally {
  await browser.close();
  await server.close();
  unlinkSync(join(folder, "synth999.ctx"));
}
