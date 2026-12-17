// Real browser / WORKERFS regression. Build wheels first; set PYTHON to the native test Python.
// Run from web/: node e2e/voxelplan.mjs (Edge, headless).
// Covers Load Folder routing (nested data, nothing, DICOM and Voxelplan), the file and import
// dialogs (shared files, dose table), imports as a new patient and onto the current CT, a CT of
// another grid (doses only, grid_mismatch as a warning), and the release of every mount.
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
from voxelplan_synthetic import write_dataset, write_dij_only_plan, write_dose_pair
p = write_dataset(Path(sys.argv[2]))
write_dij_only_plan(p, np.array([-10., -33., -1.]))
write_dose_pair(p, 'mine')  # a dose named by hand: no patient, shared by all
with (p / 'synth999.ctx').open('wb') as f:
    f.truncate(128 * 2**20)
(p / 'unrelated.bin').write_bytes(b'ignored')
root = p.parent
oversize = root / 'oversize'
oversize.mkdir(exist_ok=True)
with h5py.File(oversize / 'synth000_ct.h5', 'w') as f:
    f.create_dataset('cube', shape=(1024, 1024, 1024), dtype='int16', chunks=True)
# Folders for the routing of Load Folder: data only in a subfolder, nothing recognized, DICOM and Voxelplan.
(root / 'nested-only' / 'patient1').mkdir(parents=True, exist_ok=True)
(root / 'nested-only' / 'patient1' / 'synth000.hed').write_text('modality ct\\n')
(root / 'nothing').mkdir(exist_ok=True)
(root / 'nothing' / 'notes.txt').write_text('nothing to import')
(root / 'both').mkdir(exist_ok=True)
(root / 'both' / 'synth000.hed').write_text('modality ct\\n')
(root / 'both' / 'IM0001.dcm').write_bytes(bytes(128) + b'DICM' + bytes(32))
# The patient on a CT grid of another spacing: only its doses fit onto the loaded CT.
other = root / 'other-grid'
other.mkdir(exist_ok=True)
write_dataset(other)
for name, replacements in (
    ('synth000.hed', [('pixel_size 2.000000', 'pixel_size 2.500000')]),
    ('synth000.hed.xml', [('<Pixelsize_X>2.0', '<Pixelsize_X>2.5'), ('<Pixelsize_Y>2.0', '<Pixelsize_Y>2.5')]),
):
    text = (other / name).read_text()
    for old, new in replacements:
        text = text.replace(old, new)
    (other / name).write_text(text)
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
    window.__fileArrayBuffer = File.prototype.arrayBuffer;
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
    // A hand-named dose and its header have no patient: offered below the patient's files, checked (small).
    for (const shared of ["mine.dos", "mine.hed"]) {
      assert.equal(await tid("voxelplan-shared-files").getByTestId(`voxelplan-file-${shared}`).isChecked(), true);
    }
    assert.equal(await tid("voxelplan-shared-files").getByTestId("voxelplan-file-synth000.hed").count(), 0);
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

  // Load Folder routing: the Voxelplan files are classified by name before DICOM is looked for.
  async function pickFolder(directory) {
    const chooser = page.waitForEvent("filechooser");
    await tid("btn-load-folder").click();
    await (await chooser).setFiles(directory);
  }
  await pickFolder(join(output, "nested-only"));
  await tid("folder-none-warning").waitFor();
  let text = await tid("folder-none-warning").innerText();
  assert.match(text, /subfolder "patient1"/);
  assert.match(text, /choose that folder instead/);
  assert.doesNotMatch(text, /No DICOM data was found/);
  await tid("folder-none-warning").getByTestId("msg-ok").click();
  await pickFolder(join(output, "nothing"));
  await tid("folder-none-warning").waitFor();
  text = await tid("folder-none-warning").innerText();
  assert.match(text, /not from subfolders/);
  assert.doesNotMatch(text, /No DICOM data was found/);
  await tid("folder-none-warning").getByTestId("msg-ok").click();
  await pickFolder(join(output, "both"));
  await tid("folder-kind-question").waitFor();
  assert.deepEqual(await tid("folder-kind-question").getByRole("button").allInnerTexts(), ["Voxelplan / KonRad", "DICOM", "Cancel"]);
  await tid("folder-kind-question").getByTestId("msg-cancel").click();
  await pickFolder(join(output, "both"));
  await tid("folder-kind-question").getByTestId("msg-voxelplan").click();
  await tid("voxelplan-files-dialog").waitFor();
  await tid("voxelplan-files-dialog").getByRole("button", { name: "Cancel", exact: true }).click();
  await pickFolder(join(output, "both"));
  // The DICOM answer reads the DICOM file in full, which the test forbids elsewhere.
  await page.evaluate(() => { File.prototype.arrayBuffer = window.__fileArrayBuffer; });
  await tid("folder-kind-question").getByTestId("msg-dicom").click();
  await tid("dicom-none-warning").waitFor();  // The DICOM path keeps its own warning for a stub without data.
  await tid("dicom-none-warning").getByTestId("msg-ok").click();
  await page.evaluate(() => { File.prototype.arrayBuffer = () => { throw new Error("Eager file read forbidden by test"); }; });
  assert.equal(await page.evaluate(() => window.__voxelUnmounts), 1, "routing mounts nothing");
  console.log("Load Folder routing passed (nested, nothing, both)");

  for (const loadMatrix of [false, true]) {
    const matrices = await choose();
    // Explicitly expose small fixture matrices; full matrix loading stays off until requested.
    for (const checkbox of await matrices.all()) await checkbox.check();
    await tid("voxelplan-files-ok").click();
    await tid("voxelplan-import-dialog").waitFor();
    // Without a CT in the workspace there is no "Current CT"; with the one of the first import there is.
    const seriesOptions = await page.locator("#voxelplan-series option").allInnerTexts();
    if (loadMatrix) assert.deepEqual(seriesOptions, ["Current CT (keep patient)", "000 (16 × 12 × 6)"]);
    else assert.deepEqual(seriesOptions, ["000 (16 × 12 × 6)"]);
    // The dose table lists every dose of the patient, unchecked; choosing a plan neither checks nor wipes it.
    const doses = tid("voxelplan-doses").locator('input[type="checkbox"]');
    assert.deepEqual(await doses.evaluateAll((boxes) => boxes.map((box) => box.dataset.testid.slice("voxelplan-dose-".length))), ["mine.dos", "synth105_bc_dc.h5", "synth105_dc.h5"]);
    for (const box of await doses.all()) assert.equal(await box.isChecked(), false);
    await page.locator("#voxelplan-plan").selectOption(loadMatrix ? "111" : "105");
    await page.locator("#voxelplan-structures").selectOption({ label: "synth000.vdx" });
    assert.equal(await doses.count(), 3);
    assert.equal(await tid("voxelplan-dij").isChecked(), false);
    if (loadMatrix) await tid("voxelplan-dij").check();
    if (!loadMatrix) {
      assert.equal(await tid("voxelplan-dose-primary").isEnabled(), true);
      await tid("voxelplan-dose-primary").click();
      assert.equal(await tid("voxelplan-dose-synth105_dc.h5").isChecked(), true);
      assert.equal(await tid("voxelplan-dose-synth105_bc_dc.h5").isChecked(), false);
      await tid("voxelplan-dose-mine.dos").check();
    }
    await page.screenshot({ path: join(output, `selection-${loadMatrix}.png`) });
    await tid("voxelplan-import-ok").click();
    await page.waitForFunction((n) => window.__voxelUnmounts === n, loadMatrix ? 3 : 2, { timeout: 90000 });
    const state = await page.evaluate(() => window.__pyrpApp.useApp.getState().state);
    assert.ok(state.has.ct && state.has.cst && state.has.stf && state.has.pln, JSON.stringify(state.has));
    assert.equal(state.has.dij, loadMatrix);
    // Doses are results named by their files.
    if (!loadMatrix) for (const name of ["synth105_dc", "mine"]) assert.ok(state.results.names.includes(name), JSON.stringify(state.results));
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
  await tid("error-dialog").getByRole("button", { name: "OK", exact: true }).click();
  console.log("Oversized decoded HDF5 refused; mount released and existing session preserved");

  async function dismissWarnings() {
    const box = tid("run-warnings");
    try {
      await box.waitFor({ timeout: 3000 });
      await box.getByTestId("msg-ok").click();
    } catch { /* No warnings after this import. */ }
  }
  const results = (state) => state.results.names.filter((name) => /^(synth105|mine)/.test(name));

  // Current CT: the loaded CT is the grid of series 000, so structures, plan and doses go onto it.
  {
    const before = await page.evaluate(() => window.__pyrpApp.useApp.getState().state);
    assert.ok(before.has.dij, "the matrix of the earlier import is loaded");
    const matrices = await choose();
    for (const checkbox of await matrices.all()) await checkbox.check();
    await tid("voxelplan-files-ok").click();
    await tid("voxelplan-import-dialog").waitFor();
    assert.deepEqual(await page.locator("#voxelplan-series option").allInnerTexts(), ["Current CT (keep patient)", "000 (16 × 12 × 6)"]);
    await page.locator("#voxelplan-series").selectOption({ label: "Current CT (keep patient)" });
    assert.equal(await tid("voxelplan-current-ct-hint").count(), 0);
    assert.equal(await page.locator("#voxelplan-structures option").first().innerText(), "Keep current structures");
    assert.equal(await page.locator("#voxelplan-plan").isEnabled(), true);
    await page.locator("#voxelplan-plan").selectOption("105");
    await tid("voxelplan-dose-primary").click();
    await tid("voxelplan-dose-mine.dos").check();
    await page.screenshot({ path: join(output, "current-ct-keep.png") });
    await tid("voxelplan-import-ok").click();
    await page.waitForFunction(() => window.__voxelUnmounts === 5, null, { timeout: 90000 });
    await dismissWarnings();
    const state = await page.evaluate(() => window.__pyrpApp.useApp.getState().state);
    assert.ok(state.has.ct && state.has.cst && state.has.pln && state.has.stf, JSON.stringify(state.has));
    assert.deepEqual(state.structures.map((x) => x.name), before.structures.map((x) => x.name), "structures stay");
    assert.equal(state.has.dij, false, "the matrix of the previous plan is removed");
    // The weights are a result named after the plan; each dose is a result named by its file.
    for (const name of ["synth105", "synth105_dc", "mine"]) assert.ok(state.results.names.includes(name), JSON.stringify(state.results));
    console.log(`Current CT (keep patient): plan and doses added as results ${JSON.stringify(results(state))}`);
  }

  // A CT of another grid: only doses can be imported, structures and plan are not offered.
  {
    await pickFolder(join(output, "other-grid"));
    await tid("voxelplan-files-dialog").waitFor();
    await tid("voxelplan-files-ok").click();
    await tid("voxelplan-import-dialog").waitFor();
    assert.deepEqual(await page.locator("#voxelplan-series option").allInnerTexts(), ["Current CT (import doses only)", "000 (16 × 12 × 6)"]);
    await page.locator("#voxelplan-series").selectOption({ label: "Current CT (import doses only)" });
    assert.match(await tid("voxelplan-current-ct-hint").innerText(), /grid of the loaded CT differs/);
    for (const id of ["#voxelplan-plan", "#voxelplan-structures", "#voxelplan-constraints"]) assert.equal(await page.locator(id).isDisabled(), true, id);
    assert.equal(await tid("voxelplan-load-plan").isDisabled(), true);
    await tid("voxelplan-dose-synth105_dc.h5").check();
    await page.screenshot({ path: join(output, "current-ct-doses-only.png") });
    const unchanged = await page.evaluate(() => window.__pyrpApp.useApp.getState().state.structures.length);
    await tid("voxelplan-import-ok").click();
    await page.waitForFunction(() => window.__voxelUnmounts === 6, null, { timeout: 90000 });
    await dismissWarnings();
    const state = await page.evaluate(() => window.__pyrpApp.useApp.getState().state);
    assert.equal(state.structures.length, unchanged);
    assert.equal(state.results.names.filter((name) => name.startsWith("synth105_dc")).length, 2, JSON.stringify(state.results));
    console.log("Current CT (import doses only): the dose was added, structures and plan untouched");

    // A selection the dialog does not offer is refused by the backend with grid_mismatch, shown as a warning.
    await page.evaluate(() => {
      const backend = window.__pyrpApp.useApp.getState().backend;
      const request = backend.request.bind(backend);
      backend.request = (method, params, session) => request(method, method === "data.import_voxelplan"
        ? { ...params, selection: { ...params.selection, plan: "105", load_plan: true, structures: "auto" } } : params, session);
    });
    await pickFolder(join(output, "other-grid"));
    await tid("voxelplan-files-ok").click();
    await tid("voxelplan-import-dialog").waitFor();
    await page.locator("#voxelplan-series").selectOption({ label: "Current CT (import doses only)" });
    await tid("voxelplan-import-ok").click();
    await tid("voxelplan-import-warning").waitFor();
    assert.match(await tid("voxelplan-import-warning").innerText(), /grid of the Voxelplan series differs from the CT/);
    await tid("voxelplan-import-warning").getByTestId("msg-ok").click();
    await page.waitForFunction(() => window.__voxelUnmounts === 7);
    assert.equal(await page.evaluate(() => window.__pyrpApp.useApp.getState().error), null, "no generic error dialog");
    console.log("grid_mismatch is shown as a warning; mount released");
  }
} catch (error) {
  await page.screenshot({ path: join(output, "failure.png") });
  console.error(await page.locator("body").innerText());
  throw error;
} finally {
  await browser.close();
  await server.close();
  unlinkSync(join(folder, "synth999.ctx"));
}
