// Environment-agnostic Pyodide bootstrap for pyRadPlan (browser worker and Node harness).
// Plain ESM without Node-only imports; see README.md for the API.

export const PYODIDE_VERSION = "314.0.8";

export const PYODIDE_CDN = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

// Packages taken from the Pyodide distribution (their dependencies load automatically).
export const PYODIDE_PACKAGES = [
  "micropip",
  "numpy",
  "scipy",
  "h5py",
  "pydantic",
  "typing-extensions",
  "typing-inspection",
  "jinja2",
  "regex",
  "tqdm",
  "platformdirs",
  "contourpy", // DICOM RTSTRUCT export (pyRadPlan.io.dicom); 0.12 MB
];

// Load order of the large packages (one group per loadPackage call); the rest follow together.
export const PYODIDE_PACKAGE_GROUPS = [["micropip", "numpy"], ["scipy"]];

// Optional Pyodide packages, only needed for plotting (pyRadPlan.visualization, DVH plots).
export const PYODIDE_PLOT_PACKAGES = ["matplotlib"];

// Pure-Python dependencies that are not part of the Pyodide distribution. Installed with
// micropip without dependency resolution; build.py vendors exactly these wheels next to the
// pyRadPlan wheel. Add the SHA-256 of a new pin to PURE_WHEEL_SHA256 in build.py;
// tests/test_pure_wheel_pins.py checks the pins against pyproject.toml's bounds.
export const PURE_WHEELS = [
  "array-api-compat==1.15.0",
  "array-api-extra==0.11.2",
  "array-api-strict==2.6.1",
  "flexcache==0.3",
  "flexparser==0.4",
  "ipax==0.13.0",
  "numpydantic==1.10.0",
  "pint==0.25.3",
  "pydantic-settings==2.15.0",
  "pydicom==3.0.2",
  "pymatreader==1.2.3",
  "python-dotenv==1.2.3",
  "types-array-api==1.1.4",
  "xmltodict==1.0.4",
];

// Environment for a single-threaded CPU session: numpy backend, no GPU probing, no numba.
export const PYRADPLAN_ENV = {
  PYRADPLAN_XP_PREFER_GPU: "false",
  PYRADPLAN_XP_PREFERRED_CPU_ARRAY_BACKEND: "numpy",
  PYRADPLAN_XP_JIT_BACKENDS: "",
  MPLBACKEND: "Agg",
};

const WHEEL_DIR = "/tmp/pyrp-wheels";

function joinUrl(base, name) {
  return base.endsWith("/") ? base + name : `${base}/${name}`;
}

// A wheel source is a URL string (http(s) or emfs:) or {name, bytes} with the file name and a
// Uint8Array / ArrayBuffer of its content; byte sources are written into the Emscripten FS.
function stageWheel(pyodide, source) {
  if (typeof source === "string") return source;
  const { name, bytes } = source;
  if (!name || !bytes) throw new Error("A wheel source needs `name` and `bytes`.");
  pyodide.FS.mkdirTree(WHEEL_DIR);
  const path = `${WHEEL_DIR}/${name}`;
  pyodide.FS.writeFile(path, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
  return `emfs:${path}`;
}

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}): ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

const normalizeName = (name) => name.toLowerCase().replace(/[-_.]+/g, "-");

/**
 * Install Pyodide distribution packages (and their dependencies from the lock file) by unpacking
 * their wheels, without loading the native libraries in them as `loadPackage` does. Python loads
 * a library when a module first imports it, so libraries that are never imported (most of
 * scipy at startup) are never compiled. Packages are registered in `pyodide.loadedPackages`, so a
 * later `loadPackage` skips them. Shared-library packages are left to `loadPackage`.
 */
async function unpackPackages(pyodide, names, fetchPackage) {
  const lock = pyodide.lockfile.packages;
  const order = [];
  const visit = (name) => {
    const key = normalizeName(name);
    const pkg = lock[key];
    if (!pkg) throw new Error(`Package ${name} is not in the Pyodide lock file`);
    if (order.includes(key) || pyodide.loadedPackages[pkg.name] !== undefined) return;
    for (const dep of pkg.depends) visit(dep);
    if (!order.includes(key)) order.push(key);
  };
  names.forEach(visit);

  const eager = order.filter((key) => lock[key].package_type !== "package");
  if (eager.length) await pyodide.loadPackage(eager.map((key) => lock[key].name), { messageCallback: () => {} });
  const lazy = order.filter((key) => !eager.includes(key));
  const downloads = lazy.map(async (key) => {
    const pkg = lock[key];
    const bytes = await fetchPackage(pkg.file_name);
    if (pkg.sha256 && (await sha256Hex(bytes)) !== pkg.sha256) throw new Error(`Integrity check failed for ${pkg.file_name}`);
    return bytes;
  });
  for (const [i, key] of lazy.entries()) {
    pyodide.unpackArchive(await downloads[i], "wheel");
    pyodide.loadedPackages[lock[key].name] = "pyradplan-unpacked";
  }
}

/**
 * Install pyRadPlan and its dependencies into a booted Pyodide instance and import it.
 *
 * @param {object} pyodide  The object returned by `loadPyodide()`.
 * @param {object} options
 * @param {string|{name: string, bytes: Uint8Array|ArrayBuffer}} options.wheel  pyRadPlan wheel.
 * @param {string|{name: string, bytes: Uint8Array|ArrayBuffer}} options.shimWheel  SimpleITK shim
 *   wheel.
 * @param {Array<string|{name: string, bytes: Uint8Array|ArrayBuffer}>} [options.pureWheels]
 *   Vendored pure-Python wheels (see manifest.json). Defaults to resolving PURE_WHEELS from PyPI.
 * @param {boolean} [options.plotting=false]  Also load matplotlib.
 * @param {boolean} [options.lazyDynlibs=false]  Unpack the Pyodide packages without loading their
 *   native libraries; Python loads each library when a module first imports it (see
 *   `unpackPackages`).
 * @param {(fileName: string) => Promise<Uint8Array>} [options.fetchPackage]  Download a wheel of
 *   the Pyodide distribution (`lazyDynlibs` only); defaults to `fetch` relative to
 *   `pyodide.lockfileBaseUrl`, or the CDN.
 * @param {(event: {stage: string, fraction: number, detail?: string}) => void} [options.onProgress]
 * @returns {Promise<{version: string, timings: Record<string, number>}>}
 */
export async function installPyRadPlan(pyodide, options) {
  const { wheel, shimWheel, pureWheels, plotting = false, lazyDynlibs = false, onProgress = () => {} } = options;
  const fetchPackage = options.fetchPackage ?? ((fileName) => fetchBytes(joinUrl(pyodide.lockfileBaseUrl ?? PYODIDE_CDN, fileName)));
  if (!wheel || !shimWheel) throw new Error("installPyRadPlan needs `wheel` and `shimWheel`.");
  const timings = {};
  const now = () => (globalThis.performance ? performance.now() : Date.now());
  let t = now();
  const lap = (name) => {
    const t1 = now();
    timings[name] = (t1 - t) / 1000;
    t = t1;
  };

  // In groups rather than all at once: every package is unpacked into the wasm heap and its
  // libraries compiled, so one big load is the tab's memory peak (out of memory on load).
  const groups = PYODIDE_PACKAGE_GROUPS.map((group) => group.filter((name) => PYODIDE_PACKAGES.includes(name)));
  const rest = PYODIDE_PACKAGES.filter((name) => !groups.flat().includes(name));
  const batches = [...groups, [...rest, ...(plotting ? PYODIDE_PLOT_PACKAGES : [])]].filter((group) => group.length);
  for (const [i, batch] of batches.entries()) {
    onProgress({ stage: "pyodide-packages", fraction: (0.5 * i) / batches.length, detail: `${i + 1}/${batches.length}` });
    if (lazyDynlibs) await unpackPackages(pyodide, batch, fetchPackage);
    else await pyodide.loadPackage(batch, { messageCallback: () => {} });
  }
  lap("pyodide_packages");

  onProgress({ stage: "pure-wheels", fraction: 0.5 });
  const micropip = pyodide.pyimport("micropip");
  const pure = pureWheels ? pureWheels.map((w) => stageWheel(pyodide, w)) : PURE_WHEELS;
  await micropip.install.callKwargs(pure, { deps: false });
  lap("pure_wheels");

  onProgress({ stage: "pyradplan", fraction: 0.8 });
  await micropip.install.callKwargs(
    [stageWheel(pyodide, shimWheel), stageWheel(pyodide, wheel)],
    { deps: false },
  );
  micropip.destroy();
  lap("pyradplan_wheel");

  onProgress({ stage: "import", fraction: 0.9 });
  const env = pyodide.toPy(PYRADPLAN_ENV);
  pyodide.globals.set("_pyrp_env", env);
  const version = pyodide.runPython(`
import os
os.environ.update(_pyrp_env)
del _pyrp_env
import tqdm
tqdm.tqdm.monitor_interval = 0  # its monitor thread cannot start under Pyodide
import SimpleITK
assert getattr(SimpleITK, "IS_PYRADPLAN_SHIM", False)
import pyRadPlan
pyRadPlan.settings.xp.prefer_gpu = False
pyRadPlan.settings.xp.preferred_cpu_array_backend = "numpy"
pyRadPlan.settings.xp.jit_backends = ""
getattr(pyRadPlan, "__version__", "unknown")
`);
  env.destroy();
  lap("import");
  onProgress({ stage: "ready", fraction: 1.0 });
  return { version, timings };
}

/**
 * Resolve the wheel sources listed in `manifest.json` (written by build.py) against its URL.
 *
 * @param {object} manifest  Parsed manifest.json.
 * @param {string} baseUrl  URL of the directory holding manifest.json.
 * @returns {{wheel: string, shimWheel: string, pureWheels: string[]}}
 */
export function wheelsFromManifest(manifest, baseUrl) {
  return {
    wheel: joinUrl(baseUrl, manifest.pyradplan.file),
    shimWheel: joinUrl(baseUrl, manifest.sitk_shim.file),
    pureWheels: manifest.pure_wheels.map((w) => joinUrl(baseUrl, w.file)),
  };
}
