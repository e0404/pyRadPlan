// Assemble the GitHub Pages site: one directory per channel (e.g. latest/ and develop/), each
// built from its own checkout, plus a landing page at the root. A Pages deployment replaces the
// whole site, so every deployment assembles all channels. A checkout without web/ (releases
// before the web version) gets a static placeholder instead of the app. The landing page opens the
// first channel that contains the app (latest, or develop while the newest release has none)
// after a short countdown, unless the visitor stays, the URL has ?stay or the browser is unsuitable
// (no WebAssembly, or too little WebAssembly memory: a 32-bit browser).
//
//   node web/scripts/assemble_pages.mjs --out _site --channel latest=<checkout> --channel develop=<checkout>
//        [--build] [--install] [--skip-wheels] [--coi]
//
//   --channel name=dir  a git checkout of the repository; the first channel is the default
//   --build             build each checkout: wheels (web/pyodide, needs PYTHON with pip) and the
//                       frontend with the relative base and the channel, version and commit in
//                       VITE_PYRADPLAN_*; without it the existing web/dist is copied
//   --install           npm ci in web/pyodide and web before building
//   --skip-wheels       keep the wheels already in web/public/pyrp
//   --coi               include the cross-origin isolation service worker (PYRADPLAN_COI=1)
//
// Usage is documented in docs/development/web_publishing.md.
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const here = dirname(fileURLToPath(import.meta.url));
const { values: args } = parseArgs({
  options: {
    out: { type: "string", default: "_site" },
    channel: { type: "string", multiple: true, default: [] },
    build: { type: "boolean", default: false },
    install: { type: "boolean", default: false },
    "skip-wheels": { type: "boolean", default: false },
    coi: { type: "boolean", default: false },
  },
});

const CHANNEL_NAME = /^[a-z0-9][a-z0-9._-]*$/;
const FALLBACK_ABOUT = {
  disclaimer_title: "NOT FOR CLINICAL USE",
  disclaimer:
    "pyRadPlan is intended for research and education. It is not a medical device and must not be used for clinical treatment planning.",
  imprint_url: "https://docs.pyradplan.org/en/latest/legal/imprint.html",
  privacy_url: "https://docs.pyradplan.org/en/latest/legal/privacy.html",
};
const REDIRECT_SECONDS = 5;

function run(cmd, cmdArgs, cwd, env = {}) {
  console.log(`$ (${cwd}) ${cmd} ${cmdArgs.join(" ")}`);
  // npm is npm.cmd on Windows, which only starts through a shell; the arguments contain no spaces.
  const windows = process.platform === "win32";
  const result = spawnSync(windows ? [cmd, ...cmdArgs].join(" ") : cmd, windows ? [] : cmdArgs, {
    cwd,
    stdio: "inherit",
    env: { ...process.env, ...env },
    shell: windows,
  });
  if (result.status !== 0) throw new Error(`${cmd} ${cmdArgs.join(" ")} failed in ${cwd} (exit ${result.status})`);
}

function git(dir, ...gitArgs) {
  const result = spawnSync("git", ["-C", dir, ...gitArgs], { encoding: "utf8" });
  return result.status === 0 ? result.stdout.trim() : "";
}

const escapeHtml = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Colors of the documentation (docs/_static/css/custom.css, pydata-sphinx-theme).
const PAGE_STYLE = `
  :root { color-scheme: light dark; --bg: #ffffff; --surface: #f4f6f8; --text: #222222; --dim: #5c6670; --border: #d1d9e0;
    --primary: #0971b9; --secondary: #11528b; --link: #0971b9; --link-hover: #11528b; --on-primary: #ffffff; --hover-text: #ffffff;
    --danger: #c0392b; --warn: #8a5300; --warn-bg: #fff4e0; }
  @media (prefers-color-scheme: dark) { :root { --bg: #121212; --surface: #1e1e1e; --text: #eeeeee; --dim: #a0a8b0; --border: #3a3f44;
    --secondary: #0acbea; --link: #0acbea; --link-hover: #0971b9; --hover-text: #222222;
    --danger: #ff6b5a; --warn: #f0b37e; --warn-bg: #2e2416; } }
  body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 system-ui, sans-serif; }
  main { max-width: 680px; margin: 0 auto; padding: 24px 16px 32px; }
  .brand { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 24px; }
  .brand .logo-pyradplan { height: 64px; max-width: 100%; }
  .brand .logo-dkfz { height: 26px; }
  .brand .logo-dkfz.dark { display: none; }
  @media (prefers-color-scheme: dark) { .brand .logo-dkfz.light { display: none; } .brand .logo-dkfz.dark { display: inline; } }
  h1 { font-size: 22px; margin: 0 0 12px; color: var(--primary); }
  @media (prefers-color-scheme: dark) { h1 { color: var(--secondary); } }
  a { color: var(--link); }
  a:hover { color: var(--link-hover); }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin: 16px 0; }
  .dim { color: var(--dim); font-size: 13px; }
  .disclaimer { color: var(--danger); border: 1px solid var(--danger); border-radius: 4px; padding: 8px 12px; margin: 16px 0; }
  code { font-size: 13px; overflow-wrap: anywhere; }
  .launch { display: flex; flex-direction: column; align-items: flex-start; gap: 12px; }
  .launch-button { display: inline-block; padding: 12px 24px; border-radius: 6px; background: var(--primary); color: var(--on-primary);
    font-size: 18px; font-weight: 600; text-decoration: none; }
  .launch-button:hover, .launch-button:focus-visible { background: var(--secondary); color: var(--hover-text); }
  .launch-button .version { font-weight: 400; white-space: nowrap; }
  .redirect { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; }
  .redirect[hidden], .warning[hidden] { display: none; }
  .redirect button { font: inherit; padding: 2px 12px; border: 1px solid var(--border); border-radius: 4px; background: var(--bg); color: var(--text); cursor: pointer; }
  .warning { color: var(--warn); background: var(--warn-bg); border: 1px solid var(--warn); border-radius: 4px; padding: 8px 12px; }
  .others { margin: 0; }
  footer { margin-top: 24px; }
`;

const LOGOS = ["pyradplan_logo_full_landscape.svg", "dkfz_logo_blue.svg", "dkfz_logo_white.svg"];

const brandHtml = (assets) => `<header class="brand">
<img class="logo-pyradplan" src="${assets}pyradplan_logo_full_landscape.svg" alt="pyRadPlan">
<a href="https://www.dkfz.de"><img class="logo-dkfz light" src="${assets}dkfz_logo_blue.svg" alt="DKFZ: German Cancer Research Center"><img class="logo-dkfz dark" src="${assets}dkfz_logo_white.svg" alt="DKFZ: German Cancer Research Center"></a>
</header>`;

function page(title, body, assets) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>${PAGE_STYLE}</style>
</head>
<body>
<main>
${brandHtml(assets)}
${body}
</main>
</body>
</html>
`;
}

const disclaimerHtml = (about) =>
  `<p class="disclaimer"><b>${escapeHtml(about.disclaimer_title)}</b>. ${escapeHtml(about.disclaimer)}</p>`;

const footerHtml = (about, allChannels) =>
  `<footer class="dim">${allChannels ? `<a href="../?stay">All channels</a> · ` : ""}<a href="https://github.com/e0404/pyRadPlan">Source code</a> ·
<a href="https://pyradplan.readthedocs.io">Documentation</a> ·
<a href="${escapeHtml(about.imprint_url)}">Imprint</a> ·
<a href="${escapeHtml(about.privacy_url)}">Privacy policy</a></footer>`;

// Below this much WebAssembly memory (web/src/store/memoryStore.ts LOW_MEMORY_BYTES) pyRadPlan
// does not load: in practice a 32-bit browser, whose compiled-code limit loading scipy exceeds.
const LOW_MEMORY_MB = 2048;

// Checks the browser first: without WebAssembly and workers, or with less than LOW_MEMORY_MB of
// WebAssembly memory, it shows a warning instead of the countdown. The probe runs in a worker,
// so terminating it frees the allocation before the app starts. ?simulateProbeMb=N fakes the
// probe result (tests).
// The countdown opens the target with location.replace, so Back does not return to the landing
// page and redirect again. "Stay on this page", Escape or ?stay in the URL cancel it.
const REDIRECT_SCRIPT = `
(() => {
  const LOW_MB = ${LOW_MEMORY_MB};
  const params = new URLSearchParams(location.search);
  const probe = () => new Promise((resolve) => {
    if (params.has("simulateProbeMb")) return resolve(Number(params.get("simulateProbeMb")) || 0);
    const code = "let mb = 0; for (const s of [" + LOW_MB + ", 1536, 1024, 768, 512, 256]) { try { new WebAssembly.Memory({ initial: s * 16 }); mb = s; break; } catch {} } postMessage(mb);";
    let worker;
    try {
      worker = new Worker(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
    } catch {
      return resolve(null);
    }
    const done = (mb) => { worker.terminate(); resolve(mb); };
    worker.onmessage = (e) => done(e.data);
    worker.onerror = () => done(null);
    setTimeout(() => done(null), 5000);
  });
  const problem = async () => {
    if (typeof WebAssembly !== "object" || typeof Worker !== "function") {
      return "This browser does not support WebAssembly or web workers, which pyRadPlan needs. Please use a current Firefox, Chrome, Edge or Safari.";
    }
    const mb = await probe();
    if (mb === null || mb >= LOW_MB) return null;
    const amount = mb === 0 ? "less than 256 MB" : "only about " + (mb >= 1024 ? mb / 1024 + " GB" : mb + " MB");
    return "This browser can give pyRadPlan " + amount + " of memory, probably because it is a 32-bit browser. pyRadPlan will most likely fail to load. Please use a 64-bit browser (e.g. the 64-bit Firefox or Chrome).";
  };
  const box = document.getElementById("redirect");
  problem().then((message) => {
    if (message) {
      const warning = document.getElementById("browser-warning");
      warning.textContent = message;
      warning.hidden = false;
      return;
    }
    if (box && !params.has("stay")) countdown();
  });
  function countdown() {
    const counter = document.getElementById("redirect-seconds");
    let left = Number(box.dataset.seconds);
    box.hidden = false;
    const timer = setInterval(() => {
      left -= 1;
      counter.textContent = String(Math.max(left, 0));
      if (left <= 0) {
        clearInterval(timer);
        location.replace(box.dataset.target);
      }
    }, 1000);
    const stay = () => {
      clearInterval(timer);
      box.hidden = true;
    };
    document.getElementById("redirect-stay").addEventListener("click", stay);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") stay(); });
  }
})();
`;

const describe = (c) => [c.version, c.commit && `commit ${c.commit}`].filter(Boolean).join(", ");

function placeholder(channel, apps, about) {
  const others = apps.map((c) => `<a href="../${c.name}/">${escapeHtml(c.name)}</a> (${escapeHtml(describe(c))})`).join(", ");
  return page(
    `pyRadPlan ${channel.version} (NOT FOR CLINICAL USE)`,
    `<h1>pyRadPlan in the browser: ${escapeHtml(channel.name)}</h1>
<p>The ${escapeHtml(channel.name)} channel is pyRadPlan ${escapeHtml(channel.version)}, which does not contain the browser
version yet. It is first included in a later release.</p>
${others ? `<p>Until then, try the development version: ${others}.</p>` : ""}
${disclaimerHtml(about)}
${footerHtml(about, true)}`,
    "../assets/",
  );
}

function launchHtml(target, channels) {
  const warning = `<div class="warning" id="browser-warning" role="alert" hidden></div>`;
  if (!target) return `<div class="launch">${warning}</div>`;
  const latest = channels.find((c) => c.name === "latest");
  const why = latest && !latest.app ? `<div class="dim">The newest release does not contain the browser version yet.</div>` : "";
  return `<div class="launch">
<a class="launch-button" id="launch" href="./${target.name}/">Launch pyRadPlan <span class="version">(${escapeHtml(target.name)}: ${escapeHtml(target.version)})</span></a>
${why}
<div class="redirect" id="redirect" data-target="./${target.name}/" data-seconds="${REDIRECT_SECONDS}" role="status" aria-live="polite" hidden>
<span>Opening in <span id="redirect-seconds">${REDIRECT_SECONDS}</span>&nbsp;s…</span>
<button type="button" id="redirect-stay">Stay on this page</button>
</div>
${warning}
</div>`;
}

function landing(channels, about) {
  const target = channels.find((c) => c.app);
  const others = channels
    .filter((c) => c !== target)
    .map(
      (c) =>
        `<a href="./${c.name}/">${escapeHtml(c.name)}</a>${describe(c) ? ` (${escapeHtml(describe(c))})` : ""}: ${escapeHtml(c.summary)}${c.app ? "" : " It does not contain the browser version yet."}`,
    );
  return page(
    "pyRadPlan in the browser (NOT FOR CLINICAL USE)",
    `<h1>pyRadPlan in the browser</h1>
<p>pyRadPlan, the Python radiotherapy treatment planning toolkit, running in the browser with
<a href="https://pyodide.org">Pyodide</a>. All computation and data stay in your browser.</p>
<div class="card">
${launchHtml(target, channels)}
</div>
${others.length ? `<p class="others dim">Other versions: ${others.join("; ")}</p>` : ""}
${disclaimerHtml(about)}
${footerHtml(about, false)}
<script>${REDIRECT_SCRIPT}</script>`,
    "./assets/",
  );
}

const SUMMARIES = { latest: "The newest release.", develop: "The development version (develop branch): newer, less tested." };

const channels = args.channel.map((spec) => {
  const at = spec.indexOf("=");
  const name = spec.slice(0, at);
  const dir = resolve(spec.slice(at + 1));
  if (at < 1 || !CHANNEL_NAME.test(name)) throw new Error(`Invalid --channel ${spec} (expected name=dir)`);
  if (!existsSync(dir)) throw new Error(`Channel ${name}: ${dir} does not exist`);
  return {
    name,
    dir,
    app: existsSync(join(dir, "web", "package.json")),
    version: git(dir, "describe", "--tags", "--always"),
    commit: git(dir, "rev-parse", "--short", "HEAD"),
    summary: SUMMARIES[name] ?? `The ${name} channel.`,
  };
});
if (!channels.length) throw new Error("Give at least one --channel name=dir");

const aboutFile = [join(here, "..", "..", "pyRadPlan", "app", "about.json"), ...channels.map((c) => join(c.dir, "pyRadPlan", "app", "about.json"))].find((f) => existsSync(f));
const about = { ...FALLBACK_ABOUT, ...(aboutFile ? JSON.parse(readFileSync(aboutFile, "utf8")) : {}) };

const out = resolve(args.out);
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

for (const channel of channels) {
  const target = join(out, channel.name);
  if (!channel.app) {
    console.log(`${channel.name}: ${channel.version} has no web/, writing a placeholder`);
    mkdirSync(target, { recursive: true });
    writeFileSync(join(target, "index.html"), placeholder(channel, channels.filter((c) => c.app), about));
    continue;
  }
  const web = join(channel.dir, "web");
  if (args.build) {
    if (args.install) run("npm", ["ci"], join(web, "pyodide"));
    if (!args["skip-wheels"]) run("npm", ["run", "build"], join(web, "pyodide"));
    if (args.install) run("npm", ["ci"], web);
    run("npm", ["run", "build", "--", "--base=./"], web, {
      ...(args.coi ? { PYRADPLAN_COI: "1" } : {}),
      VITE_PYRADPLAN_CHANNEL: channel.name,
      VITE_PYRADPLAN_VERSION: channel.version,
      VITE_PYRADPLAN_COMMIT: channel.commit,
    });
  }
  const dist = join(web, "dist");
  if (!existsSync(join(dist, "index.html"))) throw new Error(`${channel.name}: ${dist} has no build (use --build)`);
  for (const required of ["THIRD_PARTY_NOTICES.txt", "LICENSE.txt", "pyrp/manifest.json"]) {
    if (!existsSync(join(dist, required))) throw new Error(`${channel.name}: the build has no ${required}`);
  }
  cpSync(dist, target, { recursive: true });
  console.log(`${channel.name}: ${channel.version} (${channel.commit}) from ${dist}`);
}

mkdirSync(join(out, "assets"));
for (const logo of LOGOS) cpSync(join(here, "..", "src", "assets", logo), join(out, "assets", logo));
writeFileSync(join(out, "index.html"), landing(channels, about));
writeFileSync(
  join(out, "channels.json"),
  `${JSON.stringify(channels.map(({ name, app, version, commit }) => ({ name, app, version, commit })), null, 2)}\n`,
);
console.log(`assembled ${channels.map((c) => c.name).join(", ")} into ${out}`);
