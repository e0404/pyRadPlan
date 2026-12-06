// Layout check of the main window at desktop, tablet and phone widths against the mock backend:
// layout mode, default collapsed panels, no horizontal overflow, a usable viewer, dialogs and menus
// inside the viewport, an optimization status window with its plot and Stop button on screen, a DVH / QI window whose controls, plot and table can all be reached, and a sequence window whose plot and player can be reached. Screenshots go to e2e/screenshots/responsive-*.png.
// Usage: npm run e2e:responsive [-- --headed] [-- --chromium]
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";
import { acknowledgeNotice } from "./notice.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const shots = join(here, "screenshots");
mkdirSync(shots, { recursive: true });

const headed = process.argv.includes("--headed");
const useBundledChromium = process.argv.includes("--chromium");

const VIEWPORTS = [
  { name: "desktop", layout: "desktop", viewport: { width: 1680, height: 960 } },
  { name: "tablet-landscape", layout: "tablet", viewport: { width: 1024, height: 768 }, touch: true },
  { name: "tablet-portrait", layout: "tablet", viewport: { width: 820, height: 1180 }, touch: true },
  { name: "phone", layout: "phone", viewport: { width: 390, height: 844 }, touch: true },
  { name: "phone-landscape", layout: "tablet", viewport: { width: 844, height: 390 }, touch: true },
];

// Floating tool windows fill the screen below these sizes (common.tsx useCompactWindow).
const compactWindow = (viewport) => viewport.width < 720 || viewport.height < 600;

const server = await createServer({ root, server: { port: 5199, strictPort: false }, logLevel: "warn" });
await server.listen();
const base = server.resolvedUrls.local[0];
console.log(`dev server: ${base}`);

const browser = await chromium.launch({
  ...(useBundledChromium ? {} : { channel: "msedge" }),
  headless: !headed,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});

function expect(cond, message) {
  if (!cond) throw new Error(`check failed: ${message}`);
  console.log(`ok: ${message}`);
}

async function checkViewport({ name, layout, viewport, touch }) {
  console.log(`--- ${name} (${viewport.width}x${viewport.height})`);
  const context = await browser.newContext({ viewport, deviceScaleFactor: 1, hasTouch: !!touch, isMobile: false });
  await acknowledgeNotice(context, base);
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (err) => problems.push(`pageerror: ${err.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") problems.push(`console: ${msg.text()}`);
  });
  const tid = (id) => page.getByTestId(id);
  const shot = async (suffix) => {
    const file = join(shots, `responsive-${name}${suffix ? `-${suffix}` : ""}.png`);
    await page.waitForTimeout(150);
    await page.screenshot({ path: file });
    console.log(`screenshot ${file}`);
  };
  const collapsed = (id) => tid(id).evaluate((el) => el.classList.contains("collapsed"));
  const noHorizontalOverflow = async () => {
    const offenders = await page.evaluate(() => {
      const cols = document.querySelector('[data-testid="main-columns"]');
      const right = cols.getBoundingClientRect().right + 1;
      // Content inside its own scroll or clip box (e.g. the objectives table) is allowed to be wider.
      const clipped = (el) => {
        for (let p = el.parentElement; p && p !== cols; p = p.parentElement) {
          if (getComputedStyle(p).overflowX !== "visible") return true;
        }
        return false;
      };
      const out = [...cols.querySelectorAll(".groupbox > .gb-body *")]
        .filter((el) => el.getClientRects().length && el.getBoundingClientRect().right > right && !el.closest(".menu-popup") && !clipped(el))
        .slice(0, 5)
        .map((el) => `${el.tagName.toLowerCase()}.${el.className} "${(el.textContent ?? "").trim().slice(0, 30)}"`);
      if (document.documentElement.scrollWidth > window.innerWidth) out.push("document");
      if (cols.scrollWidth > cols.clientWidth + 1) out.push(".columns");
      return out;
    });
    if (offenders.length) console.log(`overflowing: ${offenders.join(", ")}`);
    return offenders.length === 0;
  };
  const insideViewport = (locator) =>
    locator.evaluate((el) => {
      const r = el.getBoundingClientRect();
      return r.left >= 0 && r.top >= 0 && r.right <= window.innerWidth + 0.5 && r.bottom <= window.innerHeight + 0.5;
    });

  try {
    // A slow mock boot keeps the splash up long enough to measure it.
    await page.goto(`${base}?backend=mock&speed=8`, { waitUntil: "commit" });
    await tid("boot-splash").waitFor();
    await page.locator(".splash-logo").evaluate((img) => img.decode());
    const logoFits = await page.evaluate(() => {
      const logo = document.querySelector(".splash-logo").getBoundingClientRect();
      const card = document.querySelector(".qt-splash").getBoundingClientRect();
      return logo.width > 0 && logo.left >= card.left && logo.right <= card.right && card.right <= window.innerWidth + 0.5;
    });
    expect(logoFits, "splash logo inside the splash card");
    if (layout === "phone") await shot("splash");

    await page.goto(`${base}?backend=mock&speed=0`);
    await tid("boot-splash").waitFor({ state: "detached", timeout: 15000 });
    await page.waitForFunction(() => window.__pyrpApp?.useApp.getState().session);
    expect((await page.locator(".main-window").getAttribute("data-layout")) === layout, `layout mode is ${layout}`);

    await tid("menu-file").click();
    await tid("menu-item-phantoms").click();
    const sub = tid("submenu-phantoms");
    expect(await insideViewport(sub), "example phantom submenu inside the viewport");
    await tid("menu-item-phantom:TG119").click();
    await page.waitForFunction(() => document.querySelector('[data-testid="dot-load"]')?.getAttribute("data-status") === "done");
    await page.waitForFunction(() => document.querySelector('[data-testid="btn-stop"]')?.disabled);

    expect(await noHorizontalOverflow(), "no horizontal overflow");
    const canvas = await tid("viewer-canvas").boundingBox();
    expect(canvas && canvas.width >= Math.min(300, viewport.width - 40) && canvas.height >= 250, `viewer canvas is usable (${Math.round(canvas?.width)}x${Math.round(canvas?.height)})`);

    if (layout === "desktop") {
      expect((await tid("panel-plan-toggle").count()) === 0 && (await tid("config-toggle").count()) === 0, "desktop panels are not collapsible");
    } else if (layout === "tablet") {
      expect(!(await collapsed("panel-plan")) && !(await collapsed("panel-workflow")), "tablet opens with all panels expanded");
      await shot();
      await tid("config-toggle").click();
      expect(!(await tid("panel-workflow").isVisible()) && !(await tid("panel-plan").isVisible()), "configuration row collapses");
      const top = (await tid("viewer-canvas").boundingBox()).y;
      expect(top < canvas.y, "viewer moves up when the configuration row is collapsed");
      await shot("config-collapsed");
      await tid("config-toggle").click();
      expect(await tid("panel-plan").isVisible(), "configuration row expands again");
    } else {
      expect(!(await collapsed("panel-workflow")), "phone opens with the workflow expanded");
      for (const id of ["panel-plan", "panel-objectives", "panel-visualization", "panel-viewer-options", "panel-structures", "panel-info"]) {
        expect(await collapsed(id), `phone opens with ${id} collapsed`);
      }
      const order = await page.evaluate(() =>
        ["panel-workflow", "panel-plan", "panel-viewer", "panel-visualization"].map((id) => document.querySelector(`[data-testid="${id}"]`).getBoundingClientRect().top),
      );
      expect(order[0] < order[1] && order[1] < order[2] && order[2] < order[3], "phone stacks workflow, plan, viewer, then visualization");
      await shot();
      await tid("panel-plan-toggle").click();
      expect(!(await collapsed("panel-plan")) && (await tid("plan-apply").isVisible()), "plan panel expands on tap");
      expect(await noHorizontalOverflow(), "no horizontal overflow with the plan panel open");
      const angles = await page.evaluate(() => {
        const rect = (el) => el?.getBoundingClientRect().toJSON();
        const label = (text) => rect([...document.querySelectorAll(".pw-grid > label")].find((l) => l.textContent.startsWith(text)));
        const field = (id) => rect(document.querySelector(`[data-testid="${id}"]`));
        return { gantryLabel: label("Gantry angles"), couchLabel: label("Couch angles"), gantry: field("plan-gantry"), couch: field("plan-couch") };
      });
      const besideItsField = (lbl, fld) => lbl && lbl.right <= fld.left && Math.abs(lbl.top + lbl.height / 2 - (fld.top + fld.height / 2)) < fld.height / 2;
      expect(besideItsField(angles.gantryLabel, angles.gantry), "gantry angle label sits beside its field");
      expect(besideItsField(angles.couchLabel, angles.couch) && angles.couch.top >= angles.gantry.bottom, "couch angle label sits beside its field below the gantry angles");
      const squeezed = await page.evaluate(() =>
        ["x", "y", "z"].filter((axis) => {
          const input = document.querySelector(`[data-testid="plan-res-${axis}"]`);
          return input.clientWidth < 28 || input.scrollWidth > input.clientWidth + 1;
        }),
      );
      expect(squeezed.length === 0, `dose grid resolution numbers fit their fields${squeezed.length ? ` (squeezed: ${squeezed.join(", ")})` : ""}`);
      await tid("panel-plan").scrollIntoViewIfNeeded();
      await shot("plan-open");
      for (const id of ["panel-objectives", "panel-visualization", "panel-viewer-options", "panel-structures", "panel-info"]) {
        await tid(`${id}-toggle`).click();
      }
      expect(await noHorizontalOverflow(), "no horizontal overflow with every panel open");
      await tid("panel-viewer-options").scrollIntoViewIfNeeded();
      await shot("all-open");

      // Touch on the viewer: one finger scrolls the page without panning, a pinch zooms without scrolling.
      const cdp = await context.newCDPSession(page);
      const touch = async (type, points) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points.map(([x, y], id) => ({ x, y, id })) });
      const gesture = async (from, to, steps = 8) => {
        await touch("touchStart", from);
        for (let i = 1; i <= steps; i++) await touch("touchMove", from.map(([x, y], k) => [x + ((to[k][0] - x) * i) / steps, y + ((to[k][1] - y) * i) / steps]));
        // Resting before the lift ends the gesture without a fling.
        await page.waitForTimeout(150);
        await touch("touchMove", to);
        await touch("touchEnd", []);
        await page.waitForTimeout(300);
      };
      const viewState = () =>
        page.evaluate(() => ({ view: window.__pyrpApp.useApp.getState().viewer.view, scroll: document.querySelector('[data-testid="main-columns"]').scrollTop }));
      await tid("viewer-canvas").evaluate((el) => el.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(200);
      const vb = await tid("viewer-canvas").boundingBox();
      const [cx, cy] = [vb.x + vb.width / 2, vb.y + vb.height / 2];
      const beforeSwipe = await viewState();
      await gesture([[cx, cy + 80]], [[cx, cy - 80]]);
      const afterSwipe = await viewState();
      expect(afterSwipe.scroll > beforeSwipe.scroll + 40, `a finger swipe on the viewer scrolls the page (${beforeSwipe.scroll} -> ${afterSwipe.scroll})`);
      expect(JSON.stringify(afterSwipe.view) === JSON.stringify(beforeSwipe.view), "a finger swipe does not pan the image");
      await tid("viewer-canvas").evaluate((el) => el.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(200);
      const vb2 = await tid("viewer-canvas").boundingBox();
      const [px, py] = [vb2.x + vb2.width / 2, vb2.y + vb2.height / 2];
      const beforePinch = await viewState();
      await gesture(
        [
          [px - 30, py],
          [px + 30, py],
        ],
        [
          [px - 100, py],
          [px + 100, py],
        ],
      );
      const afterPinch = await viewState();
      expect(afterPinch.view.zoom > 2, `a pinch zooms the image (zoom ${afterPinch.view.zoom.toFixed(2)})`);
      expect(Math.abs(afterPinch.scroll - beforePinch.scroll) < 2, "a pinch does not scroll the page");
      await shot("pinch-zoom");

      for (let i = 0; i < 2; i++) {
        await touch("touchStart", [[px, py]]);
        await touch("touchEnd", []);
        await page.waitForTimeout(60);
      }
      await page.waitForTimeout(300);
      expect((await viewState()).view.zoom === 1, "a double tap resets the view");
      // Synthetic touch events get no browser dblclick, as on mobile WebKit: the viewer's own tap detection resets.
      await page.evaluate(() => window.__pyrpApp.useApp.setState((s) => ({ viewer: { ...s.viewer, view: { ...s.viewer.view, zoom: 3 } } })));
      const ownTapReset = await tid("viewer-canvas").evaluate(async (el, [x, y]) => {
        const fire = (type, touches) => {
          const changed = [new Touch({ identifier: 1, target: el, clientX: x, clientY: y })];
          el.dispatchEvent(new TouchEvent(type, { touches, targetTouches: touches, changedTouches: changed, bubbles: true, cancelable: true }));
        };
        let dblclicks = 0;
        el.addEventListener("dblclick", () => dblclicks++);
        for (let i = 0; i < 2; i++) {
          fire("touchstart", [new Touch({ identifier: 1, target: el, clientX: x, clientY: y })]);
          fire("touchend", []);
          await new Promise((r) => setTimeout(r, 60));
        }
        return { zoom: window.__pyrpApp.useApp.getState().viewer.view.zoom, dblclicks };
      }, [px, py]);
      expect(ownTapReset.zoom === 1 && ownTapReset.dblclicks === 0, `a double tap resets the view without a browser dblclick (zoom ${ownTapReset.zoom})`);

      // A finger on a beam source marker drags the beam instead of scrolling the page.
      await tid("toggle-beams").check();
      await page.waitForFunction(() => window.__pyrpRenderer?.renderer.projectedBeams().length > 0);
      await tid("viewer-canvas").evaluate((el) => el.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(200);
      const vb3 = await tid("viewer-canvas").boundingBox();
      const marker = await page.evaluate(() => {
        const r = window.__pyrpRenderer.renderer;
        const b = r.projectedBeams()[0];
        const [layout, t] = [r.layout(), r.transform()];
        const at = (q) => [t.offsetX + (q.h / layout.sh) * t.scaleU, t.offsetY + (q.v / layout.sv) * t.scaleV];
        return { source: at(b.source), iso: at(b.iso), gantry: window.__pyrpApp.useApp.getState().state.plan.gantry_angles[0] };
      });
      const beforeBeam = await viewState();
      const [sx, sy] = [vb3.x + marker.source[0], vb3.y + marker.source[1]];
      const [ix, iy] = [vb3.x + marker.iso[0], vb3.y + marker.iso[1]];
      const radius = Math.hypot(sx - ix, sy - iy);
      await gesture([[sx, sy]], [[ix + radius * Math.SQRT1_2, iy - radius * Math.SQRT1_2]]);
      const afterBeam = await viewState();
      const gantry = await page.evaluate(() => {
        const s = window.__pyrpApp.useApp.getState();
        return (s.draftBeams?.gantry_angles ?? s.state.plan.gantry_angles)[0];
      });
      expect(gantry !== marker.gantry, `a finger drag on the beam marker rotates the beam (${marker.gantry} -> ${gantry})`);
      expect(Math.abs(afterBeam.scroll - beforeBeam.scroll) < 2, "a beam drag does not scroll the page");
      await tid("plan-discard").click();
    }

    await tid("menu-help").click();
    expect(await insideViewport(tid("popup-help")), "help menu inside the viewport");
    await tid("menu-item-about").click();
    await tid("about-dialog").waitFor();
    expect(await insideViewport(tid("about-dialog")), "about dialog inside the viewport");
    if (layout === "phone") await shot("about");
    await page.keyboard.press("Escape");

    if (layout === "desktop") await shot();

    // Stop is disabled before a run starts too: wait for the step's status dot instead.
    const stepDone = (dot) => page.waitForFunction((id) => document.querySelector(`[data-testid="${id}"]`)?.getAttribute("data-status") === "done", dot);
    await tid("btn-dij").click();
    await stepDone("dot-dij");
    await tid("btn-optimize").click();
    await stepDone("dot-result");
    await page.waitForFunction(() => document.querySelector('[data-testid="opt-status-window"]')?.dataset.running === "false");
    const status = tid("opt-status-window");
    await status.waitFor();
    expect(await insideViewport(status), "optimization status window inside the viewport");
    expect(await insideViewport(tid("opt-stop")), "optimization Stop button inside the viewport");
    const objectivePlot = await tid("opt-plot").boundingBox();
    expect(objectivePlot.height >= 150, `objective plot is usable (${Math.round(objectivePlot.width)}x${Math.round(objectivePlot.height)})`);
    if (compactWindow(viewport)) await shot("opt-status");
    await tid("opt-close").click();
    await tid("btn-dvh").click();
    const analysis = tid("analysis-window");
    await analysis.locator("canvas").waitFor({ state: "visible" });
    await page.waitForFunction(() => document.querySelectorAll('[data-testid="qi-table"] tbody tr').length > 0);
    expect(await insideViewport(analysis), "analysis window inside the viewport");
    const compact = compactWindow(viewport);
    expect((await analysis.evaluate((el) => el.classList.contains("compact"))) === compact, `analysis window ${compact ? "fills the screen" : "floats"}`);
    const clippedGroups = await analysis.evaluate((el) => {
      const right = el.querySelector(".analysis-body").getBoundingClientRect().right + 0.5;
      return [...el.querySelectorAll(".analysis-controls > fieldset")].filter((f) => f.getBoundingClientRect().right > right).map((f) => f.querySelector("legend")?.textContent);
    });
    expect(clippedGroups.length === 0, `analysis control groups fit the window width${clippedGroups.length ? ` (clipped: ${clippedGroups.join(", ")})` : ""}`);
    const plot = await analysis.locator(".analysis-plot").boundingBox();
    expect(plot.height >= 200 && plot.width >= Math.min(300, viewport.width - 40), `DVH plot is usable (${Math.round(plot.width)}x${Math.round(plot.height)})`);
    await shot("dvh");
    const lastRowShown = await analysis.evaluate((el) => {
      const body = el.querySelector(".analysis-body");
      const wrap = el.querySelector(".analysis-table .table-wrap");
      wrap.scrollTop = wrap.scrollHeight;
      body.scrollTop = body.scrollHeight;
      const rows = el.querySelectorAll('[data-testid="qi-table"] tbody tr');
      const row = rows[rows.length - 1].getBoundingClientRect();
      const visible = [body, wrap].map((b) => b.getBoundingClientRect());
      return visible.every((b) => row.top >= b.top - 0.5 && row.bottom <= b.bottom + 0.5) && row.height > 0;
    });
    expect(lastRowShown, "the last QI table row can be scrolled into view");
    await shot("dvh-table");
    await tid("analysis-tab-gamma").click();
    await tid("gamma-evaluated-group").selectOption("0");
    await tid("gamma-compute").click();
    await page.waitForFunction(() => /%/.test(document.querySelector('[data-testid="gamma-pass-rate"]')?.textContent ?? ""));
    const gammaViewer = await analysis.locator(".gamma-viewer").boundingBox();
    expect(gammaViewer.height >= 280 && gammaViewer.width >= Math.min(300, viewport.width - 40), `gamma viewer is usable (${Math.round(gammaViewer.width)}x${Math.round(gammaViewer.height)})`);
    const gammaHist = await tid("gamma-histogram").boundingBox();
    const gammaStacked = viewport.width <= 700;
    expect(gammaHist.height >= (gammaStacked ? 200 : 150) &&gammaHist.width >= Math.min(300, viewport.width - 40) / 2, `gamma histogram is usable (${Math.round(gammaHist.width)}x${Math.round(gammaHist.height)})`);
    const gammaRowShown = await analysis.evaluate((el) => {
      const body = el.querySelector('[data-testid="gamma-tab"]');
      const wrap = body.querySelector(".analysis-table .table-wrap");
      wrap.scrollTop = wrap.scrollHeight;
      body.scrollTop = body.scrollHeight;
      const rows = body.querySelectorAll('[data-testid="gamma-table"] tbody tr');
      const row = rows[rows.length - 1].getBoundingClientRect();
      const visible = [body, wrap].map((b) => b.getBoundingClientRect());
      return visible.every((b) => row.top >= b.top - 0.5 && row.bottom <= b.bottom + 0.5) && row.height > 0;
    });
    expect(gammaRowShown, "the last gamma table row can be scrolled into view");
    await shot("gamma");
    await tid("analysis-close").click();

    await tid("plan-sequencing").check();
    await tid("plan-apply").click();
    await page.waitForFunction(() => document.querySelector('[data-testid="btn-sequence"]')?.disabled === false);
    await tid("btn-sequence").click();
    const sequence = tid("sequence-window");
    await page.waitForFunction(() => Number(document.querySelector('[data-testid="sequence-window"]')?.dataset.beams) > 0);
    expect(await insideViewport(sequence), "sequence window inside the viewport");
    expect((await sequence.evaluate((el) => el.classList.contains("compact"))) === compact, `sequence window ${compact ? "fills the screen" : "floats"}`);
    const sequencePlot = await tid("sequence-beam-0").locator(".sequence-plot").boundingBox();
    expect(sequencePlot.height >= 200 && sequencePlot.width >= Math.min(300, viewport.width - 40), `sequence plot is usable (${Math.round(sequencePlot.width)}x${Math.round(sequencePlot.height)})`);
    const playerReachable = await sequence.evaluate((el) => {
      const body = el.querySelector(".analysis-body");
      const loop = el.querySelector('[data-testid="sequence-beam-0-loop"]');
      loop.scrollIntoView({ block: "nearest" });
      const r = loop.getBoundingClientRect();
      const b = body.getBoundingClientRect();
      return r.height > 0 && r.top >= b.top - 0.5 && r.bottom <= b.bottom + 0.5;
    });
    expect(playerReachable, "the sequence player controls can be scrolled into view");
    const fluenceWidth = (await tid("sequence-fluence").boundingBox()).width;
    expect(fluenceWidth >= 75, `the fluence mode combo box is not squeezed (${Math.round(fluenceWidth)} px)`);
    await shot("sequence");
    await tid("sequence-close").click();

    if (problems.length) throw new Error(`browser reported problems:\n${problems.join("\n")}`);
  } catch (err) {
    await shot("failure").catch(() => {});
    throw err;
  } finally {
    await context.close();
  }
}

try {
  for (const vp of VIEWPORTS) await checkViewport(vp);
  console.log("responsive e2e passed");
} finally {
  await browser.close();
  await server.close();
}
