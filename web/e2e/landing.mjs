// Checks the landing page of an assembled Pages site (web/scripts/assemble_pages.mjs): logos, the
// launch button, the countdown in a suitable browser, and in a browser with little memory
// (simulated with ?simulateProbeMb) the warning without a countdown.
// Usage: node e2e/landing.mjs <url of the site root> [--headed] [--chromium] [--firefox]
import { chromium, firefox } from "playwright";

const args = process.argv.slice(2);
const url = args.find((a) => !a.startsWith("--"));
if (!url) throw new Error("usage: node e2e/landing.mjs <url> [--headed] [--chromium] [--firefox]");
const headless = !args.includes("--headed");
const browser = args.includes("--firefox")
  ? await firefox.launch({ headless, firefoxUserPrefs: { "network.proxy.allow_hijacking_localhost": false } })
  : await chromium.launch({ ...(args.includes("--chromium") ? {} : { channel: "msedge" }), headless });
const failures = [];
const check = (ok, message) => {
  console.log(`${ok ? "ok" : "FAIL"}: ${message}`);
  if (!ok) failures.push(message);
};

try {
  const page = await browser.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.message));

  await page.goto(`${url}?stay`);
  const launch = page.locator("#launch");
  check(/^Launch pyRadPlan \(\S+: \S+\)$/.test(((await launch.textContent()) ?? "").trim()), `launch button: ${await launch.textContent()}`);
  for (const selector of [".logo-pyradplan", ".logo-dkfz:visible"]) {
    const width = await page.locator(selector).evaluate((img) => img.naturalWidth);
    check(width > 0, `${selector} is loaded`);
  }
  await page.waitForTimeout(1500);
  check(await page.locator("#redirect").isHidden(), "?stay: no countdown");
  check(await page.locator("#browser-warning").isHidden(), "no browser warning in this browser");

  await page.goto(`${url}?simulateProbeMb=512`);
  await page.locator("#browser-warning").waitFor({ timeout: 10000 });
  const warning = (await page.locator("#browser-warning").textContent()) ?? "";
  check(warning.includes("32-bit") && warning.includes("512 MB"), "little memory: the page warns about a 32-bit browser");
  await page.waitForTimeout(6500);
  check(new URL(page.url()).pathname === new URL(url).pathname, "little memory: the page does not open the app by itself");
  check(await page.locator("#redirect").isHidden(), "little memory: no countdown");

  const target = await page.locator("#redirect").getAttribute("data-target");
  await page.goto(url);
  await page.locator("#redirect").waitFor({ timeout: 10000 });
  check(await page.locator("#browser-warning").isHidden(), "suitable browser: no warning");
  await page.waitForURL(new URL(target, url).href, { timeout: 15000, waitUntil: "commit" });
  check(true, `suitable browser: the countdown opens ${target}`);
  check(problems.length === 0, `no page errors${problems.length ? `: ${problems.join("; ")}` : ""}`);
} catch (err) {
  check(false, String(err));
} finally {
  await browser.close();
}
console.log(failures.length ? `Landing page test FAILED (${failures.length})` : "Landing page test passed");
process.exitCode = failures.length ? 1 : 0;
