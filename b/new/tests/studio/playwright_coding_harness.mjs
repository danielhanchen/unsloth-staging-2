import { mkdirSync } from "node:fs";
// Screenshots each section of studio/frontend/smoke-coding-harness.html on a running Vite server,
// in light and dark:
//   PLAYWRIGHT_CORE=/path/to/playwright-core CHROMIUM=/path/to/chrome \
//   node tests/studio/playwright_coding_harness.mjs http://127.0.0.1:5231 [out-dir]
// Writes <id>-light.png and <id>-dark.png per [data-smoke-section]; exits non-zero on page errors.
import { createRequire } from "node:module";
import { join } from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE ?? "playwright-core");
const origin = process.argv[2] ?? "http://127.0.0.1:5231";
const out = process.argv[3] ?? "/tmp/coding-harness-smoke";
mkdirSync(out, { recursive: true });

const panelContent = {
  "panel-new-tab": "coding-panel-new-tab",
  "panel-agents": "coding-child-row",
  "panel-browser-empty": "coding-browser-panel",
  "plan-panel": "coding-plan-revision",
};

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
const errors = [];
const written = [];
for (const theme of ["light", "dark"]) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    deviceScaleFactor: 2,
  });
  const page = await context.newPage();
  // Use fallback icons in the offline Browser fixture. Playwright routing
  // would disable the module cache shared by the workspace frames.
  await page.addInitScript(() => {
    if (new URLSearchParams(location.search).get("section") !== "panel-browser-empty") return;
    const fetch = window.fetch;
    window.fetch = async (input, init) => {
      if (String(input).endsWith("/api/browser/fetch") && typeof init?.body === "string") {
        const { credentials, url } = JSON.parse(init.body);
        if (credentials === "omit" && /\/(favicon\.ico|fluidicon\.png)$/.test(url))
          return new Response(null, { status: 204 });
      }
      return fetch(input, init);
    };
  });
  page.on("pageerror", (error) => errors.push(`${theme}: ${error.message}`));
  page.on("response", (response) => {
    if (response.status() >= 400)
      errors.push(`${theme}: ${response.status()} ${response.url()}`);
  });
  await page.goto(
    `${origin}/smoke-coding-harness.html${theme === "dark" ? "?theme=dark" : ""}`,
  );
  await page.waitForSelector("[data-smoke-section]");
  await page.evaluate(() => document.fonts.ready);
  // Spinners are frozen so screenshots compare frame to frame.
  await page.addStyleTag({
    content:
      "*, *::before, *::after { animation-play-state: paused !important; animation-delay: 0s !important; }",
  });
  for (const section of await page.locator("[data-smoke-section]").all()) {
    const id = await section.getAttribute("data-smoke-section");
    // Each workspace boots independently. Its heading can appear long before its tab.
    const content = id.startsWith("subagent-") ? "coding-child-content" : panelContent[id];
    if (content) {
      const body = section.frameLocator("iframe").getByTestId(content).first();
      await body.waitFor({ state: "visible" });
      await body.evaluate((node) => node.ownerDocument.fonts.ready);
    }
    const file = join(out, `${id}-${theme}.png`);
    await section.screenshot({ path: file });
    written.push(file);
  }
  await context.close();
}
await browser.close();
console.log(JSON.stringify({ written, errors }, null, 2));
if (errors.length > 0) process.exit(1);
