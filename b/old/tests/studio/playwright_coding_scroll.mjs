// Drives studio/frontend/smoke-coding-scroll.html on a running Vite server:
//   PLAYWRIGHT_CORE=/path/to/playwright-core CHROMIUM=/path/to/chrome \
//   node tests/studio/playwright_coding_scroll.mjs http://127.0.0.1:5207
// Real wheel input over a long, still-streaming thought, per motion mode.
// Prints observations and frame costs as JSON; exits non-zero on a violation.
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE ?? "playwright-core");
const origin = process.argv[2] ?? "http://127.0.0.1:5207";
const delivery = {
  chars: Number(process.env.CHARS ?? 24),
  gap: Number(process.env.GAP ?? 16),
  paragraphs: Number(process.env.PARAGRAPHS ?? 600),
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function geometry() {
  const viewport = document.querySelector('[data-testid="coding-transcript"]');
  const thoughts = viewport.querySelectorAll('[aria-label="Public reasoning"]');
  const thought = thoughts[thoughts.length - 1];
  const gap = (node) => Math.round(node.scrollHeight - node.scrollTop - node.clientHeight);
  return {
    viewportTop: Math.round(viewport.scrollTop),
    viewportGap: gap(viewport),
    thoughtTop: Math.round(thought.scrollTop),
    thoughtGap: gap(thought),
    thoughtHeight: thought.scrollHeight,
    away: window.__scroll.reading.away,
    streamed: window.__scroll.streamedChars(),
  };
}

function startFrameMeter() {
  const intervals = [];
  let work = 0;
  let last = performance.now();
  let active = true;
  const observer = new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) work += entry.duration;
  });
  observer.observe({ type: "longtask", buffered: false });
  const loop = (now) => {
    intervals.push(now - last);
    last = now;
    if (active) requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__meter = () => {
    active = false;
    observer.disconnect();
    const sorted = [...intervals].sort((a, b) => a - b);
    const pick = (q) => Math.round(sorted[Math.floor(q * (sorted.length - 1))] ?? 0);
    return {
      frames: intervals.length,
      p50: pick(0.5),
      p95: pick(0.95),
      max: pick(1),
      over50: intervals.filter((value) => value > 50).length,
      longTaskMs: Math.round(work),
    };
  };
}

async function wheelOver(page, selector, deltaY, times) {
  const box = await page.locator(selector).last().boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  for (let index = 0; index < times; index++) {
    await page.mouse.wheel(0, deltaY);
    await sleep(40);
  }
}

async function scenario(browser, reducedMotion, name, act) {
  const context = await browser.newContext({ reducedMotion, viewport: { width: 1000, height: 800 } });
  const page = await context.newPage();
  await page.goto(`${origin}/smoke-coding-scroll.html`);
  await page.waitForFunction(() => window.__scroll?.ready);
  await page.evaluate((options) => window.__scroll.start(options), delivery);
  await page.waitForFunction(
    () => {
      const node = [...document.querySelectorAll('[aria-label="Public reasoning"]')].at(-1);
      return node && node.scrollHeight > node.clientHeight * 3;
    },
    null,
    { timeout: 20000 },
  );
  const result = { name, reducedMotion, ...(await act(page)) };
  await page.evaluate(() => window.__scroll.stop());
  await context.close();
  return result;
}

const THOUGHT = '[aria-label="Public reasoning"]';
const VIEWPORT = '[data-testid="coding-transcript"]';

async function settleAndWatch(page) {
  await sleep(300);
  const before = await page.evaluate(geometry);
  await sleep(1200);
  const after = await page.evaluate(geometry);
  return { before, after };
}

const scenarios = {
  // Wheel up inside the live thought: the thought must stop pinning its tail.
  async thoughtWheel(page) {
    await wheelOver(page, THOUGHT, -120, 4);
    const { before, after } = await settleAndWatch(page);
    const violations = [];
    if (after.thoughtGap < 100) violations.push("thought snapped back to its tail");
    if (Math.abs(after.thoughtTop - before.thoughtTop) > 2) violations.push("thought moved while reading");
    if (after.streamed <= before.streamed) violations.push("stream did not advance");
    return { before, after, violations };
  },
  // Thought scrolled to its own top: the next upward wheel continues into the transcript.
  async thoughtBoundary(page) {
    await wheelOver(page, THOUGHT, -120, 1);
    await sleep(200);
    const start = await page.evaluate(geometry);
    await page.mouse.wheel(0, -start.thoughtTop);
    await sleep(300);
    const top = await page.evaluate(geometry);
    if (top.thoughtTop > 2 || top.viewportTop !== start.viewportTop)
      return { start, top, violations: ["wheel did not land exactly on the thought's top"] };
    // A new wheel gesture once the thought is at its top.
    await sleep(800);
    await wheelOver(page, THOUGHT, -120, 3);
    const { before, after } = await settleAndWatch(page);
    const violations = [];
    if (after.thoughtTop > 2) violations.push("thought left its top");
    if (top.viewportTop - after.viewportTop < 200)
      violations.push("transcript did not scroll up from the nested boundary");
    if (!after.away) violations.push("transcript still following");
    if (Math.abs(after.viewportTop - before.viewportTop) > 2) violations.push("transcript moved while reading");
    return { top, before, after, violations };
  },
  // Wheel up outside the thought: the transcript leaves the tail and stays put.
  async transcriptWheel(page) {
    await page.mouse.move(60, 400);
    for (let index = 0; index < 4; index++) {
      await page.mouse.wheel(0, -60);
      await sleep(40);
    }
    const { before, after } = await settleAndWatch(page);
    const violations = [];
    if (!after.away) violations.push("transcript still following");
    if (after.viewportGap < 100) violations.push("transcript snapped back to its tail");
    if (Math.abs(after.viewportTop - before.viewportTop) > 2) violations.push("transcript moved while reading");
    return { before, after, violations };
  },
  // Trackpad-sized steps that stay inside the bottom slop still leave the tail.
  async slopWheel(page) {
    await page.mouse.move(60, 200);
    for (let index = 0; index < 4; index++) {
      await page.mouse.wheel(0, -8);
      await sleep(30);
    }
    const { before, after } = await settleAndWatch(page);
    const violations = [];
    if (!after.away) violations.push("transcript still following");
    if (after.viewportGap < 16) violations.push("transcript snapped back to its tail");
    return { before, after, violations };
  },
  // Keyboard reading inside the focused thought.
  async thoughtKeys(page) {
    await page.locator(THOUGHT).last().focus();
    for (let index = 0; index < 6; index++) await page.keyboard.press("ArrowUp");
    const { before, after } = await settleAndWatch(page);
    const violations = [];
    if (!after.away) violations.push("transcript still following");
    if (after.thoughtGap < 100) violations.push("thought snapped back to its tail");
    if (Math.abs(after.thoughtTop - before.thoughtTop) > 2) violations.push("thought moved while reading");
    return { before, after, violations };
  },
  // After reading, Jump to latest resumes following the transcript and the thought.
  async jumpRestores(page) {
    await wheelOver(page, THOUGHT, -120, 4);
    await page.mouse.move(60, 400);
    await page.mouse.wheel(0, -300);
    await sleep(300);
    const reading = await page.evaluate(geometry);
    await page.getByRole("button", { name: "Jump to latest" }).click();
    await sleep(800);
    const after = await page.evaluate(geometry);
    const violations = [];
    if (!reading.away) violations.push("never left following");
    if (after.away) violations.push("still away after jump");
    if (after.viewportGap > 4) violations.push("transcript not at latest after jump");
    if (after.thoughtGap > 4) violations.push("thought not at latest after jump");
    return { reading, after, violations };
  },
  // Frame cost of a long live thought while following.
  async frameCost(page) {
    await page.evaluate(startFrameMeter);
    await sleep(3000);
    const following = await page.evaluate(() => window.__meter());
    await wheelOver(page, THOUGHT, -120, 3);
    await page.evaluate(startFrameMeter);
    await sleep(3000);
    const reading = await page.evaluate(() => window.__meter());
    const state = await page.evaluate(geometry);
    return { following, reading, state, violations: [] };
  },
};

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM,
  headless: true,
});
const only = process.env.ONLY?.split(",");
let failed = false;
for (const reducedMotion of ["no-preference", "reduce"])
  for (const [name, act] of Object.entries(scenarios)) {
    if (only && !only.includes(name)) continue;
    const result = await scenario(browser, reducedMotion, name, act);
    if (result.violations.length) failed = true;
    console.log(JSON.stringify(result));
  }
await browser.close();
process.exit(failed ? 1 : 0);
