// Drives studio/frontend/smoke-coding-transcript.html on a running Vite server:
//   PLAYWRIGHT_CORE=/path/to/playwright-core CHROMIUM=/path/to/chrome \
//   node tests/studio/playwright_coding_transcript.mjs http://127.0.0.1:5199 [out-dir]
// Prints per-motion-mode results as JSON and exits non-zero on a failed check.
// TOOL_MOTION=<dir> [RUNS=5] [BURST=30] measures tool-row motion instead (see below).
import { createRequire } from "node:module";
import { mkdirSync, writeFileSync } from "node:fs";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE ?? "playwright-core");
const origin = process.argv[2] ?? "http://127.0.0.1:5199";
const out = process.argv[3] ?? "/tmp/coding-transcript-smoke";
// Native text arrives in bursts when several deltas share one read or a render runs long.
const delivery = { chunk: Number(process.env.CHUNK ?? 240), gap: Number(process.env.GAP ?? 110) };
mkdirSync(out, { recursive: true });

const EARLIER_REPLY = "text:run:1:1:0";
const FINAL_REPLY = "text:run:1:1:8";
const TRANSCRIPT = '[data-testid="coding-transcript"]';

function sampler() {
  const stats = {
    frames: 0,
    fadedText: 0,
    hiddenBeforeVisible: 0,
    example: null,
    maxSettledGap: 0,
    maxDrop: 0,
    jumps: [],
    motion: 0,
    textAnimations: 0,
    arrivals: 0,
  };
  const offsets = new Map();
  const screen = new Map();
  let lastHeight = -1;
  let wasFollowing = true;
  // Opacity multiplies down the tree; a folding container fades on purpose.
  const shown = (element, root) => {
    let value = 1;
    for (let node = element; node && node !== root.parentElement; node = node.parentElement) {
      if (node.classList.contains("coding-fold")) return null;
      value *= Number(getComputedStyle(node).opacity);
    }
    return value;
  };
  const ownText = (element) =>
    [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
  function frame() {
    const root = document.querySelector('[data-testid="coding-transcript"]');
    if (!root) return;
    stats.frames++;
    for (const markdown of root.querySelectorAll('[aria-label="Public reasoning"], [data-reading-key^="row:text:"]')) {
      const blocks = [];
      for (const block of markdown.querySelectorAll("li, p, h1, h2, h3, h4, pre")) {
        if (block.querySelector("li, p") || !block.textContent.trim()) continue;
        const values = [block, ...block.querySelectorAll("*")]
          .filter(ownText)
          .map((element) => shown(element, markdown))
          .filter((value) => value !== null);
        if (!values.length) continue;
        if (values.some((value) => value < 0.95)) stats.fadedText++;
        blocks.push({ text: block.textContent.trim(), hidden: Math.max(...values) < 0.05, shown: Math.min(...values) > 0.95 });
      }
      const firstHidden = blocks.findIndex((block) => block.hidden);
      if (firstHidden >= 0 && blocks.slice(firstHidden + 1).some((block) => block.shown)) {
        stats.hiddenBeforeVisible++;
        stats.example ??= blocks[firstHidden].text.slice(0, 60);
      }
    }
    // The reader follows one frame after growth; only a settled frame can show lost following.
    const gap = root.scrollHeight - root.scrollTop - root.clientHeight;
    const grew = root.scrollHeight !== lastHeight;
    if (!grew) stats.maxSettledGap = Math.max(stats.maxSettledGap, gap);
    lastHeight = root.scrollHeight;
    // While following an append-only stream, nothing on screen may drop far in one frame.
    const viewTop = root.getBoundingClientRect().top;
    for (const block of root.firstElementChild.querySelectorAll(":scope > [data-reading-key]")) {
      const top = Math.round(block.getBoundingClientRect().top - viewTop);
      const prior = screen.get(block.dataset.readingKey);
      if (wasFollowing && prior !== undefined && top > prior && top < root.clientHeight)
        stats.maxDrop = Math.max(stats.maxDrop, top - prior);
      screen.set(block.dataset.readingKey, top);
    }
    wasFollowing = gap <= 48 || grew;
    const contentTop = root.firstElementChild.getBoundingClientRect().top;
    const seen = new Set();
    for (const row of root.querySelectorAll('[data-testid="coding-activity-group"] [data-reading-key]')) {
      if (row.getAnimations({ subtree: true }).some((animation) => animation.playState === "running")) continue;
      const top = Math.round(row.getBoundingClientRect().top - contentTop);
      seen.add(row.dataset.readingKey);
      const prior = offsets.get(row.dataset.readingKey);
      // A fold above glides settled rows a few px per frame; a jump moves them at once.
      if (prior !== undefined && Math.abs(prior - top) > 48 && stats.jumps.length < 8)
        stats.jumps.push({ key: row.dataset.readingKey, from: prior, to: top });
      offsets.set(row.dataset.readingKey, top);
    }
    for (const key of offsets.keys()) if (!seen.has(key)) offsets.delete(key);
    const running = document.getAnimations().filter((animation) =>
      animation.playState === "running" &&
      Number(animation.effect?.getComputedTiming().duration ?? 0) > 1,
    );
    stats.motion = Math.max(stats.motion, running.filter((animation) => /^coding-(arrive|rail|fold)/.test(animation.animationName ?? "")).length);
    stats.textAnimations = Math.max(stats.textAnimations, running.filter((animation) => /^sd-/.test(animation.animationName ?? "")).length);
    stats.arrivals = Math.max(stats.arrivals, root.querySelectorAll(".coding-arrive").length);
  }
  let active = true;
  const loop = () => {
    if (!active) return;
    frame();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__stop = () => {
    active = false;
    return stats;
  };
}

// Per-animation motion: frame intervals while each coding animation is in its
// active phase, and how blocks move between frames. A block may only move when
// something before it in the document changed size (fold, arrival, growth); its
// screen position may also move by the reader's scroll (tail following, or the
// clamp when a fold shrinks the page under a reader at the bottom). Anything
// else is unintended movement.
function motionProbe() {
  const root = document.querySelector('[data-testid="coding-transcript"]');
  const content = root.firstElementChild;
  const NAME = /^coding-(arrive-grow|rail-draw|arrive-content|fold)$/;
  const frameTimes = [];
  const records = new Map();
  const loaf = [];
  const observer = new PerformanceObserver((list) => {
    for (const entry of list.getEntries())
      loaf.push({
        start: entry.startTime,
        duration: entry.duration,
        styleAndLayout: entry.styleAndLayoutStart ? entry.startTime + entry.duration - entry.styleAndLayoutStart : 0,
      });
  });
  try { observer.observe({ type: "long-animation-frame" }); } catch {}
  const kindOf = (animation) => {
    const target = animation.effect?.target;
    const name = animation.animationName;
    if (name === "coding-fold")
      return target?.parentElement?.dataset.testid === "coding-activity-group" ? "group-close" : "report-close";
    const slot = target?.closest(".coding-arrive, [data-rail-continue]");
    const header = slot?.querySelector(":scope > button[aria-controls]");
    if (target?.matches?.("[data-rail-continue]")) return "row-arrival";
    return header ? "group-arrival" : "row-arrival";
  };
  const RANK = { fold: 0, arrival: 1, growth: 2 };
  const events = [];
  const displacement = { follow: 0, foldClamp: 0, explained: { fold: 0, arrival: 0, growth: 0 }, unintended: [], unintendedScroll: [], maxUnintended: 0 };
  let prior = new Map();
  let lastScroll = root.scrollTop;
  let lastHeight = root.scrollHeight;
  let grewRecently = 0;
  let active = true;
  let wasAnimating = false;
  const tracked = () => [...content.querySelectorAll('[data-reading-key], [data-testid="coding-activity-group"] > [id]')];
  function frame(now) {
    frameTimes.push(now);
    const index = frameTimes.length - 1;
    let animating = false;
    for (const animation of document.getAnimations()) {
      if (!NAME.test(animation.animationName ?? "")) continue;
      const timing = animation.effect.getComputedTiming();
      const local = timing.localTime ?? 0;
      const live = animation.playState === "running" && local >= timing.delay && local <= timing.delay + timing.activeDuration;
      let record = records.get(animation);
      if (!record) {
        record = { name: animation.animationName, kind: kindOf(animation), duration: timing.activeDuration, frames: [] };
        records.set(animation, record);
      }
      if (live) {
        record.frames.push(index);
        animating = true;
      }
    }
    if (animating !== wasAnimating) performance.mark(animating ? "tm:animating" : "tm:still");
    wasAnimating = animating;

    const contentTop = content.getBoundingClientRect().top;
    const viewHeight = root.clientHeight;
    const scroll = root.scrollTop;
    const height = root.scrollHeight;
    const dScroll = scroll - lastScroll;
    if (height > lastHeight) grewRecently = 2;
    const current = new Map();
    const causes = [];
    for (const element of tracked()) {
      const rect = element.getBoundingClientRect();
      const box = { top: rect.top - contentTop, height: rect.height, view: rect.top - root.getBoundingClientRect().top };
      current.set(element, box);
      const before = prior.get(element);
      const folding = element.classList.contains("coding-fold");
      const arriving = element.classList.contains("coding-arrive");
      if (!before || Math.abs(before.height - box.height) > 0.5 || folding || arriving)
        causes.push({ element, kind: folding || element.closest(".coding-fold") ? "fold" : arriving || !before ? "arrival" : "growth" });
    }
    // A removed fold or row changes its parent's height, which is tracked above.
    for (const [element, box] of current) {
      const before = prior.get(element);
      if (!before) continue;
      const moved = box.top - before.top;
      if (Math.abs(moved) <= 0.5) continue;
      // The most specific cause: a fold or arrival inside a group, not the group's own growth.
      const cause = causes.filter(({ element: other }) =>
        other !== element && !other.contains(element) && !element.contains(other) &&
        other.compareDocumentPosition(element) & Node.DOCUMENT_POSITION_FOLLOWING)
        .sort((a, b) => RANK[a.kind] - RANK[b.kind])[0];
      if (cause) displacement.explained[cause.kind] = Math.max(displacement.explained[cause.kind], Math.abs(moved));
      else {
        displacement.maxUnintended = Math.max(displacement.maxUnintended, Math.abs(moved));
        if (displacement.unintended.length < 8)
          displacement.unintended.push({ key: element.dataset.readingKey ?? element.id, moved: Math.round(moved), visible: box.view < viewHeight && box.view + box.height > 0 });
      }
    }
    if (Math.abs(dScroll) > 0.5) {
      const atBottom = height - scroll - viewHeight <= 1;
      if (dScroll > 0 && grewRecently) displacement.follow = Math.max(displacement.follow, dScroll);
      else if (dScroll < 0 && height < lastHeight && atBottom) displacement.foldClamp = Math.max(displacement.foldClamp, -dScroll);
      else if (displacement.unintendedScroll.length < 8) displacement.unintendedScroll.push(Math.round(dScroll));
    }
    if (Math.abs(dScroll) > 12 || (index && now - frameTimes[index - 1] > 25))
      events.push({
        t: Math.round(now - frameTimes[0]),
        dt: index ? Number((now - frameTimes[index - 1]).toFixed(1)) : 0,
        dScroll: Math.round(dScroll),
        dHeight: Math.round(height - lastHeight),
        gap: Math.round(height - scroll - viewHeight),
        grew: [...current].filter(([element, box]) => !prior.get(element) || Math.abs(prior.get(element).height - box.height) > 8)
          .map(([element, box]) => `${element.dataset.readingKey ?? element.id}${prior.get(element) ? "" : " (new)"} ${Math.round(box.height - (prior.get(element)?.height ?? 0))}`)
          .slice(0, 6),
        running: [...records.entries()].filter(([, record]) => record.frames.at(-1) === index).map(([, record]) => `${record.kind}/${record.name}`),
      });
    if (grewRecently) grewRecently--;
    prior = current;
    lastScroll = scroll;
    lastHeight = height;
  }
  const loop = (now) => {
    if (!active) return;
    frame(now);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__stopMotion = () => {
    active = false;
    observer.disconnect();
    const intervals = (indexes) => {
      const out = [];
      if (!indexes.length) return out;
      // The frame that ends an animation closes its last interval.
      const last = Math.min(indexes.at(-1) + 1, frameTimes.length - 1);
      for (let i = indexes[0] + 1; i <= last; i++) out.push(frameTimes[i] - frameTimes[i - 1]);
      return out;
    };
    const animations = [...records.values()].map((record) => ({ name: record.name, kind: record.kind, duration: record.duration, intervals: intervals(record.frames), frames: record.frames.length }));
    const animatedFrames = new Set(animations.length ? [...records.values()].flatMap((record) => record.frames) : []);
    const animatedIntervals = [...animatedFrames].filter((index) => index > 0).map((index) => frameTimes[index] - frameTimes[index - 1]);
    const all = frameTimes.slice(1).map((time, index) => time - frameTimes[index]);
    return { animations, animatedIntervals, all, displacement, loaf, events };
  };
}

const quantile = (values, q) => {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1)];
};
const intervalStats = (values) => ({
  intervals: values.length,
  median: values.length ? Number(quantile(values, 0.5).toFixed(1)) : null,
  p95: values.length ? Number(quantile(values, 0.95).toFixed(1)) : null,
  max: values.length ? Number(Math.max(...values).toFixed(1)) : null,
  over33: values.filter((value) => value > 33).length,
  over50: values.filter((value) => value > 50).length,
});

async function toolMotion(browser, motion, { burst = null, calls = 4, trace = null, video = null } = {}) {
  const context = await browser.newContext({
    viewport: { width: 960, height: 720 },
    deviceScaleFactor: 1,
    reducedMotion: motion === "reduced" ? "reduce" : "no-preference",
    ...(video ? { recordVideo: { dir: video, size: { width: 960, height: 720 } } } : {}),
  });
  const opened = Date.now();
  const page = await open(context, motion);
  const cdp = await context.newCDPSession(page);
  await cdp.send("Performance.enable");
  // Idle refresh: the rate the browser produces frames with nothing to do.
  const idle = await page.evaluate(() => new Promise((resolve) => {
    const times = [];
    const step = (now) => (times.push(now), times.length < 61 ? requestAnimationFrame(step) : resolve(times.slice(1).map((time, i) => time - times[i])));
    requestAnimationFrame(step);
  }));
  const metric = async () => Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map(({ name, value }) => [name, value]));
  if (trace) await browser.startTracing(page, { path: trace, categories: ["devtools.timeline", "blink.user_timing"] });
  const before = await metric();
  await page.evaluate(motionProbe);
  const started = Date.now();
  await page.evaluate((options) => window.__coding.play(options), { ...delivery, burst, calls });
  // Long enough for the slowest fold (600ms) to finish.
  await page.waitForTimeout(900);
  const ended = Date.now();
  const probe = await page.evaluate(() => window.__stopMotion());
  const after = await metric();
  if (trace) await browser.stopTracing();
  const box = await page.locator(TRANSCRIPT).boundingBox();
  // Focus and input survive the burst: a settled header still toggles from the keyboard.
  const header = page.locator('[data-testid="coding-activity-group"] button[aria-controls]').first();
  await header.focus();
  await page.keyboard.press("Enter");
  const input = { expanded: await header.getAttribute("aria-expanded"), focused: await header.evaluate((node) => node === document.activeElement) };
  const videoPath = video ? await page.video().path() : null;
  await context.close();

  const kinds = {};
  for (const animation of probe.animations) {
    const kind = (kinds[`${animation.kind}/${animation.name}`] ??= { count: 0, intervals: [] });
    kind.count++;
    kind.intervals.push(...animation.intervals);
  }
  const delta = (name) => Number(((after[name] ?? 0) - (before[name] ?? 0)).toFixed(4));
  return {
    motion,
    burst,
    calls,
    idle: intervalStats(idle),
    whole: intervalStats(probe.all),
    animated: intervalStats(probe.animatedIntervals),
    perAnimation: Object.fromEntries(Object.entries(kinds).map(([key, { count, intervals }]) => [key, { animations: count, ...intervalStats(intervals) }])),
    displacement: probe.displacement,
    events: probe.events,
    longFrames: probe.loaf.map(({ duration, styleAndLayout }) => ({ duration: Math.round(duration), styleAndLayout: Math.round(styleAndLayout) })),
    layout: { count: delta("LayoutCount"), ms: Math.round(delta("LayoutDuration") * 1000), styleCount: delta("RecalcStyleCount"), styleMs: Math.round(delta("RecalcStyleDuration") * 1000), scriptMs: Math.round(delta("ScriptDuration") * 1000) },
    input,
    clip: videoPath ? { path: videoPath, start: (started - opened) / 1000, end: (ended - opened) / 1000, box } : null,
  };
}

const copyOwners = (page) =>
  page.evaluate(() =>
    [...document.querySelectorAll('button[aria-label="Copy reply"]')].map(
      (button) => button.closest("[data-native-entry]")?.dataset.nativeEntry ?? null,
    ),
  );
const followGap = (page) =>
  page.evaluate((selector) => {
    const root = document.querySelector(selector);
    return root.scrollHeight - root.scrollTop - root.clientHeight;
  }, TRANSCRIPT);
const frames = (page, count = 3) =>
  page.evaluate(
    (count) => new Promise((resolve) => {
      const step = (left) => (left ? requestAnimationFrame(() => step(left - 1)) : resolve());
      step(count);
    }),
    count,
  );

async function open(context, motion) {
  const page = await context.newPage();
  await page.goto(`${origin}/smoke-coding-transcript.html`);
  await page.waitForFunction(() => window.__coding?.ready);
  if (motion === "studio-reduced")
    await page.evaluate(() => document.documentElement.classList.add("force-reduced-motion"));
  // Settings > Reduce motion: Off overrides the OS preference.
  if (motion === "forced-motion")
    await page.evaluate(() => document.documentElement.classList.add("force-motion"));
  return page;
}

async function scenario(browser, motion) {
  const context = await browser.newContext({
    viewport: { width: 960, height: 720 },
    reducedMotion: motion === "os-reduced" || motion === "forced-motion" ? "reduce" : "no-preference",
  });
  const result = { motion };
  const page = await open(context, motion);
  await page.evaluate(sampler);
  await page.evaluate(motionProbe);
  await page.evaluate((delivery) => window.__coding.play(delivery), delivery);
  await page.waitForTimeout(400);
  result.live = await page.evaluate(() => window.__stop());
  const probe = await page.evaluate(() => window.__stopMotion());
  result.movement = { ...probe.displacement, animations: probe.animations.length };
  await page.screenshot({ path: `${out}/${motion}-end.png` });
  result.copies = await copyOwners(page);

  result.access = await page.evaluate((selector) => {
    const root = document.querySelector(selector);
    const problems = [];
    for (const button of root.querySelectorAll("button"))
      if (!(button.getAttribute("aria-label") ?? button.textContent.trim()))
        problems.push(`unnamed button ${button.outerHTML.slice(0, 80)}`);
    for (const control of root.querySelectorAll("[aria-controls]")) {
      const target = document.getElementById(control.getAttribute("aria-controls"));
      const expanded = control.getAttribute("aria-expanded") === "true";
      if (expanded !== Boolean(target && !target.inert))
        problems.push(`aria-expanded=${expanded} but content ${target ? "present" : "absent"}`);
    }
    return problems;
  }, TRANSCRIPT);

  const groups = page.locator('[data-testid="coding-activity-group"]');
  const header = groups.first().locator("button[aria-controls]").first();
  await header.focus();
  await page.keyboard.press("Enter");
  const opened = { expanded: await header.getAttribute("aria-expanded"), rows: await groups.first().locator('[data-testid="coding-tool-row"]').count() };
  await page.keyboard.press("Enter");
  await page.waitForTimeout(400);
  result.keyboard = {
    opened,
    closed: { expanded: await header.getAttribute("aria-expanded"), rows: await groups.first().locator('[data-testid="coding-tool-row"]').count() },
    focused: await header.evaluate((node) => node === document.activeElement),
  };

  // Ordinary tool output takes its own wheel; the transcript keeps following.
  await groups.nth(1).locator("button[aria-controls]").first().click();
  const logRow = page.locator('[data-invocation-id="inv-6"] button[aria-controls]');
  await logRow.click();
  await page.evaluate((selector) => {
    const root = document.querySelector(selector);
    root.scrollTop = root.scrollHeight;
  }, TRANSCRIPT);
  await frames(page);
  const output = page.locator('[data-invocation-id="inv-6"] pre[aria-label="Tool output"]');
  const point = await output.evaluate((pre, selector) => {
    pre.scrollTop = 200;
    const view = document.querySelector(selector).getBoundingClientRect();
    const box = pre.getBoundingClientRect();
    const top = Math.max(box.top, view.top);
    const bottom = Math.min(box.bottom, view.bottom);
    return bottom - top > 20 ? { x: box.left + 40, y: (top + bottom) / 2 } : null;
  }, TRANSCRIPT);
  result.toolWheel = { visible: Boolean(point) };
  if (point) {
    await page.mouse.move(point.x, point.y);
    await page.mouse.wheel(0, -120);
    await page.waitForTimeout(200);
    result.toolWheel.outputScrolled = await output.evaluate((pre) => pre.scrollTop < 200);
    await page.evaluate(() => window.__coding.append("Appended after reading tool output."));
    await frames(page);
    result.toolWheel.gapAfterAppend = await followGap(page);
    // The same gesture over the transcript itself is reading up: following stops.
    const view = await page.locator(TRANSCRIPT).boundingBox();
    await page.mouse.move(view.x + view.width - 10, view.y + view.height / 2);
    await page.mouse.wheel(0, -120);
    await page.waitForTimeout(200);
    await page.evaluate(() => window.__coding.append("Appended while reading up."));
    await frames(page);
    result.toolWheel.gapAfterReadingUp = await followGap(page);
  }

  // Closed report content is released, not held by the fold.
  await page.mouse.move(5, 5);
  await page.evaluate(() => {
    window.__folded = new WeakRef(document.querySelector('[data-invocation-id="inv-6"] pre').closest("[id]"));
  });
  await logRow.click();
  await page.waitForTimeout(500);
  result.released = await page.evaluate(async () => {
    for (let round = 0; round < 3; round++) {
      globalThis.gc();
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    return window.__folded.deref() === undefined;
  });

  // Focus inside a group that settles moves to its header, not to the page.
  const focusPage = await open(context, motion);
  await focusPage.evaluate((delivery) => window.__coding.play({ ...delivery, until: "more" }), delivery);
  const settling = focusPage.locator('[data-testid="coding-activity-group"]').nth(1);
  await settling.locator('[data-testid="coding-tool-row"] button').first().focus();
  await focusPage.evaluate(() => window.__coding.play());
  await focusPage.waitForTimeout(500);
  result.focus = await settling.evaluate((group) => ({
    folded: group.querySelector("button[aria-controls]").getAttribute("aria-expanded") === "false",
    onHeader: document.activeElement === group.querySelector("button[aria-controls]"),
    onBody: document.activeElement === document.body,
  }));

  // A reconnect remounts a reply that is still streaming: nothing replays.
  const activePage = await open(context, motion);
  await activePage.evaluate((delivery) => window.__coding.play({ ...delivery, until: "final" }), delivery);
  await activePage.waitForTimeout(300);
  // Sampled from the new mount; a replayed fade or arrival still runs then.
  await activePage.evaluate(() => window.__coding.remount(false));
  await activePage.evaluate(sampler);
  await activePage.waitForTimeout(500);
  result.activeRemount = await activePage.evaluate(() => window.__stop());
  result.activeRemount.live = await activePage.evaluate((entry) => document.querySelector(`[data-native-entry="${entry}"]`)?.closest("[data-live]") !== null, FINAL_REPLY);
  await activePage.screenshot({ path: `${out}/${motion}-active-remount.png` });

  const stopped = await open(context, motion);
  await stopped.evaluate(() => window.__coding.play({ final: false, chunk: 400, gap: 0 }));
  await stopped.waitForTimeout(300);
  result.stoppedCopies = await copyOwners(stopped);

  result.replay = {};
  for (const fresh of [false, true]) {
    await stopped.evaluate((fresh) => window.__coding.remount(fresh), fresh);
    await stopped.evaluate(sampler);
    await stopped.waitForTimeout(500);
    result.replay[fresh ? "reopened" : "remounted"] = await stopped.evaluate(() => window.__stop());
  }
  await context.close();
  return result;
}

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM, args: ["--js-flags=--expose-gc"] });

// TOOL_MOTION=<dir> measures tool-row motion instead of the smoke checks:
// RUNS repetitions per motion mode at the script's pace, as a BURST of 4 calls
// and as a burst of CALLS (a tall group to fold), then one traced pass and one
// recorded pass of the long burst (both perturb timing, so kept apart).
if (process.env.TOOL_MOTION) {
  const dir = process.env.TOOL_MOTION;
  mkdirSync(dir, { recursive: true });
  const runs = Number(process.env.RUNS ?? 5);
  const burst = Number(process.env.BURST ?? 30);
  const calls = Number(process.env.CALLS ?? 16);
  const paces = [{ burst: null, calls: 4 }, { burst, calls: 4 }, { burst, calls }];
  const report = { delivery, runs, paces, viewport: "960x720@1x", browser: browser.version(), measured: [], traced: [], clips: [] };
  for (const motion of ["normal", "reduced"]) {
    for (const pace of paces)
      for (let run = 0; run < runs; run++) report.measured.push({ run, ...(await toolMotion(browser, motion, pace)) });
    report.traced.push({ ...(await toolMotion(browser, motion, { burst, calls, trace: `${dir}/${motion}-trace.json` })), trace: `${motion}-trace.json` });
    report.clips.push(await toolMotion(browser, motion, { burst, calls, video: `${dir}/video` }));
  }
  await browser.close();
  writeFileSync(`${dir}/measurements.json`, JSON.stringify(report, null, 2));
  const failures = [];
  for (const result of report.measured) {
    const { motion, displacement, animated, input } = result;
    const fail = (message) => failures.push(`${motion} ${result.burst ? `burst of ${result.calls}` : "paced"} run ${result.run}: ${message}`);
    if (displacement.unintended.length || displacement.unintendedScroll.length) fail(`unintended movement ${JSON.stringify(displacement)}`);
    if (motion === "reduced" && animated.intervals) fail(`${animated.intervals} animated frames under reduced motion`);
    if (motion === "normal" && !animated.intervals) fail("no tool animation ran");
    // A fold's speed follows its height; even a long burst's group glides.
    if (motion === "normal" && displacement.foldClamp > 50) fail(`a fold moved the followed page ${displacement.foldClamp}px in one frame`);
    if (input.expanded !== "true" || !input.focused) fail(`header input after burst ${JSON.stringify(input)}`);
  }
  console.log(JSON.stringify({ failures }, null, 2));
  process.exit(failures.length ? 1 : 0);
}

const results = [];
for (const motion of ["regular", "os-reduced", "studio-reduced", "forced-motion"])
  results.push(await scenario(browser, motion));
await browser.close();

const failures = [];
const same = (actual, expected) => JSON.stringify(actual) === JSON.stringify(expected);
for (const result of results) {
  const { motion, live } = result;
  const fail = (message) => failures.push(`${motion}: ${message}`);
  const moving = motion === "regular" || motion === "forced-motion";
  for (const problem of result.access) fail(problem);
  if (live.fadedText || live.textAnimations) fail(`streamed text faded in ${live.fadedText} block-frames, ${live.textAnimations} text animations`);
  if (live.hiddenBeforeVisible) fail(`text hidden while later text shows (${live.hiddenBeforeVisible} frames: ${live.example})`);
  if (live.jumps.length) fail(`settled activity rows jumped ${JSON.stringify(live.jumps)}`);
  if (live.maxSettledGap > 1) fail(`lost the tail by ${live.maxSettledGap}px`);
  // Reduced motion folds at once by design; with motion, a fold glides in small steps.
  if (moving && live.maxDrop > 48) fail(`followed content dropped ${live.maxDrop}px in one frame`);
  if (moving && !live.motion) fail("no reveal or fold animation ran");
  const movement = result.movement;
  if (movement.unintended.length || movement.unintendedScroll.length)
    fail(`blocks moved with nothing above them changing ${JSON.stringify(movement)}`);
  if (!moving && live.motion) fail(`${live.motion} reveal/fold animations ran`);
  if (!same(result.copies, [EARLIER_REPLY, FINAL_REPLY])) fail(`Copy owned by ${JSON.stringify(result.copies)}`);
  if (!same(result.stoppedCopies, [EARLIER_REPLY])) fail(`stopped turn Copy owned by ${JSON.stringify(result.stoppedCopies)}`);
  const { opened, closed, focused } = result.keyboard;
  if (opened.expanded !== "true" || !opened.rows || closed.expanded !== "false" || closed.rows || !focused)
    fail(`keyboard disclosure ${JSON.stringify(result.keyboard)}`);
  const wheel = result.toolWheel;
  if (!wheel.visible) fail("tool output was not on screen for the wheel check");
  else {
    if (!wheel.outputScrolled) fail("wheel over tool output did not scroll it");
    if (wheel.gapAfterAppend > 1) fail(`wheel over tool output stopped following (gap ${wheel.gapAfterAppend}px)`);
    if (wheel.gapAfterReadingUp <= 48) fail(`reading up the transcript kept following (gap ${wheel.gapAfterReadingUp}px)`);
  }
  if (!result.released) fail("a folded report stayed reachable after closing");
  if (!result.focus.folded || !result.focus.onHeader) fail(`focus after an automatic fold ${JSON.stringify(result.focus)}`);
  const remount = result.activeRemount;
  if (!remount.live) fail("active remount happened after the reply settled");
  if (remount.fadedText || remount.textAnimations || remount.arrivals || remount.motion)
    fail(`active remount replayed ${JSON.stringify({ faded: remount.fadedText, text: remount.textAnimations, arrivals: remount.arrivals, motion: remount.motion })}`);
  for (const [kind, stats] of Object.entries(result.replay))
    if (stats.arrivals || stats.motion) fail(`${kind} replayed ${stats.arrivals} arrivals, ${stats.motion} animations`);
}
console.log(JSON.stringify({ results, failures }, null, 2));
process.exit(failures.length ? 1 : 0);
