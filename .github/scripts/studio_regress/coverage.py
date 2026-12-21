"""Surface inventory + safe click-all crawl, and the coverage number.

The crawl is a Journey ("crawl") with one frozen step per route. On the BEFORE side each
route step discovers its interactive controls (role + accessible name, via the same
CONTROL_KEY_JS the click recorder uses) and writes them to <root>/<side>/crawl_manifest/<route>.json; the
AFTER side replays exactly that list, so a control gone on AFTER is recorded missing (and
shows as a facts delta), never silently dropped. Each safe control is clicked, the outcome
recorded (url change / dialog / menu / popover opened), then Escape + route restore.
Overlays that opened get an extra screenshot (`_extra_png`), diffed like step PNGs.

Coverage = |exercised ∩ inventory| / |inventory|, overall and per route, where exercised =
controls the crawl clicked OK ∪ controls any journey clicked (facts["_clicked"]).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from studio_regress import fixture
from studio_regress.contract import Journey, Step, StepUnreachable

ROUTES = (
    "/chat",
    "/hub",
    "/projects",
    "/images",
    "/video",
    "/audio",
    "/studio",
    "/export",
    "/data-recipes",
    "/api-monitor",
    "/settings",
)
# Never clicked by the crawl (irreversible, long-running, or leaves the app). Exercised only
# inside their own journeys.
DENY = re.compile(
    r"(?i)\b(delete|remove|shutdown|shut down|log ?out|sign ?out|uninstall|reset|clear|revoke|"
    r"stop|cancel|update|install|download|upload|start|train|export|send|dictate|record|"
    r"connect|apply|save|restart|reload models|create token|new chat|new project|import|"
    r"purge|wipe|discard|close sidebar|resize or collapse)\b"
)
MAX_PER_ROUTE = 80
# Regions fed by live external data (HF trending / search) or wall-clock state: masked in
# pixels, hidden from DOM text, and their controls left out of the inventory.
VOLATILE = {
    # The stat pills' row as a whole: the pills change width with their numbers and shift the
    # transfer-mode toggles beside them, so masking pill by pill still leaves a diff.
    "/hub": (
        ".hub-stat-pill",
        "*:has(> .hub-stat-pill)",
        "section[class*='group/carousel']",
        "[aria-label^='Get ']",
        "[aria-label^='More options for ']",
        "table tbody",
    ),
    # History, not UI: the stat cards and the request list count and list the requests earlier
    # journeys made, which differ between sides whenever a journey does (a rollback is a load).
    "/api-monitor": (
        "main > section.grid",
        "main section > div.grid",
        "main section > div.flex.flex-wrap",
    ),
    "/data-recipes": (),
}
SHELL_MIN_ROUTES = 3  # a control on >= this many routes is sidebar / shell, counted once


def route_step_id(route):
    return "r_" + (route.strip("/").replace("/", "_").replace("-", "_") or "root")


INVENTORY_JS = (
    "(volatile) => {"
    + fixture.CONTROL_KEY_JS
    + r"""
  const seen = new Set(), out = [];
  const skip = el => volatile.some(s => { try { return el.closest(s); } catch (e) { return false; } });
  for (const el of document.querySelectorAll(window.__srCtl.sel)) {
    if (!window.__srCtl.visible(el) || el.disabled || skip(el)) continue;
    const k = window.__srCtl.key(el); if (!k || seen.has(k)) continue;
    seen.add(k); out.push(k);
  }
  return out;
}"""
)

OVERLAY_SEL = "[role=dialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]"
OVERLAY_JS = f"() => document.querySelectorAll('{OVERLAY_SEL}').length"
# Union box of the visible overlays, padded and clipped to the viewport. A crawl extra shot is
# about the overlay a click opened; the page behind it carries state from earlier clicks (which
# hub row is selected, what a list scrolled to) that differs between sides by timing alone, so
# the shot is clipped to the overlay.
OVERLAY_BOX_JS = """() => {
  const els = [...document.querySelectorAll('[role=dialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]')];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const e of els) {
    const r = e.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    x0 = Math.min(x0, r.left); y0 = Math.min(y0, r.top); x1 = Math.max(x1, r.right); y1 = Math.max(y1, r.bottom);
  }
  if (x0 === Infinity) return null;
  const pad = 8, W = window.innerWidth, H = window.innerHeight;
  x0 = Math.max(0, Math.floor(x0 - pad)); y0 = Math.max(0, Math.floor(y0 - pad));
  x1 = Math.min(W, Math.ceil(x1 + pad)); y1 = Math.min(H, Math.ceil(y1 + pad));
  if (x1 - x0 < 4 || y1 - y0 < 4) return null;
  return {x: x0, y: y0, width: x1 - x0, height: y1 - y0};
}"""


_CSS_FOR_ROLE = {
    "button": "button,[role=button]",
    "link": "a[href]",
    "combobox": "[role=combobox],select",
    "tab": "[role=tab]",
    "menuitem": "[role=menuitem]",
    "switch": "[role=switch]",
    "checkbox": "[role=checkbox],input[type=checkbox]",
    "radio": "[role=radio],input[type=radio]",
    "option": "[role=option]",
}


async def _locator(page, key):
    """Accessible-name match first; the CONTROL_KEY_JS name is innerText-based, so fall back
    to a role-scoped CSS locator filtered by visible text (comboboxes / aria-labelledby)."""
    role, name = key.split(":", 1)
    rx = re.compile("^" + re.escape(name).replace("\\#", r"\d+"))
    loc = page.get_by_role({"text": "textbox"}.get(role, role), name = rx)
    try:
        if await loc.count():
            return loc
    except Exception:
        pass
    return page.locator(_CSS_FOR_ROLE.get(role, "[role=%s]" % role)).filter(has_text = rx)


# A control is "missing" only if it does not show up within this long after the route reloaded.
# Checked at once, sidebar controls (Search, Library, Images, Model hub) read as missing on whichever
# arm hydrated later, the base arm included (on the route where it had just listed them): a
# different set per arm and per attempt, a DOM_ONLY_DIFF on backend-only PRs (#18166 r_export).
MISSING_WAIT_MS = 5_000


async def _find(page, key, wait_ms):
    loc = await _locator(page, key)
    for _ in range(wait_ms // 250):
        if await loc.count():
            break
        await page.wait_for_timeout(250)
        loc = await _locator(page, key)
    return loc


async def _click(loc):
    """Visible-on-hover controls (e.g. 'Show workflows') need the row hovered first."""
    try:
        await loc.first.click(timeout = 2000)
    except Exception:
        await loc.first.hover(timeout = 2000, force = True)
        await loc.first.click(timeout = 2000, force = True)


# The AFTER crawl replays the control list the BEFORE crawl saved: the parallel scheduler runs the
# two crawl arms back to back, before first (scheduler.build_plan), never together.
AFTER_REPLAYS_BEFORE = True


def _manifest_dir(root, side = "before"):
    """Inside the side dir so staging shards (one side per job) merge without collisions."""
    return Path(root) / side / "crawl_manifest"


def _load_route(ctx, route):
    p = _manifest_dir(Path(ctx.out_dir).parent) / f"{route_step_id(route)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _save_route(ctx, route, controls):
    d = _manifest_dir(Path(ctx.out_dir).parent, ctx.side)
    d.mkdir(parents = True, exist_ok = True)
    (d / f"{route_step_id(route)}.json").write_text(
        json.dumps({"route": route, "controls": controls}, indent = 1)
    )


def load_manifest(root):
    """{route: {"controls": [...]}} from the per-route files (written concurrently)."""
    out = {}
    d = _manifest_dir(root)
    for f in sorted((d if d.is_dir() else _manifest_dir(root, "after")).glob("*.json")):
        d = json.loads(f.read_text())
        out[d["route"]] = {"controls": d["controls"]}
    return out


# Clicks persist UI preferences (Hub "Two columns" / "Split view" in localStorage), so without this
# the layout a route is captured in depends on which click last succeeded, which differs per side
# under load. Auth keys keep their live values: the refresh token rotates.
STORAGE_SNAPSHOT_JS = """() => [localStorage, sessionStorage].map(s => Object.entries(s))"""
STORAGE_RESTORE_JS = """(snap) => [localStorage, sessionStorage].forEach((s, i) => {
  const keep = k => k.startsWith('unsloth_auth');
  const want = new Map(snap[i].filter(([k]) => !keep(k)));
  for (const k of Object.keys(s)) if (!keep(k) && !want.has(k)) s.removeItem(k);
  for (const [k, v] of want) if (s.getItem(k) !== v) s.setItem(k, v);
})"""


async def _restore(
    page,
    ctx,
    route,
    storage = None,
):
    if storage is not None:
        if not page.url.startswith(ctx.base_url):
            await page.goto(ctx.base_url + route, wait_until = "domcontentloaded")
        await page.evaluate(STORAGE_RESTORE_JS, storage)
    await page.goto(ctx.base_url + route, wait_until = "domcontentloaded")
    await fixture.settle(page, quiet_ms = 1500)


async def _no_hub_datasets(route):
    await route.fulfill(json = [])


CLICK_OUTCOME_JS = """(before) => location.href !== before || document.querySelectorAll(
  '[role=dialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]').length > 0"""
CLICK_SETTLE_MS = 250


async def _click_outcome(page, before_url):
    """Was a blind 250 ms after every click. Same ceiling, but a click that opened an overlay or
    navigated returns as soon as that shows; a click with no visible effect still waits it out
    (nothing observable marks "nothing happened")."""
    try:
        await page.wait_for_function(
            CLICK_OUTCOME_JS, arg = before_url, timeout = CLICK_SETTLE_MS, polling = 25
        )
    except Exception:
        pass


def _route_action(route, part = None):
    vol = VOLATILE.get(route, ())

    async def act(ctx):
        page = ctx.page
        # Dataset pickers query the Hub from the browser; live search results reorder between
        # the two sides, so the crawl sees a fixed empty listing instead.
        await page.route(
            *fixture.replay_external(ctx.base_url)
        )  # first: the routes below take precedence
        await page.route("https://huggingface.co/api/datasets*", _no_hub_datasets)
        await page.route("https://huggingface.co/api/models*", fixture.replay_hub)
        await _restore(page, ctx, route)
        if route not in page.url.replace(ctx.base_url, ""):
            raise StepUnreachable(f"{route} redirected to {page.url}")
        storage = await page.evaluate(STORAGE_SNAPSHOT_JS)

        import time

        planned = {
            "/hub": [
                "link:Unsloth home",
                "button:Search",
                "button:Close sidebar",
                "button:New chat",
                "button:Model hub",
                "button:Library",
                "button:Images",
                "button:Show workflows",
                "button:Let it snow…",
                "button:Hide from sidebar",
                "button:More",
                "button:Projects",
                "button:New project",
                "button:Organize projects",
                "button:Recents",
                "button:Organize chats",
                "button:Unsloth account menu",
                "button:Settings",
                "separator:Resize or collapse sidebar",
                "radio:Discover",
                "radio:On Device",
                "button:Filters",
                "button:Format filter",
                "button:Sort models",
                "button:Refresh",
                "button:Two columns",
                "button:Split view",
                "button:Muse-Glimmer-#.#-#B-GGUF",
                "button:Qwen#-#B-A#B-GGUF",
                "button:DeepSeek-V#.#-Flash-#-GGUF",
                "button:NemoChonk-Nano-#B-A#B-Preview-GGUF",
                "button:Inkling-#-Mini-GGUF",
                "button:Qwen#.#-#B-GGUF",
                "button:Qwen#.#-Flash-Next-GGUF",
                "button:gemma-#-#B-A#B-it-GGUF",
                "button:medgemma-#-#B-A#B-it-GGUF",
                "button:MiniMax-H#-Image-GGUF",
                "button:Qwen-Image-#.#-Turbo-GGUF",
                "button:medgemma-#-E#B-it-GGUF",
                "button:flint-v#.#-GGUF",
                "button:flux-#-image-klein-GGUF",
                "button:LTX-#.#-GGUF",
                "button:MiniMax-H#-GGUF",
                "button:NVIDIA-Nemotron-#.#-Bolt-E#B-GGUF",
                "button:Load more",
                "separator:Resize model list",
                "button:Copy repository ID",
                "link:View repository",
                "button:Base",
                "link:Run Muse Glimmer #.# Guide!",
                "link:Unsloth Desktop",
                "link:Unsloth Dynamic v#.# GGUFs",
                "link:Muse Glimmer #.# guide",
                "link:details",
                "link:Apache #.#",
                "link:Muse Glimmer #.#",
                "link:#,#,# tokens",
                "button:Copy table",
                "button:Download table",
                "button:View fullscreen",
                "link:estimates based on Muse Glimmer #.#",
                "link:GGUF file size",
                "link:compatible llama.cpp build",
                "link:DFlash-#",
                "link:Meta’s model card",
                "link:evaluation methodology",
                "link:Meta’s defaults",
                "link:chat template",
                "link:safety and preparedness evaluation",
                "link:Usage Policy",
                "link:Apache #.# license",
                "link:discussion",
                "link:Discord",
            ],
            "/audio": [
                "link:Unsloth home",
                "button:Search",
                "button:Close sidebar",
                "button:New chat",
                "button:Model hub",
                "button:Library",
                "button:Images",
                "button:Show workflows",
                "button:Audio",
                "button:Text to Speech",
                "button:Clone",
                "button:Edit",
                "button:Convert",
                "button:Music",
                "button:Separate",
                "button:Transcribe",
                "button:Let it snow…",
                "button:Hide from sidebar",
                "button:More",
                "button:Projects",
                "button:New project",
                "button:Organize projects",
                "button:Recents",
                "button:Organize chats",
                "button:Unsloth account menu",
                "button:Settings",
                "separator:Resize or collapse sidebar",
                "separator:Resize settings panel",
                "button:Select audio model",
                "tab:Create",
                "tab:Train",
                "button:Use via API",
                "button:Text to Speech, switch Audio page",
                "button:Phone greeting",
                "button:Pangram",
                "button:Weekly update",
                "button:Advanced",
                "button:Choose a model",
                "button:Kokoro-#M",
                "button:Chatterbox-Turbo",
                "button:VibeVoice-#.#B",
            ],
            "/data-recipes": [
                "link:Unsloth home",
                "button:Search",
                "button:Close sidebar",
                "button:New chat",
                "button:Model hub",
                "button:Projects",
                "button:New project",
                "button:Library",
                "button:Images",
                "button:Show workflows",
                "button:Let it snow…",
                "button:Hide from sidebar",
                "button:More",
                "button:Recents",
                "button:Organize chats",
                "button:Unsloth account menu",
                "button:Settings",
                "separator:Resize or collapse sidebar",
                "button:New Recipe",
            ],
        }[route]
        for _ in range(60):
            found = await page.evaluate(INVENTORY_JS, list(vol))
            if len(found) >= len(planned):
                break
            await page.wait_for_timeout(250)
        if not found:
            raise RuntimeError("Empty control list on " + route)
        _save_route(ctx, route, planned)
        safe = [k for k in planned if not DENY.search(k.split(":", 1)[1])][:MAX_PER_ROUTE]
        if part is not None:
            safe = safe[:18] if part == 0 else safe[18:]
        outcomes, extras, timing = {}, [], {}
        previous = time.monotonic()
        jdir = Path(ctx.out_dir) / "crawl" / route_step_id(route)
        dirty = False
        for i, key in enumerate(safe):
            if i:
                timing[safe[i - 1]] = round(time.monotonic() - previous, 2)
            previous = time.monotonic()
            try:
                loc = await _locator(page, key)
                # Lazy restore: only reload the route when the control is not reachable in the
                # current state (an overlay / nav from a previous click is still in the way).
                if dirty or await loc.count() == 0:
                    await _restore(page, ctx, route, storage)
                    dirty = False
                    loc = await _find(page, key, MISSING_WAIT_MS)
                    if await loc.count() == 0:
                        outcomes[key] = "missing"
                        continue
                before_url = page.url
                await _click(loc)
                await _click_outcome(page, before_url)
                opened = await page.evaluate(OVERLAY_JS)
                moved = page.url != before_url
                outcomes[key] = "nav" if moved else ("overlay" if opened else "ok")
                if opened:
                    jdir.mkdir(parents = True, exist_ok = True)
                    name = f"{i + (18 if part else 0):02d}"
                    await fixture.settle(page, quiet_ms = 3000)
                    await page.mouse.move(
                        fixture.VIEWPORT["width"] - 1, fixture.VIEWPORT["height"] - 1
                    )
                    box = await page.evaluate(OVERLAY_BOX_JS)
                    # same masking as a step shot: re-applied per frame until two frames match
                    png, _r, _i = await fixture.masked_shot(
                        page,
                        fixture.GLOBAL_MASKS + tuple(vol),
                        (ctx.state or {}).get("_instance"),
                        tries = 2,
                        scope = OVERLAY_SEL,
                        **({"clip": box} if box else {}),
                    )
                    (jdir / f"{name}.png").write_bytes(png)
                    extras.append(f"crawl/{route_step_id(route)}/{name}.png")
                    await page.keyboard.press("Escape")
                    await page.wait_for_timeout(150)
                    dirty = await page.evaluate(OVERLAY_JS) > 0
                dirty = dirty or moved
            except Exception as e:
                outcomes[key] = "error:" + type(e).__name__
                dirty = True
        await _restore(page, ctx, route, storage)
        # found_now depends on what had rendered when the crawl looked (memory readouts arrive
        # with the hardware probe): advisory, like _outcomes.
        timing[safe[-1]] = round(time.monotonic() - previous, 2)
        return {
            "_seconds": timing,
            "inventory": planned,
            "_found_now": sorted(set(found) - set(planned))[:50],
            # Click outcomes (ok / overlay / nav / error) depend on popover timing: advisory.
            # A control that vanished is the stable signal, so `missing` is the diffed fact.
            "missing": sorted(k for k, v in outcomes.items() if v == "missing"),
            "_outcomes": outcomes,
            "_extra_png": extras,
        }

    act.__name__ = f"crawl_{route_step_id(route)}"
    return act


def crawl_journey(routes = ROUTES):
    cases = [("/audio", 0), ("/audio", 1), ("/data-recipes", None), ("/hub", None)]
    return Journey(
        name = "crawl",
        tier = "fast",
        routes = ("/audio", "/data-recipes", "/hub"),
        steps = tuple(
            Step(
                route_step_id(r) + ("_more" if part else ""),
                _route_action(r, part),
                timeout_s = 128 if r == "/audio" else 420,
                masks = VOLATILE.get(r, ()),
                mask_reason = "live HF data" if VOLATILE.get(r) else "",
            )
            for r, part in cases
        ),
    )


def compute(side_dir: Path, man: dict | None = None):
    """Coverage for one side from its facts files."""
    side_dir = Path(side_dir)
    man = load_manifest(side_dir.parent) if man is None else man
    inventory = {r: set(v["controls"]) for r, v in man.items()}
    counts = {}
    for inv in inventory.values():
        for k in inv:
            counts[k] = counts.get(k, 0) + 1
    shell = {k for k, n in counts.items() if n >= SHELL_MIN_ROUTES}
    if shell:
        inventory = {r: inv - shell for r, inv in inventory.items()}
        inventory["shell"] = shell
    exercised = {r: set() for r in inventory}
    for f in side_dir.glob("*/*.facts.json"):
        facts = json.loads(f.read_text())
        for k, v in (facts.get("_outcomes") or facts.get("outcomes") or {}).items():
            route = facts.get("_route") or _route_for_step(f.name, man)
            if v in ("ok", "nav", "overlay"):
                if k in shell:
                    exercised["shell"].add(k)
                elif route in exercised:
                    exercised[route].add(k)
        for c in facts.get("_clicked") or []:
            path, _, key = c.partition("|")
            if key in shell:
                exercised["shell"].add(key)
                continue
            for r in inventory:
                if path.startswith(r):
                    exercised[r].add(key)
    per = {}
    tot_inv = tot_ex = 0
    for r, inv in inventory.items():
        if not inv:
            continue
        ex = len(inv & exercised[r])
        per[r] = round(100 * ex / len(inv), 1)
        tot_inv += len(inv)
        tot_ex += ex
    safe_inv = {
        r: {k for k in inv if not DENY.search(k.split(":", 1)[1])} for r, inv in inventory.items()
    }
    s_inv = sum(len(v) for v in safe_inv.values())
    s_ex = sum(len(safe_inv[r] & exercised[r]) for r in safe_inv)
    per_safe = {r: round(100 * len(v & exercised[r]) / len(v), 1) for r, v in safe_inv.items() if v}
    return {
        "overall": round(100 * tot_ex / tot_inv, 1) if tot_inv else 0.0,
        "overall_safe": round(100 * s_ex / s_inv, 1) if s_inv else 0.0,
        "per_route_safe": per_safe,
        "per_route": per,
        "inventory": tot_inv,
        "exercised": tot_ex,
        "denied": sum(
            1 for inv in inventory.values() for k in inv if DENY.search(k.split(":", 1)[1])
        ),
    }


def _route_for_step(fname, man):
    step = fname[: -len(".facts.json")]
    for r in man:
        if route_step_id(r) == step:
            return r
    return None
