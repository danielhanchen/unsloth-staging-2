"""Scene: a chat waiting on an external model's first token, and what keeps drawing frames.

Issue 24446: GPU busy while only "Working..." sits on screen. The scripted SSE server
holds the response for HOLD_S seconds, so the label is up the whole time. Facts:
running infinite / finite CSS animations at two instants, and DrawFrame events from a
Chromium trace over the window after the first sweep would have finished.
"""

from __future__ import annotations

import json
from pathlib import Path

from pr_ui_scenes._common import Session, api_delete, api_get, api_post
from pr_ui_scenes.chat_stream_content_parity import (
    EXTERNAL_MODEL,
    SHIM,
    _DONE,
    _HEAD,
    _SETTINGS,
    _SP,
    _ScriptedStreamServer,
    _delta,
    _wait_for,
)
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat, send_prompt


def api_put(session: Session, path: str, payload: dict) -> None:
    import urllib.request
    req = urllib.request.Request(
        f"{session.base_url}{path}",
        data = json.dumps(payload).encode(),
        method = "PUT",
        headers = {
            "Authorization": f"Bearer {session.access_token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout = 60) as r:
        r.read()


HOLD_S = 25.0
TRACE_FROM_S = 3.25
TRACE_S = 6.0

ANIMS = r"""
() => document.getAnimations()
  .filter((a) => a.playState === "running")
  .map((a) => ({
    name: a.animationName || a.constructor.name,
    target: (() => { const t = a.effect && a.effect.target; if (!t) return ""; const c = t.getAttribute && t.getAttribute("class"); const host = t.closest && t.closest("[data-slot],[aria-label],button"); return (t.tagName + "." + (c || "")).slice(0, 90) + " in " + (host ? (host.getAttribute("data-slot") || host.getAttribute("aria-label") || host.tagName) : "-"); })(),
    pseudo: (a.effect && a.effect.pseudoElement) || "",
    iterations: String(a.effect ? a.effect.getComputedTiming().iterations : "?"),
    timing: (() => { const t = a.effect && a.effect.target; return t && t instanceof Element ? getComputedStyle(t).animationTimingFunction : ""; })(),
  }))
"""

LABEL = r"""
() => Array.from(document.querySelectorAll(".generating-glint")).map((e) => e.textContent.trim())
"""


async def _trace(browser, page, seconds: float) -> bytes:
    await browser.start_tracing(
        page = page,
        categories = ["devtools.timeline", "disabled-by-default-devtools.timeline.frame", "viz"],
    )
    await page.wait_for_timeout(int(seconds * 1000))
    return await browser.stop_tracing()


def _counts(raw: bytes) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ev in json.loads(raw).get("traceEvents", []):
        if ev.get("name") in ("DrawFrame", "Paint", "UpdateLayoutTree", "BeginFrame", "Commit"):
            counts[ev["name"]] = counts.get(ev["name"], 0) + 1
    return counts


ROW_SPINNER = r"""
() => { const s = document.querySelector('[data-testid="chat-row-spinner"]'); if (!s) return null;
  const c = s.firstElementChild; const cs = getComputedStyle(s); const ccs = c && getComputedStyle(c);
  return { svg_animation: cs.animationName, svg_background_layers: (cs.backgroundImage.match(/radial-gradient/g) || []).length,
    child_animation: ccs && ccs.animationName, child_visibility: ccs && ccs.visibility,
    role: s.getAttribute('role') || (s.closest('[role=status]') ? 'status (ancestor)' : null) }; }
"""


async def drive(
    session: Session,
    out_dir: Path,
    label: str,
    motion: str = "default",
    html_class: str = "",
    palette: str = "",
    **_: object,
) -> tuple[list[Path], dict]:
    script = [
        (HOLD_S, _HEAD),
        (0.1, _delta("Done waiting.")),
        (0.1, _delta("", finish = "stop")),
        (0.05, _DONE),
    ]
    server = _ScriptedStreamServer([script])
    shim = SHIM.replace("__SOURCE__", f"http://127.0.0.1:{server.port}/stream")
    facts: dict = {"hold_s": HOLD_S, "trace_window_s": [TRACE_FROM_S, TRACE_FROM_S + TRACE_S]}
    shots: list[Path] = []
    try:
        for existing in api_get(session, "/api/providers/") or []:
            if existing.get("display_name") == "Wait Scene":
                api_delete(session, f"/api/providers/{existing['id']}")
        created = api_post(
            session,
            "/api/providers/",
            {
                "provider_type": "custom",
                "display_name": "Wait Scene",
                "base_url": f"http://127.0.0.1:{server.port}/v1",
                "models": [EXTERNAL_MODEL],
                "available_models": [EXTERNAL_MODEL],
            },
        )
        pid = created["id"]
        if palette:
            # The account's palette wins over localStorage (use-personalization-sync); set and restore it there.
            api_put(
                session,
                "/api/settings/personalization",
                {"version": 1, "appearance": {"palette": palette, "restorePalette": "standard"}},
            )
            facts["palette"] = palette
        extra = dict(_SETTINGS)
        extra["unsloth_chat_last_external_checkpoint"] = f"external::{pid}::{EXTERNAL_MODEL}"
        init = seed_init_script(
            type(
                "A",
                (),
                {"access_token": session.access_token, "refresh_token": session.refresh_token},
            )(),
            [],
            connections_enabled = True,
            extra_local_storage = extra,
        )
        async with open_chat(
            session.base_url,
            init_scripts = [init, shim],
            viewport = (1500, 1000),
            headless = True,
            bypass_csp = True,
        ) as sp:
            page = sp.page
            await _wait_for(
                page,
                f"() => (localStorage.getItem('unsloth_chat_external_providers') || '').includes('{pid}')",
                "the external connection never synced",
                60,
            )
            facts["served_via"] = (
                "Studio backend -> scripted SSE server (custom connection base_url)"
            )
            await page.wait_for_timeout(2000)
            if motion == "off":
                # Reduce motion is on by default and collapses the glint to 0.01 ms; "off" is the setting's own class pair.
                await page.evaluate(
                    "() => { const c = document.documentElement.classList; c.remove('force-reduced-motion'); c.add('force-motion'); }"
                )
            facts["motion"] = motion
            if html_class:
                # Renderer classes the Desktop shell sets (main.tsx); a browser page carries the same CSS paths with them.
                await page.evaluate(
                    "(c) => document.documentElement.classList.add(...c.split(' '))", html_class
                )
                facts["html_class_added"] = html_class
            facts["idle_before_send"] = await page.evaluate(ANIMS)
            await send_prompt(_SP(page), "Say something when you are ready.")
            await _wait_for(
                page,
                "() => document.querySelector('.generating-glint') !== null",
                "the Working label never rendered",
                10,
                0.05,
            )
            await page.wait_for_timeout(900)
            path = out_dir / f"{label}_waiting_0p9s.png"
            await page.screenshot(path = str(path))
            try:
                await page.wait_for_selector('[data-testid="chat-row-spinner"]', timeout = 5000)
                facts["row_spinner_seen"] = True
            except Exception:  # noqa: BLE001
                facts["row_spinner_seen"] = False
            facts["label_text"] = await page.evaluate(LABEL)
            facts["row_spinner"] = await page.evaluate(ROW_SPINNER)
            if html_class:
                row = page.locator('[data-testid="chat-row-spinner"]').first
                box = await row.bounding_box()
                if box:
                    clip = {
                        "x": 0,
                        "y": max(0, box["y"] - 14),
                        "width": box["x"] + box["width"] + 24,
                        "height": box["height"] + 28,
                    }
                    crop = out_dir / f"{label}_row_spinner.png"
                    await page.screenshot(path = str(crop), clip = clip)
                    shots.append(crop)
            facts["running_at_0p9s"] = await page.evaluate(ANIMS)
            await page.wait_for_timeout(int((TRACE_FROM_S - 0.9) * 1000))
            browser = page.context.browser
            raw = await _trace(browser, page, TRACE_S)
            await page.add_style_tag(
                content = '[data-testid="chat-row-spinner"]{animation:none!important}'
            )
            facts["trace_counts_row_spinner_stopped"] = _counts(await _trace(browser, page, 3.0))
            facts["running_at_trace_end"] = await page.evaluate(ANIMS)
            facts["label_at_trace_end"] = await page.evaluate(LABEL)
            facts["html_class"] = await page.evaluate("() => document.documentElement.className")
            facts["served_at_trace_end"] = list(server.served)
            if not facts["label_at_trace_end"]:
                (out_dir / f"{label}_facts.json").write_text(json.dumps(facts, indent = 1))
                raise RuntimeError(
                    "the reply arrived inside the trace window; the wait was not measured"
                )
            path = out_dir / f"{label}_waiting_9p5s.png"
            await page.screenshot(path = str(path))
            shots.append(path)
            facts["trace_counts"] = _counts(raw)
            facts["infinite_running_during_wait"] = sorted(
                {a["name"] for a in facts["running_at_trace_end"] if a["iterations"] == "Infinity"}
            )
            await _wait_for(
                page,
                "() => document.body.innerText.includes('Done waiting.')",
                "reply never rendered",
                40,
            )
            await page.wait_for_timeout(1500)
            facts["label_after_reply"] = await page.evaluate(LABEL)
    finally:
        server.close()
        if palette:
            try:
                api_put(
                    session,
                    "/api/settings/personalization",
                    {"version": 1, "appearance": {"palette": "standard", "restorePalette": None}},
                )
            except Exception:  # noqa: BLE001 - cleanup only
                pass
    (out_dir / f"{label}_facts.json").write_text(json.dumps(facts, indent = 1))
    if not facts.get("label_text"):
        raise RuntimeError("no generating-glint label was on screen while waiting")
    return shots, facts
