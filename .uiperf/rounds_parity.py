"""One agent reply pushed step by step into two Studio builds: the page's structure and pixels must match after every step.

rounds_parity.py --base DIST --head DIST --out DIR [--repo DIR] [--engine chromium|firefox|webkit] [--prefs default,tools_open,think_open,fold] [--turns 40]
The clock is frozen per step, so labels cannot differ. Base runs twice ("again"): what differs there is noise.
Exit 1 when a step differs in structure, or by more than --pixels pixels over --step levels, beyond that noise."""
import argparse, difflib, io, json, os, re, sys, time
from pathlib import Path
from urllib.parse import urlparse

ap = argparse.ArgumentParser(); ap.add_argument("--base", type=Path, required=True); ap.add_argument("--head", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--repo", type=Path, default=Path("."))
ap.add_argument("--engine", default="chromium"); ap.add_argument("--prefs", default="default,tools_open,think_open,fold"); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--step", type=int, default=8); ap.add_argument("--pixels", type=int, default=40)
a = ap.parse_args(); sys.path.insert(0, str(a.repo / "tests/studio")); a.out.mkdir(parents=True, exist_ok=True)
import _area_matrix as am
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

T0 = int(time.time() * 1000)
CLOCK = """(() => { const R = Date; window.__tick = 0; const now = () => %d + window.__tick * 1000;
  window.Date = class extends R { constructor(...x) { x.length ? super(...x) : super(now()); } static now() { return now(); } }; })();""" % T0
PUMP = """(() => { const real = window.fetch.bind(window); window.__open = 0;
  window.fetch = (input, init) => { const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (!/\\/v1\\/chat\\/completions(\\?|$)/.test(url)) return real(input, init);
    const enc = new TextEncoder(); let ctrl; const body = new ReadableStream({ start(c) { ctrl = c; } }); window.__open++;
    window.__push = async (frames, end) => { for (const f of frames) { ctrl.enqueue(enc.encode('data: ' + JSON.stringify(f) + '\\n\\n')); await new Promise((r) => setTimeout(r, 25)); }
      if (end) { ctrl.enqueue(enc.encode('data: [DONE]\\n\\n')); ctrl.close(); } return true; };
    return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })); }; })();"""
STILL = "*,*::before,*::after{animation:none!important;transition:none!important;caret-color:transparent!important} [data-sonner-toaster]{display:none!important}"
HTML = """() => { const all = document.querySelectorAll('[data-role="assistant"]'); const n = all[all.length - 1]; const row = n.closest('[data-message-id]') || n;
  return { html: row.outerHTML, text: row.innerText, rows: document.querySelectorAll('[data-message-id]').length, parts: row.querySelectorAll('[data-slot]').length }; }"""
short = am.stream_frames(); d = lambda x: {**short[0], "choices": [{"index": 0, "delta": x, "finish_reason": None}]}
think = lambda n, t="thinking about the request": [d({"reasoning_content": f"{t}, line {k}. \n\n"}) for k in range(n)]; say = lambda n, t="The answer goes on": [d({"content": f"{t}, sentence {k}. "}) for k in range(n)]
start = lambda n, i, args, **k: {"type": "tool_start", "tool_name": n, "tool_call_id": i, "arguments": args, **k}; end = lambda n, i, r: {"type": "tool_end", "tool_name": n, "tool_call_id": i, "result": r}
out = lambda i, t: {"type": "tool_output", "tool_name": "python", "tool_call_id": i, "text": t}
click = lambda js: ("click", js); ROW = "[...document.querySelectorAll('[data-role=\"assistant\"]')].pop()"
STEPS = [("think", think(4)), ("search starts", [start("web_search", "c1", {"query": "buffer stream"})]), ("search ends", [end("web_search", "c1", "Title: Buffers\nURL: https://example.com/a\nSnippet: about buffers")]),
    ("long thought", think(30, "a longer thought")), ("python starts", [start("python", "c2", {"code": "print(1)\nprint(2)"})]), ("live output", [out("c2", "1\n"), out("c2", "2\n")]), ("python ends", [end("python", "c2", "1\n2\n")]),
    ("two calls start", think(2) + [start("web_search", "c3", {"query": "one"}), start("terminal", "c4", {"command": "ls"})]), ("first ends", [end("web_search", "c3", "nothing found")]), ("second ends", [end("terminal", "c4", "a.txt\nb.txt")]),
    ("asks for approval", think(3) + [start("python", "c5", {"code": "import os"}, approval_id="ap5", awaiting_confirmation=True)]), ("approved", [{"type": "tool_approved", "tool_call_id": "c5", "approval_id": "ap5"}]), ("approved call ends", [end("python", "c5", "done")]),
    ("answer starts", say(3)), ("answer grows", say(12)), ("open first thought", click(f"{ROW}.querySelector('[data-slot=\"reasoning-trigger\"]')")), ("grows with it open", say(8)), ("open a tool card", click(f"{ROW}.querySelector('[data-slot=\"tool-fallback-trigger\"]')")), ("grows with the card open", say(8)),
    ("close first thought", click(f"{ROW}.querySelector('[data-slot=\"reasoning-trigger\"]')")), ("code", [d({"content": "\n\n```python\n"})] + [d({"content": f"x{k} = {k}\n"}) for k in range(8)] + [d({"content": "```\n\n"})]), ("html page", [start("render_html", "c6", {"code": "<h1>Hi</h1>", "title": "Page"}), end("render_html", "c6", "rendered")]),
    ("thinks again", think(3, "one more check")), ("late call", [start("web_search", "c7", {"query": "late"}), end("web_search", "c7", "found")]), ("app card", [start("connect_app", "c8", {"name": "Notion", "reason": "to read your notes"}), end("connect_app", "c8", "Showed the user a card to connect Notion [notion]. Tell the user to press Connect.")]), ("text after the card", say(6, "Press Connect")),
    ("app call asks", think(2) + [start("mcp__notion__search", "c9", {"query": "notes"}, approval_id="ap9", awaiting_confirmation=True, provenance={"source": "local", "mcp_server": "Notion", "mcp_tool": "search"})]), ("app call approved", [{"type": "tool_approved", "tool_call_id": "c9", "approval_id": "ap9"}]), ("app call ends", [end("mcp__notion__search", "c9", "3 notes")]), ("text after the app call", say(10, "Your notes say")),
    ("ends", say(4, "All done") + [short[-1]], True)]
NEEDS = {"app card": 'data-slot="connect-app"', "text after the card": 'data-slot="connect-app"', "app call asks": "Notion"}
PREFS = {"default": {}, "tools_open": {"toolVisibility": "expanded"}, "think_open": {"thinkingVisibility": "expanded", "toolVisibility": "auto"}, "fold": {"foldToolActivityIntoThinking": True, "toolVisibility": "auto"}}
def clean(h):
    h = re.sub(r'(id|for|aria-(?:controls|labelledby|describedby|owns)|clip-path|mask|fill|href)="[^"]*(?:radix|:r|_r_|«|#)[^"]*"', r'\1=""', h); h = re.sub(r'data-message-id="[^"]*"|data-chat-id="[^"]*"|data-thread-id="[^"]*"', "", h)
    return re.sub(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "ID", re.sub(r"blob:[^\"']+", "blob:", h))
def run(br, url, pref):
    ctx = br.new_context(viewport={"width": 1440, "height": 900}); api = am.Api(a.turns); api.bodies.setdefault("/api/mcp/servers/", []); init = {"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(am.DEFAULT), "theme": "light"}
    ctx.add_init_script(CLOCK); ctx.add_init_script("(() => { const v = %s; for (const k in v) localStorage.getItem(k) ?? localStorage.setItem(k, v[k]); })()" % json.dumps(init)); ctx.add_init_script(PUMP)
    ctx.route(lambda u: urlparse(u).path.startswith("/api/"), api.handle); ctx.route(lambda u: not u.startswith((url, "blob:", "data:")), lambda r: r.fulfill(status=204, body=""))
    pg = ctx.new_page(); pg.set_default_timeout(60000); errors = []; pg.on("pageerror", lambda e: errors.append(str(e)[:200])); chat = f"{url}/chat?thread={api.rec['id']}"
    pg.goto(chat, wait_until="load")
    try: pg.wait_for_function(am.THREAD_LOADED, arg=2 * a.turns)
    except Exception: print("the chat never loaded; page errors", errors[:5], flush=True); pg.screenshot(path=str(a.out / "never_loaded.png")); raise
    pg.evaluate("(p) => { const k = 'unsloth_chat_preferences', v = JSON.parse(localStorage.getItem(k) || '{\"state\":{},\"version\":0}'); Object.assign(v.state, p); localStorage.setItem(k, JSON.stringify(v)); }", PREFS[pref])
    pg.reload(wait_until="load"); pg.wait_for_function(am.THREAD_LOADED, arg=2 * a.turns); have = pg.evaluate("() => JSON.parse(localStorage.getItem('unsloth_chat_preferences') || '{}').state || {}")
    assert all(have.get(k) == v for k, v in PREFS[pref].items()), f"setting not kept: {have}"
    pg.add_style_tag(content=STILL); pg.wait_for_timeout(1200); pg.locator("form textarea").first.click(); pg.keyboard.type(am.STREAM_PROMPT); pg.keyboard.press("Enter"); pg.wait_for_function("() => window.__open === 1"); shots = {}
    for i, (name, what, *fin) in enumerate(STEPS):
        pg.evaluate("(n) => { window.__tick = n; }", i + 1)
        if isinstance(what, tuple):
            ok = pg.evaluate_handle(f"() => {what[1]}").as_element()
            assert ok, f"nothing to click for {name}"; was = pg.evaluate("(e) => e.getAttribute('aria-expanded')", ok); ok.dispatch_event("click"); pg.wait_for_timeout(300)
            assert was in ("true", "false") and pg.evaluate("(e) => e.getAttribute('aria-expanded')", ok) != was, f"{name}: the click did nothing"
        else: pg.evaluate("([f, e]) => window.__push(f, e)", [what, bool(fin)])
        pg.mouse.move(1435, 450); last, calm = "", 0
        for _ in range(40):
            pg.wait_for_timeout(200); now = pg.evaluate(HTML)["html"]; calm = calm + 1 if now == last else 0; last = now
            if calm >= 4: break
        facts = pg.evaluate(HTML)
        if name in NEEDS: assert re.search(NEEDS[name], facts["html"]), f"{name}: {NEEDS[name]} is not on the page"
        shots[f"{i:02d} {name}"] = (pg.screenshot(), clean(facts["html"]), facts, calm >= 4)
    ctx.close(); return shots, errors
def pixels(x, y):
    m, n = (Image.open(io.BytesIO(b)).convert("RGB") for b in (x, y))
    if m.size != n.size: return 10**9
    diff = ImageChops.difference(m, n); h = ImageChops.lighter(ImageChops.lighter(*diff.split()[:2]), diff.split()[2]).histogram(); return sum(h[a.step + 1:])
bad = 0; total = 0; seen = set(); res = []
with sync_playwright() as p:
    br = getattr(p, a.engine).launch(headless=True); srv = {n: am.serve_app(x) for n, x in (("base", a.base), ("head", a.head))}
    for pref in a.prefs.split(","):
        arms = {}
        for arm in ("base", "head", "again"): arms[arm], errs = run(br, srv["base" if arm == "again" else arm][1], pref); errs and print(pref, arm, "page errors", errs[:3], flush=True)
        assert arms["base"].keys() == arms["head"].keys(), (arms["base"].keys() ^ arms["head"].keys())
        for k in arms["base"]:
            b, h, g = (arms[x][k] for x in ("base", "head", "again")); noise_dom = b[1] != g[1]; noise_px = pixels(b[0], g[0]); same = h[1] == b[1] or h[1] == g[1]; px = min(pixels(b[0], h[0]), pixels(g[0], h[0])); fail = (not same and not noise_dom) or px > max(a.pixels, noise_px + a.pixels); bad += fail; total += 1; seen.add(b[2]["parts"])
            print(f"{'REAL ' if fail else 'same '} {a.engine} {pref:10} {k:32} dom {'equal' if same else 'DIFFERS'}{' (noise)' if noise_dom else ''} px {px} noise {noise_px} slots {b[2]['parts']} chars {len(b[2]['text'])} settled {b[3] and h[3]}", flush=True); res.append([a.engine, pref, k, same, noise_dom, px, noise_px])
            if fail or not same:
                f = a.out / f"{a.engine}_{pref}_{k.replace(' ', '_')}"; [Path(f"{f}_{n}.png").write_bytes(s) for n, s in (("base", b[0]), ("head", h[0]))]; sp = lambda t: re.sub(r"(<)", r"\n\1", t).splitlines(); Path(f"{f}.diff").write_text("\n".join(list(difflib.unified_diff(sp(b[1]), sp(h[1]), lineterm="", n=1))[:400]))
        for k in list(arms["head"])[::6] + list(arms["head"])[-1:]: Path(a.out / f"{a.engine}_{pref}_{k.replace(' ', '_')}_sample.png").write_bytes(arms["head"][k][0])
    br.close()
json.dump(res, open(a.out / f"results_{a.engine}.json", "w")); assert len(seen) > 5, "the reply never changed"
print(f"{a.engine}: {total} steps, {bad} real differences, structure equal in {sum(r[3] for r in res)}"); sys.exit(bad > 0)
