"""What the side panel costs while it is open: typing, one streamed reply and an idle page, per tab. CPU time of the page's main thread (threadTicks), so a busy host does not count.
ui_panel.py --dist A[,B] [--turns 200] [--reps 3] [--tabs closed,launcher,Activity,Files,Edits,"Side chat"] [--shots DIR] [--leak 12]"""
import argparse, json, os, re, sys, statistics
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--turns", type=int, default=200); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--chars", type=int, default=12000)
ap.add_argument("--tabs", default="closed,launcher,Activity,Files,Edits,Side chat"); ap.add_argument("--shots", type=Path); ap.add_argument("--leak", type=int, default=0); ap.add_argument("--edits", type=int, default=0, help="files edited in the chat: every turn edits one of them (edit_file, 24 lines) and the reply does too"); ap.add_argument("--reply-tools", type=int, default=0, help="this many more finished tool calls in the streamed reply"); ap.add_argument("--mouse", action="store_true", help="a pointermove every 8 ms while the reply streams"); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import long_thread_ab as lt, _area_matrix as am
from playwright.sync_api import sync_playwright
if a.chars: lt.lengthen_stream(a.chars)
if a.reply_tools:
    before_tools = am.stream_frames
    def with_tools():
        out = before_tools(); at = next(i for i, f in enumerate(out) if f.get("type") == "tool_end") + 1; text = next(f for f in out if (f.get("choices") or [{}])[0].get("delta", {}).get("content")); more = []
        for k in range(a.reply_tools):
            t = {"tool_name": "python", "tool_call_id": f"more_{k}"}
            more += [{**t, "type": "tool_start", "arguments": {"code": f"print({k})"}}] + [text] * 4 + [{**t, "type": "tool_end", "result": f"{k}"}] + [text] * 4
        return out[:at] + more + out[at:]
    am.stream_frames = with_tools
if a.edits:
    plain = am.turn
    def edited(tid, t, parent):
        pair = plain(tid, t, parent); k = t % a.edits; path = f"src/pkg_{k % 7}/module_{k}.py"
        old = [f"    value_{i} = compute(x_{i}, scale={t})" for i in range(24)]; new = [l.replace("compute", "compute_fast") if i % 3 == 0 else l for i, l in enumerate(old)] + [f"    log({t})"]
        args = {"edits": [{"old_string": "\n".join(old), "new_string": "\n".join(new)}], "path": path}
        pair[1]["content"].insert(-1, {"type": "tool-call", "toolCallId": f"ed_{t}", "toolName": "edit_file", "argsText": json.dumps(args), "args": args, "state": "result", "result": f"Edited ./{path} (1 replacement)"}); return pair
    am.turn = edited
KEYS = ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration", "LayoutCount", "RecalcStyleCount")
PANEL = '[aria-label="Browser tabs"]'
def tab(page, name):
    if name == "closed": return
    o = page.locator('button[aria-label="Open side panel"], button[aria-label="New tab"]').first; o.click(); page.locator(PANEL).first.wait_for(timeout=8000); page.mouse.move(700, 450); page.wait_for_timeout(600)
    if name == "launcher": return
    page.locator(PANEL + " ~ * button, section button, aside button").filter(has_text=re.compile("Activity|Steps|Background tasks") if name.startswith("Activity") else name.split("+")[0]).filter(visible=True).first.click(timeout=5000); page.wait_for_timeout(900)
    if name.endswith("+all"): page.locator("[data-edits-scope]").locator("xpath=..").get_by_label("More").click(); page.get_by_role("menuitem", name="Expand all").click(); page.wait_for_timeout(900)
def shut(page): page.locator('button[aria-label="Close side panel"], button[aria-label="Close browser"]').filter(visible=True).first.click(timeout=5000); page.locator(PANEL).wait_for(state="detached", timeout=8000)
def count(c):
    c.send("Runtime.evaluate", {"expression": "void (window.__gateFocusins = [], window.__gateTarget = null)"})
    for _ in range(4): c.send("HeapProfiler.collectGarbage")
    d = c.send("Memory.getDOMCounters"); return c.send("Runtime.getHeapUsage")["usedSize"], d["nodes"], d["jsEventListeners"]
def one(br, base, name, shot):
    pg = am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"})
    m = lambda: {x["name"]: x["value"] * (1000 if "Duration" in x["name"] else 1) for x in c.send("Performance.getMetrics")["metrics"] if x["name"] in KEYS}
    diff = lambda b, e: {k: e[k] - b[k] for k in KEYS}; out = {}
    b = m(); tab(page, name); out["open"] = diff(b, m()); page.wait_for_timeout(1500)
    b = m(); page.wait_for_timeout(4000); out["idle"] = diff(b, m())
    page.locator(".aui-composer-input").first.click(); b = m(); page.keyboard.type(am.STREAM_PROMPT, delay=30); page.wait_for_timeout(500); out["type"] = diff(b, m())
    if a.mouse: page.evaluate("() => { let n = 0; setInterval(() => { n++; const e = document.elementFromPoint(700 + n % 40, 400) || document.body; e.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 700 + n % 40, clientY: 400, pointerType: 'mouse' })) }, 8) }")
    b = m(); page.keyboard.press("Enter"); assert pg.wait(("streamed", am.STREAM_END), 0), "reply did not finish"; page.wait_for_timeout(500); out["stream"] = diff(b, m())
    if shot: shot.parent.mkdir(parents=True, exist_ok=True); page.screenshot(path=str(shot))
    if pg.errors: print("  page errors:", pg.errors[:3])
    pg.close(); return out
names = a.dist.split(","); tabs = a.tabs.split(","); res = {}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True, args=["--js-flags=--expose-gc"]); srv = {n: am.serve_app(Path(n)) for n in names}
    if a.leak:
        for n in names:
            for t in tabs:
                if t == "closed": continue
                pg = am.Page(br, srv[n][1], 20, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page); err = ""; last = None; line = []
                try:
                    for step in range(4):
                        for _ in range(a.leak // (1 if step else 2)):
                            page.locator('button[aria-label="Open side panel"], button[aria-label="New tab"]').first.click(); page.locator(PANEL).first.wait_for(timeout=8000); page.mouse.move(700, 450); page.wait_for_timeout(300)
                            if t != "launcher" and not page.locator(PANEL).locator("[role=tab]", has_text=t).count(): page.locator("section button, aside button").filter(has_text=t).filter(visible=True).first.click(timeout=5000); page.wait_for_timeout(500)
                            shut(page); page.wait_for_timeout(250)
                        page.wait_for_timeout(1500); x = count(c); line.append("" if not last else f"{(x[0]-last[0])/1024/a.leak:7.1f} KB {(x[1]-last[1])/a.leak:6.1f} nodes {(x[2]-last[2])/a.leak:5.1f} listeners"); last = x
                except Exception as e: err = repr(e)[:200]
                print(f"{Path(n).name} leak {t:10} per round:", " | ".join(line[1:]), err, flush=True); pg.close()
        br.close(); sys.exit()
    for r in range(a.reps):
        for t in tabs:
            for n in (names if r % 2 == 0 else names[::-1]):
                try: o = one(br, srv[n][1], t, a.shots and r == 0 and a.shots/f"{Path(n).name}_{t.replace(' ','_')}.png")
                except Exception as e: print(Path(n).name, t, "NOT_RUN", repr(e)[:200], flush=True); continue
                res.setdefault((n, t), []).append(o); print(Path(n).name, t, r, {k: {q: round(v) for q, v in o[k].items()} for k in o}, flush=True)
    br.close()
print(f"\nmedian of {a.reps}, main thread CPU ms (layouts)")
for n in names:
    for t in tabs:
        g = res.get((n, t)); med = lambda k, q: statistics.median(x[k][q] for x in g)
        if g: print(f"{Path(n).name:14} {t:10} " + "  ".join(f"{k} {med(k,'TaskDuration'):7.0f} ({med(k,'LayoutCount'):.0f})" for k in ("open", "idle", "type", "stream")) + f"   stream: script {med('stream','ScriptDuration'):.0f} layout {med('stream','LayoutDuration'):.0f} style {med('stream','RecalcStyleDuration'):.0f}  readings " + " ".join(f"{x['stream']['TaskDuration']:.0f}" for x in g), flush=True)
