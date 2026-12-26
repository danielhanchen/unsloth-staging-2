"""How often named functions run while an agent reply with finished edits streams in the real app (V8 call counts, unminified dists).
ui_call_counts.py --dist A,B --fns lineDiff,callEdit,... [--edits 20 --lines 100 --chunks 300 --turns 40]"""
import argparse, json, os, sys, re, collections
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dist", required=True); ap.add_argument("--fns", required=True); ap.add_argument("--edits", type=int, default=20); ap.add_argument("--lines", type=int, default=100); ap.add_argument("--chunks", type=int, default=300); ap.add_argument("--turns", type=int, default=40)
ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"unsloth"); a = ap.parse_args(); sys.path.insert(0, str(a.repo/"tests/studio"))
import _area_matrix as am
from playwright.sync_api import sync_playwright
short = am.stream_frames
def code(s, n): return "\n".join(f"  const value_{s}_{i} = compute({i}, \"{s}\");" for i in range(n))
def frames():
    f = short(); d = lambda x: {"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": am.STUB_MODEL, "choices": [{"index": 0, "delta": x, "finish_reason": None}]}
    out = [f[0]]
    for k in range(a.edits):
        args = {"path": f"src/f{k}.ts", "edits": [{"old_string": code(f"a{k}", a.lines), "new_string": code(f"a{k}", a.lines - 5) + "\n" + code(f"b{k}", 9)}]}
        out += [{"type": "tool_start", "tool_name": "edit_file", "tool_call_id": f"e{k}", "arguments": args}, {"type": "tool_end", "tool_name": "edit_file", "tool_call_id": f"e{k}", "result": f"Edited ./src/f{k}.ts (1 replacement)"}]
    return out + [d({"content": f"word {i} of the answer. "}) for i in range(a.chunks)] + f[-2:]
am.stream_frames = frames; want = a.fns.split(",")
with sync_playwright() as p:
    br = p.chromium.launch(headless=True)
    for dist in a.dist.split(","):
        srv, base = am.serve_app(Path(dist)); pg = am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; c = pg.ctx.new_cdp_session(page)
        page.locator("form textarea").first.click(); page.keyboard.type(am.STREAM_PROMPT); page.wait_for_timeout(1500)
        c.send("Profiler.enable"); c.send("Performance.enable"); c.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False}); m = lambda: {x["name"]: x["value"] * 1000 for x in c.send("Performance.getMetrics")["metrics"]}; b = m()
        page.keyboard.press("Enter"); page.wait_for_function("(t) => document.body.innerText.includes(t)", arg=am.STREAM_END, timeout=240000); page.wait_for_timeout(1500); e = m()
        n = collections.Counter()
        for s in c.send("Profiler.takePreciseCoverage")["result"]:
            for fn in s["functions"]:
                k = re.sub(r"\$\d+$", "", fn["functionName"])
                if k in want: n[k] += fn["ranges"][0]["count"]
        print(Path(dist).name, {k: n[k] for k in want}, "script ms", round(e["ScriptDuration"] - b["ScriptDuration"]), "task ms", round(e["TaskDuration"] - b["TaskDuration"]), "edit cards", page.evaluate("document.querySelectorAll('[data-chat-tool-call]').length"), flush=True); pg.close(); srv.shutdown()
    br.close()
