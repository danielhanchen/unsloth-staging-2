"""Does a reply that finishes while the page is hidden keep its last word? Real backend, scripted model (tok0 .. tok99), Chromium.
hidden_reply.py --ref COMMIT [--rounds 3] [--gap 0.2] [--hide 15] [--out DIR]
Per round: a prompt and a second one queued during the reply, first with the tab visible, then with another tab in front (visibilityState hidden).
Compares every reply on the page (runtime state and text) and in the database with what the model sent; exit 1 if any is short."""
import argparse, os, sys, time, json, threading
from pathlib import Path
W = Path(os.environ["WORKSPACE"]); q = argparse.ArgumentParser(); q.add_argument("--ref", required=True); q.add_argument("--rounds", type=int, default=3); q.add_argument("--gap", type=float, default=0.2); q.add_argument("--hide", type=float, default=15); q.add_argument("--n", type=int, default=100); q.add_argument("--rich", action="store_true", help="the harness reply (thinking, code, table, maths): every element after coming back, hidden against watched"); q.add_argument("--size", default="1440x757");  q.add_argument("--out", default="outputs/hidden_reply"); o = q.parse_args()
sys.argv = ["x", "--dists", "x=" + o.ref, "--real", "--turns", "1", "--out", o.out]; src = (W/"scripts/perf/chat_actions_parity.py").read_text().split("def drive(")[0]; exec(compile(src, "parity", "exec"))
WANT = "".join(f"tok{i} " for i in range(o.n))
RICH = REPLY[:]; REPLY[:] = [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None} for i in range(o.n)] + [{"index": 0, "delta": {}, "finish_reason": "stop"}]; am.STREAM_MS = o.gap * 1000
text = lambda m: m["content"] if isinstance(m["content"], str) else "".join(p.get("text") or "" for p in m["content"] if p.get("type") == "text")
SEND = r"""([v, wait]) => new Promise((ok) => { const t = document.querySelector('form textarea'); Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, v); t.dispatchEvent(new Event('input', { bubbles: true }));
  setTimeout(() => { t.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true })); ok(document.visibilityState); }, wait); })"""
PAGE = r"""() => ({ vis: document.visibilityState, replies: [...document.querySelectorAll('[data-role="assistant"]')].slice(-2).map((a) => (a.textContent.match(/tok\d+/g) || []).length), running: !!document.querySelector('.aui-composer-cancel'),
  label: (document.body.innerText.match(/~[\d,.k]+ tokens/i) || [''])[0], scroll: (() => { const v = document.querySelector('.aui-thread-viewport'); return v ? [v.scrollTop, v.scrollHeight, v.clientHeight] : null; })() })"""
bad = 0
class Cdp:
    """Chromium over its own protocol: Playwright keeps every page it drives visible."""
    def __init__(self):
        import tempfile; from websockets.sync.client import connect
        self.dir = tempfile.mkdtemp(prefix="hr_", dir=W/"temp"); exe = next((W/"temp/pw_browsers").glob("chromium-*/chrome-linux*/chrome"))
        self.proc = subprocess.Popen([str(exe), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.dir}", "--no-first-run", "--no-sandbox", "--window-size=1440,900", "--disable-features=IntensiveWakeUpThrottling", "about:blank"], stdout=subprocess.DEVNULL, stderr=open(a.out/"chrome.log", "w"), start_new_session=True)
        f = Path(self.dir)/"DevToolsActivePort"; t0 = time.time()
        while not f.exists() or len(f.read_text().split()) < 2: assert time.time() - t0 < 60; time.sleep(.2)
        port, path = f.read_text().split()[:2]; self.ws = connect(f"ws://127.0.0.1:{port}{path}", max_size=None); self.n = 0
    def send(self, method, params=None, sid=None):
        self.n += 1; n = self.n; self.ws.send(json.dumps({"id": n, "method": method, "params": params or {}, **({"sessionId": sid} if sid else {})}))
        while True:
            m = json.loads(self.ws.recv(timeout=60))
            if m.get("id") == n: assert "error" not in m, m; return m["result"]
    def close(self): self.ws.close(); os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait(); shutil.rmtree(self.dir, ignore_errors=True)
class RawPage:
    def __init__(self, c, init, url): self.c = c; self.t = c.send("Target.createTarget", {"url": "about:blank"})["targetId"]; self.s = c.send("Target.attachToTarget", {"targetId": self.t, "flatten": True})["sessionId"]; c.send("Page.enable", {}, self.s); w, h = map(int, o.size.split("x")); c.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False}, self.s); [c.send("Page.addScriptToEvaluateOnNewDocument", {"source": i}, self.s) for i in init]; c.send("Page.navigate", {"url": url}, self.s)
    def on(self, *x): pass
    def evaluate(self, fn, arg=None):
        r = self.c.send("Runtime.evaluate", {"expression": f"({fn})({json.dumps(arg)})" if "=>" in fn else fn, "awaitPromise": True, "returnByValue": True}, self.s); assert "exceptionDetails" not in r, r; return r["result"].get("value")
    def bring_to_front(self): self.c.send("Target.activateTarget", {"targetId": self.t})
    def reload(self): self.c.send("Page.reload", {}, self.s)
    def screenshot(self, path): Path(path).write_bytes(base64.b64decode(self.c.send("Page.captureScreenshot", {}, self.s)["data"]))
class Ctx:
    def __init__(self): self.init = []
    def grant_permissions(self, *x, **k): pass
    def add_init_script(self, s): self.init.append(s)
    def close(self): pass
class Hid(Real):
    def window(self):
        p = RawPage(CH, self.ctx.init, f"{self.base}/chat?thread={self.tid}"); t0 = time.time()
        while not p.evaluate("(id) => !!document.querySelector('form textarea') && document.querySelectorAll('[data-role]').length > 1 && (localStorage.getItem('unsloth_chat_external_providers') || '').includes(id)", self.pid): assert time.time() - t0 < 120, "not loaded"; time.sleep(.5)
        time.sleep(3); return p
CH = Cdp()
if True:
    br = type("B", (), {"new_context": staticmethod(lambda **k: Ctx())})
    pg = Hid(br, "hid", o.ref); page = pg.page; two = RawPage(CH, [], "about:blank")
    try:
        if o.rich:
            REPLY[:] = RICH; snaps = {}; shots = {}
            for r in range(o.rounds):
                for mode in ("visible", "hidden"):
                    page = RawPage(CH, pg.ctx.init, f"{pg.base}/chat"); page.bring_to_front(); time.sleep(8)
                    if mode == "hidden": two.bring_to_front()
                    time.sleep(o.hide); assert page.evaluate("document.visibilityState") == mode
                    for i, x in enumerate(("Show me everything.", "And once more, please.")):
                        n = len(pg.model.asked); page.evaluate(SEND, [x, 600]); t0 = time.time()
                        while len(pg.model.asked) == n and time.time() - t0 < 60: time.sleep(.1)
                        time.sleep(len(RICH) * o.gap + 8); assert not page.evaluate("() => !!document.querySelector('.aui-composer-cancel')"), "still running"
                    page.bring_to_front(); time.sleep(5); key = f"{r}_{mode}"; page.evaluate("() => { const v = document.querySelector('.aui-thread-viewport'); window.__was = [v.scrollTop, v.scrollHeight] }"); snaps[key] = page.evaluate(SNAP, False) + ["SCROLL %s" % page.evaluate("() => window.__was"), "LABEL " + (page.evaluate("() => (document.body.innerText.match(/~[\\d,.k]+ tokens/i) || [''])[0]"))]; page.screenshot(str(a.out/f"rich_{key}.png")); CH.send("Target.closeTarget", {"targetId": page.t})
                    print(key, "elements", len(snaps[key]), snaps[key][-2:], flush=True)
            ref = snaps["0_visible"]; json.dump(snaps, open(a.out/"rich.json", "w"))
            for k, v in snaps.items():
                d = [x for x in difflib.unified_diff(ref, v, "watched", k, lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]; print(f"{k}: {len(d)} different lines", *[x[:260] for x in d[:12]], sep="\n   ", flush=True); bad += k.endswith("hidden") and bool(d)
            o.rounds = 0
        PAGE2 = r"""() => { const v = document.querySelector('.aui-thread-viewport'), rows = [...document.querySelectorAll('.aui-thread-root [data-role]')]; return { vis: document.visibilityState, label: (document.body.innerText.match(/~[\d,.k]+ tokens/i) || [''])[0], scroll: v ? [Math.round(v.scrollTop), v.scrollHeight, v.clientHeight] : null,
          rows: rows.map((r) => { const b = r.getBoundingClientRect(); return [r.dataset.role[0], Math.round(b.top), Math.round(b.height), (r.textContent.match(/tok\d+/g) || []).length, r.innerText.replace(/\s+/g, ' ').slice(-22)]; }), tail: (() => { if (!v) return null; const last = rows.at(-1), out = []; for (let e = last; e && e !== v; e = e.parentElement) for (let n = e.nextElementSibling; n; n = n.nextElementSibling) { const b = n.getBoundingClientRect(), c = getComputedStyle(n); out.push([n.tagName, (n.className || '').toString().slice(0, 60), Math.round(b.top), Math.round(b.height), c.marginTop + '/' + c.marginBottom + '/' + c.paddingBottom, (n.getAttribute('style') || '').slice(0, 80)]); } const cp = document.querySelector('form')?.getBoundingClientRect(); out.push(['composer', Math.round(cp.top), Math.round(cp.height)]); return out; })(), kids: v ? [...v.querySelectorAll('[style*="height"]')].slice(0, 8).map((e) => e.className.toString().slice(0, 40) + '|' + e.getAttribute('style').slice(0, 90)) : null }; }"""
        def ask(x): n = len(pg.model.asked); page.evaluate(SEND, [x, 600]); return n
        def until(n, t=150):
            t0 = time.time()
            while len(pg.model.asked) < n and time.time() - t0 < t: time.sleep(.05)
            return len(pg.model.asked) >= n
        for r in range(o.rounds):
            for mode in ("visible", "hidden"):
                page = RawPage(CH, pg.ctx.init, f"{pg.base}/chat"); page.bring_to_front(); time.sleep(8); known = {t["id"] for t in pg.cm.api_get(pg.s, "/api/chat/threads").get("threads", [])}
                if mode == "hidden": two.bring_to_front()
                time.sleep(o.hide); vis = page.evaluate("document.visibilityState"); assert vis == mode, (vis, mode)
                n = ask("Count for me."); assert until(n + 1), "never asked"; time.sleep(6 * o.gap + .5); ask("And once more."); assert until(n + 2), "second never asked"; time.sleep(o.n * o.gap + 4)
                now = page.evaluate(PAGE2); page.bring_to_front(); shots = []
                for w in (.3, 1, 3, 6): time.sleep(w); shots.append(page.evaluate(PAGE2))
                page.screenshot(str(a.out/f"{r}_{mode}.png")); new = [t for t in pg.cm.api_get(pg.s, "/api/chat/threads").get("threads", []) if t["id"] not in known]; msgs = pg.cm.api_get(pg.s, f"/api/chat/threads/{new[0]['id']}/messages")["messages"]; full = sum(len(text(m)) for m in msgs)
                print(f"\nround {r} {mode}: stored {[len(text(m)) for m in msgs]} = {full/4:.2f} tokens", flush=True); print("  while away", now["label"], now["scroll"], now["rows"])
                for w, x in zip((.3, 1.3, 4.3, 10.3), shots): print(f"  back {w:4} s", x["label"], x["scroll"], x["rows"], x["tail"] if w > 10 else "", flush=True)
                short = [len(text(m)) for m in msgs if m["role"] == "assistant"] != [len(WANT)] * 2; bad += short; page.reload(); time.sleep(8); x = page.evaluate(PAGE2); print("  after reload", x["label"], x["scroll"], x["rows"]); CH.send("Target.closeTarget", {"targetId": page.t})
    finally: pg.close(); CH.close()
print("SHORT REPLIES" if bad else "all replies whole"); sys.exit(1 if bad else 0)
