"""Same chat, same clicks, two builds: does every message look the same after each step?
chat_actions_parity.py --dists main=D,main2=D,pr=D [--turns 40] [--engine chromium|webkit|firefox] [--out DIR]
Steps: open, send, mid-reply (all rows but the last), reply done, second reply, retry, previous / next branch, edit prompt open / typed / cancelled / sent,
edit reply open / cancelled, copy, delete, a message lost by the server, reload, reply after it, stop mid-reply (last: its prompt keeps the stub waiting for good). After each: tag, class, attributes and text of every mounted row, ids and durations masked.
--real: each arm is NAME=COMMIT: that commit's own backend (temp/dists/bk-*) and built frontend (temp/dists/<sha12>), a fresh home, and a saved connection to a scripted model, so the server runs and stores the replies; adds a partly written reply that is stopped and a second window that deletes a reply.
Code blocks are compared by painted colour, not by class. First dist is the reference; exit 1 if any step differs or a step could not run."""
import argparse, base64, difflib, http.server, json, os, re, shutil, signal, socket, sqlite3, subprocess, sys, threading, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--dists", required=True); ap.add_argument("--turns", type=int, default=40); ap.add_argument("--real", action="store_true"); ap.add_argument("--python", default="outputs/ui_evidence/24920/home_before/unsloth_studio/bin/python"); ap.add_argument("--opens", type=int, default=0, help="with --real: only open the chat this many times per arm, a fresh Studio each time, arms alternating; prints the page's stack if it freezes"); ap.add_argument("--only", default="", help="comma list of steps; the rest are skipped"); ap.add_argument("--engine", default="chromium")
ap.add_argument("--repo", type=Path, default=Path(os.environ["WORKSPACE"])/"wt_gate"); ap.add_argument("--out", type=Path, default=Path("outputs/chat_actions")); a = ap.parse_args()
sys.path.insert(0, str(a.repo/"tests/studio")); sys.path.insert(1, os.environ["WORKSPACE"])
import _area_matrix as am
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
a.out.mkdir(parents=True, exist_ok=True)
SNAP = r"""(skipLast) => { const DROP = /^(id|style|for|aria-controls|aria-labelledby|aria-describedby|aria-activedescendant|data-message-id|data-turn-id|data-gate.*)$/;
  const rows = [...document.querySelectorAll('.aui-thread-root [data-role]')], gone = skipLast ? rows.pop() : null, out = [];
  const mask = (s) => s.replace(/\b\d+(\.\d+)?\s?(ms|s|m|tok\/s)\b/g, '#').replace(/[:«]r[0-9a-z]+[:»]/g, 'ID').replace(/[0-9a-f]{8}-[0-9a-f-]{20,}/g, 'ID').replace(/\d{1,2}:\d{2}(:\d{2})?\s?[AP]M/g, 'TIME');
  const paint = (code, d) => { const w = document.createTreeWalker(code, NodeFilter.SHOW_TEXT); let n, key = null, run = ''; const flush = () => { if (run) out.push(' '.repeat(d) + 'CODE ' + key + ' ' + JSON.stringify(run)); run = ''; };
    while ((n = w.nextNode())) { const e = n.parentElement, s = getComputedStyle(e); let bg = '', deco = ''; for (let p = e; p && p !== code; p = p.parentElement) { const q = getComputedStyle(p); if (!bg && q.backgroundColor !== 'rgba(0, 0, 0, 0)') bg = q.backgroundColor; if (!deco && q.textDecorationLine !== 'none') deco = q.textDecorationLine; }
      const k = [s.color, bg, s.fontStyle, s.fontWeight, deco].join('|'); for (const ch of n.data) { if (ch === '\n' || ch === ' ') { run += ch; continue; } if (k !== key) { const keep = run; if (keep.trim() || key === null) flush(); key = k; } run += ch; } } flush();
    out.push(' '.repeat(d) + 'LINES ' + [...code.children].map((l) => { const b = getComputedStyle(l, '::before'); return b.color + b.content; }).join(',')); };
  const walk = (n, d) => { if (n.nodeType === 1 && n.matches('pre code')) { paint(n, d); return; } if (n.nodeType === 3) { const t = n.data.trim(); if (t) out.push(' '.repeat(d) + mask(t)); return; } if (n.nodeType !== 1 || n === gone) return; if (n.tagName === 'TEXTAREA') out.push(' '.repeat(d) + 'VALUE ' + mask(n.value));
    out.push(' '.repeat(d) + n.tagName.toLowerCase() + [...n.attributes].filter((x) => !DROP.test(x.name)).map((x) => ' ' + x.name + '=' + mask(x.value)).sort().join('')); for (const c of n.childNodes) walk(c, d + 1); };
  walk(document.querySelector('.aui-thread-root'), 0); return out; }"""
class Api(am.Api):
    """Keeps the chat as studio_db.sync_chat_messages does: upsert by id, prune, tombstones, and 409 `missing` for an unknown storedMessageIds entry (nothing written)."""
    def __init__(self, turns):
        super().__init__(turns); self.gone, self.log, self.unread = set(), [], []; type(self).last = self
    def handle(self, route):
        req = route.request; path = urlparse(req.url).path; root = f"/api/chat/threads/{self.rec['id']}/messages"
        ok = lambda b: route.fulfill(status=200, content_type="application/json", body=json.dumps(b))
        if req.method != "PUT" or not path.startswith(root): return super().handle(route)
        raw = req.post_data or "{}"; b = json.loads(raw); at = {m["id"]: i for i, m in enumerate(self.msgs)}
        def put(m):
            if m["id"] in self.gone: return
            if m["id"] in at: self.msgs[at[m["id"]]] = m
            else: at[m["id"]] = len(self.msgs); self.msgs.append(m)
        if path != root: self.log.append(("one", len(raw), 1, 0, 200)); put(b); return ok(b)
        lost = set(b.get("storedMessageIds") or []) - set(at) - self.gone
        self.log.append(("chat", len(raw), len(b["messages"]), len(b.get("storedMessageIds") or []), 409 if lost else 200))
        if lost: return route.fulfill(status=409, content_type="application/json", headers={"X-Unsloth-Conflict-Kind": "missing"}, body='{"detail":"the thread no longer holds messages saved before"}')
        for m in b["messages"]: put(m)
        if b.get("pruneMissing"):
            sent = {m["id"] for m in b["messages"]}; named = set(b.get("deletedMessageIds") or []); drop = {i for i in at if i not in sent and (not named or i in named)}
            self.gone |= drop & named; self.msgs[:] = [m for m in self.msgs if m["id"] not in drop]
        return ok({"messages": [] if "echoMessages=false" in req.url else self.msgs})
def stored(api):
    """What the server holds, ids as positions, clocks masked."""
    n = {m["id"]: i for i, m in enumerate(api.msgs)}; t = lambda s: re.sub(r'"(\w*(?:[tT]ime|Ms|At|Duration|duration|tokensPerSecond|perSecond|ms))": ?[\d.]+', r'"\1": "#"', s)
    for i in sorted(n, key=len, reverse=True): t = (lambda f, i: lambda s: f(s).replace(i, f"M{n[i]}") if len(i) > 4 else f(s))(t, i)
    uid = lambda s: re.sub(r'"reasoningDurations": \[[^\]]*\]', '"reasoningDurations": "#"', re.sub(r'\b[0-9a-f]{16}\b', 'PID', re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f-]{20,}', 'UID', s)))
    return [uid(t(json.dumps({k: m.get(k) or None for k in ("id", "parentId", "role", "content", "attachments", "metadata")}, sort_keys=True))) for m in api.msgs]
am.Page.__init__.__globals__["Api"] = Api
class Plain:
    """Firefox and WebKit have no clipboard permission and no CDP; the page set-up asks for both."""
    def __init__(self, br): self.br = br
    def new_browser_cdp_session(self): return None
    def new_context(self, **k):
        c = self.br.new_context(**k); c.grant_permissions = lambda *x, **y: None; return c
REPLY = [f["choices"][0] for f in am.stream_frames() if f.get("choices")]
class Model(http.server.BaseHTTPRequestHandler):
    """The saved connection's server: the harness reply, or a few words and then nothing until the caller hangs up."""
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass
    def do_GET(self): b = json.dumps({"object": "list", "data": [{"id": "parity-model", "object": "model"}]}).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"); last = json.dumps([m for m in body.get("messages", []) if m.get("role") == "user"][-1:]); wait = am.WAIT_PROMPT in last; self.server.asked.append(len(body.get("messages", [])))
        if not body.get("stream"): b = json.dumps({"id": "gate", "object": "chat.completion", "created": 0, "model": "parity-model", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Title"}, "finish_reason": "stop"}]}).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
        def out(c): self.wfile.write(b"data: " + json.dumps({"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": "parity-model", "choices": [c]}).encode() + b"\n\n"); self.wfile.flush(); time.sleep(am.STREAM_MS / 1000)
        try:
            if wait:
                for w in ("Let ", "me ", "think ", "PART-WAY"): out({"index": 0, "delta": {"content": w}, "finish_reason": None})
                for _ in range(1200): self.wfile.write(b": wait\n\n"); self.wfile.flush(); time.sleep(0.25)
            for c in REPLY: out(c)
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except OSError: pass
def sh(*c, **k): return subprocess.run(c, check=True, capture_output=True, text=True, **k).stdout.strip()
class Real:
    """One arm: its backend and frontend, a fresh home and the seeded chat; the same members as the harness page."""
    live = []
    def __init__(self, br, name, ref):
        Real.live.append(self); W = Path(os.environ["WORKSPACE"]); sha = sh("git", "-C", str(W/"unsloth"), "rev-parse", ref + "^{commit}"); src = W/f"temp/dists/bk-{sha[:12]}"; dist = W/f"temp/dists/{sha[:12]}"; assert (dist/"index.html").is_file(), f"no build {dist}"
        if not (src/"studio/backend/run.py").is_file(): sh("git", "-C", str(W/"unsloth"), "worktree", "add", "--detach", "--force", str(src), sha)
        assert sh("git", "-C", str(src), "rev-parse", "HEAD") == sha
        self.home = W/"temp/real_homes"/f"{name}_{a.engine}_{os.getpid()}"; shutil.rmtree(self.home, ignore_errors=True); self.home.mkdir(parents=True)
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k)}; env |= {"PYTHONPATH": str(src), "UNSLOTH_STUDIO_HOME": str(self.home), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "HF_HOME": str(self.home/"hf"), "XDG_CACHE_HOME": str(self.home/"xdg"), "UNSLOTH_CPU_THREADS": "4"}
        py = str(W/a.python); at = sh(py, "-c", "import studio,unsloth_cli;print(list(studio.__path__)[0], unsloth_cli.__file__)", env=env, cwd=str(self.home)); assert at.count(str(src)) == 2, at
        self.proc = subprocess.Popen([py, str(src/"studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(dist)], cwd=str(self.home), env=env, stdout=open(a.out/f"studio_{name}_{a.engine}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        base = f"http://127.0.0.1:{port}"; t0 = time.time()
        while True:
            try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
            except Exception:
                assert self.proc.poll() is None, "the backend stopped"; assert time.time() - t0 < 900, "the backend did not start"; time.sleep(1)
        print(f"{name}: backend {sha[:12]} up in {time.time()-t0:.0f} s on {port}", flush=True)
        self.model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model); self.model.asked = []; threading.Thread(target=self.model.serve_forever, daemon=True).start()
        from pr_ui_scenes import _common as cm
        self.cm, self.s = cm, cm.studio_session(base, self.home, "parity-password-1")
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
        pub = serialization.load_pem_public_key(cm.api_get(self.s, "/api/providers/public-key")["public_key"].encode()); enc = base64.b64encode(pub.encrypt(b"sk-parity", padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), None))).decode()
        pid = cm.api_post(self.s, "/api/providers/", {"provider_type": "vllm", "display_name": "Parity", "base_url": f"http://127.0.0.1:{self.model.server_port}/v1", "models": ["parity-model"], "available_models": ["parity-model"], "encrypted_api_key": enc})["id"]; ck = f"external::{pid}::parity-model"
        rec, msgs = am.thread(a.turns); rec["modelId"] = ck; self.tid, self.want = rec["id"], len(msgs); cm.api_post(self.s, "/api/chat/threads", rec); self.put({"messages": msgs}); self.pid = pid
        from studio_test_kit.auth import seed_init_script
        off = {f"unsloth_chat_{k}": "false" for k in ("auto_title", "tools_enabled", "code_tools_enabled", "mcp_enabled", "confirm_tool_calls", "deep_research_enabled")}
        init = seed_init_script(type("A", (), {"access_token": self.s.access_token, "refresh_token": self.s.refresh_token})(), [], True, {**off, "unsloth_chat_reasoning_enabled": "true", "unsloth_chat_last_external_checkpoint": ck, "unsloth_window_material": am.material_storage(am.app_modes()[0]["set"]), "theme": "light"})
        self.ctx = br.new_context(viewport={"width": 1440, "height": 900}); self.ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=base); self.ctx.add_init_script(init); self.ctx.add_init_script("window.__gateStreamDone = true"); self.base = base; self.errors = []; self.log = []; self.api = self; self.page = self.window(); self.page.on("response", self.wire)
    def window(self):
        p = self.ctx.new_page(); p.set_default_timeout(45000); p.on("pageerror", lambda e: self.errors.append(str(e)[:200])); p.on("crash", lambda *_: print("   PAGE CRASHED", flush=True)); con = []; p.on("console", lambda m: m.type in ("error", "warning") and con.append(m.text[:300])); dbg = self.ctx.new_cdp_session(p) if a.engine == "chromium" else None; paused = []
        if dbg: dbg.on("Debugger.paused", lambda e: (paused.append(e), dbg.send("Debugger.resume") if False else None)); dbg.send("Debugger.enable")
        t0 = time.time(); p.goto(f"{self.base}/chat?thread={self.tid}", wait_until="load", timeout=120000)
        try: p.wait_for_function(am.THREAD_LOADED, arg=self.want, timeout=90000)
        except Exception:
            print("   NOT LOADED after", round(time.time() - t0), "s; page errors", self.errors[:3], "console", con[-5:], flush=True)
            if any("ERR_NETWORK_CHANGED" in c for c in con) and not getattr(self, "again", 0):
                self.again = 1; print("   the machine's network changed while loading: opening again", flush=True); p.close(); return self.window()
            for _ in range(4 if dbg else 0):
                n = len(paused); dbg.send("Debugger.pause"); t1 = time.time()
                while len(paused) == n and time.time() - t1 < 15: p.context.pages and time.sleep(0.2); dbg.send("Runtime.getIsolateId")
                if len(paused) > n: print("   STACK " + " < ".join(f"{f['functionName'] or '?'}@{f['url'].rsplit('/', 1)[-1]}:{f['location']['lineNumber'] + 1}:{f['location'].get('columnNumber', 0) + 1}" for f in paused[-1]["callFrames"][:25]), flush=True); dbg.send("Debugger.resume"); time.sleep(1)
                else: print("   no JavaScript ran for 15 s (idle or stuck outside JavaScript)", flush=True); break
            print("   rows", p.evaluate("() => [document.querySelectorAll('[data-role]').length, document.querySelector('[data-role]')?.getAttribute('aria-setsize'), document.title, location.href, document.body.innerText.slice(0, 300)]"), flush=True); raise
        self.opened = time.time() - t0
        if dbg: dbg.detach()
        p.wait_for_function("(id) => (localStorage.getItem('unsloth_chat_external_providers') || '').includes(id)", arg=self.pid, timeout=60000); return p
    def put(self, body): urllib.request.urlopen(urllib.request.Request(f"{self.s.base_url}/api/chat/threads/{self.tid}/messages", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {self.s.access_token}", "Content-Type": "application/json"}, method="PUT"), timeout=300).read()
    def wire(self, r):
        path = urlparse(r.url).path; root = f"/api/chat/threads/{self.tid}/messages"
        if path.startswith("/api/inference/chat-runs") and r.request.method == "POST" and path.endswith("chat-runs"): self.log.append(("run", len(r.request.post_data or ""), 0, 0, r.status)); return
        if not path.startswith(root): return
        if r.request.method == "GET": self.log.append(("read-one" if path != root else "read-all", int(r.headers.get("content-length") or 0), 0, 0, r.status)); return
        raw = r.request.post_data or "{}"; b = json.loads(raw); self.log.append(("one", len(raw), 1, 0, r.status) if path != root else ("chat", len(raw), len(b["messages"]), len(b.get("storedMessageIds") or []), r.status))
    @property
    def msgs(self): return self.cm.api_get(self.s, f"/api/chat/threads/{self.tid}/messages")["messages"]
    def lose(self):
        lost = self.msgs[3]; c = sqlite3.connect(self.home/"studio.db", timeout=60); c.execute("delete from chat_messages where id = ?", (lost["id"],)); c.commit(); c.close(); return lost
    def close(self):
        self.ctx.close(); self.model.shutdown()
        try: os.killpg(self.proc.pid, signal.SIGTERM); self.proc.wait(30)
        except Exception: os.killpg(self.proc.pid, signal.SIGKILL)
        shutil.rmtree(self.home, ignore_errors=True)
def drive(br, base, ref=None):
    if a.engine != "chromium": br = Plain(br)
    pg = Real(br, name, ref) if a.real else am.Page(br, base, a.turns, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.set_default_timeout(45000); shots, up = {}, {}
    root = page.locator(".aui-thread-root"); box = page.locator("form textarea").first
    def calm(ms=1200): page.mouse.move(1435, 450); page.wait_for_timeout(ms)
    def snap(name, skip=False):
        shots[name] = page.evaluate(SNAP, skip); api = pg.api; up[name] = api.log[:]; api.log.clear()
        if not skip: shots["SERVER " + name] = stored(api)
    def btn(name, nth=-1):
        b = root.get_by_role("button", name=name, exact=True); return b.last if nth == -1 else b.nth(nth)
    def hover(role): page.locator(f'[data-role="{role}"]').last.scroll_into_view_if_needed(); page.locator(f'[data-role="{role}"]').last.hover(); page.wait_for_timeout(350)
    def click(role, name): hover(role); btn(name).click(); page.wait_for_timeout(250)
    def done(): page.wait_for_function(am.STREAMED, arg=am.STREAM_END, timeout=180000); calm(2500)
    def send(text): box.click(); page.keyboard.type(text); page.keyboard.press("Enter")
    def step(name, fn, skip=False):
        if a.only and name not in a.only.split(","): return
        try: fn(); snap(name, skip)
        except Exception as e: shots[name] = ["FAILED " + str(e).splitlines()[0][:200]]
    calm(); snap("open")
    step("mid-reply", lambda: (send(am.STREAM_PROMPT), page.wait_for_function("() => { const l = [...document.querySelectorAll('[data-role=assistant]')].pop(); return !!document.querySelector('.aui-composer-cancel') && l.textContent.length > 900 }", timeout=90000)), True)
    step("reply done", done)
    step("second reply", lambda: (send("And once more, please."), page.wait_for_selector(".aui-composer-cancel"), done()))
    step("retry", lambda: (click("assistant", "Refresh"), page.wait_for_selector(".aui-composer-cancel"), done()))
    step("previous branch", lambda: (click("assistant", "Previous"), calm()))
    step("next branch", lambda: (click("assistant", "Next"), calm()))
    step("copy", lambda: (click("assistant", "Copy"), page.wait_for_timeout(200)))
    calm(3500)
    step("edit reply open", lambda: (click("assistant", "Edit response"), calm(600)))
    step("edit reply cancelled", lambda: (page.keyboard.press("Escape"), calm(600)))
    step("edit prompt open", lambda: (click("user", "Edit"), calm(600)))
    step("edit prompt typed", lambda: (page.locator('[data-role="user"] textarea, .aui-edit-composer-root textarea, .aui-edit-composer-input').last.fill("A changed prompt."), calm(600)))
    step("edit prompt cancelled", lambda: (page.keyboard.press("Escape"), calm(600)))
    step("edit prompt sent", lambda: (click("user", "Edit"), page.locator('[data-role="user"] textarea, .aui-edit-composer-root textarea, .aui-edit-composer-input').last.fill("A changed prompt."), page.keyboard.press("Enter"), page.wait_for_selector(".aui-composer-cancel"), done()))
    step("prompt previous branch", lambda: (click("user", "Previous"), calm()))
    step("delete", lambda: (click("assistant", "Delete"), page.wait_for_timeout(500), page.get_by_role("alertdialog").get_by_role("button").last.click() if page.get_by_role("alertdialog").count() else None, calm(1500)))
    def lose(): lost = pg.api.lose() if a.real else pg.api.msgs.pop(3); page.wait_for_timeout(100); send("One more after a loss."); page.wait_for_selector(".aui-composer-cancel"); done(); assert any(m["id"] == lost["id"] for m in pg.api.msgs), "the lost message did not come back"
    step("server lost a message", lose)
    step("after the loss", lambda: (send("And the next one."), page.wait_for_selector(".aui-composer-cancel"), done()))
    step("reloaded", lambda: (page.reload(wait_until="load"), page.wait_for_function(am.THREAD_LOADED, arg=2 * a.turns), calm(2500)))
    step("reply after reload", lambda: (send("After the reload."), page.wait_for_selector(".aui-composer-cancel"), done()))
    if not a.real: step("stopped", lambda: (send(am.WAIT_PROMPT), page.wait_for_function(am.PENDING), page.locator(".aui-composer-cancel").first.click(), calm(2000)))
    else:
        step("stopped part-way", lambda: (send(am.WAIT_PROMPT), page.wait_for_function("() => [...document.querySelectorAll('[data-role=assistant]')].pop().textContent.includes('PART-WAY')", timeout=90000), page.wait_for_timeout(1500), page.locator(".aui-composer-cancel").first.click(), page.wait_for_selector(".aui-composer-cancel", state="detached"), calm(3000)))
        step("reply after a stop", lambda: (send("After the stop."), page.wait_for_selector(".aui-composer-cancel"), done()))
        def other():
            pg.want = len(pg.msgs) - 4; two = pg.window(); two.wait_for_timeout(2500); r = two.locator('[data-role="assistant"]').last; r.scroll_into_view_if_needed(); r.hover(); two.wait_for_timeout(400); two.locator(".aui-thread-root").get_by_role("button", name="Delete", exact=True).last.click(); two.wait_for_timeout(500)
            if two.get_by_role("alertdialog").count(): two.get_by_role("alertdialog").get_by_role("button").last.click()
            two.wait_for_timeout(1500); two.mouse.move(1435, 450); calm(20000); two.wait_for_timeout(500); shots["OTHER WINDOW after its delete"] = two.evaluate(SNAP, False); pg.two = two
        step("deleted in another window", other)
        step("reply after that delete", lambda: (send("After the other window."), page.wait_for_selector(".aui-composer-cancel"), done()))
        def both(): pg.two.wait_for_timeout(20000); shots["OTHER WINDOW after the reply"] = pg.two.evaluate(SNAP, False)
        step("other window caught up", both)
        print(f"   {name}: replies stored as run by the server: {sum('serverManaged' in json.dumps(m.get('metadata') or {}) for m in pg.msgs)}; asked the model {len(pg.model.asked)} times with messages {pg.model.asked}", flush=True)
    for k, v in up.items(): v and print(f"   upload {name:8} {k:24} " + "  ".join(f"{w}:{n/1000:.1f}kB/{c}msg" + (f"+{l}left out" if l else "") + ("" if r == 200 else f" {r}") for w, n, c, l, r in v), flush=True)
    page.screenshot(path=str(a.out/f"{name}_{a.engine}.png")); errs = pg.errors[:5]; pg.close(); return shots, errs
names, runs = [], {}
if a.opens:
    with sync_playwright() as p:
        br = getattr(p, a.engine).launch(headless=True); br = br if a.engine == "chromium" else Plain(br)
        for i in range(a.opens):
            for spec in a.dists.split(","):
                name, d = spec.split("=", 1); pg = None
                try: pg = Real(br, name, d); print(f"OPEN {i} {name} {pg.opened:.1f} s, rows on screen {pg.page.locator('[data-role]').count()}", flush=True)
                except Exception as e: print(f"OPEN {i} {name} FAILED {str(e).splitlines()[0][:160]}", flush=True)
                finally:
                    for x in ([pg] if pg else Real.live[-1:]):
                        try: x.close()
                        except Exception as e: print("   close:", repr(e)[:120])
    sys.exit(0)
with sync_playwright() as p:
    br = getattr(p, a.engine).launch(headless=True)
    for spec in a.dists.split(","):
        name, d = spec.split("=", 1); names.append(name); srv, base = (None, None) if a.real else am.serve_app(Path(d)); 
        try: runs[name] = drive(br, base, d)
        except Exception as e: print(f"{name} DID NOT RUN: {str(e).splitlines()[0][:200]}", flush=True); names.remove(name); a.lost = getattr(a, "lost", 0) + 1; a.real and Real.live[-1].close(); continue
        print(name, {k: len(v) for k, v in runs[name][0].items()}, "page errors", runs[name][1], flush=True); (a.out/f"snaps_{a.engine}.json").write_text(json.dumps({n: r[0] for n, r in runs.items()}))
    br.close()
ref, bad = runs[names[0]][0], getattr(a, "lost", 0)
for n in names[1:]:
    for k, v in ref.items():
        o = runs[n][0].get(k, ["MISSING"]); failed = v[0].startswith("FAILED") or o[0].startswith("FAILED"); diff = [x for x in difflib.unified_diff(v, o, lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]
        ok = not diff and not failed; bad += not ok; print(f"{'same' if ok else 'NOT RUN' if failed else 'DIFFERS':8} {names[0]} vs {n}: {k}" + ("" if ok else f"  {len(diff)} lines  " + " | ".join(x[:140] for x in (diff[:4] if not failed else [v[0][:200], o[0][:200]]))), flush=True)
    bad += runs[n][1] != runs[names[0]][1]
(a.out/f"snaps_{a.engine}.json").write_text(json.dumps({n: r[0] for n, r in runs.items()})); print("RESULT", "FAIL" if bad else "PASS", bad); sys.exit(1 if bad else 0)
