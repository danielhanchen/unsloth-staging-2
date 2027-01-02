import json, sys, os, runpy
def arm(): d = sys.argv[sys.argv.index("--dist") + 1]; return {"0": "base", "1": "sub", "2": "fix"}.get(d.split("_")[-1]) or d.rsplit("/", 1)[-1]
def say(*x): print("  ", arm(), *x, flush=True)
FOCUS = "window.dispatchEvent(new Event('focus'))"; CHAT = "/chat?thread=chat-0"
N = 150; path = lambda i: f"src/part{i % 6}/file{i}.py"; old = lambda i: "\n".join(f"value_{j} = {i + j}" for j in range(20)); S = dict(rows=0, commit=0, net=0, drop=0)
def calls(): return [dict(type="tool-call", toolCallId=f"c{i}", toolName="edit_file", args=(a := dict(path=path(i), edits=[dict(old_string=old(i), new_string=old(i).replace(f"value_3 = {i + 3}", "value_3 = 0"))])), argsText=json.dumps(a), result=f"Edited {path(i)}") for i in range(N)]
DIFF = lambda i: "@@ -1,20 +1,20 @@\n" + "".join(f" value_{j} = {i + j}\n" for j in range(3)) + f"-value_3 = {i + 3}\n+value_3 = 0\n"
def git(): return dict(writable=True, branch="main", head="a" * 40, remote=None, remoteUrl=None, published=False, upstream=None, ahead=S["rows"], behind=0, incoming=0, canUpdate=False, rewritten=False, mainBranch=True, replying=[], inUse=False, operation=None, conflicts=0, changed=60 if S["rows"] else 0, hidden=0, large=[], secret=[], leftOut=0, hooks=False, identity=True, worktree=False, last=dict(sha="a" * 40, subject="First commit of the day", undoable=False) if S["rows"] != 1 else None, stamps={})
COMMITS = [dict(sha=f"{i:040x}", parents=[f"{i + 1:040x}"] + ([f"{i + 7:040x}"] if i % 9 == 0 else []), author=f"Author {i % 7}", avatar=None, date=1766000000 - i * 3600, subject=f"Change number {i} of the project", pull=None, refs=[], local=False) for i in range(600)]
def routes(p):
    def proj(r):
        u = r.request.url.split("?")[0]; tail = u.split("/projects/proj-0/")[1]
        if r.request.method != "GET": return r.fallback()
        if tail == "git/log" or tail.endswith("/log"):
            import urllib.parse as up; q = up.parse_qs(up.urlparse(r.request.url).query); s, l = int(q["skip"][0]), int(q["limit"][0]); return r.fulfill(json=dict(commits=COMMITS[s:s + l], more=s + l < 600, total=600, compared=None, github=None))
        if tail == "git": return r.fulfill(json=git())
        if tail.endswith("changes"): return r.fulfill(json=dict(repo=True, branch="main", base=None, changes=[dict(path=path(i), status="modified", added=3, removed=1) for i in range(60)] if S["rows"] else [], truncated=False))
        if "pull" in tail: return r.fulfill(json=dict(pulls=[], available=False))
        return r.fallback()
    p.route("**/api/chat/projects/proj-0/**", proj)
    def projects(r):
        if r.request.method != "GET": return r.fallback()
        x = r.fetch(); d = x.json(); l = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
        for q in l:
            if q["id"] == "proj-0": q.update(workingFolder="/repo", workingFolderStatus="ok", workingFolderBranch=None if S.get("nobranch") else "main")
        r.fulfill(response=x, json=d)
    p.route("**/api/chat/projects", projects); p.route("**/api/chat/projects?*", projects)
    def msgs(r):
        if r.request.method != "GET": return r.fallback()
        x = r.fetch(); d = x.json(); l = d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "role" in v[0]), [])
        a = [m for m in l if m["role"] == "assistant"]
        if a: a[-1]["content"] = calls() + [c for c in a[-1]["content"] if c.get("type") == "text"][:1]
        r.fulfill(response=x, json=d)
    p.route("**/api/chat/threads/chat-0/messages*", msgs)
    def net(r):
        S["net"] += 1; b = json.loads(r.request.post_data); ps = list(dict.fromkeys(e["path"] for e in b["edits"])); f = [dict(path=q, status="modified", added=1, removed=1, diff=DIFF(int(q.split("file")[1][:-3])), truncated=False) for q in ps]; r.fulfill(json=dict(files=f, latest=f))
    p.route("**/api/chat/threads/*/net-changes", net)
def tabs(surface):
    t = [dict(id="t0", chat="single:chat-0", history=[dict(kind="surface", surface=surface)], index=0, title="", favicon=None, openKey=f"surface:{surface}", zoom=1, customTitle=None, muted=False, pinnedId=None)]
    return "if (window === top && !sessionStorage.getItem('unsloth_browser_tabs')) sessionStorage.setItem('unsloth_browser_tabs', %s);" % json.dumps(json.dumps(dict(version=1, tabs=t, chats={"single:chat-0": dict(open=True, activeTabId="t0", fullView=False, floating=False)}, shown="single:chat-0")))
def edits_ready(p):
    S.update(rows=1); p.wait_for_selector("[data-edits-file]", timeout=20000); p.wait_for_timeout(1500); say("edited files shown", p.locator("[data-edits-file]").count(), "comparisons", S["net"])
def hist_ready(p):
    S.update(rows=1); p.wait_for_timeout(1500); b = p.get_by_text("Commit history").or_(p.locator("button[aria-label='Commit history']")).or_(p.get_by_text("History", exact=True)); say("history buttons", b.count())
    if not b.count(): p.locator("[data-slot=browser-panel] button[aria-haspopup=menu]:visible").first.click(); p.wait_for_timeout(400); b = p.get_by_role("menuitem", name="istory")
    b.first.click(); p.wait_for_selector("[data-commit]", timeout=15000)
    for _ in range(12): p.locator("[data-commit]").last.scroll_into_view_if_needed(); p.wait_for_timeout(350)
    say("commits shown", p.locator("[data-commit]").count())
# Activity sidebar. A page that loses one frame callback leaves the animation library waiting for it for good, like one failed callback does.
MOTION = "if (window === top && !localStorage.getItem('unsloth_appearance_customization')) localStorage.setItem('unsloth_appearance_customization', JSON.stringify({ state: { customization: { reduceMotion: 'off' } }, version: 10 }));"
DROP = "window.__drop = window.__dropped = 0; { const f = window.requestAnimationFrame.bind(window); window.requestAnimationFrame = (c) => f((t) => { if (window.__drop && c.name === 'processBatch') { window.__drop = 0; window.__dropped++; return; } c(t); }); }"
TOPS = """() => { const s = [...document.querySelectorAll('[data-summary-section]')].map((e) => { const r = e.getBoundingClientRect(); return [e.dataset.summarySection, Math.round(r.top), Math.round(r.bottom), e.style.transform]; }); let over = 0; for (let i = 1; i < s.length; i++) over = Math.max(over, Math.abs(s[i - 1][2] - s[i][1])); return { over, s }; }"""
def side_ready(p):
    S.update(rows=0); p.locator("[data-chat-summary-trigger]:visible").first.click(); p.wait_for_selector("[data-summary-section]", timeout=15000); p.wait_for_timeout(2000); say("sections", p.evaluate(TOPS))
def side_step(p, i):
    S.update(rows=(i + 1) % 3); p.evaluate(FOCUS); p.wait_for_timeout(1300); x = p.evaluate(TOPS); say("rows come and go", i, "gap or overlap px", x["over"], [(q[0][:4], q[1], q[2]) for q in x["s"]])
def lost_ready(p):
    S.update(nobranch=1); side_ready(p); p.evaluate("window.__drop = 1"); S.update(rows=2, nobranch=0); p.evaluate(FOCUS); p.wait_for_timeout(2500); x = p.evaluate(TOPS); say("frames of the animation library lost", p.evaluate("window.__dropped"), "| the project gets a Git branch: gap or overlap px", x["over"], x["s"])
def lost_step(p, i):
    S.update(nobranch=(i + 1) % 2); p.evaluate(FOCUS); p.wait_for_timeout(1500); x = p.evaluate(TOPS); say("branch", "gone" if S["nobranch"] else "back", "gap or overlap px", x["over"], [(q[0][:4], q[1], q[2]) for q in x["s"]])
def move_step(p, i):
    h = p.locator("[data-section-handle]").nth(1); h.focus(); p.keyboard.press("ArrowDown" if i % 2 == 0 else "ArrowUp"); o = []
    for _ in range(6): o.append([x[1] for x in p.evaluate(TOPS)["s"]][:4]); p.wait_for_timeout(90)
    p.wait_for_timeout(500); say("key move", i, o[0], o[2], o[4], "end", p.evaluate(TOPS)["s"])
PLAN = {
 "150 edited files, asked again": dict(route=CHAT, init=tabs("edits"), routes=routes, ready=edits_ready, step=lambda p, i: p.evaluate(FOCUS), steps=15, gap=500),
 "history of 600 commits, asked again": dict(route=CHAT, init=tabs("edits"), routes=routes, ready=hist_ready, step=lambda p, i: p.evaluate(FOCUS), steps=15, gap=500),
 "activity at rest": dict(route=CHAT, routes=routes, ready=side_ready, step=lambda p, i: None, steps=1, gap=300),
 "activity rows come and go": dict(route=CHAT, routes=routes, ready=side_ready, step=side_step, steps=6, gap=100),
 "activity rows, motion on": dict(route=CHAT, init=MOTION, routes=routes, ready=side_ready, step=side_step, steps=6, gap=100),
 "activity moved by key": dict(route=CHAT, routes=routes, ready=side_ready, step=move_step, steps=4, gap=100),
 "activity moved by key, motion on": dict(route=CHAT, init=MOTION, routes=routes, ready=side_ready, step=move_step, steps=4, gap=100),
 "activity after a lost frame": dict(route=CHAT, init=DROP, routes=routes, ready=lost_ready, step=lost_step, steps=4, gap=100),
 "activity after a lost frame, motion on": dict(route=CHAT, init=MOTION + DROP, routes=routes, ready=lost_ready, step=lost_step, steps=4, gap=100),
}
import time
SKEW = "{ const now = Date.now.bind(Date); window.__skew = 0; Date.now = () => now() + window.__skew; }"
def ages(p): return p.evaluate("() => [...document.querySelectorAll('[data-commit] time')].slice(0, 6).map((e) => e.textContent + ' / ' + e.title)")
def fresh_ready(p):
    n = int(time.time()); COMMITS[:] = [dict(COMMITS[i], date=n - s) for i, s in enumerate([125, 605, 1805, 3 * 3600 + 5, 2 * 86400 + 5, 40 * 86400])]
    S.update(rows=1); p.wait_for_timeout(1500); p.locator("[data-slot=browser-panel] button[aria-haspopup=menu]:visible").first.click(); p.wait_for_timeout(400); p.get_by_role("menuitem", name="istory").first.click(); p.wait_for_selector("[data-commit]"); p.wait_for_timeout(1500); say("ages at first", ages(p))
def fresh_step(p, i): p.evaluate("window.__skew = 25 * 60000"); p.evaluate(FOCUS); p.wait_for_timeout(2500); say("ages 25 minutes later, asked again", ages(p))
def new_step(p, i):
    COMMITS.insert(0, dict(COMMITS[0], sha="f" * 40, parents=[COMMITS[0]["sha"]], subject="A new commit arrives", date=int(time.time()) - 65)); p.evaluate(FOCUS); p.wait_for_timeout(2500); say("rows", p.locator("[data-commit]").count(), "first", p.locator("[data-commit]").first.inner_text().replace("\n", " | "))
DIFF0 = DIFF
def changed_ready(p): globals().update(DIFF=DIFF0); edits_ready(p)
def changed_step(p, i):
    globals().update(DIFF=lambda k: DIFF0(k).replace("+value_3 = 0", "+value_3 = 777") if k == 148 else DIFF0(k)); p.evaluate(FOCUS); p.wait_for_timeout(3000); say("files with the new line", [e.get_attribute("data-edits-file") for e in p.locator("[data-edits-file]").all() if "777" in e.inner_text()])
ONE = dict(route=CHAT, init=tabs("edits") + SKEW, routes=routes, steps=1, gap=300)
PLAN = {k: v for k, v in PLAN.items() if "asked again" in k} | {
 "one of 150 files changes": dict(ONE, ready=changed_ready, step=changed_step),
 "commit ages 25 minutes later": dict(ONE, ready=fresh_ready, step=fresh_step),
 "a new commit arrives": dict(ONE, ready=fresh_ready, step=new_step),
}
