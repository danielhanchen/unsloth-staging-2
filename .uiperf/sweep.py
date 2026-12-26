"""Every control of every page: real server with data, one page after the other; clicks, sliders, typing, hovering, scrolling, two levels of menus.
Cost = CPU time of the page's main thread (not wall time, so a busy machine does not change it), first and second time.
sweep.py --src CHECKOUT --dist DIR --work DIR --out F.json [--only REGEX] [--depth 3] [--seconds 600 per page] [--no-seed] [--channel msedge]"""
import argparse, hashlib, json, os, re, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--src", type=Path, required=True); A("--dist", type=Path, required=True); A("--work", type=Path, required=True); A("--out", type=Path, required=True); A("--only", default=""); A("--depth", type=int, default=3); A("--seconds", type=int, default=420); A("--per-kind", type=int, default=3); A("--python", default=sys.executable); A("--channel", default=""); A("--engine", default="chromium", help="webkit / firefox: cost = time the page was blocked, from a heartbeat"); A("--find", default="", help="only controls whose path matches"); A("--trace", action="store_true"); A("--view", default="1440x900", help="window size, 390x844 = a phone"); A("--unlock-video", action="store_true", help="say the computer has a graphics card and 60 made-up clips, else the Video page stays locked here")
a = ap.parse_args(); W = a.work.resolve(); W.mkdir(parents=True, exist_ok=True); SRC = a.src.resolve()
ROUTES = "/chat /studio /hub /library /images /video /audio /translate /export /projects /tasks /characters /assistants /data-recipes /api-monitor /monitor /settings".split()
SKIP = re.compile(r"sign out|log ?out|shut ?down|quit|restart|delete|remove all|erase|reset all|clear all|clear chat|factory|update now|install|uninstall|change password|switch account|add account|open folder|show in|reveal|choose folder|browse|download|record|microphone|dictat|take screenshot|full ?screen", re.I)
def env_for(home):
    e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)}; extra = [os.environ["EXTRA_PATH"]] if os.environ.get("EXTRA_PATH") else []; (home / "user").mkdir(parents=True, exist_ok=True)
    return e | {"PYTHONPATH": os.pathsep.join([str(SRC), str(SRC / "studio/backend"), *extra]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "HOME": str(home / "user"), "USERPROFILE": str(home / "user"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
seed = W / "home"
if not (seed / "seeded").exists():
    shutil.rmtree(seed, ignore_errors=True); seed.mkdir()
    r = subprocess.run([a.python, str(Path(__file__).parent / "heavy_user.py"), "--src", str(a.src), "--home", str(seed), "--seed-only", "--chats", "300", "--projects", "20", "--images", "60", "--files", "60"], env=env_for(seed), capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-400:] if r.returncode else ""); assert r.returncode == 0
    for n, (repo, ctx) in enumerate((("unsloth/Tiny-Qwen3-GGUF", 262144), ("unsloth/Tiny-Long-GGUF", 1048576), ("unsloth/Tiny-Small-GGUF", 32768))):
        d = seed / "hf/hub" / ("models--" + repo.replace("/", "--")); s = hashlib.sha1(repo.encode()).hexdigest(); (d / "snapshots" / s).mkdir(parents=True); (d / "refs").mkdir(); (d / "refs/main").write_text(s)
        for q in ("Q4_K_M", "Q8_0"): subprocess.run([a.python, str(Path(__file__).parent / "tiny_gguf.py"), str(d / "snapshots" / s / f"{repo.split('/')[1][:-5]}-{q}.gguf"), str(ctx)], check=True)
    (seed / "seeded").write_text("1")
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
base = f"http://127.0.0.1:{port}"; srv = subprocess.Popen([a.python, str(SRC / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env_for(seed), cwd=str(seed), stdout=open(W / "server.log", "w"), stderr=subprocess.STDOUT)
def post(p, b, t=None): return json.load(urllib.request.urlopen(urllib.request.Request(base + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {t}"} if t else {})}), timeout=120))
INIT = """(() => { window.__last = 0; window.__ev = []; const w = () => new MutationObserver(() => { window.__last = performance.now(); }).observe(document.documentElement, { subtree: true, childList: true, characterData: true, attributes: true });
 document.documentElement ? w() : addEventListener('readystatechange', w, { once: true }); try { new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__ev.push(Math.round(e.duration)); }).observe({ type: 'event', durationThreshold: 16 }); } catch {} })()"""
FIND = r"""([page, perKind]) => { const seen = {}, out = [], vis = (e) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width > 3 && r.height > 3 && s.visibility !== 'hidden' && s.display !== 'none' && s.pointerEvents !== 'none' && !e.closest('[aria-hidden=true],[inert]'); };
 const layers = [...document.querySelectorAll('[role=dialog],[role=alertdialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]')].filter(vis); const top = layers.length ? layers[layers.length - 1] : null; const root = top ?? document.body;
 for (const e of root.querySelectorAll('button,[role=button],[role=tab],[role=switch],[role=checkbox],[role=combobox],[role=slider],[role=menuitem],[role=menuitemradio],[role=menuitemcheckbox],[role=option],[role=radio],[role=textbox],input:not([type=hidden]):not([type=file]),textarea,summary,select')) {
  if (!vis(e) || e.disabled || e.getAttribute('aria-disabled') === 'true' || e.hasAttribute('data-disabled')) continue; const side = !!e.closest('[data-slot=sidebar],[data-slot=sidebar-container]'); if (!top && side && page !== '/chat') continue; if (e.matches('input') && e.closest('[role=slider],[role=switch],[role=checkbox]')) continue;
  const role = e.getAttribute('role') || e.tagName.toLowerCase(), text = (e.getAttribute('aria-label') || e.innerText || e.getAttribute('placeholder') || e.title || '').replace(/\s+/g, ' ').trim().slice(0, 46), sig = role + '|' + (e.getAttribute('data-slot') || '') + '|' + (typeof e.className === 'string' ? e.className : '').replace(/\s+/g, ' ').slice(0, 160);
  seen[sig] = (seen[sig] || 0) + 1; const lab = role + ':' + text; seen[lab] = (seen[lab] || 0) + 1; if (seen[sig] > perKind || seen[lab] > 1) continue; e.setAttribute('data-sweep', lab); out.push({ lab, role, text, kind: role === 'slider' || e.type === 'range' ? 'slider' : (e.matches('textarea,[role=textbox],input:not([type=checkbox]):not([type=radio]):not([type=button])') ? 'text' : 'click') }); }
 return { layers: layers.length, out }; }"""
AT = r"""(lab) => { const c = [...document.querySelectorAll('[data-sweep]')].filter((e) => e.getAttribute('data-sweep') === lab && e.isConnected); const e = c[c.length - 1]; if (!e) return null; e.scrollIntoView({ block: 'center', inline: 'nearest' }); const r = e.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2, w: r.width, h: r.height }; }"""
BEAT = "(() => { window.__busy = 0; let last = performance.now(); const f = () => { const t = performance.now(), g = t - last; last = t; if (g > 14) { window.__busy += g - 5; window.__ev && window.__ev.push(Math.round(g)); } setTimeout(f, 4); }; f(); })()"
LAYERS = "() => [...document.querySelectorAll('[role=dialog],[role=alertdialog],[role=menu],[role=listbox],[data-radix-popper-content-wrapper]')].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 3 && r.height > 3 && getComputedStyle(e).visibility !== 'hidden'; }).length"
rows = []
def save(): a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(rows))
try:
    for _ in range(900):
        assert srv.poll() is None, (W / "server.log").read_text(errors="replace")[-2000:]
        try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
        except Exception: time.sleep(0.4)
    P = seed / "password"
    if P.exists(): tok = post("/api/auth/login", {"username": "unsloth", "password": P.read_text()})
    else: p0 = (seed / "auth/.bootstrap_password").read_text().strip(); tok = post("/api/auth/login", {"username": "unsloth", "password": p0}); tok = post("/api/auth/change-password", {"current_password": p0, "new_password": "idle-check-pass-1"}, tok["access_token"]); P.write_text("idle-check-pass-1")
    LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
    with sync_playwright() as pw:
        br = getattr(pw, a.engine).launch(headless=True, **({"channel": a.channel} if a.channel else {}))
        for route in ROUTES:
            if a.only and not re.search(a.only, route): continue
            ctx = br.new_context(viewport=dict(zip(("width", "height"), map(int, a.view.split("x"))))); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); ctx.add_init_script(INIT); page = ctx.new_page(); errs = []; page.on("pageerror", lambda e: errs.append(str(e)[:200])); page.on("dialog", lambda d: d.dismiss())
            def health(r):
                try: x = r.fetch(); j = x.json(); j.update(chat_only=False, chat_only_reason=None, **({"device_type": "cuda"} if "device_type" in j else {})); r.fulfill(response=x, json=j)
                except Exception: r.abort()
            if a.unlock_video:
                def hw(r):
                    try: x = r.fetch(); j = x.json(); j.update(video_supported=True, video_unsupported_reason=None, video_unsupported_message=None, **({"device_type": "cuda"} if "device_type" in j else {})); r.fulfill(response=x, json=j)
                    except Exception: r.abort()
                CL = [{"id": f"v{n:03}", "url": f"/api/inference/video/gallery/v{n:03}/file", "prompt": f"clip {n}", "seed": n, "width": 640, "height": 384, "num_frames": 49, "fps": 24, "steps": 8, "guidance": 1.0, "created_at": 1766600000 - n * 60, "duration_s": 2.0, "model": "unsloth/LTX-2-GGUF"} for n in range(60)]
                def clips(r): m = re.search(r"offset=(\d+)", r.request.url); o = int(m[1]) if m else 0; r.fulfill(json={"videos": CL[o:o + 50], "has_more": o + 50 < 60})
                page.route("**/api/system/hardware*", hw); page.route(re.compile(r"/api/inference/video/gallery\?"), clips); page.route(re.compile(r"/api/inference/video/gallery/v\d+/signed-url"), lambda r: r.fulfill(json={"url": "/clip.webm"})); page.route("**/clip.webm*", lambda r: r.fulfill(body=Path(os.environ["WORKSPACE"], "temp/clip.webm").read_bytes(), content_type="video/webm"))
            page.route("**/api/health*", health); CR = a.engine == "chromium"; c = ctx.new_cdp_session(page) if CR else None; CR and c.send("Performance.enable", {"timeDomain": "threadTicks"}); CR or page.add_init_script(BEAT); reqs = [0]; page.on("request", lambda r: reqs.__setitem__(0, reqs[0] + ("/api/" in r.url)))
            def met():
                if not CR: b = page.evaluate("() => [window.__busy || 0, document.querySelectorAll('*').length]"); return [b[0], 0, 0, 0, 0, 0, b[1], reqs[0]]
                m = {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}; return [m["TaskDuration"] * 1000, m["ScriptDuration"] * 1000, m["RecalcStyleDuration"] * 1000, m["LayoutDuration"] * 1000, m["LayoutCount"], m["RecalcStyleCount"], m["Nodes"], reqs[0]]
            def quiet(lo=300, cap=2500):
                t = time.time()
                while time.time() - t < cap / 1000:
                    page.wait_for_timeout(120)
                    if time.time() - t > lo / 1000 and page.evaluate("() => performance.now() - window.__last") > 260: return
            def cost(act, n=1, **k):
                page.evaluate("() => { window.__ev.length = 0; }"); m0 = met(); act(); quiet(**k); m1 = met(); d = [y - x for x, y in zip(m0, m1)]; return dict(cpu=round(d[0] / n, 1), script=round(d[1] / n, 1), style=round(d[2] / n, 1), layout=round(d[3] / n, 1), layouts=round(d[4] / n, 1), styles=round(d[5] / n, 1), nodes=round(d[6]), requests=d[7], slowest=max(page.evaluate("() => window.__ev") or [0]))
            def layers(): return page.evaluate(LAYERS)
            def go(): page.goto(base + route, wait_until="load"); page.wait_for_timeout(1800); quiet(600, 6000)
            def close(to):
                for _ in range(4):
                    if layers() <= to: return True
                    page.keyboard.press("Escape"); quiet(150, 900)
                return layers() <= to
            def rec(path, what, r): rows.append(dict(page=route, path=path, what=what, **r)); return r
            go(); start = page.evaluate("() => location.pathname + location.search"); end = time.time() + a.seconds; here = lambda: page.evaluate("() => location.pathname + location.search"); quiet(1500, 5000)
            r0 = met(); page.wait_for_timeout(4000); r1 = met(); rec([], "idle for 4 s", dict(cpu=round(r1[0] - r0[0], 1), script=round(r1[1] - r0[1], 1), style=round(r1[2] - r0[2], 1), layout=round(r1[3] - r0[3], 1), layouts=r1[4] - r0[4], styles=r1[5] - r0[5], nodes=round(r1[6]), requests=r1[7] - r0[7], slowest=0))
            def crawl(path, depth, reopen):
                found = page.evaluate(FIND, [route, a.per_kind]); level = found["layers"]
                for box in page.evaluate("""() => [...document.querySelectorAll('*')].filter((e) => e.scrollHeight > e.clientHeight + 80 && e.clientHeight > 90 && /auto|scroll/.test(getComputedStyle(e).overflowY)).slice(0, 6).map((e) => { const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + Math.min(r.height, 700) / 2, (e.getAttribute('data-slot') || e.className || e.tagName).toString().slice(0, 40)]; })"""):
                    if time.time() > end or box[0] < 0 or box[1] < 0 or box[1] > 899 or (a.find and not re.search(a.find, " > ".join([*path, "scroll"]))): continue
                    def wheel():
                        page.mouse.move(box[0], box[1])
                        for i in range(12): page.mouse.wheel(0, 120 if i < 8 else -240); page.wait_for_timeout(25)
                    rec([*path, "scroll " + box[2]], "per wheel step", cost(wheel, 12))
                for f in found["out"]:
                    if time.time() > end: return
                    if SKIP.search(f["text"]) or (path and f["text"].lower() in ("close", "cancel", "back")): continue
                    p = [*path, f["lab"]]; full = " > ".join(p)
                    if a.find and not (re.search(a.find, full) or any(re.search(a.find, " > ".join(p[:i])) for i in range(1, len(p))) or depth > 1 and f["kind"] == "click"): continue
                    page.evaluate(FIND, [route, a.per_kind]); at = page.evaluate(AT, f["lab"])
                    if not at or at["y"] < 0 or at["y"] > 899 or at["x"] < 0 or at["x"] > 1439: continue
                    try:
                        if f["kind"] == "slider":
                            def keys():
                                for i in range(12): page.keyboard.press("ArrowRight" if i < 6 else "ArrowLeft"); page.wait_for_timeout(30)
                            page.evaluate("(l) => { const e = [...document.querySelectorAll('[data-sweep]')].filter((x) => x.getAttribute('data-sweep') === l).pop(); e?.focus(); }", f["lab"]); quiet(150, 700); rec(p, "slider per key", cost(keys, 12))
                            def drag():
                                page.mouse.move(at["x"], at["y"]); page.mouse.down()
                                for i in range(24): page.mouse.move(at["x"] + (i if i < 12 else 24 - i) * 6, at["y"]); page.wait_for_timeout(16)
                                page.mouse.up()
                            rec(p, "slider per move", cost(drag, 24)); continue
                        if f["kind"] == "text":
                            page.mouse.click(at["x"], at["y"]); quiet(200, 900); before = page.evaluate("() => document.activeElement?.value ?? null")
                            def typing():
                                for ch in "river 12": page.keyboard.type(ch); page.wait_for_timeout(35)
                            rec(p, "typing per key", cost(typing, 8))
                            for _ in range(8): page.keyboard.press("Backspace")
                            quiet(300, 1200)
                            if layers() > level: close(level)
                            if here() != start: go(); (reopen and reopen())
                            continue
                        def click(): page.mouse.click(at["x"], at["y"])
                        r = rec(p, "first", cost(click)); now = layers(); moved = here() != start
                        if moved: go(); level = layers(); (reopen and reopen()); continue
                        if now > level:
                            if depth < a.depth:
                                def again():
                                    if reopen: reopen()
                                    page.evaluate(FIND, [route, a.per_kind]); q = page.evaluate(AT, f["lab"]); q and page.mouse.click(q["x"], q["y"]); quiet()
                                crawl(p, depth + 1, again)
                            if layers() > level: rec(p, "close", cost(lambda: page.keyboard.press("Escape")))
                            if not close(level): go(); (reopen and reopen()); continue
                            page.evaluate(FIND, [route, a.per_kind]); q = page.evaluate(AT, f["lab"])
                            if q: rec(p, "again", cost(lambda: page.mouse.click(q["x"], q["y"])))
                            if not close(level): go(); (reopen and reopen())
                        elif now < level: (reopen and reopen())
                        else:
                            page.evaluate(FIND, [route, a.per_kind]); q = page.evaluate(AT, f["lab"])
                            if q: rec(p, "again", cost(lambda: page.mouse.click(q["x"], q["y"])))
                            if layers() < level: (reopen and reopen())
                            elif layers() > level: close(level)
                    except Exception as e: rows.append(dict(page=route, path=p, what="error", cpu=0, error=f"{type(e).__name__}: {str(e)[:160]}")); go(); (reopen and reopen())
            try: crawl([], 1, None)
            except Exception as e: rows.append(dict(page=route, path=[], what="error", cpu=0, error=f"{type(e).__name__}: {str(e)[:200]}"))
            mine = [r for r in rows if r["page"] == route]; print(f"{route}: {len(mine)} measurements, {len({' > '.join(r['path']) for r in mine})} controls, page errors {sorted(set(errs))[:3]}", flush=True); save(); ctx.close()
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
    save()
def show(title, R, n):
    print("\n" + title); [print(f"{r['cpu']:7.1f} ms  js {r.get('script', 0):6.1f} style {r.get('style', 0):5.1f} layout {r.get('layout', 0):5.1f} ({r.get('layouts', 0)}x)  req {r.get('requests', 0)}  {r['page']}  {' > '.join(r['path'])[:150]}  [{r['what']}]") for r in sorted(R, key=lambda r: -r["cpu"])[:n]]
show("PER STEP (slider, typing, wheel)", [r for r in rows if "per " in r["what"]], 45); show("AGAIN (second time)", [r for r in rows if r["what"] == "again"], 60); show("CLOSE", [r for r in rows if r["what"] == "close"], 15); show("FIRST", [r for r in rows if r["what"] == "first"], 45); show("IDLE", [r for r in rows if r["what"].startswith("idle")], 20); print("errors", len([r for r in rows if r["what"] == "error"]))
