"""Which requests one click sends: act_requests.py --src S --dist DIST --work DIR --route /projects --click "text or css" [--click ...] [--secs 5]"""
import argparse, collections, json, re, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument
for f in ("--src", "--dist", "--work"): A(f, required=True)
A("--route", default="/chat"); A("--click", action="append", default=[]); A("--secs", type=float, default=5); A("--python", default=sys.executable)
z = ap.parse_args(); T = Path(__file__).with_name("sweep.py").read_text(); sys.argv = ["sweep.py", "--src", z.src, "--dist", z.dist, "--work", z.work, "--out", z.work + "/x.json", "--python", z.python]
exec(T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(Path(__file__))!r})")); i, j = T.index("    for _ in range(900):"), T.index("    with sync_playwright()")
try:
    exec("\n".join(l[4:] for l in T[i:j].splitlines()))
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page(); page.goto(base + z.route, wait_until="load"); page.wait_for_timeout(8000)
        for c in z.click:
            seen = []; t0 = time.time(); on = lambda r: seen.append((round(time.time() - t0, 2), r.method, r.url.replace(base, ""), (r.post_data or "")[:90])); page.on("request", on); print("##", c)
            try: (page.locator(c) if c.startswith(("css=", "text=", "xpath=")) else page.get_by_role("button", name=re.compile(c)).last).first.click(timeout=8000)
            except Exception as e: print("click failed", str(e)[:200])
            page.wait_for_timeout(int(z.secs * 1000)); page.remove_listener("request", on); print(len(seen), "requests, page", page.url.replace(base, ""))
            g = collections.OrderedDict()
            for t, m, u, b in seen: g.setdefault((m, re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}|__LOCALID_\w+|thread-\w+", "ID", u.split("?")[0])), []).append((t, u, b))
            for (m, u), v in g.items(): print(f"  {len(v):3}x {m:5} {u[:110]}  at {[x[0] for x in v][:8]} {v[0][1].split('?')[-1][:80] if '?' in v[0][1] else ''} {v[0][2]}")
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
