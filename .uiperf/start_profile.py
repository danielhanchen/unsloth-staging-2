"""Where the time of a start goes (chromium, readable build): trace categories and functions with everything they call. start_profile.py --src S --dist D --home H --out F.json [--starts 4]"""
import argparse, collections, json, os, re, socket, statistics as st, subprocess, sys, time, urllib.request, shutil
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", type=Path, required=True); A("--dist", type=Path, required=True); A("--home", type=Path, required=True); A("--out", type=Path, required=True); A("--starts", type=int, default=4); A("--until", type=int, default=3000); A("--python", default=sys.executable); a = ap.parse_args()
T = Path(__file__).with_name("start_gap.py").read_text(); i, j = T.index("home = a.home"), T.index("MARK = "); exec(T[i:j]); i, j = T.index("    for _ in range(600):"), T.index("    with sync_playwright()"); setup = "\n".join(l[4:] for l in T[i:j].splitlines())
try:
    exec(setup); LS = {"unsloth_auth_token": t["access_token"], "unsloth_auth_refresh_token": t["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
    with sync_playwright() as pw:
        for n in range(a.starts):
            ctx = pw.chromium.launch_persistent_context(str(home / "profile"), headless=True, viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.pages[0]; c = ctx.new_cdp_session(page)
            if n < a.starts - 2: page.goto(base + "/chat"); page.wait_for_timeout(4000); ctx.close(); continue
            if n == a.starts - 2:
                c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 150}); c.send("Profiler.start"); page.goto(base + "/chat"); page.wait_for_timeout(a.until); prof = c.send("Profiler.stop")["profile"]; ctx.close(); continue
            ev = []; c.on("Tracing.dataCollected", lambda e: ev.extend(e["value"])); done = []; c.on("Tracing.tracingComplete", lambda e: done.append(1)); c.send("Tracing.start", {"categories": "devtools.timeline,blink.user_timing,v8,loading", "transferMode": "ReportEvents"}); page.goto(base + "/chat"); page.wait_for_timeout(a.until); c.send("Tracing.end")
            while not done: page.wait_for_timeout(50)
            ctx.close()
finally:
    for p in [*psutil.Process(srv.pid).children(recursive=True), psutil.Process(srv.pid)]:
        try: p.kill()
        except psutil.Error: pass
# trace: own time per kind on the page's main thread
main = collections.Counter((e["pid"], e["tid"]) for e in ev if e["name"] in ("EvaluateScript", "v8.evaluateModule", "FunctionCall", "UpdateLayoutTree", "RunTask")).most_common(1)[0][0]; X = sorted((e for e in ev if e.get("ph") == "X" and (e["pid"], e["tid"]) == main), key=lambda e: (e["ts"], -e["dur"])); own = collections.Counter(); cnt = collections.Counter(); st_ = []
for e in X:
    while st_ and st_[-1][0] <= e["ts"]: st_.pop()
    if st_: own[st_[-1][1]] -= e["dur"]
    own[e["name"]] += e["dur"]; cnt[e["name"]] += 1; st_.append((e["ts"] + e["dur"], e["name"]))
print("trace, own ms on the main thread:", [(k, round(v / 1000), cnt[k]) for k, v in own.most_common(16)])
N = {x["id"]: x for x in prof["nodes"]}; par = {c: x["id"] for x in prof["nodes"] for c in x.get("children", [])}; self_ = collections.Counter(); D = prof["timeDeltas"]
for i, s in enumerate(prof["samples"]): self_[s] += D[i + 1] / 1000 if i + 1 < len(D) else 0
def name(x): f = N[x]["callFrame"]; return f"{f['functionName'] or '(anon)'} {f['url'].rsplit('/', 1)[-1].split('-')[0]}:{f['lineNumber'] + 1}"
tot, own2 = collections.Counter(), collections.Counter()
for s, v in self_.items():
    own2[name(s)] += v; seen = set(); x = s
    while x is not None:
        k = name(x)
        if k not in seen: seen.add(k); tot[k] += v
        x = par.get(x)
print("busy ms", round(sum(v for k, v in own2.items() if not k.startswith(("(idle)", "(program)"))))); print("own:"); [print(f"  {v:7.1f} {k}") for k, v in own2.most_common(32)]; print("with callees:"); [print(f"  {v:7.1f} {k}") for k, v in tot.most_common(110)]
a.out.write_text(json.dumps({"own": own2.most_common(400), "tot": tot.most_common(1500)}))
