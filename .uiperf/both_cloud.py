"""Remote half: main vs main + patch (or two commits) in the Studio frontend, on a Colab CPU machine.
both_cloud.py --base SHA --head SHA[+patch] --parts parity:chromium,parity:webkit,gate,suite,re_gate,re_menus,re_big,re_panel,re_kinds,re_extra"""
import argparse, fcntl, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True) for k in ("base", "head", "parts")]; ap.add_argument("--no-minify", action="store_true"); a = ap.parse_args()
W = Path.cwd(); OUT = W / "out"; OUT.mkdir(exist_ok=True); K = W / "kit"; K.mkdir(exist_ok=True); PY = sys.executable
with tarfile.open(W / next(p.name for p in W.glob("both_kit*.tar"))) as t: t.extractall(K)
def sh(c, cwd=None, check=True, limit=5400):
    print(time.strftime("+ %T"), c[:220], flush=True); r = subprocess.run(["nice", "-n", "5", "bash", "-c", c], cwd=cwd, timeout=limit).returncode
    if check and r: sys.exit(f"rc {r}: {c[:200]}")
    return r
sh("curl -fsSL https://nodejs.org/dist/v24.11.0/node-v24.11.0-linux-x64.tar.xz | tar xJ && mv node-v24.11.0-linux-x64 node", W)
os.environ.update(PATH=f"{W}/node/bin:{os.environ['PATH']}", PLAYWRIGHT_BROWSERS_PATH=str(W / "pw"), WORKSPACE=str(W), npm_config_cache=str(W / "npmc"))
sh(f"{PY} -m pip -q install 'playwright>=1.45,<2' psutil pillow || uv pip install -q --python {PY} 'playwright>=1.45,<2' psutil pillow")
engines = {"chromium"} | {p.split(":")[1] for p in a.parts.split(",") if ":" in p}
with open("/tmp/ws_apt_pw.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX); [sh(f"{PY} -m playwright install --with-deps {' '.join(sorted(engines))} > {OUT}/pw.log 2>&1", check=False) and time.sleep(30) for _ in range(1)]
R = W / "src"; sh(f"git clone -q --filter=blob:none --no-checkout https://github.com/unslothai/unsloth {R}"); dist = {}; tree = {}
for label, spec in (("base", a.base), ("head", a.head)):
    ref, _, patch = spec.partition("+"); wt = tree[label] = W / f"wt_{label}"; sh(f"git fetch -q origin {ref} && git worktree add -q --force --detach {wt} {ref}", R); patch and sh(f"git apply {K / patch}", wt)
    fe = wt / "studio/frontend"; sh("npm ci --no-audit --no-fund --loglevel=error > /dev/null", fe); dist[label] = W / f"dist_{label}"
    sh(f"npx vite build --config vite.long-thread.config.ts {'--minify false' if a.no_minify else ''} --outDir {dist[label]} > {OUT}/build_{label}.log 2>&1 || (tail -30 {OUT}/build_{label}.log; exit 1)", fe)
assert (dist["base"] / "index.html").exists() and (dist["head"] / "index.html").exists(); T = tree["head"]; D = f"--dist {dist['base']},{dist['head']}"; rc = {}
def ab(n, args): rc[n] = sh(f"{PY} tests/studio/long_thread_ab.py --base {dist['base']} --head {dist['head']} --json {OUT}/{n}.json {args} > {OUT}/{n}.txt 2>&1", T, False); sh(f"tail -4 {OUT}/{n}.txt | cut -c1-250", check=False)
def kit(n, args): rc[n] = sh(f"{PY} {K}/{args} --repo {T} > {OUT}/{n}.txt 2> {OUT}/{n}_err.txt", T, False); sh(f"tail -12 {OUT}/{n}.txt | cut -c1-250; tail -4 {OUT}/{n}_err.txt", check=False)
sh("nproc; cat /proc/loadavg", check=False)
for part in a.parts.split(","):
    p, _, e = part.partition(":"); print("===", part, flush=True)
    if p == "parity": kit(f"parity_{e}", f"rounds_parity.py --base {dist['base']} --head {dist['head']} --out {OUT}/par --engine {e}")
    elif p == "gate": ab("long40", "--turns 40 --reps 5"); ab("long200", "--turns 200 --reps 3")
    elif p == "suite":
        fe = T / "studio/frontend"; rc["type"] = sh(f"npm run typecheck > {OUT}/type.txt 2>&1", fe, False); rc["test_head"] = sh(f"npm test > {OUT}/test_head.txt 2>&1", fe, False)
        sh(f"npm run lint > {OUT}/lint_head.txt 2>&1", fe, False); sh(f"npm run lint > {OUT}/lint_base.txt 2>&1", tree["base"] / "studio/frontend", False)
        if rc["test_head"]: rc["test_base"] = sh(f"npm test > {OUT}/test_base.txt 2>&1", tree["base"] / "studio/frontend", False)
        sh(f"for x in head base; do [ -f {OUT}/test_$x.txt ] && grep -E '^(✖|ℹ (pass|fail))' {OUT}/test_$x.txt | sort -u | tee {OUT}/fail_$x.txt | head -40; tail -n 3 {OUT}/lint_$x.txt; done", check=False)
    elif p == "re_gate": ab("gate", "--reps 6 --areas stream,type,thread_scroll,wait,idle"); ab("ss", "--reps 4 --areas stream_scroll --tall 6 --stream-ms 10"); ab("ws", "--reps 4 --areas wheel_sweep")
    elif p == "re_menus": ab("menus", "--reps 4 --areas settings,command_palette,search_chats,model_picker,composer_menu,tools_menu,permission_menu,chat_options,browser_pane,account_menu,chat_row_menu,sidebar_toggle,run_settings,message_menu,message_copy,reasoning_toggle,tool_toggle,source_card,pane_activity,pane_files,pane_side_chat")
    elif p == "re_big": ab("big600", "--reps 5 --turns 600 --areas stream,type --stream-chars 12000"); ab("big200", "--reps 5 --turns 200 --areas stream,type --stream-chars 12000")
    elif p == "re_panel": kit("panel", f"ui_panel.py {D} --turns 200 --reps 5 --chars 4000 --reply-tools 12 --tabs 'closed,Activity,Files,Side chat'")
    elif p == "re_kinds": kit("kinds", f"ui_stream_growth.py {D} --brief --cells 40:tools,40:agent,40:code,40:table,40:reasoning --reps 5")
    elif p == "re_extra": kit("heap", f"ui_heap.py {D} --turns 40,200,600"); kit("open", f"ui_open.py {D} --turns 40,200,600 --reps 5"); kit("idem", f"ui_idempotent.py --dist {dist['head']} --warm 6 --rounds 12")
    elif p == "re_trend":
        os.environ["STEPS_TAB"] = "1"; kit("idem2", f"ui_idempotent.py --dist {dist['head']} --warm 6 --rounds 12 --areas pane_activity,chat_summary,pane_files,pane_side_chat")
        for x in ("idle", "chat_summary", "pane_activity", "pane_side_chat"): kit(f"trend_{x}", f"ui_heap_trend.py --dist {dist['head']} --area {x} --rounds 200 --step 25")
    elif p == "re_keep":
        for lab in ("head", "base"):
            os.environ["STEPS_TAB"] = "1" if lab == "head" else ""
            for x in ("pane_side_chat", "pane_activity"): kit(f"keep_{lab}_{x}", f"ui_heap_trend.py --dist {dist[lab]} --area {x} --rounds 400 --step 50 --sample")
    elif p == "re_holiday":
        kit("holiday", f"holiday_idle.py --dist old={dist['base']} --dist new={dist['head']} --out {OUT}/hol --browser chromium --headless --secs 8 --reps 2 --shots"); sh(f"tail -20 {OUT}/holiday.txt | cut -c1-400; grep -o 'error.*' {OUT}/holiday.txt | head -5", check=False)
    elif p == "re_elements": kit("elements", f"panel_elements.py {D} --out {OUT}/shots"); sh(f"cat {OUT}/elements.txt | cut -c1-900", check=False)
    else: rc[p] = "unknown part"
(OUT / "rc.txt").write_text(f"{a}\n{rc}\n"); print("RCS", rc, flush=True); [shutil.rmtree(W / x, ignore_errors=True) for x in ("src", "node", "pw", "npmc", "wt_base", "wt_head", "dist_base", "dist_head", "kit")]
