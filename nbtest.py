"""Runs inside a published Unsloth image: notebook sync scripts of #26377, old against new."""
import hashlib, json, os, shutil, signal, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); T = "/opt/unsloth-notebooks"; W = "/workspace/nbtest"; RES = []
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
# the script starts itself again for the refresh, so it must be executable, as in the image
shutil.copytree(HERE, "/tmp/nbscripts", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git*")); HERE = "/tmp/nbscripts"
for v in ("old", "new"):
    for f in os.listdir(f"{HERE}/{v}"): os.chmod(f"{HERE}/{v}/{f}", 0o755)

def ok(name, good, text=""):
    RES.append((name, bool(good))); print(("PASS " if good else "FAIL ") + name, text, flush=True)

def sync(ver, dest, refresh=False, kill_after=None):
    env = dict(os.environ, UNSLOTH_NOTEBOOKS_DIR=dest, UNSLOTH_NOTEBOOKS_VIEW_DIR=dest + "_view",
               UNSLOTH_NB_STRIP_HELPER=f"{HERE}/{ver}/unsloth_nb_strip_colab.py")
    if not refresh: env["UNSLOTH_SKIP_NOTEBOOK_REFRESH"] = "1"
    t = time.time()
    p = subprocess.Popen(["bash", f"{HERE}/{ver}/unsloth_sync_notebooks.sh"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    if kill_after:
        time.sleep(kill_after); os.killpg(p.pid, signal.SIGKILL)
    out = p.communicate(timeout=1200)[0]
    return time.time() - t, p.returncode, out

def tree(dest, skip=(".unsloth_sync",)):
    r = {}
    for root, dirs, files in os.walk(dest):
        for d in dirs:
            p = os.path.join(root, d); s = os.lstat(p); r[os.path.relpath(p, dest) + "/"] = (oct(s.st_mode), s.st_uid, s.st_gid)
        for f in files:
            if f.startswith(skip): continue
            p = os.path.join(root, f); s = os.lstat(p)
            body = os.readlink(p).replace(os.path.basename(dest.removesuffix("_view")) + "/", "DEST/") if os.path.islink(p) else hashlib.sha256(open(p, "rb").read()).hexdigest()
            r[os.path.relpath(p, dest)] = (oct(s.st_mode), s.st_uid, s.st_gid, body)
    return r
def view(dest):
    return {k: v[-1] if isinstance(v[-1], str) else 0 for k, v in tree(dest + "_view").items()} if os.path.isdir(dest + "_view") else {}
def state(dest):
    try: return sorted(open(dest + "/.unsloth_sync_state", errors="surrogateescape").read().splitlines())
    except OSError: return ["none"]
def same(name, a, b):
    d = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)] if isinstance(a, dict) else sorted(set(a) ^ set(b))
    ok(name, not d and len(a) > 0, f"({len(a)} entries, {len(d)} differ) {[(k, a.get(k), b.get(k)) if isinstance(a, dict) else k for k in d[:4]]}")

print("template", open(T + "/.unsloth_template_commit").read().strip(), sum(len(f) for _, _, f in os.walk(T)), "files;", open("/etc/os-release").readline().strip())
sync("old", W + "/warm")  # disk cache
times = {("old", 1): [], ("new", 1): [], ("old", 2): [], ("new", 2): []}
for i in range(3):
    for v in ("old", "new"):
        d = f"{W}/{v}{i}"; s, rc, out = sync(v, d); times[v, 1].append(s)
        if i == 0: print(v, "first start says:", out[-400:]); ok(f"{v} first start exit 0", rc == 0)
        before = tree(d); s, rc, out = sync(v, d); times[v, 2].append(s)
        if i == 0: same(f"{v} second start changes nothing", before, tree(d))
for (v, n), s in times.items(): print(f"TIME {v} start {n}: median {statistics.median(s):.2f} s, runs {[round(x, 2) for x in s]}")
o, n = W + "/old0", W + "/new0"
same("first start: same tree, modes, owners", tree(o), tree(n)); same("first start: same record", state(o), state(n)); same("first start: same folder view", view(o), view(n))

nbs = sorted(k for k in tree(o) if k.endswith(".ipynb")); pick = nbs[:: max(1, len(nbs) // 6)][:6]
def user(d):
    for r in pick[:2]:  # edited
        j = json.load(open(f"{d}/{r}")); j["cells"].append({"cell_type": "code", "metadata": {}, "source": "print('mine')", "outputs": [], "execution_count": None}); json.dump(j, open(f"{d}/{r}", "w"))
    os.unlink(f"{d}/{pick[2]}"); os.unlink(f"{d}/{pick[3]}")
    open(d + "/my own.ipynb", "w").write('{"cells": [], "mine": 1}'); os.chmod(d + "/my own.ipynb", 0o600)
    return {r: open(f"{d}/{r}", "rb").read() for r in (pick[0], pick[1], "my own.ipynb")}
def kept(name, d, mine): ok(name, all(os.path.exists(f"{d}/{r}") and open(f"{d}/{r}", "rb").read() == b for r, b in mine.items()))
res = {}
for start, then in (("old", "old"), ("new", "new"), ("old", "new"), ("new", "old")):
    d = f"{W}/user_{start}_{then}"; sync(start, d); mine = user(d)
    s, rc, out = sync(then, d); kept(f"made by {start}, user changes, start {then}: user files untouched", d, mine)
    sync(then, d); kept(f"made by {start}, third start {then}: user files untouched", d, mine)
    res[start, then] = tree(d); print("   deleted ones back:", [os.path.exists(f"{d}/{r}") for r in pick[2:4]], f"{s:.2f} s")
for k in list(res)[1:]: same(f"user volume {k} equals old/old", res["old", "old"], res[k])

for v in ("old", "new"):  # the user's own file under a template name before the first start
    d = f"{W}/pre_{v}"; os.makedirs(os.path.dirname(f"{d}/{pick[4]}"), exist_ok=True); open(f"{d}/{pick[4]}", "w").write('{"cells": [], "mine": 2}')
    sync(v, d); sync(v, d); ok(f"{v}: own file with a template's name survives the first start", "mine" in open(f"{d}/{pick[4]}").read())
same("own file before the first start: same tree", tree(W + "/pre_old"), tree(W + "/pre_new"))
for after in (0.3, 0.8, 1.5):
    d = f"{W}/kill{after}"; sync("new", d, kill_after=after); part = len(tree(d)); s, rc, out = sync("new", d)
    same(f"new, killed after {after} s with {part} entries, next start completes", tree(o), {k: x for k, x in tree(d).items() if not k.endswith(".tmp")})
    ok(f"new, killed after {after} s: no leftover .tmp", not [k for k in tree(d) if k.endswith(".tmp")])
for v in ("old", "new"):  # with the detached refresh from GitHub, as in a normal container
    d = f"{W}/net_{v}"; sync(v, d, refresh=True); mine = user(d); s, rc, out = sync(v, d, refresh=True)
    t = time.time(); C = d + "/.unsloth_sync_commit"
    while not os.path.exists(C) and time.time() - t < 420: time.sleep(5)
    time.sleep(60); subprocess.run(["flock", "-w", "600", d + "/.unsloth_sync.lock", "true"])
    ok(f"{v}: the refresh from GitHub finished", os.path.exists(C), f"{time.time() - t:.0f} s; {out[-300:]!r}; " + " ".join(x for x in os.listdir(d) if x.startswith(".unsloth")))
    kept(f"{v} with the refresh from GitHub: user files untouched", d, mine); print("   start took", round(s, 2), "s, commit", open(C).read().strip()[:12] if os.path.exists(C) else "none")
same("with the refresh: same tree", tree(W + "/net_old"), tree(W + "/net_new"))
shutil.rmtree(W, ignore_errors=True)
bad = [n for n, g in RES if not g]; print("FAILED:", bad); print("NBTEST DONE", len(RES), "checks"); sys.exit(bool(bad))
