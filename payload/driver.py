"""Build both wheels from their commit + patch, install one variant into a new environment, run smoke.py."""
import glob, json, os, re, shutil, subprocess, sys, time
P = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(f"{P}/spec.json")); C = S["cases"][int(sys.argv[1])]
W = os.path.abspath("w"); os.makedirs(W, exist_ok = True); O = os.path.abspath("out"); os.makedirs(O, exist_ok = True); J = f"{O}/result.json"
log = open(f"{O}/log.txt", "a", encoding = "utf-8", errors = "replace"); meta = {"case": C}
def run(cmd, tries = 1, env = None, cwd = W, must = True, timeout = 1500):
    for k in range(tries):
        t = time.time()
        try: r = subprocess.run(cmd, cwd = cwd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, timeout = timeout); rc, txt = r.returncode, r.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as e: rc, txt = 124, (e.stdout or b"").decode("utf-8", "replace") + "\nTIMEOUT"
        log.write(f"\n$ {' '.join(cmd)}\n{txt}\n[rc {rc}, {time.time() - t:.0f}s]\n"); log.flush()
        if rc == 0: break
        time.sleep(10)
    if rc and must: fin("harness: " + " ".join(cmd)[:120])
    return rc, txt
def fin(v):
    meta["verdict"] = v; json.dump(meta, open(f"{O}/meta.json", "w"), indent = 1); print("VERDICT", C["name"], v); print(open(J).read() if os.path.exists(J) else ""); log.flush(); print(open(f"{O}/log.txt", encoding = "utf-8").read()[-6000:]); sys.exit(0 if v == "ok" else 1)
def disk(tag): meta["disk_free_gb " + tag] = {d: round(shutil.disk_usage(d).free / 2**30) for d in ({"C:/", W} if os.name == "nt" else {W})}
if C.get("extra") or C.get("auto"):
    disk("before")
    if os.environ.get("GITHUB_ACTIONS"):   # only what the runner's own user may delete
        for d in (["C:/Android", "C:/hostedtoolcache/windows/CodeQL", "C:/ghcup"] if os.name == "nt" else ["/opt/hostedtoolcache/CodeQL", "/usr/local/lib/android", "/usr/share/dotnet", "/usr/share/swift"]): shutil.rmtree(d, ignore_errors = True)
    os.makedirs(f"{W}/tmp"); os.environ.update(TMPDIR = f"{W}/tmp", TEMP = f"{W}/tmp", TMP = f"{W}/tmp"); disk("after")
whl = {}
for e in S["sets"][C["set"]]:
    d = f"{W}/{e['pkg']}"; os.makedirs(d)
    run(["git", "init", "-q", d]); run(["git", "-C", d, "remote", "add", "origin", e["url"]]); run(["git", "-C", d, "fetch", "-q", "--depth", "1", "origin", e["sha"]], 3); run(["git", "-C", d, "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "checkout", "-q", "FETCH_HEAD"])
    if e.get("patch"): run(["git", "-C", d, "-c", "core.autocrlf=false", "apply", f"{P}/{e['patch']}"])
    run(["uv", "build", "-q", "--wheel", "--out-dir", f"{W}/dist", d], 2)
    whl[e["pkg"]] = glob.glob(f"{W}/dist/{e['pkg']}-*.whl")[0]
if C.get("abi"):
    meta["abi"] = []
    for tv in C["abi"]["torch"]:
        v = f"{W}/v{tv}"; run(["uv", "venv", "-q", "--python", C["python"], v], 2); q = f"{v}/Scripts/python.exe" if os.name == "nt" else f"{v}/bin/python"; cu = C["index"]
        run(["uv", "pip", "install", "-q", "--no-cache", "--python", q, "--index-strategy", "unsafe-best-match", "--extra-index-url", f"https://download.pytorch.org/whl/{cu}", f"torch=={tv}+{cu}", "numpy"], 2)
        for mv in C["abi"]["mslk"]:
            if run(["uv", "pip", "install", "-q", "--no-cache", "--no-deps", "--python", q, "--reinstall-package", "mslk", "--index-url", f"https://download.pytorch.org/whl/{cu}", f"mslk=={mv}+{cu}"], 2, must = False)[0]: meta["abi"].append(f"{tv} {mv}: no wheel"); continue
            t = run([q, f"{P}/abi.py"], must = False)[1]; a = [l for l in t.splitlines() if l.startswith("ABI ")]; meta["abi"].append(json.loads(a[0][4:]) if a else f"{tv} {mv}: CRASH {t[-300:]}")
        # PyPI's xformers 0.0.35 has its own kernels and needs no mslk: does its library load?
        run(["uv", "pip", "uninstall", "-q", "--python", q, "mslk"], must = False)
        for src in C["abi"].get("xf", ["xformers==0.0.35"]):
            run(["uv", "pip", "install", "-q", "--no-cache", "--no-deps", "--python", q, "--reinstall-package", "xformers", src], 2, must = False)
            t = run([q, "-c", "import torch, xformers, xformers.ops as o; import xformers._cpp_lib as c; print('XF35', torch.__version__, 'load error:', repr(getattr(c, '_cpp_library_load_exception', 'no such name'))[:300], 'mea:', hasattr(o, 'memory_efficient_attention'), 'native:', sorted(x for x in __import__('os').listdir(xformers.__path__[0]) if x.endswith(('.so', '.pyd', '.dll'))), 'ops:', len([n for n in torch._C._dispatch_get_all_op_names() if n.startswith('xformers')]))"], must = False)[1]
            meta["abi"].append(src[-70:] + ' ' + ([l for l in t.splitlines() if l.startswith("XF35")] or [f"XF35 {tv} FAIL {t[-300:]}"])[0])
        shutil.rmtree(v, ignore_errors = True)
    print(json.dumps(meta["abi"], indent = 1)); fin("ok")
run(["uv", "venv", "-q", "--seed", "--python", C["python"], f"{W}/venv"], 2)
py = f"{W}/venv/Scripts/python.exe" if os.name == "nt" else f"{W}/venv/bin/python"
ex = C.get("extra") or "huggingface"
pk = [whl["unsloth_zoo"], f"{whl['unsloth']}[{ex}]"] + C["pins"]
if C.get("extra") and not C.get("plain"):   # as the printed command does it: unsloth_zoo first and alone. Both in one pip call sends pip into endless backtracking when torch is not the newest.
    run([py, "-m", "pip", "install", "--no-deps", whl["unsloth_zoo"]], 2); pk = pk[1:]
if C.get("plain"): pk = [whl["unsloth"] + (f"[{C['extra']}]" if C.get("extra") else ""), C["zoo"] if C.get("zoo") else whl["unsloth_zoo"]] + C["pins"]
if C.get("pypi"): pk = C["pypi"]
if C.get("oldunsloth"): pk = [C["oldunsloth"], whl["unsloth_zoo"]] + C["pins"]
idx = ["--extra-index-url", "https://download.pytorch.org/whl/" + C["index"]] if C.get("index") else []
if C["tool"] == "pip": cmd = [py, "-m", "pip", "install", "--no-cache-dir", *idx, *pk]
else: cmd = ["uv", "pip", "install", "--no-cache", "--python", py, *(["--index-strategy", "unsafe-best-match"] if idx else []), *idx, *pk]
if C.get("auto"):   # what _auto_install.py prints for a faked torch, run as printed; only the two git URLs point at the branch trees
    tv, cu = C["auto"]; code = ("import sys, types; t = types.ModuleType('torch'); t.__version__ = %r; t.version = types.SimpleNamespace(cuda = %r); t.cuda = types.SimpleNamespace(get_device_capability = lambda: (9, 0)); t._C = types.SimpleNamespace(_GLIBCXX_USE_CXX11_ABI = True); sys.modules['torch'] = t; exec(open(%r).read(), {})" % (tv, cu, f"{W}/unsloth/unsloth/_auto_install.py"))
    run([py, "-m", "pip", "install", "-q", "packaging"], 2); line = run([py, "-c", code])[1].strip().splitlines()[-1]; meta["printed"] = line
    uri = lambda p: "file:///" + p.replace(os.sep, "/").lstrip("/")
    line = line.replace("git+https://github.com/unslothai/unsloth-zoo.git", uri(f"{W}/unsloth_zoo")).replace("git+https://github.com/unslothai/unsloth.git", uri(f"{W}/unsloth")); assert "github.com" not in line, line
    meta["run_as"] = line; os.environ["PATH"] = os.path.dirname(py) + os.pathsep + os.environ["PATH"]; cmd = ["bash", "-c", line]
    if os.name == "nt": open(f"{W}/auto.bat", "w").write("@echo off\n" + line.replace("%", "%%") + "\n"); cmd = ["cmd", "/c", "auto.bat"]
    for q in ("unsloth", "unsloth_zoo"): shutil.rmtree(f"{W}/{q}/build", ignore_errors = True)
t = time.time(); rc, txt = run(cmd, 1 if C.get("auto") else 2, must = False); meta["install_s"] = round(time.time() - t)
if C.get("expect_fail"): meta["message"] = txt[-900:]; fin("ok" if rc else "installed, but should not")
if rc: fin("install failed")
meta["pip_check"] = run([py, "-m", "pip", "check"], must = False)[1][-1500:]
if C.get("extra") or C.get("auto"): disk("installed"); shutil.rmtree(f"{W}/tmp", ignore_errors = True); os.makedirs(f"{W}/tmp", exist_ok = True)
if C.get("expect"):
    got = json.loads(run([py, "-c", "import json; from importlib.metadata import version as v; print(json.dumps({k: v(k) for k in %r}))" % (list(C["expect"]),)])[1].strip().splitlines()[-1]); meta["got"] = got
    if got != C["expect"]: fin(f"wrong versions {got}")
shutil.copy(f"{P}/smoke.py", f"{W}/smoke.py")
env = {**os.environ, "PYTHONUTF8": "1"}
if C.get("attrs"):
    shutil.copy(f"{P}/attrs.py", f"{W}/attrs.py"); run([py, "attrs.py", f"{O}/attrs.json"], env = env, must = False)
if C.get("pytest"):
    run([py, "-m", "pip", "install", "-q", "pytest<9.2"], 2)
    meta["pytest"] = run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", *C["pytest"]], cwd = f"{W}/unsloth_zoo", env = env, must = False, timeout = 3000)[1][-6000:]; print(meta["pytest"])
if C.get("loop"):
    [shutil.copy(f"{P}/{f}", f"{W}/{f}") for f in ("loop.py", "plain.py")]; meta["loop"] = run([py, "loop.py", py, str(C["loop"]), O, C.get("script", "smoke.py")], env = {**env, **C.get("env", {})}, must = False, timeout = 3600)[1][-30000:]; print(meta["loop"]); fin("ok")
if C.get("step2"):
    for f in ("mods", "trl3"):
        shutil.copy(f"{P}/{f}.py", f"{W}/{f}.py"); e2 = dict(env)
        if f == "mods": e2["UNSLOTH_ALLOW_CPU"] = "1"
        rc, txt = run([py, "-X", "faulthandler", f"{f}.py", f"{O}/{f}.json"], env = e2, must = False, timeout = 900); meta[f] = json.load(open(f"{O}/{f}.json")) if os.path.exists(f"{O}/{f}.json") else f"rc {rc} " + txt[-1500:]
for ph in ("gpuimport", "train", "reload"):
    if ph == "gpuimport" and sys.platform == "darwin": continue
    env.pop("UNSLOTH_ALLOW_CPU", None)
    if ph == "gpuimport": env["UNSLOTH_ALLOW_CPU"] = "1"
    rc, txt = run([py, "-X", "faulthandler", "smoke.py", J, ph], env = env, must = False, timeout = C.get("ph_timeout", 1200))
    meta[ph + "_tail"] = txt[-2500:]; meta[ph + "_unsloth_lines"] = [l[:300] for l in txt.splitlines() if re.search("Failed|Unsloth:|WARN|warn|Triton|triton", l)][:25]
    if rc == 124 and ph == "train" and json.load(open(J)).get("train") == "ok": meta["exit_hang"] = True; continue
    if rc: fin(f"{ph} failed")
fin("ok")
