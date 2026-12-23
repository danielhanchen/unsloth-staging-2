
import argparse, glob, importlib.metadata as md, json, os, subprocess, sys, time
T0 = time.time()
ap = argparse.ArgumentParser()
for k in ("arm", "env", "shard"):
    ap.add_argument("--" + k, type=int)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "spec.json")))
SRC, OUT = os.path.abspath("src"), os.path.abspath("out")
os.makedirs(SRC); os.makedirs(OUT)
arm, env_spec, tests = S["arms"][a.arm], S["envs"][a.env], S["shards"][a.shard]
summary = {"arm": a.arm, "env": a.env, "shard": a.shard, "os": os.environ["STG_OS"]}


def done(fault=None):
    summary["fault"] = fault
    summary["job_seconds"] = round(time.time() - T0)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("FAULT: " + fault if fault else "ok", flush=True)
    sys.exit(1 if fault else 0)


def run(cmd, tries=3, fatal=True, **kw):
    print("+", " ".join(cmd)[:600], flush=True)
    for i in range(tries):
        if subprocess.run(cmd, **kw).returncode == 0:
            return True
        time.sleep(5 * (i + 1))
    if not fatal:
        return False
    done("command failed: " + " ".join(cmd)[:300])


def checkout(repo):
    d = os.path.join(SRC, repo["pkg"])
    g = ["git", "-C", d]
    run(["git", "init", "-q", d], 1)
    run(g + ["config", "core.autocrlf", "false"], 1)
    run(g + ["config", "core.longpaths", "true"], 1)
    run(g + ["fetch", "-q", "--depth", "1", repo["url"], repo["sha"]])
    run(g + ["checkout", "-q", "FETCH_HEAD"], 1)
    if repo.get("patch"):
        run(g + ["apply", "--index", "--whitespace=nowarn", os.path.join(HERE, repo["patch"])], 1)
    return d


trees = {r["pkg"]: checkout(r) for r in [arm, *S["with"]]}
pip = [sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable]
over = os.path.join(SRC, "overrides.txt")      # the env's pins win over every declared range
open(over, "w").write("\n".join(env_spec))
full = pip + ["--torch-backend", "cpu", "--override", over, *S["reqs"], *env_spec]
if not run(full, fatal=sys.platform != "darwin"):
    # The MLX packages need huggingface_hub 1.x, transformers 4.x needs 0.x: the env under test wins.
    print("NOTE: installing without the MLX packages, which do not fit this env", flush=True)
    summary["note"] = "installed without the MLX packages (they do not fit this env)"
    run([r for r in full if not r.startswith("mlx")])
for d in trees.values():
    run(pip + ["--no-deps", "-e", d])
summary["freeze"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions()
                           if str(d.metadata["Name"]).lower().replace("-", "_") not in ("unsloth", "unsloth_zoo"))
main = {n: next((x.split("==", 1)[1] for x in summary["freeze"] if x.lower().startswith(n + "==")), "MISSING")
        for n in ("torch", "transformers", "trl", "peft", "bitsandbytes", "torchao", "pillow", "pytest")}
summary["versions"] = dict(main, python=sys.version.split()[0])
print("VERSIONS", summary["versions"], flush=True)
if "MISSING" in main.values():
    done("not installed: " + ", ".join(k for k, v in main.items() if v == "MISSING"))

d = trees[arm["pkg"]]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", UNSLOTH_IS_PRESENT="1", OMP_NUM_THREADS="4", STG_OUT=OUT,
           PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONPATH=os.pathsep.join([d, os.path.join(d, "tests"), HERE]))
if sys.platform == "darwin":
    env["UNSLOTH_FORCE_GPU_PATH"] = "1"        # else the zoo enters MLX mode without the torch helpers
inside = lambda f, root: os.path.normcase(os.path.realpath(f)).startswith(os.path.normcase(os.path.realpath(root)) + os.sep)
r = subprocess.run([sys.executable, "-c", "import importlib.util as u, json\n"
                    "print(json.dumps({n: u.find_spec(n).origin for n in ('unsloth', 'unsloth_zoo')}))"],
                   cwd=d, env=env, capture_output=True, text=True)
if r.returncode:
    done("unsloth / unsloth_zoo not importable: " + r.stderr[-300:])
summary["modules"] = json.loads(r.stdout)
print("MODULES", summary["modules"], flush=True)
for n, f in summary["modules"].items():
    if not inside(f, trees[n]):
        done(f"{n} is imported from {f}, not from this arm's tree")

here_now = [t for t in tests if os.path.exists(os.path.join(d, t.split("::")[0]))]
summary["absent"] = [t for t in tests if t not in here_now]
if not here_now:
    summary["seconds"] = 0
    done()
cmd = [sys.executable, "-m", "pytest", "-v", "-rfEs", "--tb=short", "-p", "no:cacheprovider", "-p", "stg_plugin",
       "--continue-on-collection-errors", "--junitxml=" + os.path.join(OUT, "junit.xml"), *here_now, *S["opts"]]
print("+", " ".join(cmd), flush=True)
t, log = time.time(), os.path.join(OUT, "pytest.log")
with open(log, "wb") as f:
    try:
        rc = subprocess.run(cmd, cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT,
                            timeout=max(60, S["timeout_min"] * 60 - (t - T0) - 90)).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
summary.update(rc=rc, seconds=round(time.time() - t, 1))
print(open(log, encoding="utf-8", errors="replace").read()[-6000:], flush=True)
for p in glob.glob(os.path.join(OUT, "modules-*.json")):
    for n, f in json.load(open(p)).items():
        if f and "site-packages" in f:
            done(f"the tests imported {n} from {f}, not from this arm's tree")
if rc not in (0, 1, 5):                        # 5 = nothing collected (-k matched nothing here)
    done(f"pytest ended with {rc}")
if rc != 5 and not os.path.exists(os.path.join(OUT, "junit.xml")):
    done("pytest wrote no junit.xml")
done()
