"""Install Unsloth Studio for real and use it: main fresh, that install updated to the PR, the PR fresh.

Each phase runs the installer of that checkout (`--local`), starts Studio and, through its own API, trains (16-bit and,
with a GPU, 4-bit) with TensorBoard logs on, runs a Data Recipe as preview and as full job, and chats with a small GGUF.
Then, in the same environment: import unsloth, decode wav and m4a rows, write a TensorBoard log.
Standard library only. Results go to --out after every check."""
import argparse, json, math, os, platform, re, secrets, shutil, signal, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

WIN = os.name == "nt"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Api:
    def __init__(self, port):
        self.base, self.token = f"http://127.0.0.1:{port}", None

    def call(self, method, path, body=None, timeout=900):
        data = None if body is None else json.dumps(body).encode()
        head = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.token:
            head["Authorization"] = f"Bearer {self.token}"
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, data, head, method=method), timeout=timeout) as r:
                raw, code = r.read().decode("utf-8", "replace"), r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read().decode("utf-8", "replace"), e.code
        try:
            return code, json.loads(raw)
        except ValueError:
            return code, raw

    def ok(self, method, path, body=None, **kw):
        code, out = self.call(method, path, body, **kw)
        if code != 200:
            raise RuntimeError(f"{method} {path} -> {code}: {str(out)[:900]}")
        return out

    def login(self, password):
        out = self.ok("POST", "/api/auth/login", {"username": "unsloth", "password": password})
        self.token = out["access_token"]
        if out.get("must_change_password"):
            new = secrets.token_urlsafe(24)
            self.token = self.ok("POST", "/api/auth/change-password", {"current_password": password, "new_password": new})["access_token"]
            return new
        return password


def install(tree, home, log):
    env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_SKIP_AUTOSTART="1", PYTHONUTF8="1")
    cmd = (["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tree / "install.ps1"), "--local"] if WIN
           else ["bash", str(tree / "install.sh"), "--local"])
    t = time.time()
    with open(log, "ab") as f:
        rc = subprocess.run(cmd, cwd=tree, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
    say("install rc", rc, f"{time.time() - t:.0f}s")
    return rc


def venv_python(home):
    for cfg in sorted(home.glob("*/pyvenv.cfg")):
        for p in ("Scripts/python.exe", "bin/python"):
            if (cfg.parent / p).exists():
                return cfg.parent / p
    raise FileNotFoundError(f"no environment under {home}")


def in_env(py, code, env=None, timeout=1500):
    r = subprocess.run([str(py), "-X", "utf8", "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, **(env or {})), timeout=timeout)
    return r.returncode, r.stdout, r.stderr


PACKAGES = """
import json, importlib.metadata as m
names = {}
for d in m.distributions():
    n = (d.metadata["Name"] or "").lower().replace("_", "-")
    if n: names[n] = d.version
print("JSON" + json.dumps(names))
"""

DEVICE = """
import json, torch
kind = "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
hip = getattr(torch.version, "hip", None)
print("JSON" + json.dumps({"torch": torch.__version__, "kind": ("rocm" if hip else kind) if kind == "cuda" else kind,
      "name": torch.cuda.get_device_name(0) if kind == "cuda" else kind}))
"""

LOG_WRITER = """
import sys, tempfile, glob, json
from torch.utils.tensorboard import SummaryWriter
d = tempfile.mkdtemp(); w = SummaryWriter(d)
w.add_scalar("loss", 1.0, 1); w.add_text("t", "x"); w.add_hparams({"lr": 1.0}, {"loss": 1.0}); w.close()
print("JSON" + json.dumps({"files": len(glob.glob(d + "/**/events.out.tfevents.*", recursive=True)), "grpc_loaded": "grpc" in sys.modules}))
"""

AUDIO = """
import io, json, sys, warnings
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    import unsloth
import numpy as np, soundfile as sf
from datasets import Audio, Dataset
rate = 22050; tone = (0.4 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype("float32")
b = io.BytesIO(); sf.write(b, tone, rate, format="WAV"); rows = [{"path": "a.wav", "bytes": b.getvalue()}]
import av
m = io.BytesIO()
with av.open(m, "w", format="mp4") as c:
    s = c.add_stream("aac", rate=rate); s.layout = "mono"
    f = av.AudioFrame.from_ndarray(tone[None, :], format="flt", layout="mono"); f.sample_rate = rate
    for p in s.encode(f): c.mux(p)
    for p in s.encode(None): c.mux(p)
rows.append({"path": "a.m4a", "bytes": m.getvalue()})
ds = Dataset.from_dict({"audio": rows}).cast_column("audio", Audio(sampling_rate=16000))
got = []
for i in range(2):
    a = ds[i]["audio"]; x = np.asarray(a["array"]); got.append([int(x.size), round(float(abs(x).max()), 2)])
print("JSON" + json.dumps({"rows": got, "torchcodec": "used" if sys.modules.get("torchcodec") else "off",
      "said": [str(w.message)[:260] for w in seen if "torchcodec" in str(w.message)]}))
"""


def env_json(py, code, **kw):
    rc, out, err = in_env(py, code, **kw)
    for line in out.splitlines()[::-1]:
        if line.startswith("JSON"):
            return json.loads(line[4:])
    raise RuntimeError(f"rc {rc}: {(err or out)[-900:]}")


class Studio:
    def __init__(self, py, home, port, log):
        exe = py.parent / ("unsloth.exe" if WIN else "unsloth")
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
        self.home, self.f = home, open(log, "ab")
        self.p = subprocess.Popen([str(exe), "studio", "-H", "127.0.0.1", "-p", str(port)], stdin=subprocess.DEVNULL, stdout=self.f,
                                  stderr=subprocess.STDOUT, env=dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), PYTHONUTF8="1"), **kw)
        self.api = Api(port)

    def ready(self, saved, limit=600):
        end = time.time() + limit
        boot = self.home / "auth" / ".bootstrap_password"
        while time.time() < end:
            if self.p.poll() is not None:
                raise RuntimeError(f"Studio ended with {self.p.returncode}")
            try:
                code, h = self.api.call("GET", "/api/health", timeout=5)
                if code == 200 and isinstance(h, dict) and h.get("status") == "healthy":
                    word = saved or (boot.read_text(encoding="utf-8").strip() if boot.exists() else "")
                    if word:
                        return self.api.login(word)
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise TimeoutError("Studio did not start")

    def stop(self):
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.p.pid)], capture_output=True)
        else:
            for s in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.p.pid, s)
                except OSError:
                    break
                for _ in range(40):
                    if self.p.poll() is not None:
                        break
                    time.sleep(0.25)
        self.p.wait(30)
        self.f.close()


def poll(fetch, done, limit):
    end, state = time.time() + limit, None
    while time.time() < end:
        state = fetch()
        if done(state):
            return state
        time.sleep(1)
    raise TimeoutError(f"still {str(state)[:500]}")


def train(st, home, model, four_bit, steps=5, tensorboard=True):
    data = home / "assets" / "datasets" / "uploads" / "real_run.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}: what is the word?"},
                    {"role": "assistant", "content": "The word is sloth."}]}) for i in range(16)) + "\n", encoding="utf-8")
    before = {str(p) for p in home.rglob("events.out.tfevents.*")}
    st.api.call("POST", "/api/train/reset", {})
    job = st.api.ok("POST", "/api/train/start", {
        "model_name": model, "training_type": "LoRA/QLoRA", "format_type": "chatml", "local_datasets": [str(data)],
        "project_name": "real-run", "load_in_4bit": four_bit, "max_seq_length": 256, "max_steps": steps, "num_epochs": 0,
        "batch_size": 2, "gradient_accumulation_steps": 1, "learning_rate": "2e-4", "lora_r": 8, "lora_alpha": 16, "save_steps": 10000,
        "random_seed": 3407, "warmup_steps": 0, "enable_tensorboard": tensorboard, "tensorboard_dir": "runs"})
    if job.get("status") not in ("queued", "pending"):
        raise RuntimeError(str(job)[:600])

    def fetch():
        code, s = st.api.call("GET", "/api/train/status")
        return s if isinstance(s, dict) else {"phase": f"http {code}"}

    end = poll(fetch, lambda s: s.get("phase") in ("completed", "error", "stopped"), 2400)
    losses = [x for x in ((end.get("metric_history") or {}).get("loss") or []) if x is not None]
    logs = [p for p in home.rglob("events.out.tfevents.*") if str(p) not in before]
    good = end["phase"] == "completed" and len(losses) >= steps and all(math.isfinite(x) for x in losses)
    if not good:
        raise RuntimeError(f"{end.get('phase')}: {end.get('message')} {end.get('error')} losses {losses}"[:900])
    return {"losses": [round(x, 4) for x in losses], "tensorboard_files": len(logs), "tensorboard_bytes": sum(p.stat().st_size for p in logs)}


def logged(run):
    if not isinstance(run, dict) or run["tensorboard_bytes"] < 200:
        raise RuntimeError(f"training wrote no TensorBoard log: {str(run)[:200]}")
    return {"rows": run["tensorboard_files"]}


def recipe(st, kind):
    rec = {"columns": [{"name": "n", "column_type": "sampler", "sampler_type": "category", "params": {"values": ["a", "b"]}},
                       {"name": "out", "column_type": "expression", "expr": "hello {{ n }}"}]}
    v = st.api.ok("POST", "/api/data-recipe/validate", {"recipe": rec})
    if not v.get("valid"):
        raise RuntimeError(f"validate: {v}"[:900])
    # The job before this one can still be closing: 409 "job already running" for a moment.
    code, made = poll(lambda: st.api.call("POST", "/api/data-recipe/jobs", {"recipe": rec, "run": {"rows": 4, "execution_type": kind}}), lambda r: r[0] != 409, 60)
    if code != 200:
        raise RuntimeError(f"jobs -> {code}: {made}"[:600])
    job = made["job_id"]
    end = poll(lambda: st.api.ok("GET", f"/api/data-recipe/jobs/{job}/status"), lambda s: s.get("status") in ("completed", "error", "failed", "cancelled"), 900)
    if end["status"] != "completed":
        raise RuntimeError(str({k: end.get(k) for k in ("status", "error", "message")})[:900])
    rows = st.api.ok("GET", f"/api/data-recipe/jobs/{job}/dataset")["dataset"]
    if len(rows) != 4 or any(r["out"] != f"hello {r['n']}" for r in rows):
        raise RuntimeError(f"wrong rows {rows}"[:600])
    return {"rows": len(rows), "first": rows[0].get("out")}


def chat(st, repo, variant):
    st.api.ok("POST", "/api/inference/load", {"model_path": repo, "gguf_variant": variant, "max_seq_length": 2048}, timeout=1800)
    out = st.api.ok("POST", "/v1/chat/completions", {"model": repo, "stream": False, "max_tokens": 24, "temperature": 0,
                    "messages": [{"role": "user", "content": "Reply with one short sentence about sloths."}]}, timeout=900)
    text = out["choices"][0]["message"]["content"]
    st.api.call("POST", "/api/inference/unload", {"model_path": repo})
    if not (text or "").strip():
        raise RuntimeError(f"empty answer {out}"[:600])
    return {"text": text.strip()[:120]}


def phase(name, tree, home, args, report, port):
    r = report["phases"][name] = {"tree": str(tree), "checks": {}}
    save = lambda: Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    logs = Path(args.out).parent

    def check(key, fn):
        t = time.time()
        try:
            r["checks"][key] = {"ok": True, "detail": fn()}
        except Exception as e:  # noqa: BLE001 - every failure is a result
            r["checks"][key] = {"ok": False, "detail": f"{type(e).__name__}: {e}"[:1200]}
        r["checks"][key]["s"] = round(time.time() - t, 1)
        say(name, key, "ok" if r["checks"][key]["ok"] else "FAILED", str(r["checks"][key]["detail"])[:500])
        save()
        return r["checks"][key]["ok"]

    say("====", name, tree)
    r["install_rc"] = install(tree, home, logs / f"{name}-install.log")
    save()
    if r["install_rc"] != 0:
        say(Path(logs / f"{name}-install.log").read_text(encoding="utf-8", errors="replace")[-3000:])
    py = venv_python(home)
    have = env_json(py, PACKAGES)
    r["packages"] = {k: have.get(k) for k in ("unsloth", "torch", "tensorboard", "absl-py", "grpcio", "werkzeug", "jiwer", "rapidfuzz",
                     "torch-c-dlpack-ext", "torchcodec", "jsonpath-rust-bindings", "data-designer", "bitsandbytes", "mlx", "protobuf")}
    r["package_count"] = len(have)
    say(name, "packages", len(have), r["packages"])
    check("device", lambda: env_json(py, DEVICE))
    dev = (r["checks"]["device"]["detail"] or {}) if r["checks"]["device"]["ok"] else {}
    gpu = isinstance(dev, dict) and dev.get("kind") in ("cuda", "rocm")
    check("log_writer", lambda: env_json(py, LOG_WRITER))
    check("audio_decode", lambda: env_json(py, AUDIO))
    st = Studio(py, home, port, logs / f"{name}-studio.log")
    try:
        if check("studio_start", lambda: report["_pw"].__setitem__(str(home), st.ready(report["_pw"].get(str(home)))) or "healthy"):
            check("recipe_preview", lambda: recipe(st, "preview"))
            check("recipe_full", lambda: recipe(st, "full"))
            check("train_16bit", lambda: train(st, home, args.train_model, False))
            check("tensorboard_log", lambda: logged(r["checks"]["train_16bit"]["detail"]))
            if gpu:
                check("train_4bit", lambda: train(st, home, args.train_model_4bit, True))
            check("chat_gguf", lambda: chat(st, args.gguf, args.variant))
    finally:
        st.stop()
    text = (logs / f"{name}-studio.log").read_text(encoding="utf-8", errors="replace")
    r["log_errors"] = [line[:300] for line in text.splitlines() if re.search(r"Traceback|ModuleNotFoundError|ImportError", line)][:20]
    save()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--head", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True)
    p.add_argument("--phases", default="main,update,fresh")
    p.add_argument("--port", type=int, default=8977)
    p.add_argument("--train-model", default="unsloth/gemma-3-270m-it")
    p.add_argument("--train-model-4bit", default="unsloth/Qwen3-0.6B")
    p.add_argument("--gguf", default="unsloth/gemma-3-270m-it-GGUF")
    p.add_argument("--variant", default="Q8_0")
    a = p.parse_args()
    a.out = str(Path(a.out).resolve())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    report = {"system": platform.platform(), "machine": platform.machine(), "phases": {}, "_pw": {}}
    base, head, work = a.base.resolve(), a.head.resolve(), a.work.resolve()
    plan = {"main": (base, work / "a"), "update": (head, work / "a"), "fresh": (head, work / "b")}
    for i, name in enumerate(a.phases.split(",")):
        tree, home = plan[name]
        home.mkdir(parents=True, exist_ok=True)
        try:
            phase(name, tree, home, a, report, a.port + i)
        except Exception as e:  # noqa: BLE001
            report["phases"].setdefault(name, {})["crash"] = f"{type(e).__name__}: {e}"[:1500]
            say(name, "CRASH", report["phases"][name]["crash"])
        if name != "main" or "update" not in a.phases:
            shutil.rmtree(home, ignore_errors=True)
    report.pop("_pw")
    ref = report["phases"].get("main", {}).get("checks", {})
    lost, keys = [], []
    for ph in report["phases"].values():
        keys += [k for k in ph.get("checks", {}) if k not in keys]
    print("\n| Check | " + " | ".join(report["phases"]) + " |\n|---|" + "---|" * len(report["phases"]))
    for k in keys:
        cells = [ph.get("checks", {}).get(k) for ph in report["phases"].values()]
        print(f"| {k} | " + " | ".join("-" if c is None else "ok" if c["ok"] else "FAILED" for c in cells) + " |")
    for name, ph in report["phases"].items():
        if name != "main" and ("crash" in ph or ph.get("install_rc")):
            lost.append(f"{name}: {ph.get('crash') or 'installer rc ' + str(ph['install_rc'])}")
        for k, c in ph.get("checks", {}).items():
            if name != "main" and not c["ok"] and ref.get(k, {}).get("ok", True):
                lost.append(f"{name}: {k}")
    report["regressions"] = lost
    report["verdict"] = "REGRESSION" if lost else "OK" if any(n != "main" for n in report["phases"]) else "NO_HEAD"
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("VERDICT", report["verdict"], lost, flush=True)
    sys.exit(1 if lost else 0)


main()
