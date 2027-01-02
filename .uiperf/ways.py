"""ways.py TREE DATA HFHOME OUT [--answers] [--only RE] [--start] [--path DIRS]: a fresh server per way in; torch in the server, private MB, seconds, the answer."""
import argparse, base64, json, os, re, shutil, socket, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
import psutil
ap = argparse.ArgumentParser(); A = ap.add_argument; A("tree"); A("data"); A("hf"); A("out"); A("--answers", action="store_true"); A("--only", default="."); A("--start", action="store_true"); A("--path", default=""); A("--model", default=""); A("--reps", type=int, default=1); A("--label", default=""); A("--repeat", type=int, default=1); a = ap.parse_args()
SRC = Path(a.tree).resolve(); DATA = Path(a.data).resolve(); OUT = Path(a.out).resolve(); HF = Path(a.hf).resolve(); CHECK = "/api/hub/datasets/check-format"; SEED = "/api/data-recipe/seed/"
f = lambda n, **k: (CHECK, {"dataset_name": "@UP@" + n, **k}, {}); h = lambda n, env={}, **k: (CHECK, {"dataset_name": n, **k}, env); DEAD = {"HF_DATASETS_SERVER": "http://127.0.0.1:9"}; OFF = {"HF_HUB_OFFLINE": "1"}
up = lambda n: (SEED + "inspect-upload", {"filename": n, "content_base64": base64.b64encode((DATA / n).read_bytes()).decode()}, {})
WAYS = {"Hub, rows from the viewer": h("yahma/alpaca-cleaned"), "Hub, streamed (no viewer)": h("yahma/alpaca-cleaned", DEAD), "Hub, from the cache (offline)": h("trl-internal-testing/zen", OFF, subset="standard_language_modeling", prefer_local_cache=True), "Hub, downloaded earlier (online)": h("trl-internal-testing/zen", subset="standard_language_modeling", prefer_local_cache=True), "Hub with pictures": h("hf-internal-testing/example-documents", train_split="test", is_vlm=True), "Hub with sound": h("hf-internal-testing/librispeech_asr_dummy", subset="clean", train_split="validation"), "Parquet file": f("alpaca.parquet"), "CSV file": f("alpaca.csv"), "JSON file": f("array.json"), "JSONL file": f("alpaca.jsonl"), "folder of Parquet files": f("two_parquet"), "folder of CSV files": f("two_csv"), "folder of JSONL files": f("two_jsonl"), "saved dataset": f("saved"), "Parquet with pictures": f("pictures.parquet", is_vlm=True), "Parquet with sound": f("sound.parquet"), "recipe seed, CSV upload": up("alpaca.csv"), "recipe seed, Hub dataset": (SEED + "inspect", {"dataset_name": "yahma/alpaca-cleaned"}, {})}
ANS = {n: f(n) for n in sorted(os.listdir(DATA)) if n != "c"} | {n + " (pictures wanted)": f(n, is_vlm=True) for n in ("pictures.parquet", "many_pictures.parquet", "saved_pictures", "alpaca.csv", "chat_array.json", "mixed.json")} | {n + " split test": f(n, train_split="test") for n in ("saved_dict", "alpaca.parquet", "alpaca.csv", "array.json", "two_parquet")}
ANS |= {"gone": f("gone.csv"), "up": ("/api/hub/datasets/check-format", {"dataset_name": "../../etc/passwd"}, {}), "no repo": h("unsloth/there-is-no-such-dataset"), "bad name": h("a b"), "builder name": h("csv"), "hub": h("yahma/alpaca-cleaned"), "hub wrong split": h("yahma/alpaca-cleaned", train_split="nope"), "hub subset": h("trl-internal-testing/zen", subset="conversational_prompt_completion"), "hub wrong subset": h("trl-internal-testing/zen", subset="nope"), "hub pictures": h("hf-internal-testing/example-documents", train_split="test", is_vlm=True), "hub sound": h("hf-internal-testing/librispeech_asr_dummy", subset="clean", train_split="validation"), "cache": h("trl-internal-testing/zen", subset="standard_language_modeling", prefer_local_cache=True), "cache missing": h("yahma/alpaca-cleaned", prefer_local_cache=True), "old route": ("/api/datasets/check-format", {"dataset_name": "yahma/alpaca-cleaned"}, {})}
ANS |= {"seed " + n: up(n) for n in ("alpaca.csv", "odd.csv", "bad.csv", "array.json", "alpaca.jsonl", "odd.parquet", "bad.parquet", "pictures.parquet")} | {"seed hub": WAYS["recipe seed, Hub dataset"], "seed hub pictures": (SEED + "inspect", {"dataset_name": "hf-internal-testing/example-documents", "split": "test"}, {}), "seed hub sound": (SEED + "inspect", {"dataset_name": "hf-internal-testing/librispeech_asr_dummy", "split": "validation", "subset": "clean"}, {}), "seed gone": (SEED + "inspect", {"dataset_name": "unsloth/there-is-no-such-dataset"}, {})}
ANS = dict(sorted(ANS.items(), key=lambda x: (x[0] == "saved_torch", "sound" in x[0])))
def serve(env, cases):
    home = OUT.parent / f"home_{OUT.stem}"; shutil.rmtree(home, ignore_errors=True); (home / "user").mkdir(parents=True); shutil.copytree(HF, home / "hf", symlinks=True); UP = home / "assets/datasets/uploads"; shutil.copytree(DATA, UP)
    for n in ("json.py", "torch.py", "datasets.py", "pyarrow.py"): (home / n).write_text("import sys, traceback\nopen(%r, 'a').write(__name__ + ' ' + repr(getattr(sys, 'orig_argv', sys.argv))[:600] + ' ' + repr(traceback.format_stack()[:3])[:600] + chr(10))\nraise SystemExit('the start folder was run')\n" % str(OUT.with_suffix(".evil")))
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    base = f"http://127.0.0.1:{port}"; (home / "dist").mkdir(); (home / "dist/index.html").write_text("<html></html>")
    e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)} | {"PYTHONPATH": os.pathsep.join([str(SRC), str(SRC / "studio/backend"), *a.path.split(os.pathsep)]).rstrip(os.pathsep), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "RAM_DUMP": str(home / "dump"), **env, **{k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_STUDIO_DS")}}
    srv = subprocess.Popen([sys.executable, str(Path(__file__).with_name("wrap.py")), str(SRC / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(home / "dist")], env=e, cwd=str(home), stdout=open(home / "server.log", "w"), stderr=subprocess.STDOUT); P = psutil.Process(srv.pid)
    def ask(p, b=None, t=None):
        r = urllib.request.Request(base + p, data=None if b is None else json.dumps(b).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {t}"} if t else {})})
        try:
            with urllib.request.urlopen(r, timeout=300) as x: return x.status, json.loads(x.read())
        except urllib.error.HTTPError as x: return x.code, json.loads(x.read() or b"null")
    def dump():
        (home / "dump.json").unlink(missing_ok=True); (home / "dump.ask").write_text("1")
        for _ in range(300):
            time.sleep(0.1)
            if (home / "dump.json").exists():
                try: return json.loads((home / "dump.json").read_text())
                except ValueError: pass
        return {"big": ["?"], "who": {}}
    def uss():
        try: return round(P.memory_full_info().uss / 2**20)
        except psutil.AccessDenied: return round(P.memory_info().rss / 2**20)
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            assert srv.poll() is None, (home / "server.log").read_text(errors="replace")[-2500:]
            try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
            except Exception: time.sleep(0.3)
        p0 = (home / "auth/.bootstrap_password").read_text().strip(); tok = ask("/api/auth/login", {"username": "unsloth", "password": p0})[1]; tok = ask("/api/auth/change-password", {"current_password": p0, "new_password": "idle-check-pass-1"}, tok["access_token"])[1]["access_token"]
        t1 = time.time()
        while time.time() - t1 < 60 and ask("/api/health?detect_hardware=true&confirm_torch=true", None, tok)[1].get("torch_unconfirmed"): time.sleep(0.2)
        time.sleep(3 if a.answers else 8); d = dump(); m0 = uss(); early = "torch" in d["big"]; out = []
        for name, (url, body, _) in cases:
            body = {k: v.replace("@UP@", str(UP) + os.sep) if isinstance(v, str) else v for k, v in body.items()}
            t = time.perf_counter(); s, j = ask(url, body, tok); s1 = time.perf_counter() - t
            if a.answers: out.append([name, s, json.loads(re.sub(r"[0-9a-f]{32}_", "ID_", re.sub(r" at 0x[0-9A-Fa-f]+", " at 0x", json.dumps(j).replace(json.dumps(str(home))[1:-1], "@HOME@")))), round(s1, 2), "torch" in dump()["big"]]); continue
            t = time.perf_counter(); [ask(url, body, tok) for _ in range(a.repeat)]; s2 = (time.perf_counter() - t) / a.repeat; time.sleep(6); d = dump(); who = d["who"].get("torch") or [[]]
            row = {"way": name, "status": s, "rows": len((j or {}).get("preview_samples") or (j or {}).get("preview_rows") or []) if isinstance(j, dict) else None, "torch before": early, "torch after": "torch" in d["big"], "MB before": m0, "MB after": uss(), "committed after": round(getattr(P.memory_info(), "private", 0) / 2**20), "s": round(s1, 2), "s again": round(s2, 2), "children": len(P.children(recursive=True)), "by": list(reversed(who[0]))[:9], "codec": list(reversed((d["who"].get("torchcodec") or [[]])[0]))[:5]}
            if a.start:
                t = time.perf_counter(); s, j = ask("/api/train/start", {"model_name": a.model, "training_type": "LoRA/QLoRA", "local_datasets": [], "local_path": body["dataset_name"], "format_type": "alpaca", "max_steps": 5, "batch_size": 1, "max_seq_length": 512, "load_in_4bit": True}, tok); row["start s"] = round(time.perf_counter() - t, 2); row["start"] = str(j)[:200]; time.sleep(2); row["MB right after start"] = uss(); com = lambda: round(getattr(P.memory_info(), "private", P.memory_info().rss) / 2**20); time.sleep(40); row["committed"] = com(); d = dump(); row["MB after start"] = uss(); row["torch after start"] = "torch" in d["big"]; row["start by"] = list(reversed((d["who"].get("torch") or [[]])[0]))[:9]; row["worker"] = d["who"].get("worker"); row["estimate ran"] = "transformers" in d["big"] or bool(list(P.children())); L = (home / "server.log").read_text(errors="replace"); row["log"] = [l[:300] for l in L.splitlines() if "GPU" in l or "attn" in l][-4:]
            out.append(row)
        return out
    finally:
        for q in [*P.children(recursive=True), P]:
            try: q.kill()
            except psutil.Error: pass
        srv.wait(); shutil.copy(home / "server.log", OUT.with_suffix(".server.log"))
OUT.with_suffix(".evil").unlink(missing_ok=True)
if a.answers: res = serve({}, [(k, v) for k, v in ANS.items() if re.search(a.only, k)])
else:
    res = []
    for _ in range(a.reps):
        for k, v in WAYS.items():
            if re.search(a.only, k):
                try: res += serve(v[2], [(k, v)]); r = res[-1]; print(f"{a.label or SRC.name:12} {k:32} {r['status']} rows {r['rows']} | torch {r['torch before']!s:5} -> {r['torch after']!s:5} | {r['MB before']:4} -> {r['MB after']:4} MB (committed {r['committed after']}) | {r['s']:5} s, again {r['s again']:5} s" + (f" | start {r['start s']} s, {r['MB right after start']} MB at once, {r['MB after start']} MB later, committed {r['committed']} MB, torch {r['torch after start']} {r['worker']} {r['start'][:60]} {r['log'][-2:]} BY {' < '.join(r['start by'][:6])}" if a.start else "") + (f"\n      by {' < '.join(r['by'][:7])}" if r["by"] else ""), flush=True)
                except Exception as e: print("!!", k, repr(e)[:1500], flush=True)
OUT.write_text(json.dumps(res, indent=1)); print("files of the start folder run:", (OUT.with_suffix(".evil").exists() and OUT.with_suffix(".evil").read_text()[:1500]))
