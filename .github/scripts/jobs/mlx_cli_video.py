"""`unsloth train` base vs head on video / image / text datasets with a tiny Qwen3.5 VLM.

Base = the same tree with only unsloth_cli/commands/train.py from --base-sha. Runs on Apple Silicon (staging job)
and, with STUDIO_PYTHON / STUDIO_SRC set, on CUDA."""

import argparse, json, os, re, shutil, subprocess, sys, tempfile, urllib.request
from pathlib import Path

GEN = r"""
import json,sys,av,numpy as np
from pathlib import Path
from PIL import Image
o=Path(sys.argv[1]); rng=np.random.default_rng(0)
def clip(p,seed):
    c=av.open(str(p),"w"); s=c.add_stream("mpeg4",rate=8); s.width=s.height=64; s.pix_fmt="yuv420p"
    for i in range(16):
        a=np.zeros((64,64,3),np.uint8); a[:,:,seed%3]=80+seed*10; a[i*2:i*2+16,i*3:i*3+16]=255
        for q in s.encode(av.VideoFrame.from_ndarray(a,format="rgb24")): c.mux(q)
    for q in s.encode(): c.mux(q)
    c.close()
V,M,I,T=[],[],[],[]
for i in range(8):
    p=o/f"c{i}.mp4"; clip(p,i); q=o/f"i{i}.png"
    Image.fromarray(rng.integers(0,255,(64,64,3),np.uint8)).save(q)
    V.append({"video":str(p),"text":f"square number {i} moves"})
    M.append({"messages":[{"role":"user","content":[{"type":"video","video":str(p)},{"type":"text","text":"What moves?"}]},
                          {"role":"assistant","content":[{"type":"text","text":f"square number {i}"}]}]})
    I.append({"image":str(q),"text":f"noise number {i}"})
    T.append({"instruction":f"Say number {i} about a video","output":f"number {i}"})
for n,r in (("video",V),("video_messages",M),("image",I),("text",T)):
    (o/f"{n}.jsonl").write_text("\n".join(map(json.dumps,r)))
"""
READ = r"""
import json,sys
from pathlib import Path
from safetensors.numpy import load_file
import numpy as np
fs=[f for f in Path(sys.argv[1]).rglob("adapter*.safetensors") if "checkpoint" not in str(f)] or list(Path(sys.argv[1]).rglob("adapter*.safetensors"))
r={"file":str(fs[0]) if fs else None,"vision":[0,0],"language":[0,0]}
for k,v in (load_file(fs[0]).items() if fs else ()):
    if "lora_b" in k.lower():
        s="vision" if "visual" in k or "vision" in k else "language"
        r[s][1]+=1; r[s][0]+=int(np.abs(v.astype("float32")).max()>0)
for t in Path(sys.argv[1]).rglob("trainer_state.json"):
    r["losses"]=[h["loss"] for h in json.loads(t.read_text())["log_history"] if "loss" in h]
print("READ "+json.dumps(r))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-sha", required = True)
    p.add_argument(
        "--model", default = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"
    )
    p.add_argument("--steps", default = "4")
    p.add_argument("--out", default = "cli_video.json")
    p.add_argument("--tiny", action = "store_true")
    a = p.parse_args()
    mlx = sys.platform == "darwin"
    py = os.environ.get("STUDIO_PYTHON")
    src = Path(os.environ.get("STUDIO_SRC") or os.getcwd())
    tmp = Path(tempfile.mkdtemp())
    if py:
        home = Path(
            py
        ).parent.parent.parent  # <home>/unsloth_studio/bin/python, symlink not resolved
    else:
        # The user's own environment: a hand-made pip mix clashes with Studio's Transformers sidecars.
        home = tmp / "studio"
        e = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_SKIP_AUTOSTART": "1"}
        for k in ("PYTHONPATH", "UNSLOTH_IS_PRESENT"):
            e.pop(k, None)
        i = subprocess.run(
            ["bash", "install.sh", "--local"],
            cwd = src,
            env = e,
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            timeout = 2400,
        )
        print("\n".join(i.stdout.splitlines()[-15:]), flush = True)
        py = str(home / "unsloth_studio/bin/python")
        assert i.returncode == 0 and Path(py).exists(), f"install.sh rc={i.returncode}"
    trees = {"head": src, "base": tmp / "base"}
    shutil.copytree(
        src,
        trees["base"],
        ignore = shutil.ignore_patterns(".git", "node_modules", "dist", ".venv*", "unsloth_studio"),
    )
    url = f"https://raw.githubusercontent.com/unslothai/unsloth/{a.base_sha}/unsloth_cli/commands/train.py"
    (trees["base"] / "unsloth_cli/commands/train.py").write_bytes(
        urllib.request.urlopen(url, timeout = 60).read()
    )
    assert (trees["base"] / "unsloth_cli/commands/train.py").read_bytes() != (
        src / "unsloth_cli/commands/train.py"
    ).read_bytes(), "base == head"
    data = tmp / "data"
    data.mkdir()
    subprocess.run([py, "-c", GEN, str(data)], check = True)
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONUNBUFFERED": "1"}
    for k in ("PYTHONPATH", "UNSLOTH_IS_PRESENT"):
        env.pop(k, None)
    res = {}
    for ds in ("video", "video_messages", "image", "text"):
        for arm in ("base", "head"):
            out = tmp / f"{ds}_{arm}"
            tree = trees[arm]
            who = subprocess.run(
                [py, "-c", "import unsloth_cli.commands.train as t;print(t.__file__)"],
                cwd = tree,
                env = env,
                capture_output = True,
                text = True,
            )
            assert str(tree.resolve()) in str(
                Path(who.stdout.strip().splitlines()[-1]).resolve()
            ), (who.stdout, who.stderr[-2000:])
            cmd = [
                py,
                "-m",
                "unsloth_cli",
                "train",
                "--model",
                a.model,
                "--local-dataset",
                str(data / f"{ds}.jsonl"),
                "--max-steps",
                a.steps,
                "--save-steps",
                a.steps,
                "--batch-size",
                "2",
                "--gradient-accumulation-steps",
                "1",
                "--warmup-steps",
                "0",
                "--learning-rate",
                "1e-3",
                "--lora-r",
                "4",
                "--lora-dropout",
                "0",
                "--no-load-in-4bit",
                "--vision-all-linear",
                "--max-seq-length",
                "1024",
                "--output-dir",
                str(out),
            ]
            try:
                r = subprocess.run(
                    cmd,
                    cwd = tree,
                    env = env,
                    stdout = subprocess.PIPE,
                    stderr = subprocess.STDOUT,
                    text = True,
                    timeout = 900,
                )
                log, rc = r.stdout, r.returncode
            except subprocess.TimeoutExpired as e:
                log, rc = (
                    (e.stdout or b"").decode(errors = "replace")
                    if isinstance(e.stdout, bytes)
                    else (e.stdout or ""),
                    "timeout",
                )
            rd = subprocess.run([py, "-c", READ, str(out)], capture_output = True, text = True)
            m = re.search(r"READ (.*)", rd.stdout)
            info = json.loads(m[1]) if m else {"read_error": rd.stderr[-300:]}
            info["losses"] = info.get("losses") or (
                [
                    float(x)
                    for x in re.findall(r"['\"]?\bloss['\"]?\s*[:=]\s*['\"]?([0-9]+\.[0-9]+)", log)
                ]
            )
            err = [
                l
                for l in log.splitlines()
                if re.search(r"Training error|Error:|vision path|failed|could not|VLM path", l)
            ]
            res[f"{ds}/{arm}"] = {
                "rc": rc,
                **info,
                "lines": [l[:300] for l in dict.fromkeys(err)][-5:],
            }
            print(f"=== {ds}/{arm} {json.dumps(res[f'{ds}/{arm}'])}", flush = True)
            print("\n".join(log.splitlines()[-(45 if rc else 12) :]), flush = True)
    v = lambda k: res[k]["vision"]
    C = {}
    for ds in ("video", "video_messages"):
        h = res[f"{ds}/head"]
        b = res[f"{ds}/base"]
        C[f"{ds}_head_trains_vision"] = (
            h["rc"] == 0
            and h["vision"][0] > 0
            and h["vision"][0] == h["vision"][1]
            and h["language"][0] > 0
        )
        C[f"{ds}_base_shows_the_bug"] = (
            (b["rc"] != 0 and any("has no vision path" in l for l in b["lines"]))
            if mlx
            else b["rc"] == 0 and b["vision"][0] == 0
        )
    for ds in ("image", "text"):
        h, b = res[f"{ds}/head"], res[f"{ds}/base"]
        C[f"{ds}_unchanged"] = (
            h["rc"] == b["rc"] == 0
            and h["losses"] == b["losses"]
            and h["vision"] == b["vision"]
            and h["language"] == b["language"]
        )
    ok = all(C.values())
    Path(a.out).write_text(
        json.dumps(
            {
                "job": "mlx_cli_video",
                "passed": ok,
                "checks": {k: {"ok": x} for k, x in C.items()},
                "results": res,
            },
            indent = 1,
        )
    )
    print("JOB_RESULT " + json.dumps({"passed": ok, "checks": C}), flush = True)
    shutil.rmtree(tmp, ignore_errors = True)
    sys.exit(0 if ok else 1)


main()
