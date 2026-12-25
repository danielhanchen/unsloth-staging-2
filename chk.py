"""Checks of an Unsloth Docker image. Every check reports by itself; exit 1 when one failed."""
import json, os, subprocess, sys, time

MODE, IMAGE, LABEL = sys.argv[1:4]
EXTRA = sys.argv[4:]
ROCM = "rocm" in LABEL
BASE, STU = "/opt/unsloth-venv", "/opt/unsloth-studio/unsloth_studio"
OUT = os.path.abspath("out"); os.makedirs(OUT, exist_ok=True)
RES = []
PW = "CheckPass-20261225"


def sh(cmd, timeout=900, inp=None):
    try:
        p = subprocess.run(["bash", "-c", cmd], input=inp, text=True, errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        o = e.stdout or b""
        return 124, (o.decode(errors="replace") if isinstance(o, bytes) else o) + f"\nTIMEOUT {timeout}s"


def note(name, ok, secs, out, tail=25):
    word = "PASS" if ok else "FAIL"
    if ok is None:
        word = "INFO"
    lines = out.strip().splitlines()
    print(f"\n##### {word} {name} ({secs:.1f}s)", flush=True)
    print("\n".join(lines[-tail:])[-5000:], flush=True)
    RES.append({"name": name, "result": word, "secs": round(secs, 1), "last": (lines or [""])[-1][-200:]})
    open(f"{OUT}/{''.join(ch if ch.isalnum() or ch in '-._' else '_' for ch in name)}.txt", "w").write(out)
    json.dump({"label": LABEL, "image": IMAGE, "results": RES}, open(f"{OUT}/results.json", "w"), indent=1)


def check(name, cmd, timeout=900, inp=None, want=None, info=False, tail=25):
    t = time.time()
    rc, out = sh(cmd, timeout, inp)
    ok = rc == 0 and (want is None or want in out)
    note(name, None if info else ok, time.time() - t, out + f"\n[rc={rc}]", tail)
    return ok, out


def inpy(name, py, code, timeout=900, env="", c="chkc", **k):
    return check(name, f"docker exec -i {env} -w / {c} {py} -", timeout, code, **k)


def start(name, image, opts="", cmd=""):
    sh(f"docker rm -f {name}")
    base = f"docker run -d --name {name} -e UNSLOTH_STUDIO_PASSWORD={PW} -e JUPYTER_PASSWORD={PW} -e HF_HUB_ENABLE_HF_TRANSFER=1 {opts} "
    rc, out = sh(base + f"{image} {cmd}", 3000)
    time.sleep(15)
    if sh(f"docker inspect -f '{{{{.State.Running}}}}' {name}")[1].strip() == "true":
        return "default"
    first = sh(f"docker logs --tail 30 {name}")[1]
    print("first start ended:", out[-300:], first)
    sh(f"docker rm -f {name}")
    rc, out = sh(base + f"-e UNSLOTH_ALLOW_CPU=1 -e UNSLOTH_SKIP_GPU_CHECK=1 {image} {cmd}", 3000)
    time.sleep(15)
    if sh(f"docker inspect -f '{{{{.State.Running}}}}' {name}")[1].strip() != "true":
        note(f"container {name} starts", False, 0, out + sh(f"docker logs --tail 60 {name}")[1], 60)
        finish()
    return "UNSLOTH_ALLOW_CPU=1 UNSLOTH_SKIP_GPU_CHECK=1"


def health(name, c, secs=420):
    return check(name, f"for i in $(seq {secs // 3}); do docker exec {c} curl -skf --max-time 3 --noproxy '*' "
                 f"http://127.0.0.1:8000/api/health && exit 0; sleep 3; done; docker logs --tail 60 {c}; exit 1", secs + 60)


def bare(name, image=IMAGE):
    sh(f"docker rm -f {name}")
    return sh(f"docker run -d --name {name} --entrypoint sleep {image} infinity", 3000)


LIST = f"find %s -xdev \\( -type f -o -type l \\) ! -path '*/__pycache__/*' -printf '%%P %%s %%y\\n' | sort"


def snap(c, root):
    return set(sh(f"docker exec {c} bash -c \"{LIST % root}\"")[1].splitlines())


def base_same(name, c, before, info=False):
    now = snap(c, BASE)
    gone, new = sorted(before - now), sorted(now - before)
    txt = f"base venv files: {len(before)} before, {len(now)} after; gone or changed {len(gone)}, new or changed {len(new)}\n"
    txt += "\n".join(["- " + x for x in gone[:40]] + ["+ " + x for x in new[:40]])
    note(name, None if info else (len(before) > 1000 and not gone and not new), 0, txt, 60)


CODEC = r'''
import subprocess, sys, os
os.makedirs("/tmp/cod", exist_ok=True)
subprocess.run("ffmpeg -v error -y -f lavfi -i sine=440:duration=2 /tmp/cod/a.mp3 && ffmpeg -v error -y -f lavfi -i testsrc=duration=2:size=128x96:rate=10 -f lavfi -i sine=440:duration=2 -pix_fmt yuv420p /tmp/cod/v.mp4", shell=True, check=True)
from importlib.metadata import version
import torch, torchcodec
print("torch", torch.__version__, "torchcodec", version("torchcodec"), sys.prefix)
from torchcodec.decoders import AudioDecoder, VideoDecoder
for f in ("a.mp3", "v.mp4"):
    s = AudioDecoder("/tmp/cod/" + f).get_all_samples(); print(f, "audio", tuple(s.data.shape), s.sample_rate); assert s.data.shape[-1] > 30000
d = VideoDecoder("/tmp/cod/v.mp4"); print("video", len(d), tuple(d[0].shape)); assert len(d) == 20
print("CODEC OK")
'''
FREEZE = r'''
from importlib.metadata import distributions
print("\n".join(sorted({(d.metadata["Name"] or "?").lower().replace("_", "-") + "==" + d.version for d in distributions()})))
'''
HFT = r'''
import os, time, sys
from importlib.util import find_spec
print("hf_transfer present:", bool(find_spec("hf_transfer")), "hf_xet present:", bool(find_spec("hf_xet")))
from huggingface_hub import hf_hub_download
p = hf_hub_download("unsloth/gemma-3-270m-it-GGUF", "gemma-3-270m-it-UD-Q4_K_XL.gguf", cache_dir="/tmp/hft" + str(os.getpid()))
print(os.path.getsize(p)); assert os.path.getsize(p) > 1e8; print("DOWNLOAD OK")
'''
TOOLS = r'''
import sys, time, os
sys.path.insert(0, "/opt/unsloth-studio/src/studio/backend")
t = time.time()
from core.inference import tools
print("import %.2fs" % (time.time() - t), "bwrap:", __import__("shutil").which("bwrap"))
def run(label, name, args, want):
    t = time.time(); r = tools.execute_tool(name, args, session_id="chk"); d = time.time() - t
    print(f"TIMING {label} {d:.2f}s :: {str(r)[:700]!r}"); assert want in str(r), label
run("python first", "python", {"code": "print(6*7*1000)"}, "42000")
run("python second", "python", {"code": "print(6*7*1001)"}, "42042")
run("terminal", "terminal", {"command": "echo hello-$((40+2))"}, "hello-42")
run("web_search", "web_search", {"query": "Unsloth GitHub fine-tuning"}, "nsloth")
print("TOOLS OK")
'''
CHAT = r'''
import json, os, sys, time, urllib.request
B = "http://127.0.0.1:8000"
def call(path, body, tok=None, timeout=900):
    h = {"Content-Type": "application/json"}
    if tok: h["Authorization"] = "Bearer " + tok
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(B + path, json.dumps(body).encode(), h), timeout=timeout))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:1500]); raise
tok = call("/api/auth/login", {"username": "unsloth", "password": os.environ["PW"]})["access_token"]
print("login ok")
if len(sys.argv) > 1 and sys.argv[1] == "login": sys.exit(0)
t = time.time()
r = call("/api/inference/load", {"model_path": "unsloth/gemma-3-270m-it-GGUF", "gguf_variant": "UD-Q4_K_XL", "is_lora": False, "max_seq_length": 2048, "speculative_type": "off", "n_parallel": 1}, tok)
print("load %.1fs" % (time.time() - t), r.get("status"), r.get("is_gguf"))
t = time.time()
r = call("/v1/chat/completions", {"model": "default", "stream": False, "temperature": 0, "max_tokens": 40, "messages": [{"role": "user", "content": "What is the capital of France?"}]}, tok)
a = r["choices"][0]["message"]["content"]; print("answer %.1fs" % (time.time() - t), repr(a)); assert "Paris" in a
print("CHAT OK")
'''
NB = r'''
import json, subprocess, os
code = ["!which pip uv", "!pip install -q cowsay unsloth transformers", "import cowsay; print('COW', cowsay.__name__)",
        "!uv pip install -q pyfiglet", "import pyfiglet; print('FIG', pyfiglet.__version__)"]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": c, "outputs": [], "execution_count": None, "id": f"c{i}"} for i, c in enumerate(code)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "p", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("/tmp/chk.ipynb", "w"))
p = subprocess.run(["/opt/unsloth-venv/bin/jupyter", "nbconvert", "--to", "notebook", "--execute", "--stdout", "/tmp/chk.ipynb"], text=True, capture_output=True)
print(p.stderr[-1500:])
o = json.loads(p.stdout)
txt = "".join("".join(x.get("text", "")) for c in o["cells"] for x in c["outputs"]); print(txt)
assert "COW cowsay" in txt and "FIG" in txt; print("NOTEBOOK OK")
'''


SIDE = r'''
import glob, os, subprocess, sys
base = sys.prefix == "/opt/unsloth-venv"
if not base:  # Studio installs this one when a DeepSeek-OCR model is first used
    sys.path.insert(0, "/opt/unsloth-studio/src/studio/backend")
    from utils import transformers_version as tv
    print("4.57 tier:", tv._ensure_venv_t4_457_exists())
dirs = sorted(glob.glob("/opt/unsloth-venv/tf-sidecars/t_*") if base else glob.glob("/opt/unsloth-studio/.venv_t*"))
print("sidecars:", [os.path.basename(d) for d in dirs])
get = """
import os, tempfile
from importlib.util import find_spec
from huggingface_hub import hf_hub_download, __version__ as v
print('flag', os.environ.get('HF_HUB_ENABLE_HF_TRANSFER'), 'hub', v, 'hf_transfer', bool(find_spec('hf_transfer')), end=' ')
hf_hub_download('unsloth/gemma-3-270m-it', 'tokenizer_config.json', cache_dir=tempfile.mkdtemp())
"""
bad = []
for d in dirs:
    for how, first in (("hub alone", ""), ("after import unsloth", "import unsloth\n"), ("tokenizer", None)):
        code = first + get if first is not None else "import transformers\nprint(transformers.__version__, end=' ')\nfrom transformers import AutoTokenizer\nAutoTokenizer.from_pretrained('unsloth/gemma-3-270m-it')"
        env = dict(os.environ, PYTHONPATH=d, HF_HUB_ENABLE_HF_TRANSFER="1", UNSLOTH_ALLOW_CPU="1", HF_HOME="/tmp/side" + os.path.basename(d) + how.replace(" ", ""))
        p = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, cwd="/")
        last = (p.stderr.strip().splitlines() or [""])[-1][:170] if p.returncode else ""
        print("OK  " if not p.returncode else "FAIL", os.path.basename(d), "|", how, "|", (p.stdout.strip().splitlines() or [""])[-1][:150], last)
        if p.returncode: bad.append((os.path.basename(d), how))
print("BROKEN:", bad); assert not bad; print("SIDECARS OK")
'''


PREVIEW = r'''
import os, sys, tempfile
os.environ["HF_HOME"] = tempfile.mkdtemp(); os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
sys.path.insert(0, "/opt/unsloth-studio/src/studio/backend")
import queue
from core.training.token_preview_worker import run_token_preview_process
c, r = queue.Queue(), queue.Queue()
c.put({"id": 1, "op": "preview"}); c.put({"op": "shutdown"})
run_token_preview_process(cmd_queue=c, resp_queue=r, config={"model_name": "unsloth/DeepSeek-OCR"})
a = r.get(timeout=5); print(str(a)[:900])
import huggingface_hub; print("hub", huggingface_hub.__version__)
assert "Could not load the tokenizer" not in str(a); print("PREVIEW OK")
'''


def codec_both(tag, c):
    for n, v in (("base", BASE), ("studio", STU)):
        inpy(f"{tag} torchcodec {n}", f"{v}/bin/python", CODEC, want="CODEC OK", c=c)


def image():
    check("image size", f"docker image inspect -f '{{{{.Size}}}}' {IMAGE}; docker history --format '{{{{.Size}}}} {{{{.CreatedBy}}}}' {IMAGE} | cut -c1-120 | head -40", info=True, tail=45)
    print("started with", start("chkc", IMAGE))
    health("studio health", "chkc")
    check("services", "docker exec chkc supervisorctl status; docker exec chkc supervisorctl status studio && docker exec chkc supervisorctl status jupyter", tail=12)
    check("jupyter login page", "for i in $(seq 40); do docker exec chkc curl -sf -o /dev/null -w '%{http_code}' http://127.0.0.1:8888/login && exit 0; sleep 3; done; exit 1")
    for n, v in (("base", BASE), ("studio", STU)):
        py = f"{v}/bin/python"
        inpy(f"packages {n}", py, FREEZE, info=True, tail=2)
        check(f"dependency check {n}", f"docker exec chkc {BASE}/bin/uv pip check --python {py}", info=True, tail=40)
        inpy(f"import unsloth {n}", py, "import unsloth, unsloth_zoo, transformers, trl, peft\nprint(unsloth.__version__, unsloth_zoo.__version__, transformers.__version__, trl.__version__)\nfrom unsloth import FastLanguageModel\nprint('IMPORT OK')", want="IMPORT OK", env="-e UNSLOTH_ALLOW_CPU=1")
        for cmd in ("train", "export", "chat", "inference", "studio"):
            check(f"cli {cmd} {n}", f"docker exec -e UNSLOTH_ALLOW_CPU=1 chkc {v}/bin/unsloth {cmd} --help", want="Usage", tail=3)
        inpy(f"hf download with HF_TRANSFER=1 {n}", py, HFT, want="DOWNLOAD OK", env="-e HF_HUB_ENABLE_HF_TRANSFER=1")
        inpy(f"old variable in every sidecar {n}", py, SIDE, want="SIDECARS OK", timeout=1500, tail=40)
        inpy(f"torchcodec {n}", py, CODEC, want="CODEC OK", info=ROCM and n == "base")  # the ROCm base has none
    inpy("import vllm base", f"{BASE}/bin/python", "import vllm\nprint(vllm.__version__)\nfrom vllm import LLM, SamplingParams\nprint('VLLM OK')", want="VLLM OK", info=ROCM)
    inpy("import studio backend", f"{STU}/bin/python", "import studio.backend.main, studio\nprint(studio.__file__, 'BACKEND OK')", want="BACKEND OK")
    sm = "smoke_test_rocm" if ROCM else "smoke_test"
    inpy("smoke test imports", f"{BASE}/bin/python", f"import sys\nsys.path.insert(0,'/workspace')\nimport {sm} as s\ns.check_imports()\ns.check_unsloth_import()\nprint('SMOKE OK')", want="SMOKE OK", env="-e UNSLOTH_ALLOW_CPU=1")
    inpy("token preview DeepSeek-OCR with the old variable", f"{STU}/bin/python", PREVIEW, want="PREVIEW OK")
    inpy("tools", f"{STU}/bin/python", TOOLS, want="TOOLS OK")
    inpy("gguf chat on cpu", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}")
    inpy("notebook pip cell", f"{BASE}/bin/python", NB, want="NOTEBOOK OK", env="-e UNSLOTH_ALLOW_CPU=1")
    check("jit symlinks", f"docker exec chkc bash -c 'ls -l {STU}/lib/python3.12/site-packages/nvidia/*/ | grep -e \"->\"; ls -l {STU}/lib/python3.12/site-packages/nvidia/*/lib/libnvrtc* {BASE}/lib/python3.12/site-packages/nvidia/npp/lib'", info=True, tail=60)
    check("container log", "docker logs chkc 2>&1 | tail -150", info=True, tail=60)
    for old in EXTRA:
        volume(old)


def volume(old):
    sh("docker volume rm -f vol; docker volume create vol")
    tag = old.split(":")[-1]
    print("old image:", start("chko", old, "-v vol:/opt/unsloth-studio"))
    if not health(f"volume {tag} old image", "chko")[0]:
        return
    inpy(f"volume {tag} login old", f"{BASE}/bin/python", CHAT.replace("len(sys.argv) > 1 and sys.argv[1] == \"login\"", "True"), want="login ok", c="chko", env=f"-e PW={PW}")
    sh("docker stop -t 150 chko; docker rm chko")
    start("chkc", IMAGE, "-v vol:/opt/unsloth-studio")
    health(f"volume {tag} new image", "chkc")
    inpy(f"volume {tag} chat new", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}")
    check(f"volume {tag} listing", "docker exec chkc ls -la /opt/unsloth-studio; docker logs chkc 2>&1 | grep -i unsloth-studio | tail", info=True, tail=40)
    sh("docker stop -t 150 chkc; docker rm chkc")
    # a home as the images before the split left it: real code folders on the volume
    check(f"volume {tag} pre-split home", f"docker run --rm -v vol:/opt/unsloth-studio --entrypoint bash {IMAGE} -c '/usr/local/bin/unsloth-studio-home --restore && ls -la /opt/unsloth-studio && test ! -L /opt/unsloth-studio/src'", 2400, tail=30)
    bare("ref"); want = snap("ref", BASE); sh("docker rm -f ref")
    start("chkc", IMAGE, "-v vol:/opt/unsloth-studio")
    health(f"volume {tag} pre-split home new image", "chkc")
    inpy(f"volume {tag} pre-split chat", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}")
    base_same(f"volume {tag} pre-split keeps the base venv", "chkc", want)
    sh("docker rm -f chkc; docker volume rm vol")


UVU = f"docker exec {{c}} {BASE}/bin/uv pip uninstall --python {STU}/bin/python {{p}}"
LINKS = f"docker exec {{c}} bash -c 'ls -ld {STU}/lib/python3.12/site-packages/nvidia/*/lib; ls -l {BASE}/lib/python3.12/site-packages/nvidia/npp/lib/; {BASE}/bin/uv --version; {BASE}/bin/uv pip list --python {STU}/bin/python 2>/dev/null | grep -i -E \"nvidia|torch\"'"


def symlink():
    bare("s0")
    check("links at the start", LINKS.format(c="s0"), info=True, tail=60)
    codec_both("start", "s0")
    for label, cmd in {
        "uv uninstall npp": UVU.format(c="chks", p="nvidia-npp-cu12"),
        "pip uninstall npp": f"docker exec chks {STU}/bin/python -m pip uninstall -y nvidia-npp-cu12",
        "uv uninstall cudnn": UVU.format(c="chks", p="nvidia-cudnn-cu12"),
        "uv reinstall npp": f"docker exec chks {BASE}/bin/uv pip install --python {STU}/bin/python --no-deps --reinstall nvidia-npp-cu12",
        "pip reinstall npp": f"docker exec chks {STU}/bin/python -m pip install --no-deps --force-reinstall nvidia-npp-cu12",
    }.items():
        bare("chks")
        before = snap("chks", BASE)
        check(f"{label} command", cmd, info=True)
        base_same(f"{label} keeps the base venv", "chks", before)
        check(f"{label} links after", LINKS.format(c="chks"), info=True, tail=40)
        codec_both(f"{label} then", "chks")
        inpy(f"{label} then torch base", f"{BASE}/bin/python", "import torch; print(torch.__version__, 'TORCH OK')", want="TORCH OK", c="chks")
        sh("docker rm -f chks")


def update():
    """EXTRA: git ref. Each route in a fresh container of the published image, twice."""
    ref = EXTRA[0]
    clone = f"git init -q /tmp/u && cd /tmp/u && git remote add origin https://github.com/unslothai/unsloth && git fetch -q --depth 1 origin {ref} && git checkout -q FETCH_HEAD"
    routes = {
        "helper ref": f"docker exec chkc unsloth-studio-update --ref {ref} --zoo-ref main",
        "helper ref with deps": f"docker exec chkc unsloth-studio-update --ref {ref} --zoo-ref main --with-deps",
        "helper release": "docker exec chkc unsloth-studio-update",
        "cli release": "docker exec chkc supervisorctl stop studio; docker exec chkc unsloth studio update; rc=$?; docker exec chkc supervisorctl start studio; exit $rc",
        "cli local": f"docker exec chkc supervisorctl stop studio; docker exec chkc bash -c '[ -d /tmp/u ] || {{ {clone}; }}' && docker exec -e STUDIO_LOCAL_REPO=/tmp/u chkc {STU}/bin/unsloth studio update --local; rc=$?; docker exec chkc supervisorctl start studio; exit $rc",
    }
    if EXTRA[1:]:
        routes = {k: v for k, v in routes.items() if k.replace(" ", "-") in EXTRA[1:]}
        assert routes
    for label, cmd in routes.items():
        start("chkc", IMAGE)
        health(f"{label} before", "chkc")
        before = snap("chkc", BASE)
        inpy(f"{label} packages before", f"{STU}/bin/python", FREEZE, info=True, tail=1)
        for n in (1, 2):
            check(f"{label} run {n}", cmd, 3000, tail=45)
            base_same(f"{label} run {n} keeps the base venv", "chkc", before)
            check(f"{label} run {n} nvidia-npp left Studio only", f"docker exec chkc bash -c '{BASE}/bin/uv pip list --python {STU}/bin/python 2>/dev/null | grep -i -E \"npp|torchcodec\"; ls {STU}/lib/python3.12/site-packages/nvidia/; ls -l {BASE}/lib/python3.12/site-packages/nvidia/npp/lib/libnppicc.so.12 && ! {BASE}/bin/uv pip list --python {STU}/bin/python 2>/dev/null | grep -q npp'")
            inpy(f"{label} packages after {n}", f"{STU}/bin/python", FREEZE, info=True, tail=1)
        check(f"{label} links after", LINKS.format(c="chkc"), info=True, tail=50)
        health(f"{label} after", "chkc")
        codec_both(label, "chkc")
        inpy(f"{label} chat", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}")
        inpy(f"{label} HF_TRANSFER=1", f"{STU}/bin/python", HFT, want="DOWNLOAD OK", env="-e HF_HUB_ENABLE_HF_TRANSFER=1")
        check(f"{label} dependency check", f"docker exec chkc {BASE}/bin/uv pip check --python {STU}/bin/python", info=True, tail=40)
        check(f"{label} container log", "docker logs chkc 2>&1 | tail -80", info=True, tail=30)
        sh("docker rm -f chkc")


GUARD = """
import sys, time
sys.path.insert(0, "/tmp/u/studio")
from pathlib import Path
import install_manifest as m
R = Path("/tmp/u/studio/backend/requirements"); now = time.time() * 1000
print("torchcodec", m.installed_dependency_index()["torchcodec"][0], "guard says unsafe:", m._unsafe_to_remove("nvidia-npp-cu12"), "cublas:", m._unsafe_to_remove("nvidia-cublas-cu12"))
on = m.dropped_packages(now, R)[0]
m._unsafe_to_remove = lambda name: False
off = m.dropped_packages(now, R)[0]
print("would remove with the guard:", on); print("would remove without it:", off)
assert not any("npp" in x for x in on) and "nvidia-npp-cu12" in off; print("GUARD OK")
"""


def guard():
    ref = EXTRA[0]
    start("chkc", IMAGE)
    health("before", "chkc")
    before = snap("chkc", BASE)
    sh(f"docker exec chkc bash -c 'git init -q /tmp/u && cd /tmp/u && git fetch -q --depth 1 https://github.com/unslothai/unsloth {ref} && git checkout -q FETCH_HEAD'")
    check("update to main", f"docker exec chkc supervisorctl stop studio; docker exec -e STUDIO_LOCAL_REPO=/tmp/u chkc {STU}/bin/unsloth studio update --local", 3000, info=True, tail=60)
    inpy("the guard keeps the linked nvidia-npp", f"{STU}/bin/python", GUARD, want="GUARD OK", c="chkc")
    base_same("the notebooks venv", "chkc", before)
    codec_both("after", "chkc")


def finish():
    bad = [r["name"] for r in RES if r["result"] == "FAIL"]
    with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a") as f:
        f.write(f"### {LABEL}\n\n| check | result | s |\n|---|---|---|\n" + "".join(f"| {r['name']} | {r['result']} | {r['secs']} |\n" for r in RES))
    print("\n===== SUMMARY", LABEL)
    for r in RES:
        print(f"{r['result']:4} {r['secs']:7} {r['name']}")
    print("FAILED:", bad)
    sys.exit(1 if bad else 0)


def routes():
    """Routes that may replace PyTorch in Studio's environment, each in a fresh container of the published image."""
    ref = EXTRA[0]
    clone = f"[ -d /root/u ] || {{ git init -q /root/u && cd /root/u && git fetch -q --depth 1 https://github.com/unslothai/unsloth {ref} && git checkout -q FETCH_HEAD; }}"
    stu = f"{STU}/bin/unsloth studio update --local"
    for label, env, cmd in (
        ("main with cu130 pinned", "-e UNSLOTH_TORCH_INDEX_FAMILY=cu130 -e STUDIO_LOCAL_REPO=/root/u", stu),
        ("installer again", "", "bash /root/u/install.sh"),
        ("installer again with cu130 pinned", "-e UNSLOTH_TORCH_INDEX_FAMILY=cu130", "bash /root/u/install.sh"),
        ("release with cu130 pinned", "-e UNSLOTH_TORCH_INDEX_FAMILY=cu130", "unsloth studio update"),
    ):
        start("chkc", IMAGE)
        health(f"{label} before", "chkc")
        before = snap("chkc", BASE)
        check(f"{label} clone", f"docker exec chkc bash -c '{clone}'")
        sh("docker exec chkc supervisorctl stop studio")
        check(label, f"docker exec {env} chkc {cmd} < /dev/null", 3000, info=True, tail=60)
        base_same(f"{label} keeps the notebooks venv", "chkc", before)
        check(f"{label} links after", LINKS.format(c="chkc"), info=True, tail=60)
        codec_both(label, "chkc")
        for tag, v in (("notebooks", BASE), ("studio", STU)):
            inpy(f"{label} torch {tag}", f"{v}/bin/python", "import torch\nprint(torch.__version__, torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'no cudnn without a card')\nprint(torch.nn.Conv2d(3,8,3)(torch.rand(1,3,8,8)).shape, 'TORCH OK')", want="TORCH OK", c="chkc")
        sh("docker exec chkc supervisorctl start studio")
        health(f"{label} after", "chkc")
        # a restart runs the linker again, which moves real folders on the home aside
        sh("docker restart -t 150 chkc", 400)
        health(f"{label} after a restart", "chkc")
        check(f"{label} home", "docker exec chkc ls -la /opt/unsloth-studio; docker logs chkc 2>&1 | tail -30", info=True, tail=60)
        sh("docker rm -f chkc")


def hft():
    """#26403: token preview of DeepSeek-OCR with the old variable: as published, after an update to the base, then to the head."""
    start("chkc", IMAGE)
    health("published", "chkc")
    inpy("published: preview", f"{STU}/bin/python", PREVIEW, want="PREVIEW OK", c="chkc")
    sh("docker exec chkc supervisorctl stop studio")
    for name, ref in (("base", EXTRA[0]), ("head", EXTRA[1])):
        check(f"{name}: clone", f"docker exec chkc bash -c 'git init -q /root/{name} && cd /root/{name} && git fetch -q --depth 1 https://github.com/unslothai/unsloth {ref} && git checkout -q FETCH_HEAD'")
        check(f"{name}: update", f"docker exec -e STUDIO_LOCAL_REPO=/root/{name} chkc {STU}/bin/unsloth studio update --local", 3000, info=True, tail=30)
        check(f"{name}: installed from", f"docker exec chkc bash -c '{BASE}/bin/uv pip list --python {STU}/bin/python 2>/dev/null | grep -i -E \"^unsloth |hf.transfer\"'", want=f"/root/{name}", tail=5)
        code = PREVIEW.replace("/opt/unsloth-studio/src/studio/backend", f"/root/{name}/studio/backend")
        assert code != PREVIEW
        rc, out = sh(f"docker exec -i -w / chkc {STU}/bin/python -", 900, code)
        broken = "package is not available" in out
        note(f"{name}: preview " + ("fails as reported" if name == "base" else "loads"), broken if name == "base" else ("PREVIEW OK" in out and not broken), 0, out)
    sh("docker exec chkc supervisorctl start studio")
    health("head: Studio starts", "chkc")
    inpy("head: chat", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}", c="chkc")


def cli():
    """`unsloth studio update` in the image: as published, then with the branch in the notebooks' environment, as the next image has it."""
    sha, main = EXTRA
    start("chkc", IMAGE)
    health("published", "chkc")
    before = snap("chkc", BASE)
    check("published: unsloth studio update", "docker exec chkc unsloth studio update", 3000, info=True, tail=8)
    base_same("published: update leaves the notebooks venv alone", "chkc", before, info=True)
    start("chkc", IMAGE)
    health("branch: start", "chkc")
    check("branch: install into the notebooks venv", f"docker exec chkc {BASE}/bin/uv pip install -q --python {BASE}/bin/python --no-deps --reinstall-package unsloth 'unsloth @ git+https://github.com/unslothai/unsloth@{sha}' && docker exec chkc grep -c _DOCKER_UPDATER {BASE}/lib/python3.12/site-packages/unsloth_cli/commands/studio.py", 1800)
    before = snap("chkc", BASE)
    if ROCM:
        check("branch: update names the image to pull", "docker exec chkc unsloth studio update; rc=$?; [ $rc = 1 ]", want="docker pull unsloth/unsloth-rocm")
        base_same("branch: update leaves the notebooks venv alone", "chkc", before)
        return
    check("branch: unsloth studio update", "docker exec chkc unsloth studio update", 3000, want="Docker image: updating with unsloth-studio-update", tail=30)
    check("branch: with a pinned CUDA version", "docker exec -e UNSLOTH_TORCH_INDEX_FAMILY=cu130 chkc unsloth studio update", 3000, want="own CUDA version", tail=30)
    check("branch: as another user", "docker exec -u 1000 -e HOME=/tmp chkc unsloth studio update; rc=$?; [ $rc = 1 ]", want="docker exec -u root", tail=12)
    base_same("branch: updates leave the notebooks venv alone", "chkc", before)
    health("branch: Studio after the update", "chkc")
    check("updater to main", f"docker exec chkc unsloth-studio-update --ref {main} --zoo-ref main", 3000, tail=40)
    health("updater to main: Studio", "chkc")
    check("updater to main: unmet requirements", f"docker exec -i -w / chkc {STU}/bin/python -", inp="import sys\nsys.path.insert(0,'/opt/unsloth-studio/src/studio')\nimport install_manifest as m\nprint('missing:', m.missing_requirements())", tail=5, info=True)
    inpy("updater to main: chat", f"{BASE}/bin/python", CHAT, want="CHAT OK", env=f"-e PW={PW}", c="chkc")
    inpy("updater to main: tools", f"{STU}/bin/python", TOOLS, want="TOOLS OK", c="chkc")
    codec_both("updater to main", "chkc")
    base_same("updater to main leaves the notebooks venv alone", "chkc", before)
    sh("docker exec chkc supervisorctl stop studio")
    check("local: clone", f"docker exec chkc bash -c 'git init -q /root/cli && cd /root/cli && git fetch -q --depth 1 https://github.com/unslothai/unsloth {sha} && git checkout -q FETCH_HEAD'")
    local = f"docker exec -e STUDIO_LOCAL_REPO=/root/cli chkc {STU}/bin/unsloth studio update --local"
    check("local: first update, still the old command", local, 3000, info=True, tail=20)
    check("local: second update, with the new check", local, 3000, tail=25)
    base_same("local: updates leave the notebooks venv alone", "chkc", before)
    sh("docker exec chkc supervisorctl start studio")
    health("local: Studio", "chkc")


{"image": image, "symlink": symlink, "update": update, "routes": routes, "hft": hft, "cli": cli, "guard": guard}[MODE]()
finish()
