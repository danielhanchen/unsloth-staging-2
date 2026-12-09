"""C9 CPU coverage (Dec 8): Studio Auto (CPU-only torch -> native sd.cpp, the picker's CPU GGUF) vs upstream
stable-diffusion.cpp (latest release, same GGUF + Studio's model/speed flags + Studio's sampling params) vs ComfyUI
(latest tag, --cpu, official template files = bf16 weights, ComfyUI's own CPU compute dtype). One VM, all arms.

Per row: each arm's first image (process start -> first image) once, then `reps` timed renders in ABBA order, a new
prompt + seed per rep (same across arms). Then a BF16 reference render (upstream sd.cpp, BF16 GGUF DiT + BF16 TE) at
rep 1's prompt + seed, and LPIPS of every arm's rep-1 image against it.
Outputs under art/: results.jsonl, logs, pngs (rep 1 + ref), pairs.json, sys.txt, setup.json.
"""
import asyncio, glob, json, os, re, shlex, shutil, signal, subprocess, sys, threading, time, urllib.request, uuid
from pathlib import Path

from common import ART, LOGICAL, PHYS, T_START, WORK, cpu_ticks, log, md5, sh, siblings

MOD = WORK / "models"; MOD.mkdir(exist_ok=True)
OUT = WORK / "out"; OUT.mkdir(exist_ok=True)
PLAN = json.loads((WORK / "plan.json").read_text())
BUDGET_S = PLAN.get("budget_min", 150) * 60
UP_TAG = PLAN["up_tag"]            # e.g. master-1206-baf0da0
UP_SHA = PLAN["up_sha"]
COMFY_TAG = PLAN["comfy_tag"]
STUDIO_SHA = PLAN["studio_sha"]
NICE = ["nice", "-n", "10"]

PROMPTS = [
    "a photo of a red fox sitting in fresh snow, golden hour, detailed fur",
    "a cozy reading nook with a cat sleeping on a pile of books, warm afternoon sunlight",
    "a neon-lit street market at night in the rain, reflections on wet pavement",
    "a steampunk pocket watch with exposed brass gears on a velvet cloth, macro photo",
    "an alpine lake at dawn with mist over the water and pine trees, landscape photo",
    "a lighthouse on a rocky cliff during a storm, dramatic waves, oil painting",
]
SEED0 = 20261208

# comfy files: (repo, path, comfy subdir, basename)
ROWS = {
    "flux3_klein": dict(
        studio=("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q6_K.gguf"), steps=16, cfg=1.0,
        comfy_family="flux.3-klein", comfy_shift=2.772589,
        comfy={"dit": ("unsloth/flux-3-image-klein", "model.safetensors", "diffusion_models", "flux3-image-klein-bf16.safetensors"),
               "te": ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders", "qwen3vl_4b_bf16.safetensors"),
               "vae": ("unsloth/flux-3-image-klein", "ae.safetensors", "vae", "flux2-vae.safetensors")},
        ref_dit=("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-BF16.gguf"),
        ref_te=("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-BF16.gguf")),
    "zimage_turbo": dict(
        studio=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q6_K.gguf"), steps=8, cfg=1.0, studio_guidance=0.0,
        comfy_family="z-image-turbo", comfy_shift=None,
        comfy={"dit": ("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "diffusion_models", "z_image_turbo_bf16.safetensors"),
               "te": ("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders", "qwen_3_4b.safetensors"),
               "vae": ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae", "ae.safetensors")},
        ref_dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-BF16.gguf"),
        ref_te=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")),
    "flux2_klein4b": dict(
        studio=("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf"), steps=4, cfg=1.0,
        comfy_family="flux.2-klein", comfy_shift=None,
        comfy={"dit": ("Comfy-Org/flux2-klein", "split_files/diffusion_models/flux-2-klein-4b.safetensors", "diffusion_models", "flux-2-klein-4b.safetensors"),
               "te": ("Comfy-Org/flux2-klein", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders", "qwen_3_4b.safetensors"),
               "vae": ("Comfy-Org/flux2-klein", "split_files/vae/flux2-vae.safetensors", "vae", "flux2-vae.safetensors")},
        ref_dit=("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-BF16.gguf"),
        ref_te=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")),
}
BIN = {}
HB = {"what": "setup"}
UP_HELP = {"text": ""}


def heartbeat():
    while True:
        time.sleep(60)
        try:
            la = os.getloadavg()
            mem = Path("/proc/meminfo").read_text().split("\n")[2]
        except Exception:  # noqa: BLE001
            la, mem = None, ""
        log("HEARTBEAT", HB["what"], la, mem.strip())


_T0 = {}


def mark():
    _T0["t"] = cpu_ticks()


def record(res):
    if "t" in _T0 and "arm" in res:
        s1, t1 = cpu_ticks()
        s0, t0 = _T0.pop("t")
        res["steal_pct"] = round(100.0 * (s1 - s0) / max(1, t1 - t0), 2)
        res["loadavg1"] = os.getloadavg()[0]
    print("RESULT " + json.dumps(res), flush=True)
    with open(ART / "results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")


class Sampler:
    """Peak RSS (anon+file) and peak thread count of a pid tree, every 0.2 s."""

    def __init__(self, pid):
        self.pid, self.peak, self.stop = pid, {"rss": 0, "anon": 0, "threads": 0}, False
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def tree(self):
        out, todo = [], [self.pid]
        while todo:
            p = todo.pop()
            out.append(p)
            try:
                for t in Path(f"/proc/{p}/task").iterdir():
                    todo += [int(c) for c in (t / "children").read_text().split()]
            except OSError:
                pass
        return out

    def run(self):
        while not self.stop:
            tot = {"rss": 0, "anon": 0, "threads": 0}
            for p in self.tree():
                try:
                    for ln in Path(f"/proc/{p}/status").read_text().splitlines():
                        k = {"VmRSS": "rss", "RssAnon": "anon", "Threads": "threads"}.get(ln.split(":")[0])
                        if k:
                            tot[k] += int(ln.split()[1])
                except OSError:
                    pass
            for k in tot:
                self.peak[k] = max(self.peak[k], tot[k])
            time.sleep(0.2)

    def reset(self):
        self.peak = {"rss": 0, "anon": 0, "threads": 0}

    def snap(self):
        return {"peak_rss_gb": round(self.peak["rss"] / 2**20, 3), "peak_anon_gb": round(self.peak["anon"] / 2**20, 3),
                "peak_threads": self.peak["threads"]}

    def done(self):
        self.stop = True
        self.th.join(2)
        return self.snap()


# ------------------------------------------------------------------------------------------------ setup
UV = shutil.which("uv") or str(Path(sys.executable).parent / "uv")


def venv(name, torch_spec):
    d = WORK / f"venv_{name}"
    lg = str(ART / f"venv_{name}.log")
    sh(f"{UV} venv -q --python 3.12 {d} || {UV} venv -q --python {sys.executable} {d}", logf=lg)
    sh(f"{UV} pip install -q --python {d}/bin/python {torch_spec} --index-url https://download.pytorch.org/whl/cpu", logf=lg)
    v = sh(f"{d}/bin/python -c 'import torch, torchvision;print(torch.__version__, torchvision.__version__)'").split()
    (WORK / f"constraint_{name}.txt").write_text(f"torch=={v[0]}\ntorchvision=={v[1]}\n")
    return str(d / "bin/python")


def pipi(py, name, args, logf):
    sh(f"{UV} pip install -q --python {py} -c {WORK / f'constraint_{name}.txt'} {args} --index-url https://pypi.org/simple "
       f"--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match", logf=logf)


def setup_up():
    """Upstream: the release's Linux zip if it runs here, else a source build of the same tag (CMake defaults)."""
    lg = str(ART / "build_up.log")
    d = WORK / "up_zip"
    z = f"sd-master-{UP_SHA}-bin-Linux-Ubuntu-26.04-x86_64.zip"
    ok = False
    try:
        sh(f"curl -sSfL -o {WORK}/up.zip https://github.com/leejet/stable-diffusion.cpp/releases/download/{UP_TAG}/{z} && "
           f"mkdir -p {d} && cd {d} && python3 -m zipfile -e {WORK}/up.zip .", logf=lg)
        exe = next(d.rglob("sd-cli"))
        for f in exe.parent.iterdir():
            f.chmod(0o755)
        r = subprocess.run([str(exe), "--help"], capture_output=True, text=True,
                           env=dict(os.environ, LD_LIBRARY_PATH=str(exe.parent)))
        ok = r.returncode == 0 and "--diffusion-model" in r.stdout + r.stderr
        with open(lg, "a") as fh:
            fh.write(f"release zip --help rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}\n")
        if ok:
            BIN["up"] = str(exe)
            BIN["up_kind"] = f"release zip {z}"
    except Exception as e:  # noqa: BLE001
        with open(lg, "a") as fh:
            fh.write(f"release zip failed: {e}\n")
    if not ok:
        src = WORK / "src_up"
        sh(f"git clone -q --depth 1 --branch {UP_TAG} https://github.com/leejet/stable-diffusion.cpp {src} && "
           f"git -C {src} submodule update --init --depth 1 --recursive", logf=lg)
        sh(f"{sys.executable} -m pip install -q ninja cmake", logf=lg, check=False)
        bd = WORK / "build_up"
        sh(f"cmake -S {src} -B {bd} -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON "
           f"-DSD_SERVER_BUILD_FRONTEND=OFF", logf=lg)
        t = time.time()
        sh(f"cmake --build {bd} -j {os.cpu_count()} --target sd-cli", logf=lg)
        log(f"built upstream in {time.time() - t:.0f}s")
        BIN["up"] = str(next(p for p in bd.rglob("sd-cli") if p.is_file()))
        BIN["up_kind"] = f"source build {UP_TAG} (GGML_NATIVE default ON); release zip did not run here"
    r = subprocess.run([BIN["up"], "--help"], capture_output=True, text=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=str(Path(BIN["up"]).parent)))
    UP_HELP["text"] = r.stdout + r.stderr


def setup_comfy():
    lg = str(ART / "setup_comfy.log")
    c = WORK / "ComfyUI"
    sh(f"git clone -q --depth 1 --branch {COMFY_TAG} https://github.com/comfyanonymous/ComfyUI {c}", logf=lg)
    py = venv("comfy", "torch torchvision torchaudio")
    req = [ln for ln in (c / "requirements.txt").read_text().splitlines()
           if ln.strip() and not ln.startswith("#") and not re.match(r"^(torch|torchvision|torchaudio)\b", ln)]
    (WORK / "comfy_req.txt").write_text("\n".join(req) + "\n")
    pipi(py, "comfy", f"-r {WORK / 'comfy_req.txt'} aiohttp", lg)
    sh(f"git -C {c} rev-parse HEAD > {ART / 'comfy_rev.txt'}; "
       f"{py} -c 'import torch;print(torch.__version__, torch.get_num_threads())' >> {ART / 'comfy_rev.txt'}", check=False)
    BIN["comfy_py"] = py
    BIN["comfy_dir"] = str(c)


def setup_studio():
    lg = str(ART / "setup_studio.log")
    s = WORK / "unsloth_studio"
    sh(f"git init -q {s} && git -C {s} remote add origin https://github.com/unslothai/unsloth && "
       f"git -C {s} fetch -q --depth 1 origin {STUDIO_SHA} && git -C {s} checkout -q FETCH_HEAD", logf=lg)
    BIN["studio_backend"] = str(s / "studio/backend")
    sh(f"git -C {s} rev-parse HEAD > {ART / 'studio_rev.txt'}", check=False)
    py = venv("studio", "'torch<2.12' torchvision")
    req = s / "studio/backend/requirements"
    for rn, flags in (("no-torch-runtime.txt", ""), ("extras-no-deps.txt", "--no-deps"), ("studio.txt", ""),
                      ("diffusers-pin.txt", ""), ("diffusers-main.txt", "")):
        if (req / rn).exists() and (req / rn).read_text().strip():
            try:
                pipi(py, "studio", f"{flags} -r {req / rn}", lg)
            except Exception as e:  # noqa: BLE001
                log("studio req failed (continuing)", rn, str(e)[-600:])
    sh(f"{UV} pip install -q --python {py} psutil lpips gguf", logf=lg, check=False)
    sh(f"{py} -c 'import torch, diffusers, transformers;print(torch.__version__, diffusers.__version__, "
       f"transformers.__version__, torch.get_num_threads())' >> {ART / 'studio_rev.txt'}", check=False)
    BIN["studio_py"] = py


def hf(repo, path):
    from huggingface_hub import hf_hub_download
    for attempt in range(4):
        try:
            return hf_hub_download(repo, path, local_dir=str(MOD / repo.replace("/", "__")), token=False)
        except Exception as e:  # noqa: BLE001
            log("download retry", repo, path, e)
            time.sleep(15)
    raise RuntimeError(f"download failed {repo}/{path}")


def fetch_row(row):
    if True:
        R = ROWS[row["row"]]
        for role, (repo, path, sub, base) in R["comfy"].items():
            if "comfy" in row["arms"]:
                R.setdefault("comfy_paths", {})[role] = hf(repo, path)
        if row.get("ref", True):
            R["ref_paths"] = {"dit": hf(*R["ref_dit"]), "te": hf(*R["ref_te"])}
        log("fetched", row["row"])


# ------------------------------------------------------------------------------------------------ Studio
HIDE = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
        "GGML_VK_VISIBLE_DEVICES": ""}


def studio_env():
    return dict(os.environ, UNSLOTH_STUDIO_HOME=str(WORK / "studio_home"), HF_HUB_DISABLE_TELEMETRY="1",
                PYTHONUNBUFFERED="1", **HIDE)


class Studio:
    def __init__(self, row, arm="studio", env=None):
        self.arm, self.xenv = arm, dict(env or {})
        R = ROWS[row]
        repo, gguf = R["studio"]
        cmd = NICE + [BIN["studio_py"], "-u", str(WORK / "studio_worker.py"), "--backend", BIN["studio_backend"],
                      "--repo", repo, "--gguf", gguf]
        pre = WORK / f"studio_prefetched_{row}"
        if not pre.exists():
            HB["what"] = f"studio prefetch {row}"
            t = time.time()
            r = subprocess.run(cmd + ["--prefetch"], env=studio_env(), capture_output=True, text=True)
            (ART / f"studio_prefetch_{row}.log").write_text((r.stdout + r.stderr)[-20000:])
            log("studio prefetch", row, r.returncode, round(time.time() - t), "s")
            if r.returncode:
                raise RuntimeError("studio prefetch failed:\n" + (r.stdout + r.stderr)[-3000:])
            pre.touch()
        HB["what"] = f"studio load {row}"
        self.logp = ART / f"studio_worker_{row}{'' if arm == 'studio' else '_' + arm}.log"
        self.err = open(self.logp, "w")
        self.t_start = time.time()
        self.proc = subprocess.Popen(cmd, env=dict(studio_env(), **self.xenv), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err, text=True, bufsize=1, start_new_session=True)
        self.samp = Sampler(self.proc.pid)
        self.ready = self._read("READY")
        self.ready["wall_to_ready_s"] = time.time() - self.t_start
        self.load_peak = self.samp.snap()
        (ART / f"studio_ready_{row}.json").write_text(json.dumps(self.ready, indent=1, default=str))

    def _read(self, tagname):
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("studio worker died:\n" + self.logp.read_text()[-4000:])
            for t in (tagname, "FAILED"):
                if ln.startswith(t + " "):
                    if t == "FAILED":
                        raise RuntimeError("studio load failed: " + ln[:3000])
                    return json.loads(ln[len(t) + 1:])

    def render(self, row, rep, prompt, seed, kind):
        R = ROWS[row]
        HB["what"] = f"studio {row} r{rep}"
        out = OUT / f"{row}_{self.arm}_r{rep}.png"
        n0 = self.logp.stat().st_size
        mark()
        req = {"prompt": prompt, "seed": seed, "steps": R["steps"], "guidance": R.get("studio_guidance", R["cfg"]), "width": PLAN["size"],
               "height": PLAN["size"], "out": str(out)}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        r = self._read("RESULT")
        with open(self.logp, errors="replace") as fh:
            fh.seek(n0)
            txt = fh.read()
        res = {"row": row, "arm": self.arm, "rep": rep, "kind": kind, "seed": seed, "steps": R["steps"],
               "s_img": r.get("wall"), "error": r.get("error"), "sd_threads_peak": r.get("sd_threads_peak")}
        for k, pat in PAT.items():
            m = re.findall(pat, txt)
            if m:
                res[k] = float(m[-1])
        m = re.findall(r"^PAYLOAD (.*)$", txt, re.M)
        if m:
            res["payload"] = m[-1][:2500]
        if kind == "first":
            res["load"] = self.ready.get("load_s")
            res["first_image_wall_s"] = (r.get("wall") or 0) + self.ready["wall_to_ready_s"]
        if out.exists():
            res["md5"] = md5(out)
            res["out"] = out.name
        record(res)
        return res

    def close(self):
        peak = self.samp.done()
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(180)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        return peak


# ------------------------------------------------------------------------------------------------ upstream sd.cpp
PAT = {
    "load": r"loading tensors completed, taking ([\d.]+)s",
    "te": r"get_learned_condition completed, taking ([\d.]+)s",
    "denoise": r"sampling completed, taking ([\d.]+)s",
    "vae": r"decode_first_stage completed, taking ([\d.]+)s",
    "generate": r"generate_image completed in ([\d.]+)s",
}
SKIP_FLAGS = {"-t", "--threads", "--listen-ip", "--listen-port", "--port", "--host", "-l", "--serve-html-path",
              "--lora-model-dir", "-o", "--output", "-p", "--prompt", "-v", "--verbose", "--color"}


def studio_model_flags(argv):
    """Studio's sd-server argv -> the flags upstream sd-cli also knows (model files, speed / attention, rng, vae)."""
    out, i, dropped = [], 1, []
    help_txt = UP_HELP["text"]
    while i < len(argv):
        f = argv[i]
        val = None
        if i + 1 < len(argv) and not re.match(r"^--?[a-zA-Z]", argv[i + 1]):
            val = argv[i + 1]
        if f.startswith("-") and f not in SKIP_FLAGS and re.search(r"(^|[\s,])" + re.escape(f) + r"([\s,=]|$)", help_txt):
            out += [f] + ([val] if val is not None else [])
        elif f.startswith("-"):
            dropped += [f] + ([val] if val is not None else [])
        i += 2 if val is not None else 1
    return out, dropped


def payload_flags(payload):
    sp = payload.get("sample_params") or {}
    a = []
    if sp.get("sample_method"):
        a += ["--sampling-method", str(sp["sample_method"])]
    if sp.get("scheduler"):
        a += ["--scheduler", str(sp["scheduler"])]
    if sp.get("flow_shift") is not None:
        a += ["--flow-shift", repr(float(sp["flow_shift"]))]
    g = sp.get("guidance") or {}
    if g.get("txt_cfg") is not None:
        a += ["--cfg-scale", repr(float(g["txt_cfg"]))]
    if g.get("distilled_guidance") is not None:
        a += ["--guidance", repr(float(g["distilled_guidance"]))]
    for k in ("rng", "rng_type"):
        if payload.get(k):
            a += ["--rng", str(payload[k])]
    return a


def run_up(row, rep, prompt, seed, kind, arm="up", swap=None):
    R = ROWS[row]
    base = R["up_flags"]
    if swap:  # reference: BF16 DiT + BF16 TE
        base = list(base)
        for flag, path in swap.items():
            if flag in base:
                base[base.index(flag) + 1] = path
    out = OUT / f"{row}_{arm}_r{rep}.png"
    cmd = NICE + [BIN["up"]] + base + R["up_sample"] + [
        "--prompt", prompt, "--width", str(PLAN["size"]), "--height", str(PLAN["size"]), "--steps", str(R["steps"]),
        "--seed", str(seed), "--output", str(out)]
    HB["what"] = f"{arm} {row} r{rep}"
    mark()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, LD_LIBRARY_PATH=str(Path(BIN["up"]).parent), **HIDE))
    samp = Sampler(p.pid)
    text = p.stdout.read()
    rc = p.wait()
    wall = time.time() - t0
    res = {"row": row, "arm": arm, "rep": rep, "kind": kind, "rc": rc, "wall_s": wall, "seed": seed,
           "steps": R["steps"], **samp.done()}
    for k, pat in PAT.items():
        m = re.findall(pat, text)
        if m:
            res[k] = sum(float(x) for x in m) if k == "load" else float(m[-1])
    res["s_img"] = res.get("generate")
    m = re.search(r"loaded CPU backend from (\S+)", text)
    res["variant"] = os.path.basename(m.group(1)) if m else None
    m = re.search(r"System Info:.*", text)
    res["sysinfo"] = m.group(0)[:400] if m else None
    if kind == "first":
        res["first_image_wall_s"] = wall
    if out.exists():
        res["md5"] = md5(out)
        res["out"] = out.name
    keep = [ln for ln in text.splitlines() if "%|" not in ln and not ln.startswith("  |")]
    (ART / f"log_{row}_{arm}_r{rep}.txt").write_text(" ".join(map(shlex.quote, cmd)) + "\n" + "\n".join(keep[-300:]))
    if rc != 0:
        res["error"] = "\n".join(keep[-25:])
    record(res)
    return res


# ------------------------------------------------------------------------------------------------ ComfyUI
sys.path.insert(0, str(WORK))


def comfy_graph(row, prompt, seed, prefix):
    import comfy_graphs as CG
    R = ROWS[row]
    p = CG.GraphParams(prompt=prompt, seed=seed, steps=R["steps"], width=PLAN["size"], height=PLAN["size"],
                       cfg=R["cfg"], shift=R["comfy_shift"], prefix=prefix,
                       files={k: v[3] for k, v in R["comfy"].items()})
    return CG.build(R["comfy_family"], p)


class Comfy:
    def __init__(self, row, extra=()):
        R = ROWS[row]
        c = Path(BIN["comfy_dir"])
        for role, (repo, path, sub, base) in R["comfy"].items():
            link = c / "models" / sub / base
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(R["comfy_paths"][role])
        self.port = 8188
        self.odir = WORK / "comfy_out"
        self.logp = ART / f"comfy_server_{row}.log"
        self.t_start = time.time()
        self.proc = subprocess.Popen(NICE + [BIN["comfy_py"], "-u", "main.py", "--cpu", "--listen", "127.0.0.1", "--port",
                                             str(self.port), "--output-directory", str(self.odir), "--disable-auto-launch", *extra],
                                     cwd=c, stdout=open(self.logp, "w"), stderr=subprocess.STDOUT, start_new_session=True,
                                     env=dict(os.environ, **HIDE))
        self.arm = "comfy" + ("_bf16" if extra else "")
        self.samp = Sampler(self.proc.pid)
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/system_stats", timeout=2).read()
                break
            except Exception:  # noqa: BLE001
                if self.proc.poll() is not None or time.time() - self.t_start > 900:
                    raise RuntimeError("ComfyUI did not start:\n" + self.logp.read_text()[-3000:])
                time.sleep(1)
        self.up_s = time.time() - self.t_start

    async def _run(self, g):
        import aiohttp
        cid = uuid.uuid4().hex
        events = []
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(f"http://127.0.0.1:{self.port}/ws?clientId={cid}", max_msg_size=0) as ws:
                async with s.post(f"http://127.0.0.1:{self.port}/prompt", json={"prompt": g, "client_id": cid}) as r:
                    body = await r.json()
                    if "prompt_id" not in body:
                        raise RuntimeError(f"prompt rejected: {json.dumps(body)[:2000]}")
                    pid = body["prompt_id"]
                t_post = time.perf_counter()
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    m = json.loads(msg.data)
                    d = m.get("data", {})
                    if d.get("prompt_id") not in (None, pid):
                        continue
                    events.append((time.perf_counter(), m["type"], d))
                    if m["type"] == "execution_error":
                        raise RuntimeError(json.dumps(d)[:3000])
                    if m["type"] == "executing" and d.get("node") is None and d.get("prompt_id") == pid:
                        break
                    if m["type"] == "execution_success":
                        break
        t_end = time.perf_counter()
        nodes, cur, cur_t = {}, None, None
        for t, typ, d in events:
            if typ == "executing":
                if cur is not None:
                    nodes[cur] = nodes.get(cur, 0) + t - cur_t
                cur, cur_t = d.get("node"), t
        if cur is not None:
            nodes[cur] = nodes.get(cur, 0) + t_end - cur_t
        return t_end - t_post, nodes

    def render(self, row, rep, prompt, seed, kind):
        HB["what"] = f"comfy {row} r{rep}"
        prefix = f"{row}_{self.arm}_r{rep}_{uuid.uuid4().hex[:6]}"
        res = {"row": row, "arm": self.arm, "rep": rep, "kind": kind, "seed": seed, "steps": ROWS[row]["steps"]}
        self.samp.reset()
        mark()
        try:
            wall, nodes = asyncio.run(self._run(comfy_graph(row, prompt, seed, prefix)))
            res.update(s_img=wall, nodes={k: round(v, 3) for k, v in nodes.items()})
            res["denoise"] = nodes.get("sampler")
            res["vae"] = nodes.get("decode")
            res["te"] = (nodes.get("pos") or 0) + (nodes.get("neg") or 0)
            if kind == "first":
                res["first_image_wall_s"] = wall + self.up_s
                res["server_up_s"] = self.up_s
            f = sorted(glob.glob(str(self.odir / f"{prefix}*")))
            if f:
                dst = OUT / f"{row}_{self.arm}_r{rep}.png"
                shutil.move(f[0], dst)
                res["md5"] = md5(dst)
                res["out"] = dst.name
        except Exception as e:  # noqa: BLE001
            res["error"] = str(e)[-3000:]
            if self.proc.poll() is not None:
                res["server_died_rc"] = self.proc.returncode
                res["server_tail"] = self.logp.read_text(errors="replace")[-2500:]
        res.update(self.samp.snap())
        record(res)
        return res

    def close(self):
        peak = self.samp.done()
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        txt = self.logp.read_text(errors="replace")
        flags = [ln for ln in txt.splitlines() if re.search(r"(?i)device|dtype|vram|attention|loaded|pytorch|warn|error|model_type|weight", ln)]
        (ART / f"comfy_flags_{self.logp.stem}.txt").write_text("\n".join(flags[:300]))
        return peak


# ------------------------------------------------------------------------------------------------ main
def comfy_block(row, reps, fi):
    """ComfyUI alone (32 GB hosts cannot hold it beside Studio): server, first image, `reps` timed renders, close.
    A server that dies (RAM) gets one documented retry with --bf16-unet --bf16-text-enc."""
    peaks = {}
    for extra in ((), ("--bf16-unet", "--bf16-text-enc")):
        c = None
        try:
            c = Comfy(row, extra)
            r = c.render(row, 0, PROMPTS[fi], SEED0 + 999, "first")
            if r.get("error"):
                raise RuntimeError(r["error"][-1500:])
            for rep in range(1, reps + 1):
                if time.time() - T_START > BUDGET_S:
                    break
                c.render(row, rep, PROMPTS[(rep - 1) % fi], SEED0 + rep, "timed")
            peaks[c.arm] = c.close()
            return peaks
        except Exception:  # noqa: BLE001
            import traceback
            arm = "comfy" + ("_bf16" if extra else "")
            rec = {"row": row, "arm": arm, "kind": "load_failed", "error": traceback.format_exc()[-3000:]}
            if c is not None:
                rec["server_tail"] = c.logp.read_text(errors="replace")[-3000:]
                peaks[arm] = c.close()
            record(rec)
    return peaks


def mem_line():
    try:
        return Path("/proc/meminfo").read_text().split("\n")[:3]
    except OSError:
        return None


def run_row(spec):
    row, reps = spec["row"], spec.get("reps", 2)
    R = ROWS[row]
    arms = list(spec["arms"])
    log("ROW", row, arms, mem_line())
    live, peaks = {}, {}
    fi = len(PROMPTS) - 1
    try:
        HB["what"] = f"fetch {row}"
        fetch_row(spec)
        # Studio first: its sd-server argv + payload set the upstream flags.
        if "studio" in arms:
            try:
                live["studio"] = Studio(row)
                r = live["studio"].render(row, 0, PROMPTS[fi], SEED0 + 999, "first")
                argv = live["studio"].ready.get("sd_argv") or []
                if not argv:  # the watcher saw the child after READY: take it from the worker log
                    for ln in live["studio"].logp.read_text(errors="replace").splitlines():
                        if ln.startswith("CHILD "):
                            c = json.loads(ln.split(" ", 2)[2])
                            if c and os.path.basename(c[0]).startswith("sd-"):
                                argv = c
                bad = [x for x in argv[:1] if re.search(r"(?i)vulkan|rocm|hip|cuda", x)]
                R["up_flags"], dropped = studio_model_flags(argv)
                R["up_sample"] = payload_flags(json.loads(r["payload"])) if r.get("payload") else []
                record({"row": row, "kind": "up_mapping", "studio_argv": argv, "up_flags": R["up_flags"],
                        "dropped": dropped, "up_sample": R["up_sample"], "studio_gpu_build": bad})
                peaks["studio_load"] = live["studio"].load_peak
            except Exception:  # noqa: BLE001
                import traceback
                record({"row": row, "arm": "studio", "kind": "load_failed", "error": traceback.format_exc()[-3000:]})
                arms.remove("studio")
                live.pop("studio", None)
        if "up_flags" not in R:
            record({"row": row, "kind": "skip_up", "why": "no Studio argv to mirror"})
            arms = [a for a in arms if a != "up"]
        if "up" in arms:
            run_up(row, 0, PROMPTS[fi], SEED0 + 999, "first")
        if "studio_t16" in arms and "studio" in live:
            # Lever arm: the same Studio route with sd.cpp at one thread per physical core (UNSLOTH_CPU_THREADS=16).
            try:
                live["studio_t16"] = Studio(row, "studio_t16", {"UNSLOTH_CPU_THREADS": str(PHYS)})
                live["studio_t16"].render(row, 0, PROMPTS[fi], SEED0 + 999, "first")
                a16 = live["studio_t16"].ready.get("sd_argv") or []
                record({"row": row, "kind": "t16_argv", "argv": a16})
            except Exception:  # noqa: BLE001
                import traceback
                record({"row": row, "arm": "studio_t16", "kind": "load_failed", "error": traceback.format_exc()[-3000:]})
                arms.remove("studio_t16")
                live.pop("studio_t16", None)
        sd_arms = [a for a in arms if a in ("studio", "studio_t16", "up")]
        for rep in range(1, reps + 1):
            order = sd_arms if rep % 2 == 1 else list(reversed(sd_arms))
            prompt, seed = PROMPTS[(rep - 1) % fi], SEED0 + rep
            for a in order:
                if time.time() - T_START > BUDGET_S:
                    log("BUDGET reached, skipping", row, a, rep)
                    continue
                if a == "up":
                    run_up(row, rep, prompt, seed, "timed")
                else:
                    live[a].render(row, rep, prompt, seed, "timed")
        for s in list(live):
            peaks[s] = live.pop(s).close()
        if spec.get("ref", True) and "up" in BIN and "up_flags" in R and time.time() - T_START < BUDGET_S:
            fl = R["up_flags"]
            swap = {}
            if "--diffusion-model" in fl:
                swap["--diffusion-model"] = R["ref_paths"]["dit"]
            if "--llm" in fl:
                swap["--llm"] = R["ref_paths"]["te"]
            run_up(row, 1, PROMPTS[0], SEED0 + 1, "ref", arm="ref_bf16", swap=swap)
        if "comfy" in arms and time.time() - T_START < BUDGET_S:
            peaks.update(comfy_block(row, reps, fi))
    except Exception:  # noqa: BLE001
        import traceback
        log("ROW FAILED", row, traceback.format_exc()[-3000:])
        record({"row": row, "kind": "row_failed", "error": traceback.format_exc()[-3000:]})
    finally:
        for s, obj in live.items():
            peaks[s] = obj.close()
        record({"row": row, "kind": "resident_peaks", "peaks": peaks})
        for p in OUT.glob(f"{row}_*.png"):
            if re.search(r"_r[01]\.png$", p.name):
                shutil.copy(p, ART / p.name)
        # disk: drop this row's weights (comfy + refs in MOD, the Studio GGUF repo in the HF cache)
        shutil.rmtree(MOD, ignore_errors=True)
        MOD.mkdir(exist_ok=True)
        repo = R["studio"][0]
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / ("models--" + repo.replace("/", "--"))
        shutil.rmtree(hub, ignore_errors=True)
        log("row done", row, sh("df -h . | tail -1", check=False).strip())


PAIRS = r'''
import json, sys, itertools, re
from pathlib import Path
import numpy as np, torch, lpips
from PIL import Image
OUT = Path(sys.argv[1])
fn = lpips.LPIPS(net="alex", verbose=False)
def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)[None]
res = []
by = {}
for p in sorted(OUT.glob("*_r1.png")):
    m = re.match(r"(.+)_(studio_t16|studio|up|comfy|comfy_bf16|ref_bf16)_r1$", p.stem)
    if m:
        by.setdefault(m.group(1), {})[m.group(2)] = p
for row, items in by.items():
    for a, b in itertools.combinations(sorted(items), 2):
        x, y = load(items[a]), load(items[b])
        d = np.abs(x - y)
        tx = torch.from_numpy(x / 127.5 - 1).permute(0, 3, 1, 2)
        ty = torch.from_numpy(y / 127.5 - 1).permute(0, 3, 1, 2)
        with torch.no_grad():
            lp = float(fn(tx, ty).mean().item())
        res.append({"row": row, "a": a, "b": b, "lpips": lp, "max_abs": float(d.max()), "mean_abs": float(d.mean())})
print(json.dumps(res))
'''


def main():
    threading.Thread(target=heartbeat, daemon=True).start()
    log(sh("nproc; lscpu | grep -E 'Model name|Thread|Core|Socket|L3|NUMA node' | cut -c1-200; free -g | head -2; "
           "df -h . | tail -1; nvidia-smi -L 2>/dev/null | head -2", check=False))
    (ART / "sys.txt").write_text(sh("lscpu; free -g; gcc --version | head -1; cat /proc/loadavg; nproc; "
                                    "cat /sys/fs/cgroup/cpu.max 2>/dev/null; nvidia-smi -L 2>/dev/null", check=False))
    log("physical cores", PHYS, "logical", LOGICAL, siblings()[:4])
    # comfy_graphs package from the shipped files
    cg = WORK / "comfy_graphs"
    cg.mkdir(exist_ok=True)
    shutil.copy(WORK / "cg_init.py", cg / "__init__.py")
    for f in ("z_image.py", "flux2_klein.py", "flux3_klein.py"):
        shutil.copy(WORK / f, cg / f)
    log("meminfo", mem_line())
    errs, timing = {}, {}

    def go(name, fn):
        t = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            errs[name] = str(e)[-3000:]
        timing[name] = round(time.time() - t)
    steps = [s for s in (("up", setup_up), ("comfy", setup_comfy), ("studio", setup_studio))
             if s[0] in PLAN.get("setup", ["up", "comfy", "studio"])]
    ths = [threading.Thread(target=go, args=s) for s in steps]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log("SETUP", json.dumps(timing), "errors:", json.dumps(errs)[:4000])
    (ART / "setup.json").write_text(json.dumps({"timing": timing, "errors": errs, "bins": BIN}, indent=1))
    for spec in PLAN["rows"]:
        spec["arms"] = [a for a in spec["arms"] if a not in errs]
        if time.time() - T_START > BUDGET_S:
            log("BUDGET reached before row", spec["row"])
            continue
        run_row(spec)
    HB["what"] = "pairs"
    try:
        (WORK / "pairs_pass.py").write_text(PAIRS)
        out = subprocess.run([BIN["studio_py"], str(WORK / "pairs_pass.py"), str(OUT)], capture_output=True, text=True,
                             timeout=1800)
        (ART / "pairs.json").write_text(out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "[]")
        log("PAIRS", out.stdout[-3000:], out.stderr[-1500:])
    except Exception as e:  # noqa: BLE001
        log("pairs skipped", e)
    log("JOB DONE")


if __name__ == "__main__":
    main()
