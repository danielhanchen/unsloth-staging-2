"""r14-neon8#7 on ubuntu-24.04-arm: Studio's torch oneDNN FLUX.2 VAE decode vs sd.cpp's VAE, klein 4B 1024^2 1 step.

Run from the root of an unsloth checkout (uses studio/backend/core/inference/sd_cpp_torch_vae.py as shipped).
Env: OL_SERVER = path of an sd-server built from the pin commit + the fork's output-latent commit (gives the
final latent); MODE=smoke|full; OUT = output dir.
"""
import base64, glob, hashlib, json, os, platform, re, socket, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

MODE = os.environ.get("MODE", "full")
OUT = Path(os.environ.get("OUT", "cpu_r14_arm")).resolve(); OUT.mkdir(parents=True, exist_ok=True)
W = H = 1024 if MODE == "full" else 256
STEPS = 1
THREADS = int(os.environ.get("THREADS", str(os.cpu_count())))
SEED = 42
PROMPT = "a red fox sitting in fresh snow in a pine forest, cinematic lighting"
TAG = "master-982-0518b34-ub6ed0ee"
T0 = time.time()
RES = {"mode": MODE, "w": W, "h": H, "steps": STEPS, "threads": THREADS, "seed": SEED}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def save():
    (OUT / f"results_{MODE}.json").write_text(json.dumps(RES, indent=1, default=str))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


cpuinfo = Path("/proc/cpuinfo").read_text()
feats = re.search(r"Features\s*:\s*(.*)", cpuinfo)
RES["device"] = {"platform": platform.platform(), "machine": platform.machine(), "nproc": os.cpu_count(),
                 "cpu_part": sorted(set(re.findall(r"CPU part\s*:\s*(\S+)", cpuinfo))),
                 "features": feats.group(1).split() if feats else [],
                 "lscpu": subprocess.run("lscpu", shell=True, text=True, capture_output=True).stdout,
                 "mem": Path("/proc/meminfo").read_text().split("\n")[0]}
log("device", json.dumps({k: v for k, v in RES["device"].items() if k != "lscpu"}))
save()

from huggingface_hub import hf_hub_download  # noqa: E402

MD = Path("models").resolve()


def dl(repo, f):
    t = time.time()
    p = hf_hub_download(repo, f, local_dir=str(MD / repo.replace("/", "__")))
    log("dl", repo, f, f"{time.time() - t:.0f}s")
    return p


dit = dl("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")
# Q8_0 encoder (not Studio's BF16) to fit the 16 GB runner; the encoder does not touch the VAE comparison.
llm = dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf")
dl("unsloth/FLUX.2-klein-4B", "vae/config.json")
vae = dl("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors")
RES["models"] = {"dit": "unsloth/FLUX.2-klein-4B-GGUF/flux-2-klein-4b-Q4_K_M.gguf",
                 "llm": "unsloth/Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf",
                 "vae": "unsloth/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors", "vae_sha256": sha(vae)}

# ---------------------------------------------------------------- pinned prebuilt
name = f"sd-{TAG}-bin-Linux-Ubuntu-24.04-aarch64.zip"
bd = Path("bins").resolve(); bd.mkdir(exist_ok=True)
subprocess.run(f"curl -sSL --retry 3 -o {bd}/{name} https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/{name}",
               shell=True, check=True)
with zipfile.ZipFile(bd / name) as z:
    z.extractall(bd)
cli = next(bd.rglob("sd-cli")); cli.chmod(0o755)
for f in cli.parent.iterdir():
    f.chmod(0o755)
RES["pin"] = {"tag": TAG, "zip_sha256": sha(bd / name), "build": (cli.parent / "UNSLOTH_BUILD.txt").read_text()}
TIME_RE = re.compile(r"(\w[\w ]*?) completed, taking ([0-9.]+)\s*(ms|s)\b")


def timings(text):
    out = {}
    for n, v, u in TIME_RE.findall(text):
        out.setdefault(n.strip(), []).append(float(v) / (1000 if u == "ms" else 1))
    g = re.findall(r"generate_image completed in ([0-9.]+)s", text)
    if g:
        out["generate_image"] = [float(x) for x in g]
    out["cpu_variant"] = sorted(set(re.findall(r"(libggml-cpu-[\w.]+\.so)", text)))
    return out


def pin_cli(i):
    png = OUT / f"sdcli_pin_{i}.png"
    cmd = [str(cli), "--diffusion-model", dit, "--llm", llm, "--vae", vae, "-p", PROMPT, "-W", str(W), "-H", str(H),
           "--steps", str(STEPS), "--cfg-scale", "1.0", "-s", str(SEED), "-t", str(THREADS), "--diffusion-fa",
           "-o", str(png), "-v"]
    t = time.time()
    r = subprocess.run(cmd, text=True, capture_output=True, cwd=str(cli.parent),
                       env=dict(os.environ, LD_LIBRARY_PATH=str(cli.parent)))
    text = r.stdout + r.stderr
    (OUT / f"sdcli_pin_{i}.log").write_text(text[-30000:])
    rec = {"i": i, "rc": r.returncode, "wall": round(time.time() - t, 2), "t": timings(text), "cmd": " ".join(cmd)}
    if r.returncode:
        rec["tail"] = text[-2000:]
    log("pin sd-cli", json.dumps(rec)[:1200])
    return rec, png


# ---------------------------------------------------------------- output-latent sd-server (same pin + fork commit)
def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def http(method, url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def server_run():
    srv = os.environ.get("OL_SERVER")
    if not srv or not os.path.exists(srv):
        return {"error": f"no OL_SERVER ({srv})"}, None, None
    port = free_port()
    lf = OUT / "ol_server.log"
    cmd = [srv, "--diffusion-model", dit, "--llm", llm, "--vae", vae, "--listen-ip", "127.0.0.1",
           "--listen-port", str(port), "-t", str(THREADS), "--diffusion-fa", "-v"]
    fh = open(lf, "w")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    out = {"cmd": " ".join(cmd)}
    latent = png = None
    try:
        for _ in range(900):
            time.sleep(1)
            if proc.poll() is not None:
                raise RuntimeError("server exited: " + lf.read_text()[-1500:])
            try:
                http("GET", base + "/v1/models", timeout=5); break
            except Exception:
                pass
        caps = http("GET", base + "/sdcpp/v1/capabilities", timeout=30)
        out["img_gen_features"] = (caps.get("features_by_mode") or {}).get("img_gen")

        def job(payload):
            mark = len(lf.read_text())
            t = time.time()
            j = http("POST", base + "/sdcpp/v1/img_gen", payload, timeout=60)
            while True:
                time.sleep(1)
                jd = http("GET", base + f"/sdcpp/v1/jobs/{j['id']}", timeout=30)
                if jd.get("status") in ("completed", "failed", "cancelled"):
                    break
            text = lf.read_text()[mark:]
            return jd, time.time() - t, timings(text)

        payload = {"prompt": PROMPT, "negative_prompt": "", "width": W, "height": H, "batch_count": 1,
                   "output_format": "png", "seed": SEED,
                   "sample_params": {"sample_steps": STEPS, "guidance": {"txt_cfg": 1.0}}}
        jd, wall, t = job({**payload, "output_latent": True})
        assert jd["status"] == "completed", jd
        item = jd["result"]["images"][0]["latent"]
        latent = (tuple(item["shape"]), base64.b64decode(item["b64"]))
        (OUT / "latent.bin").write_bytes(latent[1])
        out["latent_job"] = {"wall": round(wall, 2), "t": t, "shape": item["shape"], "dtype": item.get("dtype")}
        log("latent job", json.dumps(out["latent_job"]))
        jd, wall, t = job(payload)
        assert jd["status"] == "completed", jd
        png = OUT / "ol_server.png"
        png.write_bytes(base64.b64decode(jd["result"]["images"][0]["b64_json"]))
        out["png_job"] = {"wall": round(wall, 2), "t": t}
        log("png job", json.dumps(out["png_job"]))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        log("server error", out["error"], lf.read_text()[-2000:])
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except Exception:
            proc.kill()
    return out, latent, png


# order: pin sd-cli, OL server (latent + png), pin sd-cli
pin_runs = []
rec, png_pin0 = pin_cli(0); pin_runs.append(rec); RES["pin_cli"] = pin_runs; save()
RES["ol_server"], latent, png_ol = server_run(); save()
if MODE == "full":
    rec, _ = pin_cli(1); pin_runs.append(rec); save()

# ---------------------------------------------------------------- torch decode (Studio's module)
sys.path.insert(0, str(Path("studio/backend").resolve()))
from core.inference import sd_cpp_torch_vae as tv  # noqa: E402
import torch, diffusers, numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

gate = {}
for val in (None, "0", "1"):
    if val is None:
        os.environ.pop(tv.ENV, None)
    else:
        os.environ[tv.ENV] = val
    gate[str(val)] = tv.enabled()
RES["studio_gate_enabled"] = gate  # env unset / 0 / 1 -> enabled() on this machine
RES["versions"] = {"torch": torch.__version__, "diffusers": diffusers.__version__, "torch_threads": torch.get_num_threads(),
                   "mkldnn": torch.backends.mkldnn.is_available(), "config": torch.__config__.show()}
log("gate", gate, "torch", torch.__version__, "diffusers", diffusers.__version__)
save()

if latent is not None:
    np.save(OUT / "latent_shape.npy", np.array(latent[0]))
    # 1) ONEDNN_VERBOSE run in a fresh process (verbose is read at init; untimed)
    vcode = (
        "import sys,os,numpy as np; sys.path.insert(0,'studio/backend');"
        "from core.inference import sd_cpp_torch_vae as tv;"
        f"shape=tuple(np.load('{OUT}/latent_shape.npy').tolist()); data=open('{OUT}/latent.bin','rb').read();"
        f"im=tv.decode([(shape,data)], '{vae}', threads={THREADS}); im[0].save('{OUT}/torch_verbose.png')"
    )
    env = dict(os.environ, ONEDNN_VERBOSE="1", DNNL_VERBOSE="1")
    r = subprocess.run([sys.executable, "-c", vcode], text=True, capture_output=True, env=env)
    vlog = r.stdout + r.stderr
    (OUT / "onednn_verbose.log").write_text(vlog[-200000:])
    lines = [ln for ln in vlog.splitlines() if ln.startswith("onednn_verbose") or ln.startswith("dnnl_verbose")]
    exec_lines = [ln for ln in lines if ",exec," in ln]
    impls = {}
    for ln in exec_lines:
        parts = ln.split(",")
        try:
            i = parts.index("exec")
            prim, impl = parts[i + 2], parts[i + 3]
        except (ValueError, IndexError):
            continue
        impls.setdefault(prim, {}).setdefault(impl, 0)
        impls[prim][impl] += 1
    RES["onednn"] = {"rc": r.returncode, "verbose_lines": len(lines), "exec_lines": len(exec_lines), "impls": impls,
                     "info": [ln for ln in lines if ",info," in ln][:12],
                     "ref_any_conv": sum(n for k, v in impls.get("convolution", {}).items() if "ref" in k for n in [v]),
                     "tail": vlog[-1500:] if r.returncode else ""}
    log("onednn", json.dumps({k: v for k, v in RES["onednn"].items() if k != "info"})[:2000])
    save()
    # 2) timed decodes in-process (first one warms the decoder cache, load counted separately)
    t = time.perf_counter(); tv.prepare(vae); RES["torch_vae_load_s"] = round(time.perf_counter() - t, 2)
    tdec = []
    img = None
    for i in range(4 if MODE == "full" else 2):
        t = time.perf_counter()
        img = tv.decode([latent], vae, threads=THREADS)[0]
        tdec.append(round(time.perf_counter() - t, 3))
        log("torch decode", i, tdec[-1])
    RES["torch_decode_s"] = tdec
    img.save(OUT / "torch_decode.png")

    def psnr(a, b):
        x = np.asarray(Image.open(a).convert("RGB")).astype(np.float64)
        y = np.asarray(Image.open(b).convert("RGB")).astype(np.float64)
        if x.shape != y.shape:
            return None
        mse = ((x - y) ** 2).mean()
        return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse)), int(np.abs(x - y).max())

    RES["psnr"] = {"torch_vs_ol_server_png(same latent)": psnr(OUT / "torch_decode.png", png_ol) if png_ol else None,
                   "torch_vs_pin_sdcli_png": psnr(OUT / "torch_decode.png", png_pin0) if png_pin0.exists() else None,
                   "ol_server_png_vs_pin_sdcli_png": psnr(png_ol, png_pin0) if png_ol and png_pin0.exists() else None,
                   "torch_verbose_vs_torch": psnr(OUT / "torch_verbose.png", OUT / "torch_decode.png")}
    log("psnr", json.dumps(RES["psnr"]))

sd_dec = [r["t"].get("decode_first_stage", [None])[-1] for r in pin_runs if r["rc"] == 0]
RES["sdcpp_decode_s_pin"] = sd_dec
ol = RES.get("ol_server", {}).get("png_job", {}).get("t", {}).get("decode_first_stage")
RES["sdcpp_decode_s_ol_server"] = ol
td = RES.get("torch_decode_s", [])[1:] or RES.get("torch_decode_s", [])
if sd_dec and td and all(sd_dec):
    import statistics as st
    RES["ratio_sdcpp_over_torch"] = round(st.median(sd_dec) / st.median(td), 3)
RES["done"] = True
save()
log("DONE", json.dumps({k: RES.get(k) for k in ("sdcpp_decode_s_pin", "sdcpp_decode_s_ol_server", "torch_decode_s",
                                                  "ratio_sdcpp_over_torch", "psnr")}))
