"""GPU memory of the real desktop app's web view on an NVIDIA card (nvidia-smi's per-process figure), builds and looks in turns, each start in its own network / process / screen space.
  gpu_queue.py run ... -- python nv_app.py --dir temp/nvapp --arms 940:glass:auto,942:glass:auto,... --reps 3"""
import argparse, json, os, statistics as st, subprocess, sys, time
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--dir", required=True); A("--arms", required=True); A("--reps", type=int, default=3); A("--seed", action="store_true"); A("--out", required=True); A("--sandbox", default="bwrap", choices=["bwrap", "root", "proot"]); A("--no-gpu", action="store_true", help="dry run: no NVIDIA device inside, no memory figures"); A("--root", help="run inside this system tree (Arch with the current WebKitGTK)"); A("--webkit-nv", action="store_true", help="NVIDIA driver before 590: the variables the app itself sets on 590+"); a = ap.parse_args()
D = os.path.abspath(a.dir); gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]; import psutil
if not a.no_gpu:
    import pynvml as N; N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(int(gpu))
card = lambda: 0 if a.no_gpu else N.nvmlDeviceGetMemoryInfo(h).used >> 20
S = os.path.dirname(os.path.abspath(__file__))
def read(root):
    if a.no_gpu: return []
    mine = {p.pid: p.name() for p in psutil.Process(root).children(recursive=True)}; r = {}
    for f in (N.nvmlDeviceGetGraphicsRunningProcesses, N.nvmlDeviceGetComputeRunningProcesses):
        for p in f(h):
            if p.pid in mine: r[p.pid] = (mine[p.pid], (p.usedGpuMemory or 0) >> 20)
    return list(r.values())
def one(build, look, g, rep, seed=False):
    name = f"{build}_{look}_{g}_{rep}"; env = dict(os.environ, HOME=f"{D}/home", OUT=f"{D}/out", SEEDPY=os.environ.get("SEEDPY", f"{S}/../../temp/i24580/h/seed.py"), TMPDIR="/tmp"); [env.pop(k, None) for k in list(env) if k.startswith("XDG_") or k in ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "CUDA_VISIBLE_DEVICES", "HF_TOKEN", "WANDB_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")]
    for f in os.listdir(f"{D}/out"):
        if f.startswith(name + ".") and f.endswith((".mark", ".ack")): os.remove(f"{D}/out/{f}")
    devs = sum((["--dev-bind", x, x] for x in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-modeset", f"/dev/nvidia{gpu}") if os.path.exists(x)), [])
    box = ["bwrap", *(["--unshare-user", "--uid", "0", "--gid", "0", "--bind", os.path.abspath(a.root), "/", "--bind", D, D, "--bind", S, S, *(["--ro-bind", os.environ["UV_PY"], os.environ["UV_PY"]] if os.environ.get("UV_PY") else []), "--ro-bind", os.path.dirname(os.path.abspath(env["SEEDPY"])), os.path.dirname(os.path.abspath(env["SEEDPY"]))] if a.root else ["--bind", "/", "/"]), "--dev", "/dev", *devs, "--tmpfs", "/dev/shm", "--bind", f"{D}/tmp", "/tmp", "--unshare-net", "--unshare-pid", "--proc", "/proc", "--die-with-parent"] if a.sandbox == "bwrap" else ["unshare", "-pf", "--mount-proc", "--kill-child"] if a.sandbox == "root" else [os.environ["PROOT"], "-0", "-r", os.path.abspath(a.root), "-b", "/proc", "-b", "/dev", "-b", "/sys", "-b", D, "-b", S, *(["-b", os.environ["UV_PY"]] if os.environ.get("UV_PY") else []), "-w", D]
    if a.no_gpu: devs.clear(); box = [x for x in box if "/dev/nvidia" not in x and x != "--dev-bind"]; env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if a.sandbox == "proot":  # a rented machine of our own: nothing may survive from the start before
        for q in psutil.process_iter(["cmdline"]):
            if any(k in " ".join(q.info["cmdline"] or []) for k in ("squashfs-root", "unsloth_studio", "WebKitWeb", "Xvfb")) and q.pid != os.getpid():
                try: q.kill()
                except psutil.Error: pass
        time.sleep(3)
    if a.webkit_nv and g != "off": env.update(WEBKIT_DMABUF_RENDERER_FORCE_SHM="1", WEBKIT_FORCE_DMABUF_RENDERER="1", WEBKIT_GST_DISABLE_GL_SINK="1")
    for _ in range(40):
        base = card(); time.sleep(.5)
        if abs(card() - base) < 2: break
    env.update(__EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json", __GLX_VENDOR_LIBRARY_NAME="mesa", KEEP_MESA="1" if a.no_gpu else "")  # the virtual screen and GTK draw in software; the web view may not
    p = subprocess.Popen([*box, "xvfb-run", "-a", "-s", "-screen 0 3840x2160x24 +extension GLX -extension RANDR -extension XINERAMA", "dbus-run-session", f"{D}/hv/bin/python", "-u", f"{S}/nv_app_inner.py", f"{D}/app{build}", name, look, g, *(["--seed"] if seed else [])], env=env)
    r = {"base": base, "name": name, "build": build, "look": look, "gpu": g, "rep": rep}; todo = [] if seed else ["launch", "settings", "closed"] + (["images"] if os.environ.get("IMAGES_AT") else [])
    while p.poll() is None:
        if todo and os.path.exists(f"{D}/out/{name}.{todo[0]}.mark"):
            time.sleep(.3); v = read(p.pid); r[todo[0]] = {"web": max([m for n, m in v if n.startswith("WebKitWeb")] or [0]), "all": sum(m for _, m in v), "procs": v, "card": card() - base, "gfx": [] if a.no_gpu else sorted(((p.usedGpuMemory or 0) >> 20 for p in N.nvmlDeviceGetGraphicsRunningProcesses(h)), reverse=True)}; open(f"{D}/out/{name}.{todo[0]}.ack", "w").close(); print(name, todo[0], r[todo[0]], flush=True); todo.pop(0)
        time.sleep(.2)
    r["rc"] = p.returncode; print(name, "rc", p.returncode, flush=True); return r
if a.seed: one(a.arms.split(",")[0].split(":")[0], "solid", "auto", 0, True)
rows = []; arms = [x.split(":") for x in a.arms.split(",")]
for rep in range(a.reps):
    for arm in arms if rep % 2 == 0 else arms[::-1]:
        rows.append(one(*arm, rep)); json.dump(rows, open(a.out, "w"), indent=1)
        if len(rows) == 1 and not a.no_gpu and arm[2] != "off" and rows[0].get("launch", {}).get("card", 0) < 40: sys.exit("GATE: the web view does not draw on the card, nothing measured")
print("\n| build | look | GPU rendering | launch | Settings open | closed again |\n|---|---|---|---|---|---|")
for b, l, g in arms:
    c = lambda s: " / ".join(str(r[s]["web"] or r[s]["card"]) for r in rows if (r["build"], r["look"], r["gpu"]) == (b, l, g) and s in r); print(f"| {b} | {l} | {g} | {c('launch')} | {c('settings')} | {c('closed')} |")
