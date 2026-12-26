"""The real desktop app (releases 0.1.940 and 0.1.942) on an NVIDIA card under WebKitGTK 2.54: memory of its window per look. Runs as root on a rented machine of our own, in an Arch tree."""
import glob, json, os, shutil, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); W = "/content/nv" if os.path.isdir("/content") else os.path.abspath("nv"); R = W + "/arch"; D = "/nvapp"; os.makedirs(R, exist_ok=True)
def sh(c, **k):
    t = time.time(); r = sp.run(c, shell=True, capture_output=True, text=True, **k); print(f"$ {c[:150]} rc={r.returncode} {time.time()-t:.0f}s", (r.stdout + r.stderr)[-700:], flush=True); return r
F = lambda n: next(p for p in [f"{H}/{n}", *glob.glob(f"{H}/**/{n}", recursive=True), *glob.glob(f"{os.getcwd()}/**/{n}", recursive=True)] if os.path.exists(p))
sh("nvidia-smi; cat /proc/driver/nvidia/version; id -u; find / -name 'libEGL_nvidia*' -not -path '/proc/*' 2>/dev/null | head -3; df -h / | tail -1; nproc")
if not glob.glob("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.*") + glob.glob("/usr/lib64-nvidia/libEGL_nvidia.so.*"): sys.exit("NO GRAPHICS LIBRARIES in this container")
sh("(command -v zstd && command -v curl && command -v Xvfb >/dev/null) || (apt-get update -qq; apt-get install -y -qq zstd curl ca-certificates > /dev/null 2>&1); command -v uv || pip install -q uv")
P = W + "/proot"; sh(f"curl -sfL https://github.com/proot-me/proot/releases/download/v5.5.0/proot -o {P} && chmod +x {P} && curl -sfL https://github.com/proot-me/proot/releases/download/v5.5.0/SHA256SUMS | grep ' .*proot$' | awk '{{print $1\"  {P}\"}}' | sha256sum -c")
M = "https://geo.mirror.pkgbuild.com"; sh(f"curl -sfL {M}/iso/latest/archlinux-bootstrap-x86_64.tar.zst | zstd -d | tar -x -C {R} --strip-components=1 --no-same-owner")
open(R + "/etc/pacman.d/mirrorlist", "w").write(f"Server = {M}/$repo/os/$arch\n"); c = open(R + "/etc/pacman.conf").read(); import re
c = re.sub(r"(?m)^SigLevel.*", "SigLevel = Never", c); c = re.sub(r"(?m)^#?DownloadUser.*", "", c); c = c.replace("\nCheckSpace", "\n#CheckSpace").replace("[options]", "[options]\nDisableSandbox"); open(R + "/etc/pacman.conf", "w").write(c); shutil.copy("/etc/resolv.conf", R + "/etc/resolv.conf")
os.makedirs(D, exist_ok=True); IN = f"{P} -0 -r {R} -b /proc -b /dev -b /sys -b {D} -w {D}"
sh(f"{IN} pacman -Syu --noconfirm --needed webkit2gtk-4.1 xorg-server-xvfb xorg-xauth dbus gtk3 libayatana-appindicator librsvg ttf-dejavu python libglvnd mesa which openbox python-gobject python-cairo gst-plugins-base gst-plugins-good gst-plugins-bad libsoup3 2>&1 | tail -4; {IN} pacman -Q webkit2gtk-4.1 openbox")
if sh(f"{IN} python -c 'import gi, cairo; gi.require_version(\"WebKit2\", \"4.1\"); from gi.repository import WebKit2; print(WebKit2.get_major_version(), WebKit2.get_minor_version())'").returncode: sys.exit("GATE: the window's packages are missing")
libs = {os.path.realpath(p) for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu", "/usr/lib64") for p in glob.glob(d + "/lib*nvidia*.so*") + glob.glob(d + "/libcuda.so*")}
for p in sorted(libs): shutil.copy(p, R + "/usr/lib/")
sh(f"rm -f {R}/usr/lib/libnvidia-egl-wayland*; {IN} ldconfig; ls {R}/usr/lib | grep -i nvidia"); os.makedirs(R + "/usr/share/glvnd/egl_vendor.d", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}, open(R + "/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "w"))
N = D; [os.makedirs(f"{N}/{x}", exist_ok=True) for x in ("home", "out", "s", "tmp")]; [shutil.copy(F(f), f"{N}/s/") for f in ("nv_app.py", "nv_app_inner.py", "nv_app_seed.py")]
setup = r'''set -x; cd /nvapp; export HOME=/nvapp/home UV_PYTHON_INSTALL_DIR=/nvapp/py UV_CACHE_DIR=/nvapp/uvc UV_LINK_MODE=copy
V=$HOME/.unsloth/studio/unsloth_studio; mkdir -p $HOME/.unsloth/studio; uv venv -q --python 3.13 $V; curl -sfL https://raw.githubusercontent.com/unslothai/unsloth/v0.1.942-beta/studio/backend/requirements/studio.txt -o studio.txt
uv pip install -q --python $V/bin/python -r studio.txt; uv pip install -q --python $V/bin/python --no-deps unsloth==2026.12.16; uv pip install -q --python $V/bin/python typer rich psutil requests numpy; echo "backend rc=$?"
mv $V/bin/unsloth $V/bin/unsloth.real; cat > $V/bin/unsloth <<'W'
#!/bin/bash
D=$(dirname "$(readlink -f "$0")")
if [ "$1 $2" = "studio desktop-capabilities" ]; then echo '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_provision_desktop_auth":true,"supports_api_only":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"studio_install_reason":"","llama_runtime_ok":null,"llama_runtime_reason":"","version":"2026.12.16"}'; exit 0; fi
exec "$D/unsloth.real" "$@"
W
chmod +x $V/bin/unsloth; uv venv -q --python 3.13 hv; uv pip install -q --python hv/bin/python psutil pillow python-xlib nvidia-ml-py; echo "hv rc=$?"; '''
open(N + "/setup.sh", "w").write(setup); sh("bash /nvapp/setup.sh 2>&1 | tail -12"); open(R + "/etc/hosts", "a").write("127.0.0.1 localhost github.com huggingface.co api.github.com\n")
probe = "import ctypes as C;E=C.CDLL('libEGL.so.1');E.eglGetProcAddress.restype=C.c_void_p;f=C.CFUNCTYPE(C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p)(E.eglGetProcAddress(b'eglGetPlatformDisplayEXT'));d=f(0x31DD,None,None);E.eglInitialize.argtypes=[C.c_void_p]*3;print('egl init',E.eglInitialize(d,None,None));E.eglQueryString.restype=C.c_char_p;E.eglQueryString.argtypes=[C.c_void_p,C.c_int];print(E.eglQueryString(d,0x3053))"
open(N + "/s/egl.py", "w").write(probe.replace(";", "\n")); sh(f"{IN} python /nvapp/s/egl.py")
drv = open("/proc/driver/nvidia/version").read(); m = re.search(r"\b(\d{3})\.\d+", drv); nv = [] if m and int(m[1]) >= 590 else ["--webkit-nv"]; print("driver", m and m[1], nv, flush=True)

from pathlib import Path; import urllib.request as u, tarfile
for f in ("wk_host.py", "login.py"): shutil.copy(F(f), f"{N}/s/")
sh("cd /nvapp && curl -sfL https://nodejs.org/dist/latest-v24.x/ | grep -oE 'node-v24[0-9.]+-linux-x64.tar.gz' | head -1 > nv.txt && curl -sfL https://nodejs.org/dist/latest-v24.x/$(cat nv.txt) | tar -xz && mv node-v24*-linux-x64 node && node/bin/node -v; command -v git || apt-get install -y -qq git > /dev/null 2>&1")
sh("cd /nvapp && git init -q src && cd src && git remote add origin https://github.com/unslothai/unsloth && git fetch -q --depth 1 origin tag v0.1.940-beta a98d64e4e9dde6538e3a80c476b2f16c30828fc9 7936a62d98082f377769606605d4605b8cea82f9 && git checkout -q a98d64e4e9dde6538e3a80c476b2f16c30828fc9 && export PATH=/nvapp/node/bin:$PATH && npm ci --prefix studio --no-fund --no-audit > /dev/null 2>&1; cd studio/frontend && npm ci --no-audit --no-fund 2>&1 | tail -2")
sh("/nvapp/home/.unsloth/studio/unsloth_studio/bin/python -m compileall -q -j 0 /nvapp/home/.unsloth/studio/unsloth_studio/lib > /dev/null 2>&1; echo compiled")
for n, c in (("main", "a98d64e4e9dde6538e3a80c476b2f16c30828fc9"), ("fix", "7936a62d98082f377769606605d4605b8cea82f9"), ("a940", "v0.1.940-beta")): sh(f"cd /nvapp/src && git checkout -q -f {c} && git log -1 --format=%h && cd studio/frontend && PATH=/nvapp/node/bin:$PATH npx vite build --outDir /nvapp/dists/{n} --emptyOutDir 2>&1 | tail -1")
os.makedirs(f"{N}/wk", exist_ok=True); open(f"{N}/wk/init.json", "w").write(json.dumps({"theme": "light", "palette": "default"}))
sys.path[:0] = glob.glob("/nvapp/hv/lib/python3*/site-packages"); import pynvml as NV; NV.nvmlInit(); hh = NV.nvmlDeviceGetHandleByIndex(0); used = lambda: NV.nvmlDeviceGetMemoryInfo(hh).used >> 20; web = lambda: max([(p.usedGpuMemory or 0) >> 20 for p in NV.nvmlDeviceGetGraphicsRunningProcesses(hh)] or [0])
B = "http://127.0.0.1:8888"; rows = []
def call(m, path, body, ct, tok): return u.urlopen(u.Request(B + path, method=m, data=body, headers={"Authorization": f"Bearer {tok}", "Content-Type": ct}), timeout=60).read()
def one(dist, look, rep):
    env = dict(os.environ, HOME="/nvapp/home", D="/nvapp", UNSLOTH_STUDIO_HOME="/nvapp/home/.unsloth/studio"); env.update(TMPDIR="/tmp"); [env.pop(k, None) for k in list(env) if k.startswith("XDG_") or k in ("STUDIO_HOME", "UNSLOTH_HOME", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "TMP", "TEMP", "DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "LD_LIBRARY_PATH", "LD_PRELOAD")]; srv = sp.Popen(["/nvapp/home/.unsloth/studio/unsloth_studio/bin/unsloth.real", "studio", "-p", "8888", "-H", "127.0.0.1", "-f", f"/nvapp/dists/{dist}", "-q", "--no-cloudflare"], env=env, stdout=open("/nvapp/wk/server.log", "a"), stderr=sp.STDOUT, start_new_session=True)
    t0 = time.time(); up = False
    while time.time() - t0 < 300 and srv.poll() is None and not up:
        try: u.urlopen(B + "/", timeout=5); up = True
        except Exception: time.sleep(1)
    print("server", dist, look, rep, "up" if up else "NOT UP", f"{time.time()-t0:.0f}s", "rc", srv.poll(), flush=True)
    if not up: print({k: v for k, v in os.environ.items() if "STUDIO" in k or k in ("UNSLOTH_HOME", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}); print(open("/nvapp/wk/server.log").read()[-3500:]); sys.exit("GATE: the backend did not start")
    sp.run(["/nvapp/hv/bin/python", "/nvapp/s/login.py"], env=env); I = json.load(open("/nvapp/wk/init.json")); tok = I["unsloth_auth_token"]
    if rep == 0 and dist == DISTS[0]:
        call("PUT", "/api/settings/onboarding", json.dumps({"pages": ["welcome", "look", "done"], "completed": True}).encode(), "application/json", tok)
        if look == "glass":
            pic = "/nvapp/wk/pic.png"; sp.run(["/nvapp/hv/bin/python", "-c", "from PIL import Image,ImageDraw;import random;random.seed(1);i=Image.new('RGB',(1600,1000),(80,150,200));d=ImageDraw.Draw(i);[d.ellipse([x-r,y-r,x+r,y+r],fill=tuple(random.randrange(256) for _ in 'rgb')) for x,y,r in ((random.randrange(1600),random.randrange(1000),random.randrange(10,70)) for _ in range(400))];i.save('/nvapp/wk/pic.png')"])
            call("PUT", "/api/settings/chat-background/image", open(pic, "rb").read(), "image/png", tok); call("PUT", "/api/settings/chat-background", json.dumps({"adjustments": {"scope": "all", "conversation": 100, "blur": 20}}).encode(), "application/json", tok)
    m = "liquid-3d" if look == "glass" else "solid"; I["unsloth_window_material"] = json.dumps({"state": {"material": m, "style": "liquid-3d", "menus": True, "lens": "off", "scope": "all"}, "version": 0}); json.dump(I, open("/nvapp/wk/init.json", "w"))
    try: call("PUT", "/api/settings/client-preferences", json.dumps({"material": {"material": m, "style": "liquid-3d", "menus": True, "strength": {"light": 40, "dark": 15}, "lens": "off", "scope": "all"}}).encode(), "application/json", tok)
    except Exception as e: print("prefs", e, getattr(e, "read", lambda: b"")()[:200])
    shutil.rmtree("/nvapp/home/.local/share/wk_host.py", ignore_errors=True); shutil.rmtree("/nvapp/home/.cache/wk_host.py", ignore_errors=True)
    time.sleep(1); base = used(); name = f"{dist}_{look}_{rep}"
    inner = f"unset __EGL_VENDOR_LIBRARY_FILENAMES; exec python /nvapp/s/wk_host.py {B}/chat /nvapp/wk/init.json /nvapp/wk/{name} --hold"
    e2 = dict(env, GDK_SCALE="2", __GLX_VENDOR_LIBRARY_NAME="mesa", __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json", WEBKIT_DMABUF_RENDERER_FORCE_SHM="1", WEBKIT_FORCE_DMABUF_RENDERER="1")
    p = sp.Popen([*IN.split(), "xvfb-run", "-a", "-s", "-screen 0 3840x2160x24 +extension GLX -extension RANDR -extension XINERAMA", "dbus-run-session", "sh", "-c", inner], env=e2, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, start_new_session=True); r = None
    said = []
    for l in p.stdout:
        said.append(l)
        if l.startswith("MEM"): r = dict(name=name, dist=dist, look=look, web=web(), card=used() - base, line=l.strip()); print(r, flush=True); break
    if not r: print("WINDOW SAID", "".join(said)[-3000:], flush=True)
    time.sleep(4)
    for q in (p, srv):
        try: os.killpg(q.pid, 9)
        except OSError: pass
    sp.run("pkill -9 -f WebKitWebProc; pkill -9 Xvfb; pkill -9 -f unsloth_studio", shell=True); time.sleep(3)
    if r: rows.append(r); json.dump(rows, open("/nvapp/wk/res.json", "w"), indent=1)
    return r
if not os.path.isdir(f"{N}/dists") or len(os.listdir(f"{N}/dists")) < 3: sys.exit("GATE: the versions were not built")
DISTS = sorted(os.listdir(f"{N}/dists"), reverse=True); print("dists", DISTS)
for look in ("plain", "glass"):
    for rep in range(3):
        for d in DISTS if rep % 2 == 0 else [DISTS[0], *DISTS[1:][::-1]] if rep == 0 else DISTS[::-1]:
            r = one(d, look, rep)
            if len(rows) <= 1 and (not r or r["web"] < 40): sys.exit("GATE: the page does not draw on the card")
A = "artifacts"; os.makedirs(A, exist_ok=True); [shutil.copy(f, A) for f in glob.glob("/nvapp/wk/*_0.png") + ["/nvapp/wk/res.json"]]
import statistics as st
for look in ("plain", "glass"):
    for d in DISTS: x = [r["web"] for r in rows if r["dist"] == d and r["look"] == look]; print("RESULT", look, d, st.median(x) if x else None, x)
print("DONE")
