"""The real desktop app (releases 0.1.940 and 0.1.942) on an NVIDIA card under WebKitGTK 2.54: memory of its window per look. Runs as root on a rented machine of our own, in an Arch tree."""
import glob, json, os, shutil, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); W = "/content/nv" if os.path.isdir("/content") else os.path.abspath("nv"); R = W + "/arch"; D = "/nvapp"; os.makedirs(R, exist_ok=True)
def sh(c, **k):
    t = time.time(); r = sp.run(c, shell=True, capture_output=True, text=True, **k); print(f"$ {c[:150]} rc={r.returncode} {time.time()-t:.0f}s", (r.stdout + r.stderr)[-700:], flush=True); return r
F = lambda n: next(p for p in [f"{H}/{n}", *glob.glob(f"{H}/**/{n}", recursive=True), *glob.glob(f"{os.getcwd()}/**/{n}", recursive=True)] if os.path.exists(p))
sh("nvidia-smi; cat /proc/driver/nvidia/version; id -u; find / -name 'libEGL_nvidia*' -not -path '/proc/*' 2>/dev/null | head -3; df -h / | tail -1; nproc")
if not glob.glob("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.*") + glob.glob("/usr/lib64-nvidia/libEGL_nvidia.so.*"): sys.exit("NO GRAPHICS LIBRARIES in this container")
WD = os.environ.get("WANT_DRIVER"); DV = open("/proc/driver/nvidia/version").read()
if WD and f" {WD}." not in DV: sys.exit(f"WRONG DRIVER, wanted {WD}: {DV[:120]}")
sh("(command -v zstd && command -v curl && command -v Xvfb >/dev/null) || (apt-get update -qq; apt-get install -y -qq zstd curl ca-certificates > /dev/null 2>&1); command -v uv || pip install -q uv")
P = W + "/proot"; sh(f"curl -sfL https://github.com/proot-me/proot/releases/download/v5.5.0/proot -o {P} && chmod +x {P} && curl -sfL https://github.com/proot-me/proot/releases/download/v5.5.0/SHA256SUMS | grep ' .*proot$' | awk '{{print $1\"  {P}\"}}' | sha256sum -c")
M = "https://geo.mirror.pkgbuild.com"; sh(f"curl -sfL {M}/iso/latest/archlinux-bootstrap-x86_64.tar.zst | zstd -d | tar -x -C {R} --strip-components=1 --no-same-owner")
open(R + "/etc/pacman.d/mirrorlist", "w").write(f"Server = {M}/$repo/os/$arch\n"); c = open(R + "/etc/pacman.conf").read(); import re
c = re.sub(r"(?m)^SigLevel.*", "SigLevel = Never", c); c = re.sub(r"(?m)^#?DownloadUser.*", "", c); c = c.replace("\nCheckSpace", "\n#CheckSpace").replace("[options]", "[options]\nDisableSandbox"); open(R + "/etc/pacman.conf", "w").write(c); shutil.copy("/etc/resolv.conf", R + "/etc/resolv.conf")
os.makedirs(D, exist_ok=True); IN = f"{P} -0 -r {R} -b /proc -b /dev -b /sys -b {D} -w {D}"
sh(f"{IN} pacman -Syu --noconfirm --needed webkit2gtk-4.1 xorg-server-xvfb xorg-xauth dbus gtk3 libayatana-appindicator librsvg ttf-dejavu python libglvnd mesa which openbox gst-plugins-base gst-plugins-good gst-plugins-bad libsoup3 2>&1 | tail -4; {IN} pacman -Q webkit2gtk-4.1 openbox")
libs = {os.path.realpath(p) for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu", "/usr/lib64") for p in glob.glob(d + "/lib*nvidia*.so*") + glob.glob(d + "/libcuda.so*")}
for p in sorted(libs): shutil.copy(p, R + "/usr/lib/")
sh(f"rm -f {R}/usr/lib/libnvidia-egl-wayland*; {IN} ldconfig; ls {R}/usr/lib | grep -i nvidia"); os.makedirs(R + "/usr/share/glvnd/egl_vendor.d", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}, open(R + "/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "w"))
N = D; [os.makedirs(f"{N}/{x}", exist_ok=True) for x in ("home", "out", "s", "tmp")]; [shutil.copy(F(f), f"{N}/s/") for f in ("nv_app.py", "nv_app_inner.py", "nv_app_seed.py")]
setup = r'''set -x; cd /nvapp; export HOME=/nvapp/home UV_PYTHON_INSTALL_DIR=/nvapp/py UV_CACHE_DIR=/nvapp/uvc UV_LINK_MODE=copy
for v in 940 942; do mkdir -p app$v; curl -sfL https://github.com/unslothai/unsloth/releases/download/v0.1.$v-beta/Unsloth-Desktop-Linux.AppImage -o app$v/app.AppImage; chmod +x app$v/app.AppImage; (cd app$v; ./app.AppImage --appimage-extract > /dev/null 2>&1; ls squashfs-root | wc -l); done
V=$HOME/.unsloth/studio/unsloth_studio; mkdir -p $HOME/.unsloth/studio; uv venv -q --python 3.13 $V; curl -sfL https://raw.githubusercontent.com/unslothai/unsloth/v0.1.942-beta/studio/backend/requirements/studio.txt -o studio.txt
uv pip install -q --python $V/bin/python -r studio.txt; uv pip install -q --python $V/bin/python --no-deps unsloth==2026.12.16; uv pip install -q --python $V/bin/python typer rich psutil requests numpy; echo "backend rc=$?"
mv $V/bin/unsloth $V/bin/unsloth.real; cat > $V/bin/unsloth <<'W'
#!/bin/bash
D=$(dirname "$(readlink -f "$0")")
if [ "$1 $2" = "studio desktop-capabilities" ]; then echo '{"desktop_protocol_version":1,"desktop_manageability_version":2,"supports_provision_desktop_auth":true,"supports_api_only":true,"supports_desktop_backend_ownership":true,"studio_install_ok":true,"studio_install_reason":"","llama_runtime_ok":null,"llama_runtime_reason":"","version":"2026.12.16"}'; exit 0; fi
exec "$D/unsloth.real" "$@"
W
chmod +x $V/bin/unsloth; uv venv -q --python 3.13 hv; uv pip install -q --python hv/bin/python psutil pillow python-xlib nvidia-ml-py; echo "hv rc=$?"; '''
own = []  # OWN_URL + OWN_SHA: a program built from main, put into a copy of the 0.1.942 package
if os.environ.get("OWN_URL"):
    sh(f"command -v xz || apt-get install -y -qq xz-utils > /dev/null 2>&1; curl -sfL '{os.environ['OWN_URL']}' | xz -dc > {N}/own_dl && sha256sum {N}/own_dl"); import hashlib
    if hashlib.sha256(open(N + "/own_dl", "rb").read()).hexdigest() != os.environ["OWN_SHA"]: sys.exit("the program from main did not arrive whole")
    own = [N + "/own_dl"]
if own:  # the package holds two copies of the program (usr/bin and usr/bin/host) and starts the host one: replace every copy
    shutil.copy(own[0], N + "/own_app"); setup += "cp -r app942 appnow; for T in $(find appnow/squashfs-root -type f -name unsloth-studio -size +5M); do cp own_app \"$T\" && chmod +x \"$T\"; done; find appnow/squashfs-root -type f -name unsloth-studio -size +5M -exec sha256sum {} +; "
open(N + "/setup.sh", "w").write(setup); sh("bash /nvapp/setup.sh 2>&1 | tail -12")
if own:
    C = [p for p in glob.glob(N + "/appnow/**/unsloth-studio", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 5e6]; H1 = {hashlib.sha256(open(p, "rb").read()).hexdigest() for p in C}; print("copies replaced", len(C), flush=True)
    if len(C) < 2 or H1 != {os.environ["OWN_SHA"]}: sys.exit(f"the package still holds another program: {C}")
open(R + "/etc/hosts", "a").write("127.0.0.1 localhost github.com huggingface.co api.github.com\n")
probe = "import ctypes as C;E=C.CDLL('libEGL.so.1');E.eglGetProcAddress.restype=C.c_void_p;f=C.CFUNCTYPE(C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p)(E.eglGetProcAddress(b'eglGetPlatformDisplayEXT'));d=f(0x31DD,None,None);E.eglInitialize.argtypes=[C.c_void_p]*3;print('egl init',E.eglInitialize(d,None,None));E.eglQueryString.restype=C.c_char_p;E.eglQueryString.argtypes=[C.c_void_p,C.c_int];print(E.eglQueryString(d,0x3053))"
open(N + "/s/egl.py", "w").write(probe.replace(";", "\n")); sh(f"{IN} python /nvapp/s/egl.py")
drv = open("/proc/driver/nvidia/version").read(); m = re.search(r"\b(\d{3})\.\d+", drv); nv = [] if m and int(m[1]) >= 590 else ["--webkit-nv"]; print("driver", m and m[1], nv, flush=True)
arms = os.environ.get("ARMS", "940:nsolid:auto,942:nsolid:auto,942:nsolid:nocard,942:nsolid:norule,942:nsolid:nocard-norule,942:glass:nocard"); reps = os.environ.get("REPS", "3")
env = dict(os.environ, SEEDPY="/nvapp/s/nv_app_seed.py", PROOT=P, CUDA_VISIBLE_DEVICES="0"); r = sp.run(["/nvapp/hv/bin/python", "-u", "/nvapp/s/nv_app.py", "--dir", "/nvapp", "--root", R, "--sandbox", "proot", "--seed", "--arms", arms, "--reps", reps, "--out", "/nvapp/out/res.json", *nv], env=env); print("run rc", r.returncode)
A = "artifacts"; os.makedirs(A, exist_ok=True)
for f in glob.glob("/nvapp/out/*_0_*.jpg") + glob.glob("/nvapp/out/res.json") + glob.glob("/nvapp/out/*_0.log"): shutil.copy(f, A)
sh("grep -hE 'runtime|GPU rendering|NVIDIA|Renderer' /nvapp/home/.unsloth/studio/tauri.log | cut -c1-330 | sort | uniq -c | sort -rn | head -14"); print("DONE")
