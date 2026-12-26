"""Embers with and without the OffscreenCanvas on a real NVIDIA card (headless Chrome through Vulkan or EGL): frames shown, graphics memory, CPU."""
import glob, os, re, subprocess, sys, tarfile
def sh(c, **k): print("+", c[:200], flush=True); r = subprocess.run(c, shell=True, text=True, capture_output=True, **k); print((r.stdout + r.stderr)[-1500:], flush=True); return r
here = os.path.dirname(os.path.abspath(__file__)); f = lambda n: next(p for p in (os.path.join(here, n), n, *glob.glob(f"/content/**/{n}", recursive=True)) if os.path.exists(p))
drv = subprocess.run("nvidia-smi --query-gpu=driver_version,name --format=csv,noheader", shell=True, text=True, capture_output=True).stdout.strip(); print("driver", drv); major = drv.split(".")[0]
sh("apt-get update -qq"); sh(f"apt-get install -y -qq vulkan-tools libnvidia-gl-{major}-server || apt-get install -y -qq vulkan-tools libnvidia-gl-{major}"); sh("vulkaninfo --summary | grep -iE 'deviceName|driverInfo'")
sh(f"{sys.executable} -m pip -q install 'playwright>=1.45,<2' psutil pillow"); sh(f"{sys.executable} -m playwright install --with-deps chromium"); sh("git clone -q --depth 1 https://github.com/unslothai/unsloth src"); sh("git clone -q --depth 1 --branch uiperf-ws5-page-emb https://github.com/danielhanchen/unsloth-staging-2 pages && ls pages")
probe = """import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chromium", headless=True, args=sys.argv[1].split()); p = b.new_page(); print(p.evaluate("() => { const g = document.createElement('canvas').getContext('webgl'); const e = g?.getExtension('WEBGL_debug_renderer_info'); return g ? g.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : g.RENDERER) : 'none'; }")); b.close()
"""
open("probe.py", "w").write(probe); good = None
for args in ("--no-sandbox --use-angle=vulkan --enable-features=Vulkan --disable-vulkan-surface --ignore-gpu-blocklist --enable-gpu-rasterization", "--no-sandbox --use-gl=angle --use-angle=gl-egl --ignore-gpu-blocklist --enable-gpu-rasterization", "--no-sandbox --use-gl=egl --ignore-gpu-blocklist --enable-gpu-rasterization"):
    r = sh(f"{sys.executable} probe.py '{args}'")
    if "NVIDIA" in r.stdout and "SwiftShader" not in r.stdout: good = args; break
if not good: sys.exit("no NVIDIA renderer in Chrome: VOID")
hi = open(f("holiday_idle.py")).read().replace("channel=None if a.browser", "channel='chromium' if a.browser"); open("hi.py", "w").write(hi)
for n in (1, 2):
    p = subprocess.Popen(f"{sys.executable} -u hi.py --repo src --dist before=pages/before --dist after=pages/after --browser chromium --headless --secs 8 --reps 3 --out out{n} --only 'desk plain,desk xmas+glass,busy xmas+glass,fireside' --args='{good}'", shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout: print(line[:900], end="", flush=True)
    p.wait()
