"""Remote half: one pr_ui_diff.py before/after run on a cloud machine (two real installs), the composites + meta.json shipped back.
Job args: --pr N --base SHA --head SHA --head-ref REF --scene MODULE --what W --expect E [--parity]"""
import argparse, os, subprocess, sys, tarfile
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(f"--{k}", required=True) for k in ("pr", "base", "head", "head-ref", "scene", "what", "expect")]; p.add_argument("--parity", action="store_true"); a = p.parse_args()
work = Path.cwd(); scripts = work/"scripts"
with tarfile.open(work/"uidiff_bundle.tar.xz") as t: t.extractall(scripts, filter="data") if sys.version_info >= (3, 12) else t.extractall(scripts)
sys.path.insert(0, str(scripts)); from studio_regress import remote_driver as rd
cache = Path(os.environ.get("SB_CACHE") or work); repo = work/"unsloth"
if rd.prepare_repo(cache/"sr_src"/"unslothai__unsloth", repo, "https://github.com/unslothai/unsloth.git", (a.base, a.head, f"refs/pull/{a.pr}/head", "main"), a.head, must_have=(a.base,)) == 2: sys.exit("clone failed")
browsers = cache/"pw_browsers"
with rd.flock(str(browsers) + ".lock"):
    browsers.mkdir(parents=True, exist_ok=True); r = rd.sh([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], capture_output=True, text=True, env=dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(browsers))); print("chromium rc", r.returncode, r.stderr[-400:] if r.returncode else "")
env = dict(os.environ, WORKSPACE=str(work), PLAYWRIGHT_BROWSERS_PATH=str(browsers), STUDIO_REGRESS_PIN_SHAS=f"{a.base}:{a.head}:{a.head_ref}", STUDIO_REGRESS_SHARED_DIR="off")
if os.environ.get("SB_PORT_BASE"): env["UIDIFF_PORT_START"] = os.environ["SB_PORT_BASE"]
root = work/"ui_out"; rc = rd.sh([sys.executable, "-u", scripts/"pr_ui_diff.py", "--pr", a.pr, "--repo", repo, "--root", root, "--scene", a.scene, "--what", a.what, "--expect", a.expect] + (["--parity"] if a.parity else []), cwd=scripts, env=env).returncode
print("pr_ui_diff exit", rc, flush=True); out = work/"ui_result"; out.mkdir(exist_ok=True); size = 0
for f in sorted(root.rglob("*")):
    rel = f.relative_to(root)
    if not f.is_file() or rel.parts[0].startswith("home") or f.suffix not in (".png", ".json", ".log") or (f.suffix == ".png" and "combined" not in rel.parts): continue
    if size + f.stat().st_size > 4_500_000: print("left behind (size):", rel, f.stat().st_size); continue
    size += f.stat().st_size; d = out/rel; d.parent.mkdir(parents=True, exist_ok=True); d.write_bytes(f.read_bytes()); print("ship", rel, f.stat().st_size)
sys.exit(rc)
