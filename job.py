"""Check out main (merge base) and the pull request, then run real_run.py on both. Works on Linux, macOS and Windows."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--head", required=True)
p.add_argument("--work", default="")
p.add_argument("--out", default="real_run_out")
a, rest = p.parse_known_args()
work = Path(a.work or tempfile.mkdtemp(prefix="rr"))
work.mkdir(parents=True, exist_ok=True)
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent
tool = next((c / "real_run.py" for c in (here, Path.cwd()) if (c / "real_run.py").exists()), None)
if tool is None:
    tool = next(Path.cwd().rglob("real_run.py"))


def git(*c, cwd=None):
    subprocess.run(["git", *c], cwd=cwd, check=True)


git("clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", str(work / "head"))
git("fetch", "-q", "origin", a.head, cwd=work / "head")
git("checkout", "-q", a.head, cwd=work / "head")
git("worktree", "add", "-q", "--detach", str(work / "base"), a.base, cwd=work / "head")
rc = subprocess.run([sys.executable, "-u", str(tool), "--base", str(work / "base"), "--head", str(work / "head"),
                     "--work", str(work / "w"), "--out", str(out / "report.json"), *rest], env=dict(os.environ, PYTHONUTF8="1")).returncode
report = out / "report.json"
print("REPORT_JSON " + (json.dumps(json.loads(report.read_text(encoding="utf-8"))) if report.exists() else "{}"), flush=True)
if not a.work:
    shutil.rmtree(work, ignore_errors=True)
sys.exit(rc)
