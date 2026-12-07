"""Runs on the Colab / Kaggle VM (shipped by tfwatch/remote.py with the harness bundle): clone
unslothai/unsloth, then `studio_regress.py transformers-watch` in local mode for every build of the
batch (each build installs its Studio once and runs both arms on this VM's GPU). The run's out
directory comes back as the `tfw_out` artifact (results.json, summary.md, arms/, trimmed logs/).
Stdlib only until the bundle is extracted."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
from pathlib import Path


def log(msg):
    print(f"[tfwatch-remote] {msg}", flush = True)


def trim_logs(out, keep_bytes = 400_000):
    for p in Path(out).rglob("*.log"):
        try:
            if p.stat().st_size > keep_bytes:
                data = p.read_bytes()
                p.write_bytes(
                    data[: keep_bytes // 4] + b"\n...[trimmed]...\n" + data[-keep_bytes * 3 // 4 :]
                )
        except OSError:
            pass


def main(argv = None):
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", default = "tfw_bundle.tar.xz")
    p.add_argument("--watch-args", required = True, help = "argv for transformers-watch, one string")
    a = p.parse_args(argv)
    work = Path.cwd()
    out = work / "tfw_out"
    out.mkdir(exist_ok = True)
    scripts = work / "scripts"
    with tarfile.open(work / a.bundle) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(scripts, filter = "data")
        else:
            bad = [
                m.name
                for m in tar.getmembers()
                if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk()
            ]
            if bad:
                log(f"REMOTE_DRIVER_INFRA: unsafe bundle members {bad[:3]}")
                return 2
            tar.extractall(scripts)
    repo = work / "unsloth"
    if not (repo / ".git").exists():
        r = subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--filter=blob:none",
                "https://github.com/unslothai/unsloth.git",
                str(repo),
            ]
        )
        if r.returncode:
            log("REMOTE_DRIVER_INFRA: clone failed")
            return 2
    env = dict(
        os.environ,
        WORKSPACE = str(work),
        STUDIO_REGRESS_SHARED_DIR = "off",
        STUDIO_REGRESS_OFFLOAD = "0",
        STUDIO_REGRESS_SOURCE_CHECK = "0",
        STUDIO_REGRESS_REMOTE = "1",
    )
    argv_ = [
        sys.executable,
        "-u",
        str(scripts / "studio_regress.py"),
        "transformers-watch",
        *a.watch_args.split(),
        "--repo",
        str(repo),
        "--out",
        str(out),
    ]
    log("run: " + " ".join(argv_[2:]))
    rc = subprocess.run(argv_, cwd = str(scripts), env = env).returncode
    log(f"transformers-watch exit {rc}")
    trim_logs(out)
    return 0 if (out / "results.json").is_file() else 2


if __name__ == "__main__":
    raise SystemExit(main())
