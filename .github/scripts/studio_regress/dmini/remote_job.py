#!/usr/bin/env python3
"""diffusion_mini on a rented Colab / Kaggle card (cloud_pool.py run --script this --file <harness files>).

The harness files arrive flat next to this script; they are put back into their package layout under ./ws, the
unsloth trees are fetched at the given SHAs (public GitHub, one commit each), Studio's own requirement files of the
head tree are installed into this job's venv (setup_studio.requirement_plan order: no-torch-runtime,
extras-no-deps --no-deps, studio, diffusers-pin, torchao matched to the torch the pool installed), then
`diffusion_mini.py ab` runs base vs head (A/A when both SHAs are equal) and the small results come back as
dmini_artifact.tar.gz (results / verdict / diff / logs, no arrays).

    python dmini_remote_job.py --base SHA --head SHA --tier gpu [--families a,b] [--cells x,y] [--jobs 3]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYOUT = {
    "diffusion_mini.py": "studio_regress/diffusion_mini.py",
    "tiny_make.py": "tiny_make.py",
}
DMINI = (
    "tiny.py",
    "families.py",
    "families_img_a.py",
    "families_img_b.py",
    "families_video.py",
    "intree.py",
    "intree_img.py",
    "intree_video.py",
    "worker.py",
    "cells.py",
    "lora.py",
)


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush = True)
    return subprocess.run(cmd, check = True, **kw)


def layout(ws: Path) -> None:
    (ws / "studio_regress" / "dmini").mkdir(parents = True, exist_ok = True)
    (ws / "studio_regress" / "__init__.py").write_text("")
    (ws / "studio_regress" / "dmini" / "__init__.py").write_text("")
    for flat, dst in LAYOUT.items():
        if (HERE / flat).exists():
            shutil.copy2(HERE / flat, ws / dst)
    for n in DMINI:
        if (HERE / n).exists():
            shutil.copy2(HERE / n, ws / "studio_regress" / "dmini" / n)
    (ws / "studio_regress" / "dmini" / "assets").mkdir(exist_ok = True)
    for png in HERE.glob("*.png"):
        shutil.copy2(png, ws / "studio_regress" / "dmini" / "assets" / png.name)


def tdir(trees: Path, spec: str) -> Path:
    """A tree's folder: SHA[:10], or SHA+PATCH (a commit not on GitHub, shipped as a patch next to this script)."""
    sha, _, patch = spec.partition("+")
    return trees / (sha[:10] + (("_" + Path(patch).stem) if patch else ""))


def fetch(spec: str, dst: Path) -> Path:
    if (dst / ".git").exists():
        return dst
    sha, _, patch = spec.partition("+")
    if (
        len(sha) != 40
    ):  # GitHub serves a depth-1 fetch by full SHA only ("couldn't find remote ref" otherwise)
        raise SystemExit(f"{sha}: pass the full 40-character SHA")
    dst.mkdir(parents = True, exist_ok = True)
    sh(["git", "init", "-q", str(dst)])
    sh(
        [
            "git",
            "-C",
            str(dst),
            "remote",
            "add",
            "origin",
            "https://github.com/unslothai/unsloth.git",
        ]
    )
    sh(["git", "-C", str(dst), "fetch", "-q", "--depth", "1", "origin", sha])
    sh(["git", "-C", str(dst), "checkout", "-q", "FETCH_HEAD"])
    if patch:  # git format-patch output of the unpushed commits on top of SHA
        sh(["git", "-C", str(dst), "apply", "--whitespace=nowarn", str(HERE / Path(patch).name)])
    return dst


def install(tree: Path) -> None:
    req = tree / "studio" / "backend" / "requirements"
    py = sys.executable
    uv = shutil.which("uv") or "uv"
    for name, flags in (
        ("no-torch-runtime.txt", []),
        ("extras-no-deps.txt", ["--no-deps"]),
        ("studio.txt", []),
        ("diffusers-pin.txt", []),
    ):
        if (req / name).exists():
            sh([uv, "pip", "install", "--python", py, *flags, "-r", str(req / name)])
    # Studio's installer adds it; without it every image family runs unpatched and nothing says so
    sh(
        [
            uv,
            "pip",
            "install",
            "--python",
            py,
            "--no-deps",
            "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo@main",
        ]
    )
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH"
    }  # as worker_env: the workers run without it
    sh(
        [
            py,
            "-W",
            "ignore",
            "-c",
            "import sys; sys.path.insert(0, 'studio/backend'); "
            "from core.inference.diffusion_patch_backend import _helper; "
            "sys.exit(None if _helper('patch') else 'VOID: Studio cannot apply its unsloth_zoo patches here')",
        ],
        cwd = str(tree),
        env = {**env, "UNSLOTH_IS_PRESENT": "1"},
    )
    tv = subprocess.run(
        [py, "-c", "import torch;print(torch.__version__)"], capture_output = True, text = True
    ).stdout.strip()
    print("torch", tv, flush = True)
    try:  # optional readers some families need (Chroma's tiktoken tokenizer, the Qwen-VL video processor)
        sh([uv, "pip", "install", "--python", py, "tiktoken"])
    except subprocess.CalledProcessError:
        print("tiktoken install failed", flush = True)
    try:
        sh([uv, "pip", "install", "--python", py, "--no-deps", "torchao"])
    except subprocess.CalledProcessError:
        print("torchao install failed: int8 / fp8 cells will report their own errors", flush = True)


def replays(a) -> int:
    """Several good -> bad replays on one card: one tree install (the newest good), one ab per pair."""
    t0 = time.time()
    ws = Path.cwd() / "ws"
    layout(ws)
    trees = Path.cwd() / "trees"
    pairs = [x.split(":") for x in a.pairs.split(";") if x]
    for _, good, bad, _, _ in pairs:
        fetch(good, tdir(trees, good))
        fetch(bad, tdir(trees, bad))
    install(tdir(trees, pairs[-1][1]))
    print(f"SETUP_S {time.time() - t0:.0f}", flush = True)
    env = {**os.environ, "WORKSPACE": str(ws), "DMINI_ROOT": str(Path.cwd() / "dmini_root")}
    out = Path.cwd() / "dmini_out"
    for rid, good, bad, fams, cells in pairs:
        t1 = time.time()
        r = subprocess.run(
            [
                sys.executable,
                str(ws / "studio_regress" / "diffusion_mini.py"),
                "ab",
                "--base",
                str(tdir(trees, good)),
                "--head",
                str(tdir(trees, bad)),
                "--out",
                str(out / rid),
                "--tier",
                a.tier,
                "--families",
                fams,
                "--cells",
                cells,
                "--jobs",
                str(a.jobs),
                "--python",
                sys.executable,
            ],
            env = env,
        )
        print(f"REPLAY {rid} rc {r.returncode} {time.time() - t1:.0f} s", flush = True)
        v = out / rid / "verdict.json"
        if v.exists():
            print(f"VERDICT {rid}", v.read_text()[:2500], flush = True)
    pack(out)
    return 0


def pack(out: Path) -> None:
    with tarfile.open("dmini_artifact.tar.gz", "w:gz") as tf:
        for f in (
            list(out.rglob("results.json"))
            + list(out.rglob("verdict.json"))
            + list(out.rglob("diff.*"))
            + list(out.rglob("*.cells.json"))
        ):
            tf.add(f, arcname = str(f.relative_to(out)))
        for f in out.rglob("*.log"):
            tmp = f.with_suffix(".tail.txt")
            tmp.write_text("\n".join(f.read_text(errors = "replace").splitlines()[-200:]))
            tf.add(tmp, arcname = str(tmp.relative_to(out)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required = True)
    p.add_argument("--head", required = True)
    p.add_argument("--tier", default = "gpu")
    p.add_argument("--families", default = "")
    p.add_argument("--cells", default = "")
    p.add_argument("--jobs", type = int, default = 3)
    p.add_argument(
        "--pairs",
        default = "",
        help = "replays: id:good:bad:families:cells;... (ab good -> bad); a tree is "
        "SHA or SHA+PATCH (a format-patch file passed with --file, applied on SHA)",
    )
    a = p.parse_args()
    if a.pairs:
        return replays(a)
    t0 = time.time()
    ws = Path.cwd() / "ws"
    layout(ws)
    trees = Path.cwd() / "trees"
    head = fetch(a.head, tdir(trees, a.head))
    base = head if a.base == a.head else fetch(a.base, tdir(trees, a.base))
    install(head)
    print(f"SETUP_S {time.time() - t0:.0f}", flush = True)
    out = Path.cwd() / "dmini_out"
    env = {**os.environ, "WORKSPACE": str(ws), "DMINI_ROOT": str(Path.cwd() / "dmini_root")}
    t1 = time.time()
    r = subprocess.run(
        [
            sys.executable,
            str(ws / "studio_regress" / "diffusion_mini.py"),
            "ab",
            "--base",
            str(base),
            "--head",
            str(head),
            "--out",
            str(out),
            "--tier",
            a.tier,
            "--families",
            a.families,
            "--cells",
            a.cells,
            "--jobs",
            str(a.jobs),
            "--python",
            sys.executable,
        ],
        env = env,
    )
    print(f"SUITE_S {time.time() - t1:.0f} rc {r.returncode}", flush = True)
    with tarfile.open("dmini_artifact.tar.gz", "w:gz") as tf:
        for f in (
            list(out.rglob("results.json"))
            + list(out.rglob("verdict.json"))
            + list(out.rglob("diff.*"))
            + list(out.rglob("*.cells.json"))
        ):
            tf.add(f, arcname = str(f.relative_to(out)))
        for f in out.rglob("*.log"):
            tail = "\n".join(f.read_text(errors = "replace").splitlines()[-200:])
            tmp = f.with_suffix(".tail.txt")
            tmp.write_text(tail)
            tf.add(tmp, arcname = str(tmp.relative_to(out)))
    print(
        f"ARTIFACT {os.path.getsize('dmini_artifact.tar.gz')} bytes; total {time.time() - t0:.0f} s",
        flush = True,
    )
    v = out / "verdict.json"
    if v.exists():
        print("VERDICT", v.read_text()[:3000], flush = True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
