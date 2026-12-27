#!/usr/bin/env python3
"""One-command diffusion_mini gate for a Studio PR: merge base vs head, CPU tier, PASS / FAIL.

    python studio_regress/dmini_gate.py --pr N [--repo unslothai/unsloth] [--tier cpu|gpu] [--families a,b]
                                         [--cells x,y] [--jobs 4] [--threads 2] [--python PY]
    python studio_regress/dmini_gate.py --base SHA --head SHA      # any two commits (validation, bisects)

Resolves the PR head and its merge base with the base branch (GitHub compare API), fetches just those two commits
(depth 1) into a gate-owned clone under $WORKSPACE/temp/dmini_gate, checks each out as a worktree, then runs
``diffusion_mini.py ab`` (both sides here, CPU tier by default: no GPU, OMP threads small). Prints PASS / FAIL with the
blocking flags and the wall time; the full table is in <out>/after/diff.md.

Exit 0 PASS (no blocking flag; OUTPUT-only moves print as DIVERGED-but-PASS for a reader), 1 FAIL (a blocking flag:
a merge blocker), 2 VOID (the harness could not run: no Studio python, a tree did not resolve, a side's setup
failed, or a family was never compared because every one of its cells failed on BOTH sides). VOID is never a pass.
A cell that failed on both sides prints an UNTESTED line. Missing family extras (tiktoken, sentencepiece, a protobuf new enough for
sentencepiece's generated code, torchao) are installed into the Studio python first. Run from any checkout: the gate's own modules resolve next to
this file, never from $WORKSPACE/studio_regress. race_live (R81) blocks like any cell; race_req (R80, GPU tier only) prints ADVISORY
lines and does not fail the gate (--enforce-race / DMINI_GATE_ENFORCE_RACE=1 makes it blocking). When FIRST_WAIT (an
absolute wall-clock bound) is the only blocking flag, its cells are re-measured once, base then head, before the gate
fails: it fails when head flags it again and base does not, else it prints ADVISORY (a host stall, see CONFIRM_FLAGS).

The Studio python: --python, else $DMINI_PYTHON, else the workspace's diffusion_bench Studio venv, else one is built
with diffusion_bench/setup_studio.py from the head tree (several GB, once per workspace).

What the CPU tier cannot see: the batch race cells (race_req / race_live, R80 / R81) and every CUDA graph, compile,
int8 / fp8 and VRAM cell are GPU tier only (``--tier gpu`` on a host with a GPU, or the Colab job in
dmini/remote_job.py); the selection (switchboard.toml diffusion_mini_gpu) asks for it on those paths."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = Path(os.environ.get("WORKSPACE") or HERE.parent)
ROOT = WS / "temp" / "dmini_gate"
SUITE = HERE / "diffusion_mini.py"
# Cells whose blocking flags the gate reports as ADVISORY (--enforce-race or DMINI_GATE_ENFORCE_RACE=1 makes them
# blocking). race_req: GPU tier only (L4 / G4: FAIL on f683eb2151 vs 5e56d4c8fb, clean on the fix, SAME on a main A/A),
# so it never runs in the CPU gate. race_live blocks: CPU tier FAIL on e96675b16d vs 1d82a1f94d, PASS on #21135
# (c858fa17b4), SAME on a main A/A. On a GPU it does not see #20992 (the race there encodes its own prompts as batch
# rows on both trees), which is why it is enforced from the CPU tier.
ADVISORY_CELLS = ("race_req",)
# FIRST_WAIT (a warm request's submit -> first step > the cell's median + DMINI_FIRST_WAIT_MS) is an absolute wall-clock
# bound, so on a contended host (load 480-710 on 192 cores) a warm request on EITHER tree can wait 300-650 ms: #21840
# (qwen-image-2.1 b2b) and #21855 (flux.2-klein b2b, 1 in 4 with the merge base on both sides) failed that way and
# passed on a rerun. A host stall lands on one random request; the waits the check guards (R78: a drained whole-step
# check, an idle GC inside a request) are scheduled by the tree and land on every run. So a head-only FIRST_WAIT is
# re-measured once (those cells only, base then head back to back) before it fails the gate: it blocks when head
# flags it again in the same cell and base does not, and prints ADVISORY when it does not come back.
# --no-confirm / DMINI_GATE_CONFIRM=0 fails on the first measurement.
CONFIRM_FLAGS = ("FIRST_WAIT",)


def log(*a):
    print("[dmini_gate]", *a, flush = True)


def gh_json(args: list, timeout: int = 300) -> dict:
    r = subprocess.run(["gh", *args], capture_output = True, text = True, timeout = timeout)
    if r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout)


def resolve_pr(pr: int, repo: str) -> tuple:
    """(merge base sha, head sha) of a PR: GitHub's compare API, else a history-only (blob-less) fetch of the base
    branch and the PR head into the gate's clone and ``git merge-base`` (the compare API can time out on a large
    repository)."""
    v = gh_json(["pr", "view", str(pr), "-R", repo, "--json", "headRefOid,baseRefName"])
    head = v["headRefOid"]
    try:
        cmp = gh_json(
            ["api", f"repos/{repo}/compare/{v['baseRefName']}...{head}?per_page=1"], timeout = 120
        )
        return cmp["merge_base_commit"]["sha"], head
    except Exception as e:  # noqa: BLE001
        log(f"compare API failed ({type(e).__name__}): merge base from git")
    clone = _clone(repo)
    for depth in (300, 3000, 0):
        deep = ["--depth", str(depth)] if depth else ["--unshallow"]
        # filter-source: _clone's origin is https://github.com/<repo>.git
        git(
            "fetch",
            "-q",
            "--filter=blob:none",
            *deep,
            "origin",
            f"refs/heads/{v['baseRefName']}:refs/gate/base",
            f"refs/pull/{pr}/head:refs/gate/head",
            cwd = clone,
            check = False,
        )
        mb = git(
            "merge-base", "refs/gate/base", "refs/gate/head", cwd = clone, check = False
        ).stdout.strip()
        if mb:
            return mb, head
    raise RuntimeError(f"no merge base of #{pr} with {v['baseRefName']}")


def git(
    *args,
    cwd = None,
    check = True,
):
    return subprocess.run(
        ["git", *args], cwd = cwd, check = check, capture_output = True, text = True, timeout = 1800
    )


def _clone(repo: str) -> Path:
    clone = ROOT / "repo"
    if not (clone / ".git").exists():
        clone.mkdir(parents = True, exist_ok = True)
        git("init", "-q", str(clone))
        git("remote", "add", "origin", f"https://github.com/{repo}.git", cwd = clone)
    return clone


def tree(repo: str, sha: str) -> Path:
    """A worktree of ``sha`` from the gate's own clone (one commit fetched, depth 1)."""
    clone = _clone(repo)
    wt = ROOT / f"wt_{sha[:12]}"
    if (wt / "studio" / "backend").is_dir():
        if git("rev-parse", "HEAD", cwd = wt, check = False).stdout.strip() == sha:
            return wt
    if git("cat-file", "-e", f"{sha}^{{commit}}", cwd = clone, check = False).returncode != 0:
        git("fetch", "-q", "--depth", "1", "origin", sha, cwd = clone)
    git("worktree", "prune", cwd = clone, check = False)
    if wt.exists():
        git("worktree", "remove", "--force", str(wt), cwd = clone, check = False)
    git("worktree", "add", "-q", "--detach", str(wt), sha, cwd = clone)
    return wt


# Optional readers some families need, which Studio's requirement files leave out, each as (probe, uv pip args): Chroma's
# T5 tokenizer ships only spiece.model (no tokenizer.json, as the real lodestones/Chroma1-HD), so transformers 5 builds
# it through sentencepiece + protobuf; the Qwen-VL processors want protobuf too. sentencepiece 0.2.3's
# sentencepiece_model_pb2 is protobuf 7.36.1 gencode: an older protobuf runtime (a workspace venv held 7.35.1) makes the
# conversion fall back to the TikToken reader, which cannot parse spiece.model, and every chroma cell fails on both
# sides. The probe imports that module, so a mismatched pair is upgraded. torchao: the int8 / fp8 paths.
# dmini/remote_job.py installs the same on a rented card.
FAMILY_EXTRAS = (
    ("import tiktoken", ["tiktoken"]),
    ("import sentencepiece", ["sentencepiece"]),
    ("import google.protobuf", ["protobuf"]),
    ("from sentencepiece import sentencepiece_model_pb2", ["-U", "protobuf"]),
    ("import torchao", ["--no-deps", "torchao"]),
)


def ensure_extras(py: str) -> list:
    """Install each extra whose probe fails into ``py`` (uv, else pip); returns the probes still failing."""
    import shutil

    failing = []
    for probe, args in FAMILY_EXTRAS:
        if subprocess.run([py, "-c", probe], capture_output = True).returncode == 0:
            continue
        uv = shutil.which("uv")
        cmd = (
            [uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]
        ) + list(args)
        log(
            f"installing {' '.join(args)} into the Studio python ({probe!r} failed; a family needs it)"
        )
        subprocess.run(cmd, capture_output = True, timeout = 900)
        if subprocess.run([py, "-c", probe], capture_output = True).returncode != 0:
            failing.append(probe)
    return failing


def untested(out: Path, flags: list) -> tuple:
    """(lines, void families): cells that raised on BOTH sides were never compared (a missing dependency, a broken
    load) and must not read as SAME. A family whose every cell is like that, or whose tiny copy did not build, is VOID."""
    lines, by_fam = [], {}
    for f in flags:
        if f["flag"] in ("ERROR_BOTH", "VOID_BUILD"):
            by_fam.setdefault(f["family"], []).append(f)
            lines.append(f"UNTESTED {f['family']}/{f['cell']} ({f['flag']}): {f['detail'][:240]}")
    cells = {}
    try:
        doc = json.loads((out / "after" / "results.json").read_text())
        cells = {fr["family"]: len(fr.get("cells") or []) for fr in doc.get("families") or []}
    except Exception:  # noqa: BLE001
        pass
    void = sorted(
        fam
        for fam, fs in by_fam.items()
        if any(f["flag"] == "VOID_BUILD" for f in fs) or len(fs) >= max(1, cells.get(fam, 0))
    )
    return lines, void


def confirm_timing(blocking: list, rerun) -> tuple:
    """(still blocking, advisory lines) after one re-measure of the CONFIRM_FLAGS cells.

    ``rerun(families, cells)`` runs base then head on just those cells and returns the compare's flags (None when the
    re-run could not complete: the first measurement then stands). Skipped when another flag already fails the gate."""
    timing = [f for f in blocking if f["flag"] in CONFIRM_FLAGS]
    if not timing or len(timing) < len(blocking):
        return blocking, []
    fams = sorted({f["family"] for f in timing})
    cells = sorted({f["cell"] for f in timing})
    log(
        f"re-measuring {', '.join(f['family'] + '/' + f['cell'] for f in timing)} once (base then head) before "
        f"failing on {'/'.join(CONFIRM_FLAGS)}"
    )
    again = rerun(",".join(fams), ",".join(cells))
    if again is None:
        log("re-measure did not complete: the first measurement stands")
        return blocking, []
    seen = {(f["family"], f["cell"], f["flag"]) for f in again}
    still, advisory = [], []
    for f in timing:
        if (f["family"], f["cell"], f["flag"]) in seen:
            still.append(f)
            continue
        advisory.append(
            f"ADVISORY (host timing, not reproduced on a re-measure of base then head): "
            f"{f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}"
        )
    kept = {(f["family"], f["cell"], f["flag"]) for f in still}
    for f in again:  # the re-measure's own numbers, for the reader
        if (f["family"], f["cell"], f["flag"]) in kept:
            log(f"re-measure: {f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}")
    return still, advisory


def studio_python(explicit: str, head_tree: Path) -> str:
    for p in (explicit, os.environ.get("DMINI_PYTHON")):
        if p:
            return p
    venvs = WS / "temp" / "diffusion_bench" / "venvs"
    pinned = venvs / "studio-py3.12-9fde893c94" / "bin" / "python"  # diffusion_mini.py's DEFAULT_PY
    found = sorted(venvs.glob("studio-py3.12-*/bin/python")) if venvs.is_dir() else []
    for cand in ([pinned] if pinned.exists() else []) + [c for c in found if c != pinned]:
        if (
            subprocess.run(
                [str(cand), "-c", "import torch, diffusers, transformers"], capture_output = True
            ).returncode
            == 0
        ):
            return str(cand)
    log(
        "no Studio venv in this workspace: building one from the head tree (diffusion_bench/setup_studio.py)"
    )
    sys.path.insert(0, str(WS / "diffusion_bench"))
    import setup_studio  # noqa: E402

    return setup_studio.ensure(studio_src = str(head_tree))["python"]


def main(argv = None) -> int:
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    p.add_argument("--pr", type = int)
    p.add_argument("--repo", default = "unslothai/unsloth")
    p.add_argument("--base", help = "base sha (instead of --pr's merge base)")
    p.add_argument("--head", help = "head sha (instead of --pr's head)")
    p.add_argument("--tier", default = "cpu", choices = ("cpu", "gpu"))
    p.add_argument("--families", default = "")
    p.add_argument("--cells", default = "")
    p.add_argument("--jobs", type = int, default = 4)
    p.add_argument("--threads", type = int, default = 2)
    p.add_argument("--python", default = "")
    p.add_argument("--out", default = "")
    p.add_argument(
        "--enforce-race",
        action = "store_true",
        default = os.environ.get("DMINI_GATE_ENFORCE_RACE", "0") == "1",
        help = "race_req flags block (default: advisory)",
    )
    p.add_argument(
        "--no-confirm",
        action = "store_true",
        default = os.environ.get("DMINI_GATE_CONFIRM", "1") == "0",
        help = "fail on the first FIRST_WAIT measurement (no re-measure)",
    )
    a = p.parse_args(argv)
    t0 = time.time()
    try:
        if a.pr and not (a.base and a.head):
            mb, hd = resolve_pr(a.pr, a.repo)
            base_sha, head_sha = a.base or mb, a.head or hd
        elif a.base and a.head:
            base_sha, head_sha = a.base, a.head
        else:
            p.error("--pr N, or --base SHA --head SHA")
        log(f"base {base_sha[:12]} (merge base), head {head_sha[:12]}")
        bt, ht = tree(a.repo, base_sha), tree(a.repo, head_sha)
        py = studio_python(a.python, ht)
        still = ensure_extras(py)
        if still:
            log(
                f"could not install {still}: the families that need them will show as UNTESTED / VOID"
            )
    except Exception as e:  # noqa: BLE001
        log(f"VOID: setup failed: {type(e).__name__}: {e}")
        print("VOID")
        return 2
    out = (
        Path(a.out)
        if a.out
        else ROOT / "runs" / f"{a.pr or 'x'}_{base_sha[:10]}_{head_sha[:10]}_{a.tier}"
    )
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(a.threads),
        "MKL_NUM_THREADS": str(a.threads),
        "WORKSPACE": str(WS),
    }
    if a.tier == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        str(SUITE),
        "ab",
        "--base",
        str(bt),
        "--head",
        str(ht),
        "--out",
        str(out),
        "--tier",
        a.tier,
        "--jobs",
        str(a.jobs),
        "--threads",
        str(a.threads),
        "--python",
        py,
    ]
    if a.families:
        cmd += ["--families", a.families]
    if a.cells:
        cmd += ["--cells", a.cells]
    log(" ".join(cmd))
    rc = subprocess.run(cmd, env = env).returncode
    wall = time.time() - t0
    vpath = out / "verdict.json"
    # exit 2 with a fresh verdict.json is a VOID verdict (reported below with its untested families); exit 2 without
    # one is a side that did not complete
    if rc not in (0, 1, 2) or not vpath.exists() or (rc == 2 and vpath.stat().st_mtime < t0):
        log(
            f"VOID: diffusion_mini ab exit {rc}, no verdict ({wall / 60:.1f} min); logs under {out}"
        )
        print("VOID")
        return 2
    v = json.loads(vpath.read_text())
    sys.path.insert(0, str(HERE.parent))
    from studio_regress.diffusion_mini import BLOCKING  # noqa: E402

    lines, void = untested(out, v.get("flags") or [])
    for line in lines:
        print(line)
    flagged = [f for f in v.get("flags") or [] if f["flag"] in BLOCKING]
    advisory = [] if a.enforce_race else [f for f in flagged if f["cell"] in ADVISORY_CELLS]
    blocking = [f for f in flagged if f not in advisory]
    if blocking and not a.no_confirm:

        def rerun(fams, cells):
            cout = out / "confirm"
            ccmd = list(cmd)
            ccmd[ccmd.index("--out") + 1] = str(cout)
            for opt, val in (("--families", fams), ("--cells", cells)):
                if opt in ccmd:
                    ccmd[ccmd.index(opt) + 1] = val
                else:
                    ccmd += [opt, val]
            log(" ".join(ccmd))
            t1 = time.time()
            crc = subprocess.run(ccmd, env = env).returncode
            cv = cout / "verdict.json"
            if crc not in (0, 1) or not cv.exists() or cv.stat().st_mtime < t1:
                return None
            return json.loads(cv.read_text()).get("flags") or []

        blocking, timing_adv = confirm_timing(blocking, rerun)
        for line in timing_adv:
            print(line)
    for f in advisory:
        print(
            f"ADVISORY (not blocking until validated on a GPU): {f['family']}/{f['cell']} {f['flag']}: "
            f"{f['detail'][:300]}"
        )
    if blocking:
        print(f"FAIL: {len(blocking)} blocking flag(s), {v.get('note')} ({wall / 60:.1f} min)")
        for f in blocking:
            print(f"  {f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}")
        print(f"table: {out / 'after' / 'diff.md'}")
        return 1
    if void:
        print(
            f"VOID: families never compared (every cell failed on BOTH sides, or no tiny copy): {', '.join(void)}; "
            f"fix the setup (a missing dependency?) and rerun ({wall / 60:.1f} min)"
        )
        return 2
    if v.get("verdict") == "VOID":
        print(f"VOID: {v.get('note')} ({wall / 60:.1f} min)")
        return 2
    note = f"; {len(lines)} cell(s) UNTESTED (failed on both sides), see above" if lines else ""
    print(
        f"PASS: {v.get('verdict')} {v.get('note')}{note} ({wall / 60:.1f} min); table: {out / 'after' / 'diff.md'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
