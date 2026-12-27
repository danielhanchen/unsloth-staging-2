#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Install Unsloth Studio from a git ref, optionally switched to a PR and with local diffs applied.

Trees are cloned blobless into one shared cache (<dest>/src/<owner>__<repo>; $SB_CACHE/studio_install on a pool worker).
Each tree is a `git clone --shared` checkout, installed once and reused unless --fresh; its key is repo, SHA, merged PR head,
patch sha256s and mode. --pr-mode merge is GitHub's test merge (open PRs only). --both-sides base: --base REF if given,
else merge-base(ref, PR head) in head mode, the merge ref's first parent in merge mode, --ref otherwise.
Trees are a disposable cache: edits git sees (tracked, untracked non-ignored, staged, stashes, local branches,
tags, reflog) make a rebuild move the tree aside, never delete it; gitignored files (outputs, checkpoints) and
edits made while the installer runs (it writes into the tree itself) are not kept.
job --run-with studio puts the head backend on PYTHONPATH for one side only; A/B scripts use STUDIO_<SIDE>_BACKEND.
Each tree runs install.sh --local (install.ps1 on Windows); check imports the backend without a server.
job (what `cloud_pool.py run --studio` ships) = install + check, then the script with STUDIO_* exported.
Exit codes: 0 ok, 2 git, 3 installer, 4 check, 5 patch conflict, 6 usage. Stdlib only.
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_REPO = "unslothai/unsloth"
DEFAULT_IMPORTS = ("main", "core.inference.diffusion")
VERSION_PKGS = (
    "torch",
    "diffusers",
    "transformers",
    "unsloth",
    "unsloth_zoo",
    "fastapi",
    "accelerate",
)
STAMP = ".studio_install_ok"
BASELINE = (
    ".studio_install_base"  # tree_state before the installer: a failed build's edits show too
)
IDENT = ["-c", "user.name=studio_install", "-c", "user.email=studio_install@localhost"]
# newest first; mirrors cloud_pool.cuda_index
TORCH_TAGS = ("cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118")
CHECK_TIMEOUT_S = int(os.environ.get("STUDIO_INSTALL_CHECK_TIMEOUT_S") or 900)
INSTALL_TIMEOUT_S = int(os.environ.get("STUDIO_INSTALL_TIMEOUT_S") or 5400)
# ~9 GB per tree, one per new main SHA: idle trees are evicted below this much free
MIN_FREE_GB = float(os.environ.get("STUDIO_INSTALL_MIN_FREE_GB") or 40)
PRUNE_IDLE_S = 3600
# install.sh's selectors of what gets installed (torch build, GPU stack, llama.cpp, sources); not retries / ports / logs
INSTALLER_ENV = (
    "UNSLOTH_PYTHON",
    "UNSLOTH_NO_TORCH",
    "UNSLOTH_TORCH_INDEX_URL",
    "UNSLOTH_TORCH_INDEX_FAMILY",
    "UNSLOTH_TORCH_EXTRA",
    "UNSLOTH_PYTORCH_MIRROR",
    "UNSLOTH_TORCH_BACKEND",
    "UNSLOTH_TORCH_UPGRADE",
    "UNSLOTH_ROCM_GFX_ARCH",
    "UNSLOTH_FORCE_ROCM_TORCH",
    "UNSLOTH_FORCE_VULKAN",
    "UNSLOTH_DISABLE_XPU_AUTO",
    "UNSLOTH_LLAMA_CPP_BACKEND",
    "UNSLOTH_LLAMA_CPP_PATH",
    "UNSLOTH_LOCAL_LLAMA_CPP_DIR",
    "UNSLOTH_CI_SOURCE_OVERLAY",
    "UNSLOTH_DESKTOP_BACKEND_VERSION",
    "UNSLOTH_AMD_ROCM_MIRROR",
    "UNSLOTH_THEROCK_MIRROR",
    "UNSLOTH_UV_WHEEL_MIRROR",
)


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def log(msg):
    print(f"studio_install: {msg}", file = sys.stderr, flush = True)


def sh(argv, **kw):
    log("$ " + " ".join(str(a) for a in argv)[:300])
    return subprocess.run([str(a) for a in argv], **kw)


def _cap(argv, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run([str(a) for a in argv], **kw)


@contextlib.contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "a+") as fh:
        try:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
            unlock = lambda: fcntl.flock(fh, fcntl.LOCK_UN)  # noqa: E731
        except ImportError:
            try:
                import msvcrt

                fh.seek(0)
                while True:
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                        break
                    except OSError:
                        time.sleep(1)
                unlock = lambda: (fh.seek(0), msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1))  # noqa: E731
            except ImportError:
                unlock = lambda: None  # noqa: E731
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                unlock()


def cache_ref(ref):
    """Cache name for `ref`: origin/main for main, else a private refs/sr/* name, so gc keeps what jobs read."""
    if ref == "main":
        return "refs/remotes/origin/main"
    # the digest keeps fix/core and fix_core apart (one A/B may ask for both)
    return (
        "refs/sr/"
        + re.sub(r"[^A-Za-z0-9._-]", "_", ref)[:80]
        + "-"
        + hashlib.sha256(ref.encode()).hexdigest()[:12]
    )


def rev(repo, revision, run):
    r = run(
        ["git", "-C", repo, "rev-parse", "--verify", "-q", revision + "^{commit}"],
        capture_output = True,
        text = True,
    )
    return (r.stdout or "").strip() if r.returncode == 0 else ""


def same_rev(full, want):
    return (
        bool(full) and bool(want) and (full == want or (len(want) >= 7 and full.startswith(want)))
    )


def fetch_cache(
    cache_repo,
    url,
    refs,
    run,
    failed = None,
):
    """Fetch `refs` into the blobless cache clone under a lock (failed refs go to `failed`). -> origin/main's SHA, "" if unknown, None if the clone failed."""
    cache_repo = Path(cache_repo)
    with file_lock(str(cache_repo) + ".lock"):
        if not (cache_repo / ".git").exists():
            # filter-source: url is the GitHub repo (install_repo's https URL), never a local path
            r = run(["git", "clone", "--filter=blob:none", "--no-checkout", url, cache_repo])
            if r.returncode:
                return None
            run(["git", "-C", cache_repo, "config", "gc.auto", "0"])
        for ref in refs:
            r = run(
                [
                    "git",
                    "-C",
                    cache_repo,
                    "fetch",
                    "--quiet",
                    "origin",
                    "+%s:%s" % (ref, cache_ref(ref)),
                ]
            )
            if r.returncode and failed is not None:
                failed.append(ref)
        r = run(
            ["git", "-C", cache_repo, "rev-parse", "--verify", "-q", "refs/remotes/origin/main"],
            capture_output = True,
            text = True,
        )
        return (r.stdout or "").strip() if r.returncode == 0 else ""


def checkout_job(cache_repo, job_repo, url, sha, run):
    """This job's own `git clone --shared` checkout of `sha`; origin goes back to GitHub as a promisor. -> True if HEAD is `sha`."""
    job_repo = Path(job_repo)
    if not (job_repo / ".git").exists():
        r = run(["git", "clone", "--quiet", "--shared", "--no-checkout", cache_repo, job_repo])
        if r.returncode:
            return False
    # filter-source: origin is that same GitHub url
    for cmd in (
        ["remote", "set-url", "origin", url],
        ["config", "remote.origin.promisor", "true"],
        ["config", "remote.origin.partialclonefilter", "blob:none"],
    ):
        run(["git", "-C", job_repo] + cmd)
    r = run(["git", "-C", job_repo, "checkout", "--quiet", "--detach", sha])
    return r.returncode == 0 and same_rev(rev(job_repo, "HEAD", run), sha)


def prepare_repo(
    cache_repo,
    job_repo,
    url,
    refs,
    head_sha,
    run = None,
    must_have = (),
    log = log,
    tag = "STUDIO_INSTALL_INFRA",
):
    """This job's own checkout of `head_sha` (fetch_cache + checkout_job), `must_have` revisions verified. -> origin/main's SHA, "" if unknown, 2 on failure."""
    run = run or sh
    main_sha = fetch_cache(cache_repo, url, refs, run)
    if main_sha is None:
        return 2
    if not checkout_job(cache_repo, job_repo, url, head_sha, run):
        log(f"{tag}: HEAD is not {head_sha} after checkout")
        return 2
    for want in must_have:
        if not same_rev(rev(job_repo, want, run), want):
            log(f"{tag}: revision {want} is missing after fetch")
            return 2
    if main_sha:
        run(["git", "-C", job_repo, "update-ref", "refs/remotes/origin/main", main_sha])
    return main_sha


def _is_sha(ref, full = True):
    return bool(re.fullmatch(r"[0-9a-f]{40}" if full else r"[0-9a-f]{7,39}", ref or ""))


def resolve_trees(
    cache_repo,
    url,
    ref,
    pr = None,
    pr_mode = "head",
    base = None,
    both = False,
    run = None,
):
    """Fetch what the request names and resolve it to SHAs: {ref_sha, pr_head_sha, head, base, notes}."""
    run = run or _cap
    refs = ["main"]
    short = []
    for r_ in [ref] + ([base] if base else []):
        if _is_sha(r_, full = False):
            short.append(r_)  # a short SHA cannot be fetched by name: found after main is in
        elif r_ not in refs:
            refs.append(r_)
    if pr:
        refs.append(f"refs/pull/{pr}/head")
        if pr_mode == "merge":
            refs.append(f"refs/pull/{pr}/merge")
    failed = []
    if fetch_cache(cache_repo, url, refs, run, failed) is None:
        raise Fail(2, f"git clone of {url} failed")
    # a failed fetch of a moving ref would resolve to its stale cached value: fail instead
    # main is fetched only to find short SHAs: a mirror / fork without it is fine unless main was asked for
    stale = [
        r_ for r_ in failed if not _is_sha(r_) and (r_ != "main" or ref == "main" or base == "main")
    ]
    if stale:
        raise Fail(2, f"git fetch of {', '.join(stale)} from {url} failed")

    def sha_of(r_):
        if r_ in short:  # an id prefix, else a hex-named branch / tag (never a stale local one)
            got = rev(cache_repo, r_, run)
            if not got.startswith(r_):
                with file_lock(
                    str(cache_repo) + ".lock"
                ):  # a warm cache misses commits pushed since its clone
                    f = run(
                        [
                            "git",
                            "-C",
                            cache_repo,
                            "fetch",
                            "--quiet",
                            "--prune",
                            "origin",
                            "+refs/heads/*:refs/remotes/origin/*",
                            "+refs/tags/*:refs/tags/*",
                        ]
                    )
                got = rev(cache_repo, r_, run)
                if not got.startswith(r_):
                    got = (
                        f.returncode == 0
                        and (
                            rev(cache_repo, "refs/remotes/origin/" + r_, run)
                            or rev(cache_repo, "refs/tags/" + r_, run)
                        )
                        or ""
                    )
        else:
            got = rev(cache_repo, cache_ref(r_), run) or rev(cache_repo, r_, run)
        if not got:
            raise Fail(2, f"cannot resolve {r_!r} in {url} (fetch failed or no such ref)")
        return got

    out = {"ref_sha": sha_of(ref), "pr_head_sha": None, "notes": []}
    head = {"sha": out["ref_sha"], "merge_onto": None}
    if pr:
        out["pr_head_sha"] = sha_of(f"refs/pull/{pr}/head")
        if pr_mode == "head":
            head["sha"] = out["pr_head_sha"]
        elif pr_mode == "merge":
            head["sha"] = sha_of(f"refs/pull/{pr}/merge")
            # a push between the two fetches, or a merge ref GitHub has not regenerated yet, pairs them wrong
            if rev(cache_repo, head["sha"] + "^2", run) != out["pr_head_sha"]:
                raise Fail(
                    2,
                    f"PR #{pr}'s merge ref {head['sha'][:12]} does not merge its head "
                    f"{out['pr_head_sha'][:12]} (a new push, or GitHub is still updating it): retry",
                )
        else:
            head = {"sha": out["ref_sha"], "merge_onto": out["pr_head_sha"]}
    out["head"] = head
    out["base"] = None
    if both:
        if base:
            bsha = sha_of(base)
        elif pr and pr_mode == "head":
            r_ = run(
                ["git", "-C", cache_repo, "merge-base", out["ref_sha"], out["pr_head_sha"]],
                capture_output = True,
                text = True,
            )
            bsha = (r_.stdout or "").strip()
            if r_.returncode or not bsha:
                raise Fail(2, f"no merge base between {ref} and PR #{pr}")
            if bsha == out["pr_head_sha"]:
                out["notes"].append(
                    f"PR #{pr} is already contained in {ref}: merge base == PR head "
                    "(pass --base REF for a meaningful A/B)"
                )
        elif pr and pr_mode == "merge":
            bsha = rev(cache_repo, f"{head['sha']}^1", run)
            if not bsha:
                raise Fail(2, f"no first parent of PR #{pr}'s merge ref {head['sha']}")
        else:
            bsha = out["ref_sha"]
        out["base"] = {"sha": bsha}
    return out


def merge_onto(repo, other, run):
    r = run(
        ["git", *IDENT, "-C", repo, "merge", "--no-ff", "--no-edit", other],
        capture_output = True,
        text = True,
    )
    if r.returncode:
        bad = _cap(["git", "-C", repo, "diff", "--name-only", "--diff-filter=U"]).stdout.split()
        run(["git", "-C", repo, "merge", "--abort"], capture_output = True, text = True)
        raise Fail(
            5, f"merging {other} failed: conflicts in {bad or '?'}: {(r.stdout + r.stderr)[-600:]}"
        )


def _is_mbox(text):
    return text.startswith("From ") and "\nSubject:" in text[:4000]


def _fetch_preimages(
    repo,
    text,
    history = (),
):
    """A blobless tree lacks the old blobs `git apply --3way` merges from, and a patch names them by abbreviated
    id, which a lazy fetch cannot resolve: find each full id in the path's history (trees only) and fetch it.
    -> True when anything was fetched."""
    want, abbrev = [], None
    for line in text.splitlines():
        m = re.match(r"index ([0-9a-f]{4,40})\.\.[0-9a-f]+", line)  # core.abbrev may go down to 4
        if m:
            abbrev = m.group(1)
        elif abbrev and re.match(r'--- "?[a-z]/', line):  # a/ or a mnemonic prefix (i/, w/, c/, o/)
            path = line[4:].rstrip("\t")
            if path.startswith('"'):  # git quotes non-ASCII names, C-style octal escapes
                path = codecs.escape_decode(path[1:-1].encode())[0].decode(
                    "utf-8", "surrogateescape"
                )
            want.append((path[2:], abbrev))
            abbrev = None
        elif line.startswith("diff --git "):
            abbrev = None
    got = False
    for path, ab in want:
        if _cap(["git", "-C", repo, "cat-file", "-e", ab]).returncode == 0:
            continue
        # --ref's history too: a patch made against main names main's blob, which a diverged PR head lacks
        log_ = _cap(
            [
                "git",
                "-C",
                repo,
                "log",
                "-n",
                "2000",
                "--format=",
                "--raw",
                "--no-abbrev",
                "HEAD",
                *history,
                "--",
                path,
            ]
        )
        full = next(
            (
                oid
                for ln in log_.stdout.splitlines()
                if ln.startswith(":")
                for oid in ln.split()[2:4]
                if oid.startswith(ab)
            ),
            None,
        )
        if (
            full and _cap(["git", "-C", repo, "cat-file", "-p", full], text = False).returncode == 0
        ):  # promisor fetch
            got = True
    return got


def apply_patches(
    repo,
    patches,
    run = None,
    history = (),
):
    """Apply each patch in order (mbox: git am --3way, else git apply --3way); a conflict raises Fail(5)."""
    run = run or _cap
    applied = []
    for p in patches:
        p = Path(p).resolve()
        if not p.is_file():
            raise Fail(6, f"--diff {p}: no such file")
        data = p.read_bytes()
        text = data.decode("utf-8", "replace")
        if not text.strip():
            raise Fail(5, f"--diff {p}: empty patch")
        mbox = _is_mbox(text)
        if mbox and _cap(["git", "-C", repo, "diff", "--cached", "--quiet"]).returncode:
            # git apply --3way stages its result and git am refuses a dirty index: commit earlier diffs first
            run(
                [
                    "git",
                    *IDENT,
                    "-C",
                    repo,
                    "commit",
                    "-q",
                    "--no-verify",
                    "-m",
                    "studio_install: earlier --diff patches",
                ],
                capture_output = True,
                text = True,
            )
        _fetch_preimages(
            repo, text, history
        )  # before, not on retry: git apply and git am word the miss apart
        before = _cap(["git", "-C", repo, "write-tree"]).stdout.strip()
        argv = (
            ["git", *IDENT, "-C", repo, "am", "--3way", "--keep-non-patch", str(p)]
            if mbox
            else ["git", "-C", repo, "apply", "--3way", "--whitespace=nowarn", str(p)]
        )
        snap = (
            Path(repo) / ".git" / "studio_install.patch"
        )  # git reads the bytes hashed above, not the path again
        snap.write_bytes(data)
        argv[-1] = str(snap)
        r = run(argv, capture_output = True, text = True)
        # a leading cover letter (git < 2.35 has no --empty): skipped once; any other empty mail is a failure
        first = re.split(r"\nFrom [0-9a-f]{40} ", text, maxsplit = 1)[0]
        if (
            mbox
            and r.returncode
            and re.search(r"^Patch is empty", r.stdout + r.stderr, re.M)
            and re.search(r"^Subject: \[PATCH[^\]]*\b0+/\d+\]", first, re.M)
            and "\ndiff --git " not in first
        ):
            r = run(["git", *IDENT, "-C", repo, "am", "--skip"], capture_output = True, text = True)
        snap.unlink(missing_ok = True)
        if r.returncode:
            bad = _cap(["git", "-C", repo, "diff", "--name-only", "--diff-filter=U"]).stdout.split()
            if mbox:
                run(["git", "-C", repo, "am", "--abort"], capture_output = True, text = True)
            raise Fail(
                5,
                f"patch {p.name} does not apply cleanly"
                f"{' (conflicts in ' + ', '.join(bad) + ')' if bad else ''}: {(r.stdout + r.stderr)[-800:]}",
            )
        # from git, not the patch text: quoted names, spaces, renames and binary hunks all come out right
        after = _cap(["git", "-C", repo, "write-tree"]).stdout.strip()
        d = _cap(
            ["git", "-C", repo, "diff-tree", "-r", "--name-only", "-z", before, after], text = False
        )
        files = (
            sorted(os.fsdecode(x) for x in d.stdout.split(b"\0") if x) if d.returncode == 0 else []
        )
        applied.append(
            {
                "file": str(p),
                "name": p.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "method": "git am --3way" if mbox else "git apply --3way",
                "files": files,
            }
        )
        log(f"applied {p.name} ({len(files)} file(s))")
    return applied


def venv_python(home):
    home = Path(home)
    win = home / "unsloth_studio" / "Scripts" / "python.exe"
    nix = home / "unsloth_studio" / "bin" / "python"
    return win if (os.name == "nt" or win.exists()) and not nix.exists() else nix


def torch_index():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        text = _cap([exe], timeout = 30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text or "")
    if not m:
        return None
    drv = (int(m.group(1)), int(m.group(2)))
    for tag in TORCH_TAGS:
        if drv >= (int(tag[2:4]), int(tag[4:])):
            return "https://download.pytorch.org/whl/" + tag
    return "https://download.pytorch.org/whl/cu118"


def _descendants(pid):
    """Every live descendant of `pid` (Linux /proc; elsewhere none)."""
    kids = {}
    for d in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if d.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                with open(f"/proc/{d}/stat") as fh:
                    kids.setdefault(int(fh.read().rsplit(")", 1)[1].split()[1]), []).append(int(d))
    out, todo = [], [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _stream(argv, cwd, env, logf, prefix, timeout):
    """Run `argv` with output to `logf` (kept after a failure) and stderr (a silent cell trips the idle watchdog).
    The deadline holds even when an orphaned child keeps the pipe open: the reader is a thread, never awaited past it."""
    import threading

    log("$ " + " ".join(str(a) for a in argv)[:300])
    deadline = time.time() + timeout
    with open(logf, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(
            [str(a) for a in argv],
            cwd = str(cwd),
            env = env,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            errors = "replace",
        )

        def read():
            with contextlib.suppress(
                ValueError, OSError
            ):  # fh closed under a reader still held by an orphan
                for line in p.stdout:
                    fh.write(line)
                    sys.stderr.write(f"{prefix}{line}")

        reader = threading.Thread(target = read, daemon = True)
        reader.start()
        try:
            rc = p.wait(timeout = max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            rc = None
        reader.join(max(0.0, deadline - time.time()))
        fired = rc is None or reader.is_alive()
        if fired:
            # the whole tree (uv / pip hold the pipe open), but in our process group: a pool timeout that
            # kills this wrapper's group must take the installer with it
            for pid in [p.pid] + _descendants(p.pid):
                with contextlib.suppress(OSError):
                    os.kill(pid, 9)
            rc = p.wait()
            reader.join(5)
            fh.write(f"\nstudio_install: timeout after {timeout}s\n")
    return (
        (rc or 124) if fired else rc
    )  # a fired timeout fails, even when the installer then exits 0


def run_installer(
    src,
    home,
    uv_cache,
    logf,
    label,
    no_installer = False,
    python = None,
):
    src, home = Path(src), Path(home)
    home.mkdir(parents = True, exist_ok = True)
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(home), UV_CACHE_DIR = str(uv_cache))
    env.pop("STUDIO_HOME", None)  # install.sh's second home override must not redirect this tree
    env.setdefault("UNSLOTH_SKIP_AUTOSTART", "1")
    prefix = f"[install {label}] "
    if not no_installer:
        if os.name == "nt":
            argv = [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                src / "install.ps1",
                "--local",
            ]
        else:
            argv = ["bash", src / "install.sh", "--local"]
        if python:
            argv += ["--python", python]
        rc = _stream(argv, src, env, logf, prefix, INSTALL_TIMEOUT_S)
        if rc:
            raise Fail(3, f"Studio installer exit {rc} for {label}; log {logf}")
        return "install.sh --local" if os.name != "nt" else "install.ps1 --local"
    # install.sh picks the torch index itself (GPU arch caps included); here: its precedence, URL > family > driver
    fam = env.get("UNSLOTH_TORCH_INDEX_FAMILY")
    idx = env.get("UNSLOTH_TORCH_INDEX_URL") or (
        (env.get("UNSLOTH_PYTORCH_MIRROR") or "https://download.pytorch.org/whl").rstrip("/")
        + "/"
        + fam
        if fam
        else torch_index()
    )
    venv = home / "unsloth_studio"
    uv = shutil.which("uv")
    if uv:
        steps = [[uv, "venv", "--seed", venv, "--python", python or "3.12"]]
        vpy = venv_python(home)
        pip = [uv, "pip", "install", "--python", vpy]
    else:
        base_py = python or sys.executable
        if re.fullmatch(r"\d+\.\d+", base_py):  # a version, as uv takes it: find that interpreter
            here = "%d.%d" % sys.version_info[:2]
            base_py = sys.executable if base_py == here else shutil.which(f"python{base_py}")
            if not base_py:
                raise Fail(
                    3, f"--python {python}: no python{python} on PATH and no uv to fetch one"
                )
        steps = [[base_py, "-m", "venv", venv]]
        vpy = venv_python(home)
        pip = [vpy, "-m", "pip", "install"]
    # the driver's CUDA index alone: with PyPI beside it a newer CUDA build than the driver runs could win
    steps.append(pip + (["--index-url", idx] if idx else []) + ["torch", "torchvision"])
    zoo = os.environ.get("UNSLOTH_ZOO_REF") or "main"
    steps.append(
        pip + ["-e", src, f"unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo@{zoo}"]
    )
    req = src / "studio" / "backend" / "requirements"
    for name in ("base.txt", "studio.txt", "diffusers-pin.txt"):
        if (req / name).is_file():
            steps.append(pip + ["-r", req / name])
    for i, argv in enumerate(steps):
        rc = _stream(argv, src, env, f"{logf}.{i}", prefix, INSTALL_TIMEOUT_S)
        with (
            contextlib.suppress(OSError),
            open(logf, "ab") as out,
            open(f"{logf}.{i}", "rb") as part,
        ):
            out.write(part.read())  # install_log names one file in both modes
        if rc:
            raise Fail(3, f"--no-installer step {i} exit {rc} for {label}; log {logf}.{i}")
    return "requirements (--no-installer)"


VERSIONS_SRC = r"""
import json, sys, importlib.metadata as md
out = {"python": sys.version.split()[0]}
for name in sys.argv[1:]:
    try:
        out[name] = md.version(name.replace("_", "-"))
    except md.PackageNotFoundError:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
print(json.dumps(out))
"""


# direct_url.json carries a git install's commit: a same-version reinstall from another commit shows
DISTS_SRC = (
    "import importlib.metadata as m; print(sorted({(d.metadata['Name'] or '', d.version, "
    "d.read_text('direct_url.json') or '') for d in m.distributions()}))"
)


def _venv_state(py):
    """sha256 of the venv's installed distributions: a job that pip-installed into a cached venv shows."""
    try:
        r = _cap([py, "-c", DISTS_SRC], timeout = 120)
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(r.stdout.encode()).hexdigest() if r.returncode == 0 else None


def versions(py):
    try:
        r = _cap([py, "-c", VERSIONS_SRC, *VERSION_PKGS], timeout = 120)
        return (
            json.loads(r.stdout.strip().splitlines()[-1])
            if r.returncode == 0
            else {"error": r.stderr[-300:]}
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def tree_key(repo, sha, merge_with, patches, mode):
    h = hashlib.sha256(
        json.dumps([repo, sha, merge_with, [p["sha256"] for p in patches], mode]).encode()
    )
    return f"{sha[:10]}-{h.hexdigest()[:10]}"


def _patch_meta(paths):
    out = []
    for p in paths:
        p = Path(p).resolve()
        if not p.is_file():
            raise Fail(6, f"--diff {p}: no such file")
        out.append({"sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return out


_LEASES = {}


def _lease(
    tdir,
    exclusive = False,
    suffix = ".use",
):
    """A flock on <tdir>.use: shared while a job uses the tree (held to process exit), exclusive (non-blocking)
    to delete it. -> the open file, or None when another job holds it (or no fcntl: Windows, best effort)."""
    try:
        import fcntl
    except ImportError:
        return open(os.devnull)
    try:
        fh = open(str(tdir) + suffix, "a+")
    except OSError:  # the tree's directory is gone (evicted): nothing to hold
        return None
    try:
        fcntl.flock(fh, (fcntl.LOCK_EX | fcntl.LOCK_NB) if exclusive else fcntl.LOCK_SH)
    except OSError:
        fh.close()
        return None
    return fh


def _tree_state(src):
    """sha256 of HEAD, the tracked changes against it and every untracked, non-ignored file: a job that
    edited or added to the shared tree shows. Bytes throughout (a patch may carry any encoding)."""
    h = hashlib.sha256(rev(src, "HEAD", _cap).encode() + b"\0")
    refs = _cap(
        [
            "git",
            "-C",
            src,
            "for-each-ref",
            "--format=%(refname) %(objectname)",
            "refs/heads",
            "refs/stash",
            "refs/tags",
        ],
        text = False,
    )  # a stash or a local commit holds work the diff no longer shows
    h.update((refs.stdout if refs.returncode == 0 else b"?") + b"\0")
    for argv in (
        ["reflog", "--format=%H", "HEAD"],  # a commit left only in the reflog
        ["worktree", "list", "--porcelain"],
    ):  # a linked worktree shares this .git
        r = _cap(["git", "-C", src, *argv], text = False)
        h.update((r.stdout if r.returncode == 0 else b"?") + b"\0")
    for argv in (
        ["diff", "HEAD", "--binary"],
        ["diff", "--cached", "HEAD", "--binary"],
    ):  # staged-only edits too
        d = _cap(["git", "-C", src, *argv], text = False)
        h.update((d.stdout if d.returncode == 0 else b"?") + b"\0")
    u = _cap(["git", "-C", src, "ls-files", "--others", "--exclude-standard", "-z"], text = False)
    for rel in sorted(x for x in (u.stdout if u.returncode == 0 else b"?").split(b"\0") if x):
        h.update(b"\0" + rel + b"\0")
        with contextlib.suppress(OSError):
            h.update(hashlib.sha256((Path(src) / os.fsdecode(rel)).read_bytes()).digest())
    return h.hexdigest()


def prune_trees(
    root,
    keep,
    min_free_gb = None,
    idle_s = PRUNE_IDLE_S,
):
    """Delete trees idle for `idle_s` (a co-tenant job may be running in one), least recently used first, never `keep`, until `min_free_gb` is free. -> names removed."""
    min_free_gb = MIN_FREE_GB if min_free_gb is None else min_free_gb
    trees = Path(root) / "trees"
    if not trees.is_dir() or os.name == "nt":  # no flock leases there: never delete
        return []
    free = lambda: shutil.disk_usage(trees).free / 2**30  # noqa: E731
    now, cands = time.time(), []
    for d in trees.iterdir():
        if not d.is_dir() or d.name in keep or ".edited-" in d.name:
            continue
        try:
            mtime = (d / STAMP).stat().st_mtime
        except OSError:  # never installed, or another pruner just removed it
            continue
        if now - mtime > idle_s:
            cands.append((mtime, d))
    removed = []
    for _, d in sorted(cands):
        if free() >= min_free_gb:
            break
        # non-blocking on both locks: the caller holds its own tree's build lock (two pruners must not deadlock)
        build = _lease(d, exclusive = True, suffix = ".lock")
        if build is None:
            continue
        with build:
            use = _lease(d, exclusive = True)
            if use is None:
                continue  # a running job still uses it
            with use:
                if (d / STAMP).is_file() and time.time() - (d / STAMP).stat().st_mtime > idle_s:
                    if _edited(d):
                        continue  # edited in place, or its record is unreadable: not ours to delete
                    shutil.rmtree(d, ignore_errors = True)
                    removed.append(d.name)
                    log(f"pruned idle tree {d.name} (under {min_free_gb:.0f} GB free)")
    return removed


def _edited(tdir):
    """The tree changed after we built it (tree_state moved), or its record is unreadable (unknown = edited)."""
    for name in (STAMP, BASELINE):
        f = Path(tdir) / name
        if f.is_file():
            try:
                want = json.loads(f.read_text())["tree_state"]
            except (OSError, ValueError, KeyError, TypeError):
                return True
            return want != _tree_state(Path(tdir) / "src")
    return (
        Path(tdir) / "src" / ".git"
    ).exists()  # a checkout but no record (killed before it): unknown = edited


def _write_atomic(path, text):
    tmp = Path(f"{path}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def build_side(
    label,
    root,
    cache_repo,
    url,
    repo,
    sha,
    merge_with,
    patches,
    uv_cache,
    no_installer,
    python,
    fresh = False,
    history = (),
):
    """Check out, patch and install one tree under <root>/trees/<key>/, or reuse the same key's install. -> side summary."""
    mode = ("requirements" if no_installer else "installer") + (f":{python}" if python else "")
    mode += ":zoo=" + (os.environ.get("UNSLOTH_ZOO_REF") or "main")  # both installers read it
    for var in INSTALLER_ENV:  # install.sh reads these too
        if os.environ.get(var):
            mode += f":{var}={os.environ[var]}"
    meta = _patch_meta(patches)
    key = tree_key(repo, sha, merge_with, meta, mode)
    tdir = Path(root) / "trees" / key
    src, home = tdir / "src", tdir / "home"
    t0 = time.time()
    with file_lock(str(tdir) + ".lock"):
        stamp = tdir / STAMP
        py = venv_python(home)
        edited = False
        if key in _LEASES:  # this run's other side is the same tree
            fresh = False
        if fresh:
            log(f"{label}: --fresh: rebuilding {tdir}")
        elif stamp.is_file() and py.exists() and _cap([py, "-c", "pass"]).returncode == 0:
            try:
                side = json.loads(stamp.read_text())
            except ValueError:
                side = {"tree_state": "unreadable"}  # kept aside below, never trusted or deleted
            same_src = side.get("tree_state") in (None, _tree_state(src)) and side.get(
                "src"
            ) == str(src)  # not a copy
            if same_src and side.get("venv_state") not in (None, _venv_state(py)):
                log(
                    f"{label}: a job changed the packages in {home}: rebuilding"
                )  # src unedited: safe to delete
            elif same_src:
                os.utime(stamp)  # last use, for prune_trees
                if key not in _LEASES:
                    _LEASES[key] = _lease(tdir)
                # request-specific fields come from this request, not the one that built the tree
                for meta, pth in zip(side.get("patches") or [], patches):
                    meta.update(file = str(Path(pth).resolve()), name = Path(pth).name)
                side.update(label = label, reused = True, install_s = 0.0)
                log(f"{label}: reusing installed tree {tdir}")
                return side
            else:
                edited = True
        if tdir.exists():
            use = _lease(tdir, exclusive = True)
            if use is None:
                raise Fail(
                    6,
                    f"{label}: {tdir} needs a rebuild but another running job uses it; retry when it ends",
                )
            with use:
                if edited or _edited(tdir):  # someone's edits: kept aside, never deleted
                    aside = Path(f"{tdir}.edited-{int(time.time())}")
                    tdir.rename(aside)
                    _cap(
                        ["git", "-C", aside / "src", "worktree", "repair"]
                    )  # linked worktrees follow the move
                    log(
                        f"{label}: {src} was edited after its install: moved to {aside}, rebuilding"
                    )
                else:
                    shutil.rmtree(tdir, ignore_errors = True)
        prune_trees(root, keep = {key})
        tdir.mkdir(parents = True)
        try:
            if not checkout_job(cache_repo, src, url, sha, _cap):
                raise Fail(2, f"{label}: checkout of {sha} failed")
            if merge_with:
                merge_onto(src, merge_with, _cap)
            applied = apply_patches(src, patches, history = history) if patches else []
            if [p["sha256"] for p in applied] != [m["sha256"] for m in meta]:
                raise Fail(5, f"{label}: a --diff file changed during the install; rerun")
        finally:  # a failed checkout / merge / patch too: later edits to it show
            if (src / ".git").exists():
                _write_atomic(tdir / BASELINE, json.dumps({"tree_state": _tree_state(src)}))
        installer = run_installer(
            src, home, uv_cache, tdir / "install.log", label, no_installer, python
        )
        py = venv_python(home)
        if not py.exists():
            raise Fail(3, f"{label}: installer finished but {py} does not exist")
        side = {
            "label": label,
            "sha": sha,
            "tree_sha": rev(src, "HEAD", _cap),
            "merged": merge_with,
            "patches": applied,
            "src": str(src),
            "home": str(home),
            "python": str(py),
            "backend": str(src / "studio" / "backend"),
            "installer": installer,
            "key": key,
            "install_log": str(tdir / "install.log"),
            "versions": versions(py),
            "install_s": round(time.time() - t0, 1),
            "tree_state": _tree_state(src),
            "venv_state": _venv_state(py),
        }
        _write_atomic(stamp, json.dumps(side, indent = 1))
        _LEASES[key] = _lease(tdir)
        side["reused"] = False
        return side


def default_root():
    if os.environ.get("SB_CACHE"):
        return Path(os.environ["SB_CACHE"]) / "studio_install"
    return Path.cwd() / "studio_install"


@contextlib.contextmanager
def heartbeat(every_s = None):
    """Print a STUDIO_HB line every `every_s` s while the body runs: Colab kills a cell that is silent for 30 min."""
    import threading

    every_s = float(
        every_s if every_s is not None else os.environ.get("STUDIO_INSTALL_HEARTBEAT_S") or 60
    )
    stop = threading.Event()
    t0 = time.time()

    def beat():
        while not stop.wait(every_s):
            print(
                f"STUDIO_HB {int(time.time() - t0)}s", file = sys.stderr, flush = True
            )  # stdout carries the JSON

    if every_s > 0:
        threading.Thread(target = beat, daemon = True).start()
    try:
        yield
    finally:
        stop.set()


ZOO_URL = "https://github.com/unslothai/unsloth-zoo"


def _zoo_sha(ref):
    """unsloth-zoo `ref` as a commit SHA (None when it cannot be resolved): A/B sides share one zoo commit."""
    if _is_sha(ref):
        return ref
    try:
        r = _cap(
            [
                "git",
                "ls-remote",
                ZOO_URL,
                f"refs/heads/{ref}",
                f"refs/tags/{ref}^{{}}",
                f"refs/tags/{ref}",
            ],
            timeout = 60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    shas = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if len(ln.split()) == 2}
    return next(
        (
            shas[k]
            for k in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}")
            if k in shas
        ),
        None,
    )


def _installer_reads_zoo_ref(no_installer):
    return (
        no_installer or os.name != "nt"
    )  # install.ps1 installs zoo's default branch whatever is set


def install(a):
    with heartbeat():
        ref = os.environ.get("UNSLOTH_ZOO_REF") or "main"
        sha = _zoo_sha(ref) if _installer_reads_zoo_ref(a.no_installer) else None
        if sha is None:
            log(
                f"NOTE: unsloth-zoo {ref} is not pinned to a commit (unresolvable, or install.ps1 ignores it)"
            )
        old = os.environ.get("UNSLOTH_ZOO_REF")
        os.environ["UNSLOTH_ZOO_REF"] = (
            sha or ref
        )  # both installers read it; the tree key includes it
        try:
            out = _install(a)
        finally:
            if old is None:
                os.environ.pop("UNSLOTH_ZOO_REF", None)
            else:
                os.environ["UNSLOTH_ZOO_REF"] = old
        out["zoo"] = {"ref": ref, "sha": sha}
        return out


def _install(a):
    t0 = time.time()
    for fh in _LEASES.values():  # one install per run: drop an earlier call's leases
        if fh:
            fh.close()
    _LEASES.clear()
    root = Path(a.dest).resolve() if a.dest else default_root()
    root.mkdir(parents = True, exist_ok = True)
    url = a.url or f"https://github.com/{a.repo}.git"
    cache_repo = (
        root
        / "src"
        / (
            a.repo.replace("/", "__")
            + ("__" + hashlib.sha256(url.encode()).hexdigest()[:8] if a.url else "")
        )
    )
    uv_cache = Path(a.uv_cache or os.environ.get("UV_CACHE_DIR") or root / "uv_cache").resolve()
    uv_cache.mkdir(parents = True, exist_ok = True)
    if a.pr_mode != "head" and not a.pr:
        raise Fail(6, "--pr-mode needs --pr")
    t = resolve_trees(cache_repo, url, a.ref, a.pr, a.pr_mode, a.base, a.both_sides)
    out = {
        "repo": a.repo,
        "url": url,
        "ref": a.ref,
        "ref_sha": t["ref_sha"],
        "pr": a.pr,
        "pr_mode": a.pr_mode if a.pr else None,
        "pr_head_sha": t["pr_head_sha"],
        "root": str(root),
        "uv_cache": str(uv_cache),
        "notes": t["notes"],
        "sides": {},
    }
    for n in t["notes"]:
        log("NOTE: " + n)
    if t["base"]:
        out["sides"]["base"] = build_side(
            "base",
            root,
            cache_repo,
            url,
            a.repo,
            t["base"]["sha"],
            None,
            [],
            uv_cache,
            a.no_installer,
            a.python,
            a.fresh,
        )
    out["sides"]["head"] = build_side(
        "head",
        root,
        cache_repo,
        url,
        a.repo,
        t["head"]["sha"],
        t["head"]["merge_onto"],
        a.diff or [],
        uv_cache,
        a.no_installer,
        a.python,
        a.fresh,
        history = [x for x in (t["ref_sha"], (t["base"] or {}).get("sha")) if x],
    )
    head = out["sides"]["head"]
    out.update(
        python = head["python"],
        backend = head["backend"],
        head_sha = head["sha"],
        base_sha = (out["sides"].get("base") or {}).get("sha"),
        seconds = round(time.time() - t0, 1),
    )
    return out


CHECK_SRC = r"""
import importlib, json, sys, time, traceback
mods = sys.argv[1:]
out = {"imports": {}, "ok": True}
for m in mods:
    t0 = time.time()
    try:
        importlib.import_module(m)
        out["imports"][m] = {"ok": True, "s": round(time.time() - t0, 2)}
    except BaseException as e:
        out["ok"] = False
        out["imports"][m] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e),
                             "tb": traceback.format_exc()[-1500:]}
try:
    import torch
    out["cuda"] = bool(torch.cuda.is_available())
    out["device"] = torch.cuda.get_device_name(0) if out["cuda"] else None
except BaseException as e:
    out["cuda"] = None
    out["torch_error"] = "%s: %s" % (type(e).__name__, e)
print("STUDIO_CHECK_JSON " + json.dumps(out))
"""


def check_side(python, backend, home, imports):
    # absolute before cwd moves to the backend; abspath, not resolve: the venv python is a symlink
    python, backend = os.path.abspath(python), Path(os.path.abspath(backend))
    home = os.path.abspath(home) if home else home
    if not Path(python).exists():
        return {"ok": False, "error": f"{python} does not exist"}
    if not backend.is_dir():
        return {"ok": False, "error": f"{backend} is not a directory"}
    env = dict(
        os.environ,
        PYTHONPATH = os.pathsep.join(
            [str(backend)] + [x for x in [os.environ.get("PYTHONPATH")] if x]
        ),
    )
    if home:
        env["UNSLOTH_STUDIO_HOME"] = str(home)
    env.pop("STUDIO_HOME", None)
    t0 = time.time()
    try:
        r = _cap(
            [python, "-c", CHECK_SRC, *imports], cwd = str(backend), env = env, timeout = CHECK_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"import check timed out after {CHECK_TIMEOUT_S}s"}
    except OSError as e:
        return {"ok": False, "error": f"cannot run {python}: {e}"}
    line = next(
        (x for x in reversed(r.stdout.splitlines()) if x.startswith("STUDIO_CHECK_JSON ")), None
    )
    if line is None:
        return {"ok": False, "error": f"check exit {r.returncode}: {(r.stdout + r.stderr)[-1500:]}"}
    res = json.loads(line.split(" ", 1)[1])
    if r.returncode:  # imports fine, then a crash at shutdown: still a failure
        res.update(
            ok = False, error = f"check exit {r.returncode} after the imports: {r.stderr[-1500:]}"
        )
    res["seconds"] = round(time.time() - t0, 1)
    res["versions"] = versions(python)
    return res


def check(
    summary = None,
    python = None,
    backend = None,
    home = None,
    imports = DEFAULT_IMPORTS,
):
    sides = {}
    if summary is not None:
        if not isinstance(summary.get("sides"), dict) or "head" not in summary["sides"]:
            return {
                "ok": False,
                "imports": list(imports),
                "sides": {},
                "error": "the summary has no sides.head: not a studio_install.py install summary",
            }
        for name, s in summary["sides"].items():
            if s.get("key") and s.get(
                "src"
            ):  # leased while checking: no --fresh / prune deletes it under us
                tdir = Path(s["src"]).parent
                with file_lock(
                    str(tdir) + ".lock"
                ):  # never a tree mid-rebuild, nor one whose rebuild failed
                    try:
                        ok = json.loads((tdir / STAMP).read_text()).get("key") == s["key"]
                    except (OSError, ValueError, AttributeError):
                        ok = False
                    if ok:
                        _LEASES.setdefault(s["key"], _lease(tdir))
                if not ok:
                    sides[name] = {
                        "ok": False,
                        "error": f"{tdir} has no install stamp for {s['key']}: reinstall",
                    }
                    continue
            sides[name] = check_side(s["python"], s["backend"], s.get("home"), imports)
    else:
        sides["head"] = check_side(python, backend, home, imports)
    return {
        "ok": all(s.get("ok") for s in sides.values()),
        "imports": list(imports),
        "sides": sides,
    }


def job_env(summary, summary_path = None):
    env = {}

    def put(prefix, s):
        env.update(
            {
                f"{prefix}PYTHON": s["python"],
                f"{prefix}BACKEND": s["backend"],
                f"{prefix}SRC": s["src"],
                f"{prefix}INSTALL_HOME": s["home"],
                f"{prefix}SHA": s["sha"],
            }
        )

    put("STUDIO_", summary["sides"]["head"])
    if "base" in summary["sides"]:
        put("STUDIO_HEAD_", summary["sides"]["head"])
        put("STUDIO_BASE_", summary["sides"]["base"])
    if summary_path:
        env["STUDIO_SUMMARY"] = str(summary_path)
    return env


def _imports_of(a):
    mods = [] if a.no_default_imports else list(DEFAULT_IMPORTS)
    return mods + [m for m in (a.imports or []) if m not in mods]


def _resolve_diffs(a, here):
    """Shipped next to studio_install.py on a pool worker: a bare name resolves there when the cwd lacks it."""
    out = []
    for d in a.diff or []:
        p = Path(d)
        if not p.is_file() and p.name == d and (here / p.name).is_file():  # a bare name only
            p = here / p.name
        out.append(str(p))
    a.diff = out


POOL_HOOK = ("sb_torch_peak.py", "zz_sb_torch_peak.pth")  # cloud_pool.install_torch_hook's pair


def carry_pool_hook(studio_python):
    """Copy the pool's torch hook (shared-card memory cap + allocator peak; env-gated, inert elsewhere) from
    the job venv into the Studio venv: GPU work there must stay inside the job's booking too. -> copied?"""
    src = next((Path(d) for d in sys.path if d and (Path(d) / POOL_HOOK[0]).is_file()), None)
    if src is None:
        return False
    venv = Path(os.path.abspath(studio_python)).parent.parent
    sps = list(venv.glob("lib/python*/site-packages")) + [
        p for p in [venv / "Lib" / "site-packages"] if p.is_dir()
    ]
    for sp in sps:
        for name in POOL_HOOK:  # module before .pth; atomic, so a starting interpreter never
            if not (
                src / name
            ).is_file():  # reads a truncated hook (a co-tenant may share this venv)
                continue
            data = (src / name).read_bytes()
            with contextlib.suppress(OSError):
                if (sp / name).read_bytes() == data:
                    continue
            tmp = sp / f".{name}.{os.getpid()}.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, sp / name)
    return bool(sps)


BACKEND_FIRST = (
    "import os, runpy, sys\n"
    "backend, script = sys.argv[1], sys.argv[2]\n"
    "sys.argv = sys.argv[2:]\n"
    "sys.path[:1] = [backend, os.path.dirname(os.path.abspath(script))]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


def run_job(a):
    here = Path(__file__).resolve().parent
    _resolve_diffs(a, here)
    cmd = list(a.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise Fail(6, "job: name the script to run after --")
    script = Path(cmd[0])
    if (
        not script.is_file() and script.name == cmd[0] and (here / script.name).is_file()
    ):  # a bare name only
        script = here / script.name
    if not script.is_file():
        raise Fail(6, f"job: script {cmd[0]} does not exist")
    print("STUDIO_SETUP_BEGIN", flush = True)
    t0 = time.time()
    summary = install(a)
    out = Path(a.json_out or (Path.cwd() / "studio_install.json"))
    for side in summary["sides"].values():  # before the check too: its imports may touch the GPU
        carry_pool_hook(side["python"])
    chk = check(summary, imports = _imports_of(a))
    summary["check"] = chk
    summary["setup_s"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(summary, indent = 1))
    print("STUDIO_INSTALL_JSON " + json.dumps(summary), flush = True)
    if not chk["ok"]:
        raise Fail(
            4,
            "Studio import check failed: "
            + json.dumps(
                {
                    k: {
                        m: r.get("error")
                        for m, r in (v.get("imports") or {}).items()
                        if not r.get("ok")
                    }
                    or v.get("error")
                    for k, v in chk["sides"].items()
                    if not v.get("ok")
                }
            )[:1500],
        )
    print(f"STUDIO_SETUP_OK {summary['setup_s']}s", flush = True)
    env = dict(os.environ, **job_env(summary, out.resolve()))
    py = summary["python"] if a.run_with == "studio" else sys.executable
    if a.run_with == "studio":  # children (`python`, console scripts) in the Studio venv too
        vbin = os.path.dirname(os.path.abspath(py))
        env.update(PATH = vbin + os.pathsep + env.get("PATH", ""), VIRTUAL_ENV = os.path.dirname(vbin))
        if "base" not in summary["sides"]:  # A/B: none, so a base child never imports the head tree
            env["PYTHONPATH"] = os.pathsep.join(
                x for x in (summary["backend"], env.get("PYTHONPATH")) if x
            )
    log(
        f"running {script.name} with {'the Studio venv' if a.run_with == 'studio' else 'the job'} python"
    )
    if a.run_with == "studio" and "base" not in summary["sides"]:
        # backend first, then the script's dir: the job imports what the check imported, helpers still resolve
        return subprocess.run(
            [py, "-u", "-c", BACKEND_FIRST, summary["backend"], str(script), *cmd[1:]], env = env
        ).returncode
    return subprocess.run([py, "-u", str(script), *cmd[1:]], env = env).returncode


def _pr_number(v):
    n = int(v)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"invalid PR number {v!r}: must be positive")
    return n


def _install_args(p):
    p.add_argument("--ref", default = "main", help = "branch, tag or SHA to start from (default main)")
    p.add_argument(
        "--repo", default = DEFAULT_REPO, help = "owner/name on GitHub (default unslothai/unsloth)"
    )
    p.add_argument(
        "--url", help = "clone URL instead of https://github.com/<repo>.git (tests, mirrors)"
    )
    p.add_argument("--pr", type = _pr_number, help = "switch to this PR (refs/pull/N/head)")
    p.add_argument(
        "--pr-mode",
        choices = ("head", "merge", "onto"),
        default = "head",
        help = "head: the PR head; merge: refs/pull/N/merge; onto: the PR merged into --ref here",
    )
    p.add_argument(
        "--base", help = "--both-sides base revision (default: merge base, see the module doc)"
    )
    p.add_argument(
        "--diff",
        action = "append",
        metavar = "FILE",
        help = "git diff / format-patch file for the head tree (repeatable)",
    )
    p.add_argument("--both-sides", action = "store_true", help = "also install the base tree, for A/B")
    p.add_argument(
        "--dest",
        help = "root for the object cache, trees and homes (default $SB_CACHE/studio_install or ./studio_install)",
    )
    p.add_argument(
        "--uv-cache",
        help = "uv cache shared by every install (default $UV_CACHE_DIR or <dest>/uv_cache)",
    )
    p.add_argument(
        "--no-installer",
        action = "store_true",
        help = "venv from the requirements files, not install.sh",
    )
    p.add_argument(
        "--python", help = "python version / path for the Studio venv (passed to the installer)"
    )
    p.add_argument("--json-out", help = "also write the JSON summary here")
    p.add_argument(
        "--fresh",
        action = "store_true",
        help = "rebuild the trees even when an identical install is cached",
    )


def main(argv = None):
    p = argparse.ArgumentParser(
        description = __doc__.split("\n\n")[0],
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog = __doc__.split("\n\n", 2)[-1],
    )
    sub = p.add_subparsers(dest = "cmd_name", required = True)
    pi = sub.add_parser("install", help = "clone, switch, patch and install Studio")
    _install_args(pi)
    pc = sub.add_parser(
        "check", help = "import the Studio backend from an installed venv (no server)"
    )
    pc.add_argument("--summary", help = "an install JSON summary: checks every side in it")
    pc.add_argument(
        "--python", help = "venv python (without --summary; default <home>/unsloth_studio/bin/python)"
    )
    pc.add_argument("--home", help = "UNSLOTH_STUDIO_HOME of the install")
    pc.add_argument("--backend", help = "studio/backend directory of the tree")
    pc.add_argument("--json-out")
    for q in (pc,):
        q.add_argument(
            "--import",
            dest = "imports",
            action = "append",
            metavar = "MOD",
            help = "extra module to import (repeatable)",
        )
        q.add_argument(
            "--no-default-imports",
            action = "store_true",
            help = f"skip the defaults {', '.join(DEFAULT_IMPORTS)}",
        )
    pj = sub.add_parser("job", help = "install + check, then run a script with STUDIO_* exported")
    _install_args(pj)
    pj.add_argument("--import", dest = "imports", action = "append", metavar = "MOD")
    pj.add_argument("--no-default-imports", action = "store_true")
    pj.add_argument(
        "--run-with",
        choices = ("job", "studio"),
        default = "job",
        help = "python for the script: the job's (default) or the head Studio venv's",
    )
    pj.add_argument("cmd", nargs = argparse.REMAINDER, help = "-- script.py [args]")
    a = p.parse_args(argv)
    try:
        if a.cmd_name == "install":
            res = install(a)
            text = json.dumps(res, indent = 1)
            if a.json_out:
                Path(a.json_out).write_text(text)
            print(text)
            return 0
        if a.cmd_name == "check":
            if a.summary:
                res = check(json.loads(Path(a.summary).read_text()), imports = _imports_of(a))
            else:
                if not a.backend or not (a.python or a.home):
                    raise Fail(6, "check: --summary, or --backend with --python / --home")
                res = check(
                    python = a.python or str(venv_python(a.home)),
                    backend = a.backend,
                    home = a.home,
                    imports = _imports_of(a),
                )
            text = json.dumps(res, indent = 1)
            if a.json_out:
                Path(a.json_out).write_text(text)
            print(text)
            return 0 if res["ok"] else 4
        return run_job(a)
    except Fail as e:
        log(f"FAILED ({e.code}): {e}")
        print(f"STUDIO_INSTALL_FAILED code={e.code} {e}", flush = True)
        return e.code


if __name__ == "__main__":
    raise SystemExit(main())
