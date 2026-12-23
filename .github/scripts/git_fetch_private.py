# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Race-free `git fetch` for a clone (or its worktrees) shared by concurrent tools.

`git fetch origin main <sha>` in a shared clone writes two shared things: the opportunistic
update of `refs/remotes/origin/main` (the configured refmap applied to a command-line branch) and
`FETCH_HEAD`. Two switchboard runs doing it at once lose the ref transaction: `error: cannot lock
ref 'refs/remotes/origin/main': is at X but expected Y`, and the run dies.

fetch_shas() fetches every source into a ref private to this call (`refs/private-fetch/<id>/<i>`),
with `--refmap=` (no opportunistic remote-tracking update), `--no-tags` (a refspec with a
destination turns on tag auto-following, which would write shared refs/tags/*; the plain
`git fetch origin main` it replaces never did) and `--no-write-fetch-head`, reads the
SHAs from those refs and deletes them. Nothing shared is written except objects, which git writes
safely in parallel. A residual lock error (a shallow-file or packed-refs lock under `gc --auto`)
is retried a bounded number of times.

    from git_fetch_private import fetch_shas, branch
    base, head = fetch_shas(repo, "origin", [branch("main"), head_sha])
"""

from __future__ import annotations

import os
import random
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional, Sequence, Union

NAMESPACE = "refs/private-fetch"
# The last one: a push landing on the remote during the fetch, about 1 in 2000 under a stress test with git 2.43 and 2.98 alike.
LOCK_MARKERS = (
    "cannot lock ref",
    ".lock': File exists",
    "Unable to create",
    "unable to update local ref",
    "did not send all necessary objects",
)
TRIES = 4
STALE_S = (
    3600  # a private ref older than this belongs to a killed run (fetches time out far sooner)
)


class FetchError(RuntimeError):
    pass


def branch(name: str) -> str:
    """The fully qualified source for a branch, so a tag or a sha-like name cannot shadow it."""
    return name if name.startswith("refs/") else f"refs/heads/{name}"


def _git(
    repo,
    *args,
    env = None,
    timeout = None,
    input = None,
):
    return subprocess.run(
        ["git", "-C", str(repo), *map(str, args)],
        capture_output = True,
        text = True,
        env = {**os.environ, **env} if env else None,
        timeout = timeout,
        input = input,
    )


def is_lock_error(stderr: str) -> bool:
    return any(m in (stderr or "") for m in LOCK_MARKERS)


def fetch_shas(
    repo: Union[str, Path],
    remote: str,
    sources: Sequence[str],
    env: Optional[dict] = None,
    timeout: Optional[float] = None,
    tries: int = TRIES,
    quiet: bool = True,
) -> list[str]:
    """[sha per source] after fetching every source from remote in ONE fetch; FetchError on failure.

    A source is anything `git fetch` takes on the left of a refspec: `refs/heads/main` (use
    branch()), `refs/pull/12/head`, a full commit sha. No shared ref is created or moved."""
    if not sources:
        return []
    tag = f"{NAMESPACE}/{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:12]}"
    dests = [f"{tag}/{i}" for i in range(len(sources))]
    args = [
        "fetch",
        *(["-q"] if quiet else []),
        "--no-write-fetch-head",
        "--refmap=",
        "--no-tags",
        "--no-auto-gc",
        remote,
        *[f"+{s}:{d}" for s, d in zip(sources, dests)],
    ]
    err = ""
    try:
        for attempt in range(max(1, tries)):
            p = _git(repo, *args, env = env, timeout = timeout)
            if p.returncode == 0:
                break
            err = (p.stderr or p.stdout or "").strip()
            if not is_lock_error(err) or attempt == tries - 1:
                raise FetchError(
                    f"git fetch {remote} {' '.join(sources)} failed ({p.returncode}): {err[-600:]}"
                )
            time.sleep(0.2 * 2**attempt + random.random() * 0.3)
        r = _git(
            repo, "rev-parse", *[f"{d}^{{commit}}" for d in dests], env = env
        )  # one call for all
        shas = r.stdout.split()
        if r.returncode or len(shas) != len(dests):
            raise FetchError(
                f"git fetch {remote} {' '.join(sources)}: no commit at {tag}/* after the fetch"
            )
        return shas
    finally:
        # Best effort: the objects stay in the object store (gc prunes unreachable ones only after
        # weeks), so a worktree or merge-base on the returned SHAs still works. A ref left behind
        # by a killed run only pins objects until a later call sweeps it (_stale).
        _git(
            repo,
            "update-ref",
            "--stdin",
            env = env,
            input = "".join(f"delete {d}\n" for d in dests + _stale(repo, env)),
        )


def _stale(
    repo,
    env = None,
    now = None,
) -> list[str]:
    """Private refs a SIGKILLed run left behind: <pid>-<epoch>-<hex> older than STALE_S. By age, not
    by pid: a run in another pid namespace (a sandbox) would look dead to os.kill."""
    p = _git(repo, "for-each-ref", "--format=%(refname)", NAMESPACE + "/", env = env)
    now = time.time() if now is None else now
    out = []
    for ref in (p.stdout or "").split():
        parts = ref[len(NAMESPACE) + 1 :].split("/", 1)[0].split("-")
        if len(parts) == 3 and parts[1].isdigit() and now - int(parts[1]) > STALE_S:
            out.append(ref)
    return out
