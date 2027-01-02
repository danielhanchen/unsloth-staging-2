# SPDX-License-Identifier: AGPL-3.0-only
"""What Git records about a linked worktree, read from its files without running Git."""

from __future__ import annotations

import os


def _read_pointer(
    path: str,
    base: str,
    prefix: str = "",
) -> str | None:
    """The real path a one-line Git pointer file names, relative paths taken from ``base``."""
    try:
        with open(path, encoding = "utf-8") as stream:
            text = stream.read(4097)
    except (OSError, UnicodeDecodeError):
        return None
    line = text.removesuffix("\n")
    if len(text) > 4096 or "\n" in line or "\x00" in line or not line.startswith(prefix):
        return None
    target = line[len(prefix) :]
    return os.path.realpath(os.path.join(base, target)) if target else None


def worktree_repository(root: str) -> str | None:
    """The repository directory a linked worktree's Git needs, or None for any other checkout.

    The agent can rewrite the checkout's ``.git`` file, so only a real worktree entry
    counts: ``<common>/worktrees/<name>`` whose ``gitdir`` file names this checkout's
    ``.git`` and whose ``commondir`` names a repository. Its own Git directory is
    inside that repository."""
    dot_git = os.path.join(root, ".git")
    if os.path.islink(dot_git) or not os.path.isfile(dot_git):
        return None
    gitdir = _read_pointer(dot_git, root, "gitdir: ")
    if gitdir is None:
        return None
    common = _read_pointer(os.path.join(gitdir, "commondir"), gitdir)
    if (
        common is None
        or os.path.dirname(gitdir) != os.path.join(common, "worktrees")
        or _read_pointer(os.path.join(gitdir, "gitdir"), gitdir) != os.path.realpath(dot_git)
        or not os.path.isfile(os.path.join(common, "HEAD"))
        or not all(os.path.isdir(os.path.join(common, name)) for name in ("objects", "refs"))
    ):
        return None
    return common


def worktree_project(cwd: str) -> str:
    """The folder a chat's project is: the main checkout of the repository a linked worktree belongs to, else ``cwd``."""
    common = worktree_repository(cwd)
    if common is None or os.path.basename(common) != ".git":
        return cwd
    return os.path.dirname(common)
