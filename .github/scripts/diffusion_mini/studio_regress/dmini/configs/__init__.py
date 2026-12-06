"""Vendored config / scheduler / tokenizer files of every family's real repo (never weights), so a tiny build needs no
Hub call and no HF_TOKEN (CI, Kaggle, a fork PR).

Layout: ``<repo with / -> __>/<path>`` holds each small file verbatim (readable, diffable); files over BLOB_MIN bytes
(tokenizer.json, vocab / merges, spiece.model: the same few tokenizers recur across a dozen repos) live once under
``blobs/<sha256>.xz``. ``manifest.json`` lists every file of every repo (sha256, size, blob or not) with the repo's
licence and its redistribution class (see vendor.py). ``materialize(repo, dst)`` writes the exact snapshot tree, every
byte checked against the manifest; tiny.fetch_cfg reads it instead of the Hub.

Refresh: ``python -m studio_regress.dmini.configs.vendor snapshot`` (vendor.py; needs HF_TOKEN for the gated repos).
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import shutil
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
BLOBS = HERE / "blobs"
BLOB_MIN = 256 * 1024
_CACHE: dict = {}


def manifest() -> dict:
    if "m" not in _CACHE:
        _CACHE["m"] = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"repos": {}}
    return _CACHE["m"]


def repo_dir(repo: str) -> Path:
    return HERE / repo.replace("/", "__")


def entry(repo: str) -> Optional[dict]:
    """The manifest entry of ``repo`` when its files are actually present in this copy (an export may carry a subset)."""
    e = manifest()["repos"].get(repo)
    if not e:
        return None
    if any(f.get("blob") for f in e["files"].values()) and not BLOBS.is_dir():
        return None
    return e if repo_dir(repo).is_dir() else None


def has(repo: str) -> bool:
    return entry(repo) is not None


def fingerprint(repo: str) -> str:
    e = entry(repo) or {}
    return hashlib.sha256(json.dumps(e.get("files") or {}, sort_keys = True).encode()).hexdigest()[:16]


def _read(repo: str, rel: str, f: dict) -> bytes:
    if f.get("blob"):
        data = lzma.decompress((BLOBS / f"{f['sha256']}.xz").read_bytes())
    else:
        data = (repo_dir(repo) / rel).read_bytes()
    if len(data) != f["size"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
        raise RuntimeError(f"vendored config {repo}/{rel}: content does not match manifest.json (edited by hand?)")
    return data


def materialize(repo: str, dst: Path) -> Path:
    """Write the vendored snapshot of ``repo`` to ``dst`` (atomic; skipped when ``dst`` already holds this
    snapshot). Raises KeyError when ``repo`` is not vendored in this copy."""
    e = entry(repo)
    if e is None:
        raise KeyError(repo)
    dst = Path(dst)
    marker = dst / ".cfg_complete"
    fp = fingerprint(repo)
    if marker.exists() and marker.read_text().strip() == f"vendored {fp}":
        return dst
    tmp = dst.with_name(f"{dst.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors = True)
    for rel, f in sorted(e["files"].items()):
        p = tmp / rel
        p.parent.mkdir(parents = True, exist_ok = True)
        p.write_bytes(_read(repo, rel, f))
    (tmp / ".cfg_complete").write_text(f"vendored {fp}\n")
    old = dst.with_name(f"{dst.name}.old{os.getpid()}")
    if dst.exists():
        dst.rename(old)
    try:
        tmp.rename(dst)
    except OSError:   # another process materialized it first: keep theirs if it is this snapshot
        shutil.rmtree(tmp, ignore_errors = True)
        if not (marker.exists() and marker.read_text().strip() == f"vendored {fp}"):
            raise
    shutil.rmtree(old, ignore_errors = True)
    return dst
