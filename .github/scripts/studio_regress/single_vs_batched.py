"""`single_vs_batched`: batching never regresses a single run (gate G1), one side, CPU only, no weights.

    <install>/unsloth_studio/bin/python studio_regress/single_vs_batched.py --src <tree> --out <dir>

A single run is one request alone (batch_size > 1 and a prompts / seeds list inside one request included). On an
idle engine it must dispatch before any coalescing key, policy lookup, slot reservation or timer, reach the engine
with exactly the arguments it gets with batching off (the kill switches), run outside `batch_rows` (no batch-size
CUDA graph recorded or replayed) and off the reserved-turn batch pool; a lone video clip must start without a seal
or rider wait and keep the solo noise / decode route.

Two layers, both run with cwd <src>/studio/backend and the side's python:
  frozen  single_vs_batched_probe/probe_*.py: copies kept in this repo, so a PR that weakens or deletes the
          tree's own guard still meets the original checks.
  tree    the tree's own permanent guard tests/test_single_run_guard_*.py (+ the older G1 test in
          test_image_batch_infra.py). A tree without the guard files gets a FAIL row `tree:guard_files_present`
          (FAIL on both sides before the guard landed; FAIL_HEAD for a PR that deletes it).

Writes <out>/results.json in the diffusion_bench shape ({"results": [{"surface", "check", "status", "error"}]}),
so external.py's per-check base comparison applies (head first; base only when head fails). Exit 1 on any FAIL,
2 (VOID) when the frozen layer produced no results or only SKIPs (no torch / diffusers on this side's python: nothing
was checked). A frozen probe whose tree twin changed its test bodies is noted as drift in summary.md and
results.json["drift"] (not a failure: re-sync the probe from the tree when the change is intended).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBES = HERE / "single_vs_batched_probe"
TREE_GLOB = "test_single_run_guard_*.py"
# Older G1 checks that predate the guard files (node ids relative to studio/backend). Each runs only when its test
# function is defined in the tree; a file that exists without it gets its own FAIL row instead of an id pytest
# cannot collect (exit 4), which would drop every other tree row.
TREE_EXTRA = ["tests/test_image_batch_infra.py::test_idle_dispatch_reads_no_key_policy_or_status"]


def _test_bodies(path):
    """{test name: AST dump without the docstring} of a test file's top-level test functions; None if unreadable."""
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError, ValueError):
        return None
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            # a helper import inside a test (the tree's tests/test_*.py vs the probes' vendored _frozen_helpers)
            # is the same check either way: not drift.
            body = [
                s
                for s in body
                if not (
                    isinstance(s, ast.ImportFrom)
                    and s.module
                    and (s.module.startswith("test_") or s.module == "_frozen_helpers")
                )
            ]
            out[node.name] = (
                ast.dump(ast.Module(body = body, type_ignores = []))
                + ast.dump(node.args)
                + "".join(ast.dump(d) for d in node.decorator_list)
            )
    return out


def drift(backend):
    """Frozen probes whose tree twin (tests/test_single_run_guard_<x>.py) differs in its test functions."""
    notes = []
    for probe in sorted(PROBES.glob("probe_*.py")):
        twin = backend / "tests" / f"test_single_run_guard_{probe.stem[len('probe_'):]}.py"
        if not twin.exists():
            continue
        mine, theirs = _test_bodies(probe), _test_bodies(twin)
        if mine is None or theirs is None:
            notes.append(f"{probe.name}: cannot parse {'the probe' if mine is None else twin.name}")
            continue
        added = sorted(set(theirs) - set(mine))
        gone = sorted(set(mine) - set(theirs))
        changed = sorted(n for n in set(mine) & set(theirs) if mine[n] != theirs[n])
        parts = [
            f"{label} {', '.join(names)}"
            for label, names in (
                ("tree adds", added),
                ("tree lacks", gone),
                ("bodies differ", changed),
            )
            if names
        ]
        if parts:
            notes.append(f"{probe.name} vs tests/{twin.name}: " + "; ".join(parts))
    return notes


def _extra_present(backend, node):
    path, _, name = node.partition("::")
    try:
        text = (backend / path).read_text()
    except OSError:
        return None  # the file is not in this tree: nothing to run, no row
    return f"def {name}(" in text


def _junit_rows(path, surface):
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return []
    rows = []
    for case in root.iter("testcase"):
        name = f"{Path(case.get('file') or case.get('classname', '').replace('.', '/')).stem}::{case.get('name')}"
        failure = case.find("failure")
        if failure is None:
            failure = case.find("error")
        skipped = case.find("skipped")
        if failure is not None:
            status, error = "FAIL", (failure.get("message") or failure.text or "")[:2000]
        elif skipped is not None:
            status, error = "SKIP", (skipped.get("message") or "")[:500]
        else:
            status, error = "PASS", None
        rows.append(
            {
                "surface": surface,
                "check": name,
                "status": status,
                "error": error,
                "s": float(case.get("time") or 0),
            }
        )
    return rows


def _pytest(
    python,
    backend,
    targets,
    junit,
    log,
    timeout,
    rootdir = None,
):
    # rootdir: the probes live outside the tree; rooted at their own dir so junit names carry the file.
    cmd = [
        python,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "--rootdir",
        str(rootdir or backend),
        f"--junitxml={junit}",
        *targets,
    ]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in (
        "UNSLOTH_STUDIO_IMAGE_BATCH_MAX",
        "UNSLOTH_STUDIO_IMAGE_BATCH_SEEDED",
        "UNSLOTH_VIDEO_BATCH",
        "UNSLOTH_VIDEO_BATCH_MAX",
        "UNSLOTH_STUDIO_IMAGE_BATCH_TRACE",
    ):
        env.pop(
            name, None
        )  # the defaults are what users run; the probes set the kill switches themselves
    sys.path.insert(0, str(HERE.parent))
    import proc_tree  # a timeout ends what the tests started, not only pytest

    with open(log, "w") as fh:
        try:
            return proc_tree.run(
                cmd, cwd = str(backend), env = env, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout
            ).returncode
        except subprocess.TimeoutExpired:
            return -9


def run_side(
    src,
    out,
    python = sys.executable,
    timeout = 1200,
    log = print,
):
    backend = (Path(src) / "studio" / "backend").resolve()
    out = Path(out).resolve()
    out.mkdir(parents = True, exist_ok = True)
    python = os.path.abspath(python) if os.sep in python else python
    rows, layers = [], {}
    frozen = sorted(str(p) for p in PROBES.glob("probe_*.py"))
    tree = sorted(str(p.relative_to(backend)) for p in (backend / "tests").glob(TREE_GLOB))
    extra, missing = [], []
    for node in TREE_EXTRA:
        present = _extra_present(backend, node)
        if present:
            extra.append(node)
        elif present is False:
            missing.append(node)
            log(f"tree: {node} is not defined in this tree (renamed or removed?); not run")
    for surface, targets in (("frozen", frozen), ("tree", tree + extra)):
        if not targets:
            layers[surface] = {"rc": None, "tests": 0}
            continue
        junit = out / f"{surface}.xml"
        junit.unlink(missing_ok = True)
        t0 = time.time()
        rc = _pytest(
            python,
            backend,
            targets,
            junit,
            out / f"{surface}.log",
            timeout,
            rootdir = PROBES if surface == "frozen" else None,
        )
        got = _junit_rows(junit, surface)
        layers[surface] = {"rc": rc, "tests": len(got), "s": round(time.time() - t0, 1)}
        log(
            f"{surface}: exit {rc}, {len(got)} tests, {layers[surface]['s']}s ({out / f'{surface}.log'})"
        )
        if not got:
            rows.append(
                {
                    "surface": surface,
                    "check": "collected",
                    "status": "FAIL",
                    "error": f"pytest exit {rc} with no results (see {surface}.log)",
                }
            )
        rows += got
    for node in missing:
        rows.append(
            {
                "surface": "tree",
                "check": node.rpartition("/")[2].replace(".py::", "::"),
                "status": "FAIL",
                "error": f"{node} is not defined in this tree (renamed or removed?): update TREE_EXTRA in "
                "single_vs_batched.py if it was renamed",
            }
        )
    rows.append(
        {
            "surface": "tree",
            "check": "guard_files_present",
            "status": "PASS" if tree else "FAIL",
            "error": None if tree else f"no studio/backend/tests/{TREE_GLOB} in this tree",
        }
    )
    notes = drift(backend)
    (out / "results.json").write_text(
        json.dumps({"layers": layers, "results": rows, "drift": notes}, indent = 1)
    )
    fails = [f"{r['surface']}:{r['check']}" for r in rows if r["status"] == "FAIL"]
    frozen_rows = [r for r in rows if r["surface"] == "frozen"]
    void = not layers.get("frozen", {}).get("tests") or all(
        r["status"] == "SKIP" for r in frozen_rows
    )
    skips = sum(r["status"] == "SKIP" for r in rows)
    summary = [
        f"single_vs_batched: {sum(r['status'] == 'PASS' for r in rows)} PASS, {len(fails)} FAIL, {skips} SKIP"
        + (" (VOID: the frozen layer checked nothing)" if void else "")
    ]
    summary += [f"  FAIL {f}" for f in fails]
    summary += [f"  note: frozen probe drift, {n}" for n in notes]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    log("\n".join(summary))
    if void:
        return 2
    return 1 if fails else 0


def main(argv = None):
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    ap.add_argument(
        "--src", required = True, help = "the unsloth source tree this side's install was built from"
    )
    ap.add_argument("--out", required = True)
    ap.add_argument(
        "--python", default = sys.executable, help = "the side's Studio python (needs pytest, fastapi)"
    )
    ap.add_argument("--timeout", type = float, default = 1200)
    a = ap.parse_args(argv)
    return run_side(a.src, a.out, a.python, a.timeout)


if __name__ == "__main__":
    sys.exit(main())
