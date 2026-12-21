"""transformers-watch, Studio half: run the model journey on one Studio build for the previous and
the new transformers, classify every (model, step) and write the shared report.

    python studio_regress.py transformers-watch --version 5.24.1 [--prev studio|5.23.0]
        [--set smoke|full|real|registry|all] [--models qwen3,inkling2] [--steps 5]
        [--sha SHA | --ref main | --install-home H] [--merge-prs 19335,19322] [--label main]
        [--remote none|colab|kaggle] [--gpu L4|A100|G4] [--builds "main=main;fix=main+19335+19322"]
        [--prepare-only] [--out outputs/transformers_watch/<version>/studio]

Arms (journey.py): prev = Studio's own routing with the latest sidecar disabled (its default tiers;
5.5.4 today) unless --prev names a release, then the sidecar pinned there; new = the sidecar
installed for --version through Studio's install route (auto-install when the scan is clean, else
the consented install) with every model routed onto it (hook/sitecustomize.py). Both arms run the
same Studio build, the same tiny models, data, seed and step count; they run side by side on one GPU
by default (--sequential-arms for one at a time). Peak VRAM is per Studio process tree.

Output (shared with the Core half, outputs/transformers_watch/<version>/):
    studio/results.json   {"schema", "half": "studio", "version", "prev", "builds": {label: {...}}, "overall"}
    studio/summary.md     one table per build, worst verdict first
    studio/<label>/results.json, arms/{prev,new}.json, logs/
Exit: 0 SAME / DRIFT only, 1 any BROKE / NEW-UNSUPPORTED / DIVERGED, 2 VOID (never clean).
The Core release watcher calls this with --version (and --prev) once per new PyPI release.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(SCRIPTS))

from studio_regress.tfwatch import models as M  # noqa: E402
from studio_regress.tfwatch import verdicts as V  # noqa: E402

SCHEMA = "transformers_watch/1"
STUDIO_DEFAULT_TIER = "5.5.4"


def ws():
    return Path(os.environ.get("WORKSPACE") or SCRIPTS.parent.parent.parent)


def _log(msg):
    print(f"[transformers-watch] {time.strftime('%H:%M:%S')} {msg}", flush = True)


def pypi_latest(timeout = 30):
    with urllib.request.urlopen("https://pypi.org/pypi/transformers/json", timeout = timeout) as r:
        return json.load(r)["info"]["version"]


def default_out(version):
    return ws() / "outputs" / "transformers_watch" / version / "studio"


# ------------------------------------------------------------------ builds
def parse_builds(spec, default_ref = "main"):
    """'main=main;fix=main+19335+19322' -> [("main", "main", []), ("fix", "main", [19335, 19322])]."""
    out = []
    for part in [p for p in (spec or "").split(";") if p.strip()]:
        label, _, rhs = part.partition("=")
        bits = [b for b in rhs.split("+") if b.strip()]
        ref = bits[0].strip() if bits else default_ref
        prs = [int(b) for b in bits[1:]]
        out.append((label.strip(), ref, prs))
    return out


def _git(
    repo,
    *a,
    check = True,
):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output = True, text = True, check = check)


def prepare_build(
    repo,
    ref,
    prs = (),
    log = _log,
):
    """SHA of `ref` with `prs` merged on top (a local merge commit in `repo`). A conflict raises."""
    repo = Path(repo)
    # a SHA may already be local (fetch by SHA can be refused); a named ref must fetch, or a stale
    # refs/tfw/base_* from an earlier run would be tested instead
    _git(
        repo,
        "fetch",
        "--quiet",
        "origin",
        ref if len(ref) >= 40 else f"+{ref}:refs/tfw/base_{ref.replace('/', '_')}",
        check = len(ref) < 40,
    )
    base = _git(
        repo, "rev-parse", ref if len(ref) >= 40 else f"refs/tfw/base_{ref.replace('/', '_')}"
    ).stdout.strip()
    if not prs:
        return base
    for n in prs:
        _git(repo, "fetch", "--quiet", "origin", f"+refs/pull/{n}/head:refs/tfw/pr{n}")
    wt = repo.parent / f".tfw_merge_{os.getpid()}"
    shutil.rmtree(wt, ignore_errors = True)
    _git(repo, "worktree", "add", "--detach", str(wt), base)
    try:
        env = {
            "GIT_AUTHOR_NAME": "Daniel Han",
            "GIT_AUTHOR_EMAIL": "danielhanchen@gmail.com",
            "GIT_COMMITTER_NAME": "Daniel Han",
            "GIT_COMMITTER_EMAIL": "danielhanchen@gmail.com",
        }
        for n in prs:
            r = subprocess.run(
                ["git", "-C", str(wt), "merge", "--no-edit", "--no-ff", f"refs/tfw/pr{n}"],
                capture_output = True,
                text = True,
                env = {**os.environ, **env},
            )
            if r.returncode:
                raise RuntimeError(
                    f"merging #{n} onto {base[:10]} conflicts: {(r.stdout + r.stderr)[-400:]}"
                )
        sha = _git(wt, "rev-parse", "HEAD").stdout.strip()
        _git(repo, "update-ref", f"refs/tfw/build_{sha[:12]}", sha)
        log(f"build {base[:10]} + {', '.join('#%d' % n for n in prs)} -> {sha[:10]}")
        return sha
    finally:
        _git(repo, "worktree", "remove", "--force", str(wt), check = False)


def install(repo, sha, log_dir):
    from studio_regress import cache

    info = {}
    home = cache.ensure_install(Path(repo), sha, Path(log_dir), info = info)
    _log(f"install {sha[:10]}: {info.get('result')} in {info.get('s', 0):.0f}s -> {home}")
    return Path(home)


# ------------------------------------------------------------------ models
def materialize(
    model,
    root,
    tiny_python = None,
    sidecar = None,
):
    """Local directory for the model (Studio loads non-unsloth repos from a path). The directory is
    shared by every watch run of this workspace: check and build under one lock, so a second run
    waits and then sees the marker instead of rebuilding a model the first one is using."""
    import fcntl

    Path(root).mkdir(parents = True, exist_ok = True)
    with open(Path(root) / f".{model.key}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        return _materialize(model, root, tiny_python, sidecar)


def _materialize(
    model,
    root,
    tiny_python = None,
    sidecar = None,
):
    dest = Path(root) / model.key
    done = (
        dest / ".tfwatch_complete"
    )  # written last: a config.json alone may be an interrupted download
    if done.is_file() and done.read_text().strip() == model.tiny:
        return dest
    if model.needs_build:
        py = tiny_python or sys.executable
        env = dict(os.environ)
        if sidecar:
            env["PYTHONPATH"] = str(sidecar) + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
        r = subprocess.run(
            [py, str(SCRIPTS / "tiny_make.py"), model.build_repo, "--out", str(dest), "--force"],
            capture_output = True,
            text = True,
            env = env,
            timeout = 1800,
        )
        if r.returncode or not (dest / "config.json").is_file():
            raise RuntimeError(f"tiny_make {model.build_repo}: {(r.stdout + r.stderr)[-600:]}")
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(
            model.tiny,
            local_dir = str(dest),
            ignore_patterns = ["*.onnx", "*.msgpack", "*.h5", "openvino*", "*.gguf", "original/*"],
        )
    done.write_text(model.tiny)
    return dest


# ------------------------------------------------------------------ arms
STAMP = ".tfwatch_install"


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


def homes_root():
    return ws() / "temp" / "tfwatch_homes"


def hold_homes(homes):
    """Exclusive lock on one (version, label) pair of arm homes for the whole run: a second watch run
    of the same pair would share or rebuild the first one's live Studio homes."""
    import fcntl

    homes.mkdir(parents = True, exist_ok = True)
    fh = open(homes / ".lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise RuntimeError(
            f"another transformers-watch run is using {homes}; use another --label or wait"
        )
    return fh


def ensure_home(
    install_home,
    home,
    arm = "",
):
    """A state home of `install_home` (engine.state_home), rebuilt when it was made from another
    install or for another arm configuration (a prev home that once pinned a sidecar must not serve a
    later `--prev studio` run): homes are keyed by version + build label only."""
    from studio_regress import engine

    home, install_home = Path(home), Path(install_home)
    # rmtree below: only ever a directory under this workspace's tfwatch_homes
    root = homes_root().resolve()
    if root not in home.resolve().parents:
        raise RuntimeError(f"refusing to manage {home}: not under {root}")
    stamp, ident = home / STAMP, f"{install_home}\n{arm}"
    if (
        (home / "unsloth_studio").exists()
        and stamp.is_file()
        and stamp.read_text().strip() == ident.strip()
    ):
        return home
    if home.exists():
        shutil.rmtree(home)
    engine.state_home(install_home, home)
    # state_home links every .venv_t5_* of the install; the latest sidecar is the variable under test
    # and each arm installs / seeds its own, so a source home's sidecar must not leak into either arm
    for entry in home.iterdir():
        if entry.name.startswith(".venv_t5_latest") and entry.is_symlink():
            entry.unlink()
    stamp.write_text(ident)
    return home


def arm_password(home):
    """The owner password this home's Studio was (or will be) rotated to: kept in the home (0600), so
    a reused home logs in again (its bootstrap password is gone after the first rotation)."""
    f = Path(home) / ".tfwatch_password"
    if f.is_file() and f.read_text().strip():
        return f.read_text().strip()
    pw = secrets.token_urlsafe(18)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(pw)
    return pw


def backend_dir(install_home):
    """studio/backend of an install: the harness cache's source checkout, else where the install's own
    interpreter imports `studio` from (an install.sh / Desktop home made outside the cache)."""
    from studio_regress import cache

    src = cache.source_dir(install_home)
    if src and (Path(src) / "studio" / "backend").is_dir():
        return Path(src) / "studio" / "backend"
    for cand in sorted(
        Path(install_home).glob("unsloth_studio/lib/python*/site-packages/studio/backend")
    ):
        if cand.is_dir():
            return cand
    try:
        r = subprocess.run(
            [
                studio_python(install_home),
                "-c",
                "import importlib.util as u; s = u.find_spec('studio'); "
                "print(list(s.submodule_search_locations)[0] if s else '')",
            ],
            capture_output = True,
            text = True,
            timeout = 120,
        )
        cand = Path(r.stdout.strip()) / "backend" if r.stdout.strip() else None
        if cand and cand.is_dir():
            return cand
    except (OSError, subprocess.TimeoutExpired):
        pass
    raise RuntimeError(f"cannot find studio/backend for the install at {install_home}")


def studio_python(home):
    return str(Path(home) / "unsloth_studio" / "bin" / "python")


def arm_env(label, forced):
    # prev on Studio's own tiers = a fresh install that never installed the sidecar (no pin): not the
    # UNSLOTH_STUDIO_NO_LATEST_TRANSFORMERS kill switch, which also hides the upgrade offer the route
    # step reads to mark a newer-than-every-tier model n/a.
    env = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "UNSLOTH_DISABLE_UPDATE_CHECK": "1"}
    if forced:
        env["STUDIO_REGRESS_FORCE_TIER"] = "latest"
        env["PYTHONPATH"] = str(HERE / "hook") + (
            os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
        )
    return env


def seed_sidecar(home, backend, version):
    """Pin the latest sidecar to `version` with Studio's own installer (an older release the install
    route would refuse: it only takes the current PyPI latest)."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from utils.transformers_version import ensure_latest_transformers_venv as e; "
        "sys.exit(0 if e(sys.argv[2]) else 1)"
    )
    r = subprocess.run(
        [studio_python(home), "-c", code, str(backend), version],
        capture_output = True,
        text = True,
        env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home)},
        timeout = 1800,
    )
    if r.returncode:
        raise RuntimeError(f"seeding transformers {version}: {(r.stdout + r.stderr)[-600:]}")


def highest_fixed_tier(backend):
    """Studio's highest pre-installed transformers tier (TRANSFORMERS_510_VERSION, 5.15.1 today)."""
    import re

    try:
        src = (Path(backend) / "utils" / "transformers_version.py").read_text()
    except OSError:
        return None
    m = re.search(r'^TRANSFORMERS_510_VERSION\s*=\s*"([^"]+)"', src, re.M)
    return m.group(1) if m else None


class Arm:
    def __init__(self, label, version, forced, install_home, home, log_dir):
        self.label, self.version, self.forced = label, version, forced
        self.install_home, self.home, self.log_dir = Path(install_home), Path(home), Path(log_dir)
        self.studio = None
        self.port = None
        self.results = {}
        self.setup = {}

    @property
    def ident(self):
        return f"{self.label} forced={self.forced} version={self.version}"

    def launch(self):
        from studio_regress import engine

        ensure_home(self.install_home, self.home, self.ident)
        backend = backend_dir(self.install_home)
        env = arm_env(self.label, self.forced)
        self.port = engine.PORTS.take()
        log_path = self.log_dir / f"studio_{self.label}.log"
        inst = engine.launch(self.home, self.port, log_path, extra_env = env, healthz_timeout_s = 600)
        self.port = inst.port
        base = f"http://127.0.0.1:{self.port}"
        password = arm_password(self.home)
        tok = engine.rotate_bootstrap(base, self.home, password)
        from studio_regress.tfwatch.journey import Studio

        self.studio = Studio(
            self.label,
            self.home,
            base,
            tok["access_token"],
            log_path,
            pid = inst.pid,
            python = studio_python(self.home),
            backend = backend if backend.is_dir() else None,
            env = env,
            password = password,
        )
        # the newest transformers this arm can give a model: the pinned sidecar, else Studio's top tier
        self.studio.max_transformers = self.version if self.forced else highest_fixed_tier(backend)
        self.studio.pinned_transformers = self.version if self.forced else None
        _log(f"{self.label}: Studio up on :{self.port} (home {self.home})")
        return self

    def stop(self):
        from studio_regress import engine
        if self.studio:
            self.studio.close()
        if self.port:
            engine.stop(self.port, home = self.home)


def run_arm(
    arm,
    todo,
    paths,
    steps_n,
    only = None,
):
    from studio_regress.tfwatch import journey
    for m in todo:
        t0 = time.monotonic()
        if m.key not in paths:
            arm.results[m.key] = {
                s: journey.step_result("void", "model files not materialised")
                for s in journey.model_steps(m)
            }
            continue
        _log(f"{arm.label}: {m.key} start")
        arm.results[m.key] = journey.run_model(
            arm.studio, m, paths[m.key], steps_n = steps_n, log = lambda s: _log(s), only = only
        )
        brief = ", ".join(f"{k}={v['status']}" for k, v in arm.results[m.key].items())
        _log(f"{arm.label}: {m.key} done in {time.monotonic() - t0:.0f}s: {brief}")


def run_build(a, label, install_home, out, todo):
    """Both arms on one Studio build -> rows."""
    from studio_regress.tfwatch import journey

    bdir = out / label
    (bdir / "logs").mkdir(parents = True, exist_ok = True)
    (bdir / "arms").mkdir(parents = True, exist_ok = True)
    if not (SAFE_NAME.match(a.version) and SAFE_NAME.match(label)):
        raise ValueError(f"unsafe version / build label for a home name: {a.version!r} {label!r}")
    homes = homes_root() / f"{a.version}_{label}"
    lock = hold_homes(homes)
    forced_prev = a.prev != "studio"  # an explicit release is pinned, even one a fixed tier ships
    prev = Arm("prev", a.prev, forced_prev, install_home, homes / "prev", bdir / "logs")
    new = Arm("new", a.version, True, install_home, homes / "new", bdir / "logs")
    arms = (prev, new)
    try:
        backend = None
        backend = backend_dir(install_home)
        for arm in arms:
            # the home first: rebuilding a stale one after reading its pin would drop the sidecar
            ensure_home(install_home, arm.home, arm.ident)
            if (
                arm.forced
                and journey.pinned_version(arm.home) != arm.version
                and (arm.label == "prev" or a.version != a.pypi_latest)
            ):
                seed_sidecar(arm.home, backend, arm.version)
                arm.setup["transformers_install"] = journey.step_result(
                    "pass", path = "seeded", pinned = journey.pinned_version(arm.home)
                )
        threads = [threading.Thread(target = arm.launch) for arm in arms]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if not all(arm.studio for arm in arms):
            raise RuntimeError("a Studio arm did not start (see logs/)")
        if journey.pinned_version(new.home) != a.version:
            new.setup["transformers_install"] = journey.install_transformers(
                new.studio, a.version, log = _log
            )
        sidecar = new.home / ".venv_t5_latest"
        paths = {}
        for m in todo:
            try:
                paths[m.key] = materialize(
                    m,
                    ws() / "temp" / "tfwatch_models",
                    tiny_python = studio_python(new.home),
                    sidecar = sidecar if m.needs_build else None,
                )
            except Exception as e:  # noqa: BLE001 - that model is VOID, the rest run
                _log(f"materialise {m.key}: {e}")
        if a.prepare_only:
            missing = [m.key for m in todo if m.key not in paths]
            inst = new.setup.get("transformers_install") or {}
            if (
                inst.get("status") == "fail"
                or missing
                or journey.pinned_version(new.home) != a.version
            ):
                raise RuntimeError(
                    f"preparation incomplete: install {inst.get('status')} "
                    f"({inst.get('error')}), sidecar pin {journey.pinned_version(new.home)}, "
                    f"models not materialised {missing}"
                )
            return []
        if new.setup.get("transformers_install", {}).get("status") == "fail":
            for m in todo:
                new.results[m.key] = {
                    s: journey.step_result("void", "transformers install failed")
                    for s in journey.model_steps(m)
                }
        if a.sequential_arms:
            for arm in arms:
                if not arm.results:
                    run_arm(arm, todo, paths, a.steps, a.only_steps)
        else:
            ts = [
                threading.Thread(target = run_arm, args = (arm, todo, paths, a.steps, a.only_steps))
                for arm in arms
                if not arm.results
            ]
            [t.start() for t in ts]
            [t.join() for t in ts]
    finally:
        for arm in arms:
            arm.stop()
        lock.close()
    for arm in arms:
        (bdir / "arms" / f"{arm.label}.json").write_text(
            json.dumps(
                {
                    "label": arm.label,
                    "version": arm.version,
                    "forced_latest": arm.forced,
                    "setup": arm.setup,
                    "results": arm.results,
                },
                indent = 1,
            )
        )
    rows = V.classify_rows(
        prev.results, new.results, {m.key: {"repo": m.tiny, "family": m.family} for m in todo}
    )
    inst = new.setup.get("transformers_install")
    if inst:
        rows.insert(
            0,
            {
                "model": "_studio",
                "repo": None,
                "family": None,
                "check": "transformers_install",
                "verdict": "SAME" if inst["status"] == "pass" else "BROKE",
                "prev": None,
                "new": inst,
                "note": "; ".join(
                    [f"path={inst.get('path')}, pinned={inst.get('pinned')}"]
                    + ([inst.get("error")] if inst.get("error") else [])
                ),
            },
        )
    return rows


# ------------------------------------------------------------------ report
def summary_md(doc):
    lines = [
        f"# transformers-watch (Studio): {doc['prev']} -> {doc['version']}",
        "",
        f"Overall: **{doc['overall']}**",
        "",
    ]
    for label, b in doc["builds"].items():
        lines += [
            f"## build `{label}` ({(b.get('sha') or '')[:10]}{' + ' + ', '.join('#%s' % p for p in b.get('prs') or []) if b.get('prs') else ''})",
            "",
            f"{b['overall']}: " + ", ".join(f"{k} {v}" for k, v in b["counts"].items()),
            "",
            "| model | step | verdict | prev | new | why |",
            "|---|---|---|---|---|---|",
        ]
        rank = {v: i for i, v in enumerate(V.VERDICTS)}
        for r in sorted(
            b["rows"], key = lambda r: (rank.get(r["verdict"], 9), r["model"], r["check"])
        ):
            lines.append(
                f"| {r['model']} | {r['check']} | {r['verdict']} | {_cell(r['prev'])} | {_cell(r['new'])} | "
                f"{(r.get('note') or '')[:300].replace('|', '/')} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _cell(res):
    if not res:
        return "-"
    bits = [res.get("status", "?")]
    for k in ("load_dtype", "masking_mode", "transformers"):
        if res.get(k):
            bits.append(str(res[k]))
    if res.get("losses"):
        bits.append(f"loss {res['losses'][0]:.3f}->{res['losses'][-1]:.3f}")
    if res.get("peak_vram_gb") is not None:
        bits.append(f"{res['peak_vram_gb']} GB")
    if res.get("eot_trained") is not None:
        bits.append(f"eot_trained={res['eot_trained']}")
    if res.get("error") and res.get("status") != "pass":
        bits.append(res["error"][:120])
    return " ".join(bits).replace("|", "/").replace("\n", " ")


def write_report(out, a, builds):
    allrows = [r for b in builds.values() for r in b["rows"]]
    doc = {
        "schema": SCHEMA,
        "half": "studio",
        "version": a.version,
        "prev": a.prev,
        "set": a.set,
        "selected": a.models,
        "steps": a.steps,
        "builds": builds,
        "rows": allrows,
        "counts": V.counts(allrows),
        "models": V.rollup(allrows),
        "overall": V.worst([r["verdict"] for r in allrows]) if allrows else "VOID",
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.mkdir(parents = True, exist_ok = True)
    for label, b in builds.items():
        (out / label).mkdir(parents = True, exist_ok = True)
        (out / label / "results.json").write_text(
            json.dumps(
                {
                    **doc,
                    "builds": {label: b},
                    "rows": b["rows"],
                    "counts": b["counts"],
                    "models": V.rollup(b["rows"]),
                    "overall": b["overall"],
                },
                indent = 1,
            )
        )
    (out / "results.json").write_text(json.dumps(doc, indent = 1))
    (out / "summary.md").write_text(summary_md(doc))
    return doc


def build_identity(b):
    """What a build label stands for: its git tree when recorded (a PR merge made at run time gets
    a new commit SHA for the same code), else the base ref and the merged PRs, else the SHA."""
    if b.get("tree"):
        return ("tree", b["tree"])
    if b.get("ref"):
        return ("ref", b["ref"], tuple(b.get("prs") or ()))
    return ("sha", b.get("sha"))


def merge_builds(docs):
    """Builds of several result docs, in order: a label in more than one doc (a smoke run and a
    real-weights run of the same build) gets the union of their rows, and a later doc's row for the
    same (model, check) replaces the earlier one (a rerun of a few models)."""
    builds = {}
    for d in docs:
        for label, b in (d.get("builds") or {}).items():
            m = builds.setdefault(label, {**b, "rows": [], "runs": []})
            if build_identity(m) != build_identity(b):
                raise ValueError(
                    f"build {label!r} is different code in two reports: "
                    f"{build_identity(m)} vs {build_identity(b)}"
                )
            m["runs"].append(b.get("sha"))
            # rows compare prev and new within ONE run, so runs of different lengths merge; say which
            m.setdefault("run_steps", []).append(d.get("steps"))
            index = {(r["model"], r["check"]): i for i, r in enumerate(m["rows"])}
            for r in b.get("rows") or []:
                k = (r["model"], r["check"])
                if k in index:
                    m["rows"][index[k]] = r
                else:
                    index[k] = len(m["rows"])
                    m["rows"].append(r)
    for b in builds.values():
        b["counts"] = V.counts(b["rows"])
        b["overall"] = V.worst([r["verdict"] for r in b["rows"]]) if b["rows"] else "VOID"
    return builds


def merge_remote(out, a, remote_docs):
    """Builds from remote result docs into one local report."""
    return write_report(out, a, merge_builds(remote_docs))


def merge_main(a):
    """--merge-from: the experiment (version, prev, steps) comes from the source reports, which must
    agree with each other and with any explicit --version / --prev."""
    docs = [
        json.loads((Path(d) / "results.json").read_text()) for d in a.merge_from.split(",") if d
    ]
    for key, given in (("version", a.version), ("prev", a.prev)):
        vals = {d.get(key) for d in docs}
        if len(vals) != 1 or (given not in ("latest", "studio") and given not in vals):
            _log(
                f"--merge-from: reports disagree on {key}: {sorted(map(str, vals))} (given {given})"
            )
            return 2
        setattr(a, key, vals.pop())
    steps = set()
    for d in docs:  # a merged report carries a list already
        v = d.get("steps")
        steps |= set(v) if isinstance(v, list) else ({v} if v is not None else set())
    steps = sorted(steps)
    a.steps = steps[0] if len(steps) == 1 else steps  # e.g. [5, 10]: smoke and real-weights runs
    out = Path(a.out) if a.out else default_out(a.version)
    try:
        doc = merge_remote(out, a, docs)
    except ValueError as e:
        _log(f"--merge-from: {e}")
        return 2
    _log(f"merged {len(docs)} runs: overall {doc['overall']} -> {out / 'summary.md'}")
    return V.exit_code(doc["rows"])


# ------------------------------------------------------------------ main
def parse(argv):
    p = argparse.ArgumentParser(
        prog = "studio_regress.py transformers-watch", description = __doc__.split("\n\n")[0]
    )
    p.add_argument(
        "--version", default = "latest", help = "new transformers release (default: PyPI latest)"
    )
    p.add_argument(
        "--prev", default = "studio", help = "'studio' (its default tiers) or a release for the sidecar"
    )
    p.add_argument("--set", action = "append", choices = (*M.SETS, "all"))
    p.add_argument("--models", help = "comma-separated model keys (overrides --set)")
    p.add_argument("--steps", type = int, default = 5)
    p.add_argument(
        "--only-steps",
        default = "",
        help = "run just these step ids, e.g. route,mask_probe (CPU pre-check)",
    )
    p.add_argument(
        "--repo", default = None, help = "local unslothai/unsloth clone (default $WORKSPACE/unsloth)"
    )
    p.add_argument("--sha")
    p.add_argument("--ref", default = "main")
    p.add_argument(
        "--merge-prs", default = "", help = "PR numbers merged onto the build, e.g. 19335,19322"
    )
    p.add_argument("--builds", default = "", help = "several builds: 'main=main;fix=main+19335+19322'")
    p.add_argument("--label", default = None)
    p.add_argument("--install-home", help = "an installed Studio home (skips the install)")
    p.add_argument("--out")
    p.add_argument("--sequential-arms", action = "store_true")
    p.add_argument(
        "--prepare-only", action = "store_true", help = "install, pin, materialise; no GPU steps"
    )
    p.add_argument(
        "--remote",
        choices = ("none", "colab"),
        default = "none",
        help = "colab: one VM per call (bf16 training: no Kaggle T4x2 tier fits)",
    )
    p.add_argument("--gpu", default = "L4", help = "remote tier: L4 | A100 | G4")
    p.add_argument("--remote-dry-run", action = "store_true")
    p.add_argument(
        "--merge-from",
        default = "",
        help = "comma-separated result dirs: write one merged report, run nothing",
    )
    a = p.parse_args(argv)
    a.set = a.set or ["smoke"]
    a.only_steps = [x for x in a.only_steps.split(",") if x] or None
    return a


def main(argv = None):
    a = parse(list(sys.argv[1:] if argv is None else argv))
    if a.merge_from:
        return merge_main(a)
    gpu_steps = not a.only_steps or set(a.only_steps) - {"route", "mask_probe"}
    if (
        a.remote == "none"
        and gpu_steps
        and not a.prepare_only
        and not a.merge_from
        and (
            os.environ.get("UNSLOTH_NO_LOCAL_GPU") == "1"
            and not os.environ.get("GPU_QUEUE_LOCAL_CHECK_CHILD")
            and not os.environ.get("CUDA_VISIBLE_DEVICES")
        )
    ):
        _log(
            "no local GPU in this session: use --remote colab, a gpu_queue.py lease, or --only-steps route,mask_probe"
        )
        return 2
    if a.prepare_only and a.remote != "none":
        _log("--prepare-only prepares this host; it does not combine with --remote")
        return 2
    try:
        a.pypi_latest = pypi_latest()
    except Exception as e:  # noqa: BLE001
        a.pypi_latest = None
        _log(f"PyPI latest unknown: {e}")
    if a.version == "latest":
        if not a.pypi_latest:
            _log("no --version and PyPI unreachable")
            return 2
        a.version = a.pypi_latest
    out = Path(a.out) if a.out else default_out(a.version)
    todo = M.select(M.load(), a.set, keys = [k for k in (a.models or "").split(",") if k] or None)
    _log(
        f"version {a.version} (PyPI latest {a.pypi_latest}) vs prev {a.prev}; {len(todo)} models: "
        f"{', '.join(m.key for m in todo)}"
    )
    builds_spec = parse_builds(a.builds) or [
        (a.label or "main", a.sha or a.ref, [int(x) for x in a.merge_prs.split(",") if x])
    ]
    if a.remote != "none":
        from studio_regress.tfwatch import remote

        docs = remote.run(a, builds_spec, todo, out)
        if not docs:
            return 2
        doc = merge_remote(out, a, docs)
    else:
        builds = {}
        repo = Path(a.repo or ws() / "unsloth")
        for label, ref, prs in builds_spec:
            if a.install_home:
                install_home, sha = Path(a.install_home), (a.sha or "")
            else:
                sha = prepare_build(repo, ref, prs)
                install_home = install(repo, sha, out / label / "logs")
            t0 = time.time()
            try:
                rows = run_build(a, label, install_home, out, todo)
            except RuntimeError as e:
                if not a.prepare_only:
                    raise
                _log(f"{label}: {e}")
                return 2
            tree = (
                _git(repo, "rev-parse", f"{sha}^{{tree}}", check = False).stdout.strip()
                if sha and not a.install_home
                else None
            )
            builds[label] = {
                "sha": sha,
                "ref": ref,
                "prs": prs,
                "tree": tree or None,
                "rows": rows,
                "counts": V.counts(rows),
                "overall": V.worst([r["verdict"] for r in rows]) if rows else "VOID",
                "wall_s": round(time.time() - t0),
            }
        if a.prepare_only:
            _log("prepared")
            return 0
        doc = write_report(out, a, builds)
    _log(f"overall {doc['overall']} -> {out / 'summary.md'}")
    rows = [r for b in doc["builds"].values() for r in b["rows"]]
    return V.exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
