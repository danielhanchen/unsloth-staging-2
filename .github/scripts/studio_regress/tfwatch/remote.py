"""Send a transformers-watch run to Colab / Kaggle: one VM job per call, every build of the call in
it (each build's Studio is installed once on the VM, both arms share its GPU), results back as the
tfw_out artifact. The local report is written from the returned results.json."""

from __future__ import annotations

import json
import shlex
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
# --gpu -> VRAM reservation that lands on that tier (cloud_pool picks the cheapest tier that fits)
GPU_GB = {"T4": 12.0, "L4": 20.0, "A100": 36.0, "A100-HM": 70.0, "A100-80": 70.0, "G4": 90.0}
SETUP_S = 1800  # clone + Studio install (+ sidecar) per build, cold
PER_MODEL_S = 600  # both arms of one model (parallel arms), tiny
# not imported by the harness modules bundle_files() walks: tiny_make runs as a subprocess, and
# models.load() reads the registry families behind an ImportError fallback
INFRA_TRIES, INFRA_WAIT_S = 3, 300
EXTRA_FILES = ("tiny_make.py", "regression/__init__.py", "regression/registry.py")


def build_bundle(dest):
    from studio_regress import remote_studio
    import io
    import tarfile

    files = remote_studio.bundle_files(SCRIPTS)
    files += sorted(
        str(f.relative_to(SCRIPTS))
        for f in HERE.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts and f.suffix in (".py", ".toml")
    )
    for extra in EXTRA_FILES:
        if (SCRIPTS / extra).is_file() and extra not in files:
            files.append(extra)
    with tarfile.open(dest, "w:xz") as tar:
        for rel in files:
            path = SCRIPTS / rel
            if not rel.endswith(".py"):
                tar.add(path, arcname = rel)
                continue
            raw = path.read_bytes()
            try:
                data = remote_studio.strip_comments(raw.decode("utf-8")).encode("utf-8")
            except UnicodeDecodeError:
                data = raw
            info = tar.gettarinfo(str(path), arcname = rel)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return Path(dest)


def watch_args(a, builds_spec, todo):
    spec = ";".join(
        f"{label}={'+'.join([ref] + [str(n) for n in prs])}" for label, ref, prs in builds_spec
    )
    args = [
        "--version",
        a.version,
        "--prev",
        a.prev,
        "--steps",
        str(a.steps),
        "--builds",
        spec,
        "--models",
        ",".join(m.key for m in todo),
    ]
    if a.sequential_arms:
        args.append("--sequential-arms")
    if getattr(a, "only_steps", None):
        args += ["--only-steps", ",".join(a.only_steps)]
    return args


def job(a, builds_spec, todo, bundle, run_id):
    gb = GPU_GB.get(a.gpu, 20.0)
    est = int(len(builds_spec) * (SETUP_S + PER_MODEL_S * max(1, len(todo))))
    args = watch_args(a, builds_spec, todo)
    if any(" " in x for x in args):
        raise ValueError("watch args may not contain spaces")
    from studio_regress import remote_studio

    return {
        "id": "tfw-" + run_id,
        "script": str(HERE / "remote_driver.py"),
        "files": [str(bundle)],
        "argv": ["--bundle", Path(bundle).name, "--watch-args", " ".join(args)],
        "gb": gb,
        "dtype": "bf16",
        "ram_gb": 24.0,
        "disk_gb": 60.0 + 20.0 * len(builds_spec),
        "est_s": est,
        "class": "train",
        "torch": "none",
        "requirements": remote_studio.remote_requirements(),  # the install path imports the kit
        "share": False,
        "perf": False,
        "shared_models": True,
        "artifacts": ["tfw_out"],
        "artifact_max": 200 * 1024 * 1024,
        "artifact_upload": True,
        "artifact_prefix": f"runs/{time.strftime('%Y%m%dT%H%M', time.gmtime())}-tfw-{run_id}",
        "timeout_s": int(est * 2 + 1800),
        "what": f"transformers-watch {a.version} {'+'.join(b[0] for b in builds_spec)} on {a.gpu}"[
            :80
        ],
    }


def run(
    a,
    builds_spec,
    todo,
    out,
    dispatch = None,
    log = print,
    sleep = time.sleep,
):
    """[results doc] from the VM (empty list when the remote run returned nothing)."""
    out = Path(out)
    run_id = uuid.uuid4().hex[:8]
    work = out / "remote" / run_id
    work.mkdir(parents = True, exist_ok = True)
    bundle = build_bundle(work / "tfw_bundle.tar.xz")
    j = job(a, builds_spec, todo, bundle, run_id)
    (work / "job.json").write_text(
        json.dumps({k: v for k, v in j.items() if k != "files"}, indent = 1)
    )
    log(
        f"[transformers-watch] remote job {j['id']} on {a.gpu} ({j['gb']} GB): {shlex.join(j['argv'][2:])}"
    )
    if dispatch is None:
        import cloud_pool
        dispatch = cloud_pool.dispatch
    backend = "colab"  # every job is bf16 (Studio training); Kaggle's T4x2 is fp16 / fp32 only
    for attempt in range(1, INFRA_TRIES + 1):
        res = dispatch(j, backend = backend, dry_run = getattr(a, "remote_dry_run", False))
        (work / "dispatch.json").write_text(json.dumps(res, indent = 1, default = str))
        if res.get("status") in ("PASS", "FAIL", "DRY_RUN") or attempt == INFRA_TRIES:
            break
        # no machine / lost VM: infrastructure, not a verdict; a release watcher must not give up on one refusal
        log(
            f"[transformers-watch] remote {res.get('status')}: {str(res.get('reason') or '')[:200]}; "
            f"retry {attempt}/{INFRA_TRIES - 1} in {INFRA_WAIT_S}s"
        )
        sleep(INFRA_WAIT_S)
    log(
        f"[transformers-watch] remote {res.get('status')} on {res.get('backend')} {res.get('tier')} "
        f"rc={res.get('rc')} outdir={res.get('outdir')}"
    )
    docs = []
    for p in res.get("artifacts") or []:
        p = Path(p)
        if p.name == "results.json" and p.parent.name == "tfw_out":
            docs.append(json.loads(p.read_text()))
            dest = out / "remote_out" / run_id
            dest.mkdir(parents = True, exist_ok = True)
            import shutil

            shutil.copytree(p.parent, dest, dirs_exist_ok = True)
    if not docs:
        tail = ((res.get("result") or {}).get("tail") or "")[-1500:]
        log(f"[transformers-watch] remote returned no results.json: {res.get('reason', '')} {tail}")
    return docs
