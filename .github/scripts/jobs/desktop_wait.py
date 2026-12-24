#!/usr/bin/env python3
"""Real Unsloth Desktop (Tauri) CPU while a chat reply is pending: pre-fix frontend vs this tree (#24446).

Staging leg (Linux under Xvfb, Windows WebView2, macOS WKWebView; mac_desktop_wait.py on Apple Silicon):
one measurement-only shell (own bundle id, UIPERF_HOME profile root, injected driver script; unsigned debug
build, no signing / notarization / updater keys) embeds the pre-fix frontend (--pre-ref) and this tree's,
a Studio backend is installed from this tree, and _desk_bench.py measures both builds.

    python jobs/desktop_wait.py --out job.json [--pre-ref SHA] [--materials solid,liquid-3d] [--reps 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import secrets
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import JobRecorder  # noqa: E402

WIN, MAC = os.name == "nt", sys.platform == "darwin"
PRE_FIX = (
    "c3f6e49c3caab845a206192589281edfb80c12f0"  # main before #24490 / #24491 / #24499 / #24513
)


def sh(
    cmd,
    cwd = None,
    env = None,
    timeout = 3600,
    check = True,
):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush = True)
    r = subprocess.run(cmd, cwd = cwd, env = env, timeout = timeout, shell = isinstance(cmd, str))
    if check and r.returncode:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


def patch_shell(tauri: Path):
    """Measurement-only edits: separate identity and profile, plus the driver script plugin."""
    conf = tauri / "tauri.conf.json"
    s = conf.read_text(encoding = "utf-8")
    if '"ai.unsloth.uiperfbench"' not in s:
        conf.write_text(
            s.replace(
                '"identifier": "ai.unsloth.studio"', '"identifier": "ai.unsloth.uiperfbench"'
            ),
            encoding = "utf-8",
        )
    for f in (tauri / "src").rglob("*.rs"):
        t = f.read_text(encoding = "utf-8")
        if "dirs::home_dir()" in t:
            f.write_text(t.replace("dirs::home_dir()", "crate::uiperf_home()"), encoding = "utf-8")
    main = tauri / "src" / "main.rs"
    m = main.read_text(encoding = "utf-8")
    if "uiperf_bench_plugin" not in m:
        anchor = "        .plugin(tauri_plugin_opener::init())\n"
        if m.count(anchor) != 1:
            raise SystemExit("main.rs: plugin anchor not found once")
        m = (
            m.replace(anchor, anchor + "        .plugin(uiperf_bench_plugin())\n")
            + """
pub(crate) fn uiperf_home() -> Option<std::path::PathBuf> {
    std::env::var_os("UIPERF_HOME").map(std::path::PathBuf::from).or_else(dirs::home_dir)
}

fn uiperf_bench_plugin<R: tauri::Runtime>() -> tauri::plugin::TauriPlugin<R> {
    let js = std::env::var("UIPERF_BENCH_JS").ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    tauri::plugin::Builder::new("uiperfbench").js_init_script(js).build()
}
"""
        )
        main.write_text(m, encoding = "utf-8")


def refuse_unsaved_work(repo: Path):
    """The job checks out the pre-fix studio/frontend, cleans its src and patches src-tauri: fine on a throwaway CI
    checkout, but on a developer's it would drop uncommitted Studio work, so stop there."""
    if os.environ.get("GITHUB_ACTIONS"):
        return
    r = subprocess.run(
        ["git", "status", "--porcelain", "--", "studio"], cwd = repo, capture_output = True, text = True
    )
    if r.returncode or r.stdout.strip():
        raise SystemExit(
            f"{repo}: commit or stash the changes under studio/ first (this job overwrites them)\n"
            f"{(r.stderr or r.stdout)[:400]}"
        )


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action = "store_true", help = "accepted for the staging leg; no effect")
    ap.add_argument("--out", default = "outputs/jobs/desktop_wait.json")
    ap.add_argument("--pre-ref", default = PRE_FIX)
    ap.add_argument("--materials", default = "solid,liquid-3d")
    ap.add_argument("--reps", type = int, default = 2)
    a = ap.parse_args()
    a._job, a.model, a.backend, a.max_steps = "desktop_wait", "-", "desktop", 0
    repo = Path.cwd()
    refuse_unsaved_work(repo)
    tmp = Path(os.environ.get("RUNNER_TEMP") or (repo / ".desk_tmp")).resolve() / "desk"
    tmp.mkdir(parents = True, exist_ok = True)
    with JobRecorder(a, backend_hint = "desktop") as rec:
        rec.summary(os = platform.platform(), pre_ref = a.pre_ref)
        tauri, front = repo / "studio" / "src-tauri", repo / "studio" / "frontend"
        if not MAC and not WIN:
            sh(
                "bash .github/scripts/retry-with-apt-lock.sh sudo sh -c 'apt-get update -qq && apt-get install -y -qq "
                "libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev libxdo-dev libssl-dev patchelf xvfb "
                "fonts-noto-color-emoji'",
                cwd = repo,
            )
        # Backend: a Studio from this tree, isolated (no PATH, registry or shortcut edits with a home set).
        studio = tmp / "studio"
        env = dict(
            os.environ,
            UNSLOTH_STUDIO_HOME = str(studio),
            UNSLOTH_SKIP_AUTOSTART = "1",
            UNSLOTH_NONINTERACTIVE = "1",
            UV_NO_MODIFY_PATH = "1",
        )
        t0 = time.time()
        if WIN:
            rc = sh(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    "install.ps1",
                    "--local",
                    "--no-torch",
                ],
                cwd = repo,
                env = env,
                check = False,
            )
        else:
            rc = sh(["bash", "install.sh", "--local", "--no-torch"], cwd = repo, env = env, check = False)
        rec.summary(install_s = round(time.time() - t0))
        if not rec.check("studio_installed", rc == 0 and (studio / "bin").is_dir(), f"rc={rc}"):
            return
        # Frontends: this tree's (install built it) and the pre-fix one, built over the same node_modules.
        if not (front / "dist" / "index.html").exists():
            sh("npx vite build --logLevel warn", cwd = front)
        dists = {"head": tmp / "dist_head", "pre": tmp / "dist_pre"}
        shutil.rmtree(dists["head"], ignore_errors = True)
        shutil.copytree(front / "dist", dists["head"])
        sh(
            ["git", "fetch", "-q", "--depth=1", "https://github.com/unslothai/unsloth", a.pre_ref],
            cwd = repo,
        )
        sh(["git", "checkout", "-q", a.pre_ref, "--", "studio/frontend"], cwd = repo)
        try:
            rc = sh("npx vite build --logLevel warn", cwd = front, check = False)
            shutil.rmtree(dists["pre"], ignore_errors = True)
            if rc == 0:
                shutil.copytree(front / "dist", dists["pre"])
        finally:
            sh(["git", "checkout", "-q", "HEAD", "--", "studio/frontend"], cwd = repo)
            sh(["git", "clean", "-fdq", "--", "studio/frontend/src"], cwd = repo)
        if not rec.check("pre_frontend_built", rc == 0, a.pre_ref):
            return
        # One shell, two embedded frontends (frontendDist is compiled in).
        patch_shell(tauri)
        exe = "unsloth-studio.exe" if WIN else "unsloth-studio"
        bins = {}
        cenv = dict(
            os.environ,
            CARGO_TARGET_DIR = str(tmp / "target"),
            TAURI_SIGNING_PRIVATE_KEY = "",
            TAURI_SIGNING_PRIVATE_KEY_PASSWORD = "",
        )
        for side in ("pre", "head"):
            shutil.rmtree(front / "dist", ignore_errors = True)
            shutil.copytree(dists[side], front / "dist")
            (tauri / "src" / "main.rs").touch()
            (tauri / "build.rs").touch()
            t0 = time.time()
            sh(["cargo", "build", "-q"], cwd = tauri, env = cenv)
            bins[side] = tmp / f"{side}-{exe}"
            shutil.copy2(tmp / "target" / "debug" / exe, bins[side])
            rec.summary(**{f"cargo_{side}_s": round(time.time() - t0)})
        shutil.rmtree(front / "dist", ignore_errors = True)
        shutil.copytree(dists["head"], front / "dist")
        hashes = {s: sha256(b) for s, b in bins.items()}
        if not rec.check("two_distinct_builds", hashes["pre"] != hashes["head"], hashes):
            return
        # Bench.
        sh([sys.executable, "-m", "pip", "install", "-q", "playwright", "psutil", "pillow"])
        xvfb = None
        extra = []
        if not MAC and not WIN:
            xvfb = subprocess.Popen(
                ["Xvfb", ":99", "-screen", "0", "1600x1000x24", "-nolisten", "tcp"]
            )
            time.sleep(2)
            extra = ["--display", ":99"]
        if MAC:
            extra = [
                "--extra-names",
                "com.apple.WebKit.WebContent,com.apple.WebKit.GPU,com.apple.WebKit.Networking",
            ]
        pw = secrets.token_urlsafe(12)
        outdir = Path(a.out).resolve().parent
        rows = {}
        try:
            for side in ("pre", "head"):
                res = outdir / f"desktop_wait_{side}_{platform.system().lower()}.json"
                sh(
                    [
                        sys.executable,
                        str(HERE / "_desk_bench.py"),
                        "--bin",
                        str(bins[side]),
                        "--studio-root",
                        str(studio),
                        "--password",
                        pw,
                        "--label",
                        side,
                        "--out",
                        str(res),
                        "--materials",
                        a.materials,
                        "--reps",
                        str(a.reps),
                        "--workdir",
                        str(tmp / "work"),
                        "--send-after",
                        "20",
                        "--load-timeout",
                        "240",
                        *extra,
                    ],
                    check = False,
                    timeout = 2400,
                )
                rows[side] = json.loads(res.read_text(encoding = "utf-8")) if res.exists() else []
        finally:
            if xvfb:
                xvfb.terminate()
        med = {}
        for side, rs in rows.items():
            for mat in a.materials.split(","):
                key = "with_windowserver" if MAC else "total"
                w = [
                    r["wait"][key]
                    for r in rs
                    if r.get("material") == mat and r.get("wait", {}).get(key) is not None
                ]
                i = [
                    r["idle"][key]
                    for r in rs
                    if r.get("material") == mat and r.get("idle", {}).get(key) is not None
                ]
                med[f"{side}_{mat}_wait"] = statistics.median(w) if w else None
                med[f"{side}_{mat}_idle"] = statistics.median(i) if i else None
                st = [r["wait_state"] for r in rs if r.get("material") == mat and "wait_state" in r]
                if st:
                    med[f"{side}_{mat}_state"] = {
                        k: st[-1].get(k)
                        for k in ("frame", "static", "glass", "dpr", "classes", "anims")
                    }
        rec.summary(**med)
        errs = [
            f"{s}/{r.get('material')}: {r['error']}"
            for s, rs in rows.items()
            for r in rs
            if r.get("error")
        ]
        want = 2 * len(a.materials.split(",")) * a.reps
        got = sum(1 for rs in rows.values() for r in rs if "wait" in r)
        rec.check(
            "every_run_reached_pending", got == want and not errs, f"{got}/{want}; {errs[:4]}"
        )
        for mat in a.materials.split(","):
            p, h = med.get(f"pre_{mat}_wait"), med.get(f"head_{mat}_wait")
            # 2 points of slack: two 8 s windows on a shared runner move that much at a few percent.
            rec.check(
                f"head_not_costlier_{mat}",
                p is not None and h is not None and h <= p * 1.1 + 2,
                f"pre {p} -> head {h} (% of a core, app tree{' + WindowServer' if MAC else ''})",
            )


if __name__ == "__main__":
    main()
