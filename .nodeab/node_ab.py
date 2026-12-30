"""Staging evidence: managed Node base pin vs head pin. Modes: check | bench."""

import argparse, hashlib, json, os, pathlib, shutil, statistics as st, subprocess, sys, time

ROOT = pathlib.Path.cwd()
STUDIO = ROOT / "studio"
FE = STUDIO / "frontend"
OXC = STUDIO / "backend/core/data_recipe/oxc-validator"
WIN = os.name == "nt"
T = pathlib.Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "node_ab"
fails = []


def ok(
    name,
    cond,
    detail = "",
):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush = True)
    if not cond:
        fails.append(name)


def node(d):
    return d / ("node.exe" if WIN else "bin/node")


def npm(d):
    return [
        str(node(d)),
        str(
            d
            / ("node_modules/npm/bin/npm-cli.js" if WIN else "lib/node_modules/npm/bin/npm-cli.js")
        ),
    ]


def env(d):
    return dict(os.environ, PATH = str(d if WIN else d / "bin") + os.pathsep + os.environ["PATH"])


CPU = []


def cpu():
    if WIN:
        return 0.0
    import resource

    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def run(
    cmd,
    d = None,
    cwd = None,
    stdin = None,
):
    c0 = cpu()
    t = time.perf_counter()
    r = subprocess.run(
        [str(c) for c in cmd],
        cwd = cwd,
        env = env(d) if d else None,
        input = stdin,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
    )
    s = time.perf_counter() - t
    CPU.append(cpu() - c0)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:], flush = True)
    return r, s


def pin(p):
    return json.loads(pathlib.Path(p).read_text())["default_version"]


def check(a):
    """The state Studio's own install/update left behind."""
    d = pathlib.Path.home() / ".unsloth" / "node"
    want = pin(a.pins)
    meta = json.loads((d / "UNSLOTH_NODE_PREBUILT_INFO.json").read_text())
    ok("metadata version", meta["version"] == want, f"{meta['version']} want {want}")
    pins = json.loads(pathlib.Path(a.pins).read_text())["versions"][want]
    ok(
        "metadata sha256 is the pin",
        meta["sha256"] == pins[meta["asset"]],
        f"{meta['asset']} {meta['sha256']}",
    )
    r, _ = run([node(d), "--version"])
    ok("node runs", r.stdout.strip() == "v" + want, r.stdout.strip())
    r, _ = run([*npm(d), "--version"], d)
    ok("npm runs", r.returncode == 0 and int(r.stdout.split(".")[0]) >= 11, r.stdout.strip())
    shim = d / ("npm.cmd" if WIN else "bin/npm")
    r = subprocess.run(
        f'"{shim}" ping --registry=https://registry.npmjs.org'
        if WIN
        else [str(shim), "ping", "--registry=https://registry.npmjs.org"],
        shell = WIN,
        env = env(d),
        capture_output = True,
        text = True,
    )
    ok(
        "npm shim reaches the registry",
        r.returncode == 0,
        (r.stdout + r.stderr).strip().replace("\n", " | ")[-200:],
    )
    dist = FE / "dist"
    css = max([p.stat().st_size for p in dist.glob("assets/*.css")] or [0])
    ok("frontend dist built", (dist / "index.html").is_file() and css > 100000, f"max css {css}")
    r, _ = run(
        [node(d), OXC / "validate.mjs"],
        d,
        stdin = json.dumps({"codes": ["const a = 1;", "const = ;"], "lang": "js", "mode": "syntax"}),
    )
    print(r.stdout[:600])
    ok("oxc validator", r.returncode == 0 and '"is_valid":true' in r.stdout.replace(" ", ""))
    left = [p.name for p in d.parent.glob(".node.old-*")]
    ok("no leftover old Node", not left, str(left))
    if a.log:
        text = pathlib.Path(a.log).read_text(encoding = "utf-8", errors = "replace")
        for l in text.splitlines():
            if any(k in l.lower() for k in ("node", "frontend", "npm")):
                print("  LOG", l[:220])
        ok(
            "no failure in log",
            "existing isolated Node kept" not in text and "Node install failed" not in text,
        )
        if a.frontend == "built":
            ok(
                "setup built the frontend",
                any("frontend" in l and "built" in l for l in text.splitlines()),
            )
        if a.frontend == "current":
            ok(
                "frontend not rebuilt",
                any("frontend" in l and "up to date" in l for l in text.splitlines()),
            )
    m = node(d).stat().st_mtime_ns
    stamp = T / "stamp.json"
    T.mkdir(parents = True, exist_ok = True)
    if a.same_as_before:
        ok("second update left Node alone", json.loads(stamp.read_text()) == [m, meta["sha256"]])
    stamp.write_text(json.dumps([m, meta["sha256"]]))


def tree(d):
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        h.update(p.relative_to(d).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def bench(a):
    pins_file = STUDIO / "node_prebuilt_pins.json"
    arms = {
        "base": (a.base, T / "b/node"),
        "base2": (a.base, T / "b2/node"),
        "head": (a.pins, T / "h/node"),
    }
    data = {}
    rec = lambda k, arm, s: data.setdefault(k, {}).setdefault(arm, []).append(s)

    def order(i):
        n = list(arms)
        k = i % 3
        n = n[k:] + n[:k]
        return n if i % 2 == 0 else n[::-1]

    orig = pins_file.read_bytes()

    def inst(arm, *x):
        src, d = arms[arm]
        pins_file.write_bytes(pathlib.Path(src).read_bytes())
        try:
            return run(
                [sys.executable, STUDIO / "install_node_prebuilt.py", "--install-dir", d, *x]
            )
        finally:
            pins_file.write_bytes(orig)

    for i in range(a.installs):
        for arm in order(i):
            shutil.rmtree(arms[arm][1].parent, ignore_errors = True)
            r, s = inst(arm)
            rec("node fresh install (download+sha+extract)", arm, s)
            if i == 0:
                print(r.stdout[-700:])
                ok(f"{arm} install", r.returncode == 0)
    for i in range(6):
        for arm in order(i):
            r, s = inst(arm)
            rec("node update, nothing to do", arm, s)
            if i == 0:
                ok(f"{arm} no-op", "nothing to do" in r.stdout)
    # A bad digest must still be refused with the new version.
    bad = json.loads(pathlib.Path(a.pins).read_text())
    v = bad["default_version"]
    bad["versions"][v] = {k: "0" * 64 for k in bad["versions"][v]}
    pins_file.write_text(json.dumps(bad))
    d = T / "bad/node"
    r, _ = run([sys.executable, STUDIO / "install_node_prebuilt.py", "--install-dir", d])
    pins_file.write_bytes(orig)
    ok(
        "wrong checksum is refused",
        r.returncode != 0 and not node(d).exists(),
        f"rc={r.returncode}",
    )
    # Upgrade in place, then again.
    d = T / "up/node"
    arms["up"] = (a.base, d)
    inst("up")
    arms["up"] = (a.pins, d)
    r, s = inst("up")
    ok(
        "upgrade in place",
        r.returncode == 0 and run([node(d), "--version"])[0].stdout.strip() == "v" + v,
        f"{s:.1f}s",
    )
    r, s = inst("up")
    ok("second upgrade is a no-op", "nothing to do" in r.stdout, f"{s:.2f}s")
    del arms["up"]
    for i in range(a.starts):
        for arm in order(i):
            d = arms[arm][1]
            rec("node start", arm, run([node(d), "-e", "0"], d)[1])
            rec("npm --version", arm, run([*npm(d), "--version"], d)[1])
    hashes = {}
    run(
        [*npm(arms["base"][1]), "ci", "--no-fund", "--no-audit", "--loglevel=error"],
        arms["base"][1],
        FE,
    )  # warm the npm cache
    for i in range(a.cis):
        for arm in order(i):
            d = arms[arm][1]
            shutil.rmtree(FE / "node_modules", ignore_errors = True)
            r, s = run([*npm(d), "ci", "--no-fund", "--no-audit", "--loglevel=error"], d, FE)
            rec("npm ci, warm cache", arm, s)
            rec("npm ci, CPU time", arm, CPU[-1])
            if i == 0:
                ok(f"{arm} npm ci", r.returncode == 0)
    run([*npm(arms["base"][1]), "run", "build"], arms["base"][1], FE)  # warm disk cache
    for i in range(a.builds):
        for arm in order(i):
            d = arms[arm][1]
            shutil.rmtree(FE / "dist", ignore_errors = True)
            r, s = run([*npm(d), "run", "build"], d, FE)
            rec("npm run build", arm, s)
            rec("npm run build, CPU time", arm, CPU[-1])
            if i == 0:
                ok(f"{arm} build", r.returncode == 0)
            if (FE / "dist").is_dir():
                hashes.setdefault(arm, set()).add(tree(FE / "dist"))
    print("dist hashes", hashes)
    ok("identical frontend output", len(set().union(*hashes.values())) == 1)
    subprocess.run(
        [*npm(arms["head"][1]), "ci", "--no-fund", "--no-audit"],
        cwd = OXC,
        env = env(arms["head"][1]),
        capture_output = True,
    )
    q = json.dumps({"codes": ["const a = 1;"] * 50, "lang": "js", "mode": "syntax"})
    for i in range(a.starts):
        for arm in order(i):
            rec(
                "oxc validate 50 snippets",
                arm,
                run([node(arms[arm][1]), OXC / "validate.mjs"], arms[arm][1], stdin = q)[1],
            )
    print(
        f"\nRESULT {sys.platform} | step | n | base median s | base2 median s (noise) | head median s | head vs base |"
    )
    for k, v in data.items():
        m = {x: st.median(v[x]) for x in v}
        b = st.median(v["base"] + v["base2"])
        print(
            f"RESULT {sys.platform} | {k} | {len(v['head'])} | {m['base']:.3f} | {m['base2']:.3f} ({(m['base2']/m['base']-1)*100:+.1f}%) | {m['head']:.3f} | {(m['head']/b-1)*100:+.1f}% | min base {min(v['base']+v['base2']):.3f} head {min(v['head']):.3f}"
        )
    print("RAW", json.dumps(data))


p = argparse.ArgumentParser()
p.add_argument("mode")
p.add_argument("--pins")
p.add_argument("--base")
p.add_argument("--log")
p.add_argument("--frontend", default = "")
p.add_argument("--same-as-before", action = "store_true")
for n, v in (("installs", 4), ("starts", 20), ("cis", 4), ("builds", 6)):
    p.add_argument("--" + n, type = int, default = v)
a = p.parse_args()
{"check": check, "bench": bench}[a.mode](a)
print("FAILED:", fails) if fails else print("ALL PASS")
sys.exit(bool(fails))
