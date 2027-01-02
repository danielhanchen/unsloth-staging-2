#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Build fresh production components across target roots and Cargo-home spellings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument(
        "--out",
        type = Path,
        required = True,
        help = "Evidence/cache parent; each invocation creates a fresh workload directory.",
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    repo = source.parents[1]
    workload = "studio-repro-" + uuid.uuid4().hex[:12]
    out = args.out.resolve() / workload
    out.mkdir(parents = True)
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo").resolve()
    anchor = out / "alias-anchor"
    anchor.mkdir()
    lexical_home = anchor / os.path.relpath(cargo_home, anchor)
    report = {
        "workload_id": workload,
        "toolchain": subprocess.check_output(["rustc", "--version"], text = True).strip(),
        "builds": [],
    }
    try:
        for name, home, target in [
            ("canonical", cargo_home, out / "first-target"),
            ("lexical", lexical_home, out / "different" / "nested-target"),
        ]:
            assert not target.exists(), "production regression requires a fresh target"
            package = out / (name + "-package")
            command = [
                sys.executable,
                str(source.parent / "build.py"),
                source.name,
                "--output",
                str(package),
                "--target-dir",
                str(target),
            ]
            env = dict(os.environ, CARGO_HOME = str(home))
            log = out / (name + ".build.log")
            record = {
                "name": name,
                "argv": command,
                "cwd": str(repo),
                "cargo_home": str(home),
                "target": str(target),
                "log": str(log),
            }
            report["builds"].append(record)
            with log.open("w", encoding = "utf-8") as stream:
                result = subprocess.run(
                    command,
                    cwd = repo,
                    env = env,
                    stdout = stream,
                    stderr = subprocess.STDOUT,
                    timeout = 1000,
                )
            record["exit_code"] = result.returncode
            assert result.returncode == 0, f"production build failed; see {log}"
            record["package"] = str(package)
            record["artifacts"] = {
                name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                for name in ["mimir-plugin.toml", "plugin.wasm"]
            }
        first, second = [Path(build["package"]) for build in report["builds"]]
        for artifact in ["mimir-plugin.toml", "plugin.wasm"]:
            assert (
                (first / artifact).read_bytes() == (second / artifact).read_bytes()
            ), f"{artifact} differs across fresh targets/Cargo-home spellings; see {out}"
        report["status"] = "passed"
    except BaseException as error:
        report.update(status = "failed", error = repr(error))
        raise
    finally:
        path = out / "report.json"
        path.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(
            json.dumps({"workload_id": workload, "status": report["status"], "report": str(path)}),
            flush = True,
        )


if __name__ == "__main__":
    main()
