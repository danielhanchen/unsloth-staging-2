#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Provider-free project preview through the installed production plugin."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from smoke import Frontend


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mimir", type = Path, required = True)
    parser.add_argument("--package", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-project-files-" + uuid.uuid4().hex[:12])
    project, agent = out / "project", out / "agent"
    project.mkdir(parents = True)
    agent.mkdir()
    env = {key: os.environ[key] for key in ("HOME", "PATH") if key in os.environ}
    env.update(
        MIMIR_CODING_AGENT_DIR = str(agent),
        MIMIR_DISABLE_MODELS_FETCH = "1",
        MIMIR_MODELS_PATH = str(agent / "no-live-models.json"),
        NO_COLOR = "1",
        RAYON_NUM_THREADS = "4",
    )
    trace, frontend = [], None
    report = {
        "status": "running",
        "project": str(project),
        "checks": [],
        "plugin_sha256": hashlib.sha256((package / "plugin.wasm").read_bytes()).hexdigest(),
    }
    (project / "src").mkdir()
    (project / "src/naïve file.rs").write_text('fn main() { println!("🦙"); }\n', encoding = "utf-8")
    (project / "README.md").write_text(
        "# Project fixture\n\nReadable **Markdown**.\n", encoding = "utf-8"
    )
    (project / ".hidden").write_text("hidden", encoding = "utf-8")
    (project / ".git").mkdir()
    (project / ".git/private-marker").write_text("excluded", encoding = "utf-8")
    (project / "binary.bin").write_bytes(b"binary\0bytes")
    (project / "invalid.txt").write_bytes(b"invalid\xff")
    large = "a🦙line\n" * 40000
    (project / "large.rs").write_text(large, encoding = "utf-8")
    (project / "newlines.txt").write_text("\n" * 12000, encoding = "utf-8")
    (out / "private.txt").write_text("outside-root", encoding = "utf-8")
    (project / "outside-link").symlink_to(out / "private.txt")
    (project / "outside-dir").symlink_to(out, target_is_directory = True)
    os.mkfifo(project / "pipe")
    many = project / "many"
    many.mkdir()
    for index in range(520):
        (many / f"item-{index:04}.txt").write_text("bounded", encoding = "utf-8")
    root = {"project_path": str(project)}
    try:
        installed = subprocess.run(
            [str(binary), "plugin", "install", str(package)],
            cwd = project,
            env = env,
            capture_output = True,
            timeout = 180,
        )
        (out / "install.stderr.log").write_bytes(installed.stderr)
        assert installed.returncode == 0, installed.stderr.decode(errors = "replace")
        frontend = Frontend(binary, env, project, out, "project-files", trace)
        before = frontend.call("list")
        listing = frontend.call("project_directory", root)
        entries = {entry["name"]: entry for entry in listing["entries"]}
        assert ".hidden" not in entries and not listing["truncated"]
        assert entries["outside-link"]["kind"] == "symlink" and entries["pipe"]["kind"] == "other"
        hidden = frontend.call("project_directory", {**root, "show_hidden": True})
        assert ".hidden" in [entry["name"] for entry in hidden["entries"]]
        clipped = frontend.call("project_directory", {**root, "path": "many"})
        assert len(clipped["entries"]) == 512 and clipped["truncated"]
        search = frontend.call("project_search", {**root, "query": "naïve"})
        assert [entry["path"] for entry in search["entries"]] == ["src/naïve file.rs"]
        assert not frontend.call(
            "project_search", {**root, "query": "private-marker", "show_hidden": True}
        )["entries"]
        assert not frontend.call("project_search", {**root, "query": ".hidden"})["entries"]
        assert frontend.call("project_search", {**root, "query": ".hidden", "show_hidden": True})[
            "entries"
        ]
        capped = frontend.call("project_search", {**root, "query": "item-"})
        assert len(capped["entries"]) == 100 and capped["truncated"]
        report["checks"].append(
            "directory/search bounds, Unicode paths, explicit hidden visibility and excluded VCS recursion"
        )
        for path in ["../private.txt", "/etc/passwd", "src/../README.md", "src//a"]:
            frontend.call("project_file", {**root, "path": path}, error = "invalid")
        frontend.call("project_directory", {**root, "path": "outside-dir"}, error = "denied")
        for path, kind in [
            ("binary.bin", "binary"),
            ("invalid.txt", "unsupported"),
            ("outside-link", "unsupported"),
            ("pipe", "unsupported"),
        ]:
            content = frontend.call("project_file", {**root, "path": path})
            assert (
                content["kind"] == kind
                and content["text"] is None
                and content["next_offset"] is None
            ), content
        report["checks"].append(
            "traversal and symlink confinement; FIFO, binary and unsupported encoding return without reads"
        )
        first = frontend.call("project_file", {**root, "path": "large.rs", "limit": 131073})
        assert first["kind"] == "text" and first["text"].count("\n") <= 4096
        assert first["next_offset"] == len(first["text"].encode())
        second = frontend.call(
            "project_file",
            {
                **root,
                "path": "large.rs",
                "offset": first["next_offset"],
                "revision": first["revision"],
            },
        )
        combined = first["text"] + second["text"]
        assert large.startswith(combined)
        boundary = frontend.call("project_file", {**root, "path": "large.rs", "limit": 4})
        assert boundary["text"] == "a" and boundary["next_offset"] == 1
        lines = frontend.call("project_file", {**root, "path": "newlines.txt"})
        assert len(lines["text"]) == 4096 and lines["next_offset"] == 4096
        (project / "large.rs").write_text("changed\n", encoding = "utf-8")
        frontend.call(
            "project_file",
            {
                **root,
                "path": "large.rs",
                "offset": first["next_offset"],
                "revision": first["revision"],
            },
            error = "conflict",
        )
        current = frontend.call("project_file", {**root, "path": "large.rs", "limit": 4})
        previous_stat = (project / "large.rs").stat()
        (project / "large.rs").write_text("updated\n", encoding = "utf-8")
        os.utime(
            project / "large.rs",
            ns = (previous_stat.st_atime_ns, previous_stat.st_mtime_ns + 1_000_000_000),
        )
        frontend.call(
            "project_file",
            {
                **root,
                "path": "large.rs",
                "offset": current["next_offset"],
                "revision": current["revision"],
            },
            error = "conflict",
        )
        report["checks"].append(
            "UTF-8 byte and line bounded sections preserve content; truncation and equal-size edits with changed mtime require reload"
        )
        responses = frontend.burst(
            [
                ("project_search", {**root, "query": "item-"}),
                ("ping", {}),
                ("project_file", {**root, "path": "pipe"}),
                ("ping", {}),
            ]
        )
        assert len(responses) == 4
        assert frontend.call("list") == before, "Browsing must not create a conversation"
        frontend.finish()
        report["checks"].append(
            "concurrent searches/special-file previews and ping complete without conversation creation"
        )
        report["status"] = "passed"
    except BaseException as error:
        report.update(status = "failed", error = repr(error))
        raise
    finally:
        if frontend is not None:
            frontend.cleanup()
        (out / "stdio.json").write_text(json.dumps(trace, indent = 2), encoding = "utf-8")
        (out / "report.json").write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()
