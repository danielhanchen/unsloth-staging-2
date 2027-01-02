#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
WIT = ROOT / "crates/mimir-plugin/testdata/compatibility/contracts"
PACKAGE = "mimir:compatibility-worlds"

CASES = [
    ("host provider additive minor", "host-provider-prev", "host-provider-additive", True),
    (
        "host provider incompatible major/signature",
        "host-provider-prev",
        "host-provider-breaking",
        False,
    ),
    ("guest callback compatible patch", "guest-callback-prev", "guest-callback-patch", True),
    (
        "guest callback newly required function",
        "guest-callback-prev",
        "guest-callback-required",
        False,
    ),
    (
        "guest callback incompatible major/signature",
        "guest-callback-prev",
        "guest-callback-breaking",
        False,
    ),
]


def main() -> int:
    for label, previous, new, expected in CASES:
        command = [
            "wasm-tools",
            "component",
            "semver-check",
            "--color",
            "never",
            "--prev",
            f"{PACKAGE}/{previous}",
            "--new",
            f"{PACKAGE}/{new}",
            str(WIT),
        ]
        result = subprocess.run(command, cwd = ROOT, text = True, capture_output = True)
        passed = result.returncode == 0
        print(f"{label}: {'compatible' if passed else 'incompatible'}")
        if passed != expected:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            return 1
    print(f"Verified {len(CASES)} directional capability SemVer edges")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
