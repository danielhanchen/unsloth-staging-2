#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

BUILDER = Path(__file__).resolve().parents[2] / "build.py"
spec = importlib.util.spec_from_file_location("studio_frontend_build", BUILDER)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class CargoHomeRemapping(unittest.TestCase):
    def build_flags(
        self,
        explicit,
        lexical = False,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            home = root / "home"
            cargo_home = home / ".cargo" if not explicit else root / "explicit-cargo"
            if lexical:
                anchor = root / "studio"
                anchor.mkdir()
                cargo_home = anchor / ".." / "explicit-cargo"
            target = root / "target"
            flags = []
            cargo_environment = {}

            def run(command, **kwargs):
                if command[0] == "cargo":
                    cargo_environment.update(kwargs["env"])
                    flags.extend(kwargs["env"]["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"))
                    artifact = target / "wasm32-wasip2/release/studio_frontend.wasm"
                    artifact.parent.mkdir(parents = True)
                    artifact.write_bytes(b"build-command test artifact")

            environment = {"CARGO_HOME": str(cargo_home)} if explicit else {}
            with (
                patch.dict(os.environ, environment, clear = True),
                patch.object(Path, "home", return_value = home),
                patch.object(builder.subprocess, "run", side_effect = run),
                patch.object(builder.shutil, "which", return_value = None),
                patch(
                    "sys.argv",
                    [
                        str(BUILDER),
                        "studio-frontend",
                        "--output",
                        str(root / "package"),
                        "--target-dir",
                        str(target),
                    ],
                ),
            ):
                builder.main()
            self.assertIn(f"--remap-path-prefix={cargo_home.resolve()}=/cargo-home", flags)
            if lexical:
                self.assertEqual(cargo_environment["CARGO_HOME"], str(cargo_home.resolve()))

    def test_default_cargo_home_is_remapped(self):
        self.build_flags(explicit = False)

    def test_explicit_cargo_home_is_remapped(self):
        self.build_flags(explicit = True)

    def test_lexical_cargo_home_is_canonicalized_before_build(self):
        self.build_flags(explicit = True, lexical = True)


if __name__ == "__main__":
    unittest.main()
