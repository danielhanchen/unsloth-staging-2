# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

import tomllib
import unittest
from unittest import mock

import verify_sdk


class SdkDistributionTests(unittest.TestCase):
    def test_template_builds_a_component_and_pins_the_packaged_sdk(self):
        template = verify_sdk.ROOT / "crates/mimir-plugin-sdk/template"
        manifest = tomllib.loads((template / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["artifact"], "plugin.wasm")
        cargo = tomllib.loads((template / "Cargo.toml").read_text())
        self.assertEqual(cargo["dependencies"]["mimir-plugin-sdk"], f"={verify_sdk.SDK_VERSION}")
        self.assertEqual(cargo["lib"]["crate-type"], ["cdylib"])
        self.assertTrue((template / "src/lib.rs").is_file())

    def test_frontend_is_standalone_and_pins_packaged_sdk_contract(self):
        fixture = verify_sdk.ROOT / "tools/quality/fixtures/external-frontend"
        cargo = tomllib.loads((fixture / "Cargo.toml").read_text())
        self.assertIn("workspace", cargo)
        self.assertEqual(cargo["dependencies"]["mimir-plugin-sdk"], f"={verify_sdk.SDK_VERSION}")
        self.assertFalse(
            any(
                name.startswith("mimir-") and name != "mimir-plugin-sdk"
                for name in cargo["dependencies"]
            )
        )
        manifest = tomllib.loads((fixture / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["lifetime"], "runtime")
        self.assertEqual(manifest["frontends"], ["headless"])

    def test_a_missing_wasm_tools_is_named_before_any_build(self):
        with mock.patch.object(verify_sdk.shutil, "which", return_value = None):
            message = verify_sdk.missing_tools()
        self.assertIn("wasm-tools is not on PATH", message)
        self.assertIn("external_frontend_cli", message)
        with mock.patch.object(verify_sdk.shutil, "which", return_value = "/bin/wasm-tools"):
            self.assertIsNone(verify_sdk.missing_tools())


if __name__ == "__main__":
    unittest.main()
