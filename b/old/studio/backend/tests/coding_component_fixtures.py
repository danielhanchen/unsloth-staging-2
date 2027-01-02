# SPDX-License-Identifier: AGPL-3.0-only
"""A complete catalog for protocol tests with a simulated native process."""

import json
import os
import sys

from core import coding_components as components


def catalog():
    return {
        "runtime_version": components.HOST,
        "packages": [
            {
                "id": plugin_id,
                "version": version,
                "compatible": True,
                "lifetime": lifetime,
                "enabled_frontends": ["headless"],
            }
            for plugin_id, (_, version, lifetime) in components.PLUGINS.items()
        ],
    }


def catalog_script():
    return f"""if sys.argv[1:] == ["plugin","list","--json"]:
    print({json.dumps(catalog())!r})
    sys.exit(0)"""


def program(path, source):
    """This Python source as one file that can be started; Windows needs a .cmd for that."""
    if os.name != "nt":
        path.write_text(f"#!{sys.executable}\n{source}", encoding = "utf-8")
        path.chmod(0o700)
        return str(path)
    script, launcher = path.with_suffix(".py"), path.with_suffix(".cmd")
    script.write_text(source, encoding = "utf-8")
    launcher.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding = "utf-8")
    return str(launcher)


def development_bundle(root):
    for plugin_id, (folder, version, _) in components.PLUGINS.items():
        directory = root / folder
        directory.mkdir(parents = True)
        (directory / "mimir-plugin.toml").write_text(
            f'id = "{plugin_id}"\nversion = "{version}"\nartifact = "plugin.wasm"\n',
            encoding = "utf-8",
        )
        (directory / "plugin.wasm").write_bytes(b"fixture")
    return str(root)
