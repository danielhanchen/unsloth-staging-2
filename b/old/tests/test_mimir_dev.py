"""Offline behavior checks for the local Studio developer launcher."""

import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import Mock, patch

from scripts import mimir_dev as dev


class MimirDevTests(unittest.TestCase):
    plugins = ("studio-frontend", "git-workspace", "studio-sandbox-terminal")
    executable = "mimir.exe" if sys.platform == "win32" else "mimir"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.studio = self.root / "studio"
        self.bundled = self.studio / "mimir"
        self.external = self.root / "mimir"
        for source in (self.bundled, self.external):
            plugin = source / "plugins/build.py"
            plugin.parent.mkdir(parents = True)
            plugin.touch()
        self.enterContext(patch.object(dev, "STUDIO", self.studio))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MIMIR_SOURCE", None)
        os.environ.pop("CARGO_TARGET_DIR", None)

    def launch(self, *args):
        with (
            patch.object(sys, "argv", ["mimir_dev.py", *args]),
            patch.object(dev, "run") as run,
            patch.object(dev, "build_frontend"),
            patch.object(subprocess, "Popen") as backend,
        ):
            backend.return_value.returncode = 0
            self.assertEqual(dev.main(), 0)
            backend.return_value.wait.assert_called_once()
            self.assertEqual(backend.call_args.kwargs["cwd"], self.studio)
            self.assertEqual(
                backend.call_args.args[0][1], str(self.studio / "studio/backend/run.py")
            )
            return run.call_args_list, backend.call_args.kwargs["env"]

    def test_default_and_overrides(self):
        for env, args, expected in (
            (None, [], self.bundled),
            (None, ["--mimir", str(self.external)], self.external),
            (self.external, [], self.external),
            (self.external, ["--mimir", str(self.bundled)], self.bundled),
        ):
            with self.subTest(env = env, args = args):
                if env:
                    os.environ["MIMIR_SOURCE"] = str(env)
                calls, backend = self.launch(*args)
                root = expected / "target/studio-plugins"
                self.assertEqual(backend["UNSLOTH_MIMIR_PLUGINS"], str(root))
                self.assertEqual([call.args[1] for call in calls], [expected] * 4)
                self.assertEqual(
                    [call.args[0] for call in calls[1:]],
                    [
                        [sys.executable, "plugins/build.py", slug, "--output", str(root / slug)]
                        for slug in self.plugins
                    ],
                )
                self.assertEqual(
                    backend["UNSLOTH_MIMIR_EXECUTABLE"],
                    str(expected / "target/debug" / self.executable),
                )

    def test_target_paths_and_profile_settings(self):
        for path, target in (
            ("build/host", self.bundled / "build/host"),
            (str(self.root), self.root),
        ):
            os.environ["CARGO_TARGET_DIR"] = path
            for release in (False, True):
                with self.subTest(path = path, release = release):
                    (cargo, *plugins), backend = self.launch(*(["--release"] if release else []))
                    profile = "release" if release else "debug"
                    self.assertEqual(
                        backend["UNSLOTH_MIMIR_EXECUTABLE"], str(target / profile / self.executable)
                    )
                    self.assertEqual(
                        backend["UNSLOTH_MIMIR_PLUGINS"],
                        str(self.bundled / "target/studio-plugins"),
                    )
                    self.assertIsNone(cargo.kwargs.get("env"))
                    self.assertEqual(os.environ["CARGO_TARGET_DIR"], path)
                    for plugin in plugins:
                        self.assertNotIn("CARGO_TARGET_DIR", plugin.kwargs["env"])
                    argv = cargo.args[0]
                    self.assertEqual("--release" in argv, release)
                    self.assertNotIn("--config", argv)

    def test_windows_binary_suffix(self):
        with patch.object(sys, "platform", "win32"):
            _, backend = self.launch("--release")
        self.assertEqual(
            backend["UNSLOTH_MIMIR_EXECUTABLE"], str(self.bundled / "target/release/mimir.exe")
        )

    def test_incomplete_checkout_does_not_build_or_launch(self):
        with (
            patch.object(sys, "argv", ["mimir_dev.py", "--mimir", str(self.root)]),
            patch.object(dev, "run") as build,
            patch.object(subprocess, "Popen") as backend,
            self.assertRaisesRegex(SystemExit, "plugins/build.py"),
        ):
            dev.main()
        build.assert_not_called()
        backend.assert_not_called()

    def test_plugin_failure_names_the_package_and_prevents_startup(self):
        with (
            patch.object(sys, "argv", ["mimir_dev.py"]),
            patch.object(
                subprocess,
                "run",
                side_effect = [Mock(returncode = 0)] * 3 + [Mock(returncode = 1)],
            ),
            patch.object(subprocess, "Popen") as backend,
            self.assertRaisesRegex(SystemExit, "studio-sandbox-terminal"),
        ):
            dev.main()
        backend.assert_not_called()

    def test_watch_prunes_default_and_custom_targets_before_descending(self):
        os.environ["CARGO_TARGET_DIR"] = "crates/cache"
        before = dev.snapshot(self.bundled)
        targets = {self.bundled / "crates/cache", self.bundled / "plugins/git-workspace/target"}
        for target in targets:
            target.mkdir(parents = True)
            (target / "output.json").touch()
        with patch.object(os, "scandir", wraps = os.scandir) as scan:
            self.assertEqual(dev.snapshot(self.bundled), before)
        self.assertTrue(scan.called)
        self.assertTrue(targets.isdisjoint(Path(call.args[0]) for call in scan.call_args_list))

    def test_watch_rebuilds_every_plugin_for_an_older_source_deletion(self):
        source = self.bundled / "plugins/git-workspace/lib.rs"
        source.parent.mkdir()
        for release in (False, True):
            with self.subTest(release = release):
                source.touch()
                os.utime(source, (1, 1))
                backend = Mock()
                backend.poll.side_effect = [None, 0]
                with (
                    patch.object(
                        dev.time, "sleep", side_effect = lambda _: source.unlink(missing_ok = True)
                    ),
                    patch.object(dev, "run") as run,
                    patch.object(dev, "restart_runtime") as restart,
                ):
                    dev.watch(self.bundled, release, backend, "http://localhost")
                cargo, *plugins = run.call_args_list
                self.assertEqual("--release" in cargo.args[0], release)
                self.assertEqual([call.args[0][2] for call in plugins], list(self.plugins))
                restart.assert_called_once_with("http://localhost")

    def test_watch_keeps_the_running_runtime_after_a_failed_build(self):
        backend = Mock()
        backend.poll.side_effect = [None, 0]
        with (
            patch.object(dev.time, "sleep"),
            patch.object(dev, "snapshot", side_effect = [0, 1, 1]),
            patch.object(dev, "build", side_effect = dev.DevError("build failed")) as build,
            patch.object(dev, "restart_runtime") as restart,
        ):
            dev.watch(self.bundled, False, backend, "http://localhost")
        build.assert_called_once_with(self.bundled, False)
        restart.assert_not_called()
        backend.terminate.assert_not_called()

    def test_watch_uses_selected_backend_port_and_checkout(self):
        with patch.object(dev, "watch") as watch:
            self.launch("--watch", "--port", "9876", "--mimir", str(self.external), "--release")
        self.assertEqual(watch.call_count, 1)
        source, release, _, address = watch.call_args.args
        self.assertEqual(source, self.external)
        self.assertTrue(release)
        self.assertEqual(address, "http://127.0.0.1:9876")

    def test_watch_credentials_are_for_login_only(self):
        os.environ["MIMIR_WATCH_PASSWORD"] = "watch-only"
        os.environ.pop("UNSLOTH_STUDIO_PASSWORD", None)
        with patch.object(dev, "watch"):
            _, backend = self.launch("--watch")
        self.assertNotIn("MIMIR_WATCH_PASSWORD", backend)
        self.assertNotIn("UNSLOTH_STUDIO_PASSWORD", backend)
        os.environ["UNSLOTH_STUDIO_PASSWORD"] = "initial-only"
        with patch.object(subprocess, "run") as build:
            build.return_value.returncode = 0
            dev.run(["cargo", "build"], self.bundled)
            dev.run(["python", "plugins/build.py"], self.bundled, env = os.environ.copy())
            for call in build.call_args_list:
                self.assertNotIn("MIMIR_WATCH_PASSWORD", call.kwargs["env"])
                self.assertNotIn("UNSLOTH_STUDIO_PASSWORD", call.kwargs["env"])
        self.assertEqual(self.launch()[1]["UNSLOTH_STUDIO_PASSWORD"], "initial-only")

    def test_a_batch_file_on_the_path_runs(self):
        name, text = ("npm.cmd", "@exit /b 0\n") if os.name == "nt" else ("npm", "#!/bin/sh\n")
        (self.root / name).write_text(text, encoding = "utf-8")
        (self.root / name).chmod(0o755)
        os.environ["PATH"] = str(self.root)
        dev.run(["npm", "ci"], self.root)

    def test_watch_signs_out_only_its_own_device_even_when_restart_is_refused(self):
        os.environ["MIMIR_WATCH_PASSWORD"] = "watch-only"
        os.environ.pop("UNSLOTH_STUDIO_PASSWORD", None)
        base = "http://127.0.0.1:9876"
        for refused in (False, True):
            with (
                self.subTest(refused = refused),
                patch.object(dev.urllib.request, "build_opener") as opener,
            ):
                client = opener.return_value
                busy = urllib.error.HTTPError(base, 409, "Busy", {}, io.BytesIO(b"busy"))
                client.open.side_effect = [
                    io.BytesIO(b'{"access_token":"temporary"}'),
                    busy if refused else io.BytesIO(b"{}"),
                    io.BytesIO(b""),
                ]
                dev.restart_runtime(base)
                requests = [item.args[0] for item in client.open.call_args_list]
                self.assertEqual(
                    [r.selector for r in requests],
                    [
                        "/api/auth/login",
                        "/api/coding/runtime/restart",
                        "/api/auth/logout",
                    ],
                )
                self.assertIn(b"watch-only", requests[0].data)
                for request in requests[1:]:
                    self.assertEqual(request.get_header("Authorization"), "Bearer temporary")
                    self.assertNotIn(b"watch-only", request.data)
