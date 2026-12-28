# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

from utils import subprocess_compat
from utils.paths import storage_roots


@pytest.fixture
def windows_arm64(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess_compat, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(subprocess_compat.sysconfig, "get_platform", lambda: "win-arm64")
    monkeypatch.setattr(storage_roots, "studio_root", lambda: tmp_path)
    wheels = tmp_path / "woa" / "wheels"
    wheels.mkdir(parents = True)
    return wheels


def test_first_use_installs_see_the_signed_wheels(windows_arm64):
    assert subprocess_compat.with_signed_wheels({"A": "1"}) == {
        "A": "1",
        "UV_FIND_LINKS": str(windows_arm64),
    }


def test_the_users_own_links_and_a_missing_folder_change_nothing(windows_arm64):
    own = {"UV_FIND_LINKS": "https://example.com/simple"}
    assert subprocess_compat.with_signed_wheels(own) is own
    windows_arm64.rmdir()
    assert subprocess_compat.with_signed_wheels({}) == {}


def test_other_platforms_change_nothing(windows_arm64, monkeypatch):
    monkeypatch.setattr(subprocess_compat.sysconfig, "get_platform", lambda: "win-amd64")
    assert subprocess_compat.with_signed_wheels({}) == {}
    monkeypatch.setattr(subprocess_compat.sys, "platform", "linux")
    assert subprocess_compat.with_signed_wheels({}) == {}
