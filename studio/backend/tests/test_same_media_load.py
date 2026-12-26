# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load pressed again for the image or video model that is already on the card, with the same settings."""

from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest

import core.inference.diffusion as diffusion_module
import core.inference.diffusion_engine_router as engine_router
from core.inference import media_load_ids, same_media_load
from studio.backend.tests.test_diffusion_routes import (  # noqa: F401
    _FakeBackend,
    _post_generate,
    _post_load,
    client,
)

PICK = {"model_path": "unsloth/Z-Image-Turbo-GGUF", "gguf_filename": "z-image-turbo-Q4_K_S.gguf"}


class _Engine(_FakeBackend):
    """Counts real loads and keeps a state per load, as the engines do."""

    def __init__(self):
        super().__init__()
        self._load_token = 0
        self._state = None
        self.offload = "none"
        self.base = "Tongyi-MAI/Z-Image-Turbo"

    def begin_load(self, model_path, **kwargs):
        self._load_token += 1
        self.answer = super().begin_load(model_path, **kwargs)
        self.answer["base_repo"] = self.base
        self._state = types.SimpleNamespace(
            offload_policy = self.offload, repo_id = model_path, base_repo = self.base
        )
        return self.answer

    def unload(self):
        self._load_token += 1
        self._state = None
        return super().unload()

    def status(self):
        return self.answer if self.loaded else super().status()


@pytest.fixture
def engine(client, monkeypatch):  # noqa: F811
    media_load_ids._reset_for_tests()
    engine = _Engine()
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: engine)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(same_media_load, "_others_mib", lambda _ordinal: 1000)
    yield engine
    media_load_ids._reset_for_tests()


def _load(client, **more):  # noqa: F811
    answer = _post_load(client, **PICK, **more)
    assert answer.status_code == 200, answer.text
    assert answer.json()["loaded"] is True
    return answer.json()


def test_the_same_load_keeps_the_model(client, engine):  # noqa: F811
    first = _load(client, load_token = "tab-1", memory_mode = "auto")
    state = engine._state
    again = _load(client, load_token = "tab-2", memory_mode = "auto", local_files_only = True)
    assert engine._load_token == 1 and engine._state is state
    assert again["repo_id"] == first["repo_id"]
    # The second tab's token names the model now, as after a real load.
    assert media_load_ids.current_id("diffusion", engine) == "tab-2"


@pytest.mark.parametrize(
    "change",
    [
        {"memory_mode": "low_vram"},
        {"speed_mode": "off"},
        {"transformer_quant": "none"},
        {"gguf_filename": "z-image-turbo-Q8_0.gguf"},
        {"loras": [{"id": "style", "weight": 1.0}]},
    ],
    ids = lambda c: next(iter(c)),
)
def test_another_setting_loads(client, engine, change):  # noqa: F811
    _load(client)
    answer = _post_load(client, **{**PICK, **change})
    assert answer.status_code == 200, answer.text
    assert engine._load_token == 2


def test_after_an_unload_or_a_failed_picture_the_model_loads(client, engine, monkeypatch):  # noqa: F811
    _load(client)
    engine.unload()
    _load(client)
    assert engine._load_token == 3

    def broken(**_kwargs):
        raise RuntimeError("Expected all tensors to be on the same device")

    monkeypatch.setattr(engine, "generate", broken)
    assert _post_generate(client, prompt = "a cat").status_code == 500
    _load(client)
    assert engine._load_token == 4


def test_a_load_that_is_still_running_is_not_joined(client, engine):  # noqa: F811
    _load(client)
    engine.loading = (PICK["model_path"],)
    _load(client)
    assert engine._load_token == 2


@pytest.mark.parametrize(
    "offload, others, loads",
    [("streaming", 100, 2), ("streaming", 900, 1), ("streaming", 3000, 1), ("none", 100, 1)],
)
def test_a_streamed_model_loads_again_once_the_card_has_more_room(
    client,  # noqa: F811
    engine,
    monkeypatch,
    offload,
    others,
    loads,
):
    engine.offload = offload
    _load(client)
    monkeypatch.setattr(same_media_load, "_others_mib", lambda _ordinal: others)
    _load(client)
    assert engine._load_token == loads


def test_a_changed_switch_or_the_kill_switch_loads(client, engine, monkeypatch):  # noqa: F811
    _load(client)
    monkeypatch.setenv("UNSLOTH_DISABLE_CUDA_GRAPH", "1")
    _load(client)
    assert engine._load_token == 2
    monkeypatch.setenv(same_media_load.KEEP_ENV, "0")
    _load(client)
    _load(client)
    assert engine._load_token == 4


def test_what_the_first_load_sets_by_importing_unsloth_is_no_change(client, engine, monkeypatch):  # noqa: F811
    monkeypatch.delenv("UNSLOTH_PATCHED", raising = False)
    _load(client)
    monkeypatch.setenv("UNSLOTH_PATCHED", "1")
    _load(client)
    _load(client)
    assert engine._load_token == 1


def test_every_variable_that_an_import_of_unsloth_sets_is_known():
    pytest.importorskip("unsloth_zoo")
    code = (
        "import os; before = set(os.environ); import unsloth; "
        "print('SET', *(k for k in os.environ if k.startswith('UNSLOTH_') and k not in before))"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    done = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    lines = [line for line in done.stdout.splitlines() if line.startswith("SET ")]
    if not lines:
        pytest.skip(f"Unsloth cannot be imported here: {done.stderr[-300:]}")
    assert set(lines[-1].split()[1:]) <= same_media_load.SET_BY_UNSLOTH


def test_a_file_that_changed_on_disk_loads(tmp_path):
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"one")
    then = same_media_load._on_disk(str(tmp_path), model.name)
    assert then == same_media_load._on_disk(str(tmp_path), model.name) != None  # noqa: E711
    model.write_bytes(b"three")
    os.utime(model, ns = (1, 1))
    now = same_media_load._on_disk(str(tmp_path), model.name)
    key = lambda files: same_media_load.LoadKey("r", (), files, None, None)  # noqa: E731
    state = types.SimpleNamespace(offload_policy = "none")
    assert not same_media_load.same_load(key({"m": then}), key({"m": now}), state)
    assert same_media_load.same_load(key({"m": now}), key({"m": now}), state)
    # Not on disk before the first load: that load downloaded it.
    assert same_media_load.same_load(key({"m": None}), key({"m": now}), state)


VIDEO = {"model_path": "unsloth/LTX-2.3-GGUF", "gguf_filename": "ltx-2.3-Q4_K_M.gguf"}


@pytest.fixture
def video(monkeypatch, tmp_path, healthy_diffusers):
    from studio.backend.tests import test_video_routes as routes

    class _Video(routes._FakeBackend):
        broken = False

        def begin_load(self, model_path, **kwargs):
            self._load_token += 1
            self.answer = super().begin_load(model_path, **kwargs)
            return self.answer

        def status(self):
            return self.answer

        def generate(self, **kwargs):
            if self.broken:
                raise RuntimeError("Expected all tensors to be on the same device")
            return super().generate(**kwargs)

    monkeypatch.setattr(routes, "_FakeBackend", _Video)
    media_load_ids._reset_for_tests()
    video_client = routes.client.__wrapped__(monkeypatch, tmp_path)
    backend = routes.video_module.get_video_backend()
    yield types.SimpleNamespace(client = video_client, backend = backend, routes = routes)
    media_load_ids._reset_for_tests()


def test_the_video_model_stays_too(video):
    def load(**more):
        answer = video.client.post("/api/inference/video/load", json = {**VIDEO, **more})
        assert answer.status_code == 200, answer.text
        assert answer.json()["loaded"] is True
        return video.backend._load_token

    first = load(load_token = "tab-1")
    assert load(load_token = "tab-2") == first
    assert media_load_ids.current_id("video", video.backend) == "tab-2"
    assert load(memory_mode = "low_vram") == first + 1
    # A clip that failed: the next load is a real one.
    video.backend.broken = True
    assert (
        video.client.post("/api/inference/video/generate", json = {"prompt": "a cat"}).status_code
        == 200
    )
    assert video.routes._wait_terminal(video.client)["phase"] == "failed"
    assert load(memory_mode = "low_vram") == first + 2
