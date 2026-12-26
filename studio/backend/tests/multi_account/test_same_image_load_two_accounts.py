# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A second account that loads the image model the first one just loaded: nothing is read again."""

from __future__ import annotations

import pytest

from core.inference import gpu_arbiter, media_load_ids
from hub.services.models import account_access as access
from routes import inference
from studio.backend.tests.test_diffusion_routes import client  # noqa: F401
from studio.backend.tests.test_same_media_load import PICK, engine  # noqa: F401
from utils.account_context import run_as

from .test_media_unload_handoff import client_for

URL = "/api/inference/images/"


@pytest.fixture
def clients(accounts, engine, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "require_media_model_access", lambda _request: None)
    monkeypatch.setattr(access, "require_media_references", lambda _request: None)
    monkeypatch.setattr(inference, "_require_resolved_image_base_access", lambda *_a: None)
    return {name: client_for(accounts[name]) for name in ("alice", "bob")}


def test_the_second_account_takes_over_without_a_reload(clients, accounts, engine):  # noqa: F811
    assert clients["alice"].post(URL + "load", json = PICK).json()["loaded"] is True
    assert run_as(accounts["bob"], access.resident_hidden, "diffusion", PICK["model_path"])
    answer = clients["bob"].post(URL + "load", json = {**PICK, "load_token": "bob"})
    assert answer.status_code == 200 and answer.json()["loaded"] is True
    assert engine._load_token == 1
    # As after a load of bob's own: he may use and unload it, and his token names it.
    assert not run_as(accounts["bob"], access.resident_hidden, "diffusion", PICK["model_path"])
    assert access._resident_accounts["diffusion"][0] == accounts["bob"].account_id
    assert media_load_ids.current_id("diffusion", engine) == "bob"
    if gpu_arbiter.holds(gpu_arbiter.DIFFUSION):
        assert gpu_arbiter.owner_account(gpu_arbiter.DIFFUSION) == accounts["bob"].account_id


def test_an_account_without_access_is_refused_before_it_joins(clients, engine, monkeypatch):  # noqa: F811
    from fastapi import HTTPException

    assert clients["alice"].post(URL + "load", json = PICK).status_code == 200

    def refuse(_request):
        raise HTTPException(status_code = 404, detail = "Model not found")

    monkeypatch.setattr(access, "require_media_model_access", refuse)
    before = access._resident_accounts["diffusion"]
    assert clients["bob"].post(URL + "load", json = PICK).status_code == 404
    assert engine._load_token == 1 and access._resident_accounts["diffusion"] == before
