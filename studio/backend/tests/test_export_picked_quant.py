# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An export with several quants is one row named by one file: the picked quant must open its own file."""

from __future__ import annotations

import asyncio
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

import routes.inference as inf
import routes.models as models_route
from models.inference import LoadRequest, ValidateModelRequest
from utils.models import ModelConfig
from utils.paths import storage_roots


@pytest.fixture(autouse = True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _text(value):
    return struct.pack("<Q", len(value)) + value


_HEADER = (
    b"GGUF"
    + struct.pack("<IQQ", 3, 0, 2)
    + (_text(b"general.architecture") + struct.pack("<I", 8) + _text(b"llama"))
    + (_text(b"llama.context_length") + struct.pack("<II", 4, 2048))
)


def _export(
    *names,
    folder = "MyRun/Brush-GGUF",
    marker = "export_metadata.json",
):
    out = storage_roots.exports_root() / folder
    out.mkdir(parents = True)
    if marker:
        (out / marker).write_text(json.dumps({"base_model": None}), encoding = "utf-8")
    for i, name in enumerate(names, start = 1):
        (out / name).write_bytes(_HEADER + b"\0" * (64 * i))
    return out


def _row():
    """The id and the quants that the picker shows."""

    async def scan():
        rows = await models_route.scan_loras(
            outputs_dir = str(storage_roots.outputs_root()),
            exports_dir = str(storage_roots.exports_root()),
            hf_token = None,
            current_subject = "owner",
        )
        (row,) = rows.loras
        listing = await models_route.get_gguf_variants(
            repo_id = row.adapter_path,
            hf_token = None,
            hf_token_header = None,
            current_subject = "owner",
            via_api_key = False,
            include_cache_locations = True,
        )
        return row.adapter_path, {v.quant: v.filename for v in listing.variants}

    return asyncio.run(scan())


@pytest.fixture
def server(monkeypatch):
    """The start of llama-server is replaced; it keeps what it was told to open."""
    backend = inf.LlamaCppBackend()
    opened = []

    def start(self, intent, *args, **kwargs):
        opened.append(Path(intent.gguf_path).name)
        self._gguf_path = intent.gguf_path
        self._hf_variant = intent.hf_variant
        self._model_identifier = intent.model_identifier
        self._last_load_intent = intent
        self._process = SimpleNamespace(poll = lambda: None, pid = os.getpid())
        self._healthy = self._audio_probed = True
        return True

    monkeypatch.setattr(inf.LlamaCppBackend, "load_model", start)
    # Settings never differ here, so the file alone decides whether the running model is reused.
    monkeypatch.setattr(
        inf.LlamaCppBackend,
        "adopt_load_intent_if_matched",
        lambda self, intent: self.matches_load_source(intent),
    )
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: backend)
    yield SimpleNamespace(backend = backend, opened = opened)
    backend._process = None


def _request():
    app = SimpleNamespace(state = SimpleNamespace())
    return SimpleNamespace(app = app, state = SimpleNamespace(), headers = {}, client = None)


def _load(path, quant):
    return asyncio.run(
        inf.load_model(LoadRequest(model_path = path, gguf_variant = quant), _request(), "owner")
    )


@pytest.mark.parametrize("folder", ["MyRun/Brush-GGUF", "MyRun"])
def test_the_picked_quant_is_the_file_that_opens(server, folder):
    _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf", folder = folder)
    row, quants = _row()
    assert quants == {"Q4_K_M": "Brush.Q4_K_M.gguf", "Q8_0": "Brush.Q8_0.gguf"}

    for quant in ("Q8_0", "Q4_K_M", "Q8_0"):
        request = ValidateModelRequest(model_path = row, gguf_variant = quant)
        assert asyncio.run(inf.validate_model(request, None, "owner")).valid
        answer = _load(row, quant)
        file = Path(server.backend.gguf_path).name
        assert (file, answer.gguf_variant) == (quants[quant], quant)
        # The name that apps see is the build that answers; the row keeps its id.
        assert inf._llama_public_model_id(server.backend) == f"Brush.{quant}"
        assert answer.display_name == f"Brush.{quant}"
        assert answer.model == row
        # The memory estimate sizes the same file.
        estimate, size = models_route._resolve_quant_gguf(row, quant, True)
        assert (Path(estimate).name, size) == (quants[quant], Path(estimate).stat().st_size)
        assert inf._resolve_target_gguf_file(row, quant) == server.backend.gguf_path

    again = _load(row, "Q8_0")
    assert (again.status, again.display_name) == ("already_loaded", "Brush.Q8_0")
    assert server.opened == ["Brush.Q8_0.gguf", "Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf"]
    # The file alone means that file, also while the build beside it runs under the same id.
    _load(row, None)
    assert server.opened[-1] == Path(row).name == "Brush.Q4_K_M.gguf"


def _opens(path, quant, **kwargs):
    return Path(ModelConfig.from_identifier(str(path), gguf_variant = quant, **kwargs).gguf_file).name


def test_what_has_no_build_of_that_quant_beside_it_opens_itself():
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf", "Other.Q4_K_M.gguf", "plain.gguf")
    assert _opens(out / "Brush.Q4_K_M.gguf", "q8_0") == "Brush.Q8_0.gguf"
    assert _opens(out / "Brush.Q4_K_M.gguf", "BF16") == "Brush.Q4_K_M.gguf"
    assert _opens(out / "Other.Q4_K_M.gguf", "Q4_K_M") == "Other.Q4_K_M.gguf"
    assert _opens(out / "Brush.Q4_K_M.gguf", "Other.Q4_K_M") == "Other.Q4_K_M.gguf"
    assert _opens(out / "plain.gguf", "plain") == "plain.gguf"


def test_loose_files_are_never_mixed():
    out = _export("A.Q4_K_M.gguf", "B.Q8_0.gguf", marker = None)
    assert _opens(out / "A.Q4_K_M.gguf", "Q8_0") == "A.Q4_K_M.gguf"


def test_a_file_picked_in_the_system_dialog_stays_that_file():
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    picked = out / "Brush.Q4_K_M.gguf"
    assert _opens(picked, "Q8_0", mmproj_accept = lambda *_a: True) == picked.name


def test_a_split_build_opens_at_its_first_part():
    parts = [f"Brush.Q8_0-0000{i}-of-00002.gguf" for i in (1, 2)]
    out = _export("Brush.Q4_K_M.gguf", *parts)
    row = str(out / "Brush.Q4_K_M.gguf")
    assert _opens(row, "Q8_0") == parts[0]
    path, size = models_route._resolve_quant_gguf(row, "Q8_0", True)
    assert Path(path).name == parts[0]
    assert size == sum((out / part).stat().st_size for part in parts)


@pytest.mark.skipif(os.name != "nt", reason = "Windows path spelling")
def test_windows_spellings_of_the_row_find_the_build():
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    row = str(out / "Brush.Q4_K_M.gguf")
    assert "\\" in row
    for spelling in (row, row.replace("\\", "/"), row.upper()):
        assert _opens(spelling, "Q8_0").lower() == "brush.q8_0.gguf"
