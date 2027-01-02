# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    out.mkdir(parents = True, exist_ok = True)
    if marker:
        (out / marker).write_text(json.dumps({"base_model": None}), encoding = "utf-8")
    for i, name in enumerate(names, start = 1):
        target = out / name
        target.parent.mkdir(parents = True, exist_ok = True)
        target.write_bytes(_HEADER + b"\0" * (64 * i))
    return out


def _row():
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
    backend = inf.LlamaCppBackend()
    opened = []

    def start(self, intent, *args, **kwargs):
        opened.append(Path(intent.gguf_path).name)
        self._gguf_path = intent.gguf_path
        self._hf_variant = intent.hf_variant
        self._model_identifier = intent.model_identifier
        self._gguf_lora_path = intent.gguf_lora_path
        self._gguf_load_identity = inf.LlamaCppBackend._gguf_load_source_identity(
            intent.gguf_path, intent.mmproj_path
        )
        self._last_load_intent = intent
        self._process = SimpleNamespace(poll = lambda: None, pid = os.getpid())
        self._healthy = self._audio_probed = True
        return True

    monkeypatch.setattr(inf.LlamaCppBackend, "load_model", start)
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
        assert inf._llama_public_model_id(server.backend) == f"Brush.{quant}"
        assert answer.display_name == f"Brush.{quant}"
        assert answer.model == row
        estimate, size = models_route._resolve_quant_gguf(row, quant, True)
        assert (Path(estimate).name, size) == (quants[quant], Path(estimate).stat().st_size)
        assert inf._resolve_target_gguf_file(row, quant) == server.backend.gguf_path

    again = _load(row, "Q8_0")
    assert (again.status, again.display_name) == ("already_loaded", "Brush.Q8_0")
    assert server.opened == ["Brush.Q8_0.gguf", "Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf"]
    _load(row, None)
    assert server.opened[-1] == Path(row).name == "Brush.Q4_K_M.gguf"


def _opens(path, quant, **kwargs):
    return Path(ModelConfig.from_identifier(str(path), gguf_variant = quant, **kwargs).gguf_file).name


def test_what_has_no_build_of_that_quant_beside_it_opens_itself():
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf", "Other.Q4_K_M.gguf", "plain.gguf")
    assert _opens(out / "Brush.Q4_K_M.gguf", "q8_0") == "Brush.Q8_0.gguf"
    assert _opens(out / "Brush.Q4_K_M.gguf", "BF16") == "Brush.Q4_K_M.gguf"
    assert _opens(out / "Other.Q4_K_M.gguf", "Q4_K_M") == "Other.Q4_K_M.gguf"
    assert _opens(out / "Other.Q4_K_M.gguf", "Q8_0") == "Other.Q4_K_M.gguf"
    assert _opens(out / "Brush.Q4_K_M.gguf", "Other.Q4_K_M") == "Brush.Q4_K_M.gguf"
    assert _opens(out / "plain.gguf", "plain") == "plain.gguf"


def test_two_models_in_one_marked_folder_never_cross_open():
    out = _export("Alpha.Q4_K_M.gguf", "Beta.Q8_0.gguf", folder = "MixedA", marker = "config.json")
    for name, quant, other_quant in (
        ("Alpha.Q4_K_M.gguf", "Q4_K_M", "Q8_0"),
        ("Beta.Q8_0.gguf", "Q8_0", "Q4_K_M"),
    ):
        row = str(out / name)
        listing = asyncio.run(
            models_route.get_gguf_variants(
                repo_id = row,
                hf_token = None,
                hf_token_header = None,
                current_subject = "owner",
                via_api_key = False,
            )
        )
        assert [(v.quant, v.filename) for v in listing.variants] == [(quant, name)]
        assert listing.default_variant == quant
        assert _opens(row, other_quant) == name

    both = _export(
        "Alpha.Q4_K_M.gguf",
        "Alpha.Q8_0.gguf",
        "Beta.Q4_K_M.gguf",
        "Beta.Q8_0.gguf",
        folder = "MixedB",
        marker = "config.json",
    )
    beta_row = str(both / "Beta.Q4_K_M.gguf")
    beta_listing = asyncio.run(
        models_route.get_gguf_variants(
            repo_id = beta_row,
            hf_token = None,
            hf_token_header = None,
            current_subject = "owner",
            via_api_key = False,
        )
    )
    assert {v.filename for v in beta_listing.variants} == {"Beta.Q4_K_M.gguf", "Beta.Q8_0.gguf"}
    assert all(v.downloaded for v in beta_listing.variants)
    assert _opens(beta_row, "Q8_0") == "Beta.Q8_0.gguf"
    assert _opens(beta_row, "Beta.Q8_0") == "Beta.Q8_0.gguf"
    assert _opens(both / "Alpha.Q4_K_M.gguf", "Q8_0") == "Alpha.Q8_0.gguf"


def test_auxiliary_gguf_files_never_resolve_to_weight_siblings():
    from utils.models.model_config import detect_gguf_model, sibling_gguf_for_variant
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf", "mmproj-F16.gguf", "imatrix.gguf")
    for aux in ("mmproj-F16.gguf", "imatrix.gguf"):
        aux_path = str(out / aux)
        assert detect_gguf_model(aux_path) is None
        assert sibling_gguf_for_variant(aux_path, "Q8_0") is None
        assert models_route._resolve_quant_gguf(aux_path, "Q8_0", True) == (None, 0)
        listing = asyncio.run(
            models_route.get_gguf_variants(
                repo_id = aux_path,
                hf_token = None,
                hf_token_header = None,
                current_subject = "owner",
                via_api_key = False,
            )
        )
        assert listing.variants == []


def test_mmproj_beside_export_and_quant_subdir_is_found_for_load_and_estimate():
    from utils.models.model_config import is_vision_model

    parts = [f"Q8_0/Brush.Q8_0-0000{i}-of-00002.gguf" for i in (1, 2)]
    out = _export("Brush.Q4_K_M.gguf", *parts, "mmproj-F16.gguf")
    row = str(out / "Brush.Q4_K_M.gguf")
    cfg = ModelConfig.from_identifier(row, gguf_variant = "Q8_0")
    assert Path(cfg.gguf_file) == out / parts[0]
    assert cfg.is_vision is True
    assert Path(cfg.gguf_mmproj_file) == out / "mmproj-F16.gguf"
    assert is_vision_model(row, gguf_variant = "Q8_0") is True

    est = asyncio.run(
        models_route.get_kv_cache_estimate(
            repo_id = row,
            quant = "Q8_0",
            n_ctx = 2048,
            cache_type_kv = None,
            n_parallel = None,
            speculative_type = None,
            spec_draft_n_max = None,
            spec_draft_cache_type = None,
            ctx_checkpoints = None,
            n_batch = None,
            n_ubatch = None,
            tensor_parallel = False,
            disable_vision = False,
            flash_attn = None,
            kv_unified = None,
            swa_full = None,
            no_mmproj_offload = None,
            request = None,
            current_subject = "owner",
        )
    )
    assert est["weights_bytes"] == sum((out / p).stat().st_size for p in parts)
    assert est["projector_bytes"] is not None and est["projector_bytes"] > 0

    backend = SimpleNamespace(
        model_identifier = row,
        gguf_path = str(out / parts[0]),
        _gguf_lora_path = None,
    )
    assert inf._llama_named_file(backend) == str(out / parts[0])


def test_loose_files_are_never_mixed():
    out = _export("A.Q4_K_M.gguf", "B.Q8_0.gguf", marker = None)
    assert _opens(out / "A.Q4_K_M.gguf", "Q8_0") == "A.Q4_K_M.gguf"


def test_a_file_picked_in_the_system_dialog_stays_that_file(server):
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    picked = out / "Brush.Q4_K_M.gguf"
    assert _opens(picked, "Q8_0", mmproj_accept = lambda *_a: True) == picked.name

    _load(str(picked), "Q8_0")
    assert Path(server.backend.gguf_path).name == "Brush.Q8_0.gguf"
    native_intent = inf._active_gguf_intent(
        LoadRequest(model_path = str(picked), gguf_variant = "Q8_0"),
        server.backend,
        model_identifier = str(picked),
        chat_template_override = None,
        n_parallel = 1,
        native_grant_backed = True,
    )
    assert Path(native_intent.gguf_path) == picked
    assert server.backend.matches_load_source(native_intent) is False


def test_running_server_reuse_and_residency_track_the_loaded_file(server):
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    row = str(out / "Brush.Q4_K_M.gguf")

    _load(row, "Q8_0")
    q8_val = asyncio.run(
        inf.validate_model(ValidateModelRequest(model_path = row, gguf_variant = "Q8_0"), None, "owner")
    )
    q4_val = asyncio.run(
        inf.validate_model(
            ValidateModelRequest(model_path = row, gguf_variant = "Q4_K_M"), None, "owner"
        )
    )
    assert q8_val.resident is True
    assert q4_val.resident is False

    _load(row, "BF16")
    assert Path(server.backend.gguf_path).name == "Brush.Q4_K_M.gguf"
    (out / "Brush.BF16.gguf").write_bytes(_HEADER + b"\0" * 512)
    _load(row, "BF16")
    assert Path(server.backend.gguf_path).name == "Brush.BF16.gguf"


def test_running_gguf_lora_reuse_keeps_its_base_file(server):
    out = _export("Base.Q8_0.gguf", "Adapter.Q4_K_M.gguf")
    base = str(out / "Base.Q8_0.gguf")
    adapter = str(out / "Adapter.Q4_K_M.gguf")
    intent = inf.GgufLoadIntent(
        model_identifier = adapter,
        gguf_path = base,
        gguf_lora_path = adapter,
        hf_variant = None,
    )
    server.backend._model_identifier = adapter
    server.backend._gguf_path = base
    server.backend._gguf_lora_path = adapter
    server.backend._last_load_intent = intent
    server.backend._process = SimpleNamespace(poll = lambda: None, pid = os.getpid())
    server.backend._healthy = True

    active = inf._active_gguf_intent(
        LoadRequest(model_path = adapter, gguf_variant = "Q8_0"),
        server.backend,
        model_identifier = adapter,
        chat_template_override = None,
        n_parallel = 1,
        native_grant_backed = False,
    )
    assert active.gguf_path == base


def test_a_split_build_opens_at_its_first_part(server):
    parts = [f"Brush.Q8_0-0000{i}-of-00002.gguf" for i in (1, 2)]
    q4_parts = [f"Brush.Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    out = _export(*q4_parts, *parts)
    row = str(out / q4_parts[1])
    assert _opens(row, "Q8_0") == parts[0]
    path, size = models_route._resolve_quant_gguf(row, "Q8_0", True)
    assert Path(path).name == parts[0]
    assert size == sum((out / part).stat().st_size for part in parts)
    own_path, own_size = models_route._resolve_quant_gguf(row, "Q4_K_M", True)
    assert Path(own_path).name == q4_parts[0]
    assert own_size == sum((out / part).stat().st_size for part in q4_parts)

    _load(row, "Q4_K_M")
    again = _load(row, "Q4_K_M")
    assert again.status == "already_loaded"
    assert server.opened == [q4_parts[0]]

    native_cfg = ModelConfig.from_identifier(row, mmproj_accept = lambda *_a: True)
    assert (
        inf._validated_target_is_resident(
            ValidateModelRequest(model_path = row),
            model_identifier = row,
            config = native_cfg,
            is_gguf = True,
            native_grant_backed = True,
        )
        is True
    )

    _load(row, "Q8_0")
    assert Path(server.backend.gguf_path).name == parts[0]
    assert (
        inf._validated_target_is_resident(
            ValidateModelRequest(model_path = row, gguf_variant = "Q4_K_M"),
            model_identifier = row,
            config = native_cfg,
            is_gguf = True,
            native_grant_backed = False,
        )
        is False
    )
    assert (
        inf._validated_target_is_resident(
            ValidateModelRequest(model_path = row),
            model_identifier = row,
            config = native_cfg,
            is_gguf = True,
            native_grant_backed = True,
        )
        is False
    )
    q8_cfg = ModelConfig.from_identifier(row, gguf_variant = "Q8_0")
    assert (
        inf._validated_target_is_resident(
            ValidateModelRequest(model_path = row, gguf_variant = "Q8_0"),
            model_identifier = row,
            config = q8_cfg,
            is_gguf = True,
            native_grant_backed = False,
        )
        is True
    )


def test_native_symlinked_split_shard_preserves_residency(server, tmp_path):
    q4_parts = [f"Brush.Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    out = _export(*q4_parts)
    link_dir = tmp_path / "dialog"
    link_dir.mkdir()
    alias = link_dir / "Selected-00002-of-00002.gguf"
    try:
        alias.symlink_to(out / q4_parts[1])
    except OSError:
        pytest.skip("symlinks unavailable")
    cfg = ModelConfig.from_identifier(str(alias), mmproj_accept = lambda *_a: True)
    assert Path(cfg.gguf_file) == (out / q4_parts[0]).resolve()
    server.backend._model_identifier = str(alias)
    server.backend._gguf_path = cfg.gguf_file
    server.backend._gguf_lora_path = None
    server.backend._process = SimpleNamespace(poll = lambda: None, pid = os.getpid())
    server.backend._healthy = True
    assert (
        inf._validated_target_is_resident(
            ValidateModelRequest(model_path = str(alias)),
            model_identifier = str(alias),
            config = cfg,
            is_gguf = True,
            native_grant_backed = True,
        )
        is True
    )


def test_tilde_and_mixed_separator_spellings_and_training_pick_the_quant(monkeypatch):
    from utils.models.gguf_training import resolve_training_gguf

    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    monkeypatch.setenv("HOME", str(out.parent))
    monkeypatch.setenv("USERPROFILE", str(out.parent))
    tilde_row = f"~/{out.name}/Brush.Q4_K_M.gguf"
    assert _opens(tilde_row, "Q8_0") == "Brush.Q8_0.gguf"
    est_path, _ = models_route._resolve_quant_gguf(tilde_row, "Q8_0", True)
    assert Path(est_path) == out / "Brush.Q8_0.gguf"
    assert Path(resolve_training_gguf(tilde_row, "Q8_0")) == out / "Brush.Q8_0.gguf"

    win_backend = SimpleNamespace(
        model_identifier = r"C:\Exports\MyRun\Brush.Q4_K_M.gguf",
        gguf_path = "C:/Exports/MyRun/Q8_0/Brush.Q8_0.gguf",
        _gguf_lora_path = None,
    )
    assert inf._llama_named_file(win_backend) == win_backend.gguf_path


@pytest.mark.skipif(os.name != "nt", reason = "Windows path spelling")
def test_windows_spellings_of_the_row_find_the_build():
    out = _export("Brush.Q4_K_M.gguf", "Brush.Q8_0.gguf")
    row = str(out / "Brush.Q4_K_M.gguf")
    assert "\\" in row
    for spelling in (row, row.replace("\\", "/"), row.upper()):
        assert _opens(spelling, "Q8_0").lower() == "brush.q8_0.gguf"
