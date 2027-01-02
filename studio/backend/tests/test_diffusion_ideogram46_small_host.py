# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")
st = pytest.importorskip("safetensors.torch")

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (_BACKEND_DIR, _TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core.inference.diffusion as d  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402
import core.inference.diffusion_minimax_h3_image as h3i  # noqa: E402
import core.inference.diffusion_small_host as sh  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        sh.SMALL_HOST_ENV,
        sh.HOST_RAM_CHECK_ENV,
        sh.SPILL_ENV,
        sh.DOWNLOAD_FIRST_ENV,
        sh.HOST_RAM_LIMIT_ENV,
        sh.ENCODER_RESIDENT_ENV,
    ):
        monkeypatch.delenv(name, raising = False)


@pytest.fixture(scope = "module")
def tiny_ideogram46_bf16(tmp_path_factory):
    from test_diffusion_ideogram4_6 import (
        _require_diffusers,
        _require_qwen3_vl,
        _tiny_pipeline,
        _vendored,
    )
    from test_ideogram46_single_files import FUSED, _published_layout

    _require_diffusers()
    _require_qwen3_vl()
    tmod, pmod = _vendored()
    root = tmp_path_factory.mktemp("ideogram46_sh")
    pipe = _tiny_pipeline(pmod, tmod)
    inv_freq = pipe.transformer.rotary_emb.inv_freq.clone()
    with torch.no_grad():
        for comp in ("text_encoder", "transformer", "vae"):
            mod = getattr(pipe, comp)
            for param in mod.parameters():
                if param.is_floating_point() and param.ndim >= 2:
                    param.normal_(std = 0.05)
            mod.to(torch.bfloat16)
    pipe.transformer.rotary_emb.inv_freq = inv_freq.clone()

    for folder in ("whole", "base"):
        for part in ("text_encoder", "tokenizer", "vae", "scheduler"):
            getattr(pipe, part).save_pretrained(str(root / folder / part))
        lora_dir = root / folder / "magic_prompt_lora"
        lora_dir.mkdir(parents = True, exist_ok = True)
        st.save_file(
            {"lora_A": torch.ones(64, 64, dtype = torch.bfloat16)},
            str(lora_dir / "adapter_model.safetensors"),
        )
        index = {
            "_class_name": "Ideogram46Pipeline",
            "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "Qwen3VLModel"],
            "tokenizer": ["transformers", "AutoTokenizer"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        }
        (root / folder / "model_index.json").write_text(json.dumps(index), encoding = "utf-8")
    pipe.transformer.save_pretrained(str(root / "whole" / "transformer"))
    pipe.transformer.save_config(str(root / "base" / "transformer"))
    state = {k: v for k, v in pipe.transformer.state_dict().items() if not k.endswith("inv_freq")}
    files = root / "files"
    files.mkdir()
    st.save_file(_published_layout(state, FUSED), str(files / "bf16-fused.safetensors"))
    return root, inv_freq


def _arm_simulated_fp16_t4(
    monkeypatch,
    backend,
    *,
    ram_total_mib = 16384,
    ram_avail_mib = 2048,
):
    target = DiffusionDeviceTarget(
        device = "cpu",
        dtype = torch.float16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
    dev_mem = dm.DeviceMemory("cuda", "cpu", "discrete_vram", 8000, 8192)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: target)
    monkeypatch.setattr(d, "resolve_diffusion_device_target", lambda *a, **k: target)
    monkeypatch.setattr(d, "settled_snapshot_device_memory", lambda *a, **k: dev_mem)
    monkeypatch.setattr(dm, "snapshot_device_memory", lambda *a, **k: dev_mem)
    monkeypatch.setattr(d, "host_ram_mib", lambda *_a, **_k: (ram_total_mib, ram_avail_mib))
    monkeypatch.setattr(sh, "host_ram_mib", lambda *_a, **_k: (ram_total_mib, ram_avail_mib))
    orig_converted = sh._converted_components

    def _tiny_converted(components, compute = "float16"):
        filtered = {k: v for k, v in components.items() if k != "vae"}
        monkeypatch.setattr(sh, "_STREAM_MIN_MIB", 0)
        return orig_converted(filtered, compute)

    monkeypatch.setattr(sh, "_converted_components", _tiny_converted)
    monkeypatch.setattr(sh, "_INT8_MIN_ELEMENTS", 1)


def _render_pair(backend):
    np = pytest.importorskip("numpy")
    from PIL import Image

    buf = io.BytesIO()
    Image.linear_gradient("L").resize((256, 256)).convert("RGB").save(buf, format = "PNG")
    src = base64.b64encode(buf.getvalue()).decode()
    common = dict(steps = 2, guidance = 1.0, seed = 0, width = 256, height = 256)
    t2i = backend.generate(prompt = "a red cube", **common)["images"][0]
    edit = backend.generate(prompt = "make it green", init_image = src, **common)["images"][0]
    return np.asarray(t2i).astype(int), np.asarray(edit).astype(int)


def test_backend_load_pipeline_routes_ideogram46_bf16_and_renders_t2i_and_edit(
    tiny_ideogram46_bf16, monkeypatch
):
    import numpy as np

    root, inv_freq = tiny_ideogram46_bf16

    monkeypatch.setenv(sh.SMALL_HOST_ENV, "0")
    ref_backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, ref_backend)
    ref_backend.load_pipeline(
        str(root / "whole"),
        family_override = "ideogram-4.6",
        speed_mode = "off",
        text_encoder_quant = "off",
    )
    try:
        assert sh.engaged_on(ref_backend._state.pipe) is None
        if os.path.exists("/proc/self/maps"):
            assert h3i.file_mapped_bytes(ref_backend._state.pipe.text_encoder)[0] == 0
        want_t2i, want_edit = _render_pair(ref_backend)
    finally:
        ref_backend.unload()

    monkeypatch.delenv(sh.SMALL_HOST_ENV, raising = False)
    monkeypatch.setenv(sh.HOST_RAM_CHECK_ENV, "0")
    backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, backend)
    backend.load_pipeline(
        str(root / "whole"),
        family_override = "ideogram-4.6",
        speed_mode = "off",
        text_encoder_quant = "off",
    )
    try:
        pipe = backend._state.pipe
        info = sh.engaged_on(pipe)
        assert info is not None
        assert "magic_prompt_lora" not in info["components"]
        assert info["components"]["text_encoder"].startswith("memory-mapped, layerwise cast")
        assert info["components"]["transformer"].startswith("int8 weights")
        assert d.pipe_small_host_int8(pipe)
        assert pipe.transformer.rotary_emb.inv_freq.dtype == torch.float32
        assert torch.equal(pipe.transformer.rotary_emb.inv_freq.cpu(), inv_freq)
        status = backend.status()
        assert status["transformer_quant"] == "int8"
        assert status["resolved"]["transformer_quant"]["value"] == "int8"
        if os.path.exists("/proc/self/maps"):
            mapped_te, total_te = h3i.file_mapped_bytes(pipe.text_encoder)
            assert mapped_te > 0 and mapped_te > total_te // 2
        got_t2i, got_edit = _render_pair(backend)
        assert np.abs(got_t2i - want_t2i).mean() < 4
        assert np.abs(got_edit - want_edit).mean() < 4
    finally:
        backend.unload()

    dense_backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, dense_backend)
    dense_backend.load_pipeline(
        str(root / "whole"),
        family_override = "ideogram-4.6",
        transformer_quant = "none",
        speed_mode = "off",
        text_encoder_quant = "off",
    )
    try:
        pipe = dense_backend._state.pipe
        assert sh.mapped_denoiser(pipe)
        if os.path.exists("/proc/self/maps"):
            assert h3i.file_mapped_bytes(pipe.transformer)[0] > 0
            assert h3i.file_mapped_bytes(pipe.text_encoder)[0] > 0
        got_t2i, got_edit = _render_pair(dense_backend)
        assert np.array_equal(got_t2i, want_t2i)
        assert np.array_equal(got_edit, want_edit)
    finally:
        dense_backend.unload()


def test_backend_single_file_load_streams_bf16_text_encoder_on_small_host(
    tiny_ideogram46_bf16, monkeypatch
):
    import numpy as np

    root, _inv_freq = tiny_ideogram46_bf16

    monkeypatch.setenv(sh.SMALL_HOST_ENV, "0")
    ref_backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, ref_backend)
    ref_backend.load_pipeline(
        str(root / "files"),
        gguf_filename = "bf16-fused.safetensors",
        base_repo = str(root / "base"),
        speed_mode = "off",
    )
    try:
        assert sh.engaged_on(ref_backend._state.pipe) is None
        want_t2i, want_edit = _render_pair(ref_backend)
    finally:
        ref_backend.unload()

    monkeypatch.delenv(sh.SMALL_HOST_ENV, raising = False)
    monkeypatch.setenv(sh.HOST_RAM_CHECK_ENV, "0")
    backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, backend)
    backend.load_pipeline(
        str(root / "files"),
        gguf_filename = "bf16-fused.safetensors",
        base_repo = str(root / "base"),
        speed_mode = "off",
    )
    try:
        pipe = backend._state.pipe
        info = sh.engaged_on(pipe)
        assert info is not None
        assert set(info["components"]) == {"text_encoder"}
        assert info["components"]["text_encoder"].startswith("memory-mapped, layerwise cast")
        if os.path.exists("/proc/self/maps"):
            mapped_te, total_te = h3i.file_mapped_bytes(pipe.text_encoder)
            assert mapped_te > 0 and mapped_te > total_te // 2
        got_t2i, got_edit = _render_pair(backend)
        assert np.array_equal(got_t2i, want_t2i)
        assert np.array_equal(got_edit, want_edit)
    finally:
        backend.unload()


@pytest.mark.parametrize("pick", ("whole", "file"))
def test_a_computer_with_enough_ram_loads_as_before(tiny_ideogram46_bf16, monkeypatch, pick):
    root, _inv_freq = tiny_ideogram46_bf16
    backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, backend, ram_total_mib = 128 * 1024, ram_avail_mib = 110 * 1024)
    asked = []
    decide = backend._small_host_decision
    monkeypatch.setattr(
        backend, "_small_host_decision", lambda *a, **k: asked.append(decide(*a, **k)) or asked[-1]
    )
    if pick == "whole":
        backend.load_pipeline(str(root / "whole"), family_override = "ideogram-4.6", speed_mode = "off")
    else:
        backend.load_pipeline(
            str(root / "files"),
            gguf_filename = "bf16-fused.safetensors",
            base_repo = str(root / "base"),
            speed_mode = "off",
        )
    try:
        assert not any(row.engaged for row in asked)
        assert sh.engaged_on(backend._state.pipe) is None
        assert backend._state.pipe.text_encoder.dtype == torch.float16
    finally:
        backend.unload()


@pytest.mark.parametrize("pick", ("whole", "file"))
def test_bf16_card_stays_on_todays_way_even_with_little_ram(
    tiny_ideogram46_bf16, monkeypatch, pick
):
    root, _inv_freq = tiny_ideogram46_bf16
    backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, backend)
    bf16_target = DiffusionDeviceTarget(
        device = "cpu",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: bf16_target)
    monkeypatch.setattr(d, "resolve_diffusion_device_target", lambda *a, **k: bf16_target)
    asked = []
    decide = backend._small_host_decision
    monkeypatch.setattr(
        backend, "_small_host_decision", lambda *a, **k: asked.append(decide(*a, **k)) or asked[-1]
    )
    if pick == "whole":
        backend.load_pipeline(str(root / "whole"), family_override = "ideogram-4.6", speed_mode = "off")
    else:
        backend.load_pipeline(
            str(root / "files"),
            gguf_filename = "bf16-fused.safetensors",
            base_repo = str(root / "base"),
            speed_mode = "off",
        )
    try:
        assert asked and not any(row.engaged for row in asked)
        assert sh.engaged_on(backend._state.pipe) is None
        assert backend._state.pipe.text_encoder.dtype == torch.bfloat16
    finally:
        backend.unload()


@pytest.mark.parametrize(
    "kind,dominant",
    [
        ("fp8", torch.float8_e4m3fn),
        ("nf4", torch.uint8),
    ],
)
def test_fp8_and_nf4_releases_never_engage_small_host(tmp_path, monkeypatch, kind, dominant):
    for comp in ("transformer", "text_encoder"):
        sub = tmp_path / comp
        sub.mkdir()
        st.save_file(
            {
                "quant.weight": torch.zeros((1024, 1024), dtype = dominant),
                "norm.weight": torch.ones(256, dtype = torch.bfloat16),
            },
            str(
                sub
                / (
                    "diffusion_pytorch_model.safetensors"
                    if comp == "transformer"
                    else "model.safetensors"
                )
            ),
        )
    monkeypatch.setattr(sh, "_STREAM_MIN_MIB", 0)
    monkeypatch.setattr(sh, "host_ram_mib", lambda *_a, **_k: (8192, 1024))
    backend = d.DiffusionBackend()
    target = DiffusionDeviceTarget(
        device = "cpu",
        dtype = torch.float16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
    )
    decision = backend._small_host_decision(
        str(tmp_path), {}, target, torch.float16, lora_active = False
    )
    assert decision is not None and not decision.engaged and decision.refuse is None


def test_refusal_sentence_stops_before_loading_weights_when_even_small_way_does_not_fit(
    tiny_ideogram46_bf16, monkeypatch
):
    root, _inv_freq = tiny_ideogram46_bf16
    backend = d.DiffusionBackend()
    _arm_simulated_fp16_t4(monkeypatch, backend, ram_total_mib = 8192, ram_avail_mib = 512)
    monkeypatch.setattr(d, "spill_capacity_mib", lambda: None)
    monkeypatch.setattr(sh, "spill_capacity_mib", lambda: None)
    loaded = []
    monkeypatch.setattr(d, "load_ideogram46_pipeline", lambda *a, **k: loaded.append((a, k)))
    with pytest.raises(RuntimeError, match = "even the low-memory route needs about"):
        backend.load_pipeline(str(root / "whole"), family_override = "ideogram-4.6", speed_mode = "off")
    assert loaded == []
