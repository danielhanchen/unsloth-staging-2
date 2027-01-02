# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from test_ideogram4_single_files import tiny  # pytest fixture
from test_ideogram46_single_files import _write_gguf

from core.inference import (
    diffusion,
    diffusion_families,
    diffusion_ideogram4,
    media_load_ids as ids,
    same_media_load as reuse,
)
from core.inference.diffusion_ideogram4 import unconditional_path_for
from models.inference import DiffusionLoadRequest


def test_new_matching_partner_beats_resident_fallback(tiny, tmp_path):
    torch.set_num_threads(1)
    pair = tiny / "files" / "bf16"
    first = tmp_path / "ideogram4-Q8_0.gguf"
    fallback = tmp_path / "ideogram4_unconditional-Q4_0.gguf"
    exact = tmp_path / "ideogram4_unconditional-Q8_0.gguf"
    _write_gguf(first, load_file(pair / "ideogram4_bf16.safetensors"), "Q8_0")
    second = load_file(pair / "ideogram4_unconditional_bf16.safetensors")
    _write_gguf(fallback, second, "Q4_0")
    assert unconditional_path_for(first) == str(fallback)
    request = DiffusionLoadRequest(model_path = str(tmp_path), gguf_filename = first.name)
    kw = dict(gguf_filename = request.gguf_filename, base_repo = str(tiny / "base"))
    engine = diffusion.DiffusionBackend()

    def load():
        engine.validate_load_request(request.model_path, **kw)
        engine.load_pipeline(request.model_path, local_files_only = True, **kw)

    def draw():
        return np.asarray(
            engine.generate(
                prompt = "a red cube",
                width = 256,
                height = 256,
                steps = 20,
                guidance = 7.0,
                seed = 0,
            )["images"][0]
        )

    ids._reset_for_tests()
    try:
        key = reuse.load_key(request, None, engine)
        assert key is not None
        prior = ids.admitting("diffusion", engine, "first")
        load()
        ids.admitted("diffusion", engine, "first", prior, key)
        previous = draw()
        _write_gguf(exact, second, "Q8_0")
        assert unconditional_path_for(first) == str(exact)
        now = reuse.load_key(request, None, engine)
        assert now is not None
        kept = ids.rejoin("diffusion", engine, "again", lambda k, s: reuse.same_load(k, now, s))
        if not kept:
            engine.unload()
            load()
        reloaded = draw()
        if kept:
            assert np.array_equal(previous, reloaded)
        engine.unload()
        load()
        fresh = draw()
        assert not np.array_equal(previous, fresh)
        different = int(np.any(reloaded != fresh, axis = 2).sum())
        assert different == 0, f"rejoined={kept}, {different} pixels differ from a fresh load"
    finally:
        ids._reset_for_tests()
        engine.unload()


def test_ideogram4_partner_lifecycle_and_invariants(tmp_path, monkeypatch):
    state = SimpleNamespace(offload_policy = "none", discovered_encoders = {})

    folder = tmp_path / "flat"
    folder.mkdir()
    first = folder / "ideogram4-Q8_0.gguf"
    first.write_bytes(b"first-ideogram4")
    req = DiffusionLoadRequest(model_path = str(folder), gguf_filename = first.name)

    k0 = reuse.load_key(req, None)
    assert k0 is not None
    assert reuse.same_load(k0, reuse.load_key(req, None), state)

    (folder / "notes.txt").write_text("unrelated", encoding = "utf-8")
    (folder / "other-Q8_0.gguf").write_bytes(b"unrelated-gguf")
    assert reuse.same_load(k0, reuse.load_key(req, None), state)

    partner = folder / "ideogram4_unconditional-Q8_0.gguf"
    partner.write_bytes(b"partner-v1")
    k1 = reuse.load_key(req, None)
    assert not reuse.same_load(k0, k1, state)
    assert reuse.same_load(k1, reuse.load_key(req, None), state)

    partner.write_bytes(b"partner-v2-longer")
    st = partner.stat()
    os.utime(partner, ns = (st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    k2 = reuse.load_key(req, None)
    assert not reuse.same_load(k1, k2, state)
    assert reuse.same_load(k2, reuse.load_key(req, None), state)

    partner.unlink()
    k3 = reuse.load_key(req, None)
    assert not reuse.same_load(k2, k3, state)

    direct_req = DiffusionLoadRequest(model_path = str(first))
    kd0 = reuse.load_key(direct_req, None)
    assert kd0 is not None
    assert reuse.same_load(kd0, reuse.load_key(direct_req, None), state)
    partner.write_bytes(b"direct-partner")
    assert not reuse.same_load(kd0, reuse.load_key(direct_req, None), state)

    nested = tmp_path / "nested"
    (nested / "cond").mkdir(parents = True)
    (nested / "uncond").mkdir(parents = True)
    (nested / "cond" / "ideogram4-Q8_0.gguf").write_bytes(b"cond-model")
    nested_req = DiffusionLoadRequest(
        model_path = str(nested), gguf_filename = "cond/ideogram4-Q8_0.gguf"
    )
    kn0 = reuse.load_key(nested_req, None)
    assert kn0 is not None
    assert reuse.same_load(kn0, reuse.load_key(nested_req, None), state)
    (nested / "uncond" / "ideogram4_unconditional-Q8_0.gguf").write_bytes(b"uncond-model")
    assert not reuse.same_load(kn0, reuse.load_key(nested_req, None), state)

    id4_family = diffusion_families.detect_family("ideogram-4")
    assert reuse._on_disk(str(folder), None, id4_family) is not None

    detect_calls = []
    real_detect = diffusion_families.detect_family_for_pick
    monkeypatch.setattr(
        diffusion_families,
        "detect_family_for_pick",
        lambda *a, **kw: (detect_calls.append(a), real_detect(*a, **kw))[1],
    )
    hub_req = DiffusionLoadRequest(
        model_path = "stduhpf/ideogram-4-gguf", gguf_filename = "ideogram4-Q8_0.gguf"
    )
    kh0 = reuse.load_key(hub_req, None)
    assert kh0 is not None
    assert reuse.same_load(kh0, reuse.load_key(hub_req, None), state)
    assert detect_calls == []

    flux_dir = tmp_path / "flux"
    flux_dir.mkdir()
    (flux_dir / "flux1-dev-Q4_K_M.gguf").write_bytes(b"flux-placeholder")
    uncond_calls = []
    real_uncond = diffusion_ideogram4.unconditional_path_for
    monkeypatch.setattr(
        diffusion_ideogram4,
        "unconditional_path_for",
        lambda *a, **kw: (uncond_calls.append(a), real_uncond(*a, **kw))[1],
    )
    flux_req = DiffusionLoadRequest(model_path = str(flux_dir), gguf_filename = "flux1-dev-Q4_K_M.gguf")
    kf0 = reuse.load_key(flux_req, None)
    assert kf0 is not None
    assert reuse.same_load(kf0, reuse.load_key(flux_req, None), state)
    assert uncond_calls == []
