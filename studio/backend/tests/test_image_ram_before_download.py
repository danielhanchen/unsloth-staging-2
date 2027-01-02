# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, diffusion_component_sizes, diffusion_memory
from core.inference import diffusion_small_host as small_host
from core.inference import diffusion_transformer_quant as transformer_quant
from core.inference.diffusion_families import detect_family
from utils import host_memory

HIDREAM = "HiDream-ai/HiDream-I1-Fast"
GB = 1000**3


@pytest.fixture
def pc(monkeypatch):
    """The refusal before the download; Windows has no scratch file to spill the converted weights to."""
    for name in (
        small_host.SMALL_HOST_ENV,
        small_host.HOST_RAM_CHECK_ENV,
        small_host.DOWNLOAD_FIRST_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    looked = []

    def of(
        ram_gib,
        used_gib = 4,
        *,
        base = HIDREAM,
        dtype = torch.float16,
        stored = "BF16",
        planned = None,
        spill_mib = None,
        returns_mib = 0,
        **settings,
    ):
        backend = diffusion.DiffusionBackend()
        target = types.SimpleNamespace(dtype = dtype, backend = "cuda", device = "cuda", ordinal = None)
        monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a: target)
        monkeypatch.setattr(backend, "_outgoing_host_mib", lambda: returns_mib)
        monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *_a, **_k: planned)
        monkeypatch.setattr(diffusion, "spill_capacity_mib", lambda: spill_mib)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        monkeypatch.setattr(
            diffusion_memory,
            "_allocatable_host_memory_mib",
            lambda *_a: (ram_gib - used_gib) * 1024,
        )

        def sizes(repo, **_kwargs):
            looked.append(repo)
            size = diffusion_component_sizes.ComponentSize(
                "transformer", int(34.2 * GB), int(17.1 * GB), 0, ((stored, int(34.2 * GB)),)
            )
            return diffusion_component_sizes.ComponentSizes({"transformer": size})

        monkeypatch.setattr(diffusion_component_sizes, "component_sizes", sizes)
        monkeypatch.setattr(
            diffusion, "fp16_card_hosted_int8_plan_source", lambda *_a, **_k: "the hosted file"
        )
        monkeypatch.setattr(transformer_quant, "torch_is_rocm", lambda: False)
        monkeypatch.setattr(transformer_quant, "is_stubbed", lambda _name: False)
        monkeypatch.setattr(transformer_quant, "_capability", lambda _ordinal = None: (7, 5))
        return backend._pipeline_int8_ram_refusal(
            detect_family(base), {"repo_id": base, **settings}
        )

    of.looked = looked
    return of


def test_the_refusal_after_the_download_comes_before_it(pc):
    said = pc(16)
    assert "even the low-memory route needs about 18.9 GB" in said
    after = small_host.decide_small_host(
        {
            "transformer": small_host.StoredComponent(
                "transformer", int(34.2 * GB) >> 20, "bfloat16"
            )
        },
        torch.float16,
        device = "cuda",
        host_total_mib = 16 * 1024,
        host_available_mib = 13 * 1024,
    )
    assert after.refuse == said


def test_what_loads_is_not_refused(pc):
    assert pc(24) is None
    assert pc.looked == []
    assert pc(16, dtype = torch.bfloat16) is None
    assert pc(16, transformer_quant = "none") is None
    assert pc(16, memory_verdict = False) is None
    assert pc(16, planned = "int8") is None
    assert pc(16, loras = [{"id": "x", "weight": 1.0}]) is None
    assert pc(16, spill_mib = 200 * 1024) is None
    assert pc.looked == []
    assert pc(16, stored = "F16") is None
    assert pc.looked == [HIDREAM]


def test_ram_that_is_free_now_counts_and_ram_in_use_by_others_does_not_refuse(pc):
    assert pc(20, 10) is not None
    assert pc(20, 1) is None
    assert pc(20, 10, returns_mib = 9 * 1024) is None
    assert pc(24, 12) is None


def test_ram_for_a_load():
    room = host_memory.ram_for_a_load_mib
    assert room(None) is None
    assert room(16384) == 13312 == room(16384, 8192)
    assert room(16384, 15000) == 15000
    assert room(16384, 40000) == 16384


@pytest.mark.parametrize(
    "base", ["Qwen/Qwen-Image-2.1", "black-forest-labs/FLUX.2-klein-4B", "Tongyi-MAI/Z-Image-Turbo"]
)
def test_a_card_that_reads_the_hosted_int8_file_is_not_refused(pc, base):
    assert pc(8, base = base) is None
    assert pc.looked == []
    assert pc(8, base = base, speed_mode = "off") is not None
    assert pc(8, base = base, memory_mode = "low_vram") is not None


def test_a_load_that_does_not_ask_the_rule_is_not_refused(pc, monkeypatch):
    monkeypatch.setenv(small_host.DOWNLOAD_FIRST_ENV, "0")
    assert pc(16) is None


def test_ideogram46_bf16_refuses_before_download_but_fp8_and_nf4_do_not(pc, monkeypatch):
    bf16_repo = "ideogram-ai/Ideogram-4.6-dev"
    fp8_repo = "ideogram-ai/Ideogram-4.6-dev-fp8"
    nf4_repo = "ideogram-ai/Ideogram-4.6-dev-nf4"
    by_repo = {
        bf16_repo: diffusion_component_sizes.ComponentSize(
            "transformer", int(18.56 * GB), int(9.28 * GB), 0, (("BF16", int(18.56 * GB)),)
        ),
        fp8_repo: diffusion_component_sizes.ComponentSize(
            "transformer",
            int(9.28 * GB),
            int(9.28 * GB),
            0,
            (("F8_E4M3", int(9.28 * GB)), ("BF16", int(0.003 * GB))),
        ),
        nf4_repo: diffusion_component_sizes.ComponentSize(
            "transformer",
            int(5.68 * GB),
            int(0.46 * GB),
            int(4.48 * GB),
            (("BF16", int(0.64 * GB)), ("F32", int(0.56 * GB))),
        ),
    }
    backend = diffusion.DiffusionBackend()
    target = types.SimpleNamespace(dtype = torch.float16, backend = "cuda", device = "cuda", ordinal = None)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a: target)
    monkeypatch.setattr(backend, "_outgoing_host_mib", lambda: 0)
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *_a, **_k: None)
    monkeypatch.setattr(
        diffusion_component_sizes,
        "component_sizes",
        lambda repo, **_k: diffusion_component_sizes.ComponentSizes({"transformer": by_repo[repo]}),
    )
    monkeypatch.setattr(transformer_quant, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(transformer_quant, "is_stubbed", lambda _n: False)
    monkeypatch.setattr(transformer_quant, "_capability", lambda _o = None: (7, 5))

    def ask(
        repo,
        ram_gib,
        used_gib = 3,
        *,
        dtype = torch.float16,
        spill_mib = None,
    ):
        target.dtype = dtype
        monkeypatch.setattr(diffusion, "spill_capacity_mib", lambda: spill_mib)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        monkeypatch.setattr(
            diffusion_memory,
            "_allocatable_host_memory_mib",
            lambda *_a: (ram_gib - used_gib) * 1024,
        )
        return backend._pipeline_int8_ram_refusal(detect_family(repo), {"repo_id": repo})

    said = ask(bf16_repo, 10, 2)
    assert said is not None and "even the low-memory route needs about" in said
    after = small_host.decide_small_host(
        {
            "transformer": small_host.StoredComponent(
                "transformer", by_repo[bf16_repo].stored_bytes >> 20, "bfloat16"
            )
        },
        torch.float16,
        device = "cuda",
        host_total_mib = 10 * 1024,
        host_available_mib = 8 * 1024,
    )
    assert after.refuse == said
    assert ask(bf16_repo, 12, 2, spill_mib = 200 * 1024) is None
    assert ask(bf16_repo, 10, 2, dtype = torch.bfloat16) is None
    assert ask(bf16_repo, 64, 4) is None
    assert ask(fp8_repo, 8, 3) is None
    assert ask(nf4_repo, 8, 3) is None
