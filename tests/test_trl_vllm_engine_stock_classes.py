# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
import types

import pytest

PATCHES = (
    "patch_vllm_transformers_attention_interface",
    "patch_vllm_transformers_backend_class_isolation",
    "patch_vllm_transformers_backend_stock_classes",
)


def test_helper_applies_all_three_zoo_patches(monkeypatch):
    from unsloth.models.rl_replacements import _unsloth_vllm_builds_stock_classes as stock

    calls = []
    zoo = types.ModuleType("unsloth_zoo.vllm_utils")
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", zoo)
    assert stock() is False
    for name in PATCHES:
        setattr(zoo, name, lambda name = name: calls.append(name) or True)
    assert stock() is True
    assert calls == list(PATCHES)


def test_engine_still_starts_when_zoo_cannot_import_its_vllm_part(monkeypatch):
    from unsloth.models.rl_replacements import _unsloth_vllm_builds_stock_classes as stock

    class Broken(types.ModuleType):
        def __getattr__(self, name):
            raise RuntimeError(name)

    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", Broken("unsloth_zoo.vllm_utils"))
    assert stock() is False


def test_trl_engine_is_built_after_the_patches():
    generation = pytest.importorskip("trl.generation.vllm_generation")
    from unsloth.models import rl_replacements

    rl_replacements.vllm_generation_init_patch()
    names = generation.VLLMGeneration._init_vllm.__code__.co_names
    assert names.index("_unsloth_vllm_builds_stock_classes") < names.index("LLM")
    assert (
        generation._unsloth_vllm_builds_stock_classes
        is rl_replacements._unsloth_vllm_builds_stock_classes
    )
