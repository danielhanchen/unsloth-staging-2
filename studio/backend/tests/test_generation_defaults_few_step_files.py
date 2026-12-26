# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image files with a speed LoRA inside run the steps their name states, without guidance."""

import pytest

from core.inference import diffusion as d
from core.inference import diffusion_families as df

EDIT = "lightx2v/Qwen-Image-Edit-2511-Lightning"
T2I = "lightx2v/Qwen-Image-2512-Lightning"
RAPID = "Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF"
FILES = [
    (
        EDIT,
        "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_comfyui_4steps_v1.0.safetensors",
        4,
        1.0,
    ),
    (EDIT, "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors", 8, 1.0),
    (T2I, "qwen_image_2512_fp8_e4m3fn_scaled_comfyui_4steps_v1.0.safetensors", 4, 1.0),
    ("/models/diffusion_models", "Qwen-Rapid-AIO-NSFW-v11.1_Q4_K_M.gguf", 4, 1.0),
    ("/models/checkpoints", "Qwen-Rapid-AIO-v1-8step.safetensors", 8, 1.0),
    (RAPID, "v50/qwen-rapid-nsfw-v5.0-Q4_K_S.gguf", 4, 1.0),
    # not distilled, or a family with a recipe of its own; the page asks the same in image-few-step-files.test.ts
    (EDIT, "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors", 40, 4.0),
    (T2I, "qwen_image_2512_fp8_e4m3fn_scaled.safetensors", 50, 4.0),
    ("chatrlabs/Qwen-Image-2.1-Omni", "qwen-image-2.1-step90000-Q8_0.gguf", 25, 1.0),
    ("me/Qwen-Image", "qwen-image-lora-merge-step2500.safetensors", 20, 4.0),
    ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf", 40, 4.0),
]


@pytest.mark.parametrize(("repo", "name", "steps", "guidance"), FILES)
def test_the_loaded_model_reports_the_recipe_of_the_file(repo, name, steps, guidance):
    found = d._generation_defaults_for(repo, name, "Qwen/Qwen-Image-Edit-2511")
    assert found == {"steps": steps, "guidance": guidance}


def test_the_family_key_of_a_few_step_row_stays():
    assert df._generation_defaults_row(FILES[0][1]) == ("qwen-image-edit", 4, 1.0)
