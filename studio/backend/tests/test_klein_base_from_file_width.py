# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A FLUX.2 klein fine-tune takes its text encoder and VAE from the base of its own size, whatever its name says."""

import json
import struct
from types import SimpleNamespace

import pytest

from core.inference import diffusion as d
from core.inference import diffusion_compat as compat
from core.inference.diffusion_families import detect_family, detect_family_for_pick

FOUR = "black-forest-labs/FLUX.2-klein-4B"
NINE = "black-forest-labs/FLUX.2-klein-9B"
NINE_BASE = "black-forest-labs/FLUX.2-klein-base-9B"
KLEIN = detect_family("", "flux.2-klein")


def _file(
    folder,
    name,
    width,
    prefix = "model.diffusion_model.",
):
    shapes = {
        f"{prefix}{key}": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for key, shape in (
            ("double_stream_modulation_img.lin.weight", [6 * width, width]),
            ("single_stream_modulation.lin.weight", [3 * width, width]),
            ("img_in.weight", [width, 128]),
        )
    }
    raw = json.dumps(shapes).encode()
    folder.mkdir(exist_ok = True)
    (folder / name).write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(folder), name


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(compat, "_INNER_DIM_CACHE", {})
    monkeypatch.setattr(d, "_remember_companion_base", lambda *a: None)


@pytest.mark.parametrize(
    ("name", "width", "base"),
    [
        ("bigLove_klein4_fp8.safetensors", 4096, NINE),
        ("PornMaster_Flux2Klein_v4_Base_fp8.safetensors", 4096, NINE_BASE),
        ("unStableRevolutionF2K4b.safetensors", 3072, FOUR),
        # the name was right before and stays right
        ("flux-2-klein-9b.safetensors", 4096, NINE),
        ("flux-2-klein-base-9b.safetensors", 4096, NINE_BASE),
    ],
)
def test_a_file_from_a_comfyui_folder_gets_the_base_of_its_width(tmp_path, name, width, base):
    folder, name = _file(tmp_path / "diffusion_models", name, width)
    fam = detect_family_for_pick(folder, name)
    assert fam.name == "flux.2-klein"
    resolved = d._resolve_base_repo(folder, None, fam, None, name)
    assert resolved == base
    compat.assert_flux2_pick_compatible(fam, folder, name, resolved)


def test_a_base_the_user_names_is_kept_and_a_wrong_one_is_refused_in_plain_words(tmp_path):
    folder, name = _file(tmp_path / "diffusion_models", "merge.safetensors", 4096)
    assert d._resolve_base_repo(folder, FOUR, KLEIN, None, name) == FOUR
    with pytest.raises(ValueError, match = "is a FLUX.2-klein-9B"):
        compat.assert_flux2_pick_compatible(KLEIN, folder, name, FOUR)


def test_a_hub_file_is_asked_once_and_an_unreadable_one_keeps_the_base(monkeypatch):
    asked = []

    class _Hub:
        def parse_safetensors_file_metadata(
            self,
            repo_id,
            filename,
            token = None,
        ):
            asked.append(filename)
            if "gone" in filename:
                raise OSError("offline")
            key = "double_stream_modulation_img.lin.weight"
            return SimpleNamespace(tensors = {key: SimpleNamespace(shape = [24576, 4096])})

    monkeypatch.setattr("huggingface_hub.HfApi", _Hub)
    monkeypatch.setattr(compat, "_local_gguf_path", lambda *a: None)
    monkeypatch.setattr(d, "_hf_base_model", lambda *a: "someone/an-untrusted-merge")
    for _ in range(3):
        assert d._resolve_base_repo("me/klein-mix", None, KLEIN, None, "mix.safetensors") == NINE
    assert asked == ["mix.safetensors"]
    assert d._resolve_base_repo("me/klein-mix", None, KLEIN, None, "gone.safetensors") == FOUR
