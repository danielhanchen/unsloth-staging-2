# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ComfyUI's save nodes write model.diffusion_model. before every name and FLUX's norm .scale as .weight."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
np = pytest.importorskip("numpy")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

import core.inference.diffusion as d  # noqa: E402
from core.inference import diffusion_comfy_quant as cq  # noqa: E402
from core.inference import diffusion_single_file_converters as conv  # noqa: E402

PREFIX = "model.diffusion_model."


@pytest.fixture(autouse = True)
def _registry_as_shipped(monkeypatch):
    """The shim lives in diffusers' registry, so an earlier GGUF load would hide the bug."""
    from diffusers.loaders import single_file_model as sfm

    d._register_unregistered_single_file_classes()
    monkeypatch.setattr(
        sfm,
        "SINGLE_FILE_LOADABLE_CLASSES",
        {name: dict(entry) for name, entry in sfm.SINGLE_FILE_LOADABLE_CLASSES.items()},
    )


def _filled(model):
    torch.manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.05)
    return model.eval()


def _saved_by_comfyui(published: dict) -> dict:
    return {
        PREFIX + (k[: -len("scale")] + "weight" if k.endswith("_norm.scale") else k): v
        for k, v in published.items()
    }


# diffusers name -> the published FLUX.2 name
_FLUX2 = (
    ("time_guidance_embed.timestep_embedder.linear_1.", "time_in.in_layer."),
    ("time_guidance_embed.timestep_embedder.linear_2.", "time_in.out_layer."),
    ("context_embedder.", "txt_in."),
    ("x_embedder.", "img_in."),
    ("_modulation_img.linear.", "_modulation_img.lin."),
    ("_modulation_txt.linear.", "_modulation_txt.lin."),
    ("single_stream_modulation.linear.", "single_stream_modulation.lin."),
    ("proj_out.", "final_layer.linear."),
    ("single_transformer_blocks.", "single_blocks."),
    ("transformer_blocks.", "double_blocks."),
    (".attn.to_qkv_mlp_proj.", ".linear1."),
    (".attn.to_out.0.", ".img_attn.proj."),
    (".attn.to_out.", ".linear2."),
    (".attn.to_add_out.", ".txt_attn.proj."),
    (".attn.norm_added_q.weight", ".txt_attn.norm.query_norm.scale"),
    (".attn.norm_added_k.weight", ".txt_attn.norm.key_norm.scale"),
    (".ff.linear_in.", ".img_mlp.0."),
    (".ff.linear_out.", ".img_mlp.2."),
    (".ff_context.linear_in.", ".txt_mlp.0."),
    (".ff_context.linear_out.", ".txt_mlp.2."),
)


def _published_flux2(model) -> dict:
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {}
    for name in [k for k in state if k.endswith(".attn.to_q.weight")]:
        stem = name[: -len("to_q.weight")]
        for q, k, v, theirs in (
            ("to_q", "to_k", "to_v", "img_attn"),
            ("add_q_proj", "add_k_proj", "add_v_proj", "txt_attn"),
        ):
            parts = [state.pop(f"{stem}{x}.weight") for x in (q, k, v)]
            index = stem.split(".")[1]
            out[f"double_blocks.{index}.{theirs}.qkv.weight"] = torch.cat(parts)
    scale, shift = state.pop("norm_out.linear.weight").chunk(2)
    out["final_layer.adaLN_modulation.1.weight"] = torch.cat((shift, scale))
    for name, value in state.items():
        norm = "norm" if name.startswith("single_") else "img_attn.norm"
        for ours, theirs in (
            *_FLUX2,
            (".attn.norm_q.weight", f".{norm}.query_norm.scale"),
            (".attn.norm_k.weight", f".{norm}.key_norm.scale"),
        ):
            name = name.replace(ours, theirs)
        out[name] = value
    return {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}


def _klein_base(root, model):
    tok = root / "tokenizer"
    tok.mkdir(parents = True)
    words = ["<|endoftext|>", *(chr(c) for c in range(33, 127)), "\u0120"]
    (tok / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(words)}))
    (tok / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(str(tok))
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    tokenizer.save_pretrained(str(tok))
    text = transformers.Qwen3Config(
        vocab_size = 256,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 28,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    transformers.Qwen3ForCausalLM(text).save_pretrained(str(root / "text_encoder"))
    diffusers.AutoencoderKLFlux2(
        block_out_channels = (8, 8, 8, 8),
        layers_per_block = 1,
        latent_channels = 4,
        norm_num_groups = 4,
        sample_size = 32,
    ).save_pretrained(str(root / "vae"))
    diffusers.FlowMatchEulerDiscreteScheduler(shift = 3.0).save_pretrained(str(root / "scheduler"))
    model.save_config(str(root / "transformer"))
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Flux2KleinPipeline",
                "is_distilled": True,
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3ForCausalLM"],
                "tokenizer": ["transformers", "Qwen2Tokenizer"],
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            }
        )
    )


def test_a_klein_merge_saved_by_comfyui_draws_the_same_picture_as_the_published_file(tmp_path):
    model = _filled(
        diffusers.Flux2Transformer2DModel(
            patch_size = 1,
            in_channels = 16,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 96,
            timestep_guidance_channels = 32,
            axes_dims_rope = (4, 4, 4, 4),
            guidance_embeds = False,
        )
    )
    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    _klein_base(base, model)
    published = _published_flux2(model)
    save_file(published, str(picks / "published.safetensors"))
    save_file(
        _saved_by_comfyui(published),
        str(picks / "myMerge_00001_.safetensors"),
        metadata = {"prompt": "{}", "workflow": "{}"},
    )

    backend = d.DiffusionBackend()

    def picture(name):
        backend.load_pipeline(
            str(picks),
            gguf_filename = name,
            model_kind = "single_file",
            base_repo = str(base),
            family_override = "flux.2-klein",
        )
        state = {k: v.clone() for k, v in backend._state.pipe.transformer.state_dict().items()}
        out = backend.generate(prompt = "a cat", width = 256, height = 256, steps = 2, seed = 0)
        return np.asarray(out["images"][0]), state

    saved, saved_state = picture("myMerge_00001_.safetensors")
    reference, state = picture("published.safetensors")
    assert saved_state.keys() == state.keys()
    assert all(torch.equal(saved_state[k], state[k]) for k in state)
    assert np.array_equal(saved, reference)


def _qwen_image(tmp_path):
    model = _filled(
        diffusers.QwenImageTransformer2DModel(
            patch_size = 2,
            in_channels = 16,
            out_channels = 4,
            num_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 32,
            axes_dims_rope = (4, 6, 6),
        )
    )
    model.save_config(str(tmp_path / "transformer"))
    return model


def _load(cls, path, tmp_path):
    d._install_saved_names(cls, d.logger)
    kwargs = {"config": str(tmp_path), "subfolder": "transformer", "torch_dtype": torch.bfloat16}
    scan = cq.scan_comfy_quant(str(path))
    if scan is None:
        return cls.from_single_file(str(path), **kwargs)
    return cq.load_comfy_quant_transformer(cls, str(path), scan, kwargs, int8_backend = None)


@pytest.mark.parametrize("whole_checkpoint", [False, True])
def test_a_qwen_image_fp8_file_saved_by_comfyui_loads(tmp_path, whole_checkpoint):
    """qwen_image_2512_fp8_e4m3fn, qwen_image_edit_2509_fp8_e4m3fn; with an encoder and VAE inside, Qwen-Rapid-AIO."""
    model = _qwen_image(tmp_path)
    state = {
        PREFIX + k: v.to(torch.float8_e4m3fn).contiguous() for k, v in model.state_dict().items()
    }
    if whole_checkpoint:
        state["text_encoders.qwen25_7b.transformer.model.norm.weight"] = torch.zeros(4)
        state["vae.decoder.conv1.weight"] = torch.zeros(4)
    save_file(state, str(tmp_path / "file.safetensors"))
    loaded = _load(type(model), tmp_path / "file.safetensors", tmp_path).state_dict()
    for name, value in model.state_dict().items():
        assert not loaded[name].is_meta, name
        assert torch.equal(loaded[name], value.to(torch.float8_e4m3fn).to(torch.bfloat16)), name


def test_a_scaled_fp8_file_saved_by_comfyui_loads(tmp_path):
    model = _qwen_image(tmp_path)
    state, want = {}, {}
    for name, value in model.state_dict().items():
        if value.dim() == 2 and "transformer_blocks" in name:
            codes = value.to(torch.float8_e4m3fn)
            stem = PREFIX + name[: -len(".weight")]
            state[stem + ".weight"] = codes.contiguous()
            state[stem + ".weight_scale"] = torch.tensor(2.0)
            conf = json.dumps({"format": "float8_e4m3fn"}).encode()
            state[stem + ".comfy_quant"] = torch.tensor(list(conf), dtype = torch.uint8)
            want[name] = (codes.to(torch.float32) * 2.0).to(torch.bfloat16)
        else:
            state[PREFIX + name] = value.to(torch.bfloat16).contiguous()
            want[name] = value.to(torch.bfloat16)
    save_file(state, str(tmp_path / "file.safetensors"))
    loaded = _load(type(model), tmp_path / "file.safetensors", tmp_path).state_dict()
    assert all(torch.equal(loaded[k], v) for k, v in want.items())


def test_krea2_leftover_projections_are_dropped_and_unknown_names_still_refused():
    leftovers = {f"{PREFIX}last.{x}.weight": torch.zeros(2, 2) for x in ("down", "up")}
    known = {PREFIX + "last.linear.weight": torch.ones(2, 2)}
    converted = conv.krea2_checkpoint_to_diffusers(checkpoint = {**known, **leftovers})
    assert list(converted) == ["final_layer.linear.weight"]
    with pytest.raises(ValueError, match = "not a Krea 2 transformer key"):
        conv.krea2_checkpoint_to_diffusers(checkpoint = {"last.side.weight": torch.zeros(2, 2)})


def test_only_flux_norms_are_renamed_and_the_shim_goes_on_once():
    seen = []
    keys = {PREFIX + "blocks.0.norm.query_norm.weight": 0}

    def mapping_fn(checkpoint = None, **kwargs):
        seen.append(list(checkpoint))
        return checkpoint

    for name in ("Flux2Transformer2DModel", "ZImageTransformer2DModel"):
        once = conv.reads_saved_names(name, mapping_fn)
        assert conv.reads_saved_names(name, once) is once
        once(checkpoint = dict(keys), config = {})
    assert seen == [["blocks.0.norm.query_norm.scale"], ["blocks.0.norm.query_norm.weight"]]
