"""A tiny Z-Image-Turbo for the MLX engine, laid out as the two Hub repos Studio reads. Real: tokenizer, VAE, configs (public files).
Tiny with random weights: the denoiser (2 layers, width 192) as a Q8_0 GGUF and the text encoder (3 layers, width 128)."""
import sys, os, json, shutil, pathlib, numpy as np
from huggingface_hub import constants
assert os.environ.get("CI") or pathlib.Path(constants.HF_HUB_CACHE).is_relative_to(pathlib.Path(__file__).resolve().parent), constants.HF_HUB_CACHE
out = pathlib.Path(sys.argv[1]); base = out / "Tongyi-MAI/Z-Image-Turbo"; gg = out / "unsloth/Z-Image-Turbo-GGUF"
if out.exists(): shutil.rmtree(out)
base.mkdir(parents=True, exist_ok=True); gg.mkdir(parents=True, exist_ok=True)
from huggingface_hub import snapshot_download
src = pathlib.Path(snapshot_download("Tongyi-MAI/Z-Image-Turbo", allow_patterns=["tokenizer/*", "vae/*", "scheduler/*", "model_index.json", "text_encoder/*.json"]))
for d in ("tokenizer", "vae", "scheduler"): shutil.copytree(src / d, base / d, dirs_exist_ok=True)
shutil.copy(src / "model_index.json", base)
(base / "README.md").write_text("---\nlibrary_name: diffusers\npipeline_tag: text-to-image\n---\ntiny copy\n"); (gg / "README.md").write_text("---\nbase_model: Tongyi-MAI/Z-Image-Turbo\npipeline_tag: text-to-image\n---\ntiny copy\n")
import torch, transformers
cfg = json.loads((src / "text_encoder/config.json").read_text())
cfg.update(hidden_size=128, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=64, intermediate_size=128)
for k in ("layer_types", "max_window_layers"): cfg.pop(k, None)
c = transformers.Qwen3Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type", "transformers_version")})
torch.manual_seed(0); m = transformers.Qwen3ForCausalLM(c).to(torch.bfloat16); m.save_pretrained(base / "text_encoder", safe_serialization=True)
import mlx.core as mx
from mlx.utils import tree_flatten
import tiny_mflux; tiny_mflux.shrink()
from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
mx.random.seed(0); T = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(ZImageTransformer().parameters())}
import gguf, re
def back(k):  # inverse of Studio's zimage_rename
    k = k.replace("all_final_layer.2-1.adaLN_modulation.0.", "all_final_layer.2-1.adaLN_modulation.1.")
    k = re.sub(r"^all_final_layer\.2-1\.", "final_layer.", k); k = re.sub(r"^all_x_embedder\.2-1\.", "x_embedder.", k)
    k = k.replace("t_embedder.linear1.", "t_embedder.mlp.0.").replace("t_embedder.linear2.", "t_embedder.mlp.2.")
    return k.replace(".attention.to_out.0.", ".attention.out.").replace(".attention.norm_q.", ".attention.q_norm.").replace(".attention.norm_k.", ".attention.k_norm.")
W = gguf.GGUFWriter(str(gg / "z-image-turbo-Q8_0.gguf"), "z-image")
done = 0
for k, v in T.items():
    if ".attention.to_k." in k or ".attention.to_v." in k: continue
    if ".attention.to_q." in k:
        v = np.concatenate([T[k.replace("to_q", p)] for p in ("to_q", "to_k", "to_v")]); k = k.replace("to_q", "qkv")
    n = back(k); v = np.ascontiguousarray(v, dtype=np.float32)
    if v.ndim == 2 and n.endswith(".weight") and v.shape[-1] % 32 == 0:
        q = gguf.quantize(v, gguf.GGMLQuantizationType.Q8_0); W.add_tensor(n, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0); done += 1
    else: W.add_tensor(n, v)
W.write_header_to_file(); W.write_kv_data_to_file(); W.write_tensors_to_file(); W.close()
print("tiny model", len(T), "denoiser tensors,", done, "quantized;", {str(p.relative_to(out)): p.stat().st_size for p in out.rglob("*") if p.is_file() and p.stat().st_size > 1e6})
mirror = out / "unsloth/Z-Image-Turbo"; shutil.copytree(base, mirror)  # the copy Studio reads the base files from
(mirror / "README.md").write_text("---\nbase_model: Tongyi-MAI/Z-Image-Turbo\nlibrary_name: diffusers\n---\ntiny copy\n")
