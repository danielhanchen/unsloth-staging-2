"""A tiny GGUF with the header of a real model: tiny_gguf.py PATH CONTEXT_LENGTH"""
import sys
def tiny_gguf(path, ctx):
    import gguf, numpy as np
    w = gguf.GGUFWriter(str(path), "qwen3"); w.add_name("Tiny"); w.add_context_length(ctx); w.add_embedding_length(64); w.add_block_count(28); w.add_feed_forward_length(128); w.add_head_count(4); w.add_head_count_kv(2); w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(1e6); w.add_file_type(15); w.add_tokenizer_model("gpt2"); w.add_token_list([f"t{i}" for i in range(64)]); w.add_token_types([1] * 64); w.add_token_merges(["t 1"]); w.add_chat_template("{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}")
    w.add_tensor("token_embd.weight", np.zeros((64, 64), dtype=np.float32)); w.add_tensor("output_norm.weight", np.zeros(64, dtype=np.float32))
    for i in range(28): w.add_tensor(f"blk.{i}.attn_norm.weight", np.zeros(64, dtype=np.float32)); w.add_tensor(f"blk.{i}.ffn_down.weight", np.zeros((64, 128), dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
tiny_gguf(sys.argv[1], int(sys.argv[2]))
