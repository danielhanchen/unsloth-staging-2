"""SFT, DPO and GRPO, 3 steps each on the CPU with a tiny Llama and Unsloth. argv: OUT"""
import json, os, sys, traceback
import unsloth, torch
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
if os.name == "nt" and torch.version.cuda and not torch.cuda.is_available():
    import torch.cuda.graphs; torch.cuda.graphs.is_current_stream_capturing = torch.cuda.is_current_stream_capturing = lambda: False
R = {}; AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM").save_pretrained("tiny3"); torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size = 32000, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 256)).save_pretrained("tiny3")
def model():
    m, t = FastLanguageModel.from_pretrained(os.path.abspath("tiny3"), max_seq_length = 128, load_in_4bit = False)
    if t.pad_token is None: t.pad_token = t.eos_token
    return FastLanguageModel.get_peft_model(m, r = 8, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], random_state = 0), t
B = dict(output_dir = "o3", max_steps = 3, per_device_train_batch_size = 2, learning_rate = 1e-2, logging_steps = 1, report_to = "none", save_strategy = "no", seed = 0)
def sft():
    from trl import SFTTrainer, SFTConfig
    m, t = model(); ds = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog. " * k for k in (1, 2, 3, 2)] * 3})
    return SFTTrainer(model = m, processing_class = t, train_dataset = ds, args = SFTConfig(dataset_text_field = "text", max_length = 64, **B))
def dpo():
    from trl import DPOTrainer, DPOConfig
    m, t = model(); ds = Dataset.from_dict({"prompt": ["What is the sky? "] * 12, "chosen": ["The sky is blue and wide today."] * 12, "rejected": ["No idea."] * 12})
    return DPOTrainer(model = m, ref_model = None, processing_class = t, train_dataset = ds, args = DPOConfig(max_length = 64, **B))
def grpo():
    from trl import GRPOTrainer, GRPOConfig
    m, t = model(); ds = Dataset.from_dict({"prompt": ["Say something: "] * 12})
    return GRPOTrainer(model = m, processing_class = t, train_dataset = ds, reward_funcs = [lambda completions, **k: [float(len(c) % 7) for c in completions]], args = GRPOConfig(max_completion_length = 12, num_generations = 2, **B))
for n, f in (("sft", sft), ("dpo", dpo), ("grpo", grpo)):
    try: tr = f(); tr.train(); R[n] = [round(h["loss"], 6) for h in tr.state.log_history if "loss" in h]
    except BaseException as e: R[n] = f"FAIL {type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
    json.dump(R, open(sys.argv[1], "w"), indent = 1)
print("TRL3", json.dumps(R)); sys.stdout.flush(); os._exit(0)
