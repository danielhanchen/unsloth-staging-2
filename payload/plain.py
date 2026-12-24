"""The training part of smoke.py with stock transformers / peft / trl, no Unsloth."""
import json, os, sys, time
J = sys.argv[1]; import torch
R = {}; save = lambda: json.dump(R, open(J, "w"))
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM").save_pretrained("tiny"); torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size = 32000, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 256)).save_pretrained("tiny")
model = AutoModelForCausalLM.from_pretrained("tiny"); tok = AutoTokenizer.from_pretrained("tiny")
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
if tok.pad_token is None: tok.pad_token = tok.eos_token
ds = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog. " * 2] * 12})
tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, peft_config = LoraConfig(r = 8, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM"), args = SFTConfig(output_dir = "o", max_steps = 3, per_device_train_batch_size = 2, learning_rate = 1e-2, logging_steps = 1, report_to = "none", dataset_text_field = "text", max_length = 32, save_strategy = "no", use_cpu = True, bf16 = False, fp16 = False))
tr.train(); assert "unsloth" not in sys.modules
tr.model.save_pretrained("lora"); tok.save_pretrained("lora"); R["train"] = "ok"; save()
