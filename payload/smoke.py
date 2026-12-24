"""Fresh install check: import, load a tiny Llama, 3 LoRA steps on the CPU, save, reload in a new process."""
import json, os, sys, time
from importlib.metadata import version, PackageNotFoundError
out, phase = sys.argv[1], sys.argv[2]
MAC = sys.platform == "darwin"
R = json.load(open(out)) if os.path.exists(out) else {}
def ver(p):
    try: return version(p)
    except PackageNotFoundError: return None
def save(): json.dump(R, open(out, "w"), indent=1)
R["python"] = sys.version.split()[0]
R["versions"] = {p: ver(p) for p in ("unsloth","unsloth_zoo","torch","torchvision","torchaudio","torchcodec","xformers","triton","triton-windows","torchao","bitsandbytes","mslk","transformers","trl","peft","mlx","numpy")}
save()
t = time.time()
import unsloth, unsloth_zoo, torch
R["mslk"] = "hidden" if "mslk" in sys.modules and sys.modules["mslk"] is None else "loaded" if "mslk" in sys.modules else "not imported"; R["import_s"] = round(time.time() - t, 1); R["torch"] = torch.__version__; R["cuda_build"] = torch.version.cuda
R["from"] = [os.path.dirname(unsloth.__file__), os.path.dirname(unsloth_zoo.__file__)]
assert "site-packages" in unsloth.__file__ and "site-packages" in unsloth_zoo.__file__
def _nms():
    import torchvision; return torchvision.ops.nms(torch.tensor([[0.,0,1,1],[0,0,1,1]]), torch.tensor([.9,.8]), .5).tolist()
def _audio():
    import torchaudio; torchaudio.functional.resample(torch.randn(1, 800), 16000, 8000); return torchaudio.__version__
def _xf():
    import xformers.ops as x; q = torch.randn(1, 4, 8); return list(x.memory_efficient_attention(q, q, q).shape)
bad = []
for n, p, f in (("torchvision_nms", "torchvision", _nms), ("torchaudio_import", "torchaudio", _audio), ("xformers_import", "xformers", _xf)):
    if ver(p) is None: R[n] = "not installed"; continue
    try: R[n] = f()
    except Exception as e: R[n] = f"FAIL {type(e).__name__}: {e}"[:400]; bad += [n] if n != "xformers_import" else []
R.setdefault("device", {})[phase] = getattr(unsloth, "DEVICE_TYPE", None)
R["import"] = "ok"; save(); assert not bad, bad
if phase == "gpuimport":
    assert "unsloth.models" in sys.modules and "unsloth_zoo.temporary_patches" in sys.modules
    from unsloth_zoo.temporary_patches.common import torch_compile_options
    R["gpuimport"] = "ok"; R["compile_options"] = str(torch_compile_options)[:300]; save(); sys.exit(0)
if os.name == "nt" and torch.version.cuda and not torch.cuda.is_available():
    # torch's is_current_stream_capturing crashes (access violation) on Windows without an NVIDIA driver, on every torch here: a limit of this runner.
    import torch.cuda.graphs; torch.cuda.graphs.is_current_stream_capturing = torch.cuda.is_current_stream_capturing = lambda: False; R["capture_stub"] = True
from unsloth import FastLanguageModel
ids = torch.arange(5, 37)[None]
def logits(m):
    m.eval()
    with torch.no_grad(): return m(input_ids = ids.to(m.device)).logits.float().cpu()
if phase == "train":
    if not MAC:
        from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
        AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM").save_pretrained("tiny")
        torch.manual_seed(0)
        LlamaForCausalLM(LlamaConfig(vocab_size = 32000, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 256)).save_pretrained("tiny")
        path = os.path.abspath("tiny")
    else: path = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 64, load_in_4bit = False)
    R["load"] = type(model).__name__; save()
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = "unsloth", random_state = 0)
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ds = Dataset.from_dict({"text": ["The quick brown fox jumps over the lazy dog. " * 2] * 12})
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = SFTConfig(output_dir = "o", max_steps = 3, per_device_train_batch_size = 2, learning_rate = 1e-2, logging_steps = 1, report_to = "none", dataset_text_field = "text", max_length = 32, save_strategy = "no"))
    r = tr.train()
    R["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h] if getattr(tr, "state", None) else str(r)[:200]; save()
    if not MAC:
        assert len(R["losses"]) == 3 and all(x == x for x in R["losses"]) and R["losses"][-1] < R["losses"][0], R["losses"]
        torch.save(logits(model), "ref.pt")
    model.save_pretrained("lora"); tok.save_pretrained("lora"); R["train"] = "ok"; save()
else:
    model, tok = FastLanguageModel.from_pretrained(os.path.abspath("lora"), max_seq_length = 64, load_in_4bit = False)
    if not MAC:
        d = (logits(model) - torch.load("ref.pt")).abs().max().item(); R["reload_max_diff"] = d; assert d < 1e-3, d
        fresh, _ = FastLanguageModel.from_pretrained(os.path.abspath("tiny"), max_seq_length = 64, load_in_4bit = False)
        R["lora_effect"] = (logits(fresh) - torch.load("ref.pt")).abs().max().item(); assert R["lora_effect"] > 10 * max(d, 1e-4)
    R["reload"] = "ok"; save()
