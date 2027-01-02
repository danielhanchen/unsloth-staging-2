import json, os, shutil, struct, subprocess, sys
from pathlib import Path
W = Path.cwd(); H = Path(__file__).resolve().parent; R = W / "r"; R.mkdir(); env = {**os.environ, "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": ""}
def sh(*a, **k): return subprocess.run([str(x) for x in a], env={**env, **k.pop("env", {})}, **k)
TREES = {"main": ["-R mine"], "this": []}
for t, diffs in TREES.items():
    for d in ("studio/backend", "unsloth"): shutil.copytree(W / d, R / t / d, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    for d in diffs: sh("git", "apply", "--exclude=*/tests/*", "--directory", f"r/{t}", *(["-R"] if d.startswith("-R") else []), H / (d.split()[-1] + ".diff"), check=True, cwd=W)
print({t: [(R / t / "studio/backend/utils" / f).exists() for f in ("datasets/without_torch.py", "hardware/attention_facts.py")] for t in TREES}, flush=True)
b = dict(hidden_size=4096, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, intermediate_size=14336, vocab_size=128256, max_position_embeddings=131072, model_type="llama", architectures=["LlamaForCausalLM"])
h = json.dumps({"model.norm.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode(); M = R / "llama"; M.mkdir(); (M / "config.json").write_text(json.dumps(b)); (M / "tokenizer_config.json").write_text("{}"); (M / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bytes(4))
sh(sys.executable, H / "mkdata.py", R / "data", stderr=subprocess.DEVNULL)
from datasets import load_from_disk
x = load_from_disk(str(R / "data/saved")); x.with_format("torch").save_to_disk(str(R / "data/saved_torch")); x.with_format("numpy", columns=["output"]).save_to_disk(str(R / "data/saved_numpy"))
from huggingface_hub import snapshot_download
for r in ("trl-internal-testing/zen", "hf-internal-testing/example-documents"): snapshot_download(r, repo_type="dataset", cache_dir=str(R / "hf/hub"))
def ways(tree, name, *a, **k):
    r = sh(sys.executable, "-u", H / "ways.py", R / tree, R / "data", R / "hf", W / "out" / f"{name}_{tree}.json", "--label", tree, *a, capture_output=True, text=True, encoding="utf-8", errors="replace", **k); print(r.stdout[-9000:], r.stderr[-1500:] if r.returncode else "", flush=True)
import importlib.metadata as md; print({n: md.version(n) for n in ("torch", "torchvision", "datasets", "transformers", "huggingface_hub")}, "torchcodec" in {d.metadata["Name"] for d in md.distributions()}, flush=True)
T = ("main", "this")
if sys.platform == "darwin":
    for n in ("one", "two"):
        for t in T: ways(t, n, "--only", "^(Hub, rows|Hub, downloaded earlier|CSV file|JSONL file)")
else:
    for t in T: ways(t, "one")
    for t in T: ways(t, "two", "--only", "^(Hub|CSV|JSON file|JSONL|folder of CSV|recipe seed, Hub)")
    for n in ("start1", "start2"):
        for t in T: ways(t, n, "--start", "--model", M, "--only", "^(CSV|JSONL) file")
    for t in T: ways(t, "answers", "--answers")
    print("answers", flush=True); sh(sys.executable, H / "cmp.py", W / "out" / "answers_main.json", W / "out" / "answers_this.json")
    C = str(R / "codec"); sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--target", C, "--no-deps", "torchcodec>=0.12.0")
    F = R / "ff"; conda = Path(os.environ.get("CONDA", "")) / ("Scripts/conda.exe" if os.name == "nt" else "bin/conda"); sh(conda, "create", "-y", "-q", "-p", F, "-c", "conda-forge", "--override-channels", "ffmpeg=7", stdout=subprocess.DEVNULL)
    e = {"PATH": str(F / "Library/bin") + os.pathsep + os.environ["PATH"]} if os.name == "nt" else {"LD_LIBRARY_PATH": str(F / "lib")}
    print(sh(sys.executable, "-c", "from torchcodec.decoders import AudioDecoder; import sys; getattr(sys.modules.get('torchcodec._internally_replaced_utils'), 'load_core_libraries', lambda: None)(); print('torchcodec loads')", env={**e, "PYTHONPATH": C}, capture_output=True, text=True).stdout, flush=True)
    for n in ("codec1", "codec2"):
        for t in T: ways(t, n, "--only", "^(Hub, rows|Parquet file|CSV file|JSONL file|Parquet with sound)", "--path", C, env=e)
