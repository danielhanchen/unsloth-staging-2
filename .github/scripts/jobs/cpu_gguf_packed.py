"""G402: LoRA on a GGUF base on the CPU backend. One arm per subprocess (clean peak RSS):

  packed     gguf_file + gguf_packed = True   (blocks stay packed, decoded per use)
  gguf16     gguf_file, dense load             (dequantized to 16-bit at load)
  bf16       the safetensors twin, 16-bit LoRA
  nf4        the safetensors twin, load_in_4bit = True (bitsandbytes CPU)

Per arm: load time, median step time (steps 3..N), peak RSS, losses, packed-module count. Packed arm with --exports:
adapter save_pretrained, reload of the adapter on the packed base (loss equal), LoRA GGUF export
(save_pretrained_gguf save_method = "lora") and a merged q8_0 GGUF export.

    python jobs/cpu_gguf_packed.py --arms packed,gguf16,bf16,nf4 --steps 30 --out cpu_gguf.json [--exports]
"""

import argparse, json, os, platform, statistics, subprocess, sys, time, traceback

GGUF_REPO = "unsloth/Qwen3-0.6B-GGUF"
SAFE_REPO = "unsloth/Qwen3-0.6B"


def _peak_rss_mb():
    if sys.platform == "win32":
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 2**20
        except Exception:
            return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


def _dataset(n = 64):
    from datasets import Dataset

    facts = [
        "The capital of France is Paris.",
        "Water boils at 100 degrees Celsius at sea level.",
        "The quick brown fox jumps over the lazy dog.",
        "Unsloth trains LoRA adapters on GGUF bases.",
        "A byte holds eight bits.",
        "The Pacific is the largest ocean on Earth.",
        "Light from the Sun reaches Earth in about eight minutes.",
        "Python lists are zero indexed.",
    ]
    rows = [" ".join(facts[(i + k) % len(facts)] for k in range(6)) for i in range(n)]
    return Dataset.from_dict({"text": rows})


def run_arm(arm, args):
    out = {
        "arm": arm,
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "system": platform.system(),
    }
    t0 = time.time()
    import torch
    import unsloth
    from unsloth import FastLanguageModel

    out["cpu_backend"] = bool(getattr(unsloth, "_IS_CPU_BACKEND", False))
    out["torch"] = torch.__version__
    import transformers

    out["transformers"] = transformers.__version__
    out["threads"] = torch.get_num_threads()
    name, load = _load_kwargs(arm, args)
    decodes = [0]
    if os.environ.get("G436_COMPILED_DECODE") == "1":
        # G436 E-6 prototype: the pure torch GGUF decode compiled per (type, shape) by Inductor, a single pass in C++.
        import torch._dynamo
        from unsloth.kernels import gguf_reference as _gref_c

        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        _gref_c.dequantize_gguf = torch.compile(_gref_c.dequantize_gguf, dynamic = False)
        out["compiled_decode"] = True
    if os.environ.get(
        "G413_COUNT_DECODES"
    ):  # G413: GGUF decodes per training step (engagement proof)
        from unsloth.kernels import gguf_reference as _gref

        _real = _gref.dequantize_gguf

        def _counted(*a, **k):
            decodes[0] += 1
            return _real(*a, **k)

        _gref.dequantize_gguf = _counted
        out["unsloth_file"] = unsloth.__file__
    t1 = time.time()
    model, tok = FastLanguageModel.from_pretrained(name, **load)
    out["load_s"] = round(time.time() - t1, 2)
    out["rss_after_load_mb"] = _peak_rss_mb()
    out["packed_modules"] = sum(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules())
    out["dtype"] = str(getattr(model, "dtype", None))
    out["linear4bit_modules"] = sum(type(m).__name__ == "Linear4bit" for m in model.modules())
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        lora_alpha = 16,
        lora_dropout = 0,
        random_state = 3407,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback

    times = []

    class Clock(TrainerCallback):
        def on_step_begin(self, *a, **k):
            self.t = time.perf_counter()

        def on_step_end(self, *a, **k):
            times.append(time.perf_counter() - self.t)

    config = SFTConfig(
        output_dir = os.path.join(args.workdir, f"run_{arm}"),
        per_device_train_batch_size = args.batch,
        gradient_accumulation_steps = 1,
        max_steps = args.steps,
        learning_rate = 2e-4,
        logging_steps = 1,
        warmup_steps = 2,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "none",
        save_strategy = "no",
        dataset_text_field = "text",
        max_length = args.seq,
        packing = False,
    )
    trainer = SFTTrainer(
        model = model,
        processing_class = tok,
        train_dataset = _dataset(),
        args = config,
        callbacks = [Clock()],
    )
    decodes_before = decodes[0]
    trainer.train()
    if os.environ.get("G413_COUNT_DECODES"):
        out["decodes_per_step"] = round((decodes[0] - decodes_before) / max(1, len(times)), 2)
    losses = [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]
    out["losses"] = losses
    out["step_s"] = [round(t, 3) for t in times]
    tail = times[2:] or times
    out["median_step_s"] = round(statistics.median(tail), 3)
    out["peak_rss_mb"] = _peak_rss_mb()
    out["loss_first3"] = round(sum(losses[:3]) / 3, 4)
    out["loss_last3"] = round(sum(losses[-3:]) / 3, 4)
    out["loss_decreased"] = out["loss_last3"] < out["loss_first3"]
    out["packed_after_train"] = sum(
        type(m).__name__ == "UnslothGGUFLinear" for m in model.modules()
    )
    if args.exports:
        out["exports"] = exports(model, tok, args, trainer, arm)
    out["total_s"] = round(time.time() - t0, 1)
    return out


def _load_kwargs(arm, args):
    load = dict(max_seq_length = args.seq, load_in_4bit = arm == "nf4")
    if arm in ("packed", "gguf16"):
        load.update(gguf_file = args.gguf_file, gguf_packed = arm == "packed")
        return args.gguf_repo, load
    return args.safe_repo, load


def exports(model, tok, args, trainer, arm):
    import torch

    res = {}
    adapter = os.path.join(args.workdir, f"adapter_{arm}")
    batch = tok(["The capital of France is Paris. A byte holds eight bits."], return_tensors = "pt")
    model.eval()
    with torch.no_grad():
        ref = model(**batch, labels = batch["input_ids"]).loss.item()
    res["eval_loss"] = ref

    def step(name, fn):
        try:
            res[name] = fn()
        except Exception as e:
            traceback.print_exc()
            res[name] = {"error": f"{type(e).__name__}: {e}"[:600]}

    step(
        "adapter_save",
        lambda: (
            model.save_pretrained(adapter),
            tok.save_pretrained(adapter),
            sorted(os.listdir(adapter)),
        )[2],
    )

    def lora_gguf():
        files = model.save_pretrained_gguf(
            os.path.join(args.workdir, "lora_gguf"),
            tok,
            save_method = "lora",
            quantization_method = "f16",
        )
        return files if isinstance(files, (str, list)) else str(files)

    if arm == "packed":
        step("lora_gguf", lora_gguf)

    def merged_q8():
        files = model.save_pretrained_gguf(
            os.path.join(args.workdir, "merged_gguf"), tok, quantization_method = "q8_0"
        )
        return files if isinstance(files, (str, list)) else str(files)

    if args.merged and arm == "packed":
        step("merged_q8_0", merged_q8)
    return res


def reload_check(args, arm):
    """Fresh process: the saved adapter on the same base gives the trained eval loss."""
    import torch
    from unsloth import FastLanguageModel
    from peft import PeftModel

    name, load = _load_kwargs(arm, args)
    model, tok = FastLanguageModel.from_pretrained(name, **load)
    model = PeftModel.from_pretrained(model, os.path.join(args.workdir, f"adapter_{arm}"))
    batch = tok(["The capital of France is Paris. A byte holds eight bits."], return_tensors = "pt")
    model.eval()
    with torch.no_grad():
        res = {
            "reload_eval_loss": model(**batch, labels = batch["input_ids"]).loss.item(),
            "packed_modules": sum(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules()),
        }
        # G413: after trainer.train() the model keeps accelerate's bf16 autocast forward, so the in-process eval runs
        # the float32 LoRA branch in bf16; under the same autocast the reload gives the trained eval loss bit for bit.
        with torch.autocast("cpu", dtype = torch.bfloat16):
            res["reload_eval_loss_bf16_autocast"] = model(
                **batch, labels = batch["input_ids"]
            ).loss.item()
    return res


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(
                errors = "replace"
            )  # Windows cp1252 consoles: the child logs carry emoji
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default = "packed,gguf16,bf16,nf4")
    p.add_argument("--steps", type = int, default = 30)
    p.add_argument("--seq", type = int, default = 128)
    p.add_argument("--batch", type = int, default = 2)
    p.add_argument("--gguf-repo", default = GGUF_REPO)
    p.add_argument("--gguf-file", default = "Qwen3-0.6B-Q4_K_M.gguf")
    p.add_argument("--safe-repo", default = SAFE_REPO)
    p.add_argument("--workdir", default = os.path.abspath("g402_work"))
    p.add_argument("--exports", action = "store_true")
    p.add_argument("--merged", action = "store_true")
    p.add_argument("--out", default = "cpu_gguf_packed.json")
    p.add_argument("--tiny", action = "store_true", help = "staging_ci passes it; 30 steps stay")
    p.add_argument("--one", default = None)
    p.add_argument("--reload", default = None)
    args = p.parse_args()
    os.makedirs(args.workdir, exist_ok = True)
    if args.one or args.reload:
        try:
            res = reload_check(args, args.reload) if args.reload else run_arm(args.one, args)
        except Exception as e:
            traceback.print_exc()
            res = {"arm": args.one or "reload", "error": f"{type(e).__name__}: {e}"[:1500]}
        print("G402RESULT " + json.dumps(res), flush = True)
        return
    results = []
    for arm in args.arms.split(","):
        cmd = [sys.executable, os.path.abspath(__file__), "--one", arm] + [a for a in sys.argv[1:]]
        proc = subprocess.run(
            cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        sys.stdout.write(proc.stdout[-20000:])
        line = next(
            (l for l in reversed(proc.stdout.splitlines()) if l.startswith("G402RESULT ")), None
        )
        res = (
            json.loads(line[11:])
            if line
            else {"arm": arm, "error": f"exit {proc.returncode}, no result"}
        )
        results.append(res)
        print("ARM", json.dumps({k: v for k, v in res.items() if k not in ("step_s",)}), flush = True)
        if args.exports and "error" not in res:
            cmd = [sys.executable, os.path.abspath(__file__), "--reload", arm] + [
                a for a in sys.argv[1:]
            ]
            proc = subprocess.run(
                cmd,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
                encoding = "utf-8",
                errors = "replace",
            )
            line = next(
                (l for l in reversed(proc.stdout.splitlines()) if l.startswith("G402RESULT ")), None
            )
            results.append(
                {
                    "arm": f"reload_{arm}",
                    **(json.loads(line[11:]) if line else {"error": proc.stdout[-3000:]}),
                }
            )
            print("ARM", json.dumps(results[-1]), flush = True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent = 1)
    bad = [r["arm"] for r in results if "error" in r or r.get("loss_decreased") is False]
    packed = next((r for r in results if r["arm"] == "packed"), None)
    if packed is not None and "error" not in packed and not packed.get("packed_modules"):
        bad.append("packed (no packed modules: loaded dense)")
    print("SUMMARY", json.dumps({"bad": bad}))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
