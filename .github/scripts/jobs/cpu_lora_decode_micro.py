"""G252 micro: CPU train-mode rollout decode with unmerged LoRA adapters (what GRPO decodes through today) against the
same model with the adapters disabled (lower bound: no LoRA dispatch) and merged into the base weights (peft
merge_adapter; timing only, merge / unmerge outside the timed region). Qwen3-0.6B, r 16, 7 targets, greedy,
2 rows x 64 prompt tokens, N new tokens. Interleaved repeats; median s per generate and per token.

    python jobs/cpu_lora_decode_micro.py --out cpu_lora_decode_micro.json   # --tiny accepted (CI)
"""

import argparse, json, os, platform, statistics, sys, time

os.environ.setdefault("UNSLOTH_FORCE_GPU_PATH", "1") if sys.platform == "darwin" else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default = "cpu_lora_decode_micro.json")
    p.add_argument("--tiny", action = "store_true")
    p.add_argument("--new", default = "64,256")
    p.add_argument("--reps", type = int, default = 3)
    a = p.parse_args()
    # CI job env forces the GPU init path (cpu_matrix.py clears the same keys); a CPU user never sets these.
    for k in (
        "UNSLOTH_ZOO_DISABLE_GPU_INIT",
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_IS_PRESENT",
        "UNSLOTH_COMPILE_DISABLE",
    ):
        os.environ.pop(k, None)
    import torch
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        "unsloth/Qwen3-0.6B", max_seq_length = 1024, load_in_4bit = False
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        lora_alpha = 16,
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
    for n, prm in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(prm, std = 0.02)
    model.train()
    words = "the quick brown fox jumps over the lazy dog while a small cat sleeps in the warm sun".split()
    prompt = " ".join(words[j % len(words)] for j in range(64))
    enc = tok([prompt, prompt], return_tensors = "pt")
    base_dtype = str(
        next(prm for n, prm in model.named_parameters() if "q_proj.base_layer" in n).dtype
    )
    # G252 prototype "lean": no-grad LoRA forward without PEFT's per-call module dispatch (same ops, same order).
    import torch.nn.functional as F
    from peft.tuners.lora.layer import Linear as LoraLinear

    peft_forward = LoraLinear.forward
    from torch.nn.modules import module as _mm

    LEAN = [False, 0]

    def lean_forward(self, x, *args, **kwargs):
        if (
            not LEAN[0]
            or torch.is_grad_enabled()
            or args
            or kwargs
            or self.disable_adapters
            or self.merged
        ):
            return peft_forward(self, x, *args, **kwargs)
        active = self.active_adapters
        if len(active) != 1 or active[0] in self.lora_variant or active[0] not in self.lora_A:
            return peft_forward(self, x, *args, **kwargs)
        name = active[0]
        lora_A, lora_B, dropout = self.lora_A[name], self.lora_B[name], self.lora_dropout[name]
        if (
            type(dropout) is not torch.nn.Identity
            or lora_A._forward_hooks
            or lora_A._forward_pre_hooks
            or lora_B._forward_hooks
            or lora_B._forward_pre_hooks
            or _mm._global_forward_hooks
            or _mm._global_forward_pre_hooks
        ):
            return peft_forward(self, x, *args, **kwargs)
        result = self.base_layer(x)
        dtype = result.dtype
        x = self._cast_input_dtype(x, lora_A.weight.dtype)
        result = (
            result
            + F.linear(F.linear(x, lora_A.weight, lora_A.bias), lora_B.weight, lora_B.bias)
            * self.scaling[name]
        )
        LEAN[1] += 1
        return result.to(dtype)

    LoraLinear.forward = lean_forward
    rows = []
    for new in [int(x) for x in a.new.split(",")]:

        def gen():
            t = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens = new,
                    min_new_tokens = new,
                    do_sample = False,
                    output_scores = True,
                    return_dict_in_generate = True,
                )
            gen.last = out
            return time.perf_counter() - t

        res = {}
        gen()  # warm-up
        for rep in range(a.reps):
            for arm in (
                "lora",
                "lora_again",
                "lean",
                "noadapter",
                "merged",
            ):  # merged last: bf16 merge + unmerge perturbs W
                LEAN[0] = arm == "lean"
                if arm == "noadapter":
                    with model.disable_adapter():
                        dt = gen()
                elif arm == "merged":
                    model.merge_adapter()
                    dt = gen()
                    model.unmerge_adapter()
                else:
                    dt = gen()
                LEAN[0] = False
                res.setdefault(arm, []).append(round(dt, 4))
                print(new, rep, arm, round(dt, 3), flush = True)
                if rep == 0 and arm in ("lora", "lora_again", "lean"):
                    ref_out = gen.last if arm == "lora" else ref_out
                    if arm == "lora_again":
                        det = all(
                            torch.equal(a, b) for a, b in zip(ref_out.scores, gen.last.scores)
                        )
                    if (
                        arm == "lean"
                    ):  # bitwise check of every step's logits and the tokens against PEFT's forward
                        same_tok = torch.equal(ref_out.sequences, gen.last.sequences)
                        same_logits = all(
                            torch.equal(a, b) for a, b in zip(ref_out.scores, gen.last.scores)
                        )
                        lean_check = {
                            "same_tokens": same_tok,
                            "same_logits": same_logits,
                            "lean_calls": LEAN[1],
                            "lora_run_to_run_same_logits": det,
                        }
                        print("lean check", lean_check, flush = True)
        med = {k: statistics.median(v) for k, v in res.items()}
        rows.append(
            {
                "lean_check": lean_check,
                "new_tokens": new,
                "s": res,
                "median_s": med,
                "ms_per_token": {k: round(1e3 * v / new, 2) for k, v in med.items()},
                "vs_lora_pct": {k: round(100 * (v / med["lora"] - 1), 1) for k, v in med.items()},
            }
        )
        print(rows[-1], flush = True)
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "base_dtype": base_dtype,
    }
    json.dump({"env": env, "rows": rows}, open(a.out, "w"), indent = 1)


if __name__ == "__main__":
    sys.exit(main())
