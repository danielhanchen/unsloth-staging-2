"""R24 (PENDING_r20 item 7): the eager CPU bf16 SR AdamW step (the no-compiler path Windows keeps) against torch's
fused round-to-nearest step and a torch-only variant with one pass fewer per chunk, on Qwen3-0.6B-shaped bf16
weights (596M).

The eager step ends each chunk with `bits &= -65536` then `weight.copy_(f)` (two passes). The variant writes the
truncated bfloat16 directly: the high 16 bits of each float32 are its truncation, so
`weight.view(int16).copy_(f.view(int16)[1::2])` (little-endian) is one strided pass, bit-identical.

Arms, interleaved per repeat: rtn / rtn2 (A/A), sr / sr2 (eager, A/A), srv / srv2 (variant). Each SR arm steps its own
optimizer copy from the same start; after the timed steps the eager and variant weights and moments are compared bit
for bit.

    python jobs/cpu_sr_eager_variant_micro.py --out v.json
"""

import argparse, copy, json, os, platform, statistics, sys, time
import torch

H, I, Q, KV, V = 1024, 3072, 2048, 1024, 151936


def shapes(layers):
    return (
        [(V, H)]
        + [(Q, H), (KV, H), (KV, H), (H, Q), (I, H), (I, H), (H, I), (H,), (H,), (128,), (128,)]
        * layers
        + [(H,)]
    )


def make_variant(sr):
    @torch.no_grad()
    def _step_bf16_weight_v(optimizer, p, index, group, seed):
        state = sr._init_state(optimizer, p, group)
        amsgrad = bool(group.get("amsgrad", False))
        step = state["step"]
        step += 1
        lr = float(group["lr"])
        beta1, beta2 = (float(b) for b in group["betas"])
        eps, weight_decay = float(group["eps"]), float(group["weight_decay"])
        maximize = bool(group.get("maximize", False))
        weight, grad = p.detach().view(-1), p.grad.view(-1)
        exp_avg, exp_avg_sq = state["exp_avg"].view(-1), state["exp_avg_sq"].view(-1)
        max_sq = state["max_exp_avg_sq"].view(-1) if amsgrad else None
        update, total = sr._scratch(optimizer)
        bits = total.view(torch.int32)
        halves = total.view(torch.int16)
        wbits = weight.view(torch.int16)
        table = sr._noise_table()
        decay = 1.0 - lr * weight_decay
        t = int(step.item())
        n = weight.numel()
        chunk_size = sr._CHUNK
        for chunk, start in enumerate(range(0, n, chunk_size)):
            end = min(n, start + chunk_size)
            size = end - start
            u, f = update[:size], total[:size]
            u.zero_()
            torch._fused_adamw_(
                [u],
                [grad[start:end]],
                [exp_avg[start:end]],
                [exp_avg_sq[start:end]],
                [max_sq[start:end]] if amsgrad else [],
                [step],
                lr = lr,
                beta1 = beta1,
                beta2 = beta2,
                weight_decay = 0.0,
                eps = eps,
                amsgrad = amsgrad,
                maximize = maximize,
                grad_scale = getattr(optimizer, "grad_scale", None),
            )
            f.copy_(u)
            f.add_(weight[start:end], alpha = decay)
            offset = sr._chunk_offset(seed, t, index, chunk)
            bits[:size].add_(table[offset : offset + size])
            wbits[start:end].copy_(halves[1 : 2 * size : 2])  # high half = truncation to bfloat16

    return _step_bf16_weight_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type = int, default = 28)
    ap.add_argument("--reps", type = int, default = 7)
    ap.add_argument("--out", default = "cpu_sr_eager_variant_micro.json")
    ap.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = ap.parse_args()
    assert sys.byteorder == "little"
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "0"  # the no-compiler path on every OS
    from unsloth_zoo.cpu import stochastic_rounding as sr

    eager, variant = sr._step_bf16_weight, make_variant(sr)
    rep = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "chunk": sr._CHUNK,
        "layers": a.layers,
    }
    gen = torch.Generator().manual_seed(0)
    base = [(torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16) for s in shapes(a.layers)]
    grads = [(torch.randn(s, generator = gen) * 1e-3).to(torch.bfloat16) for s in shapes(a.layers)]
    rep["params"] = sum(w.numel() for w in base)

    def build():
        ps = [torch.nn.Parameter(w.clone()) for w in base]
        for p, g in zip(ps, grads):
            p.grad = g
        opt = torch.optim.AdamW(ps, lr = 2e-5, weight_decay = 0.01, fused = True)
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0)
        return ps, opt

    opts = {"rtn": build(), "sr": build(), "srv": build()}
    arms = ["rtn", "sr", "srv", "rtn2", "sr2", "srv2"]

    def one(arm):
        kind = arm.rstrip("2")
        ps, opt = opts[kind]
        os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0" if kind == "rtn" else "1"
        sr._step_bf16_weight = variant if kind == "srv" else eager
        t = time.perf_counter()
        opt.step()
        return (time.perf_counter() - t) * 1e3

    times = {arm: [] for arm in arms}
    for arm in arms:
        one(arm)  # warm-up: state, table, scratch
    for r in range(a.reps):
        for arm in arms if r % 2 == 0 else arms[::-1]:
            times[arm].append(one(arm))
    sr._step_bf16_weight = eager
    (pe, oe), (pv, ov) = opts["sr"], opts["srv"]
    rep["variant_bitwise_equal"] = all(torch.equal(x, y) for x, y in zip(pe, pv)) and all(
        torch.equal(oe.state[x][k], ov.state[y][k])
        for x, y in zip(pe, pv)
        for k in ("exp_avg", "exp_avg_sq")
    )
    rep["steps_each"] = {
        k: o.__dict__.get("_unsloth_cpu_sr_steps", 0) for k, (_, o) in opts.items()
    }
    out = {
        arm: {
            "median_ms": round(statistics.median(x), 1),
            "min_ms": round(min(x), 1),
            "max_ms": round(max(x), 1),
        }
        for arm, x in times.items()
    }
    b = out["rtn"]["median_ms"]
    for arm in arms:
        out[arm]["vs_rtn_pct"] = round(100 * (out[arm]["median_ms"] / b - 1), 1)
    rep["arms"] = out
    rep["aa_rtn_pct"] = round(100 * (out["rtn2"]["median_ms"] / b - 1), 2)
    rep["aa_sr_pct"] = round(100 * (out["sr2"]["median_ms"] / out["sr"]["median_ms"] - 1), 2)
    rep["variant_vs_eager_pct"] = round(
        100
        * (
            statistics.median(times["srv"] + times["srv2"])
            / statistics.median(times["sr"] + times["sr2"])
            - 1
        ),
        1,
    )
    print(json.dumps(rep, indent = 1), flush = True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
