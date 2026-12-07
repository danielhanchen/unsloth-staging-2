"""G209: cost of zoo's RNG-free stochastic rounding for CPU bf16 AdamW against torch's fused bf16 AdamW (round to
nearest), on Qwen3-0.6B-shaped bf16 weights (28 layers + tied embedding, 596M).

One torch AdamW(fused=True) with zoo's enable_cpu_bf16_stochastic_rounding installed; the arms toggle
UNSLOTH_BF16_STOCHASTIC_ROUNDING (0 = torch's own fused step, untouched), interleaved per repeat:
  rtn / rtn2     torch fused bf16 AdamW, round to nearest (the A/A pair)
  sr             zoo SR at the shipped chunk size
  sr_c<k>        zoo SR with 2**k-element chunks (sweep)
Median and spread of per-step ms. --quick: 8 layers.

    python jobs/cpu_sr_hash_micro.py --out sr_hash.json
"""

import argparse, json, os, platform, statistics, sys, time
import torch

H, I, Q, KV, V = 1024, 3072, 2048, 1024, 151936


def shapes(layers):
    return (
        [(V, H)]
        + [(Q, H), (KV, H), (KV, H), (H, Q), (I, H), (I, H), (H, I), (H,), (H,), (128,), (128,)]
        * layers
        + [(H,)]
    )


def cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type = int, default = 28)
    ap.add_argument("--reps", type = int, default = 7)
    ap.add_argument("--chunks", default = "")
    ap.add_argument("--slices", default = "15,16,17,18", help = "R23: native step slice sweep (log2)")
    ap.add_argument("--out", default = "cpu_sr_hash_micro.json")
    ap.add_argument("--quick", action = "store_true")
    ap.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = ap.parse_args()
    from unsloth_zoo.cpu import stochastic_rounding as sr

    layers = 8 if a.quick else a.layers
    rep = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "cpu_model": cpu_model(),
        "zoo_file": sr.__file__,
        "shipped_chunk": sr._CHUNK,
        "layers": layers,
    }
    try:
        rep["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:  # noqa: BLE001
        pass
    gen = torch.Generator().manual_seed(0)
    ps = [
        torch.nn.Parameter((torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16))
        for s in shapes(layers)
    ]
    for p in ps:
        p.grad = (torch.randn(p.shape, generator = gen) * 1e-3).to(torch.bfloat16)
    rep["params"] = sum(p.numel() for p in ps)
    opt = torch.optim.AdamW(ps, lr = 2e-5, weight_decay = 0.01, fused = True)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0)
    shipped = sr._CHUNK
    chunks = [int(c) for c in a.chunks.split(",") if c]

    def set_chunk(k):
        want = (1 << k) if k else shipped
        if (
            sr._CHUNK != want
        ):  # only on a change: the eager arm must not rebuild its table every step
            sr._CHUNK = want
            sr._noise_table.cache_clear()
            opt.__dict__.pop("_unsloth_cpu_sr_scratch", None)

    try:
        from unsloth_zoo.cpu import stochastic_rounding_native as nat

        t0 = time.perf_counter()
        rep["native_available"] = nat.native_sr_available()
        rep["native_build_s"] = round(time.perf_counter() - t0, 2)
    except ImportError:
        rep["native_available"] = None
    slices = [int(c) for c in a.slices.split(",") if c] if rep["native_available"] else []

    def one(arm):
        # R23 arms: sr = eager (#2993), nat = native single pass at the default slice, nat_s<k> = native slice 2**k
        os.environ.pop("UNSLOTH_CPU_SR_SLICE_LOG2", None)
        if arm.startswith("rtn"):
            os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0"
        else:
            os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "1"
            os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1" if arm.startswith("nat") else "0"
            if arm.startswith("nat_s"):
                os.environ["UNSLOTH_CPU_SR_SLICE_LOG2"] = arm[5:]
            set_chunk(int(arm[4:]) if arm.startswith("sr_c") else 0)
        before = opt.__dict__.get("_unsloth_cpu_sr_steps", 0)
        nbefore = opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0)
        t = time.perf_counter()
        opt.step()
        ms = (time.perf_counter() - t) * 1e3
        engaged = opt.__dict__.get("_unsloth_cpu_sr_steps", 0) - before
        if arm.startswith("nat"):
            engaged = opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0) - nbefore
        return ms, engaged

    arms = (
        ["rtn", "sr", "rtn2"]
        + (["nat", "sr2"] if slices else [])
        + [f"nat_s{k}" for k in slices]
        + [f"sr_c{k}" for k in chunks]
    )
    times = {arm: [] for arm in arms}
    engaged = {arm: 0 for arm in arms}
    for arm in arms:  # warm-up (state allocation, table)
        one(arm)
    for r in range(a.reps):
        order = arms if r % 2 == 0 else arms[::-1]
        for arm in order:
            ms, e = one(arm)
            times[arm].append(ms)
            engaged[arm] += e
    out = {}
    for arm in arms:
        xs = times[arm]
        out[arm] = {
            "median_ms": round(statistics.median(xs), 1),
            "min_ms": round(min(xs), 1),
            "max_ms": round(max(xs), 1),
            "engaged_steps": engaged[arm],
            "n": len(xs),
        }
    base = out["rtn"]["median_ms"]
    rep["aa_pct"] = round(100 * (out["rtn2"]["median_ms"] / base - 1), 2)
    if "sr2" in out:
        rep["sr_aa_pct"] = round(100 * (out["sr2"]["median_ms"] / out["sr"]["median_ms"] - 1), 2)
        for arm in arms:
            if arm.startswith("nat"):
                out[arm]["vs_eager_pct"] = round(
                    100 * (out[arm]["median_ms"] / out["sr"]["median_ms"] - 1), 1
                )
    for arm in arms:
        out[arm]["vs_rtn_pct"] = round(100 * (out[arm]["median_ms"] / base - 1), 1)
        out[arm]["ns_per_elem_extra"] = round(
            (out[arm]["median_ms"] - base) * 1e6 / rep["params"], 4
        )
    rep["arms"] = out
    print(json.dumps(rep, indent = 1), flush = True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
