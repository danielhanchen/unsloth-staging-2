"""X80 (Survey 17 R3-10): the native CPU bf16 SR AdamW step on Windows (MSVC build at first use).

Base = installed zoo main (Windows returns before building: eager). Head = jobs/x80_sr_native_head.py, the PR's
stochastic_rounding_native.py, put in place of the installed module. Records: base availability, head build time
and availability, bitwise equality of weights and moments (eager vs head native, 3 steps, odd sizes, wd, amsgrad),
and the optimizer step time on Qwen3-0.6B shapes (596M bf16 params), eager vs native, interleaved, A/A both arms.

    python jobs/x80_win_sr_native.py --out x80.json
"""

import argparse, importlib.util, json, os, platform, statistics, sys, time
import torch

os.environ.setdefault(
    "UNSLOTH_IS_PRESENT", "1"
)  # the staging job step unsets it; only the zoo is imported

H, I, Q, KV, V = 1024, 3072, 2048, 1024, 151936


def shapes(layers, vocab = V):
    return (
        [(vocab, H)]
        + [(Q, H), (KV, H), (KV, H), (H, Q), (I, H), (I, H), (H, I), (H,), (H,), (128,), (128,)]
        * layers
        + [(H,)]
    )


def build(sr, base, grads, **kw):
    ps = [torch.nn.Parameter(x.clone()) for x in base]
    for p, g in zip(ps, grads):
        p.grad = g
    opt = torch.optim.AdamW(ps, fused = True, **kw)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 1234)
    return ps, opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type = int, default = 28)
    ap.add_argument("--reps", type = int, default = 7)
    ap.add_argument("--out", default = "x80.json")
    ap.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = ap.parse_args()
    from unsloth_zoo.cpu import stochastic_rounding as sr
    import unsloth_zoo.cpu.stochastic_rounding_native as base_mod

    rep = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "chunk": sr._CHUNK,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1"
    t = time.perf_counter()
    rep["base_native_available"] = bool(base_mod.native_sr_available())
    rep["base_probe_s"] = round(time.perf_counter() - t, 3)
    spec = importlib.util.spec_from_file_location(
        "unsloth_zoo.cpu.stochastic_rounding_native",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "x80_sr_native_head.py"),
    )
    head = importlib.util.module_from_spec(spec)
    sys.modules["unsloth_zoo.cpu.stochastic_rounding_native"] = head
    spec.loader.exec_module(head)
    if os.name == "nt":
        t = time.perf_counter()
        env = head._msvc_env()
        rep["msvc_env_s"] = round(time.perf_counter() - t, 2)
        rep["msvc_found"] = env is not None
        rep["msvc_cmd0"] = " ".join(head._windows_commands()[0][:12])
    t = time.perf_counter()
    rep["head_native_available"] = bool(head.native_sr_available())
    rep["head_build_or_load_s"] = round(time.perf_counter() - t, 2)
    head._load.cache_clear()
    t = time.perf_counter()
    head.native_sr_available()
    rep["head_cached_load_s"] = round(time.perf_counter() - t, 3)
    print(json.dumps(rep, indent = 1), flush = True)
    if not rep["head_native_available"]:
        json.dump(rep, open(a.out, "w"), indent = 1)
        return 1

    # Bitwise: eager vs native from the same start, 3 steps, odd sizes (tails mid chunk), across chunk boundaries.
    gen = torch.Generator().manual_seed(1)
    shp = shapes(2, vocab = 3000) + [(1000003,), (7,), (sr._CHUNK + 37,)]
    base = [(torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16) for s in shp]
    bit = {}
    for name, kw in {
        "wd": dict(lr = 1e-3, weight_decay = 0.01),
        "amsgrad": dict(lr = 3e-4, weight_decay = 0.1, amsgrad = True),
        "maximize": dict(lr = 1e-4, weight_decay = 0.05, maximize = True),
    }.items():
        got = {}
        for arm in ("0", "1"):
            os.environ["UNSLOTH_CPU_SR_NATIVE"] = arm
            ps, opt = build(sr, base, [None] * len(base), **kw)
            for step in range(3):
                g2 = torch.Generator().manual_seed(100 + step)
                for p in ps:
                    p.grad = (torch.randn(p.shape, generator = g2) * 1e-3).to(torch.bfloat16)
                opt.step()
            got[arm] = (
                [p.detach().clone() for p in ps]
                + [
                    v.clone()
                    for p in ps
                    for k, v in sorted(opt.state[p].items())
                    if torch.is_tensor(v)
                ],
                opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0),
                sum(int((p.detach() != b).sum()) for p, b in zip(ps, base)),
            )
        bit[name] = {
            "equal": len(got["0"][0]) == len(got["1"][0])
            and all(
                torch.equal(
                    x.view(torch.int16) if x.dtype == torch.bfloat16 else x,
                    y.view(torch.int16) if y.dtype == torch.bfloat16 else y,
                )
                for x, y in zip(got["0"][0], got["1"][0])
            ),
            "native_calls_eager_arm": got["0"][1],
            "native_calls_native_arm": got["1"][1],
            "moved_elements": got["1"][2],
        }
    rep["bitwise"] = bit
    print(json.dumps(bit), flush = True)

    gen = torch.Generator().manual_seed(0)
    base = [(torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16) for s in shapes(a.layers)]
    grads = [(torch.randn(s, generator = gen) * 1e-3).to(torch.bfloat16) for s in shapes(a.layers)]
    rep["params"] = sum(x.numel() for x in base)
    ps, opt = build(sr, base, grads, lr = 2e-5, weight_decay = 0.01)
    del base
    arms = ["eager", "native", "eager2", "native2"]

    def one(arm):
        os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1" if arm.startswith("native") else "0"
        n0 = opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0)
        t = time.perf_counter()
        opt.step()
        dt = (time.perf_counter() - t) * 1e3
        assert (opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0) > n0) == arm.startswith(
            "native"
        )
        return dt

    for arm in arms:
        one(arm)
    times = {arm: [] for arm in arms}
    for r in range(a.reps):
        for arm in arms if r % 2 == 0 else arms[::-1]:
            times[arm].append(one(arm))
    out = {
        arm: {
            "median_ms": round(statistics.median(x), 1),
            "min_ms": round(min(x), 1),
            "max_ms": round(max(x), 1),
            "all_ms": [round(v, 1) for v in x],
        }
        for arm, x in times.items()
    }
    e = statistics.median(times["eager"] + times["eager2"])
    n = statistics.median(times["native"] + times["native2"])
    rep["arms"] = out
    rep["aa_eager_pct"] = round(
        100 * (out["eager2"]["median_ms"] / out["eager"]["median_ms"] - 1), 2
    )
    rep["aa_native_pct"] = round(
        100 * (out["native2"]["median_ms"] / out["native"]["median_ms"] - 1), 2
    )
    rep["native_vs_eager_pct"] = round(100 * (n / e - 1), 2)
    rep["native_calls_total"] = opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0)
    print(json.dumps(rep, indent = 1), flush = True)
    json.dump(rep, open(a.out, "w"), indent = 1)
    ok = all(
        v["equal"] and v["native_calls_eager_arm"] == 0 and v["native_calls_native_arm"] > 0
        for v in bit.values()
    )
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
