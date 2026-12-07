"""CPU15: where does CPU Muon's optimizer step go on Qwen3-0.6B shapes, and which CPU levers keep accuracy.
Loads unsloth/optimizers/muon.py at --ref, steps UnslothMuon on --layers layers of Qwen3-0.6B matrices (scaled to 28),
and times arms: main (fp32 Newton-Schulz on CPU), ns_dtype=bf16, batched=False, a thread sweep, and a Gram-space
Newton-Schulz rewrite (iterate on the small m x m Gram matrix). Each arm reports the update's relative error vs the
float64 reference of the same iteration, and vs main's fp32 update.
    python jobs/cpu_muon_ns_micro.py --ref <unsloth sha> --layers 2 --out cpu_muon_ns_micro.json   # --tiny accepted
"""

import argparse, importlib.util, json, os, platform, statistics, sys, tempfile, time, urllib.request

import torch


def load_muon(ref):
    url = f"https://raw.githubusercontent.com/unslothai/unsloth/{ref}/unsloth/optimizers/muon.py"
    path = os.path.join(tempfile.mkdtemp(prefix = "muon_"), "muon.py")
    for i in range(4):
        try:
            open(path, "wb").write(urllib.request.urlopen(url, timeout = 60).read())
            break
        except Exception:  # noqa: BLE001
            time.sleep(10 * (i + 1))
    spec = importlib.util.spec_from_file_location("muon_ref", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PER_LAYER = [
    (2048, 1024),
    (1024, 1024),
    (1024, 1024),
    (1024, 2048),
    (3072, 1024),
    (3072, 1024),
    (1024, 3072),
]


def cpu_flags():
    out = {"machine": platform.machine(), "processor": platform.processor()}
    try:
        txt = open("/proc/cpuinfo").read()
        for line in txt.splitlines():
            if line.startswith("model name"):
                out["model"] = line.split(":", 1)[1].strip()
                break
        flags = next(
            (l.split(":", 1)[1].split() for l in txt.splitlines() if l.startswith("flags")), []
        )
        out["flags"] = sorted(
            f for f in flags if f.startswith(("avx512", "amx", "avx2", "fma", "avx_vnni"))
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        out["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        for k in ("_is_amx_tile_supported", "_is_avx512_bf16_supported", "_is_arm_sve_supported"):
            fn = getattr(torch.cpu, k, None) or getattr(torch._C._cpu, k, None)
            out[k.strip("_")] = bool(fn()) if fn else None
    except Exception as e:  # noqa: BLE001
        out["cap_error"] = repr(e)[:200]
    return out


def gram_ns(G, coeffs, steps, eps):
    """Gram-space Newton-Schulz: X_k = Q_k X_0 with Q_k a polynomial in A_0 = X_0 X_0^T (all m x m and commuting),
    so A_{k+1} = P_k^2 A_k. Cost 4mn*m (Gram + final product) + ~8m^3 per step vs (4m^2 n + 2m^3) per step."""
    a, b, c = coeffs
    X = G.float()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / X.norm().clamp(min = eps)
    A = X @ X.T
    m = A.size(0)
    Q = None
    for k in range(steps):
        P = torch.addmm(A, A, A, beta = b, alpha = c)
        P.diagonal().add_(a)
        Q = P if Q is None else P @ Q
        if k + 1 < steps:
            A = P @ (P @ A)
    Y = Q @ X
    return Y.T if tall else Y


def ref_ns64(G, coeffs, steps, eps):
    a, b, c = coeffs
    X = G.double()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / X.norm().clamp(min = eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return (X.T if tall else X).float()


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp(min = 1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required = True)
    p.add_argument("--layers", type = int, default = 2)
    p.add_argument("--reps", type = int, default = 5)
    p.add_argument("--out", default = "cpu_muon_ns_micro.json")
    p.add_argument(
        "--tiny", action = "store_true", help = "ignored: staging passes it; real shapes always"
    )
    p.add_argument("--smoke", action = "store_true", help = "1/16 shapes, harness check only")
    a = p.parse_args()
    M = load_muon(a.ref)
    default_threads = torch.get_num_threads()
    rec = {
        "env": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "torch_threads": default_threads,
            **cpu_flags(),
        },
        "layers": a.layers,
        "scale_to_28": 28 / a.layers,
        "arms": {},
        "errors": {},
        "ns_only": {},
    }
    div = 16 if a.smoke else 1
    shapes = [(x // div, y // div) for x, y in PER_LAYER] * a.layers
    g = torch.Generator().manual_seed(0)
    # Gradient-like inputs: low-rank-ish plus noise, as real gradients are far from isotropic.
    grads = []
    for s in shapes:
        r = 16
        low = torch.randn(s[0], r, generator = g) @ torch.randn(r, s[1], generator = g)
        grads.append((low + 0.3 * torch.randn(*s, generator = g)) * 1e-3)

    def run_opt(
        threads = None,
        reps = a.reps,
        **kw,
    ):
        torch.set_num_threads(threads or default_threads)
        ps = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
        opt = M.UnslothMuon(
            [{"params": ps, "use_muon": True}],
            lr = 1e-2,
            weight_decay = 0.0,
            momentum = 0.0,
            nesterov = False,
            **kw,
        )
        ts = []
        for i in range(reps + 1):
            for pp, gg in zip(ps, grads):
                pp.grad = gg.clone()
                pp.data.zero_()
            t = time.perf_counter()
            opt.step()
            dt = time.perf_counter() - t
            if i:
                ts.append(dt)
        torch.set_num_threads(default_threads)
        return ts, [pp.detach().clone() for pp in ps]

    def summarize(ts):
        med = statistics.median(ts)
        return {
            "median_s": round(med, 4),
            "per_28_layers_s": round(med * 28 / a.layers, 2),
            "spread_pct": round(100 * (max(ts) - min(ts)) / med, 1),
            "all": [round(t, 4) for t in ts],
        }

    t0, ref_upd = run_opt()
    rec["arms"]["main_fp32"] = summarize(t0)
    t1, _ = run_opt()
    rec["arms"]["main_fp32_AA"] = summarize(t1)
    # float64 reference of the same 5-step iteration (momentum 0, nesterov off: update = NS(grad))
    coeffs, steps, eps = M.DEFAULT_NS_COEFFICIENTS, M.DEFAULT_NS_STEPS, M.DEFAULT_EPS
    ref64 = [ref_ns64(gg, coeffs, steps, eps) for gg in grads]
    alpha = [-M._adjust_lr(1e-2, "match_rms_adamw", s) for s in shapes]

    def upd_err(params):
        return round(max(rel(pp / al, r) for pp, al, r in zip(params, alpha, ref64)), 6)

    rec["errors"]["main_fp32_vs_f64"] = upd_err(ref_upd)
    for name, kw in [("bf16_ns", {"ns_dtype": torch.bfloat16}), ("per_matrix", {"batched": False})]:
        try:
            ts, ups = run_opt(**kw)
            rec["arms"][name] = summarize(ts)
            rec["errors"][name + "_vs_f64"] = upd_err(ups)
            rec["errors"][name + "_vs_main"] = round(
                max(rel(u, r) for u, r in zip(ups, ref_upd)), 6
            )
        except Exception as e:  # noqa: BLE001
            rec["arms"][name] = {"error": repr(e)[:300]}
    for th in sorted(
        {
            1,
            2,
            4,
            max(1, default_threads // 2),
            default_threads,
            min(os.cpu_count() or 1, 2 * default_threads),
        }
    ):
        try:
            ts, _ = run_opt(threads = th, reps = 3)
            rec["arms"][f"threads_{th}"] = summarize(ts)
        except Exception as e:  # noqa: BLE001
            rec["arms"][f"threads_{th}"] = {"error": repr(e)[:300]}
    # Newton-Schulz alone per shape: fp32 main kernel vs Gram-space rewrite vs bf16, on two gradient spectra
    per_shape = {}
    for kind in ("lowrank", "randn"):
        for s0 in sorted(set(PER_LAYER)):
            s = (s0[0] // div, s0[1] // div)
            if kind == "lowrank":
                G = (
                    torch.randn(s[0], 16, generator = g) @ torch.randn(16, s[1], generator = g)
                    + 0.3 * torch.randn(*s, generator = g)
                ) * 1e-3
            else:
                G = torch.randn(*s, generator = g) * 1e-3
            r64 = ref_ns64(G, coeffs, steps, eps)
            row = {}
            for nm, fn in [
                ("fp32", lambda: M._zeropower_2d(G, coeffs, steps, eps, torch.float32)),
                ("bf16", lambda: M._zeropower_2d(G, coeffs, steps, eps, torch.bfloat16)),
                ("gram_fp32", lambda: gram_ns(G, coeffs, steps, eps)),
            ]:
                fn()
                ts = []
                for _ in range(a.reps):
                    t = time.perf_counter()
                    out = fn()
                    ts.append(time.perf_counter() - t)
                row[nm] = {
                    "median_s": round(statistics.median(ts), 4),
                    "spread_pct": round(100 * (max(ts) - min(ts)) / statistics.median(ts), 1),
                    "err_vs_f64": round(rel(out.float(), r64), 7),
                }
            if kind == "lowrank":
                per_shape[s0] = row
            rec["ns_only"][f"{kind}_{s[0]}x{s[1]}"] = row
    # 28-layer NS estimate (one call per matrix): main fp32, Gram everywhere, Gram only where n/m >= 1.5, bf16
    est = {"fp32": 0.0, "gram_all": 0.0, "gram_hybrid": 0.0, "bf16": 0.0}
    for s0 in PER_LAYER:
        row = per_shape[s0]
        est["fp32"] += row["fp32"]["median_s"]
        est["bf16"] += row["bf16"]["median_s"]
        est["gram_all"] += row["gram_fp32"]["median_s"]
        r = max(s0) / min(s0)
        est["gram_hybrid"] += row["gram_fp32"]["median_s"] if r >= 1.5 else row["fp32"]["median_s"]
    rec["ns_28_layers_s"] = {k: round(v * 28, 2) for k, v in est.items()}
    for dt in (torch.float32, torch.bfloat16):
        X = torch.randn(1024 // div, 3072 // div).to(dt)
        X @ X.T
        t = time.perf_counter()
        [X @ X.T for _ in range(3)]
        rec[f"gemm_{str(dt)[6:]}_gflops"] = round(
            3 * 2 * X.size(0) ** 2 * X.size(1) / (time.perf_counter() - t) / 1e9, 1
        )
    print(json.dumps(rec, indent = 1))
    json.dump(rec, open(a.out, "w"), indent = 1)


if __name__ == "__main__":
    main()
