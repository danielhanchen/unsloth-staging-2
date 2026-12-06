"""G693: CPU profile of optim = "adamw_4bit_unsloth" (unsloth/optimizers/adamw_4bit.py torch path) against torch AdamW
on Qwen3-0.6B layer shapes, plus a fused C++ prototype of the same step (bit-exact check + timing).
    python jobs/cpu_adamw4bit_prof.py --ref <unsloth sha> --layers 2 --out cpu_adamw4bit_prof.json   # --tiny accepted
"""

import argparse, collections, importlib.util, json, os, platform, sys, tempfile, time, urllib.request

import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)


def load_module(ref, exact_sqrt = False):
    url = f"https://raw.githubusercontent.com/unslothai/unsloth/{ref}/unsloth/optimizers/adamw_4bit.py"
    path = os.path.join(tempfile.mkdtemp(prefix = "a4_"), "adamw_4bit.py")
    for i in range(4):
        try:
            open(path, "wb").write(urllib.request.urlopen(url, timeout = 60).read())
            break
        except Exception:  # noqa: BLE001
            time.sleep(10 * (i + 1))
    if exact_sqrt:  # torch's vectorized float sqrt is not correctly rounded on every ISA (AVX-512: ~0.6% off by 1 ulp)
        src = open(path).read()
        old = "(b2 * (sq * sq) + (1.0 - b2) * (gg * gg)).sqrt()"
        assert old in src
        open(path, "w").write(
            src.replace(old, "(b2 * (sq * sq) + (1.0 - b2) * (gg * gg)).double().sqrt().float()")
        )
    spec = importlib.util.spec_from_file_location(f"a4_{ref[:8]}_{int(exact_sqrt)}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def shapes(layers):
    per = [
        (2048, 1024),
        (1024, 1024),
        (1024, 1024),
        (1024, 2048),
        (3072, 1024),
        (3072, 1024),
        (1024, 3072),
        (1024,),
        (1024,),
        (128,),
        (128,),
    ]
    return per * layers


def make(
    shs,
    dtype,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    ps = [torch.nn.Parameter((torch.randn(*s, generator = g) * 0.02).to(dtype)) for s in shs]
    return ps


def grads(ps, step):
    g = torch.Generator().manual_seed(1000 + step)
    for p in ps:
        p.grad = (torch.randn(p.shape, generator = g) * 1e-3).to(p.dtype)


def time_opt(
    opt,
    ps,
    steps = 3,
    warm = 2,
):
    for i in range(warm):
        grads(ps, i)
        opt.step()
    ts = []
    for i in range(steps):
        grads(ps, warm + i)
        t = time.perf_counter()
        opt.step()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


class _ZooNative:
    """G693 round 2: unsloth_zoo's native_adamw4bit_step at a zoo ref, wrapped like the load_inline prototype."""

    def __init__(self, ref):
        url = f"https://raw.githubusercontent.com/unslothai/unsloth-zoo/{ref}/unsloth_zoo/cpu/stochastic_rounding_native.py"
        path = os.path.join(tempfile.mkdtemp(prefix = "srn_"), "srn.py")
        open(path, "wb").write(urllib.request.urlopen(url, timeout = 60).read())
        spec = importlib.util.spec_from_file_location("srn_g693", path)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        if not self.m.native_sr_available():
            raise RuntimeError("zoo native library unavailable here")
        self.A = None

    def step4(self, p, g, mc, ms, vc, vs, vcol, cols, table, b1, b2, eps, wdf, ss, inv, seed):
        st = {"m_codes": mc, "m_scale": ms, "v_codes": vc, "v_scale": vs}
        if cols:
            st["v_col"] = vcol
        assert self.m.native_adamw4bit_step(p, g, st, table, b1, b2, eps, wdf, ss, inv, seed, cols)


def build_native():
    if os.environ.get("A4_ZOO_REF"):
        t = time.perf_counter()
        return _ZooNative(os.environ["A4_ZOO_REF"]), time.perf_counter() - t
    from torch.utils.cpp_extension import load_inline
    from _a4_native_src import SOURCE, CPP_DECL

    flags = ["-O3", "-ffp-contract=off", "-fno-fast-math"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    t = time.perf_counter()
    ext = load_inline(
        "a4native_g693",
        cpp_sources = [SOURCE],
        functions = ["step4"],
        extra_cflags = flags,
        verbose = False,
    )
    return ext, time.perf_counter() - t


def patch_native(A, ext):
    orig = A._step_4bit_torch
    empty = torch.empty(0)
    calls = [0]

    def step(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed):
        if (
            p.is_contiguous()
            and p.dtype in (torch.float32, torch.bfloat16)
            and g.dtype == p.dtype
            and p.device.type == "cpu"
        ):
            cols = A._cols(p) if "v_col" in st else 0
            ext.step4(
                p.data if hasattr(p, "data") else p,
                g.contiguous(),
                st["m_codes"],
                st["m_scale"],
                st["v_codes"],
                st["v_scale"],
                st["v_col"] if cols else empty,
                cols,
                table.contiguous(),
                b1,
                b2,
                eps,
                wd_factor,
                step_size,
                inv_sqrt_bc2,
                int(seed),
            )
            calls[0] += 1
            return
        return orig(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed)

    return orig, step, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default = "main")
    ap.add_argument("--layers", type = int, default = 2)
    ap.add_argument("--out", default = "cpu_adamw4bit_prof.json")
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--exact-only", action = "store_true")
    ap.add_argument(
        "--zoo-ref",
        default = "",
        help = "time unsloth_zoo's native step at this ref instead of the prototype",
    )
    a = ap.parse_args()
    if a.zoo_ref:
        os.environ["A4_ZOO_REF"] = a.zoo_ref
    A = load_module(a.ref)
    rep = {
        "env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "threads_default": torch.get_num_threads(),
            "ref": a.ref,
        }
    }
    shs = shapes(a.layers)
    n_el = sum(torch.Size(s).numel() for s in shs)
    rep["elements"] = n_el
    # native prototype build + exactness
    try:
        ext, bt = build_native()
        rep["native_build_s"] = round(bt, 1)
    except Exception as e:  # noqa: BLE001
        ext = None
        rep["native_error"] = repr(e)[-1500:]
    if ext is not None:
        AX = load_module(a.ref, exact_sqrt = True)
        orig, nstep, calls = patch_native(A, ext)
        refs = {"eager": orig, "eager_exact_sqrt": AX._step_4bit_torch}
        exact = {}
        for dt in (torch.float32, torch.bfloat16):
            for shp, colsmode in (
                ((1024, 2048), True),
                ((1024, 2048), False),
                ((130, 256), True),
                ((3, 4096), True),
                ((8192,), True),
                ((256, 384), True),
            ):
                res = []
                for impl in (orig, refs["eager_exact_sqrt"], nstep):
                    A._step_4bit_torch = impl
                    torch.manual_seed(1)
                    p = torch.nn.Parameter(torch.randn(*shp).to(dt))
                    o = A.AdamW4bit([p], lr = 1e-3, weight_decay = 0.01)
                    o._columns = colsmode
                    for i in range(4):
                        torch.manual_seed(50 + i)
                        p.grad = (torch.randn(*shp) * 10.0 ** (i - 3)).to(dt)
                        if i == 2 and p.dim() == 2:
                            p.grad[:, :1] = 0
                        o.step()
                    res.append((p.detach().clone(), {k: v.clone() for k, v in o.state[p].items()}))
                eqx = torch.equal(res[1][0], res[2][0]) and all(
                    torch.equal(res[1][1][k], res[2][1][k]) for k in res[1][1]
                )
                eq0 = torch.equal(res[0][0], res[2][0]) and all(
                    torch.equal(res[0][1][k], res[2][1][k]) for k in res[0][1]
                )
                diff = (res[0][0].float() - res[2][0].float()).abs().max().item()
                exact[f"{str(dt)[6:]} {shp} cols={colsmode}"] = {
                    "equal_exact_sqrt_ref": eqx,
                    "equal_eager": eq0,
                    "max_w_diff_vs_eager": diff,
                }
        A._step_4bit_torch = orig
        rep["native_exact"] = exact
        rep["native_calls"] = calls[0]
    if a.exact_only:
        print(json.dumps(rep, indent = 1))
        return
    tdef = torch.get_num_threads()
    rows = {}
    for thr in sorted({1, tdef}):
        torch.set_num_threads(thr)
        r = {}
        ps = make(shs, torch.float32)
        r["adamw_forloop_s"] = time_opt(torch.optim.AdamW(ps, lr = 1e-4, foreach = False), ps)
        ps = make(shs, torch.float32)
        r["adamw_fused_s"] = time_opt(torch.optim.AdamW(ps, lr = 1e-4, fused = True), ps)
        ps = make(shs, torch.float32)
        T = collections.Counter()
        saved = {}
        for name in (
            "_hash",
            "_unpack",
            "_pack",
            "_sr_code",
            "_nf4_code",
            "_round_to",
            "_step_4bit_torch",
            "_step_32bit_torch",
        ):
            f = getattr(A, name, None)
            if f is None:
                continue
            saved[name] = f

            def w(
                *x,
                _f = f,
                _n = name,
                **k,
            ):
                t = time.perf_counter()
                out = _f(*x, **k)
                T[_n] += time.perf_counter() - t
                return out

            setattr(A, name, w)
        opt = A.AdamW4bit(ps, lr = 1e-4)
        grads(ps, 0)
        opt.step()
        T.clear()
        t = time.perf_counter()
        for i in range(2):
            grads(ps, 1 + i)
            opt.step()
        r["a4_eager_s"] = (time.perf_counter() - t) / 2
        r["a4_breakdown_s"] = {k: round(v / 2, 4) for k, v in T.most_common()}
        for k, f in saved.items():
            setattr(A, k, f)
        from torch.profiler import profile, ProfilerActivity

        grads(ps, 9)
        with profile(activities = [ProfilerActivity.CPU]) as prof:
            opt.step()
        ka = sorted(prof.key_averages(), key = lambda e: -e.self_cpu_time_total)[:15]
        r["a4_ops_ms"] = [(e.key, round(e.self_cpu_time_total / 1e3, 1), e.count) for e in ka]
        if ext is not None:
            ps = make(shs, torch.float32)
            orig, nstep, calls = patch_native(A, ext)
            A._step_4bit_torch = nstep
            r["a4_native_s"] = time_opt(A.AdamW4bit(ps, lr = 1e-4), ps)
            ps = make(shs, torch.bfloat16)
            r["a4_native_bf16_s"] = time_opt(A.AdamW4bit(ps, lr = 1e-4), ps)
            A._step_4bit_torch = orig
        r["ns_per_elem"] = {
            k: round(v / n_el * 1e9, 2)
            for k, v in r.items()
            if k.endswith("_s") and isinstance(v, float)
        }
        rows[str(thr)] = r
        print(f"threads={thr}", json.dumps(r["ns_per_elem"]), flush = True)
        print("  breakdown", json.dumps(r["a4_breakdown_s"]), flush = True)
        print("  ops", r["a4_ops_ms"][:10], flush = True)
    rep["rows"] = rows
    print(
        "native exact:",
        json.dumps(rep.get("native_exact")),
        rep.get("native_error", "")[-600:],
        flush = True,
    )
    json.dump(rep, open(a.out, "w"), indent = 1)


if __name__ == "__main__":
    main()
