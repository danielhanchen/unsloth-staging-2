"""Round 22: can a stochastically rounded bf16 AdamW step run on CPU at the cost of torch's fused bf16 AdamW?

Qwen3-0.6B-shaped parameters (14 layers + tied embedding). Times one optimizer step for:
  fused_bf16      torch fused AdamW, bf16 weights and bf16 moments, round to nearest (CPU full FT default when fp32
                  masters do not fit)
  fused_fp32      torch fused AdamW, fp32 weights and moments (the float32-master default when it fits)
  sr_ref          Unsloth's enable_bf16_stochastic_rounding on torch AdamW (the CPU reference route), if importable
  sr_c_bf16       one torch.compile'd elementwise step: bf16 weight / moments, fp32 math, stochastic rounding of all
                  three (the bytes of fused_bf16)
  sr_c_fp32m      the same with fp32 moments (AdamWBF16's layout)
plus the update error of each arm against an fp64 AdamW over 20 steps on one [1024, 3072] weight at lr 2e-5 (mean
|delta| ratio vs fp64 and fraction of elements changed).

    python jobs/cpu_sr_adamw_micro.py --layers 14 --out sr.json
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


def _sr(x, r):
    """x float32, r int32 in [0, 65536): round x to bfloat16 stochastically (E = x); inf / nan kept."""
    bits = x.view(torch.int32)
    up = ((bits + r) & -65536).view(torch.float32)
    special = (bits & 0x7F800000) == 0x7F800000
    return torch.where(special, x, up).to(torch.bfloat16)


def _step(p, g, m, v, lr, b1, b2, eps, wd, bc1, bc2s, sr_moments: bool):
    pf, gf, mf, vf = p.float(), g.float(), m.float(), v.float()
    pf = pf * (1 - lr * wd)
    mf = mf + (1 - b1) * (gf - mf)
    vf = vf * b2 + (1 - b2) * gf * gf
    pf = pf - (lr / bc1) * mf / (vf.sqrt() / bc2s + eps)
    r = torch.randint(0, 65536, (3,) + p.shape, dtype = torch.int32, device = p.device)
    p.copy_(_sr(pf, r[0]))
    if sr_moments:
        m.copy_(_sr(mf, r[1]))
        v.copy_(_sr(vf, r[2]))
    else:
        m.copy_(mf)
        v.copy_(vf)


class CompiledSR:
    def __init__(
        self,
        params,
        lr,
        betas = (0.9, 0.999),
        eps = 1e-8,
        wd = 0.01,
        moments = torch.bfloat16,
    ):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = (
            params,
            lr,
            betas[0],
            betas[1],
            eps,
            wd,
        )
        self.m = [torch.zeros(p.numel(), dtype = moments) for p in params]
        self.v = [torch.zeros(p.numel(), dtype = moments) for p in params]
        self.t = 0
        self.fn = torch.compile(_step, dynamic = True, fullgraph = True)
        self.sr_m = moments == torch.bfloat16

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1 - self.b1**self.t
        bc2s = (1 - self.b2**self.t) ** 0.5
        for p, m, v in zip(self.params, self.m, self.v):
            self.fn(
                p.view(-1),
                p.grad.view(-1),
                m,
                v,
                self.lr,
                self.b1,
                self.b2,
                self.eps,
                self.wd,
                bc1,
                bc2s,
                self.sr_m,
            )


def cpu_model():
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name") or line.startswith("Model"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        import subprocess

        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output = True, text = True
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)[:100]
    return platform.processor()


def make(shp, dtype, gen):
    ps = [torch.nn.Parameter((torch.randn(s, generator = gen) * 0.02).to(dtype)) for s in shp]
    for p in ps:
        p.grad = (torch.randn(p.shape, generator = gen) * 1e-3).to(dtype)
    return ps


def timed(step, reps):
    t0 = time.perf_counter()
    step()  # first call: state init / compile
    first = time.perf_counter() - t0
    step()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        step()
        out.append(time.perf_counter() - t)
    return {
        "ms": round(statistics.median(out) * 1e3, 1),
        "spread_ms": round((max(out) - min(out)) * 1e3, 1),
        "first_s": round(first, 2),
    }


def accuracy(steps = 20, lr = 2e-5):
    """Each arm vs an fp64 AdamW on one [1024, 3072] weight (fresh gradients each step, same for every arm)."""
    gen = torch.Generator().manual_seed(1)
    w0 = (torch.randn(1024, 3072, generator = gen) * 0.02).to(torch.bfloat16)
    grads = [torch.randn(1024, 3072, generator = gen) * 1e-3 for _ in range(steps)]
    ref = torch.nn.Parameter(w0.double())
    opt = torch.optim.AdamW([ref], lr = lr, weight_decay = 0.01)
    for g in grads:
        ref.grad = g.double()
        opt.step()
    ref_delta = (ref.detach() - w0.double()).abs().mean().item()
    out = {"fp64_mean_abs_delta": ref_delta}

    def run(name, dtype, kind):
        p = torch.nn.Parameter(w0.to(dtype).clone())
        if kind == "torch":
            o = torch.optim.AdamW([p], lr = lr, weight_decay = 0.01, fused = True)
        else:
            o = CompiledSR([p], lr, moments = kind)
        for g in grads:
            p.grad = g.to(dtype)
            o.step()
        d = p.detach().double() - w0.double()
        err = (p.detach().double() - ref.detach()).abs().mean().item()
        changed = (p.detach().to(torch.bfloat16) != w0).float().mean().item()
        out[name] = {
            "mean_abs_delta_ratio": round(d.abs().mean().item() / ref_delta, 4),
            "mean_abs_err_vs_fp64_ratio": round(err / ref_delta, 4),
            "bf16_changed_frac": round(changed, 4),
        }

    run("fused_bf16", torch.bfloat16, "torch")
    run("fused_fp32", torch.float32, "torch")
    run("sr_c_bf16", torch.bfloat16, torch.bfloat16)
    run("sr_c_fp32m", torch.bfloat16, torch.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type = int, default = 14)
    ap.add_argument("--reps", type = int, default = 5)
    ap.add_argument("--out", default = "cpu_sr_adamw_micro.json")
    ap.add_argument("--skip-ref", action = "store_true")
    ap.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = ap.parse_args()
    rep = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "cpu_model": cpu_model(),
        "arms": {},
    }
    try:
        rep["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:  # noqa: BLE001
        pass
    shp = shapes(a.layers)
    gen = torch.Generator().manual_seed(0)

    def arm(name, fn):
        try:
            rep["arms"][name] = fn()
        except Exception as e:  # noqa: BLE001
            rep["arms"][name] = {"error": repr(e)[:400]}
        print(name, rep["arms"][name], flush = True)

    def torch_arm(dtype):
        ps = make(shp, dtype, gen)
        opt = torch.optim.AdamW(ps, lr = 2e-5, weight_decay = 0.01, fused = True)
        return timed(opt.step, a.reps)

    def sr_ref():
        from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding

        ps = make(shp, torch.bfloat16, gen)
        opt = torch.optim.AdamW(ps, lr = 2e-5, weight_decay = 0.01, fused = True)
        n = enable_bf16_stochastic_rounding(opt, seed = 0, verbose = False)
        r = timed(opt.step, 2)
        r["weights"] = n
        return r

    def compiled(moments):
        ps = make(shp, torch.bfloat16, gen)
        return timed(CompiledSR(ps, 2e-5, moments = moments).step, a.reps)

    arm("fused_bf16", lambda: torch_arm(torch.bfloat16))
    arm("fused_fp32", lambda: torch_arm(torch.float32))
    arm("sr_c_bf16", lambda: compiled(torch.bfloat16))
    arm("sr_c_fp32m", lambda: compiled(torch.float32))
    arm("fused_bf16_again", lambda: torch_arm(torch.bfloat16))
    if not a.skip_ref:
        arm("sr_ref", sr_ref)
    try:
        rep["accuracy"] = accuracy()
    except Exception as e:  # noqa: BLE001
        rep["accuracy"] = {"error": repr(e)[:400]}
    print("accuracy", rep["accuracy"], flush = True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
