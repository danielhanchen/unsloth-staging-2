"""G287 micro: transformers' rotate_half RoPE (q * cos + rotate_half(q) * sin, autograd through cat / neg / slices)
against a fused autograd Function on half views (no cat, no neg, no slice_backward zero fills), forward + backward
at Qwen3-0.6B attention shapes (16 query / 8 KV heads, head dim 128). Reports ms per layer call (q and k), the
28-layer total, and whether outputs / grads are bitwise equal.

    python jobs/cpu_rope_micro.py --out cpu_rope_micro.json   # --tiny accepted (CI)
"""

import argparse, json, platform, statistics, sys, time
import torch


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim = -1)


def ref_rope(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _rot(x, c, s, sign):
    # out1 = x1 * c1 - x2 * s1, out2 = x2 * c2 + x1 * s2 (sign = -1 transposes the rotation for the backward)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    out = torch.empty_like(x)
    o1, o2 = out[..., :h], out[..., h:]
    torch.mul(x1, c[..., :h], out = o1)
    torch.mul(x2, c[..., h:], out = o2)
    if sign > 0:
        o1.sub_(x2 * s[..., :h])
        o2.add_(x1 * s[..., h:])
    else:
        o1.add_(x2 * s[..., h:])
        o2.sub_(x1 * s[..., :h])
    return out


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        ctx.save_for_backward(cos, sin)
        return _rot(q, cos, sin, 1), _rot(k, cos, sin, 1)

    @staticmethod
    def backward(ctx, gq, gk):
        cos, sin = ctx.saved_tensors
        return (
            (None if gq is None else _rot(gq, cos, sin, -1)),
            (None if gk is None else _rot(gk, cos, sin, -1)),
            None,
            None,
        )


def fused_rope(q, k, cos, sin):
    return _Rope.apply(q, k, cos, sin)


def run(B, S, dtype, reps, layers, grad):
    H, KV, D = 16, 8, 128
    g = torch.Generator().manual_seed(0)
    # q / k as the attention module makes them: [B, S, H, D] -> transpose(1, 2) (non-contiguous)
    q0 = torch.randn(B, S, H, D, generator = g).to(dtype)
    k0 = torch.randn(B, S, KV, D, generator = g).to(dtype)
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2).float() / D))
    f = torch.outer(torch.arange(S).float(), inv)
    emb = torch.cat((f, f), -1)
    cos = emb.cos()[None].expand(B, S, D).to(dtype)
    sin = emb.sin()[None].expand(B, S, D).to(dtype)
    gq0 = torch.randn(B, H, S, D, generator = g).to(dtype)
    gk0 = torch.randn(B, KV, S, D, generator = g).to(dtype)
    out = {}
    for arm, fn in (
        ("ref", ref_rope),
        ("fused", fused_rope),
        ("ref2", ref_rope),
        ("fused2", fused_rope),
    ):
        ts, res = [], None
        for r in range(reps + 1):
            qs = [q0.clone().requires_grad_(grad) for _ in range(layers)]
            ks = [k0.clone().requires_grad_(grad) for _ in range(layers)]
            t = time.perf_counter()
            for q, k in zip(qs, ks):
                with torch.set_grad_enabled(grad):
                    a, b = fn(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
                    if grad:
                        torch.autograd.backward((a, b), (gq0, gk0))
            if r:
                ts.append(time.perf_counter() - t)
            res = (a.detach(), b.detach(), qs[-1].grad, ks[-1].grad)
        out[arm] = (statistics.median(ts) * 1e3, res)
    eq = all(
        (x is None and y is None) or torch.equal(x, y)
        for x, y in zip(out["ref"][1], out["fused"][1])
    )
    md = max(
        float((x.float() - y.float()).abs().max())
        for x, y in zip(out["ref"][1], out["fused"][1])
        if x is not None
    )
    r_ms = statistics.median([out["ref"][0], out["ref2"][0]])
    f_ms = statistics.median([out["fused"][0], out["fused2"][0]])
    return {
        "B": B,
        "S": S,
        "grad": grad,
        "dtype": str(dtype).replace("torch.", ""),
        "layers": layers,
        "ref_ms": round(r_ms, 2),
        "fused_ms": round(f_ms, 2),
        "aa_ref_pct": round(100 * (out["ref2"][0] / out["ref"][0] - 1), 1),
        "saved_ms": round(r_ms - f_ms, 2),
        "speedup": round(r_ms / f_ms, 3),
        "bitwise": eq,
        "maxdiff": md,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default = "cpu_rope_micro.json")
    p.add_argument("--tiny", action = "store_true")
    p.add_argument("--threads", type = int, default = 0)
    p.add_argument("--reps", type = int, default = 5)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = []
    for dtype in (torch.bfloat16, torch.float32):
        for B, S, grad in (
            (2, 128, True),
            (4, 64, True),
            (2, 512, True),
            (2, 1024, True),
            (32, 1, False),
            (4, 1, False),
        ):
            r = run(B, S, dtype, a.reps, 28, grad)
            rows.append(r)
            print(r, flush = True)
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    json.dump({"env": env, "rows": rows}, open(a.out, "w"), indent = 1)


if __name__ == "__main__":
    sys.exit(main())
