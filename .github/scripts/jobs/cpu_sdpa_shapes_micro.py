"""Round 20: CPU SDPA at the shapes Qwen3-0.6B training and rollouts really run (GQA through enable_gqa, as zoo's
patch_cpu_sdpa_gqa routes it), bf16 inputs.

Decode (q_len 1 against a cache of L keys, no grad): bf16 flash (what main runs) vs fp32 flash on upcast q / k / v
vs math backend vs a grouped-matmul decode (fp32 scores from one bmm per call, no per-head blocks).
Training (q_len = kv_len = S, causal, forward + backward): bf16 flash vs fp32 flash (zoo's #2963 route) vs math.

    python jobs/cpu_sdpa_shapes_micro.py --out x.json [--threads 0] [--decode 2x16,2x64,8x16,8x256,8x1024]
        [--train 2x26,4x22,2x128,2x512,2x1024]

Errors: max |x - ref| / max |ref| against fp64 math on the same bf16-valued inputs.
"""

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpu_sdpa_micro import cpu_id  # noqa: E402

H, KV, D = 16, 8, 128


def bf16_flash(q, k, v, causal):
    return F.scaled_dot_product_attention(q, k, v, is_causal = causal, enable_gqa = True)


def fp32_flash(q, k, v, causal):
    return F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal = causal, enable_gqa = True
    ).to(q.dtype)


def math(q, k, v, causal):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        return F.scaled_dot_product_attention(q, k, v, is_causal = causal, enable_gqa = True)


def gmm_decode(q, k, v, causal):
    # q [B, H, 1, D], k / v [B, KV, L, D]: the G = H / KV query heads of a group share one key block, so one bmm per
    # call gives every score. Scores, softmax and the value sum in fp32 like the flash kernel's accumulators.
    B, Hq, Q, Dh = q.shape
    G = Hq // k.shape[1]
    qg = q.reshape(B, k.shape[1], G * Q, Dh).float()
    s = torch.matmul(qg, k.float().transpose(-1, -2)) * (Dh**-0.5)
    p = torch.softmax(s, dim = -1)
    return torch.matmul(p, v.float()).reshape(B, Hq, Q, Dh).to(q.dtype)


def timed(fn, reps, *a):
    times = []
    for i in range(reps + 1):
        t0 = time.perf_counter()
        out = fn(*a)
        dt = time.perf_counter() - t0
        if i:
            times.append(dt * 1e3)
    return statistics.median(times), out


def ref_attn(q, k, v, causal):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        return F.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), is_causal = causal, enable_gqa = True
        )


def rel(x, r):
    return f"{float((x.double() - r).abs().max() / r.abs().max()):.2e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required = True)
    p.add_argument("--threads", type = int, default = 0)
    p.add_argument("--decode", default = "2x9,2x16,2x23,8x64,8x256,8x1024,32x256")
    p.add_argument("--train", default = "2x26,4x22,2x128,2x512,2x1024")
    p.add_argument("--reps", type = int, default = 7)
    p.add_argument("--tiny", action = "store_true")  # staging CI passes it
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rec = {"cpu": cpu_id(), "threads": torch.get_num_threads(), "decode": {}, "train": {}}
    print(json.dumps(rec["cpu"]), "threads", rec["threads"], flush = True)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for spec in [s for s in a.decode.split(",") if s]:
            B, L = (int(x) for x in spec.split("x"))
            q = (torch.randn(B, H, 1, D, generator = gen) * 2).bfloat16()
            k = (torch.randn(B, KV, L, D, generator = gen) * 2).bfloat16()
            v = torch.randn(B, KV, L, D, generator = gen).bfloat16()
            ref = ref_attn(q, k, v, False)
            row = {}
            for name, fn in (
                ("bf16_flash", bf16_flash),
                ("fp32_flash", fp32_flash),
                ("math", math),
                ("gmm", gmm_decode),
            ):
                ms, out = timed(fn, a.reps * 3, q, k, v, False)
                row[name] = {"ms": round(ms, 4), "err": rel(out, ref)}
            rec["decode"][spec] = row
            print(
                f"decode B={B} L={L}: "
                + "; ".join(f"{n} {r['ms']} ms err {r['err']}" for n, r in row.items()),
                flush = True,
            )
    for spec in [s for s in a.train.split(",") if s]:
        B, S = (int(x) for x in spec.split("x"))
        q = torch.randn(B, H, S, D, generator = gen).bfloat16()
        k = torch.randn(B, KV, S, D, generator = gen).bfloat16()
        v = torch.randn(B, KV, S, D, generator = gen).bfloat16()
        g = torch.randn(B, H, S, D, generator = gen).bfloat16()
        qd, kd, vd = (t.double().requires_grad_(True) for t in (q, k, v))
        ref = ref_attn(qd, kd, vd, True)
        ref.backward(g.double())
        refs = (ref.detach(), qd.grad, kd.grad, vd.grad)
        row = {}
        for name, fn in (("bf16_flash", bf16_flash), ("fp32_flash", fp32_flash), ("math", math)):

            def step():
                qq, kk, vv = (t.detach().requires_grad_(True) for t in (q, k, v))
                out = fn(qq, kk, vv, True)
                out.backward(g)
                return out.detach(), qq.grad, kk.grad, vv.grad

            def fwd():
                with torch.no_grad():
                    return fn(q, k, v, True)

            fms, _ = timed(fwd, a.reps)
            ms, outs = timed(step, a.reps)
            row[name] = {
                "fwd_ms": round(fms, 3),
                "fwdbwd_ms": round(ms, 3),
                "err": {n: rel(x, r) for n, x, r in zip(("out", "dq", "dk", "dv"), outs, refs)},
            }
        rec["train"][spec] = row
        print(
            f"train B={B} S={S}: "
            + "; ".join(
                f"{n} fwd {r['fwd_ms']} fwd+bwd {r['fwdbwd_ms']} err {r['err']}"
                for n, r in row.items()
            ),
            flush = True,
        )
    with open(a.out, "w") as f:
        json.dump(rec, f, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
