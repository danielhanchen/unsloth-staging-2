"""G252 micro: CPU SDPA forward + backward with the training-time causal + right-padding bool mask that transformers
builds for a padded batch, against is_causal=True (same math for every non-padded query row), at Qwen3-0.6B
attention shapes (16 query / 8 KV heads, head dim 128, GQA). Reports ms per call and the max |diff| on real rows.

    python jobs/cpu_sdpa_mask_micro.py --out cpu_sdpa_mask_micro.json   # --tiny accepted (CI)
"""

import argparse, json, os, platform, statistics, sys, time
import torch
import torch.nn.functional as F


def run(
    B,
    L,
    pad,
    dtype,
    reps,
    gqa = True,
):
    H, KV, D = 16, 8 if gqa else 16, 128
    g = torch.Generator().manual_seed(0)
    q0 = torch.randn(B, H, L, D, generator = g).to(dtype)
    k0 = torch.randn(B, KV, L, D, generator = g).to(dtype)
    v0 = torch.randn(B, KV, L, D, generator = g).to(dtype)
    go = torch.randn(B, H, L, D, generator = g).to(dtype)
    lens = [L - pad * b for b in range(B)]
    valid = torch.zeros(B, L, dtype = torch.bool)
    for b, n in enumerate(lens):
        valid[b, :n] = True
    mask = torch.ones(L, L, dtype = torch.bool).tril()[None, None] & valid[:, None, None, :]
    real = valid[:, None, :, None]  # query rows that are not padding
    out = {}
    for arm in ("mask", "causal"):
        ts, res = [], None
        for r in range(reps + 1):
            q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
            t = time.perf_counter()
            if arm == "mask":
                o = F.scaled_dot_product_attention(q, k, v, attn_mask = mask, enable_gqa = gqa)
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal = True, enable_gqa = gqa)
            o.backward(
                go * real
            )  # padded query rows carry no gradient, as in training (labels -100)
            if r:
                ts.append(time.perf_counter() - t)
            res = (o.detach(), q.grad, k.grad, v.grad)
        out[arm] = (statistics.median(ts) * 1e3, res)
    m, c = out["mask"][1], out["causal"][1]
    diff = [
        float(((a.float() - b.float()) * (real if i == 0 else 1)).abs().max())
        for i, (a, b) in enumerate(zip(m, c))
    ]
    return {
        "B": B,
        "L": L,
        "pad": pad,
        "dtype": str(dtype).replace("torch.", ""),
        "mask_ms": round(out["mask"][0], 2),
        "causal_ms": round(out["causal"][0], 2),
        "speedup": round(out["mask"][0] / out["causal"][0], 3),
        "maxdiff_out_dq_dk_dv": [round(x, 5) for x in diff],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default = "cpu_sdpa_mask_micro.json")
    p.add_argument("--tiny", action = "store_true")
    p.add_argument("--threads", type = int, default = 0)
    p.add_argument("--reps", type = int, default = 5)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = []
    for dtype in (torch.bfloat16, torch.float32):
        for B, L, pad in ((2, 128, 8), (2, 512, 24), (4, 128, 8), (2, 1024, 40)):
            r = run(B, L, pad, dtype, a.reps)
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
