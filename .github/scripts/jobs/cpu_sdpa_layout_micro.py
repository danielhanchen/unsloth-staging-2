"""G287 micro: CPU SDPA forward + backward with q / k / v laid out as transformers passes them (a transpose(1, 2)
view of [B, S, H, D], non-contiguous) against the same values made contiguous first, at Qwen3-0.6B (16 q / 8 kv
heads, d 128) and Gemma-3-270m (4 q / 1 kv head, d 256) shapes, fp32 and bf16, bool causal mask and is_causal.
Round 26 census: Gemma-3-270m fp32 full FT on Linux aarch64 spent 41% of the step in SDPA backward.

    python jobs/cpu_sdpa_layout_micro.py --out x.json   # --tiny accepted
"""

import argparse, json, platform, statistics, sys, time
import torch, torch.nn.functional as F


def run(name, B, S, H, KV, D, dtype, mask_kind, layout, reps):
    g = torch.Generator().manual_seed(0)
    q0 = torch.randn(B, S, H, D, generator = g).to(dtype)
    k0 = torch.randn(B, S, KV, D, generator = g).to(dtype)
    v0 = torch.randn(B, S, KV, D, generator = g).to(dtype)
    go = torch.randn(B, H, S, D, generator = g).to(dtype)
    mask = (
        torch.ones(S, S, dtype = torch.bool).tril()[None, None].expand(B, 1, S, S)
        if mask_kind == "mask"
        else None
    )
    ts = []
    res = None
    for r in range(reps + 1):
        qb, kb, vb = (x.clone().requires_grad_() for x in (q0, k0, v0))
        t = time.perf_counter()
        q, k, v = (x.transpose(1, 2) for x in (qb, kb, vb))
        if layout == "contig":
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask = mask, is_causal = mask is None, enable_gqa = H != KV
        )
        o.backward(go)
        if r:
            ts.append(time.perf_counter() - t)
        res = (o.detach(), qb.grad, kb.grad, vb.grad)
    return statistics.median(ts) * 1e3, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default = "cpu_sdpa_layout_micro.json")
    p.add_argument("--tiny", action = "store_true")
    p.add_argument("--threads", type = int, default = 0)
    p.add_argument("--reps", type = int, default = 5)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    shapes = {"qwen3_06b": (16, 8, 128), "gemma3_270m": (4, 1, 256), "llama_mha": (16, 16, 64)}
    rows = []
    for name, (H, KV, D) in shapes.items():
        for dtype in (torch.float32, torch.bfloat16):
            for B, S in ((2, 128), (2, 512)):
                for mk in ("mask", "causal"):
                    r = {
                        "shape": name,
                        "B": B,
                        "S": S,
                        "dtype": str(dtype).replace("torch.", ""),
                        "mask": mk,
                    }
                    a1, x1 = run(name, B, S, H, KV, D, dtype, mk, "view", a.reps)
                    a2, x2 = run(name, B, S, H, KV, D, dtype, mk, "contig", a.reps)
                    a3, _ = run(name, B, S, H, KV, D, dtype, mk, "view", a.reps)
                    r.update(
                        view_ms = round(min(a1, a3), 2),
                        view2_aa_pct = round(100 * (a3 / a1 - 1), 1),
                        contig_ms = round(a2, 2),
                        speedup = round(min(a1, a3) / a2, 2),
                        bitwise = all(torch.equal(u, w) for u, w in zip(x1, x2)),
                        maxdiff = max(
                            float((u.float() - w.float()).abs().max()) for u, w in zip(x1, x2)
                        ),
                    )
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
