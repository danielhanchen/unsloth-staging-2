"""G252 micro: CPU causal attention forward + backward at Qwen3-0.6B shapes (16 q / 8 kv heads, d 128):
torch flash (default CPU kernel), torch MATH backend, and a GQA-grouped bmm attention (scores materialized, fp32
softmax), bf16 and fp32. ms per call (median), max rel err vs fp64 reference.
    python jobs/cpu_sdpa_math_micro.py --out x.json   # --tiny accepted
"""

import argparse, json, platform, statistics, sys, time
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def grouped(q, k, v, mask):
    B, H, L, D = q.shape
    KV = k.shape[1]
    G = H // KV
    qg = q.reshape(B, KV, G * L, D)
    s = torch.matmul(qg, k.transpose(-1, -2)).view(B, KV, G, L, L).float() * (D**-0.5)
    s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, -1).to(q.dtype).view(B, KV, G * L, L)
    return torch.matmul(p, v).view(B, H, L, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default = "cpu_sdpa_math_micro.json")
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--threads", type = int, default = 0)
    ap.add_argument("--reps", type = int, default = 5)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = []
    for dtype in (torch.bfloat16, torch.float32):
        for B, L in ((2, 128), (2, 400), (2, 512), (1, 1024)):
            g = torch.Generator().manual_seed(0)
            q0, k0, v0 = (torch.randn(B, h, L, 128, generator = g) for h in (16, 8, 8))
            go = torch.randn(B, 16, L, 128, generator = g)
            mask = torch.ones(L, L, dtype = torch.bool).tril()
            ref = None
            qd, kd, vd = (x.double().requires_grad_() for x in (q0, k0, v0))
            od = F.scaled_dot_product_attention(qd, kd, vd, is_causal = True, enable_gqa = True)
            od.backward(go.double())
            ref = (od.detach(), qd.grad, kd.grad, vd.grad)
            res = {"dtype": str(dtype).replace("torch.", ""), "B": B, "L": L}
            for arm in ("flash", "math", "grouped"):
                ts = []
                for r in range(a.reps + 1):
                    q, k, v = (x.to(dtype).requires_grad_() for x in (q0, k0, v0))
                    t = time.perf_counter()
                    if arm == "grouped":
                        o = grouped(q, k, v, mask)
                    elif arm == "math":
                        with sdpa_kernel(SDPBackend.MATH):
                            o = F.scaled_dot_product_attention(
                                q, k, v, is_causal = True, enable_gqa = True
                            )
                    else:
                        o = F.scaled_dot_product_attention(q, k, v, is_causal = True, enable_gqa = True)
                    o.backward(go.to(dtype))
                    if r:
                        ts.append(time.perf_counter() - t)
                got = (o.detach(), q.grad, k.grad, v.grad)
                err = [
                    float((x.double() - y).abs().max() / y.abs().max()) for x, y in zip(got, ref)
                ]
                res[arm + "_ms"] = round(1e3 * statistics.median(ts), 2)
                res[arm + "_err"] = [float("%.2e" % e) for e in err]
            print(res, flush = True)
            rows.append(res)
    json.dump(
        {
            "env": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
            },
            "rows": rows,
        },
        open(a.out, "w"),
        indent = 1,
    )


if __name__ == "__main__":
    sys.exit(main())
