"""G413: base vs head pure-torch GGUF decode (unsloth/kernels/gguf_reference.py) on CPU, interleaved repeats.

    python jobs/cpu_gguf_decode_micro.py --refs "b=<sha>;h=<sha>" [--url https://github.com/unslothai/unsloth] --out m.json

Each tree's gguf_reference.py is loaded by path (no unsloth import). Shapes are Qwen3-0.6B's (1024x3072, 3072x1024,
2048x1024), types Q4_K / Q6_K / Q8_0 / Q5_K, output bf16 (training) and fp32. Per (type, shape, dtype, arm): the median
ms over `--repeats` rounds (each round the median of `--inner` calls). Outputs are checked bitwise across arms.
"""

import argparse, importlib.util, json, os, statistics, subprocess, sys, tempfile, time

import numpy as np
import torch

_F16 = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "Q8_0": (0,)}


def checkout(ref, url):
    d = tempfile.mkdtemp(prefix = "gguf_micro_")
    subprocess.run(["git", "init", "-q", d], check = True)
    for attempt in range(4):
        if (
            subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", url, ref]).returncode
            == 0
        ):
            break
        time.sleep(15 * (attempt + 1))
    subprocess.run(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"], check = True)
    return d


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def blocks(mod, name, rows, cols, seed):
    t = mod.GGML_TYPE_IDS[name]
    elems, size = mod.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    n = rows * cols // elems
    raw = rng.integers(0, 256, size = (n, size), dtype = np.uint8)
    for off in _F16[name]:
        raw[:, off : off + 2] = (
            (rng.uniform(0.001, 0.05, n)).astype(np.float16).view(np.uint8).reshape(n, 2)
        )
    return torch.from_numpy(raw.reshape(rows, -1).copy()), t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refs", required = True)
    p.add_argument("--url", default = "https://github.com/unslothai/unsloth")
    p.add_argument("--repeats", type = int, default = 5)
    p.add_argument("--inner", type = int, default = 5)
    p.add_argument("--types", default = "Q4_K,Q6_K,Q8_0,Q5_K")
    p.add_argument("--out", default = "cpu_gguf_decode_micro.json")
    p.add_argument("--tiny", action = "store_true")
    a = p.parse_args()
    mods = {}
    for part in filter(None, a.refs.split(";")):
        name, ref = part.split("=", 1)
        d = checkout(ref, a.url)
        mods[name] = load(
            os.path.join(d, "unsloth", "kernels", "gguf_reference.py"), f"gref_{name}"
        )
    first = next(iter(mods.values()))
    res = {"threads": torch.get_num_threads(), "torch": torch.__version__, "cells": {}}
    print("threads", res["threads"], flush = True)
    shapes = ((1024, 3072), (3072, 1024), (2048, 1024))
    for tname in a.types.split(","):
        for rows, cols in shapes:
            packed, t = blocks(first, tname, rows, cols, rows + cols)
            for dtype in (torch.bfloat16, torch.float32):
                outs = {
                    n: m.dequantize_gguf(packed, t, (rows, cols), dtype) for n, m in mods.items()
                }
                ref_out = next(iter(outs.values()))
                equal = {
                    n: bool(
                        torch.equal(
                            o.view(torch.int16)
                            if o.dtype != torch.float32
                            else o.view(torch.int32),
                            ref_out.view(torch.int16)
                            if o.dtype != torch.float32
                            else ref_out.view(torch.int32),
                        )
                    )
                    for n, o in outs.items()
                }
                times = {n: [] for n in mods}
                for _ in range(a.repeats):
                    for n, m in mods.items():
                        ts = []
                        for _ in range(a.inner):
                            t0 = time.perf_counter()
                            m.dequantize_gguf(packed, t, (rows, cols), dtype)
                            ts.append(time.perf_counter() - t0)
                        times[n].append(statistics.median(ts) * 1e3)
                key = f"{tname} {rows}x{cols} {str(dtype).split('.')[-1]}"
                cell = {
                    n: {
                        "ms": round(statistics.median(v), 3),
                        "aa_pct": round(100 * (max(v) - min(v)) / min(v), 1),
                    }
                    for n, v in times.items()
                }
                cell["bitwise_equal"] = equal
                res["cells"][key] = cell
                print(key, json.dumps(cell), flush = True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent = 1)
    sys.exit(0 if all(all(c["bitwise_equal"].values()) for c in res["cells"].values()) else 1)


if __name__ == "__main__":
    main()
