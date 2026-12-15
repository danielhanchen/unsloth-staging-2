"""Standalone torch MPS probe for unsloth#23730: the row-band reads and writes Studio's whole-map strip VAE decode
(studio/backend/core/inference/diffusion_vae_strips.py, portable path) runs, on a channels-last (1, C, H, W) map,
for strips at row offset 0 and > 0. Every pattern is compared against the same op on CPU.

Usage: python _mps_strip_probe.py [--out probe.json] [--big]
Prints one line per (shape, dtype, pattern): OK / BAD, the bad strip offsets and the max error."""

import argparse
import json
import platform
import sys

import torch
import torch.nn.functional as F


def cl_buffer(
    c,
    h,
    w,
    dtype,
    device,
    src = None,
):
    """Studio's _empty_cl: a (1, H, W, C) buffer permuted to (1, C, H, W)."""
    t = torch.empty((1, h, w, c), dtype = dtype, device = device).permute(0, 3, 1, 2)
    if src is not None:
        t.copy_(src.to(device))
    return t


def strips(h, step):
    return [(a, min(h, a + step)) for a in range(0, h, step)]


def err(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    if a.shape != b.shape:
        return float("inf")
    d = (a - b).abs()
    d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
    return float(d.max()) if d.numel() else 0.0


def run(c, h, w, step, dtype, dev, tol_conv):
    g = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(1, c, h, w, generator = g).to(dtype)
    xc = cl_buffer(c, h, w, dtype, "cpu", x_cpu)
    xm = cl_buffer(c, h, w, dtype, dev, x_cpu)
    wconv = (torch.randn(c, c, 3, 3, generator = g) * 0.05).to(dtype)
    wconv_cl = wconv.contiguous(memory_format = torch.channels_last)
    wT = (
        (torch.randn(c, c, 4, 4, generator = g) * 0.05)
        .to(dtype)
        .contiguous(memory_format = torch.channels_last)
    )
    w1 = (torch.randn(c, c, 1, 1, generator = g) * 0.05).to(dtype)
    S = strips(h, step)
    res = {}

    def rec(
        name,
        per_strip,
        tol = 0.0,
    ):
        bad = [a for a, e in per_strip if not (e <= tol)]
        mx = max((e for _, e in per_strip), default = 0.0)
        res[name] = {
            "ok": not bad,
            "bad_offsets": bad[:12],
            "n_bad": len(bad),
            "n": len(per_strip),
            "max_err": mx,
        }

    def per(fn, tol = 0.0):
        out = []
        for a, b in S:
            out.append((a, err(fn(xm, a, b), fn(xc, a, b))))
        return out

    # ---- reads (what _group_rows / _add_rows / shortcut conv / _up_rows / fold read) ----
    rec("read_narrow_float", per(lambda x, a, b: x.narrow(2, a, b - a).float()))
    rec("read_narrow_to_float32", per(lambda x, a, b: x.narrow(2, a, b - a).to(torch.float32)))
    rec("read_narrow_contig_float", per(lambda x, a, b: x.narrow(2, a, b - a).contiguous().float()))
    rec(
        "read_narrow_contig_cl_float",
        per(
            lambda x, a, b: x.narrow(2, a, b - a)
            .contiguous(memory_format = torch.channels_last)
            .float()
        ),
    )
    rec("read_narrow_clone_same_dtype", per(lambda x, a, b: x.narrow(2, a, b - a).clone()))
    rec("read_narrow_contig_same_dtype", per(lambda x, a, b: x.narrow(2, a, b - a).contiguous()))
    rec("read_narrow_float_plus_float", per(lambda x, a, b: x.narrow(2, a, b - a).float() + 1.0))
    rec(
        "read_narrow_add_same_dtype",
        per(lambda x, a, b: x.narrow(2, a, b - a) + x.narrow(2, a, b - a)),
    )
    rec(
        "read_narrow_sum_float_groups",
        per(
            lambda x, a, b: x.narrow(2, a, b - a)
            .float()
            .reshape(8, c // 8, b - a, w)
            .sum(dim = (1, 2, 3))
        ),
        tol = 1e-2 * c * step * w / 8,
    )

    def conv_read(x, a, b):
        return F.conv2d(x.narrow(2, a, b - a), wconv.to(x.device), None, 1, (0, 1))

    out = []
    for a, b in S:
        ym = conv_read(xm, a, b)
        yref = F.conv2d(
            x_cpu.narrow(2, a, b - a).contiguous().to(dev), wconv.to(dev), None, 1, (0, 1)
        )
        out.append((a, err(ym, yref)))
    rec("read_conv3x3_same_dtype_vs_mps_dense", out, tol = tol_conv)
    out = []
    for a, b in S:
        ym = F.conv2d(xm.narrow(2, a, b - a), w1.to(dev))
        yref = F.conv2d(x_cpu.narrow(2, a, b - a).contiguous().to(dev), w1.to(dev))
        out.append((a, err(ym, yref)))
    rec("read_conv1x1_shortcut_same_dtype_vs_mps_dense", out, tol = tol_conv)
    out = []
    for a, b in S:
        ym = F.conv_transpose2d(xm.narrow(2, a, b - a), wT.to(dev), None, stride = 2, padding = (0, 1))
        yref = F.conv_transpose2d(
            x_cpu.narrow(2, a, b - a).contiguous().to(dev),
            wT.to(dev),
            None,
            stride = 2,
            padding = (0, 1),
        )
        out.append((a, err(ym, yref)))
    rec("read_conv_transpose_same_dtype_vs_mps_dense", out, tol = tol_conv)

    # _up_rows: nearest-2x of rows [a, b) into the interior of a (1, 2n + top + bottom, 2W, C) buffer
    def up(x, a, b):
        n = b - a
        top = int(a == 0)
        buf = torch.zeros((1, 2 * n + top + 1, 2 * w, c), dtype = dtype, device = x.device)
        inner = buf[:, top : top + 2 * n]
        src = x.narrow(2, a, n).permute(0, 2, 3, 1)
        inner.view(1, n, 2, w, 2, c).copy_(src[:, :, None, :, None, :].expand(1, n, 2, w, 2, c))
        return buf

    rec("read_up_rows_expand_copy_same_dtype", per(up))

    # ---- writes (what _add_rows / _conv_to / _upsample / _fold_upsample / _decode_one write) ----
    def write(kind):
        out = []
        for a, b in S:
            n = b - a
            vg = torch.Generator().manual_seed(a + 7)
            v32 = torch.randn(1, c, n, w, generator = vg)
            ref = cl_buffer(c, h, w, dtype, "cpu", x_cpu)
            dst = cl_buffer(c, h, w, dtype, dev, x_cpu)
            y_m = F.conv2d(
                F.pad(v32.to(dtype).to(dev), (0, 0, 1, 1)), wconv.to(dev), None, 1, (0, 1)
            )
            for t, d in ((ref, "cpu"), (dst, dev)):
                v = v32.to(d)
                if kind == "cast_fp32_nchw":
                    t.narrow(2, a, n).copy_(v)
                elif kind == "cast_fp32_cl":
                    t.narrow(2, a, n).copy_(v.contiguous(memory_format = torch.channels_last))
                elif kind == "to_then_copy_nchw":
                    t.narrow(2, a, n).copy_(v.to(dtype))
                elif kind == "to_then_copy_cl":
                    t.narrow(2, a, n).copy_(
                        v.to(dtype).contiguous(memory_format = torch.channels_last)
                    )
                elif kind == "same_dtype_conv_output":
                    # the conv output the decode writes (_conv_to / _upsample / _decode_one): same dtype,
                    # the one MPS-made result written into both arms
                    t.narrow(2, a, n).copy_(y_m.to(d))
                elif kind == "slice_assign_cast":
                    t[:, :, a:b] = v
                elif (
                    kind == "add_rows_pattern"
                ):  # main's _add_rows: read the band as fp32, add, write back cast
                    dv = t.narrow(2, a, n)
                    dv.copy_(dv.float() + v)
                elif kind == "add_rows_pr23744":  # #23744's _add_rows
                    dv = t.narrow(2, a, n)
                    s = dv.contiguous().float() + v
                    dv.copy_(s.to(dv.dtype))
            out.append((a, err(dst, ref)))
        return out

    tol_add = 0.0
    for kind in (
        "cast_fp32_nchw",
        "cast_fp32_cl",
        "to_then_copy_nchw",
        "to_then_copy_cl",
        "slice_assign_cast",
        "same_dtype_conv_output",
        "add_rows_pattern",
        "add_rows_pr23744",
    ):
        try:
            rec("write_" + kind, write(kind), tol = tol_add)
        except Exception as e:  # noqa: BLE001
            res["write_" + kind] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}

    # _halve: the output aliases the front half of the input storage (as_strided at x's offset), then band writes
    def halve():
        out = []
        c2 = 2 * c
        g2 = torch.Generator().manual_seed(3)
        big = torch.randn(1, c2, h, w, generator = g2).to(dtype)
        for a, b in S:
            n = b - a
            v32 = torch.randn(1, c, n, w, generator = torch.Generator().manual_seed(a))
            arms = []
            for d in ("cpu", dev):
                xx = cl_buffer(c2, h, w, dtype, d, big)
                o = xx.as_strided((1, c, h, w), (h * w * c, 1, w * c, c), xx.storage_offset())
                o.narrow(2, a, n).copy_(v32.to(d))
                arms.append(o)
            out.append((a, err(arms[1], arms[0])))
        return out

    rec("write_halve_alias_cast", halve())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument(
        "--big", action = "store_true", help = "also the Z-Image 896x1344 last-stage map (C=128)"
    )
    args = ap.parse_args()
    info = {
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }
    print(json.dumps(info), flush = True)
    if not info["mps_available"]:
        if args.out:
            json.dump({"info": info, "results": {}}, open(args.out, "w"), indent = 1)
        print("MPS NOT AVAILABLE", flush = True)
        return 0
    shapes = [("small", 64, 40, 24, 7), ("mid", 128, 168, 112, 17)]
    if args.big:
        shapes.append(("zimage_last_stage", 128, 1344, 896, 135))
    results = {}
    for tag, c, h, w, step in shapes:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            key = f"{tag}:{str(dtype).split('.')[-1]}:C{c}H{h}W{w}step{step}"
            tol_conv = 0.0 if dtype == torch.float32 else 0.0
            try:
                r = run(
                    c, h, w, step, dtype, "mps", tol_conv = 1e-3 if dtype == torch.float32 else 2e-2
                )
            except Exception as e:  # noqa: BLE001
                r = {"_error": f"{type(e).__name__}: {e}"[:400]}
            results[key] = r
            for name, v in r.items():
                if name == "_error":
                    print(f"{key:48s} ERROR {v}", flush = True)
                    continue
                if "error" in v:
                    print(f"{key:48s} {name:46s} ERROR {v['error']}", flush = True)
                    continue
                print(
                    f"{key:48s} {name:46s} {'OK ' if v['ok'] else 'BAD'} bad={v['n_bad']}/{v['n']} "
                    f"offsets={v['bad_offsets'][:6]} max_err={v['max_err']:.3g}",
                    flush = True,
                )
            torch.mps.empty_cache()
    if args.out:
        json.dump({"info": info, "results": results}, open(args.out, "w"), indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
