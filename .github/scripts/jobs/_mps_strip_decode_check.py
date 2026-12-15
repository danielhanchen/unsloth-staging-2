"""Whole-map strip decode vs the untiled decode on one device, for one Studio backend tree (unsloth#23730).

A tiny random diffusers AutoencoderKL (the Z-Image / FLUX.1 decoder layout, two up blocks), a latent whose decode
diffusers would tile, a reduced strip budget so most strips sit at a non-zero row offset. Prints one JSON line per
(dtype, latent shape): the full-map call count and max |tiled - untiled| relative to max |untiled|, plus the error of
each output row band (to show which strips are wrong).

Usage: python _mps_strip_decode_check.py --backend <studio/backend dir> [--device mps] [--strip-elems 16384]
"""

import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--device", default = "mps")
    ap.add_argument("--strip-elems", type = int, default = 1 << 14)
    ap.add_argument("--shapes", default = "112x168,48x48")
    ap.add_argument("--dtypes", default = "bfloat16,float16")
    ap.add_argument("--save", help = "torch.save the outputs (dict) here")
    args = ap.parse_args()
    sys.path.insert(0, args.backend)
    import torch
    import diffusers
    from core.inference import diffusion_vae_strips as strips
    from core.inference import diffusion_vae_tiling as vt

    vt._host_free_mib = lambda vae, z: (64 * 1024.0, 1.0)
    strips.STRIP_ELEMS = args.strip_elems
    saved = {}
    rc = 0
    for dname in args.dtypes.split(","):
        dtype = getattr(torch, dname)
        for shp in args.shapes.split(","):
            hl, wl = (int(v) for v in shp.split("x"))
            torch.manual_seed(0)
            vae = diffusers.AutoencoderKL(
                down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
                up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
                block_out_channels = (32, 64),
                latent_channels = 4,
                norm_num_groups = 8,
                sample_size = 64,
                use_quant_conv = False,
                use_post_quant_conv = False,
            ).eval()
            with torch.no_grad():
                for m in vae.modules():
                    if isinstance(m, torch.nn.GroupNorm):
                        m.weight.uniform_(0.5, 1.5)
                        m.bias.uniform_(-0.5, 0.5)
            vae = vae.to(args.device, dtype)
            vae.enable_tiling()
            rec = {
                "dtype": dname,
                "latent": [hl, wl],
                "device": args.device,
                "torch": torch.__version__,
                "strip_elems": args.strip_elems,
                "strips_file": strips.__file__,
            }
            try:
                ok = vt.install(vae)
                rec["installed"] = bool(ok)
                g = torch.Generator().manual_seed(1)
                ramp = torch.linspace(-2, 2, hl).view(1, 1, hl, 1)
                z = (torch.randn(1, 4, hl, wl, generator = g) + ramp).to(args.device, dtype)
                with torch.no_grad():
                    vae.use_tiling = False
                    ref = vae.decode(z, return_dict = False)[0].float().cpu()
                    vae.use_tiling = True
                    out = vae.decode(z, return_dict = False)[0].float().cpu()
                rec["full_map_calls"] = vae.__dict__.get("_unsloth_vae_full_map_calls")
                scale = float(ref.abs().max())
                d = (out - ref).abs()
                d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
                rec["rel_err"] = float(d.max()) / scale
                rows = d.amax(dim = (0, 1, 3))
                band = max(1, rows.numel() // 16)
                rec["band_rel_err"] = [
                    round(float(rows[i : i + band].max()) / scale, 4)
                    for i in range(0, rows.numel(), band)
                ]
                rec["ok"] = bool(rec["full_map_calls"] == 1 and rec["rel_err"] < 0.05)
                if args.save:
                    saved[f"{dname}:{shp}"] = {"out": out.half(), "ref": ref.half()}
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:400]
                rec["ok"] = False
            if not rec["ok"]:
                rc = 1
            print(json.dumps(rec), flush = True)
    if args.save:
        torch.save(saved, args.save)
    return rc


if __name__ == "__main__":
    sys.exit(main())
