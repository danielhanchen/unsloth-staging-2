"""Apple Silicon evidence for unsloth#23730 (MPS whole-map strip VAE decode corrupts every strip past row 0).

Per torch version (own uv venv, PyPI macOS wheels):
  1. jobs/_mps_strip_probe.py: each row-band read / write pattern of diffusion_vae_strips.py's portable path on a
     channels-last map, MPS vs CPU, strips at offset 0 and > 0;
  2. jobs/_mps_strip_decode_check.py for three trees of studio/backend/core/inference/diffusion_vae_strips.py:
     base (main 5092740191 == #23744's merge base b1ab928), pr (#23744 head 0e8ec3ad1a), fix (our branch),
     tiny AutoencoderKL on MPS, tiled (whole-map strips) vs untiled, bf16 / fp16.
The rest of studio/backend comes from the staged checkout (cwd). Writes --out JSON; exit 0 (read the JSON / log)."""

import argparse
import base64
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _mps_strip_arms import ARMS  # noqa: E402  name -> zlib+base64 file text

DEFAULT_TORCH = "2.6.0,2.8.0,2.10.0,2.11.0,2.12.1,2.13.0,2.14.1,2.15.0"


def sh(
    cmd,
    timeout = 1800,
    env = None,
):
    t0 = time.time()
    p = subprocess.run(cmd, shell = True, capture_output = True, text = True, timeout = timeout, env = env)
    out = (p.stdout or "") + (p.stderr or "")
    print(f"$ {cmd}\n{out[-6000:]}\n[rc={p.returncode} {time.time() - t0:.0f}s]", flush = True)
    return p.returncode, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--torch", default = DEFAULT_TORCH)
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--no-big", action = "store_true")
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    res = {"platform": platform.platform(), "machine": platform.machine(), "runs": {}}
    root = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "mps_strip"
    root.mkdir(parents = True, exist_ok = True)
    src_backend = Path.cwd() / "studio" / "backend"
    trees = {}
    for name, blob in ARMS.items():
        d = root / f"tree_{name}"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(
            src_backend,
            d,
            ignore = shutil.ignore_patterns("tests", "frontend", "node_modules", "__pycache__"),
        )
        (d / "core" / "inference" / "diffusion_vae_strips.py").write_text(
            zlib.decompress(base64.b64decode(blob)).decode()
        )
        trees[name] = d
    sh("python -m pip install -q uv")
    sh(
        "sysctl -n machdep.cpu.brand_string; system_profiler SPDisplaysDataType 2>/dev/null | head -20"
    )

    def dump():
        out_path.write_text(json.dumps(res, indent = 1))

    for tv in args.torch.split(","):
        venv = root / f"venv_{tv}"
        py = venv / "bin" / "python"
        run = {"torch_req": tv}
        res["runs"][tv] = run
        rc, _ = sh(
            f"python -m uv venv -q --python 3.12 {venv} && python -m uv pip install -q --python {py} "
            f"torch=={tv} diffusers numpy"
        )
        if rc:
            run["install_error"] = True
            dump()
            continue
        rc, out = sh(
            f"{py} {HERE / '_mps_strip_probe.py'} --out {root / ('probe_' + tv + '.json')}"
            + ("" if args.no_big else " --big"),
            timeout = 2400,
        )
        try:
            run["probe"] = json.loads((root / f"probe_{tv}.json").read_text())
        except Exception as e:  # noqa: BLE001
            run["probe_error"] = f"{e}: {out[-1500:]}"
        if run.get("probe", {}).get("info", {}).get("mps_available") is False:
            run["mps_available"] = False
            dump()
            break  # no MPS on this runner: nothing more to learn from other versions
        for name, d in trees.items():
            rc, out = sh(
                f"{py} {HERE / '_mps_strip_decode_check.py'} --backend {d} --device mps",
                timeout = 1800,
            )
            run[f"decode_{name}"] = [
                json.loads(ln) for ln in out.splitlines() if ln.startswith("{")
            ]
        dump()
        shutil.rmtree(venv, ignore_errors = True)
    dump()
    print(
        json.dumps(
            {
                tv: {
                    k: (
                        [
                            (r.get("dtype"), r.get("latent"), r.get("rel_err"), r.get("ok"))
                            for r in v
                        ]
                        if k.startswith("decode_")
                        else None
                    )
                    for k, v in run.items()
                    if k.startswith("decode_")
                }
                for tv, run in res["runs"].items()
            },
            indent = 1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
