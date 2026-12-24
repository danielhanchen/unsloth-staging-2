import json, sys, glob
for pat in sys.argv[1:]:
    for f in glob.glob(pat, recursive=True):
        r = json.load(open(f)); print("##", f, "|", r["system"], "|", r.get("verdict"), r.get("regressions"))
        for n, p in r["phases"].items():
            pk = p.get("packages", {}); print(" ", n, "install", p.get("install_rc"), "packages", p.get("package_count"), "torch", pk.get("torch"), "| tensorboard", pk.get("tensorboard"), "grpcio", pk.get("grpcio"), "jiwer", pk.get("jiwer"), "dlpack", pk.get("torch-c-dlpack-ext"), "torchcodec", pk.get("torchcodec"), p.get("crash", "")[:300])
            for k, c in p.get("checks", {}).items():
                d = c["detail"]; print("     ", k, "ok" if c["ok"] else "FAILED", (d.get("losses") or d.get("kind") or d.get("rows") or "") if isinstance(d, dict) else str(d)[:(60 if c["ok"] else 500)])
