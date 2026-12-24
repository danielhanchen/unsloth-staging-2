"""Does the native mslk library load with this torch? A plain `import mslk` hides the failure on a machine without a GPU, so load the file itself
and also compare the symbols it needs with the ones the torch libraries export (Linux)."""
import glob, importlib.util, json, os, shutil, subprocess, sys
import torch
root = os.path.dirname(importlib.util.find_spec("mslk").origin); from importlib.metadata import version
R = {"torch": torch.__version__, "mslk": version("mslk"), "files": [os.path.basename(f) for f in glob.glob(root + "/*mslk*") if f.endswith((".so", ".dll", ".pyd"))]}
for f in R["files"]:
    try: torch.ops.load_library(os.path.join(root, f)); R["load " + f] = "ok"
    except Exception as e: R["load " + f] = f"{type(e).__name__}: {e}"[:400]
try: R["ops"] = len([o for o in torch._C._dispatch_get_all_op_names() if o.startswith(("mslk", "fbgemm"))])
except Exception as e: R["ops"] = str(e)[:100]
if sys.platform == "linux" and shutil.which("nm") and R["files"]:
    def syms(p, flag): return {l.split()[-1].split("@")[0] for l in subprocess.run(["nm", "-D", flag, p], capture_output = True, text = True).stdout.splitlines() if l.strip()}
    need = {s for s in syms(os.path.join(root, R["files"][0]), "--undefined-only") if any(k in s for k in ("c10", "2at", "torch", "caffe2"))}
    have = set().union(*(syms(p, "--defined-only") for p in glob.glob(os.path.dirname(torch.__file__) + "/lib/lib*.so*")))
    lack = sorted(need - have); R["torch_symbols_needed"] = len(need); R["missing"] = len(lack); R["missing_first"] = lack[:6]
print("ABI " + json.dumps(R))
