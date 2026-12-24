"""Import every unsloth module on the CUDA path of a machine without a GPU; which ones fail? argv: OUT"""
import json, os, pkgutil, sys, traceback, importlib
import unsloth, unsloth_zoo
from importlib.metadata import version
R = {"ok": 0, "fail": {}, "zoo": version("unsloth_zoo"), "unsloth": unsloth.__file__}
for m in pkgutil.walk_packages(unsloth.__path__, "unsloth.", onerror = lambda n: R["fail"].setdefault(n, "walk")):
    if m.name.endswith("__main__"): continue
    try: importlib.import_module(m.name); R["ok"] += 1
    except BaseException as e: R["fail"][m.name] = f"{type(e).__name__}: {str(e)[:200]} @ {traceback.extract_tb(e.__traceback__)[-1].filename[-60:]}"
json.dump(R, open(sys.argv[1], "w"), indent = 1); print("MODS ok", R["ok"], "fail", len(R["fail"])); print(json.dumps(R["fail"], indent = 1)); sys.stdout.flush(); os._exit(0)
