import importlib.util, sys
v, how, backend = sys.argv[1:]
known = tuple(map(int, v.split(".")[:2])) >= (3, 7)
if how == "with":
    spec = importlib.util.spec_from_file_location("refused", "/w/refused.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    from triton.runtime import build
    m._use_signed_triton_helper(build)
import importlib
d = importlib.import_module(f"triton.backends.{backend}.driver")
try:
    u = (d.CudaUtils if backend == "nvidia" else d.HIPUtils)()
    got = "loaded"; f = getattr(getattr(u, "launch", None), "__self__", None); f = getattr(f, "__file__", "") or ""
except Exception as e:
    got, f = "no compiler" if "C compiler" in str(e) else repr(e)[:200], ""
want = "loaded" if how == "with" and known else "no compiler"
ok = got == want and (want != "loaded" or "unsloth_triton_helper" in f)
print("PASS" if ok else "FAIL", sys.version.split()[0], "triton", v, backend, how, "helper:", got, f.rsplit("/", 1)[-1], flush=True)
sys.exit(not ok)
