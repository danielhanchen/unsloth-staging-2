"""Every torch name both packages use (dotted, imported, hasattr / getattr on a torch module): which ones this torch lacks."""
import ast, importlib, importlib.util, json, os, sys, warnings
warnings.filterwarnings("ignore")
import torch
names = {}
for pkg in ("unsloth", "unsloth_zoo"):
    root = importlib.util.find_spec(pkg).submodule_search_locations[0]
    for d, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith(".py"): continue
            try: tree = ast.parse(open(os.path.join(d, f), encoding = "utf-8").read())
            except Exception: continue
            alias, where = {"torch": "torch"}, os.path.relpath(os.path.join(d, f), os.path.dirname(root))
            def dot(n):
                p = []
                while isinstance(n, ast.Attribute): p.append(n.attr); n = n.value
                return ".".join([alias[n.id]] + p[::-1]) if isinstance(n, ast.Name) and n.id in alias else None
            nodes = list(ast.walk(tree))
            for n in nodes:
                if isinstance(n, ast.Import):
                    for a in n.names:
                        if a.name.split(".")[0] == "torch":
                            names.setdefault(a.name, set()).add(f"{where}:{n.lineno}")
                            if a.asname: alias[a.asname] = a.name
                elif isinstance(n, ast.ImportFrom) and n.module and not n.level and n.module.split(".")[0] == "torch":
                    for a in n.names:
                        names.setdefault(f"{n.module}.{a.name}", set()).add(f"{where}:{n.lineno}")
                        alias[a.asname or a.name] = f"{n.module}.{a.name}"
            for n in nodes:
                k = None
                if isinstance(n, ast.Attribute): k = dot(n)
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("hasattr", "getattr", "setattr") and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                    b = dot(n.args[0]) or (alias.get(n.args[0].id) if isinstance(n.args[0], ast.Name) else None)
                    if b: k = f"{b}.{n.args[1].value}"
                if k: names.setdefault(k, set()).add(f"{where}:{n.lineno}")
def ok(k):
    p, o = k.split("."), torch
    for i, a in enumerate(p[1:], 1):
        try: o = getattr(o, a)
        except Exception:
            try: o = importlib.import_module(".".join(p[:i + 1]))
            except BaseException: return False
    return True
miss = {k: sorted(v)[:6] for k, v in sorted(names.items()) if not ok(k)}
json.dump({"torch": torch.__version__, "names": len(names), "missing": miss}, open(sys.argv[1], "w"), indent = 1)
print(torch.__version__, len(names), "names,", len(miss), "missing")
