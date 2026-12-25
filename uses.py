"""What the removed packages were for: charts, Whisper, the voice codecs, a recipe engine import. Run with Studio's Python."""
import importlib, importlib.metadata as m, os, subprocess, sys, tempfile
root = sys.argv[1]; sys.path.insert(0, os.path.join(root, "studio", "backend")); os.environ["MPLBACKEND"] = "Agg"; bad = 0
def do(name, f):
    global bad
    try: print("RESULT", name, "OK", f() or "")
    except Exception as e: bad += 1; print("RESULT", name, "FAIL", type(e).__name__, str(e)[:300])
have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in m.distributions()}
print("RESULT packages", len(have), {k: have.get(k) for k in ("inflect", "markdown2", "pystoi", "torch-stoi", "prompt-toolkit", "hf-transfer", "hf-xet", "contourpy", "matplotlib", "torchaudio", "more-itertools", "tabulate", "msgspec", "openai")})
if sys.platform == "win32":  # as Studio starts: its own stand-ins for scipy, scikit-learn and numba
    from utils.subprocess_compat import survive_refused_windows_libraries; survive_refused_windows_libraries()
def charts():
    import matplotlib.pyplot as plt, numpy as np
    fig, ax = plt.subplots(2, 2); ax[0, 0].plot([1, 2, 3]); ax[0, 1].bar([1, 2], [3, 4]); ax[1, 0].imshow(np.eye(4)); ax[1, 1].hist([1, 2, 2]); fig.savefig(os.path.join(tempfile.gettempdir(), "c.png"))
    f = plt.figure(); a = f.add_subplot(projection = "3d"); a.plot_surface(*np.meshgrid(range(3), range(3)), np.eye(3)); f.savefig(os.path.join(tempfile.gettempdir(), "d.png"))
do("charts", charts)
def contour():
    from core.inference import science_packages as s
    code = "import numpy as np, matplotlib.pyplot as plt\nplt.contourf(np.eye(5)); plt.savefig('x.png')"
    why = s.add_what_code_imports(code, tempfile.gettempdir()) if sys.platform == "win32" else None
    r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, cwd = tempfile.gettempdir())
    if r.returncode: raise RuntimeError(f"{why} {r.stderr[-250:]}")
do("contour plot in a chat", contour)
for name in ("whisper", "torchaudio", "snac", "transformers", "trl", "datasets", "data_designer", "huggingface_hub", "hf_xet", "sentence_transformers", "tensorboard"):
    do("import " + name, lambda: importlib.import_module(name) and None)
def download():
    from huggingface_hub import hf_hub_download
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    return os.path.getsize(hf_hub_download("hf-internal-testing/tiny-random-LlamaForCausalLM", "config.json"))
do("download with the old flag", download)
sys.exit(bad > 0)
