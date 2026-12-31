"""prt.py HOME WORK : the tests of the pull requests that came in on the last evening, run against the INSTALLED files (the wheel), on every system. prt_tests.tgz (studio/backend/tests of the candidate) lies beside this file. A test file the candidate does not have yet is named, not failed. Run with Studio's Python. ONLY_PRT=regex"""
import os, re, shutil, subprocess, sys, tarfile, tempfile, time, importlib.metadata as m
from pathlib import Path
H, W = Path(sys.argv[1]), Path(sys.argv[2]); W.mkdir(parents=True, exist_ok=True); K = Path(__file__).resolve().parent; bad = []
L = [("#28894 Windows lookup limit", "test_launch_plan_windows_lookup_limit.py"), ("#28908 projector gives way", "test_mmproj_gives_way_to_context.py"), ("#28915 Manual with Auto layers", "test_manual_auto_layers_planned.py"), ("#28895 #28907 start pins", "test_pin_opt_ins.py"), ("#28910 resume without a GPU", "test_training_provenance.py"), ("#28856 LoRA in Create image", "test_generate_image_tool_loras.py"), ("#28856 media files", "test_media_files_not_here.py"), ("#28915 typed options", "test_validate_diffusion_extra_args.py"), ("#28900 training pictures on Mac", "test_mlx_training_worker_config.py"), ("#28898 embedding training", "test_embedding_training_evaluation.py"), ("#28917 Qwen4 prompts, R9700 Vulkan", "test_qwen4_vk_prompts.py")]
Z = K / "prt_late.txt"   # written by mk19.py: every test file of the backend that main changed after 9c933fc782
if Z.is_file(): L += [("late merge", f) for f in Z.read_text().split() if f not in {x[1] for x in L}]
sp = Path(subprocess.run([sys.executable, "-c", "import importlib.util as u; print(u.find_spec('unsloth').submodule_search_locations[0])"], capture_output=True, text=True, cwd=W).stdout.strip()).parent; B = sp / "studio/backend"; T = B / "tests"
if not (B / "core/inference/llama_cpp.py").is_file(): print("NEW FAIL no installed backend at", B); sys.exit(1)
shutil.rmtree(T, ignore_errors=True); tmp = Path(tempfile.mkdtemp(dir=W))
with tarfile.open(K / "prt_tests.tgz") as t: t.extractall(tmp, filter="data")
shutil.move(tmp / "studio/backend/tests", T)
py = os.environ.get("PRT_PIP") or shutil.which("python") or shutil.which("python3"); x = W / "pt"; r = subprocess.run([py, "-m", "pip", "install", "-q", "--no-deps", "--target", str(x), "pytest<9", "pluggy", "iniconfig", "pytest-asyncio<1.3", "pytest-timeout", *(["colorama"] if os.name == "nt" else [])], capture_output=True, text=True); r.returncode and print(r.stderr[-500:])
E = {**os.environ, "PYTHONPATH": str(x), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
print("NEW installed", m.version("unsloth"), "backend", B, flush=True); ran = 0
for n, f in L:
    if not re.search(os.environ.get("ONLY_PRT", "."), f): continue
    if not (T / f).is_file(): print("NEW NOTE", n, f, "is not in this candidate", flush=True); continue
    t = time.time(); r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "--timeout", "600", "-c", os.devnull, "--rootdir", str(B), str(T / f)], cwd=B, env=E, capture_output=True, text=True, encoding="utf-8", errors="replace"); o = r.stdout + r.stderr; (W / (f[:-3] + ".log")).write_text(o, encoding="utf-8")
    last = next((l for l in reversed(o.splitlines()) if re.search(r"\d+ (passed|failed|skipped|error)", l)), "no result line"); c = lambda k: int((re.search(r"(\d+) " + k, last) or [0, 0])[1]); ran += c("passed")
    if r.returncode in (0, 5) and not c("passed"): print("NEW NOTE", n, f, "nothing of it runs on this system:", last.strip("= "), next((l[:200] for l in o.splitlines() if l.startswith("SKIPPED")), ""), flush=True); continue
    ok = r.returncode == 0
    ok or bad.append(f); print("NEW", "PASS" if ok else "FAIL", n, f, last.strip("= "), round(time.time() - t), "s", flush=True)
    if not ok: [print("NEW      ", l[:260]) for l in [l for l in o.splitlines() if re.match(r"(FAILED|ERROR|SKIPPED|E  )", l)][:8]]
shutil.rmtree(T, ignore_errors=True); print("NEW RESULT", "FAIL %s" % bad if bad or not ran else "PASS", ran, "tests", flush=True); sys.exit(bool(bad) or not ran)
