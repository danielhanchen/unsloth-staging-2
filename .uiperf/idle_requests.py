"""CPU per call of the requests an open, idle page sends, through the whole Studio app. idle_requests.py HOME SRC"""
import os, sys, time, logging
home, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(home, exist_ok=True)
for k in list(os.environ):
    if k.startswith(("HF_", "HUGGINGFACE", "XDG_")): del os.environ[k]
os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, HF_HOME=home + "/hf", HOME=home + "/user", UNSLOTH_DISABLE_STATS="1", HF_HUB_OFFLINE="1"); sys.path[:0] = [src + "/studio/backend", src]
from fastapi.testclient import TestClient
import main
from auth.authentication import get_current_subject
import auth.authentication as au
for n in dir(au):
    f = getattr(au, n)
    if callable(f) and n.startswith("get_current_subject"): main.app.dependency_overrides[f] = lambda: "unsloth"
c = TestClient(main.app, base_url="http://127.0.0.1:8888", client=("127.0.0.1", 5555)); out = []
for path in ("/api/engines", "/api/health", "/api/inference/monitor", "/api/inference/status", "/api/chat/revision", "/api/export/status", "/api/chat/sidebar-sections", "/api/chat/pins", "/api/inference/images/status", "/api/inference/video/status", "/api/system", "/api/chat/projects", "/api/settings/upload-limit"):
    t = []
    for _ in range(6): a = time.process_time(); r = c.get(path); t.append(round(1000 * (time.process_time() - a), 1))
    out.append(f"{path:34} {r.status_code}  first {t[0]:8} ms   then {sorted(t[1:])[2]:7} ms   {len(r.content)} bytes")
print("\n".join(out))
if "--prof" in sys.argv:
    import cProfile, pstats; p = cProfile.Profile(); p.enable(); c.get("/api/engines"); p.disable(); pstats.Stats(p).sort_stats("cumtime").print_stats(28)
