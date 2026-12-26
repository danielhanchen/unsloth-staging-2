"""The search dialog's requests through the whole Studio app (middleware included), against the bare routes. search_server_app.py HOME SRC"""
import cProfile, os, pstats, sys, time
home, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, HF_HOME=home + "/hf"); sys.path[:0] = [src + "/studio/backend", src]
from fastapi.testclient import TestClient
import main
from auth.authentication import get_current_subject
main.app.dependency_overrides[get_current_subject] = lambda: "unsloth"
c = TestClient(main.app, base_url="http://127.0.0.1:8888", client=("127.0.0.1", 5555)); ids = [f"chat-{i}" for i in range(20)]
calls = {"all chats": lambda: c.get("/api/chat/threads?include_archived=true"), "20 chats for search": lambda: c.post("/api/chat/messages:batch", json={"threadIds": ids, "view": "search"}), "library": lambda: c.get("/api/library"), "revision": lambda: c.get("/api/chat/revision"), "status": lambda: c.get("/api/inference/status")}
for name, f in calls.items():
    f(); f(); t = time.process_time(); n = 5
    for _ in range(n): r = f()
    print(f"{name}: {r.status_code} {len(r.content)//1024} KB, {1000*(time.process_time()-t)/n:.0f} ms CPU")
for name in sys.argv[3:]:
    p = cProfile.Profile(); p.enable(); calls[name](); p.disable(); print("\n##", name); pstats.Stats(p).sort_stats("tottime").print_stats(14)
