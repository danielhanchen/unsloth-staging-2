"""What the requests of the search dialog cost on the server, through the real app routes. search_server.py HOME SRC"""
import cProfile, os, pstats, sys, time
home, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, HF_HOME=home + "/hf"); sys.path[:0] = [src + "/studio/backend", src]
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routes import chat_history as ch, library as lib
from auth.authentication import get_current_subject, authenticated_via_api_key
app = FastAPI(); app.include_router(ch.router, prefix="/api/chat"); app.include_router(lib.router, prefix="/api/library"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
c = TestClient(app); ids = [f"chat-{i}" for i in range(20)]
calls = {"all chats": lambda: c.get("/api/chat/threads?include_archived=true"), "20 chats for search": lambda: c.post("/api/chat/messages:batch", json={"threadIds": ids, "view": "search"}), "revision": lambda: c.get("/api/chat/revision")}
for name, f in calls.items():
    f(); t = time.process_time(); n = 5
    for _ in range(n): r = f()
    print(f"{name}: {r.status_code} {len(r.content)//1024} KB, {1000*(time.process_time()-t)/n:.0f} ms CPU")
for name in ("all chats", "20 chats for search"):
    p = cProfile.Profile(); p.enable(); calls[name](); p.disable(); print("\n##", name); pstats.Stats(p).sort_stats("tottime").print_stats(12)
