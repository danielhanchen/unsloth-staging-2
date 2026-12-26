"""What GET /api/library costs on the server: three listings of a filled home, the last one by function. library_server.py HOME"""
import cProfile, json, os, pstats, sys, time
home, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_HOME=home, HF_HOME=home + "/hf"); sys.path[:0] = [src + "/studio/backend", src]
from core import library
from storage import library_db
from fastapi.encoders import jsonable_encoder
import routes.library as rl
def once():
    t = time.process_time(); items = library.list_items(); a = time.process_time(); library.disk_usage(); library.unlisted_bytes(items); b = time.process_time(); out = rl._items_for_caller(items, False); c = time.process_time(); enc = jsonable_encoder({"items": out}); d = time.process_time(); s = json.dumps(enc); e = time.process_time()
    print(f"{len(items)} items, CPU ms: list {1000*(a-t):.0f}, disk + unlisted {1000*(b-a):.0f}, for the caller {1000*(c-b):.0f}, encode {1000*(d-c):.0f}, dump {1000*(e-d):.0f}; {len(s)//1024} KB")
for _ in range(4): once()
p = cProfile.Profile(); p.enable(); once(); p.disable(); pstats.Stats(p).sort_stats("tottime").print_stats(22)
