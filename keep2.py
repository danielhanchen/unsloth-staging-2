# SPDX-License-Identifier: AGPL-3.0-only
"""keep2.py LABEL [make] [offers=VERSION] : with Studio's own Python, on the install of this user: starts Studio, signs in, (make: writes a chat and a setting), reads both back, (offers=: the check for a newer version must offer VERSION; offers=none: nothing), loads a small model, asks one question, stops. Exit 1 = something is wrong."""
import importlib.metadata as M, json, os, subprocess, sys, time, urllib.request
L = sys.argv[1]; WIN = os.name == "nt"; H = os.path.expanduser("~"); U = os.path.join(os.environ.get("UNSLOTH_HOME") or os.path.join(H, ".unsloth"), "studio"); B = "http://127.0.0.1:18949"; TOK = None; PW = "Keep-1228-abcdef"; F = os.path.join(U, "..", "keep.json"); OFF = next((a.split("=")[1] for a in sys.argv if a.startswith("offers=")), None); MAKE = "make" in sys.argv; R = {}; ok = {}
def call(p, body=None, t=60, m=None):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + TOK} if TOK else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(B + p, data=None if body is None else json.dumps(body).encode(), headers=h, method=m), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except Exception as e: return getattr(e, "code", 0), (e.read().decode(errors="replace") if hasattr(e, "read") else repr(e))[:300]
E = next(p for p in ([os.path.join(U, "bin", "unsloth.cmd"), os.path.join(U, "bin", "unsloth.exe")] if WIN else [os.path.join(U, "bin", "unsloth"), os.path.join(U, "unsloth_studio", "bin", "unsloth")]) if os.path.exists(p))
p = subprocess.Popen([E, "studio", "-H", "127.0.0.1", "-p", "18949"], stdout=open(os.path.join(U, "..", "keep_server.log"), "wb"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); t = time.time()
try:
    while time.time() - t < 300 and call("/api/health", t=5)[0] != 200: time.sleep(1)
    if MAKE: o = open(os.path.join(U, "auth", ".bootstrap_password")).read().strip(); TOK = call("/api/auth/login", {"username": "unsloth", "password": o})[1]["access_token"]; call("/api/auth/change-password", {"current_password": o, "new_password": PW}); TOK = None
    s, j = call("/api/auth/login", {"username": "unsloth", "password": PW}); TOK = j["access_token"] if s == 200 else None; ok["own password works"] = s == 200
    if MAKE:
        n = int(time.time() * 1000); call("/api/chat/threads", {"id": "keep-chat", "title": "Chat from before", "modelType": "base", "modelId": "unsloth/Qwen3.5-2B-GGUF", "createdAt": n})
        for i, r, x in ((1, "user", "Remember the number 4711."), (2, "assistant", "I will remember 4711.")): call("/api/chat/threads/keep-chat/messages/k%d" % i, {"id": "k%d" % i, "threadId": "keep-chat", "parentId": None if i == 1 else "k1", "role": r, "content": [{"type": "text", "text": x}], "createdAt": n + i}, m="PUT")
        call("/api/chat/settings", {"rememberParamsPerModel": False}, m="PUT")
    th = call("/api/chat/threads/keep-chat")[1]; ms = call("/api/chat/threads/keep-chat/messages")[1]; st = call("/api/chat/settings")[1]; now = [th.get("title") if isinstance(th, dict) else th, [m["content"][0]["text"] for m in ms["messages"]] if isinstance(ms, dict) and "messages" in ms else str(ms)[:200], st.get("settings", {}).get("rememberParamsPerModel") if isinstance(st, dict) else st]; ok["chat and setting are there"] = now == ["Chat from before", ["Remember the number 4711.", "I will remember 4711."], False]; R["read"] = now
    if OFF:
        for k in range(20):   # the answer is fetched behind the page's back, the first ones may be empty
            s, j = call("/api/studio/update-status", t=60)
            if s == 200 and (j.get("latest_version") or j.get("reason") not in (None, "checking", "pending")): break
            time.sleep(3)
        R["update check"] = j; ok["the check for a newer version answers rightly"] = s == 200 and (bool(j.get("update_available")) and OFF in json.dumps(j) if OFF != "none" else not j.get("update_available"))
    s, j = call("/api/inference/load", {"model_path": "unsloth/Qwen3.5-2B-GGUF", "gguf_variant": "UD-Q4_K_XL", "is_lora": False, "max_seq_length": 4096}, 1500); s2, a = call("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}], "temperature": 0, "max_tokens": 100, "stream": False, "enable_thinking": False}, 600); R["answer"] = a["choices"][0]["message"]["content"] if s2 == 200 else str(j)[:300] + str(a)[:300]; ok["the model answers"] = "Paris" in R["answer"]
finally:
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else: p.terminate()
    try: p.wait(40)
    except Exception: p.kill()
def v(n):
    try: return M.version(n)
    except Exception: return None
c = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available() and bool(torch.ones(3, device='cuda').sum() == 3))"], capture_output=True, text=True); bad = [k for k, x in ok.items() if not x]; print("STATE", "FAIL %s" % bad if bad else "ok", "|", L, "|", {n: v(n) for n in ("unsloth", "unsloth_zoo", "torch", "torchvision", "flash-attn", "opt-einsum")}, "| torch, card:", (c.stdout or c.stderr[-200:]).strip(), "|", json.dumps(R)[:900], flush=True); sys.exit(bool(bad))
