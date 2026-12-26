"""Give the running backend what the reporter had: setup finished, chats, a connected provider, an MCP server. seed.py TOKEN"""
import base64, io, json, random, sys, time, urllib.request
T = sys.argv[1]; B = "http://127.0.0.1:8888"; out = {}
def call(m, p, body=None):
    q = urllib.request.Request(B + p, method=m, data=None if body is None else json.dumps(body).encode(), headers={"Authorization": f"Bearer {T}", "Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(q, timeout=60).read(); ("/chat/" in p) or print(m, p[:70], "ok", len(r)); return json.loads(r or b"null")
    except Exception as e: print(m, p[:70], "FAILED", e, getattr(e, "read", lambda: b"")()[:300]); return None
now = int(time.time() * 1000) - 3600_000
call("PUT", "/api/settings/onboarding", {"pages": ["welcome", "look", "done"], "completed": True})
for t in ("__LOCALID_EmgBWLv", "__LOCALID_qEZOcM5", "__LOCALID_qyjEOjb"):
    call("POST", "/api/chat/threads", {"id": t, "title": f"Chat {t[-4:]}", "modelType": "base", "modelId": "", "createdAt": now, "updatedAt": now}); parent = None
    for i in range(6):
        i_ = f"m{t[-4:]}{i:02d}"; call("PUT", f"/api/chat/threads/{t}/messages/{i_}", {"id": i_, "threadId": t, "parentId": parent, "role": "user" if i % 2 == 0 else "assistant", "content": [{"type": "text", "text": f"Message {i} with **bold** and `code`.\n\n```python\nprint({i})\n```"}], "createdAt": now + i * 1000}); parent = i_
p = call("POST", "/api/providers/", {"provider_type": "openrouter", "display_name": "OpenRouter", "models": ["anthropic/claude-sonnet-4.6", "openai/gpt-5.5", "google/gemini-3.1-pro"], "available_models": ["anthropic/claude-sonnet-4.6", "openai/gpt-5.5", "google/gemini-3.1-pro"]}); out["provider"] = (p or {}).get("id")
call("POST", "/api/mcp/servers/", {"display_name": "Context7", "url": "https://mcp.context7.com/mcp", "is_enabled": True})
call("PUT", "/api/settings/systemone", {"enabled": True})
for n, u in (("Unsloth", "http://127.0.0.1/mcp/studio-tools"), ("Unsloth Docs", "https://unsloth.ai/docs/~gitbook/mcp"), ("Hugging Face", "https://huggingface.co/mcp"), ("Unsloth Decisions", "http://127.0.0.1:8888/mcp/decisions/"), ("My server", "https://example.com/mcp")):
    call("POST", "/api/mcp/servers/", {"display_name": n, "url": u, "is_enabled": True})
for e in ("unity", "godot", "figma", "roblox", "unreal"): call("PUT", f"/api/mcp/servers/builtins/{e}", {"is_enabled": True, "consent": True, "port": None, "project_path": ""})
call("PUT", "/api/mcp/servers/builtins/blender", {"is_enabled": True, "consent": True, "port": 9876, "blender_path": ""})
out["providers"] = {}
for t, name, url, ms in (("custom", "My endpoint", "http://127.0.0.1:9/v1", ["org/some-long-model-name-v2", "tiny", "big-model"]), ("anthropic", "Anthropic", None, ["claude-opus-4-6-20260205-long", "claude-sonnet-4-6"]), ("ollama", "Ollama", "http://127.0.0.1:11434/v1", ["qwen3.5:122b-a10b-instruct-q4", "gemma4:26b"]), ("llama_cpp", "llama.cpp", "http://127.0.0.1:9/v1", ["unsloth/Qwen4-35B-A3B-GGUF"])):
    r = call("POST", "/api/providers/", {"provider_type": t, "display_name": name, "models": ms, "available_models": ms, **({"base_url": url} if url else {})})
    if r: out["providers"][t] = [r["id"], ms[0]]
for i in range(3): call("POST", "/api/chat/projects", {"id": f"proj{i}", "name": f"Project {i}", "createdAt": now, "updatedAt": now})
for i in range(70):
    call("POST", "/api/chat/threads", {"id": f"t{i:03d}", "title": f"An older chat about topic number {i} " + "x" * (i % 40), "modelType": "base", "modelId": "", "createdAt": now - i * 7200_000, "updatedAt": now - i * 7200_000, **({"projectId": f"proj{i % 3}"} if i % 5 == 0 else {})})
    call("PUT", f"/api/chat/threads/t{i:03d}/messages/m{i:03d}", {"id": f"m{i:03d}", "threadId": f"t{i:03d}", "parentId": None, "role": "user", "content": [{"type": "text", "text": "hello"}], "createdAt": now - i * 7200_000})
c = call("GET", "/api/providers/model-catalog"); out["catalog"] = json.dumps(c, separators=(",", ":"), ensure_ascii=False) if c else None; print("catalog size", len(out["catalog"] or ""))
try:
    ms = json.load(urllib.request.urlopen("https://huggingface.co/api/models?author=unsloth&sort=trendingScore&limit=48&full=true", timeout=60))
    row = lambda m: {"id": m["id"], "name": m["id"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0), "updatedAt": m.get("lastModified"), "tags": m.get("tags", [])[:14], "pipelineTag": m.get("pipeline_tag"), "gated": False, "private": False}
    ch = lambda a: {"results": [row(m) for m in a], "fetchedAt": now, "tokenFingerprint": "anon"}
    out["feed"] = json.dumps({"state": {"channels": {"unsloth-trending": ch(ms[:24]), "unsloth-latest": ch(ms[24:48])}, "tokenFingerprint": "anon"}, "version": 1}, separators=(",", ":")); print("feed size", len(out["feed"]))
except Exception as e: print("feed failed", e)
from PIL import Image
im = Image.effect_noise((132, 132), 60).convert("RGB"); f = io.BytesIO(); im.save(f, "JPEG", quality=85); u = "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()
out["profile"] = json.dumps({"state": {"displayName": "Test", "nickname": "Test", "avatarDataUrl": u, "avatarShape": "circle", "showGreetingSloth": True, "greetingStyle": "text", "greetingIcon": "sloth", "greetingIconDataUrl": None, "greetingText": "", "greetingImageDataUrl": None}, "version": 0}, separators=(",", ":")); print("profile size", len(out["profile"]))
json.dump(out, open("out/seed.json", "w"))
