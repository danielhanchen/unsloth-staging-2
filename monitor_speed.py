# SPDX-License-Identifier: AGPL-3.0-only
"""monitor_speed.py OUT.json gguf|hf ... : the Monitor page in a real browser (Playwright) while one reply is written: the Generation tile must show a number above 0 during the reply, no false 0 in its middle and no spike at its end. gguf = llama.cpp, hf = safetensors (Transformers, on a Mac MLX). Needs the password file of dev_use.py. Its result is information for the release, not a gate."""
import json, os, re, statistics, subprocess, sys, threading, time, urllib.request
OUT = sys.argv[1]; WIN = os.name == "nt"; X = ".exe" if WIN else ""; U = os.environ.get("UNSLOTH_HOME") or os.path.join(os.path.expanduser("~"), ".unsloth"); PORT = 18949; B = f"http://127.0.0.1:{PORT}"; PW = open(os.path.join(U, "cand_password.txt")).read(); TOK = None; bad = []; R = {}
EXE = os.environ.get("CAND_EXE") or next(p for p in (os.path.join(U, "studio", "bin", "unsloth" + X), os.path.join(U, "studio", "unsloth_studio", "Scripts" if WIN else "bin", "unsloth" + X)) if os.path.exists(p))
def req(path, body=None): return urllib.request.Request(B + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + TOK} if TOK else {})})
def call(path, body=None, t=60):
    try:
        with urllib.request.urlopen(req(path, body), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:500]
    except Exception as e: return 0, repr(e)[:300]
def reply(S):
    n = 0; t0 = None
    try:
        with urllib.request.urlopen(req("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper and his dog. At least 500 words."}], "temperature": 0.7, "max_tokens": S["max"], "stream": True, "stream_options": {"include_usage": True}, "enable_thinking": False}), timeout=900) as r:
            for l in r:
                if not l.startswith(b"data: {"): continue
                j = json.loads(l[6:]); c = (j.get("choices") or [{}])[0].get("delta") or {}
                if c.get("content"): n += 1; S["last"] = time.time(); S["first"] = S.get("first") or S["last"]
                if j.get("usage"): S["tokens"] = j["usage"].get("completion_tokens")
                if j.get("error"): S["error"] = str(j["error"])[:400]
    except urllib.error.HTTPError as e: S["error"] = "%s %s" % (e.code, e.read().decode(errors="replace")[:600])
    except Exception as e: S["error"] = repr(e)[:400]
    S["chunks"] = n; S["done"] = time.time()
p = subprocess.Popen([EXE, "studio", "-H", "127.0.0.1", "-p", str(PORT)], stdout=open(OUT + ".server.log", "wb"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); t = time.time()
try:
    while time.time() - t < 300 and call("/api/health", t=5)[0] != 200: time.sleep(1)
    TOK = call("/api/auth/login", {"username": "unsloth", "password": PW})[1]["access_token"]
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        q = pw.chromium.launch(channel=os.environ.get("CAND_CHANNEL") or None).new_page(viewport={"width": 1400, "height": 900}); q.set_default_timeout(60000); q.goto(B, wait_until="domcontentloaded"); q.locator("#password").wait_for(state="visible"); q.wait_for_timeout(1500); q.fill("#password", PW); q.locator('button[type="submit"]').click(); q.locator('textarea[aria-label="Message input"]').wait_for(state="visible")
        for kind in sys.argv[2:]:
            body = {"model_path": "unsloth/Qwen3.5-2B-GGUF", "gguf_variant": "UD-Q4_K_XL", "is_lora": False, "max_seq_length": 4096} if kind == "gguf" else {"model_path": "unsloth/Qwen3-0.6B", "is_lora": False, "load_in_4bit": False, "max_seq_length": 2048}
            for i in range(8):
                s, j = call("/api/inference/load", body, t=1800)
                if s == 200 or not re.search("429|rate.limit", str(j)): break
                time.sleep(60)
            q2, st = call("/api/inference/status"); print("MONITOR loaded", kind, s, json.dumps(j)[:400], flush=True); st = {k: st.get(k) for k in ("active_model", "is_gguf", "engine", "backend", "inference_backend") if k in st} if q2 == 200 else {}
            if s != 200: bad.append(kind); print("MONITOR FAIL", kind, json.dumps({"load": s, "error": str(j)[:400]}), flush=True); continue
            q.goto(B + "/monitor", wait_until="domcontentloaded"); q.locator('button:has-text("Detailed")').first.wait_for(state="visible"); q.wait_for_timeout(6000); S = {"max": 500}; T = threading.Thread(target=reply, args=(S,), daemon=True); T.start(); V = []; shot = False; T_ = time.time()
            while T.is_alive() or time.time() - S["done"] < 14:
                x = q.evaluate("""() => { for (const e of document.querySelectorAll('dl span')) { if (/^Generation( \\(all\\))?$/.test(e.textContent.trim())) { const c = e.parentElement.children; return [c[1].textContent.trim(), c[2] ? c[2].textContent.trim() : ''] } } return null }""")
                V.append((time.time(), *(x or ["no tile", ""]))); q.wait_for_timeout(400)
                if not shot and S.get("first") and time.time() - S["first"] > 4: q.screenshot(path=OUT + f".{kind}.png"); shot = True
                if time.time() - T_ > 600: break
            a, b = S.get("first") or 0, S.get("last") or 0; num = lambda v: float(re.sub(r"[^\d.]", "", v)) if re.match(r"^[\d.,]+", v) else None; dur = max(b - a, 1e-6); true = (S.get("tokens") or S["chunks"]) / dur
            mid = [num(v) for z, v, h in V if a + 3 < z <= b]; end = [num(v) for z, v, h in V if z > b]; m = [v for v in mid if v]; seq = []
            for z, v, h in V:
                if not seq or seq[-1][1:] != [v, h]: seq.append([round(z - a, 1), v, h])
            ok = bool(m) and not any(v == 0 for v in mid) and all(v <= 2.5 * max(true, statistics.median(m)) for v in m + [v for v in end if v]) and 0.4 * true < statistics.median(m) < 2.5 * true
            R[kind] = {"ok": ok, "engine": st, "tokens": S.get("tokens"), "reply_seconds": round(dur, 1), "true_tok_s": round(true, 1), "shown_median": statistics.median(m) if m else None, "zeros_in_the_middle": sum(v == 0 for v in mid), "unknown_in_the_middle": sum(v is None for v in mid), "samples_in_the_middle": len(mid), "highest_after": max([v for v in end if v is not None], default=None), "error": S.get("error"), "seen": seq[:40]}
            ok or bad.append(kind); print("MONITOR", "PASS" if ok else "FAIL", kind, json.dumps(R[kind])[:1800], flush=True); call("/api/inference/unload", {"model_path": st.get("active_model") or body["model_path"]})
except Exception as e: bad.append("run"); print("MONITOR FAIL run", repr(e)[:600], flush=True)
finally:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if WIN else p.terminate(); json.dump(R, open(OUT, "w"), indent=1, default=str)
print("MONITOR SPEED", "FAIL %s" % bad if bad else "PASS")
