# SPDX-License-Identifier: AGPL-3.0-only
"""dev_use.py LABEL OUT.json [--tag T] [--version V] [--wheel FILE] [--mlx] [--train] : uses the installed Studio as a person would (standard library only; run it with Studio's own Python): versions, start, sign in, one real model on the card, a text answer, a picture answer.
--mlx: a small model that is not a GGUF (MLX on a Mac). --train: 30 LoRA steps of a 270M model on capitals.jsonl (beside this file), then the trained adapter answers. --speech: the Audio page's speech with a Piper voice and with Kokoro on the card, both heard by whisper. --piper-fails: Studio 0.1.943 on an NVIDIA card, Piper must fail with "unsupported backend op" (the control). --only-speech: no chat model. A watcher stops everything when less than 512 MiB of the graphics memory are free.
UNSLOTH_HOME or ~/.unsloth is the install. Exit 0 = all right."""
import base64, json, os, re, secrets, struct, subprocess, sys, time, urllib.error, urllib.request, zlib
LABEL, OUT = sys.argv[1:3]; TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""; VER = sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else ""; WIN = os.name == "nt"; X = ".exe" if WIN else ""
U = os.environ.get("UNSLOTH_HOME") or os.path.join(os.path.expanduser("~"), ".unsloth"); PORT = int(os.environ.get("CAND_PORT", "18947")); B = "http://127.0.0.1:%d" % PORT; TOK = None; bad = []; R = {}
NOCARD = "--no-card" in sys.argv; REPO, VAR = "unsloth/Qwen3.5-2B-GGUF", "UD-Q4_K_XL"; PWF = os.path.join(U, "cand_password.txt")
def step(n, ok, **k):
    R[n] = {"ok": bool(ok), **k}; ok or bad.append(n); print(LABEL, "PASS" if ok else "FAIL", n, json.dumps(k, default=str, ensure_ascii=True)[:1500], flush=True); json.dump({"bad": bad, "steps": R}, open(OUT, "w"), indent=1, default=str); return ok
def call(path, body=None, t=120, wav=None):
    h = {"Authorization": "Bearer " + TOK} if TOK else {}; raw = None
    if body is not None: raw = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    if wav is not None: raw = wav; h["Content-Type"] = "audio/wav"
    try:
        with urllib.request.urlopen(urllib.request.Request(B + path, data=raw, headers=h), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:800]
    except Exception as e: return 0, repr(e)[:300]
def _patient(call0):   # Hugging Face answers a shared address of test machines with 429 now and then: wait, that is no fault of Unsloth
    import time
    def f(path, *a, **k):
        for n in range(16):
            r = call0(path, *a, **k)
            if path not in ("/api/inference/load", "/api/train/start") or r[0] == 200 or not re.search("429|rate.limit", str(r[1])): return r
            print("  Hugging Face says 429, waiting 60 s (%d)" % (n + 1), flush=True); time.sleep(60)
        return r
    return f
call = _patient(call)
def pdf_bytes(lines):   # the smallest PDF with real text, no library needed
    t = "BT /F1 14 Tf 60 760 Td 20 TL " + " ".join("(%s) Tj T*" % l for l in lines) + " ET"
    o = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>", "<< /Length %d >>\nstream\n%s\nendstream" % (len(t), t), "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    b = "%PDF-1.4\n"; at = []
    for i, x in enumerate(o): at.append(len(b)); b += "%d 0 obj\n%s\nendobj\n" % (i + 1, x)
    n = len(b); return (b + "xref\n0 6\n0000000000 65535 f \n" + "".join("%010d 00000 n \n" % a for a in at) + "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % n).encode()
def upload(path, name, data, t=600):
    k = "----dev" + secrets.token_hex(8); b = ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\nContent-Type: application/pdf\r\n\r\n" % (k, name)).encode() + data + ("\r\n--%s--\r\n" % k).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(B + path, data=b, headers={"Authorization": "Bearer " + (TOK or ""), "Content-Type": "multipart/form-data; boundary=" + k}), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:800]
    except Exception as e: return 0, repr(e)[:300]
def pdf(ask):   # a PDF in a chat, and one in a knowledge base (Studio 2026.12.19 has another PyMuPDF on Linux and macOS)
    d = pdf_bytes(["Report of the winter garden", "The code word of this report is MARMALADE.", "The garden has 47 lemon trees."]); s, j = upload("/api/rag/extract-text", "garden.pdf", d); tx = (j.get("text") or "") if s == 200 else ""
    import importlib.metadata as md
    try: mu = md.version("pymupdf")
    except Exception as e: mu = repr(e)
    s2, a, z = ask("Here is the file garden.pdf:\n\n" + tx + "\n\nWhat is the code word of this report? Answer with one word.") if tx else (0, "", 0)
    step("PDF in a chat", "MARMALADE" in tx and "47" in tx and "MARMALADE" in a.upper(), http=s, pymupdf=mu, text=tx[:300], answer=a[:200], error="none" if s == 200 else str(j)[:500])
    s, k = call("/api/rag/knowledge-bases", {"name": "Garden"}); ok = s == 200; e = str(k)[:500]; row = {}; hit = ""
    if ok:
        s, u = upload("/api/rag/knowledge-bases/%s/documents" % k["id"], "garden.pdf", d); t = time.time(); ok = s == 200; e = str(u)[:500]
        while ok and time.time() - t < 900:
            s, row = call("/api/rag/jobs/" + u["jobId"]); row = row if s == 200 else {"status": str(row)[:300]}
            if row.get("status") in ("completed", "failed", "error", "cancelled", "done", "ready"): break
            time.sleep(2)
        s, x = call("/api/rag/search/explain", {"query": "What is the code word of the garden report?", "kb_id": k["id"], "min_score": 0.0}, t=600); hit = json.dumps(x)[:3000] if s == 200 else str(x)[:300]
    step("PDF in a knowledge base", ok and "MARMALADE" in hit, job={q: row.get(q) for q in ("status", "stage", "error", "numChunks")}, found=hit[:400], error=e)
def picture(ask):   # one picture while the chat model is loaded (DEV_IMAGE=1)
    t = time.time(); s0, c0 = call("/api/inference/status"); s, j = call("/api/inference/images/load", {"model_path": "unsloth/FLUX.2-klein-4B-GGUF", "gguf_filename": "flux-2-klein-4b-Q4_K_M.gguf"}, t=1800); e = str(j)[:500] if s != 200 else "none"; st = {}; td = 0
    while s == 200 and time.time() - t < 1500:
        q, st = call("/api/inference/images/status"); st = st if q == 200 else {}
        if st.get("loaded"): break
        q, lp = call("/api/inference/images/load-progress"); lp = lp if q == 200 else {}; td = time.time() - t if "download" in str(lp.get("phase")) else td   # the last moment it still downloaded
        if lp.get("error"): e = str(lp.get("error"))[:500]; break
        time.sleep(3)
    tl = round(time.time() - t - td); t = time.time(); s2, g = call("/api/inference/images/generate", {"prompt": "a red bicycle in front of a blue door, photo", "width": 512, "height": 512, "steps": 4, "seed": 3407}, t=900) if st.get("loaded") else (0, "not loaded"); tg = round(time.time() - t, 1)
    s3, c1 = call("/api/inference/status"); kept = s3 == 200 and bool(c1.get("active_model"))
    if not kept: call("/api/inference/load", {"model_path": REPO, "gguf_variant": VAR, "is_lora": False, "max_seq_length": 8192}, t=900)   # with PyTorch a 12 GB card holds only one of the two: the chat loads again, as the page does it
    a = ask("What is the capital of France? Answer with one word."); im = (g.get("images") or [{}])[0] if s2 == 200 else {}
    step("a picture while a chat model is loaded", s2 == 200 and im and a[0] == 200 and "Paris" in a[1], load=s, seconds_download=round(td), seconds_load=tl, seconds_picture=tg, picture={k: im.get(k) for k in ("id", "width", "height", "seed", "model") if k in im}, engine=st.get("engine"), chat_model_kept=kept, chat_model_before=(c0 or {}).get("active_model") if s0 == 200 else c0, chat_model_after=(c1 or {}).get("active_model") if s3 == 200 else c1, answer_after=a[1][:120], error=e if e != "none" else (str(g)[:500] if s2 != 200 else "none")); call("/api/inference/images/unload", {})
def out(*c, t=180):
    try: r = subprocess.run(c, capture_output=True, text=True, errors="replace", timeout=t); return (r.stdout + r.stderr).strip()
    except Exception as e: return repr(e)[:200]
def find(*names):
    for r in (U, os.path.join(U, "studio")):
        for n in names:
            p = os.path.join(r, *n.split("/"))
            if os.path.exists(p): return p
def info(d, f):
    p = find(d + "/" + f)
    try: j = json.load(open(p, encoding="utf-8")); return {k: j.get(k) for k in ("release_tag", "asset", "requires_llama_tag", "paired_llama_tag") if j.get(k)}
    except Exception as e: return {"none": repr(e)[:80]}
def png():
    w, h = 480, 240; q = bytearray()
    for y in range(h):
        q.append(0)
        for x in range(w): q += bytes((220, 20, 20) if (x - 120) ** 2 + (y - 120) ** 2 < 6400 else (20, 60, 220) if 290 < x < 430 and 50 < y < 190 else (255, 255, 255))
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(bytes(q), 6)) + c(b"IEND", b"")).decode()
SAY = "The capital of France is Paris. The sun is shining, and the birds are singing in the garden."; SIGN = "unsupported backend op"; CONTROL = "--piper-fails" in sys.argv
def speech():
    import io, wave, array, difflib
    full = os.path.join(U, "audio.cpp", "full"); clips = {}
    try: kind = json.load(open(find("audio.cpp/UNSLOTH_AUDIO_CPP_PREBUILT_INFO.json"), encoding="utf-8")).get("install_kind") or "full"
    except Exception as e: kind = repr(e)[:80]
    for name, repo in (("Piper", "Piper-TTS-GGUF"), ("Kokoro", "Kokoro-82M-GGUF")):
        t = time.time(); m0 = used(); s, j = call("/api/inference/load", {"model_path": "audio-cpp/audio.cpp-gguf/" + repo, "is_lora": False, "max_seq_length": 2048}, t=1800); s0, st = call("/api/inference/status"); T = [round(time.time() - t, 1)]; A = []
        for k in range(2):   # the first request may fetch the full package, the second shows the usual way
            t = time.time(); q, a = call("/api/inference/audio/generate", {"messages": [{"role": "user", "content": SAY}], "persist": False}, t=1800); T.append(round(time.time() - t, 2)); A.append((q, a))
        s1, st = call("/api/inference/status"); m1 = used(); st = st if s1 == 200 else {}; sec = peak = 0
        if A[1][0] == 200:
            w = base64.b64decode(A[1][1]["audio"]["data"]); clips[name] = w; open(OUT + "." + name + ".wav", "wb").write(w)
            if name == "Piper" and A[0][0] == 200: clips["Piper, first request"] = f1 = base64.b64decode(A[0][1]["audio"]["data"]); open(OUT + ".Piper-first.wav", "wb").write(f1)
            with wave.open(io.BytesIO(w)) as f: n = f.getnframes(); sec = round(n / f.getframerate(), 2); d = f.readframes(n); peak = max(map(abs, array.array("h", d[:len(d) // 2 * 2])), default=0) if f.getsampwidth() == 2 else -1
        k = dict(load=s, http=[x[0] for x in A], sound_seconds=sec, loudest=peak, seconds_load_first_second=T, card_MiB=[m0, m1], audio_package=kind, full_package_beside_it=os.path.isdir(full), status={x: st.get(x) for x in ("active_model", "audio_type", "audio_cpp_backend", "audio_device_fallback", "audio_cpu") if x in st}, error=next((str(x[1])[:400] for x in A if x[0] != 200), "none") if s == 200 else str(j)[:400])
        cpu = st.get("audio_cpu") or st.get("audio_device_fallback") or st.get("audio_cpp_backend") == "cpu"; good = (NOCARD or m0 < 0 or m1 - m0 > 100) and s == 200 and [x[0] for x in A] == [200, 200] and sec > 1 and (peak > 500 or peak == -1) and (NOCARD or not cpu)
        if name == "Piper" and CONTROL and kind != "slim": print(LABEL, "NOT TESTED control: the audio package here is", kind, "- only the slim one has the fault", flush=True); step("speech with Piper", good, **k)
        elif name == "Piper" and CONTROL: step("control: Piper fails in this version", s == 200 and any(x[0] == 500 for x in A) and SIGN in k["error"] + open(OUT + ".server.log", encoding="utf-8", errors="replace").read(), **k)
        else: step("speech with " + name, good, **k)
        call("/api/inference/unload", {"model_path": st.get("active_model") or "audio-cpp/audio.cpp-gguf/" + repo})
    W = lambda t: re.findall("[a-z]+", t.lower()); heard = {n: {} for n in clips}   # two sizes, so that one small model does not decide: one of them must get at least 80 % of the words right
    for size in ("tiny", "base"):
        s, st = call("/api/inference/audio/stt/status"); av = s == 200 and st["gguf"]["available"]; call("/api/inference/audio/stt/download", {"model": size, "engine": "gguf"}); t = time.time()
        while av and time.time() - t < 600:
            s, st = call("/api/inference/audio/stt/status")
            if s == 200 and size in st["gguf"]["downloaded_models"]: break
            time.sleep(3)
        for name, w in clips.items():
            t = time.time(); q, a = call(f"/api/inference/audio/transcribe/raw?model={size}&engine=gguf&language=en", t=600, wav=w); x = str(a.get("text", "")) if q == 200 and isinstance(a, dict) else ""; s, st = call("/api/inference/audio/stt/status")
            heard[name][size] = {"words_right": round(difflib.SequenceMatcher(None, W(SAY), W(x), autojunk=False).ratio(), 2), "text": x[:200] or str(a)[:200], "http": q, "seconds": round(time.time() - t, 1), "loaded": st["gguf"].get("loaded_model") if s == 200 else st}
    for name, h in heard.items(): step("whisper hears " + name, all(v["http"] == 200 and v["loaded"] == k for k, v in h.items()) and max(v["words_right"] for v in h.values()) >= 0.8, **h)
    call("/api/inference/audio/stt/unload", {})
    log.flush(); e = [l[:300] for l in open(OUT + ".server.log", encoding="utf-8", errors="replace") if '"level": "error"' in l and not (CONTROL and SIGN in l)]; step("no error in the log after speech", not e, errors=e[:3])
def used():
    v = re.findall(r"^\s*(\d+)", out("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"), re.M); return int(v[0]) if v else -1
def onlog():   # what llama.cpp itself says about the place of the weights, from the newest log of Studio
    import glob
    g = sorted(sum((glob.glob(os.path.join(U, *q, "logs", "llama-server", "llama-*.log")) for q in ((), ("studio",))), []), key=os.path.getmtime)
    return sorted(set(re.findall(r"(\w+) model buffer size\s*=\s*([\d.]+) MiB", open(g[-1], encoding="utf-8", errors="replace").read()))) if g else []
EXE = (find("studio/bin/unsloth.cmd", "bin/unsloth.cmd") if WIN else None) or find("studio/bin/unsloth" + X, "bin/unsloth" + X, "studio/unsloth_studio/%s/unsloth%s" % ("Scripts" if WIN else "bin", X), "unsloth_studio/%s/unsloth%s" % ("Scripts" if WIN else "bin", X))
srv = find("llama.cpp/build/bin/Release/llama-server.exe" if WIN else "llama.cpp/build/bin/llama-server"); m = info("llama.cpp", "UNSLOTH_PREBUILT_INFO.json"); v = out(sys.executable, "-c", "import importlib.metadata as m\nfor p in ('unsloth','unsloth_zoo','torch','transformers'):\n  try: print(p, m.version(p), end='; ')\n  except Exception: print(p, None, end='; ')")
step("versions", EXE and srv and (not TAG or m.get("release_tag") == TAG) and (not VER or "unsloth %s;" % VER in v), packages=v, llama=m, llama_version=(re.search(r"build:? \d+, commit \w+", out(srv, "--version")) or [None])[0] if srv else None, whisper=info("whisper.cpp", "UNSLOTH_WHISPER_PREBUILT_INFO.json"), wanted=TAG, exe=EXE)
import importlib.metadata as md_, re as re_
def pair():   # (fits, core, zoo, what the core asks for)
    n = lambda s: tuple(int(x) for x in re_.findall(r"\d+", s)[:4]); q = next((r for r in md_.requires("unsloth") or () if re_.match(r"unsloth[-_]zoo\s*>=", r) and ";" not in r), None); z = md_.version("unsloth_zoo"); return bool(q) and n(z) >= n(q.split(">=")[1]), md_.version("unsloth"), z, q
step("the installed unsloth_zoo is one this unsloth accepts", pair()[0], pair=pair()[1:])
if "--wheel" in sys.argv:   # two candidates may have the same version number: the installed files must be those of this very wheel
    import hashlib, zipfile, importlib.metadata as md
    w = sys.argv[sys.argv.index("--wheel") + 1]; z = zipfile.ZipFile(w); D = md.distribution("unsloth"); n = [i for i in z.namelist() if i.endswith(".py")]; diff = []
    for i in n:
        try: same = D.locate_file(i).read_bytes() == z.read(i)
        except OSError: same = False
        same or diff.append(i)
    step("the installed files are those of this wheel", len(n) > 500 and not diff, wheel_sha256=hashlib.sha256(open(w, "rb").read()).hexdigest(), files=len(n), different=diff[:8], count=len(diff))
m0 = used(); log = open(OUT + ".server.log", "wb")
START = lambda e: subprocess.Popen([e, "studio", "-H", "127.0.0.1", "-p", str(PORT)], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
try: p = START(EXE); print(LABEL, "started with", EXE, flush=True)
except OSError as e:
    CMD = find("studio/bin/unsloth.cmd", "bin/unsloth.cmd")
    if getattr(e, "winerror", 0) not in (4551, 2) or not CMD: step("Studio starts", False, error=repr(e)[:300], cmd=CMD); print("CAND", LABEL, "FAIL", bad); sys.exit(1)
    p = START(CMD); print(LABEL, "unsloth.exe refused by Smart App Control, started with", CMD, flush=True)   # what the installer itself tells the user to run
t = time.time(); s = 0; j = None; LOW = []
def watch():   # the owner's screen needs graphics memory too: below 512 MiB everything of this test ends
    while p.poll() is None:
        time.sleep(3)
        if not TOK: continue
        s, y = call("/api/system?gpu_max_age=1&probe_lora_precision=false", t=30)
        for d in ((y.get("gpu") or {}).get("devices") or []) if s == 200 else []:
            a, b = d.get("memory_total_gb"), d.get("vram_used_gb")
            if a and b is not None: f = round((a - b) * 1024); LOW and LOW[0] <= f or LOW.__setitem__(slice(None), [f])
        if LOW and LOW[0] < 512: print("STOPPED: only", LOW[0], "MiB of graphics memory free", flush=True); subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if WIN else p.kill(); return
import threading; threading.Thread(target=watch, daemon=True).start()
try:
    while time.time() - t < 600 and p.poll() is None:
        s, j = call("/api/health", t=5)
        if s == 200 and j.get("status") == "healthy": break
        time.sleep(1)
    if step("Studio starts", s == 200, seconds=round(time.time() - t), health=j):
        if os.path.exists(PWF): pw = open(PWF).read()
        else:
            o = open(find("studio/auth/.bootstrap_password", "auth/.bootstrap_password")).read().strip(); pw = "Cand-" + secrets.token_urlsafe(16); TOK = call("/api/auth/login", {"username": "unsloth", "password": o})[1]["access_token"]; call("/api/auth/change-password", {"current_password": o, "new_password": pw}); TOK = None; open(PWF, "w").write(pw)
        s, a = call("/api/auth/login", {"username": "unsloth", "password": pw}); TOK = a["access_token"] if s == 200 else None; step("sign in", TOK)
        try: page = urllib.request.urlopen(B + "/", timeout=60).read().decode(errors="replace")
        except Exception as e: page = repr(e)
        step("web page is there", "<script" in page, bytes=len(page))
        def ask(content, n=400):
            t = time.time(); s, a = call("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n, "stream": False, "enable_thinking": False}, t=900); return s, (a["choices"][0]["message"].get("content") or "") if s == 200 else str(a), round(time.time() - t, 1)
        if "--only-speech" not in sys.argv:
            t = time.time(); s, j = call("/api/inference/load", {"model_path": REPO, "gguf_variant": VAR, "is_lora": False, "max_seq_length": 8192}, t=2400); m1 = used(); s2, st = call("/api/inference/status")
            step("model loads" if NOCARD else "model on the card", s == 200 and (NOCARD or m1 - m0 > 2500 or any(re.match('CUDA|ROCm|Vulkan|MTL|Metal', a) and float(b) > 800 for a, b in onlog())), load=s, weights=onlog(), seconds=round(time.time() - t), card_MiB_before=m0, card_MiB_after=m1, reply=str(j)[:300] if s != 200 else "", status={k: st.get(k) for k in ("active_model", "gguf_variant", "context_length", "gpu_layers", "is_vision")} if s2 == 200 else st)
            s, a, z = ask("What is the capital of France? Answer with one word."); step("text answer", s == 200 and "Paris" in a, answer=a[:300], seconds=z)
            s, a, z = ask([{"type": "text", "text": "Name the two shapes in this picture, each with its colour, from left to right. One short sentence."}, {"type": "image_url", "image_url": {"url": png()}}]); l = a.lower(); step("picture answer", s == 200 and all(w in l for w in ("red", "circle", "blue", "square")), answer=a[:300], seconds=z)
            s, a, z = ask("Write the numbers from 1 to 60, separated by commas, nothing else.", 600); step("longer answer after the picture", s == 200 and "57" in a and "60" in a, answer=a[-80:], seconds=z)
        if LABEL in ("after", "fresh", "card") and "--only-speech" not in sys.argv: pdf(ask)
        if os.environ.get("DEV_IMAGE") and LABEL == "card": picture(ask)
        def small(name, body, on=None):
            t = time.time(); s, j = call("/api/inference/load", {"max_seq_length": 1024, **body}, t=1500); s2, st = call("/api/inference/status"); st = st if s2 == 200 else {}
            s3, a, z = ask("What is the capital of France?", 40); step(name, s == 200 and s3 == 200 and "Paris" in a, answer=a[:200], seconds=round(time.time() - t), status={k: st.get(k) for k in ("active_model", "is_gguf", "is_lora", "engine", "backend", "inference_backend") if k in st}, error=str(j)[:500] if s != 200 else "none"); call("/api/inference/unload", {"model_path": st.get("active_model") or body["model_path"]})
        if "--only-speech" not in sys.argv: call("/api/inference/unload", {"model_path": REPO})
        for w in [x for x in os.environ.get("DEV_ALSO", "").split(",") if x and LABEL in ("fresh", "card")]:   # REPO:VARIANT,... : more models with everything on Auto, one long and one short answer
            r1, v1 = w.split(":"); t = time.time(); s, j = call("/api/inference/load", {"model_path": r1, "gguf_variant": v1, "is_lora": False}, t=3000); s2, st = call("/api/inference/status"); st = st if s2 == 200 else {}; tl = round(time.time() - t)
            s3, a3, z3 = ask("What is the capital of France? Answer with one word.") if s == 200 else (0, "", 0); s4, a4, z4 = ask("Write the numbers from 1 to 60, separated by commas, nothing else.", 600) if s == 200 else (0, "", 0)
            step("also " + v1 + " " + r1.split("/")[1], s == 200 and s3 == 200 and "Paris" in a3 and "57" in a4 and "60" in a4, load=s, seconds=tl, weights=onlog(), answer=a3[:120], longer=a4[-40:], seconds_longer=z4, status={k: st.get(k) for k in ("context_length", "gpu_layers", "is_vision", "speculative_type", "memory_warning")}, error=str(j)[:700] if s != 200 else "none"); call("/api/inference/unload", {"model_path": r1})
        if "--speech" in sys.argv: speech()
        M = "unsloth/gemma-3-270m-it"
        if "--mlx" in sys.argv: small("small model without GGUF (MLX)", {"model_path": M, "is_lora": False, "load_in_4bit": False})
        if "--train" in sys.argv:
            import shutil; up = os.path.join(U, "studio", "assets", "datasets", "uploads"); os.makedirs(up, exist_ok=True); shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capitals.jsonl"), up); t = time.time()
            s, j = call("/api/train/start", {"model_name": M, "training_type": "LoRA/QLoRA", "format_type": "alpaca", "local_datasets": [os.path.join(up, "capitals.jsonl")], "load_in_4bit": False, "max_seq_length": 256, "max_steps": 30, "num_epochs": 0, "batch_size": 4, "gradient_accumulation_steps": 1, "learning_rate": "2e-4", "lora_r": 8, "lora_alpha": 16, "save_steps": 10000, "logging_steps": 1, "random_seed": 3407}, t=900); st = {}; began = False
            while s == 200 and time.time() - t < 1500 and p.poll() is None:
                time.sleep(4); q, st = call("/api/train/status"); st = st if q == 200 else {}; ph = st.get("phase"); began = began or ph not in (None, "idle")
                if began and ph in ("completed", "error", "stopped"): break
            q, m = call("/api/train/metrics"); L = [x for x in ((m or {}).get("loss_history") or []) if isinstance(x, (int, float))] if q == 200 else []; o = (st.get("details") or {}).get("output_dir")
            step("training, 30 steps", st.get("phase") == "completed" and len(L) > 5 and sum(L[-3:]) / 3 < 0.6 * L[0], http=s, phase=st.get("phase"), losses=[round(x, 4) for x in L[:3] + L[-3:]], steps=len(L), seconds=round(time.time() - t), message=str(st.get("message"))[:200], error=(str(st.get("error"))[:900] if s == 200 else str(j)[:900]), output=o)
            if o and st.get("phase") == "completed": small("the trained adapter answers", {"model_path": o, "is_lora": True, "load_in_4bit": False})
            if o and st.get("phase") == "completed":
                import glob; t = time.time(); sv, r = call("/api/export/run", {"op_id": "p19", "load": {"checkpoint_path": o, "load_in_4bit": False, "max_seq_length": 256}, "lora": {"save_directory": "adapter_p19"}}, t=1500); f = [(x, os.path.getsize(x)) for q in [os.path.join(U, "studio", "**", "adapter_p19*"), *re.findall(r"output_path': '([^']+)", str(r).replace("\\\\", "\\"))] for x in glob.glob(os.path.join(q, "**", "adapter*.safetensors"), recursive=True)]
                step("the trained adapter is exported", sv == 200 and r.get("phase") == "success" and f and f[0][1] > 100000, http=sv, files=f[:2], seconds=round(time.time() - t), reply=str(r)[:500])
        print(LABEL, "smallest free graphics memory:", LOW[0] if LOW else "not readable", "MiB", flush=True)
finally:
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else: p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill()
    log.close(); L = open(OUT + ".server.log", encoding="utf-8", errors="replace").read(); K = re.split(r"(?=Traceback \(most recent)", L)[1:]; K = [k for k in K if not (CONTROL and SIGN in k)]; sac = [k for k in K if "Application Control policy" in k[:6000]]; step("no crash in the server log", len(sac) == len(K) and not re.search(r"Segmentation|core dumped|GGML_ASSERT", L), refused_by_Windows_Smart_App_Control=len(sac), Studio_says_blocked=sorted(set(re.findall(r"Smart App Control[^\n]{0,40}?block\w*[^\n]{0,240}", L)))[:6], tail=L[-600:] if bad else "", first=next((k[:1500] for k in K if k not in sac), ""))
EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "merged_check.py")
if "--train" in sys.argv and os.path.exists(EX):   # DPO + merged 16-bit save loaded again, in Studio's Python (extra944.py)
    r = subprocess.run([sys.executable, "-u", EX], capture_output=True, text=True, errors="replace", timeout=2400, cwd=U); o = (r.stdout + "\n" + r.stderr).splitlines(); [print(l[:700], flush=True) for l in o if l.startswith("EXTRA")]
    step("DPO and the merged 16-bit save", r.returncode == 0 and "EXTRA DONE rc 0" in r.stdout, tail=[] if r.returncode == 0 else o[-12:])
print("CAND", LABEL, "FAIL %s" % bad if bad else "PASS", flush=True); sys.exit(bool(bad))
