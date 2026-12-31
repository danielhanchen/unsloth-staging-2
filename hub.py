"""hub.py PORT LOG CACHE : stand-in for the Hub: the real answers of huggingface.co, kept in CACHE. GET /_mode?m=normal|slow|e503|e429|silent sets the fault"""
import http.server, json, socketserver, sys, time, urllib.request, urllib.error, hashlib
from pathlib import Path
PORT, LOG, CACHE = int(sys.argv[1]), open(sys.argv[2], "a", buffering=1), Path(sys.argv[3]); CACHE.mkdir(parents=True, exist_ok=True); M = ["normal"]
class NoR(urllib.request.HTTPRedirectHandler):
    def redirect_request(s, *a): return None
op = urllib.request.build_opener(NoR); KEEP = ("content-type", "etag", "x-repo-commit", "x-linked-size", "x-linked-etag", "location", "x-error-code", "x-error-message", "accept-ranges", "link")
def real(m, path, body, ct):
    f = CACHE / hashlib.sha256(f"{m} {path} {body!r}".encode()).hexdigest()
    if f.exists(): j = json.loads(f.read_text()); return j[0], j[1], bytes.fromhex(j[2])
    r = urllib.request.Request("https://huggingface.co" + path, method=m, data=body or None, headers={"user-agent": "standin", **({"content-type": ct} if ct else {})})
    try: x = op.open(r, timeout=30)
    except urllib.error.HTTPError as e: x = e
    b = b"" if m == "HEAD" else x.read(); h = [(k, v) for k, v in x.headers.items() if k.lower() in KEEP]
    if m == "HEAD" and x.headers.get("content-length"): h.append(("Content-Length", x.headers["content-length"]))
    f.write_text(json.dumps([x.status, h, b.hex()])); return x.status, h, b
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def go(s):
        body = s.rfile.read(int(s.headers.get("content-length") or 0))
        if s.path.startswith("/_mode"): M[0] = s.path.partition("m=")[2]; LOG.write(f"MODE {M[0]}\n"); s.send_response(200); s.send_header("Content-Length", "0"); s.end_headers(); return
        m, t = M[0], time.time(); st = "?"
        try:
            if m == "silent": time.sleep(90)
            if m in ("e503", "e429"): st, h, b = int(m[1:]), [("Content-Type", "application/json")] + ([("RateLimit", '"api";r=0;t=200')] if m == "e429" else []), b"{}"
            else:
                st, h, b = real(s.command, s.path, body, s.headers.get("content-type"))
                if m == "slow": time.sleep(max(0, 10 - (time.time() - t)))
            s.send_response(st); [s.send_header(k, v) for k, v in h if k.lower() != "content-length" or s.command == "HEAD"]
            if s.command != "HEAD": s.send_header("Content-Length", str(len(b)))
            elif not any(k.lower() == "content-length" for k, _ in h): s.send_header("Content-Length", "0")
            s.end_headers(); s.command == "HEAD" or s.wfile.write(b)
        except OSError: st = f"{st} (gone)"
        LOG.write(f"{t:.2f} {time.time() - t:5.2f}s {s.command} {s.path[:150]} {st}\n")
    do_GET = do_POST = do_HEAD = go
class T(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    def handle_error(s, *a): pass
T(("127.0.0.1", PORT), H).serve_forever()
