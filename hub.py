"""The part of the Hub's API a load asks, answered from a folder. usage: hub.py ROOT PORT DELAY_S LOG"""
import sys, json, time, hashlib, pathlib, re, urllib.parse, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
root, port, delay, log = pathlib.Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), open(sys.argv[4], "a", buffering=1)
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
repos = {}
for d in root.glob("*/*"):
    files = {str(p.relative_to(d)): (p, p.stat().st_size, digest(p)) for p in sorted(d.rglob("*")) if p.is_file()}
    repos[f"{d.parent.name}/{d.name}"] = (hashlib.sha1(json.dumps([(k, v[2]) for k, v in files.items()]).encode()).hexdigest(), files)
def entry(name, f):
    e = {"type": "file", "path": name, "size": f[1], "oid": f[2][:40]}
    if f[1] > 1e6: e["lfs"] = {"oid": f[2], "sha256": f[2], "size": f[1], "pointerSize": 134}
    return e
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, body=b"", **head):
        if not isinstance(body, bytes): body = json.dumps(body).encode(); head.setdefault("Content_Type", "application/json")
        self.send_response(code); head.setdefault("Content_Length", str(len(body)))
        for k, v in head.items(): self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)
        log.write(json.dumps([round(time.time(), 3), self.command, self.path, code]) + "\n")
    def handle_any(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else b""
        time.sleep(delay); u = urllib.parse.urlsplit(self.path); path = urllib.parse.unquote(u.path); q = urllib.parse.parse_qs(u.query)
        m = re.match(r"^/api/models/([^/]+/[^/]+)(?:/(.*))?$", path)
        if m:
            if m[1] not in repos: return self.send(401, {"error": "Invalid username or password."}, X_Error_Message="Invalid username or password.")
            sha, files = repos[m[1]]; rest = m[2] or ""
            if rest in ("", "revision/main", f"revision/{sha}"):
                sib = [({"rfilename": k, "size": f[1], "blobId": f[2][:40], **({"lfs": entry(k, f)["lfs"]} if f[1] > 1e6 else {})} if "blobs" in q else {"rfilename": k}) for k, f in files.items()]
                return self.send(200, {"_id": sha[:24], "id": m[1], "modelId": m[1], "sha": sha, "private": False, "gated": False, "disabled": False, "tags": [], "downloads": 0, "likes": 0, "pipeline_tag": "text-to-image", "siblings": sib})
            if rest == "auth-check": return self.send(200, {})
            if rest.startswith("paths-info/"):
                ask = json.loads(body) if body[:1] == b"{" else urllib.parse.parse_qs(body.decode()); want = ask.get("paths", [])
                return self.send(200, [entry(k, files[k]) for k in want if k in files])
            if rest.startswith("tree/"): return self.send(200, [entry(k, f) for k, f in files.items()])
            return self.send(404, {"error": "not found"})
        m = re.match(r"^/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", path)
        if m:
            if m[1] not in repos: return self.send(401, b"", X_Error_Message="Invalid username or password.")
            sha, files = repos[m[1]]
            if m[3] not in files: return self.send(404, b"", X_Error_Code="EntryNotFound", X_Repo_Commit=sha)
            p, size, oid = files[m[3]]; head = {"X_Repo_Commit": sha, "ETag": f'"{oid}"', "Accept_Ranges": "bytes", "Content_Type": "application/octet-stream"}
            r = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range") or "")
            a, b = (int(r[1]), min(int(r[2] or size), size - 1)) if r else (0, size - 1)
            if self.command == "HEAD": return self.send(200, b"", **head, Content_Length=str(size))
            with open(p, "rb") as f: f.seek(a); data = f.read(b - a + 1)
            return self.send(206 if r else 200, data, **head, **({"Content_Range": f"bytes {a}-{b}/{size}"} if r else {}))
        self.send(404, {"error": "not found"})
    do_GET = do_HEAD = do_POST = handle_any
print("hub ready", {k: v[0][:8] for k, v in repos.items()}, flush=True); ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
