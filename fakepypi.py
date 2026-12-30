# SPDX-License-Identifier: AGPL-3.0-only
"""fakepypi.py WHEEL STATE_DIR : on a throwaway test machine, as administrator: a web server that is "pypi.org" for this machine. Everything is passed on from the real pypi.org, only the project unsloth has one more, newest version: WHEEL, with the requirement list out of the wheel itself. So the installer, `unsloth studio update` and the check for a newer version see the wheel exactly as they will see it after the upload.
Writes STATE_DIR/ca.pem (its own certificate authority), bundle.pem (all others + it) and log.txt, then prints READY. The caller adds "127.0.0.1 pypi.org" to the hosts file AFTER that line."""
import hashlib, http.client, http.server, json, os, shutil, socket, ssl, subprocess, sys, threading, time, zipfile
D = os.path.abspath(sys.argv[2]); os.makedirs(D, exist_ok=True)
class W:   # one wheel; the folder of WHEEL may hold a new unsloth_zoo beside it
    def __init__(s, p):
        s.name = os.path.basename(p); s.project = s.name.split("-")[0].replace("_", "-"); s.ver = s.name.split("-")[1]; s.data = open(p, "rb").read(); s.sha = hashlib.sha256(s.data).hexdigest()
        with zipfile.ZipFile(p) as z: m = z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode("utf-8").split("\n\n")[0]
        s.req = [l.split(":", 1)[1].strip() for l in m.splitlines() if l.startswith("Requires-Dist:")]
WHEEL = os.path.abspath(sys.argv[1]); P = {w.project: w for w in [W(WHEEL)] + [W(os.path.join(os.path.dirname(WHEEL), f)) for f in sorted(os.listdir(os.path.dirname(WHEEL))) if f.startswith("unsloth_zoo-") and f.endswith(".whl")]}; NAME, VER = P["unsloth"].name, P["unsloth"].ver
IP = socket.getaddrinfo("pypi.org", 443, socket.AF_INET)[0][4][0]; assert not IP.startswith("127."), "pypi.org is already this machine"
SSL = shutil.which("openssl") or r"C:\Program Files\Git\usr\bin\openssl.exe"; OUTER = ssl.create_default_context(); LOG = open(os.path.join(D, "log.txt"), "a", buffering=1); LOCK = threading.Lock()
def run(*c): r = subprocess.run([SSL, *c], capture_output=True, text=True, cwd=D); assert r.returncode == 0, r.stderr
open(os.path.join(D, "leaf.ext"), "w").write("subjectAltName=DNS:pypi.org\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n"); open(os.path.join(D, "ca.cnf"), "w").write("[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN=test machine only\n[v3]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\nsubjectKeyIdentifier=hash\n")
run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "3", "-config", "ca.cnf"); run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "leaf.key", "-out", "leaf.csr", "-subj", "/CN=pypi.org", "-config", "ca.cnf"); run("x509", "-req", "-in", "leaf.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial", "-out", "leaf.pem", "-days", "3", "-extfile", "leaf.ext")
base = next((p for p in ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem", r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt", r"C:\Program Files\Git\usr\ssl\certs\ca-bundle.crt") if os.path.exists(p)), None); open(os.path.join(D, "bundle.pem"), "w", encoding="utf-8").write((open(base, encoding="utf-8", errors="replace").read() if base else "") + "\n" + open(os.path.join(D, "ca.pem")).read())
class Real(http.client.HTTPSConnection):
    def connect(self): self.sock = OUTER.wrap_socket(socket.create_connection((IP, 443), 30), server_hostname="pypi.org")
def real(path, head):
    for k in range(4):
        try: c = Real("pypi.org", timeout=60); c.request("GET", path, headers={"Host": "pypi.org", "User-Agent": "unsloth-test", **head}); r = c.getresponse(); b = r.read(); c.close(); return r.status, dict((a.lower(), v) for a, v in r.getheaders()), b
        except OSError as e: err = e; time.sleep(2)
    return 502, {}, repr(err).encode()
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, body, kind, extra=None):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); [self.send_header(k, v) for k, v in (extra or {}).items()]; self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)
    def do_GET(self):
        p = self.path.split("?")[0]; w = next((w for w in P.values() if p.endswith(w.name) or p.rstrip("/").replace("_", "-") in ("/pypi/%s/json" % w.project, "/pypi/%s/%s/json" % (w.project, w.ver), "/simple/%s" % w.project)), None); mine = w is not None
        with LOCK: LOG.write("%s %s %s %s\n" % (time.strftime("%H:%M:%S"), "MINE" if mine else "real", self.command, self.path))
        url = "https://pypi.org/local/" + w.name if w else ""
        if p.startswith("/local/") and mine: return self.send(200, w.data, "application/octet-stream")
        if p.startswith("/pypi/") and mine:
            j = json.loads(real("/pypi/%s/json" % w.project, {})[2]); f = {"filename": w.name, "url": url, "digests": {"sha256": w.sha}, "packagetype": "bdist_wheel", "requires_python": j["info"].get("requires_python"), "size": len(w.data), "yanked": False}
            j["info"].update(version=w.ver, requires_dist=w.req); j["urls"] = [f]; j.setdefault("releases", {})[w.ver] = [f]; return self.send(200, json.dumps(j).encode(), "application/json")
        if p.startswith("/simple/") and mine:
            s, h, b = real("/simple/%s/" % w.project, {"Accept": "text/html"}); t = b.decode(); a = '<a href="%s#sha256=%s" data-requires-python="&gt;=3.9">%s</a><br />\n' % (url, w.sha, w.name); i = t.rfind("</body>"); return self.send(s, (t[:i] + a + t[i:]).encode(), "text/html; charset=utf-8")
        s, h, b = real(self.path, {k: v for k, v in (("Accept", self.headers.get("Accept")), ("If-None-Match", self.headers.get("If-None-Match"))) if v}); self.send(s, b, h.get("content-type", "application/octet-stream"), {k: h[k] for k in ("etag", "cache-control", "location", "x-pypi-last-serial") if k in h})
    do_HEAD = do_GET
class S(http.server.ThreadingHTTPServer): daemon_threads = True; request_queue_size = 256
s = S(("127.0.0.1", 443), H); c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(os.path.join(D, "leaf.pem"), os.path.join(D, "leaf.key")); s.socket = c.wrap_socket(s.socket, server_side=True, do_handshake_on_connect=False); print("READY", *[w.name for w in P.values()], "real pypi.org is", IP, flush=True); open(os.path.join(D, "ready"), "w").write(VER); s.serve_forever()
