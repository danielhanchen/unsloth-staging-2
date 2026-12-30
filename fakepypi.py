# SPDX-License-Identifier: AGPL-3.0-only
"""fakepypi.py WHEEL STATE_DIR : on a throwaway test machine, as administrator: a web server that is "pypi.org" for this machine. Everything is passed on from the real pypi.org, only the project unsloth has one more, newest version: WHEEL, with the requirement list out of the wheel itself. So the installer, `unsloth studio update` and the check for a newer version see the wheel exactly as they will see it after the upload.
Writes STATE_DIR/ca.pem (its own certificate authority), bundle.pem (all others + it) and log.txt, then prints READY. The caller adds "127.0.0.1 pypi.org" to the hosts file AFTER that line."""
import hashlib, http.client, http.server, json, os, shutil, socket, ssl, subprocess, sys, threading, time, zipfile
WHEEL, D = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(D, exist_ok=True); NAME = os.path.basename(WHEEL); VER = NAME.split("-")[1]; DATA = open(WHEEL, "rb").read(); SHA = hashlib.sha256(DATA).hexdigest()
with zipfile.ZipFile(WHEEL) as z: META = z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode("utf-8").split("\n\n")[0]
REQ = [l.split(":", 1)[1].strip() for l in META.splitlines() if l.startswith("Requires-Dist:")]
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
        p = self.path.split("?")[0]; mine = "unsloth-%s-" % VER in p or p.rstrip("/") in ("/pypi/unsloth/json", "/pypi/unsloth/%s/json" % VER, "/simple/unsloth")
        with LOCK: LOG.write("%s %s %s %s\n" % (time.strftime("%H:%M:%S"), "MINE" if mine else "real", self.command, self.path))
        url = "https://pypi.org/local/" + NAME
        if p.startswith("/local/") and p.endswith(NAME): return self.send(200, DATA, "application/octet-stream")
        if p.startswith("/pypi/unsloth/") and mine:
            j = json.loads(real("/pypi/unsloth/json", {})[2]); f = {"filename": NAME, "url": url, "digests": {"sha256": SHA}, "packagetype": "bdist_wheel", "requires_python": j["info"].get("requires_python"), "size": len(DATA), "yanked": False}
            j["info"].update(version=VER, requires_dist=REQ); j["urls"] = [f]; j.setdefault("releases", {})[VER] = [f]; return self.send(200, json.dumps(j).encode(), "application/json")
        if p.rstrip("/") == "/simple/unsloth":
            s, h, b = real("/simple/unsloth/", {"Accept": "text/html"}); t = b.decode(); a = '<a href="%s#sha256=%s" data-requires-python="&gt;=3.9">%s</a><br />\n' % (url, SHA, NAME); i = t.rfind("</body>"); return self.send(s, (t[:i] + a + t[i:]).encode(), "text/html; charset=utf-8")
        s, h, b = real(self.path, {k: v for k, v in (("Accept", self.headers.get("Accept")), ("If-None-Match", self.headers.get("If-None-Match"))) if v}); self.send(s, b, h.get("content-type", "application/octet-stream"), {k: h[k] for k in ("etag", "cache-control", "location", "x-pypi-last-serial") if k in h})
    do_HEAD = do_GET
class S(http.server.ThreadingHTTPServer): daemon_threads = True; request_queue_size = 256
s = S(("127.0.0.1", 443), H); c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(os.path.join(D, "leaf.pem"), os.path.join(D, "leaf.key")); s.socket = c.wrap_socket(s.socket, server_side=True, do_handshake_on_connect=False); print("READY", NAME, VER, "real pypi.org is", IP, flush=True); open(os.path.join(D, "ready"), "w").write(VER); s.serve_forever()
