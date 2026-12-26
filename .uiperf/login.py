import json, os, urllib.request as u
D=os.environ["D"]; B="http://127.0.0.1:8888"
def call(p, body, tok=None):
    r=u.Request(B+p, data=json.dumps(body).encode(), headers={"Content-Type":"application/json", **({"Authorization":f"Bearer {tok}"} if tok else {})}, method="POST")
    try: return json.loads(u.urlopen(r, timeout=30).read())
    except Exception as e: return {"error": str(e), "body": getattr(e,"read",lambda:b"")()[:200].decode()}
NEW="wk-test-Passw0rd-1"; f=D+"/home/.unsloth/studio/auth/.bootstrap_password"; I=json.load(open(D+"/wk/init.json"))
r={}
if os.path.exists(f):
    old=open(f).read().strip(); r=call("/api/auth/login", {"username":"unsloth","password":old}); print("login", list(r)[:6]); r=call("/api/auth/change-password", {"current_password":old,"new_password":NEW}, r.get("access_token")); print("change", list(r)[:6])
if not r.get("access_token"): r=call("/api/auth/login", {"username":"unsloth","password":NEW}); print("login new", list(r)[:6], r.get("error"), r.get("body"))
if r.get("access_token"): I["unsloth_auth_token"]=r["access_token"]; I["unsloth_auth_refresh_token"]=r.get("refresh_token",""); I.pop("unsloth_auth_session_mark",None); json.dump(I, open(D+"/wk/init.json","w"))
