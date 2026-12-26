"""How often does a page log an error, per build. ro.py DIST ENGINE N PATH"""
import sys,os,json,re,subprocess,time,socket,urllib.request,collections,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
import psutil
dist,eng,n,path=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; home=Path("hu_ro").resolve(); shutil.rmtree(home,ignore_errors=True); (home/"user").mkdir(parents=True); src=Path(os.environ.get("SRC","wt_startup")).resolve()
env={k:v for k,v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET",k) and not re.match("HF_|XDG_|UNSLOTH_",k)}|{"PYTHONPATH":os.pathsep.join([str(src), os.environ.get("EXTRA_PATH", "")]),"UNSLOTH_STUDIO_HOME":str(home),"UNSLOTH_HOME":str(home),"HF_HOME":str(home/"hf"),"HOME":str(home/"user"),"UNSLOTH_DISABLE_STATS":"1","HF_HUB_OFFLINE":"1"}
with socket.socket() as k: k.bind(("127.0.0.1",0)); port=k.getsockname()[1]
base=f"http://127.0.0.1:{port}"; srv=subprocess.Popen([sys.argv[5],str(src/"studio/backend/run.py"),"--port",str(port),"--host","127.0.0.1","--frontend",str(Path(dist).resolve())],env=env,cwd=home,stdout=open(home/"s.log","w"),stderr=subprocess.STDOUT)
def post(p,b,t=None): return json.load(urllib.request.urlopen(urllib.request.Request(base+p,data=json.dumps(b).encode(),headers={"Content-Type":"application/json",**({"Authorization":f"Bearer {t}"} if t else {})}),timeout=60))
try:
    for _ in range(300):
        try: urllib.request.urlopen(base+"/api/health",timeout=5).read(); break
        except Exception: time.sleep(.4)
    p0=(home/"auth/.bootstrap_password").read_text().strip(); t=post("/api/auth/login",{"username":"unsloth","password":p0}); t=post("/api/auth/change-password",{"current_password":p0,"new_password":"idle-check-pass-1"},t["access_token"])
    c=collections.Counter()
    with sync_playwright() as pw:
        for i in range(n):
            br=getattr(pw,eng).launch(); ctx=br.new_context(viewport={"width":1440,"height":900}); ctx.add_init_script("(()=>{const s=%s;for(const k in s)localStorage.setItem(k,s[k])})()"%json.dumps({"unsloth_auth_token":t["access_token"],"unsloth_auth_refresh_token":t["refresh_token"],"unsloth_chat_onboarding_done":"1","unsloth_onboarding_done":"1"}))
            pg=ctx.new_page(); seen=set(); pg.on("pageerror",lambda e: seen.add(str(e)[:90])); pg.goto(base+path); pg.wait_for_timeout(3500); c.update(seen or {"none"}); br.close()
    print(dist.split("/")[-1],eng,path,dict(c))
finally:
    for p in [*psutil.Process(srv.pid).children(recursive=True),psutil.Process(srv.pid)]: p.kill()
