"""Ask VirusTotal to scan files it already has again, by hash; nothing is uploaded. At most 4 calls a minute."""
import datetime, json, os, sys, time, urllib.error, urllib.request
K = os.environ["VT_API_KEY"]; calls = 0; last = 0.0
def call(m, p):
    global calls, last
    for _ in range(10):
        time.sleep(max(0, last + 16 - time.time())); last = time.time(); calls += 1
        try: return json.load(urllib.request.urlopen(urllib.request.Request("https://www.virustotal.com/api/v3" + p, method=m, headers={"x-apikey": K}), timeout=120))
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if e.code not in (429, 503): raise
            print("busy", e.code, flush=True); time.sleep(45)
        except OSError: time.sleep(15)
    raise SystemExit("VirusTotal kept refusing")
T0 = time.time(); todo = []
for a in sys.argv[1:]:
    label, h = a.split("=", 1)
    if call("POST", f"/files/{h}/analyse") is None: print(f"{label}: not on VirusTotal", flush=True)
    else: todo.append((label, h))
while todo and time.time() - T0 < 3000:
    for x in list(todo):
        a = call("GET", f"/files/{x[1]}")["data"]["attributes"]
        if a["last_analysis_date"] < T0 - 60: continue
        r = a["last_analysis_results"]; bad = {k: v["result"] for k, v in r.items() if v["category"] in ("malicious", "suspicious")}
        n = sum(v["category"] in ("malicious", "suspicious", "undetected", "harmless") for v in r.values())
        f = lambda e: bad.get(e) or r.get(e, {}).get("category", "absent")
        print(f"RESULT {x[0]}: {len(bad)}/{n}  Microsoft={f('Microsoft')}  BitDefender={f('BitDefender')}  flagged={bad}  {datetime.datetime.fromtimestamp(a['last_analysis_date'], datetime.timezone.utc):%m-%d %H:%M} UTC", flush=True)
        todo.remove(x)
print("still pending:", [t[0] for t in todo], "calls", calls)
