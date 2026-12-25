"""Read what VirusTotal has stored for these hashes: nothing is uploaded or scanned. At most 2 calls a minute."""
import datetime, json, os, sys, time, urllib.error, urllib.request
K = os.environ["VT_API_KEY"]
if os.environ.get("AGAIN"):  # ask for a new scan of the stored files first, then read after it
    for a in sys.argv[1:]:
        label, h = a.split("=", 1)
        try: urllib.request.urlopen(urllib.request.Request(f"https://www.virustotal.com/api/v3/files/{h}/analyse", method="POST", headers={"x-apikey": K}), timeout=120); print("asked", label, flush=True)
        except urllib.error.HTTPError as e: print("not asked", label, e.code, flush=True)
        time.sleep(31)
    time.sleep(600)
when = lambda t: f"{datetime.datetime.fromtimestamp(t, datetime.timezone.utc):%m-%d %H:%M} UTC" if t else "never"
for i, a in enumerate(sys.argv[1:]):
    label, h = a.split("=", 1)
    for _ in range(8):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://www.virustotal.com/api/v3/files/{h}", headers={"x-apikey": K}), timeout=120))["data"]["attributes"]; break
        except urllib.error.HTTPError as e:
            if e.code == 404: d = None; break
            time.sleep(45)
    if d is None: print(f"RESULT {label}: not on VirusTotal", flush=True)
    else:
        r = d["last_analysis_results"]; bad = {k: v["result"] for k, v in r.items() if v["category"] in ("malicious", "suspicious")}
        n = sum(v["category"] in ("malicious", "suspicious", "undetected", "harmless") for v in r.values()); f = lambda e: bad.get(e) or r.get(e, {}).get("category", "absent")
        print(f"RESULT {label}: {len(bad)}/{n}  Microsoft={f('Microsoft')}  BitDefender={f('BitDefender')}  flagged={bad}  scanned {when(d['last_analysis_date'])}", flush=True)
    time.sleep(31)
