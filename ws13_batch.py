import collections, glob, hashlib, os, time, urllib.error
import vt_scan_files as v
def main():
    key = os.environ["VT_API_KEY"]
    for p in sorted(glob.glob("files/*")):
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest(); how = "known"
        try: r = v.call(key, "GET", f"/files/{sha}")["data"]["attributes"].get("last_analysis_results", {})
        except urllib.error.HTTPError as e:
            if e.code != 404: raise
            r = None
        if not r or r.get("Microsoft", {}).get("category") not in ("undetected", "malicious"):
            time.sleep(16); a = v.wait_analysis(key, v.upload(key, p), 900); r = (a or {}).get("results", {}); how = "uploaded"
        ms = r.get("Microsoft", {}); others = sorted(f"{n}={x.get('result')}" for n, x in r.items() if x.get("category") in ("malicious", "suspicious") and n != "Microsoft")
        print("RESULT", os.path.basename(p), how, "| Microsoft:", ms.get("category"), ms.get("result"), "| others:", others or "none", "|", dict(collections.Counter(x["category"] for x in r.values())), flush = True); time.sleep(16)
if __name__ == "__main__": main()
