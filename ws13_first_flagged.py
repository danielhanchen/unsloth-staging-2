"""Which version of install.sh is the first that is flagged: known files are looked up, the rest halved."""
import glob, hashlib, os, time, urllib.error
import vt_scan_files as v
def main():
    key = os.environ["VT_API_KEY"]; files = sorted(glob.glob("files/*")); seen = {}
    def ask(i):
        if i in seen: return seen[i]
        p = files[i]; sha = hashlib.sha256(open(p, "rb").read()).hexdigest(); how = "known"
        try: r = v.call(key, "GET", f"/files/{sha}")["data"]["attributes"].get("last_analysis_results", {})
        except urllib.error.HTTPError as e:
            if e.code != 404: raise
            r = None
        if not r: time.sleep(16); a = v.wait_analysis(key, v.upload(key, p), 900); r = (a or {}).get("results", {}); how = "uploaded"
        bad = sorted(f"{n}={x.get('result')}" for n, x in r.items() if x.get("category") in ("malicious", "suspicious"))
        print(os.path.basename(p), how, len(r), "engines, flagged:", bad or "none", flush = True); time.sleep(16); seen[i] = bool(bad); return seen[i]
    lo, hi = 0, len(files) - 1; a, b = ask(lo), ask(hi)
    if a or not b: print("NO SIMPLE SPLIT: oldest flagged", a, "newest flagged", b); return
    while hi - lo > 1:
        m = (lo + hi) // 2
        if ask(m): hi = m
        else: lo = m
    print("FIRST FLAGGED:", os.path.basename(files[hi]), "last clean:", os.path.basename(files[lo]))
if __name__ == "__main__": main()
