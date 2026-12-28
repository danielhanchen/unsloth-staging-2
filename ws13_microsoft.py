import collections, glob, hashlib, os, time
import vt_scan_files as v
def main():
    key = os.environ["VT_API_KEY"]
    show = lambda t, r: print(t, "Microsoft:", {k: r.get("Microsoft", {}).get(k) for k in ("category", "result", "engine_update")}, dict(collections.Counter(x["category"] for x in r.values())), flush = True)
    for p in sorted(glob.glob("files/*")):
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest(); show(os.path.basename(p) + " first", v.call(key, "GET", f"/files/{sha}")["data"]["attributes"].get("last_analysis_results", {})); time.sleep(20)
        a = v.wait_analysis(key, v.call(key, "POST", f"/files/{sha}/analyse", b"")["data"]["id"], 1500); show(os.path.basename(p) + " again", (a or {}).get("results", {}))
if __name__ == "__main__": main()
