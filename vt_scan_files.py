"""Scan local files on VirusTotal and print every engine that flags them, plus the watched vendors.

Usage: VT_API_KEY=... python scripts/vt_scan_files.py LABEL=PATH [LABEL=PATH ...] [--wait 900]
A file VirusTotal already knows is looked up by SHA-256; an unknown one is uploaded (a public act:
use this only for files that are already public). The key is read from the environment only.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
import uuid

API = "https://www.virustotal.com/api/v3"
WATCH = ("bitdefender", "skyhigh", "mcafee", "trellix", "microsoft", "eset", "kaspersky", "crowdstrike")


def call(key, method, path, body = None, ctype = None):
    headers = {"x-apikey": key}
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(API + path, data = body, method = method, headers = headers)
    with urllib.request.urlopen(req, timeout = 300) as r:
        return json.load(r)


def upload(key, path):
    boundary = uuid.uuid4().hex
    data = open(path, "rb").read()
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    ctype = f"multipart/form-data; boundary={boundary}"
    if len(body) < 32e6:
        return call(key, "POST", "/files", body, ctype)["data"]["id"]
    big = urllib.request.Request(call(key, "GET", "/files/upload_url")["data"], data = body, method = "POST", headers = {"x-apikey": key, "Content-Type": ctype})
    with urllib.request.urlopen(big, timeout = 600) as r:
        return json.load(r)["data"]["id"]


def wait_analysis(key, analysis_id, wait):
    end = time.time() + wait
    while time.time() < end:
        a = call(key, "GET", f"/analyses/{analysis_id}")["data"]["attributes"]
        if a.get("status") == "completed":
            return a
        time.sleep(31)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs = "+")
    ap.add_argument("--wait", type = int, default = 900)
    ap.add_argument("--again", action = "store_true", help = "analyse a known file again")
    args = ap.parse_args()
    key = os.environ["VT_API_KEY"]
    for spec in args.files:
        label, path = spec.split("=", 1)
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        source = "known"
        try:
            attrs = call(key, "GET", f"/files/{sha}")["data"]["attributes"]
            results, stats = attrs.get("last_analysis_results", {}), attrs.get("last_analysis_stats", {})
            if args.again:
                old = sorted(f"{n}={r.get('result')}" for n, r in results.items() if r.get("category") in ("malicious", "suspicious"))
                a = wait_analysis(key, call(key, "POST", f"/files/{sha}/analyse", b"")["data"]["id"], args.wait)
                if a is not None:
                    source, results, stats = f"analysed again, before: {old}", a.get("results", {}), a.get("stats", {})
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            source = "uploaded"
            a = wait_analysis(key, upload(key, path), args.wait)
            if a is None:
                print(f"{label}: {sha[:16]} analysis did not finish in {args.wait}s")
                continue
            results, stats = a.get("results", {}), a.get("stats", {})
        flagged = sorted(f"{n}={r.get('result')}" for n, r in results.items() if r.get("category") in ("malicious", "suspicious"))
        watched = {n: (r.get("category"), r.get("result")) for n, r in results.items() if n.lower().startswith(WATCH)}
        bd = {n: v for n, v in watched.items() if n.lower().startswith("bitdefender")}
        print(f"{label}: sha256 {sha} ({source}) malicious={stats.get('malicious')} suspicious={stats.get('suspicious')} "
              f"undetected={stats.get('undetected')} bitdefender={bd or 'not in this scan'}")
        for f in flagged:
            print(f"    flagged: {f}")


if __name__ == "__main__":
    main()
