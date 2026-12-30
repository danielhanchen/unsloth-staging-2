# SPDX-License-Identifier: AGPL-3.0-only
"""repack.py WHEEL NEWVERSION OUTDIR : only for a trial of the test kit: a published wheel again under a higher version number and with the two planned torch lines. Never uploaded anywhere."""
import base64, hashlib, os, re, sys, zipfile
W, V, O = sys.argv[1:4]; old = os.path.basename(W).split("-")[1]; os.makedirs(O, exist_ok=True); out = os.path.join(O, os.path.basename(W).replace("-%s-" % old, "-%s-" % V)); rec = []
with zipfile.ZipFile(W) as z, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as y:
    for i in z.infolist():
        if i.is_dir() or i.filename.endswith(".dist-info/RECORD"): continue
        b = z.read(i); n = i.filename.replace("unsloth-%s.dist-info" % old, "unsloth-%s.dist-info" % V)
        if n.endswith(".dist-info/METADATA"):
            h, s, t = b.decode().partition("\n\n"); l = h.splitlines(); k = [q for q, x in enumerate(l) if re.match(r"Requires-Dist: torch[<>=]", x) and "extra ==" not in x]; assert k, "no torch line"; l[k[0]:k[0] + 1] = ["Requires-Dist: torch<2.17.0,>=2.4.0", 'Requires-Dist: torch[pyyaml]<2.15.0 ; sys_platform == "win32" and platform_machine != "ARM64"']; drop = {x + 1 for x in k[1:]}; l = [x for q, x in enumerate(l) if q not in drop]; b = ("\n".join(l).replace("\nVersion: %s\n" % old, "\nVersion: %s\n" % V) + s + t).encode()
        elif n.endswith("/_version.py") or n.endswith("/version.py"): b = b.replace(old.encode(), V.encode())
        y.writestr(n, b); rec.append("%s,sha256=%s,%d" % (n if "," not in n else '"%s"' % n, base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode(), len(b)))
    r = "unsloth-%s.dist-info/RECORD" % V; y.writestr(r, "\n".join(rec + [r + ",,"]) + "\n")
print(out)
