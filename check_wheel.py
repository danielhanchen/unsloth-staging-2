# SPDX-License-Identifier: AGPL-3.0-only
"""check_wheel.py WHEEL [INSTALLER ...] : is this wheel's requirement list readable for every installer that users already have? Exactly one line may count as torch's (the shipped rule, taken out of each INSTALLER, install.sh or install.ps1), it must allow torch 2.14.1, and the Windows x64 limit must be there. Exit 1 = do not upload."""
import json, os, re, shutil, subprocess, sys, tempfile, zipfile
W = sys.argv[1]; bad = []
def say(ok, *x): print("ok  " if ok else "FAIL", *x, flush=True); ok or bad.append(x[0])
with zipfile.ZipFile(W) as z:
    META = z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode("utf-8").split("\n\n")[0]; names = z.namelist()
REQ = [l.split(":", 1)[1].strip() for l in META.splitlines() if l.startswith("Requires-Dist:")]; VER = re.search(r"^Version: (.*)$", META, re.M)[1]
torch = [q for q in REQ if re.match(r"^torch\b(?!v|a|c)", q) and "extra ==" not in q]; print("wheel", os.path.basename(W), "version", VER, "| torch lines:", *torch, sep="\n    ")
plain = [q for q in REQ if re.match(r"^torch\s*[<>=!~(]", q) and "extra ==" not in q]; say(len(plain) == 1, "one line counts as torch's", len(plain)); say(any("win32" in q and "<2.15" in q for q in torch), "Windows x64 stays below torch 2.15"); say(all(";" not in q for q in plain), "that line has no platform condition")
say(VER in os.path.basename(W), "version in the file name"); say("studio/frontend/dist/index.html" in names, "the web pages are in the wheel")
def sh(f):
    s = open(f, encoding="utf-8").read(); a = re.search(r"^import (gzip, )?json, .*urllib\.request$", s[s.index("_pypi_unsloth_admits_torch() {"):], re.M); i = s.index("_pypi_unsloth_admits_torch() {") + a.start(); src = s[i:s.index("\nPY\n", i)]; o = []
    import io, contextlib, urllib.request as u, http.client
    class R(io.BytesIO): headers = {}; info = lambda s: {}
    keep = u.urlopen, sys.argv; u.urlopen = lambda *x, **y: R(json.dumps({"info": {"requires_dist": REQ}}).encode())
    try:
        for w in ("2.14.1", "2.17.0"):
            b = io.StringIO(); sys.argv = ["x", w, "https://x/"] if "want, urls = " in src else ["x", "https://x/", w]
            with contextlib.redirect_stdout(b): exec(src, {"__name__": "x"})
            o.append(b.getvalue().strip())
    finally: u.urlopen, sys.argv = keep; __import__("signal").alarm(0) if hasattr(__import__("signal"), "alarm") else None
    return o
PS = r"""param($File, $Json)
$ast = [System.Management.Automation.Language.Parser]::ParseFile($File, [ref]$null, [ref]$null)
$n = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)); foreach ($k in 'Get-TorchRequirementHere','Test-RequiresDistAdmitsTorch') { $f = $n | Where-Object { $_.Name -eq $k } | Select-Object -First 1; if ($f) { Invoke-Expression $f.Extent.Text } }
$r = @(Get-Content $Json -Raw | ConvertFrom-Json); foreach ($w in '2.14.1','2.17.0') { if (Test-RequiresDistAdmitsTorch -RequiresDist $r -Want $w) { 'yes' } else { 'no' } }"""
for f in sys.argv[2:]:
    if f.endswith(".sh"): o = sh(f)
    else:
        x = shutil.which("pwsh") or shutil.which("powershell"); t = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(f))); open(t + "/c.ps1", "w").write(PS); open(t + "/r.json", "w").write(json.dumps(REQ)); r = subprocess.run([x, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", t + "/c.ps1", os.path.abspath(f), t + "/r.json"], capture_output=True, text=True); shutil.rmtree(t); o = (r.stdout + r.stderr).split()[:8]
    say(o == ["yes", "no"], "installer %s: torch 2.14.1 allowed, 2.17.0 not" % os.path.basename(f), o)
print("WHEEL CHECK", "FAIL %s" % bad if bad else "PASS", VER); sys.exit(bool(bad))
