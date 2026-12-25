
import json, os, re
F = open(os.environ["STG_RES"], "a", encoding="utf-8")
KEY = re.compile(r"fall(?:s|ing|en)?[ -]?back|skipp|disabl|unsupport|not support|incompatib|fail(?:ed|ure) to|could ?n.t|could not|deprecat|ignor(?:ed|ing)|no longer|not appl", re.I)
def put(*a):
    F.write(json.dumps(a) + "\n"); F.flush()
def text(r):
    got = str(getattr(r, "longreprtext", "") or r.longrepr or "")
    return got if len(got) < 2600 else got[:600] + "\n...\n" + got[-2000:]
def pytest_runtest_logreport(report):
    r = report
    if hasattr(r, "wasxfail"):
        k = "xfail" if r.skipped else "xpass"
    elif r.failed:
        k = "failed"
    elif r.skipped:
        k = "skipped"
    elif r.when == "call":
        k = "passed"
    else:
        k = None
    if k:
        why = (r.longrepr[2] if isinstance(r.longrepr, tuple) else text(r)) if k in ("failed", "skipped") else ""
        put("t", r.nodeid, k, r.when, why, round(r.duration, 2))
    if r.when == "teardown":
        seen = {re.sub(r"0x[0-9a-f]+|\d+", "N", x.strip())[:220] for _, c in r.sections for x in c.splitlines() if KEY.search(x)}
        for x in sorted(seen)[:30]:
            put("l", r.nodeid, x)
def pytest_collectreport(report):
    if report.failed or report.skipped:
        why = report.longrepr[2] if isinstance(report.longrepr, tuple) else text(report)
        put("t", report.nodeid, "failed" if report.failed else "skipped", "collect", why, 0)
def pytest_warning_recorded(warning_message, nodeid):
    x = f"{warning_message.category.__name__}: {warning_message.message}"
    put("l", nodeid, re.sub(r"0x[0-9a-f]+|\d+", "N", x.split("\n")[0])[:220])
def pytest_deselected(items):
    for i in items:
        put("d", i.nodeid)
def pytest_sessionfinish(session, exitstatus):
    put("end", int(exitstatus))
