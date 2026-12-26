
import json, os, sys
import pytest
_f = None if "PYTEST_XDIST_WORKER" in os.environ else open(os.path.join(os.environ["STG_OUT"], "ran.jsonl"), "a", encoding="utf-8")
_all = {}
def _put(*a):
    if _f:
        _f.write(json.dumps(a) + "\n"); _f.flush()
def _files(ids):
    n = {}
    for i in ids:
        n[i.split("::")[0]] = n.get(i.split("::")[0], 0) + 1
    if any(k > _all.get(f, 0) for f, k in n.items()):
        _all.update({f: max(k, _all.get(f, 0)) for f, k in n.items()})
        _put("files", _all)
def pytest_collection_finish(session):
    _files(i.nodeid for i in session.items)
@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    _files(ids)
def _why(r):
    if hasattr(r, "wasxfail"):
        return ""
    c = getattr(r.longrepr, "reprcrash", None)
    t = c.message if c else r.longrepr[2] if isinstance(r.longrepr, tuple) else str(r.longrepr or "")
    return (t.strip().splitlines() or [""])[0 if c or isinstance(r.longrepr, tuple) else -1][:200]
def pytest_collectreport(report):
    if report.outcome != "passed":
        _put(report.nodeid, report.outcome, _why(report))
def pytest_runtest_logreport(report):
    if report.outcome != "passed" or report.when == "call":
        _put(report.nodeid, report.outcome, _why(report) if report.outcome != "passed" else "")
def pytest_sessionfinish(session):
    got = {n: str(getattr(sys.modules.get(n), "__file__", None) or "") for n in ("unsloth", "unsloth_zoo")}
    with open(os.path.join(os.environ["STG_OUT"], f"modules-{os.getpid()}.json"), "w") as f:
        json.dump(got, f)
