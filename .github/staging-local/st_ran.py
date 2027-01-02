"""Writes each result at once: a pytest that is cut off or dies leaves no xml, and its failures would be in the log only."""
import json, os, pathlib, sys
import pytest
if "ST_PYTHONPATH" in os.environ:       # only this file needed PYTHONPATH, not what the tests start
    _was = os.environ.pop("ST_PYTHONPATH")
    os.environ.pop("PYTHONPATH", None)
    if _was:
        os.environ["PYTHONPATH"] = _was
        sys.path[1:1] = [p for p in _was.split(os.pathsep) if p not in sys.path]
_f = None if "PYTEST_XDIST_WORKER" in os.environ else open(pathlib.Path(os.environ["RUNNER_TEMP"], "st", os.environ.pop("ST_RAN", "main") + ".ran"), "a", encoding="utf-8")
_all, _called = {}, set()


def _put(*a):
    if _f:
        _f.write(json.dumps(a) + "\n")
        _f.flush()


def _files(ids):
    n = {}
    for i in ids:
        f = i.split("::")[0]
        n[f] = n.get(f, 0) + 1
    if any(n[f] > _all.get(f, 0) for f in n):
        _all.update({f: max(k, _all.get(f, 0)) for f, k in n.items()})
        _put("files", _all)


def pytest_collection_finish(session):
    _files(i.nodeid for i in session.items)
    if sys.platform == "win32":
        # Many tests set sys.platform to another system. A first `import torch` under that name does not find its DLLs, fails,
        # and torch cannot be loaded again in this process: on Dec 30 that made 77 tests of later files red.
        try:
            import torch  # noqa: F401
        except Exception:  # not installed there, or broken: the tests say so themselves
            pass


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    _files(ids)


def _needs_metal(item, exc):
    """Real MLX without a GPU (Linux): *_metal.py files and Metal kernels fail there for that reason alone. Not Zoo's own stand-in for
    MLX (a .py): what fails with that is a finding."""
    mx = sys.modules.get("mlx.core")
    if sys.platform == "darwin" or not str(getattr(mx, "__file__", None)).endswith((".so", ".pyd")) or mx.metal.is_available():
        return False
    return item.path.name.endswith("_metal.py") or any(t in str(exc) for t in ("No Metal back-end", "without gpu backend"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    r = (yield).get_result()
    if r.failed and call.excinfo is not None and _needs_metal(item, call.excinfo.value):
        r.outcome, r.longrepr = "skipped", (str(item.path), (item.location[1] or 0) + 1, "Skipped: needs a Mac with Metal")


def _why(r):
    c = getattr(r.longrepr, "reprcrash", None)
    t = c.message if c else r.longrepr[2] if isinstance(r.longrepr, tuple) else str(r.longrepr or "")
    return (t.strip().splitlines() or [""])[0 if c or isinstance(r.longrepr, tuple) else -1][:300]


def pytest_runtest_logstart(nodeid, location):
    _put("started", nodeid)


def pytest_collectreport(report):
    if report.outcome != "passed":
        _put("collection", report.nodeid, report.outcome, _why(report))


def pytest_runtest_logreport(report):
    if report.outcome != "passed":
        _put("test", report.nodeid, report.outcome, "" if hasattr(report, "wasxfail") else _why(report))
    elif report.when == "call":
        _called.add(report.nodeid)
    elif report.when == "teardown" and report.nodeid in _called:       # killed before this, it has no result
        _called.discard(report.nodeid)
        _put("test", report.nodeid, "passed", "")
