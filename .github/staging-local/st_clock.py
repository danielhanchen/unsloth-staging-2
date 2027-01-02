"""Ends pytest between two tests before the job's limit, so that what ran keeps its results, and writes how far each file came.
Of a file that is split it keeps the tests of this job's pieces."""
import json, os, pathlib, signal, sys, threading, time, zlib, _thread
_wall = time.time      # bound now: a test that moves the clock by a week (test_sd_cpp_refused_build) ended the run as "out of time"
_st = pathlib.Path(os.environ["RUNNER_TEMP"], "st")
_end = int((_st / "job.begin").read_text()) + 60 * 43
if "ST_PYTHONPATH" in os.environ:       # as in st_ran, whichever is loaded first
    _was = os.environ.pop("ST_PYTHONPATH")
    os.environ.pop("PYTHONPATH", None)
    if _was:
        os.environ["PYTHONPATH"] = _was
        sys.path[1:1] = [p for p in _was.split(os.pathsep) if p not in sys.path]
_all, _done, _s, _now, _had = {}, {}, {}, [], set()
_cut = pathlib.Path(__file__).with_name(os.environ.pop("ST_CUT", "") or "none")
_cut = json.loads(_cut.read_text(encoding="utf-8")) if _cut.is_file() else {}      # {file: [number of pieces, [the pieces of this job]]}


def _mine(nodeid):
    """By a hash of the test's own id, not by its place in the file: a test that only one side has then moves no other test to another job,
    and both sides run the same tests under the same conditions. crc32 is the same on every system and in every process."""
    f, _, name = nodeid.partition("::")
    k, mine = _cut.get(f.removeprefix("studio/backend/"), (1, [0]))
    return zlib.crc32(name.encode("utf-8", "replace")) % k in mine


def pytest_collection_modifyitems(config, items):
    _had.update(i.nodeid.split("::")[0] for i in items)
    drop = [i for i in items if not _mine(i.nodeid)]
    if drop:
        items[:] = [i for i in items if _mine(i.nodeid)]
        config.hook.pytest_deselected(items=drop)


def pytest_collection_finish(session):
    for i in session.items:
        f = i.nodeid.split("::")[0]
        _all[f] = _all.get(f, 0) + 1
    if _cut:
        with open(_st / "cut.jsonl", "a") as f:
            f.write(json.dumps({p: [*_cut[k], _all.get(p, 0)] for p in _had if (k := p.removeprefix("studio/backend/")) in _cut}) + "\n")
    t = threading.Timer(max(0, _end + 60 * (47 - 43) - _wall()), _stuck)
    t.daemon = True
    t.start()


def pytest_runtest_logstart(nodeid, location):
    _now[:] = [nodeid, _wall()]


def pytest_runtest_logfinish(nodeid, location):
    _now.clear()


def _late():
    with open(_st / "late.jsonl", "a") as f:
        f.write(json.dumps({k: [round(_s.get(k, 0), 1), _done.get(k, 0), n] for k, n in _all.items()}) + "\n")


def _stuck():
    """The clock ends pytest between two tests only. One that goes on is named and interrupted, or GitHub cuts the job and nothing comes home."""
    if not _now:
        return
    f, s = _now[0].split("::")[0], _wall() - _now[1]
    _s[f] = _s.get(f, 0) + s
    (_st / "stuck.json").write_text(json.dumps([_now[0], round(s)]))
    _late()
    if os.name == "nt":
        _thread.interrupt_main()
    else:
        os.kill(os.getpid(), signal.SIGINT)
    time.sleep(30)
    os._exit(2)


def pytest_runtest_logreport(report):
    f = report.nodeid.split("::")[0]
    _s[f] = _s.get(f, 0) + report.duration
    _done[f] = _done.get(f, 0) + (report.when == "teardown")


def pytest_runtest_teardown(item, nextitem):
    if nextitem is not None and _wall() > _end:
        item.session.shouldstop = "out of time"


def pytest_sessionfinish(session):
    if str(session.shouldstop) == "out of time":
        _late()
