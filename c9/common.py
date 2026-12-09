"""Shared bits for scripts/cpumac jobs (shipped next to job.py on the Colab CPU-HM VM)."""
import hashlib, json, os, subprocess, time
from pathlib import Path

WORK = Path.cwd()
ART = WORK / "art"; ART.mkdir(exist_ok=True)
T_START = time.time()


def log(*a):
    print(f"[{time.time() - T_START:7.0f}s]", *a, flush=True)


def sh(cmd, logf=None, env=None, check=True, cwd=None):
    with open(logf or os.devnull, "a") as fh:
        p = subprocess.run(cmd, shell=True, stdout=fh if logf else subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=env, cwd=cwd, text=True)
    out = "" if logf else p.stdout
    if check and p.returncode != 0:
        tail = open(logf).read()[-3000:] if logf else out[-3000:]
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}\n{tail}")
    return out


def cpu_ticks():
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
    return f[7], sum(f)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def siblings():
    groups = []
    for cpu in sorted(os.sched_getaffinity(0)):
        line = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        if line not in groups:
            groups.append(line)
    return groups


PHYS = len(siblings())
LOGICAL = len(os.sched_getaffinity(0))


class RssSampler:
    """Peak RssAnon / RssFile / VmRSS of a pid tree, sampled every 0.2 s (ru_maxrss misses file vs anon)."""

    def __init__(self, pid):
        import threading
        self.pid, self.peak, self.stop = pid, {"anon": 0, "file": 0, "rss": 0}, False
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def _tree(self):
        out, todo = [], [self.pid]
        while todo:
            p = todo.pop()
            out.append(p)
            try:
                for t in Path(f"/proc/{p}/task").iterdir():
                    for c in (t / "children").read_text().split():
                        todo.append(int(c))
            except OSError:
                pass
        return out

    def run(self):
        while not self.stop:
            tot = {"anon": 0, "file": 0, "rss": 0}
            for p in self._tree():
                try:
                    for ln in Path(f"/proc/{p}/status").read_text().splitlines():
                        k = {"RssAnon:": "anon", "RssFile:": "file", "VmRSS:": "rss"}.get(ln.split(":")[0] + ":")
                        if k:
                            tot[k] += int(ln.split()[1])
                except OSError:
                    pass
            for k in tot:
                self.peak[k] = max(self.peak[k], tot[k])
            time.sleep(0.2)

    def done(self):
        self.stop = True
        self.th.join(2)
        return {f"peak_{k}_gb": round(v / 2**20, 3) for k, v in self.peak.items()}
