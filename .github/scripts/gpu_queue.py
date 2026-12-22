"""Host-wide GPU queue: VRAM-packed shared leases, exclusive leases for timing, predicted waits, offload.

    python gpu_queue.py run --gb 12 -- python train.py            # shared: packed by VRAM
    python gpu_queue.py run --gb 40 --exclusive --est-min 30 -- python bench.py   # timing: one remote card
    python gpu_queue.py run --gb 40 --exclusive --b200 --est-min 30 -- python bench.py  # timing: local B200
    python gpu_queue.py run --gb 8 --dtype bf16 --offload auto --est-min 20 -- python check.py
    python gpu_queue.py status | reclaim
    python gpu_queue.py estimate --model unsloth/Llama-3.2-1B-Instruct --load 4bit --mode lora

One view for every user and workspace: <lock dir>/gpu<N>.json (flock'd holders, read-modify-written
under gpu<N>.lock) plus <lock dir>/switchboard/{queue/*.json, mem_cache.json}. The lock dir is the
0777 shared dir studio_regress already uses, so studio_regress units, gpu_pool_runner.sh jobs and
ad-hoc `run`s all see each other. The launcher's per-workspace CUDA_VISIBLE_DEVICES mask is only a
home preference: a session with any GPU leases from every host GPU ($GPU_QUEUE_GPUS / $STUDIO_REGRESS_GPUS:
`all` default, `mask`, or a list).

--no-local-gpu sessions (launcher: UNSLOTH_NO_LOCAL_GPU=1, empty mask) use no local GPU at all (the
cards may be reserved for heavy local work): every job goes to Colab / Kaggle at once (offload force,
no local lease), and one that cannot ship exits 3. Every library caller refuses the same way.

`run --local-check` (workflows/local_gpu_workflow.md) is the one exception for a small correctness
job: in a --no-local-gpu session it needs the workspace's opt-in marker (<WORKSPACE>/.local_gpu_workflow,
written by local_gpu_workflow.py enable on the user's say-so). Such a job is shared, never exclusive, at
most LOCAL_CHECK_MAX_GB (GPU_QUEUE_LOCAL_CHECK_MAX_GB, 24) and needs --est-min. At most
LOCAL_CHECK_MAX_JOBS (GPU_QUEUE_LOCAL_CHECK_MAX_JOBS, 2) of a workspace's --local-check jobs hold cards
at once (main session and subagents together; the rest wait their turn), and one that has used under
LOCAL_CHECK_IDLE_GB of GPU memory LOCAL_CHECK_IDLE_S (GPU_QUEUE_LOCAL_CHECK_IDLE_S, 600) after it started
is stopped (exit EXIT_IDLE, also when it exits 0 on the SIGTERM): a card is for work that is ready to
run, not for preparing it. `--gpus 2` (LOCAL_CHECK_MAX_GPUS, GPU_QUEUE_LOCAL_CHECK_MAX_GPUS) gives one such
job several cards for a small multi-GPU check (DDP / FSDP / device_map on a tiny model): at most
LOCAL_CHECK_MULTI_MAX_GB (GPU_QUEUE_LOCAL_CHECK_MULTI_GB, 16) per card, every card one of the workspace's
LOCAL_CHECK_MAX_JOBS slots, all cards granted in one step or none (never one held while waiting for another).
So a stream of one-card jobs cannot starve it, a --gpus job that has waited LOCAL_CHECK_MULTI_RESERVE_S
(GPU_QUEUE_LOCAL_CHECK_MULTI_RESERVE_S, 120; 0 = at once) reserves its slots: the workspace's new one-card
--local-check jobs then wait while they would leave it too few, until it starts or gives up (running jobs
are never stopped; a request nested in a running local-check job is exempt). `run` exits with the
command's own code (128+N when signal N killed it).

GPU_QUEUE_WS_MAX_GB (unset = off) caps one workspace: its leases on a card, summed over every holder
with its (user, ws), may not exceed it. try_acquire refuses (the caller waits) a lease that would, and
every caller (run, gpu_pool_lease, studio_regress, kld / regression runners) treats a single request
over the cap, or any --exclusive one, like a --no-local-gpu request: Colab / Kaggle only, or exit 3.

Timing (--exclusive) needs --est-min. It takes a free local B200 when one is free now, or predicted
free within OFFLOAD_S, labelled "timing on B200"; else it runs on Colab / Kaggle (every arm on one
remote card). --b200 waits for a local B200 whatever the wait; --remote-timing always goes remote. At
most MAX_EXCL (GPU_QUEUE_MAX_EXCL, 2; 0 = no cap) cards are exclusive host-wide at once, so whole local
cards stay in the shared pool.

Every `run` child gets, unless turned off: a memory cap at its booking for a shared lease (a
sitecustomize hook calls torch.cuda.set_per_process_memory_fraction when CUDA initialises, so a wrong
--gb fails that job, not its neighbour; GPU_QUEUE_MEM_CAP=0), and a cpuset of whole cores on its GPU's
NUMA node with thread counts sized to it: the card's share of that node, whole physical cores, shared
by the card's shared tenants, dedicated to an exclusive lease (GPU_QUEUE_CPUSET=0 turns it off).

Holder = {"gb", "exclusive", "what", "t", "start", "boot", "est_end", "user", "ws"} keyed "<pid>" (one
per process, old callers) or "<pid>:<n>" (one per job). A holder whose pid is gone, whose boot id
differs, or whose /proc start time differs (PID reuse) is reclaimed on the next touch. A corrupt
gpu<N>.json is renamed aside and the GPU takes nothing for QUARANTINE_S (its holders are unknown).

Admission (shared): room = min(total - leased, free - pending) - headroom, where pending is what
holders granted in the last PENDING_S have reserved but not yet allocated. Placement spreads (the
least busy card over the last 5 s, then the most room) so local GPUs all get used. A waiting exclusive
ticket keeps its card: one with a drain target through drained(), one without (the MAX_EXCL cap holds
it) through protected_cards(), an empty card shared work takes only when nothing else fits. Many
shared jobs still pack onto one card by VRAM when the others are full. Exclusive: no other holder, and foreign (unleased) use either
under FOREIGN_GB or idle: at most EXCL_FOREIGN_FRAC of the card AND utilization at most FOREIGN_UTIL_PCT
over the last 5 s (gpu_sample's window, not one instantaneous reading). foreign_blocks() is the one
rule; every exclusive path (acquire, gpu_pool_lease, studio_regress LeaseBook) applies it.

Queue: a waiter writes switchboard/queue/<id>.json. Priority is submit time, exclusive tickets
EXCL_PRIORITY_S earlier. An exclusive ticket (or a shared one waiting over STARVE_S) names a drain GPU
(soonest to fit it); tickets behind it place nothing new there, so big and exclusive jobs are not
starved by a stream of small ones. predict_wait() simulates the same policy. Backfill: a shared job
with its own --est-min may still take a drained GPU when it fits now and, stretched by
BACKFILL_MARGIN, ends before that GPU frees for the drainer (drain_ready_at), so the drainer starts
no later. A request from inside a running lease (a script collecting GPUs one at a time) keeps the
queue position of the lease that started it, and never drains a GPU its own ancestor holds: a lease
waiting on its child must not sit idle behind newer tickets. A unit placed under a parent's lease on
the same GPU (UnitLeases: regression/run.py inside the switchboard) skips that GPU's drain entirely.

Offload (local first): only after really waiting OFFLOAD_MIN_WAIT_S with >= OFFLOAD_PRED_S still
predicted, or after OFFLOAD_S regardless, `--offload auto` starts a remote attempt (cloud_pool.dispatch)
in the background while the local ticket stays queued. A local GPU freeing first cancels the attempt
if it has not started running remotely; once it runs remotely it wins (never twice). A failed attempt
(credits, capacity, no fit) keeps the job waiting locally, re-trying remote every REMOTE_RETRY_S.
A remote-only job (--no-local-gpu, a capped workspace, remote timing) retries a transient no-fit
(benched tiers, full slots, a refusing account) itself with backoff up to --wait-min (default
GPU_QUEUE_REMOTE_ONLY_WAIT_MIN, 120 min), one status line per retry; only a permanent no-fit exits
EXIT_REMOTE_ONLY (3) at once, and 3 is also the exit once the retries used up --wait-min. A BENCHED
answer (every tier that fits is benched or paused on every account: cloud_pool tried no machine) is no
attempt: the job waits until the soonest bench ends (benched_until, said once) and only then asks
again; when that is past --wait-min it gives up at once with EXIT_REMOTE_BENCHED (75). After two
cold attempts that did not run it, cloud_pool (told the count as colab_refusals) then
puts a fitting Kaggle kernel ahead of Colab.
"""

from __future__ import annotations

if __name__ == "__main__":  # re-run on the 3.15 tools venv, UNSLOTH_TOOL_VENV_PY (_tool_py.py)
    try:
        __import__("_tool_py").reexec("venv")
    except ImportError:
        pass

import argparse
import contextlib
import getpass
import hashlib
import json
import math
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from studio_regress import plat  # noqa: E402
import gpu_sample  # noqa: E402
import nvsmi  # noqa: E402

HEADROOM_GB = 4.0
PENDING_S = 120.0  # a fresh grant may not have allocated yet: count its full reservation
QUARANTINE_S = 300.0
FOREIGN_GB = float(os.environ.get("GPU_QUEUE_FOREIGN_GB", "1.0"))
# Idle CUDA contexts (a loaded-but-idle model, a notebook kernel, a pytest between tests) hold GBs on
# most cards of a shared host; memory alone would starve every exclusive request. Foreign memory blocks
# timing work while the card was busy in the last 5 s (max utilization above FOREIGN_UTIL_PCT), when
# utilization is unknown, or when it holds more than EXCL_FOREIGN_FRAC of the card.
FOREIGN_UTIL_PCT = float(os.environ.get("GPU_QUEUE_FOREIGN_UTIL_PCT", "5"))
EXCL_FOREIGN_FRAC = float(os.environ.get("GPU_QUEUE_EXCL_FOREIGN_FRAC", "0.25"))
FOREIGN_IGNORE_GB = (
    float(os.environ.get("GPU_QUEUE_FOREIGN_IGNORE_MIB", "1024")) / 1024
)  # per process
# Local first: remote only after really waiting. Offload once waited >= OFFLOAD_MIN_WAIT_S with a
# predicted remaining wait >= OFFLOAD_PRED_S, or unconditionally at waited >= OFFLOAD_S; never on a
# prediction alone at t=0. A failed remote attempt is retried at most every REMOTE_RETRY_S.
OFFLOAD_S = float(
    os.environ.get("GPU_QUEUE_OFFLOAD_S", "1200")
)  # 20 min, as studio_regress offload
OFFLOAD_MIN_WAIT_S = float(os.environ.get("GPU_QUEUE_OFFLOAD_MIN_WAIT_S", "600"))
OFFLOAD_PRED_S = float(os.environ.get("GPU_QUEUE_OFFLOAD_PRED_S", "1200"))
REMOTE_RETRY_S = float(os.environ.get("GPU_QUEUE_REMOTE_RETRY_S", "600"))
# Remote only (--no-local-gpu, a capped workspace, remote timing): a remote attempt that did not run
# the job for a reason that passes (tiers benched after a refusal, slots full, a refusing account) is
# retried with backoff (REMOTE_ONLY_RETRY_S doubling up to REMOTE_ONLY_RETRY_MAX_S, sooner when
# cloud_pool says when the earliest bench ends) for up to --wait-min, by default REMOTE_ONLY_WAIT_MIN;
# only a permanent no-fit (cloud_pool `never`: no tier can run it with these settings) exits at once.
REMOTE_ONLY_WAIT_MIN = float(os.environ.get("GPU_QUEUE_REMOTE_ONLY_WAIT_MIN", "120"))
REMOTE_ONLY_RETRY_S = float(os.environ.get("GPU_QUEUE_REMOTE_ONLY_RETRY_S", "120"))
REMOTE_ONLY_RETRY_MAX_S = float(os.environ.get("GPU_QUEUE_REMOTE_ONLY_RETRY_MAX_S", "900"))
REMOTE_RETRY_MIN_S = 60.0
DEFAULT_WAIT_MIN = 24 * 60.0  # never sooner than this, whatever the bench hint says
# A Colab worker already running (BUSY shared with room, or IDLE) costs no new VM: a shared job may
# join it sooner, after OFFLOAD_WARM_S waited with >= OFFLOAD_WARM_PRED_S still predicted.
OFFLOAD_WARM_S = float(os.environ.get("GPU_QUEUE_OFFLOAD_WARM_S", "300"))
OFFLOAD_WARM_PRED_S = float(os.environ.get("GPU_QUEUE_OFFLOAD_WARM_PRED_S", "600"))
WARM_CACHE_S = 15.0
EXCL_PRIORITY_S = 600.0
# Exclusive leases host-wide at once (GPU_QUEUE_MAX_EXCL; 0 = no cap): an exclusive lease holds a
# whole card whatever its job uses (one Flux timing run held 179 GB for a 22 GB peak), so at most
# this many cards are ever out of the shared pool.
MAX_EXCL = int(os.environ.get("GPU_QUEUE_MAX_EXCL", "2") or 0)
STARVE_S = 600.0
# Exit codes of `run` besides the command's own: 2 usage, EXIT_REMOTE_ONLY (3) when the job may not run
# locally and no remote attempt ran it (a permanent no-fit at once, a transient one after its retries
# used up --wait-min), EXIT_IDLE for a --local-check job stopped unused.
EXIT_REMOTE_ONLY = 3
# remote only, and every remote tier that fits stays benched / paused past --wait-min (cloud_pool BENCHED)
EXIT_REMOTE_BENCHED = 75
# Shortest first: a shared ticket with --est-min gets up to SPT_MAX_S of priority, the shorter the more
# (none at SPT_REF_S or longer, or unknown), so quick checks pass long jobs that arrived just before.
# Aging bounds it: a ticket that has waited SPT_MAX_S longer goes first anyway. Below EXCL_PRIORITY_S,
# so a waiting exclusive ticket keeps its head start (and its drain) over shared ones.
SPT_MAX_S = min(float(os.environ.get("GPU_QUEUE_SPT_MAX_S", "300")), EXCL_PRIORITY_S - 1.0)
SPT_REF_S = 3600.0


def no_local_gpu(env = None):
    """A --no-local-gpu session, or a job a --local-check lease runs (LOCAL_CHECK_CHILD): the job sees its
    own card, but anything it queues itself gets --no-local-gpu rules (or --local-check's caps)."""
    e = os.environ if env is None else env
    return e.get("UNSLOTH_NO_LOCAL_GPU", "") == "1" or e.get(LOCAL_CHECK_CHILD, "") == "1"


LOCAL_CHECK_CHILD = "GPU_QUEUE_LOCAL_CHECK_CHILD"


def _env_float(name, default):
    try:
        v = float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)
    return v if v >= 0 else float(default)


# `run --local-check` (see the module doc): set once by cmd_run for this process, never inherited
LOCAL_CHECK = {"on": False}
LOCAL_CHECK_MARKER = ".local_gpu_workflow"
LOCAL_CHECK_MAX_GB = _env_float("GPU_QUEUE_LOCAL_CHECK_MAX_GB", 24)
LOCAL_CHECK_MAX_JOBS = int(_env_float("GPU_QUEUE_LOCAL_CHECK_MAX_JOBS", 2))
LOCAL_CHECK_IDLE_S = _env_float("GPU_QUEUE_LOCAL_CHECK_IDLE_S", 600)
LOCAL_CHECK_MAX_GPUS = int(
    _env_float("GPU_QUEUE_LOCAL_CHECK_MAX_GPUS", 2)
)  # cards one --gpus job may take
LOCAL_CHECK_MULTI_MAX_GB = _env_float(
    "GPU_QUEUE_LOCAL_CHECK_MULTI_GB", 16
)  # per card, for a --gpus N > 1 job
LOCAL_CHECK_MULTI_RESERVE_S = _env_float(
    "GPU_QUEUE_LOCAL_CHECK_MULTI_RESERVE_S", 120
)  # --gpus waiter age to reserve
LOCAL_CHECK_IDLE_GB = 0.25  # under a CUDA context: the job never really started on the GPU
EXIT_IDLE = 125


def exit_status(rc):
    """A child's return code as this process's exit status, never a false 0: Popen's -N (killed by
    signal N) becomes the shell's 128+N, where SystemExit(-N) would exit 256-N; a POSIX code the
    kernel would truncate to 0 (256, 512, ...) becomes 1; None (no code came back) becomes 1."""
    if rc is None:
        return 1
    try:
        rc = int(rc)
    except (TypeError, ValueError):
        return 1
    if rc < 0:
        return 128 + min(-rc, 127)
    if os.name != "nt" and rc > 255:
        return rc % 256 or 1
    return rc


def local_check_marker(env = None):
    """<WORKSPACE>/.local_gpu_workflow when it is a regular file (the workspace opted in), else None."""
    ws = (os.environ if env is None else env).get("WORKSPACE", "")
    p = Path(ws) / LOCAL_CHECK_MARKER if ws else None
    return p if p is not None and p.is_file() and not p.is_symlink() else None


def local_check_refusal(
    gb,
    exclusive,
    est_s,
    env = None,
    n_gpus = 1,
):
    """Why this request may not run as a --local-check job ('' = it may)."""
    if n_gpus > 1:
        most = min(LOCAL_CHECK_MAX_GPUS, LOCAL_CHECK_MAX_JOBS)
        if n_gpus > most:
            return (
                f"--gpus {n_gpus} is over the {most} cards a --local-check job may take "
                "(GPU_QUEUE_LOCAL_CHECK_MAX_GPUS): larger multi-GPU runs go to Colab / Kaggle"
            )
        if gb > LOCAL_CHECK_MULTI_MAX_GB:
            return (
                f"--gb {gb:g} per card is over the {LOCAL_CHECK_MULTI_MAX_GB:g} GB a multi-GPU --local-check "
                "job may book on each card (GPU_QUEUE_LOCAL_CHECK_MULTI_GB): use a small model"
            )
    if exclusive:
        return "a --local-check job is never --exclusive: timing runs on Colab / Kaggle"
    if not est_s:
        return "--local-check needs --est-min M (a realistic runtime)"
    if gb > LOCAL_CHECK_MAX_GB:
        return (
            f"--gb {gb:g} is over the {LOCAL_CHECK_MAX_GB:g} GB a --local-check job may book "
            "(GPU_QUEUE_LOCAL_CHECK_MAX_GB): use a tiny or cut-down model, or Colab / Kaggle"
        )
    if no_local_gpu(env) and local_check_marker(env) is None:
        return (
            "this --no-local-gpu workspace has not enabled the local GPU workflow "
            "(python local_gpu_workflow.py enable, only when the user allowed it)"
        )
    return ""


class RemoteOnly(RuntimeError):
    """A --no-local-gpu session asked for a local card: it gets none, so waiting is pointless.
    Raised (or reported, exit EXIT_REMOTE_ONLY) instead of "busy"."""


def budget_lease_max_mib(env = None):
    """LOCAL_GPU_RUNNER_MAX_MIB (default 1024): the largest shared lease a budgeted local_gpu_runner job
    may take in a --no-local-gpu session."""
    try:
        return float(
            (os.environ if env is None else env).get("LOCAL_GPU_RUNNER_MAX_MIB", "") or 1024
        )
    except ValueError:
        return 1024.0


def no_local_refusal(
    gb,
    exclusive,
    est_s,
    env = None,
    budget_lease = False,
):
    """Why this request gets no local card ('' = it may have one): a --no-local-gpu session gets
    none, whatever its size, length or exclusivity, nested in a lease or not; a capped workspace
    (GPU_QUEUE_WS_MAX_GB) gets none for a request over its cap or for exclusive work.
    `budget_lease`: the caller is local_gpu_runner holding the job to a small budget (allocator cap +
    watchdog); a shared lease of at most budget_lease_max_mib() is then allowed in a --no-local-gpu
    session. Only that explicit call path passes it; the session's env is never edited."""
    if (
        not no_local_gpu(env)
        or (budget_lease and not exclusive and gb * 1024 <= budget_lease_max_mib(env))
        or (LOCAL_CHECK["on"] and not exclusive and gb <= LOCAL_CHECK_MAX_GB)
    ):
        return ws_cap_refusal(gb, exclusive, env)
    return local_refusal(gb, exclusive, est_s)


def ws_max_gb(env = None):
    """GPU_QUEUE_WS_MAX_GB: the most GB this (user, workspace) may hold in leases on any one card,
    summed over all its leases; None (unset, empty or not a number) = no cap."""
    raw = (os.environ if env is None else env).get("GPU_QUEUE_WS_MAX_GB", "").strip()
    try:
        cap = float(raw)
    except ValueError:
        return None
    return cap if cap >= 0 else None


def ws_cap_refusal(
    gb,
    exclusive,
    env = None,
):
    """Why a capped workspace may not take this request on any local card ('' = it may wait for one)."""
    cap = ws_max_gb(env)
    if cap is None:
        return ""
    if exclusive:
        return f"exclusive work from a workspace capped at {cap:g} GB per GPU (GPU_QUEUE_WS_MAX_GB)"
    if gb > cap:
        return f"{gb:g} GB is over this workspace's {cap:g} GB per-GPU cap (GPU_QUEUE_WS_MAX_GB)"
    return ""


def _ws():
    return os.path.basename(os.environ.get("WORKSPACE", ""))


def ws_leased_gb(
    holders,
    user = None,
    ws = None,
):
    """GB booked by (user, ws) among `holders`, at full reservation (the cap is on bookings)."""
    user = _user() if user is None else user
    ws = _ws() if ws is None else ws
    return sum(
        float(h.get("gb") or 0)
        for h in holders.values()
        if isinstance(h, dict) and h.get("user") == user and h.get("ws") == ws
    )


def local_refusal(
    gb = 0.0,
    exclusive = False,
    est_s = None,
):
    """Why a --no-local-gpu session may not run this job locally: always (zero local GPU use)."""
    return "no local GPU use at all in a --no-local-gpu session" + (
        " (timing work)" if exclusive else ""
    )


OVERDUE_S = 300.0  # a holder past its est_end is assumed to finish this much later
BACKFILL_MARGIN = (
    1.25  # a backfilled job's est_s, stretched, must end before the drainer's GPU frees
)
DEFAULT_EST_S = {False: 1800.0, True: 3600.0}  # unknown duration, by exclusive
# Observed admission: a shared lease running >= OBSERVED_AFTER_S whose measured peak (published by its
# `gpu_queue.py run` sampler) stayed under OBSERVED_FRAC of its reservation counts as
# max(peak * 1.25, peak + 2 GB) toward the card's leased total. The physical free-memory check still
# gates every grant. A lease that grows past that size counts in full again for the rest of its life.
# GPU_QUEUE_OBSERVED_ADMIT=0 turns it off.
OBSERVED_ADMIT = os.environ.get("GPU_QUEUE_OBSERVED_ADMIT", "1") != "0"
# 2 min, not 10: most jobs end inside 10 min, so their reservation (a guess, typically 16-32 GB for
# a job peaking at 1-5 GB) was counted in full for their whole life and cards sat at ~12% use
# (2026-10-16: 827 GB reserved, ~101 GB measured across 8 B200s).
OBSERVED_AFTER_S = float(os.environ.get("GPU_QUEUE_OBSERVED_AFTER_S", "120"))
OBSERVED_FRAC = float(os.environ.get("GPU_QUEUE_OBSERVED_FRAC", "0.5"))
OBSERVED_STALE_S = 120.0  # a peak not refreshed this long (sampler gone) counts the lease in full
PUBLISH_S = 30.0  # the sampler refreshes its lease's peak at least this often

_SHARED_LOCK_DIR = Path("/mnt/disks/unslothai/shared/studio-regress-locks")
_FALLBACK_LOCK_DIR = Path(tempfile.gettempdir()) / "unsloth-studio-regress-locks"
QUERY_ERROR = {}  # the last nvidia-smi failure, for waiting messages
_HOST_GPUS = []


def _log(msg):
    print(f"[gpu_queue] {msg}", file = sys.stderr, flush = True)


# ------------------------------------------------------------------ paths
def resolve_lock_dir(shared = None, fallback = None):
    env = os.environ.get("GPU_QUEUE_LOCK_DIR") or os.environ.get("STUDIO_REGRESS_LOCK_DIR")
    if env:
        return Path(env)
    shared = Path(shared or _SHARED_LOCK_DIR)
    fallback = Path(fallback or _FALLBACK_LOCK_DIR)
    # The existing shared dir first: it is 0777 but its parent belongs to whoever made it, so testing
    # only the parent sent every other user to /tmp and split the leases.
    if shared.is_dir():
        return shared if os.access(shared, os.W_OK | os.X_OK) else fallback
    return shared if os.access(shared.parent, os.W_OK) else fallback


def lock_dir():
    return resolve_lock_dir()


def state_dir(ld = None):
    d = Path(ld or lock_dir()) / "switchboard"
    _mkdir_shared(d)
    return d


def hf_read_token():
    """Read-only public-repo HF token for downloads (never logged)."""
    tok = os.environ.get("SWITCHBOARD_HF_READ_TOKEN")
    if tok:
        return tok.strip()
    try:
        return (Path(lock_dir()) / "switchboard" / "hf_read_token").read_text().strip() or None
    except OSError:
        return None


def _open_shared(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except (OSError, AttributeError):
        pass  # another user's file: already 0666
    return os.fdopen(fd, "r+")


def _mkdir_shared(d):
    # 0777, NOT sticky: in a sticky dir one user could not replace another user's gpu<N>.json
    d = Path(d)
    d.mkdir(parents = True, exist_ok = True)
    try:
        os.chmod(d, 0o777)
    except OSError:
        pass


def _write_shared(
    path,
    obj,
    indent = 1,
):
    tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent = indent, separators = None if indent else (",", ":")))
    try:
        os.chmod(tmp, 0o666)
    except OSError:
        pass
    tmp.replace(path)


# ------------------------------------------------------------------ identity
_BOOT = []


def boot_id():
    if not _BOOT:
        try:
            _BOOT.append(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        except OSError:
            _BOOT.append("")
    return _BOOT[0]


def proc_start(pid):
    """/proc/<pid>/stat starttime (clock ticks since boot), None when unreadable."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text()
        return int(raw[raw.rindex(")") + 2 :].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def owner(pid = None):
    pid = int(pid or os.getpid())
    return {"start": proc_start(pid), "boot": boot_id()}


def _key_pid(key):
    try:
        return int(str(key).split(":")[0])
    except ValueError:
        return 0


def holder_alive(key, h):
    pid = _key_pid(key)
    if not plat.pid_alive(pid):
        return False
    if h.get("boot") and boot_id() and h["boot"] != boot_id():
        return False
    if h.get("start") is not None:
        cur = proc_start(pid)
        if cur is not None and cur != h["start"]:
            return False  # PID reused by another process
    return True


# ------------------------------------------------------------------ GPUs
def visible_gpus(env = None):
    env = os.environ if env is None else env
    raw = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not raw or raw in ("-1", "none", "NoDevFiles"):
        return []
    return [g.strip() for g in raw.split(",") if g.strip()]


def host_gpus(cache = None):
    """Every GPU index the host-wide reading lists (cached after the first good answer), [] when it cannot say."""
    cache = _HOST_GPUS if cache is None else cache
    if not cache:
        st = gpu_sample.read(max_age = 600)
        ids = sorted(st.get("gpus", {}), key = lambda g: int(g) if g.isdigit() else 0)
        if not ids:
            return []
        cache.extend(ids)
    return list(cache)


def pool_gpus(env = None, host = None):
    """GPUs this process may lease: every host GPU for a session with a GPU mask, none for a CPU one
    (CUDA_VISIBLE_DEVICES set but empty / -1). Unset means CUDA sees every GPU, so the whole host
    (e.g. a plain login shell of another unix user): running such a job unpinned would bypass the queue."""
    env = os.environ if env is None else env
    mine = visible_gpus(env)
    mode = (env.get("GPU_QUEUE_GPUS") or env.get("STUDIO_REGRESS_GPUS") or "all").strip()
    if "CUDA_VISIBLE_DEVICES" not in env or (no_local_gpu(env) and not mine):
        mine = (host or host_gpus)()  # --no-local-gpu: no mask, yet small jobs lease host GPUs
    if not mine or mode == "mask":
        return mine
    if mode != "all":
        return [g.strip() for g in mode.split(",") if g.strip()]
    return (host or host_gpus)() or mine


def query_gpus(ids):
    """{id: {"total_gb", "free_gb", "util", "util_max_5s", "util_mean_5s"}} from the host-wide reading
    (gpu_sample: one refresher for every caller). A reading too old to admit on (gpu_sample.admissible)
    reads as 0 GB free -- blind, never a guess -- and is recorded in QUERY_ERROR; util is None when
    the backend does not report it."""
    if not ids:
        return {}
    st = gpu_sample.read()
    if not gpu_sample.admissible(st):
        QUERY_ERROR.update(error = st.get("error") or "no GPU reading", at = time.time())
        return {i: {"total_gb": 0.0, "free_gb": 0.0} for i in ids}
    if st.get("stale"):
        QUERY_ERROR.update(
            error = f"{st.get('error')} (using a {gpu_sample.age(st):.0f}s old reading)",
            at = time.time(),
        )
    else:
        QUERY_ERROR.clear()
    res = {}
    for i in ids:
        d = st["gpus"].get(str(i))
        if d is None:
            continue
        res[str(i)] = {
            "total_gb": d["total_gb"],
            "free_gb": d["free_gb"],
            "util": d.get("util_now"),
            "util_max_5s": d.get("util_max_5s"),
            "util_mean_5s": d.get("util_mean_5s"),
        }
    return res


def foreign_blocks(s):
    """True when foreign (unleased) GPU use rules out timing work on this card: over FOREIGN_GB and
    either over EXCL_FOREIGN_FRAC of the card or busy in the 5 s window (util_max_5s, else the one
    reading `util`) or of unknown utilization."""
    foreign = float(s.get("foreign_gb") or 0.0)
    if foreign <= FOREIGN_GB:
        return False
    total = float(s.get("total_gb") or 0.0)
    if total and foreign > EXCL_FOREIGN_FRAC * total:
        return True
    util = s.get("util_max_5s", s.get("util"))
    return util is None or util > FOREIGN_UTIL_PCT


def foreign_at(s):
    """What shared the card when an exclusive lease was granted (recorded on the lease)."""
    return {
        "gb": round(float(s.get("foreign_gb") or 0.0), 2),
        "util_max_5s": s.get("util_max_5s", s.get("util")),
        "util_mean_5s": s.get("util_mean_5s"),
    }


def exclusive_state(
    gpus,
    ld = None,
    info = None,
    apps = None,
):
    """{gpu: state} for exclusive admission: gather_state with the process view, so foreign use is
    what runs outside every holder's process tree. The one assessment every exclusive path uses."""
    info = info if info is not None else query_gpus(gpus)
    return gather_state(gpus, ld, info = info, apps = apps if apps is not None else query_apps())[
        "gpus"
    ]


def query_apps():
    """{gpu index: [(pid, used_gb)]} of compute processes from the host-wide reading; {} when it cannot say.
    A card with no listed process is left out: an empty list is also what a failed process query
    gives, so gather_state counts its unleased use as foreign instead of trusting the silence."""
    st = gpu_sample.read()
    if not gpu_sample.admissible(st):
        return {}
    return {
        g: [(int(p[0]), float(p[2])) for p in d["procs"]]
        for g, d in st["gpus"].items()
        if d.get("procs")
    }


# ------------------------------------------------------------------ leases
@contextlib.contextmanager
def _locked(gpu, ld = None):
    ld = Path(ld or lock_dir())
    _mkdir_shared(ld)
    with _open_shared(ld / f"gpu{gpu}.lock") as fh:
        plat.lock(fh)
        try:
            path = ld / f"gpu{gpu}.json"
            state = {}
            if path.exists():
                try:
                    state = json.loads(path.read_text() or "{}")
                    if not isinstance(state, dict) or not isinstance(
                        state.get("holders", {}), dict
                    ):
                        raise ValueError("not a lease file")
                except ValueError:
                    # unknown holders: never read as empty. Set aside and refuse admission for a while;
                    # live free memory still covers whoever is on the card meanwhile.
                    with contextlib.suppress(OSError):
                        path.replace(ld / f"gpu{gpu}.corrupt.{int(time.time())}")
                    state = {"quarantined_until": time.time() + QUARANTINE_S}
                    _log(
                        f"gpu{gpu}.json was corrupt; set aside, GPU {gpu} quarantined {QUARANTINE_S:.0f}s"
                    )
            state.setdefault("holders", {})
            state["holders"] = {k: h for k, h in state["holders"].items() if holder_alive(k, h)}
            yield state
            _write_shared(path, state)
        finally:
            plat.unlock(fh)


def leases(gpu, lock_dir = None):
    with _locked(gpu, lock_dir) as st:
        return dict(st["holders"])


def quarantined(st, now = None):
    return (st.get("quarantined_until") or 0) > (now or time.time())


def _pending_gb(
    holders,
    used_by = None,
    now = None,
):
    """Reserved but (likely) not yet allocated: young grants without an observed usage count in full."""
    now = now or time.time()
    used_by = used_by or {}
    tot = 0.0
    for k, h in holders.items():
        if k in used_by:
            tot += max(float(h["gb"]) - used_by[k], 0.0)
        elif now - float(h.get("t", 0)) < PENDING_S:
            tot += float(h["gb"])
    return tot


def admit_gb(h, now = None):
    """What lease `h` counts toward its card's leased total: its reservation, or, for a shared lease
    old enough whose fresh measured peak stayed under OBSERVED_FRAC of it, that peak plus margin."""
    gb = float(h.get("gb", 0))
    if (
        not OBSERVED_ADMIT
        or h.get("exclusive")
        or h.get("no_discount")
        or h.get("discount_revoked")
        or h.get("peak_gb") is None
        or h.get("peak_t") is None
    ):
        return gb
    now = now or time.time()
    peak = float(h["peak_gb"])
    if (
        now - float(h["peak_t"]) > OBSERVED_STALE_S
        or now - float(h.get("t", now)) < OBSERVED_AFTER_S
    ):
        return gb
    if peak >= OBSERVED_FRAC * gb:
        return gb
    return min(gb, max(peak * 1.25, peak + 2.0))


def publish_peak(
    gpu,
    key,
    peak_gb,
    lock_dir = None,
    now = None,
):
    """Record the lease's measured group peak. A lease admitted others at a discounted size and has
    since grown past it: revoke the discount for good (counts in full; no new admissions until it fits)."""
    now = now or time.time()
    with _locked(gpu, lock_dir) as st:
        h = st["holders"].get(str(key))
        if h is None:
            return None
        before = admit_gb(h, now)
        h["peak_gb"] = round(float(peak_gb), 2)
        h["peak_t"] = round(now, 1)
        if before < float(h["gb"]) and float(peak_gb) > before:
            h["discount_revoked"] = True
            _log(
                f"lease {key} on GPU {gpu}: peak {peak_gb:.1f} GB grew past its admitted {before:.1f} GB; "
                f"counting the full {float(h['gb']):g} GB again"
            )
        return dict(h)


def exclusive_elsewhere(
    gpu,
    lock_dir = None,
    key = None,
):
    """Cards other than `gpu` held exclusively by a live lease other than `key` (one multi-GPU job
    takes all its cards under one key, so it counts once against the cap, not against itself).
    Read without their locks: the caller holds exclusive.lock, which every new exclusive grant takes."""
    n = 0
    for f in Path(lock_dir or globals()["lock_dir"]()).glob("gpu*.json"):
        g = f.stem[3:]
        if not g.isdigit() or g == str(gpu):
            continue
        try:
            st = json.loads(f.read_text() or "{}")
        except (OSError, ValueError):
            continue
        n += any(
            isinstance(h, dict) and h.get("exclusive") and k != key and holder_alive(k, h)
            for k, h in (st.get("holders") or {}).items()
        )
    return n


def try_acquire(
    gpu,
    gb,
    exclusive = False,
    what = "",
    pid = None,
    total_gb = None,
    free_gb = None,
    headroom = HEADROOM_GB,
    lock_dir = None,
    key = None,
    est_s = None,
    used_by = None,
    foreign_gb = None,
    foreign = None,
    backfill = False,
    queued_at = None,
    nested = False,
    discount = True,
    budget_lease = False,
):
    """try_acquire_card under the host-wide cap: a NEW exclusive lease waits while MAX_EXCL other
    cards are exclusive (exclusive.lock serialises those grants, so two cannot both pass).
    `budget_lease`: see no_local_refusal (local_gpu_runner's small budgeted lease)."""
    kw = dict(
        exclusive = exclusive,
        what = what,
        pid = pid,
        total_gb = total_gb,
        free_gb = free_gb,
        headroom = headroom,
        lock_dir = lock_dir,
        key = key,
        est_s = est_s,
        used_by = used_by,
        foreign_gb = foreign_gb,
        foreign = foreign,
        backfill = backfill,
        queued_at = queued_at,
        nested = nested,
        discount = discount,
    )
    if LOCAL_CHECK["on"]:
        kw["local_check"] = True
    # --no-local-gpu: the rule `run` applies, for every caller of the library (studio_regress,
    # gpu_pool_runner, kld_runner): no local card at all.
    if no_local_refusal(gb, exclusive, est_s, budget_lease = budget_lease):
        return False
    if LOCAL_CHECK["on"] and not exclusive:
        return _try_acquire_local_check(gpu, gb, kw)
    if not exclusive or not MAX_EXCL:
        return try_acquire_card(gpu, gb, **kw)
    ld = Path(lock_dir or globals()["lock_dir"]())
    _mkdir_shared(ld)
    with _open_shared(ld / "exclusive.lock") as fh:
        plat.lock(fh)
        try:
            if exclusive_elsewhere(gpu, ld, key) >= MAX_EXCL:
                return False
            return try_acquire_card(gpu, gb, **kw)
        finally:
            plat.unlock(fh)


def _ws_lock_name():
    return "localcheck." + re.sub(r"[^A-Za-z0-9_.-]", "_", f"{_user()}.{_ws() or 'none'}") + ".lock"


def local_check_jobs(ld = None, skip_key = None):
    """This (user, workspace)'s --local-check leases on every card, `skip_key` (a resize) and the leases
    of this process's ancestors (a request nested in a running local-check job) left out."""
    ld = Path(ld or lock_dir())
    try:
        mine = ancestor_pids()
    except Exception:  # noqa: BLE001 -- no process view: count every lease
        mine = set()
    n = 0
    with contextlib.suppress(OSError):
        cards = sorted(
            m.group(1) for f in ld.iterdir() if (m := re.fullmatch(r"gpu(\w+)\.json", f.name))
        )
        for g in cards:
            with _locked(g, ld) as st:
                n += sum(
                    1
                    for k, h in st.get("holders", {}).items()
                    if k != skip_key
                    and _key_pid(k) not in mine
                    and isinstance(h, dict)
                    and h.get("local_check")
                    and h.get("user") == _user()
                    and h.get("ws") == _ws()
                )
    return n


def _multi_resv_path(ld):
    return Path(ld or lock_dir()) / _ws_lock_name().replace(".lock", ".multi.json")


def _multi_resv(
    ld,
    key = None,
    rec = None,
    drop = False,
):
    """This workspace's waiting --gpus jobs {key: {"n", "t_submit", "start", "boot"}}, dead ones dropped;
    with `key`, add `rec` (kept on later calls, so its age counts from the first) or `drop` it. Only a
    call with `key`, under the workspace's local-check lock, writes the file."""
    p = _multi_resv_path(ld)
    try:
        cur = json.loads(p.read_text() or "{}")
    except (OSError, ValueError):
        cur = {}
    out = {k: v for k, v in cur.items() if isinstance(v, dict) and holder_alive(k, v)}
    if key is not None:
        if drop:
            out.pop(key, None)
        elif rec is not None:
            out.setdefault(key, rec)
    if key is not None and out != cur:
        with contextlib.suppress(OSError):
            if out:
                _write_shared(p, out)
            else:
                p.unlink()
    return out


def _nested_in_local_check(ld):
    """True when an ancestor of this process holds one of this workspace's --local-check leases."""
    try:
        mine = ancestor_pids()
    except Exception:  # noqa: BLE001 -- no process view: not nested
        return False
    with contextlib.suppress(OSError):
        for f in Path(ld or lock_dir()).iterdir():
            if m := re.fullmatch(r"gpu(\w+)\.json", f.name):
                with _locked(m.group(1), ld) as st:
                    if any(
                        _key_pid(k) in mine
                        and isinstance(h, dict)
                        and h.get("local_check")
                        and h.get("user") == _user()
                        and h.get("ws") == _ws()
                        for k, h in st.get("holders", {}).items()
                    ):
                        return True
    return False


def local_check_blocked(
    ld,
    skip_key = None,
    now = None,
):
    """Why a new one-card --local-check job of this workspace must wait now ("" = it may try): every slot
    taken, or a --gpus job that has waited LOCAL_CHECK_MULTI_RESERVE_S needs the slots it would take."""
    ld = Path(ld or lock_dir())  # acquire() passes None when no --lock-dir was given
    jobs = local_check_jobs(ld, skip_key = skip_key)
    if jobs >= LOCAL_CHECK_MAX_JOBS:
        return "slots"
    now = time.time() if now is None else now
    need = max(
        [
            int(r.get("n") or 0)
            for r in _multi_resv(ld).values()
            if now - float(r.get("t_submit") or now) >= LOCAL_CHECK_MULTI_RESERVE_S
        ]
        or [0]
    )
    if need and jobs + 1 + need > LOCAL_CHECK_MAX_JOBS and not _nested_in_local_check(ld):
        return "reserved"
    return ""


def _try_acquire_local_check(gpu, gb, kw):
    """try_acquire_card for a --local-check job, while this workspace holds fewer than LOCAL_CHECK_MAX_JOBS
    of them. One lock per (user, workspace) makes the count and the grant one step, so two subagents
    asking at once cannot both take the last slot."""
    ld = Path(kw.get("lock_dir") or lock_dir())
    _mkdir_shared(ld)
    with _open_shared(ld / _ws_lock_name()) as fh:
        plat.lock(fh)
        try:
            key = str(kw.get("key") or kw.get("pid") or os.getpid())
            if local_check_blocked(ld, skip_key = key):
                return False
            return try_acquire_card(gpu, gb, **kw)
        finally:
            plat.unlock(fh)


def _take_local_multi(n, gb, what, est_s, key, ld, gpus, query):
    """One pass for a --local-check --gpus n job: n cards, all or none, under the workspace's local-check
    lock (so the n slots and the n grants are one step). The least busy cards with room first. Each pass
    records the job as waiting (_multi_resv), so once it is old enough new one-card jobs leave it room."""
    _mkdir_shared(ld)
    with _open_shared(ld / _ws_lock_name()) as fh:
        plat.lock(fh)
        try:
            _multi_resv(ld, key, {"n": n, "t_submit": time.time(), "what": what, **owner()})
        finally:
            plat.unlock(fh)
    info = query(gpus)
    st = gather_state(gpus, ld, info = info)
    cands = []
    for g in gpus:
        c = st["gpus"][g]
        room = (
            min(
                c["total_gb"] - sum(admit_gb(h, time.time()) for h in c["holders"].values()),
                c["free_gb"],
            )
            - HEADROOM_GB
        )
        if room >= gb:
            cands.append((float(c.get("util_mean_5s") or 0.0), -room, g))
    if len(cands) < n:
        return None
    _mkdir_shared(ld)
    with _open_shared(ld / _ws_lock_name()) as fh:
        plat.lock(fh)
        try:
            if local_check_jobs(ld, skip_key = key) + n > LOCAL_CHECK_MAX_JOBS:
                return None
            got = []
            for _u, _r, g in sorted(cands):
                c = st["gpus"][g]
                if try_acquire_card(
                    g,
                    gb,
                    what = what,
                    total_gb = c["total_gb"],
                    free_gb = c["free_gb"],
                    lock_dir = ld,
                    key = key,
                    est_s = est_s,
                    local_check = True,
                ):
                    got.append((g, c["total_gb"]))
                    if len(got) == n:
                        _multi_resv(ld, key, drop = True)
                        return got
            for g, _t in got:
                release(g, lock_dir = ld, key = key)
            return None
        finally:
            plat.unlock(fh)


@contextlib.contextmanager
def acquire_local_multi(
    n,
    gb,
    what = "",
    est_s = None,
    wait_s = 3600,
    poll_s = 15,
    lock_dir = None,
    gpus = None,
    query = None,
):
    """n local cards for one --local-check job; yields ([gpu, ...], env with CUDA_VISIBLE_DEVICES naming
    them). Local only (no ticket, drain or remote attempt): a small check waits its turn, and a card is
    never held while another is awaited, so two such jobs cannot block each other."""
    ld = Path(lock_dir or globals()["lock_dir"]())
    gpus = [str(g) for g in (pool_gpus() if gpus is None else gpus)]
    why = no_local_refusal(gb, False, est_s)
    if why:
        raise RemoteOnly(f"{what or 'this job'} may not take local GPUs ({why})")
    if len(gpus) < n:
        raise RemoteOnly(f"{what or 'this job'} needs {n} GPUs; this host's pool has {len(gpus)}")
    key, started, said = _next_key(), time.time(), 0.0
    try:
        while True:
            got = _take_local_multi(n, gb, what, est_s, key, ld, gpus, query or query_gpus)
            if got:
                break
            now = time.time()
            if now - said >= 60:
                said = now
                _log(
                    f"{what or 'job'}: waiting {now - started:.0f}s for {n} cards with {gb:g} GB each and "
                    f"{n} free --local-check slot(s) (GPU_QUEUE_LOCAL_CHECK_MAX_JOBS {LOCAL_CHECK_MAX_JOBS})"
                )
            if now - started > wait_s:
                raise TimeoutError(
                    f"{what or 'job'}: no {n} cards with {gb:g} GB each in {wait_s / 60:.0f} min"
                )
            time.sleep(poll_s)
    except BaseException:
        with contextlib.suppress(OSError), _open_shared(ld / _ws_lock_name()) as fh:
            plat.lock(fh)
            try:
                _multi_resv(ld, key, drop = True)  # gave up (or was stopped): no longer reserves
            finally:
                plat.unlock(fh)
        raise
    try:
        env = env_for(got[0][0], gb, min(t for _g, t in got))
        env["CUDA_VISIBLE_DEVICES"] = ",".join(g for g, _t in got)
        yield [g for g, _t in got], env
    finally:
        for g, _t in got:
            release(g, lock_dir = ld, key = key)


def try_acquire_card(
    gpu,
    gb,
    exclusive = False,
    what = "",
    pid = None,
    total_gb = None,
    free_gb = None,
    headroom = HEADROOM_GB,
    lock_dir = None,
    key = None,
    est_s = None,
    used_by = None,
    foreign_gb = None,
    foreign = None,
    backfill = False,
    queued_at = None,
    nested = False,
    discount = True,
    local_check = False,
):
    """Reserve `gb` on `gpu` under `key` (default the pid); False if it does not fit / exclusivity
    conflicts / the GPU is quarantined. Re-acquiring an existing key replaces its entry (resize).
    Exclusive: `foreign` (a gather_state entry) is judged by foreign_blocks() and recorded on the lease
    as foreign_at_start; the older `foreign_gb` (blocking above FOREIGN_GB) still works. `backfill`:
    the caller checked (backfill_ok) that this shared job ends before a drained GPU frees for its
    drainer. `queued_at`: the ticket's submit time, which a request nested in this lease inherits; the
    drain check judges it at the ticket's priority (priority(), with its SPT bonus from `est_s`).
    `nested`: an ancestor of the caller already holds `gpu`, so no drain of it can finish before this
    request does; waiting on the drain would only idle the parent's lease.
    `discount` False: the lease always counts its full reservation (see admit_gb)."""
    pid = int(pid or os.getpid())
    key = str(key or pid)
    now = time.time()
    with _locked(gpu, lock_dir) as st:
        if quarantined(st, now):
            return False
        prev = st["holders"].get(key)
        # A GPU a waiting ticket drains takes no NEW or GROWING shared work from anyone else, whichever
        # tool asks (studio_regress, gpu_pool_runner, kld/regression runners): otherwise only
        # gpu_queue.acquire honoured the drain and timing work starved behind the others.
        if (
            not exclusive
            and not backfill
            and not nested
            and (prev is None or gb > float(prev.get("gb", 0)))
            and drained(
                gpu,
                lock_dir,
                pid,
                before = None
                if queued_at is None
                else priority({"t_submit": queued_at, "est_s": est_s, "exclusive": False}),
            )
        ):
            return False
        holders = {k: h for k, h in st["holders"].items() if k != key}
        if exclusive and holders:
            return False
        if exclusive and foreign_gb is not None and foreign_gb > FOREIGN_GB:
            return False
        if exclusive and foreign is not None and foreign_blocks(foreign):
            return False
        if any(h.get("exclusive") for h in holders.values()):
            return False
        # GPU_QUEUE_WS_MAX_GB: this workspace's bookings on the card, this one included, stay under its cap
        cap = ws_max_gb()
        if cap is not None and (exclusive or ws_leased_gb(holders) + gb > cap):
            return False
        leased = sum(admit_gb(h, now) for h in holders.values())
        if total_gb is not None:
            room = total_gb - leased - headroom
            if free_gb is not None:
                room = min(room, free_gb - _pending_gb(holders, used_by, now) - headroom)
            if gb > room:
                return False
        h = {
            "gb": gb,
            "exclusive": bool(exclusive),
            "what": what,
            "t": now,
            "user": _user(),
            "ws": _ws(),
            **owner(pid),
        }
        if est_s:
            h["est_end"] = now + float(est_s)
        if queued_at is not None:
            h["t_submit"] = float(queued_at)
        if backfill:
            h["backfill"] = True
        if nested:
            h["nested"] = True
        if local_check:
            h["local_check"] = True
        if not discount:
            h["no_discount"] = True
        elif prev and prev.get("discount_revoked"):
            h["discount_revoked"] = (
                True  # a resize restarts the observation; a revoked one stays so
            )
        if exclusive and foreign is not None:
            h["foreign_at_start"] = foreign_at(foreign)
        elif exclusive and prev and prev.get("exclusive") and "foreign_at_start" in prev:
            h["foreign_at_start"] = prev["foreign_at_start"]  # a resize keeps the admission record
        st["holders"][key] = h
        return True


def drained(
    gpu,
    ld = None,
    pid = None,
    before = None,
):
    """A live ticket of another process is draining `gpu` (see pick_drain). `before`: the caller's
    own queue priority; a drainer queued behind it does not hold it back."""
    pid = int(pid or os.getpid())
    try:
        return any(
            t.get("drain") is not None
            and str(t["drain"]) == str(gpu)
            and int(t.get("pid") or 0) != pid
            and (before is None or priority(t) < float(before))
            for t in tickets(ld)
        )
    except OSError:
        return False


def release(
    gpu,
    pid = None,
    lock_dir = None,
    key = None,
):
    with _locked(gpu, lock_dir) as st:
        st["holders"].pop(str(key or pid or os.getpid()), None)


_TMP_LEFTOVER = re.compile(r"\.tmp\d+\.\d+$")
TMP_STALE_S = 3600.0


def reclaim(gpus, lock_dir = None):
    for g in gpus:
        with _locked(g, lock_dir):
            pass
    for _t in tickets(lock_dir):  # read_tickets drops dead owners' tickets
        pass
    # a writer killed between write and rename leaves <name>.tmp<pid>.<tid>; a live one renames in ms
    ld = Path(lock_dir) if lock_dir else resolve_lock_dir()
    now = time.time()
    for d in (ld, ld / "switchboard", ld / "switchboard" / "queue"):
        with contextlib.suppress(OSError):
            for f in d.iterdir():
                with contextlib.suppress(OSError):
                    if _TMP_LEFTOVER.search(f.name) and now - f.stat().st_mtime > TMP_STALE_S:
                        f.unlink()


def _user():
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return str(os.getuid()) if hasattr(os, "getuid") else "?"


def env_for(gpu, gb, total_gb):
    frac = min(0.95, max(0.05, (gb + 1.0) / total_gb)) if total_gb else 0.95
    return {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "UNSLOTH_REGRESS_MEM_FRACTION": f"{frac:.3f}",
    }


# ------------------------------------------------------------------ per-lease isolation (run children)
# Imported as `sitecustomize` by every python a `run` child starts (its dir leads PYTHONPATH). It runs
# any other sitecustomize first (a distro's, a venv's), then, without importing torch, arranges for
# torch.cuda.set_per_process_memory_fraction(UNSLOTH_REGRESS_MEM_FRACTION) on every visible device when
# CUDA initialises (torch.cuda._lazy_call; at once if it already has).
MEM_CAP_SITE = r'''
import os as _os
import sys as _sys


def _gq_chain():
    here = _os.path.dirname(_os.path.abspath(__file__))
    try:
        import importlib.machinery
        import importlib.util
        path = [p for p in _sys.path if _os.path.abspath(p or ".") != here]
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
        if spec is not None and spec.origin and _os.path.isfile(spec.origin) and \
                _os.path.dirname(_os.path.abspath(spec.origin)) != here:
            nxt = importlib.util.spec_from_file_location("_gpu_queue_next_sitecustomize", spec.origin)
            mod = importlib.util.module_from_spec(nxt)
            _sys.modules[nxt.name] = mod
            nxt.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001 - the job's own sitecustomize failing must not hide the cap
        print("[gpu_queue] the next sitecustomize failed: %s: %s" % (type(e).__name__, e), file=_sys.stderr)


def _gq_cap(torch):
    try:
        frac = float(_os.environ.get("UNSLOTH_REGRESS_MEM_FRACTION") or 0)
    except ValueError:
        return
    if not 0 < frac < 1 or not hasattr(torch, "cuda") or not hasattr(torch.cuda, "_lazy_call"):
        return

    def cap():
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(frac, i)
    try:
        torch.cuda._lazy_call(cap)
    except Exception:  # noqa: BLE001
        pass


class _GqTorchFinder:
    """Wraps the loader of the top-level `torch` module once, to cap memory after it loads."""

    def find_spec(self, name, path=None, target=None):
        if name != "torch":
            return None
        try:
            _sys.meta_path.remove(self)
        except ValueError:
            return None
        import importlib.util
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _gq_cap(module)
        spec.loader.exec_module = exec_module
        return spec


_gq_chain()
if _os.environ.get("GPU_QUEUE_MEM_CAP", "1") != "0" and _os.environ.get("GPU_QUEUE_LEASE") == "shared":
    if "torch" in _sys.modules:
        _gq_cap(_sys.modules["torch"])
    else:
        _sys.meta_path.insert(0, _GqTorchFinder())
'''


def _private(path, want_dir):
    """`path` is ours alone: no symlink, the right type, owned by this uid, no group / other write
    (a dir: no group / other access at all). Always True where there are no uids (Windows)."""
    st = os.lstat(path)
    if not (stat.S_ISDIR(st.st_mode) if want_dir else stat.S_ISREG(st.st_mode)):
        return False  # lstat: a symlink is neither
    if not hasattr(os, "getuid"):
        return True
    return st.st_uid == os.getuid() and not st.st_mode & (0o077 if want_dir else 0o022)


def mem_cap_dir():
    """A private per-user dir holding MEM_CAP_SITE as sitecustomize.py (written once per content), or
    None. Every python of a shared-lease child imports it, so a dir or file someone else controls
    (pre-created, a symlink, group / other writable) means no cap, never their code. XDG_RUNTIME_DIR
    (already private) first, else the temp dir."""
    tag = hashlib.sha256(MEM_CAP_SITE.encode()).hexdigest()[:12]
    name = f"gpu_queue_site-{os.getuid() if hasattr(os, 'getuid') else 0}-{tag}"
    for base in (os.environ.get("XDG_RUNTIME_DIR"), tempfile.gettempdir()):
        if not base or not os.path.isdir(base):
            continue
        d = Path(base) / name
        f = d / "sitecustomize.py"
        try:
            with contextlib.suppress(FileExistsError):
                os.mkdir(d, 0o700)
            if not _private(d, True):
                continue
            if os.path.lexists(f) and _private(f, False) and f.read_text() == MEM_CAP_SITE:
                return d
            tmp = d / f".sitecustomize.{os.getpid()}.tmp"
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            fd = os.open(
                tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
            )
            with os.fdopen(fd, "w") as fh:
                fh.write(MEM_CAP_SITE)
            os.replace(tmp, f)
            if _private(f, False):
                return d
        except OSError:
            continue
    return None


def with_mem_cap(env, exclusive):
    """env for a run child: a shared lease's python processes cap their CUDA memory at the booking
    (UNSLOTH_REGRESS_MEM_FRACTION), so a wrong --gb OOMs that job rather than a neighbour. An exclusive
    lease has the card alone and is not capped. GPU_QUEUE_MEM_CAP=0 turns it off."""
    out = dict(env)
    out["GPU_QUEUE_LEASE"] = "exclusive" if exclusive else "shared"
    if exclusive or out.get("GPU_QUEUE_MEM_CAP", os.environ.get("GPU_QUEUE_MEM_CAP", "1")) == "0":
        return out
    d = mem_cap_dir()
    if d is not None:
        out["PYTHONPATH"] = os.pathsep.join(
            [str(d)] + [p for p in out.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
    return out


def _worker_scope():
    """worker_scope.py beside this file (repo) or in _lib/ (a workspace), under a private name."""
    import importlib.util

    for p in (HERE / "worker_scope.py", HERE / "_lib" / "worker_scope.py"):
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_gpu_queue_worker_scope", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


_GPU_CPUS = {}


def _cpulist(text):
    out = set()
    for part in str(text).replace(" ", "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def gpu_numa_cpus(
    gpus = None,
    sysfs = "/sys/bus/pci/devices",
    run = None,
):
    """{gpu index: the CPUs local to its NUMA node}: the PCI bus id from nvidia-smi (the shim), then
    sysfs local_cpulist; `nvidia-smi topo -m`'s CPU Affinity column when sysfs has no answer."""
    run = run or nvsmi.run
    out = {}
    try:
        r = run(["--query-gpu=index,pci.bus_id", "--format=csv,noheader"], timeout = 20)
        for line in (r.stdout or "").splitlines():
            idx, _, bus = (x.strip() for x in line.partition(","))
            dom, _, rest = bus.partition(":")
            if not idx.isdigit() or not rest:
                continue
            try:
                with open(
                    os.path.join(sysfs, f"{int(dom, 16):04x}:{rest}".lower(), "local_cpulist")
                ) as fh:
                    out[idx] = _cpulist(fh.read())
            except (OSError, ValueError):
                pass
    except Exception:  # noqa: BLE001
        pass
    if gpus is not None and all(str(g) in out for g in gpus):
        return out
    try:
        r = run(["topo", "-m"], timeout = 20)
        lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in (r.stdout or "").splitlines()]
        head = next((ln for ln in lines if "CPU Affinity" in ln), None)
        if head:
            col = head.split("\t")
            at = next(i for i, c in enumerate(col) if "CPU Affinity" in c)
            for ln in lines:
                cells = ln.split("\t")
                m = re.match(r"GPU(\d+)$", cells[0].strip()) if cells else None
                if m and m.group(1) not in out and len(cells) > at:
                    with contextlib.suppress(ValueError):
                        out[m.group(1)] = _cpulist(cells[at])
    except Exception:  # noqa: BLE001
        pass
    return out


def _sibling_core(c, sys_cpu = "/sys/devices/system/cpu"):
    try:
        with open(f"{sys_cpu}/cpu{c}/topology/thread_siblings_list") as fh:
            return min(_cpulist(fh.read()))
    except (OSError, ValueError):
        return c


def gpu_slice(
    gpu,
    numa = None,
    allowed = None,
    core_of = None,
):
    """`gpu`'s own CPUs: its NUMA node's physical cores (with their sibling threads) split evenly, in
    card order, among the cards on that node; within this process's affinity. [] when unknown."""
    numa = numa if numa is not None else gpu_numa_cpus()
    allowed = set(
        allowed
        if allowed is not None
        else (os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else ())
    )
    core_of = core_of or _sibling_core
    mine = numa.get(str(gpu))
    if not mine:
        return []
    peers = sorted((g for g, c in numa.items() if c == mine), key = int)
    cores = {}
    for c in sorted(mine & allowed):
        cores.setdefault(core_of(c), []).append(c)
    order = sorted(cores)
    if not order:
        return []
    k, i = len(peers), peers.index(str(gpu))
    per = max(1, len(order) // k)
    pick = order[i * per : (i + 1) * per] or order[-per:]
    return sorted(c for core in pick for c in cores[core])


def lease_cpus(
    gpu,
    exclusive,
    env = None,
    numa = None,
    allowed = None,
    core_of = None,
    ws = None,
    pin_dir = None,
):
    """(cpus, pin file) for a run child on `gpu`: its card's whole slice (whole physical cores with
    their sibling threads; other cards have their own slices, so no job crowds another card's). An
    exclusive lease has those cores to itself and records them in worker_scope's host-wide pin ledger
    (codex workers and pytest runs steer around them); the shared tenants of one card share its slice
    (halving it per job only idled cores a lone tenant could use). GPU_QUEUE_CPUS=n gives a shared
    lease n of them instead, the cores the fewest live pins hold (the whole slice with no ledger:
    without one every lease would get the same first n). ([], None) when off (GPU_QUEUE_CPUSET=0) or
    the topology is unknown."""
    env = os.environ if env is None else env
    if env.get("GPU_QUEUE_CPUSET", "1") == "0" or not hasattr(os, "sched_setaffinity"):
        return [], None
    sl = gpu_slice(gpu, numa, allowed, core_of)
    if not sl:
        return [], None
    try:
        n = (
            len(sl)
            if exclusive
            else max(4, min(len(sl), int(env.get("GPU_QUEUE_CPUS") or len(sl))))
        )
    except ValueError:
        n = len(sl)
    if n >= len(sl) and not exclusive:
        return sl, None
    ws = ws or _worker_scope()
    d = pin_dir if pin_dir is not None else (ws.pin_dir(env) if ws else None)
    if ws is None or d is None:
        return sl, None
    if exclusive:
        # the whole slice, recorded so pytest / codex pins steer around these cores
        me = f"{os.getpid()}-{ws._start_time(os.getpid())}"
        path = os.path.join(str(d), f"{me}.pin")
        try:
            with open(path + ".tmp", "w") as fh:
                fh.write(",".join(map(str, sl)))
            os.replace(path + ".tmp", path)
        except OSError:
            path = None
        return sl, path
    try:
        return ws.claim_pin(n, str(d), cpus = sl)
    except Exception:  # noqa: BLE001
        return sl, None


def with_cpus(env, cpus):
    """env with thread / job counts sized to the child's cpuset (the caller's own settings win)."""
    if not cpus:
        return dict(env)
    ws = _worker_scope()
    if ws is not None:
        return ws.build_env(env, len(cpus))
    out = dict(env)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        out.setdefault(k, str(len(cpus)))
    return out


def timing_locally(
    gb,
    est_s,
    gpus = None,
    ld = None,
    state = None,
    now = None,
):
    """(True, why) when an --exclusive job without --b200 should time on a local B200: a card is free
    now, or predicted free within OFFLOAD_S, and the MAX_EXCL cap has (or will have) room by then;
    else (False, why) and it goes to Colab / Kaggle."""
    now = now or time.time()
    try:
        if state is None:
            gpus = pool_gpus() if gpus is None else gpus
            if not gpus:
                return False, "no local GPU in this session's pool"
            state = gather_state(gpus, ld, info = query_gpus(gpus), apps = query_apps())
        wait = predict_wait(gb, True, now = now, state = state, est_s = est_s)
    except Exception as e:  # noqa: BLE001
        return False, f"no local GPU reading ({type(e).__name__})"
    if MAX_EXCL:
        # cap slots: each exclusive lease frees one at its predicted end, empty ones are free now; every
        # waiting exclusive ticket is ahead of a new one and takes the earliest slot for its own est_s
        slots = sorted(
            min(_holder_end(h, now) for h in inf["holders"].values() if h.get("exclusive"))
            for inf in state.get("gpus", {}).values()
            if any(h.get("exclusive") for h in inf["holders"].values())
        )
        slots = sorted(
            slots[len(slots) - MAX_EXCL :]
            if len(slots) > MAX_EXCL
            else slots + [now] * (MAX_EXCL - len(slots))
        )
        for t in sorted((t for t in state.get("tickets", []) if t.get("exclusive")), key = priority):
            slots[0] += float(t.get("est_s") or DEFAULT_EST_S[True])
            slots.sort()
        wait = max(wait, slots[0] - now)
    if wait <= 0:
        return True, "a local B200 is free now"
    if wait <= OFFLOAD_S:
        return True, f"a local B200 is predicted free in ~{wait / 60:.0f} min"
    return False, (
        "no local B200 can take it"
        if math.isinf(wait)
        else f"no local B200 free within {OFFLOAD_S / 60:.0f} min (predicted ~{wait / 60:.0f} min)"
    )


# ------------------------------------------------------------------ pure placement (planning)
def plan(
    items,
    gpus_info,
    existing = None,
    headroom = HEADROOM_GB,
):
    """items: [{"name", "gb", "perf": bool}] -> {name: gpu | None}. Perf first, each on an idle GPU;
    the rest best-fit decreasing. existing: {gpu: {"leased_gb", "exclusive", "holders": n}}."""
    existing = existing or {}
    room, busy = {}, {}
    for g, inf in gpus_info.items():
        ex = existing.get(g, {})
        cap = inf["total_gb"] - ex.get("leased_gb", 0.0)
        room[g] = min(cap, inf.get("free_gb", cap)) - headroom
        busy[g] = ex.get("holders", 0) > 0 or ex.get("exclusive", False)
    placed, exclusive_taken = {}, {g for g in room if existing.get(g, {}).get("exclusive")}
    for it in [i for i in items if i.get("perf")]:
        g = next(
            (
                g
                for g in sorted(room, key = lambda g: -room[g])
                if not busy[g] and g not in exclusive_taken and room[g] >= it["gb"]
            ),
            None,
        )
        placed[it["name"]] = g
        if g is not None:
            exclusive_taken.add(g)
    for it in sorted([i for i in items if not i.get("perf")], key = lambda i: -i["gb"]):
        g = next(
            (
                g
                for g in sorted(room, key = lambda g: room[g])  # tightest fit first
                if g not in exclusive_taken and room[g] >= it["gb"]
            ),
            None,
        )
        placed[it["name"]] = g
        if g is not None:
            room[g] -= it["gb"]
    return placed


# ------------------------------------------------------------------ queue tickets
def _queue_dir(ld = None):
    d = state_dir(ld) / "queue"
    _mkdir_shared(d)
    return d


def spt_bonus(t):
    """Seconds of priority a shared ticket gets for being short (see SPT_MAX_S)."""
    try:
        est = float(t.get("est_s") or 0)
    except (TypeError, ValueError):
        est = 0.0
    if t.get("exclusive") or est <= 0 or SPT_MAX_S <= 0:
        return 0.0
    return SPT_MAX_S * max(0.0, 1.0 - est / SPT_REF_S)


def priority(t):
    return float(t["t_submit"]) - (EXCL_PRIORITY_S if t.get("exclusive") else 0.0) - spt_bonus(t)


def tickets(ld = None):
    """Live waiting tickets, highest priority first; dead owners' tickets are removed."""
    out = []
    for p in _queue_dir(ld).glob("*.json"):
        try:
            t = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if not holder_alive(t.get("pid", 0), t):
            with contextlib.suppress(OSError):
                p.unlink()
            continue
        t["_path"] = str(p)
        out.append(t)
    return sorted(out, key = priority)


def write_ticket(t, ld = None):
    t = {k: v for k, v in t.items() if not k.startswith("_")}
    _write_shared(_queue_dir(ld) / f"{t['id']}.json", t)


def drop_ticket(tid, ld = None):
    with contextlib.suppress(OSError):
        (_queue_dir(ld) / f"{tid}.json").unlink()


def drained_by_ahead(me, all_tickets):
    """GPUs a higher-priority ticket is draining."""
    mp = priority(me)
    return {
        t["drain"]
        for t in all_tickets
        if t.get("id") != me.get("id") and t.get("drain") is not None and priority(t) < mp
    }


# ------------------------------------------------------------------ wait prediction
def _holder_end(h, now):
    end = h.get("est_end")
    if end is None:
        end = float(h.get("t", now)) + DEFAULT_EST_S[bool(h.get("exclusive"))]
    return end if end > now else now + OVERDUE_S


def _fits(g, gb, exclusive, gs, running, headroom):
    inf = gs[g]
    mine = [r for r in running if r["gpu"] == g]
    if any(r["exclusive"] for r in mine):
        return False
    if exclusive:
        return (
            not mine
            and not foreign_blocks(inf)
            and inf["total_gb"] - inf.get("foreign_gb", 0.0) - headroom >= gb
        )
    used = sum(r["gb"] for r in mine) + inf.get("foreign_gb", 0.0)
    return inf["total_gb"] - used - headroom >= gb


def simulate(
    state,
    me,
    now = None,
    headroom = HEADROOM_GB,
    horizon = 64,
):
    """Predicted start (epoch s) of ticket `me` or math.inf.

    state = {"gpus": {g: {"total_gb", "foreign_gb", "holders": {key: holder}}}, "tickets": [ahead...]}.
    Holders release at est_end; tickets ahead (priority order) then `me` are placed greedily at each
    release event, shared best-fit, exclusive on an empty GPU, drain GPUs of tickets ahead skipped."""
    now = now or time.time()
    gs = state.get("gpus", {})
    if not gs:
        return math.inf
    running = [
        {
            "gpu": g,
            "gb": admit_gb(h, now),
            "exclusive": bool(h.get("exclusive")),
            "end": _holder_end(h, now),
        }
        for g, inf in gs.items()
        for h in inf.get("holders", {}).values()
    ]
    queue = [dict(t) for t in sorted(state.get("tickets", []), key = priority)] + [dict(me, _me = True)]
    t = now
    for _ in range(horizon + len(queue)):
        running = [r for r in running if r["end"] > t]
        drained = set()
        for q in list(queue):
            cands = [
                g
                for g in gs
                if g not in drained
                and _fits(g, float(q["gb"]), bool(q.get("exclusive")), gs, running, headroom)
            ]
            if cands:
                used = {g: sum(r["gb"] for r in running if r["gpu"] == g) for g in cands}
                room = {
                    g: gs[g]["total_gb"] - used[g] - gs[g].get("foreign_gb", 0.0) for g in cands
                }
                if q.get("exclusive"):
                    g = min(cands, key = lambda g: (-room[g], g))
                else:  # admission's rule: spread, an empty card kept per drain-less timing ticket
                    busy = {r["gpu"] for r in running}
                    protect = protected_cards(
                        [x for x in queue if x is not q],
                        {
                            c: gs[c]["total_gb"] - gs[c].get("foreign_gb", 0.0) - headroom
                            for c in gs
                            if c not in busy and not foreign_blocks(gs[c])
                        },
                        q,
                    )
                    g = min(
                        cands,
                        key = lambda g: shared_order(
                            g, room[g], gs[g].get("util_mean_5s"), True, g in protect
                        ),
                    )
                if q.get("_me"):
                    return t
                running.append(
                    {
                        "gpu": g,
                        "gb": float(q["gb"]),
                        "exclusive": bool(q.get("exclusive")),
                        "end": t + float(q.get("est_s") or DEFAULT_EST_S[bool(q.get("exclusive"))]),
                    }
                )
                queue.remove(q)
            elif q.get("drain") is not None:
                drained.add(q["drain"])
        if not running:
            return math.inf  # nothing will ever free: does not fit any GPU
        t = min(r["end"] for r in running)
    return math.inf


def unleased_gb(inf, holders):
    """Memory in use on a card beyond its leases (the foreign estimate when no process is listed)."""
    used = float(inf.get("total_gb") or 0.0) - float(inf.get("free_gb") or 0.0)
    return max(0.0, used - sum(float(h.get("gb", 0)) for h in holders.values()))


def gather_state(
    gpus,
    ld = None,
    info = None,
    apps = None,
    now = None,
):
    """Snapshot for simulate(): holders per GPU, foreign usage (compute pids outside every holder's
    process tree), and the waiting tickets."""
    info = info if info is not None else query_gpus(gpus)
    apps = apps if apps is not None else {}
    # Each holder's own tree (Linux walks /proc children); one whole-host table only where it cannot,
    # since a waiter runs this every tick and the table is every process on the host.
    table = plat.process_table() if apps and not plat.walks_children() else None
    out = {}
    for g in gpus:
        hs = leases(g, ld)
        inf = info.get(g, {"total_gb": 0.0, "free_gb": 0.0})
        mine = set()
        for k in hs:
            mine |= plat.descendants(_key_pid(k), table) if apps else {_key_pid(k)}
        foreign = sum(u for p, u in apps.get(g, []) if p not in mine and u >= FOREIGN_IGNORE_GB)
        if not apps.get(
            g
        ):  # no process view of this card: whatever is used beyond the leases is foreign
            foreign = unleased_gb(inf, hs)
        out[g] = {
            "total_gb": inf["total_gb"],
            "free_gb": inf.get("free_gb", 0.0),
            "foreign_gb": foreign,
            "util": inf.get("util"),
            "util_max_5s": inf.get("util_max_5s", inf.get("util")),
            "util_mean_5s": inf.get("util_mean_5s"),
            "holders": hs,
        }
    return {"gpus": out, "tickets": tickets(ld)}


def predict_wait(
    gb,
    exclusive = False,
    gpus = None,
    now = None,
    state = None,
    est_s = None,
    me = None,
):
    """Seconds until a new request (or ticket `me`) would start locally, math.inf when never."""
    now = now or time.time()
    if state is None:
        state = gather_state(gpus if gpus is not None else pool_gpus())
    me = me or {"id": "_new", "gb": gb, "exclusive": exclusive, "est_s": est_s, "t_submit": now}
    ahead = [
        t
        for t in state.get("tickets", [])
        if t.get("id") != me.get("id") and priority(t) < priority(me)
    ]
    start = simulate({**state, "tickets": ahead}, me, now = now)
    return max(0.0, start - now)


def drain_ready_at(
    inf,
    t,
    now = None,
):
    """When GPU `inf` (a gather_state entry) frees enough for ticket `t`, from its holders' ends."""
    now = now or time.time()
    hs = inf.get("holders", {}).values()
    if t.get("exclusive"):
        return max([_holder_end(h, now) for h in hs], default = now)
    need = float(t["gb"]) - (
        inf["total_gb"]
        - HEADROOM_GB
        - inf.get("foreign_gb", 0.0)
        - sum(admit_gb(h, now) for h in hs)
    )
    ready = now
    for h in sorted(hs, key = lambda h: _holder_end(h, now)):
        if need <= 0:
            break
        need -= admit_gb(h, now)
        ready = _holder_end(h, now)
    return ready


def backfill_ok(
    g,
    inf,
    me,
    ahead,
    now = None,
):
    """`me` (shared, with its own est_s) may take GPU `g` that tickets in `ahead` drain: it ends,
    stretched by BACKFILL_MARGIN, before `g` frees for the earliest of them, so none starts later."""
    now = now or time.time()
    if me.get("exclusive") or not me.get("est_s"):
        return False
    drainers = [t for t in ahead if str(t.get("drain")) == str(g)]
    if not drainers:
        return True
    ready = min(drain_ready_at(inf, t, now) for t in drainers)
    return now + float(me["est_s"]) * BACKFILL_MARGIN <= ready


def pick_drain(
    state,
    me,
    now = None,
    avoid = (),
):
    """The GPU that frees soonest for `me` among those no ticket ahead is draining and `avoid`
    (GPUs `me`'s own ancestors hold) leaves out (None: none fits)."""
    now = now or time.time()
    taken = drained_by_ahead(me, state.get("tickets", [])) | {str(g) for g in avoid}
    best = None
    for g, inf in state.get("gpus", {}).items():
        if g in taken or inf["total_gb"] - HEADROOM_GB - inf.get("foreign_gb", 0.0) < float(
            me["gb"]
        ):
            continue
        if me.get("exclusive") and foreign_blocks(inf):
            continue
        t = drain_ready_at(inf, me, now)
        if best is None or (t, g) < best:
            best = (t, g)
    return best[1] if best else None


def ancestor_pids(pid = None, table = None):
    """Pids of every ancestor of `pid` (this process when None), init excluded."""
    pid = int(pid or os.getpid())
    table = plat.process_table() if table is None else table
    chain, p = set(), table.get(pid)
    while p and p not in chain and p != 1:
        chain.add(p)
        p = table.get(p)
    return chain


def ancestor_leases(
    gpus,
    ld = None,
    pid = None,
    table = None,
):
    """{gpu: holder} for leases held by an ancestor of `pid` (this process when None): a request
    made from inside a running lease."""
    chain = ancestor_pids(pid, table)
    out = {}
    for g in gpus:
        for k, h in leases(g, ld).items():
            if _key_pid(k) in chain:
                out[g] = h
    return out


# ------------------------------------------------------------------ acquire
_SEQ = [0]
GRANT = (
    threading.local()
)  # .last: {gpu, key, lock_dir} of the lease acquire() is yielding in this thread
_SEQ_LOCK = threading.Lock()


def _next_key():
    with _SEQ_LOCK:
        _SEQ[0] += 1
        return f"{os.getpid()}:{_SEQ[0]}"


# How files reach the remote GPU, in `run --help` and every usage error (scan 12-12: 197 `run --help` calls
# grepped for file|remote|ship|worktree|cwd). remote_job_from_cmd -> remote_pack.build / finish.
RUN_FILES_NOTE = (
    "Files: an offloaded command ships with its files automatically (remote_pack.py), from the "
    "cwd: the script or test files, their workspace imports and conftest chain, and the paths its "
    "arguments name; there is no --file flag. Files it writes come back to the same paths. "
    "--remote-cmd CMD runs CMD there instead, packed the same way; a .ipynb goes as itself."
)
PORTABLE_ERR = "not portable: the command must run a .py script or .ipynb (or pass --remote-cmd)"
LAST_REMOTE = {}  # the last remote attempt that did not run it: {"status", "reason", "never", ...}
PERMANENT_REMOTE = ("MANUAL", "UNAVAILABLE")  # statuses a retry cannot change (besides `never`)


def remote_permanent(last = None):
    """True when the last failed remote attempt cannot succeed on a retry: cloud_pool's `never`
    (no tier fits these settings), a MANUAL hand-back (AMD CI), no cloud_pool, or a packing / dispatch
    exception (a bug or a refusal to ship, which the next attempt repeats)."""
    last = LAST_REMOTE if last is None else last
    return bool(
        last.get("never") or last.get("status") in PERMANENT_REMOTE or last.get("exception")
    )


def colab_refused(r):
    """True when a remote attempt that did not run the job ended on Colab refusing it (credits,
    entitlement, too many sessions: `refusal`) or failing to provision a VM (`provision`). A full
    slot, a cost-ceiling hold, a missing pin or a Kaggle result is not Colab refusing the job."""
    r = r if isinstance(r, dict) else {}
    if r.get(
        "colab_refused"
    ):  # cloud_pool: a cold Colab candidate refused before a later one failed
        return True
    return r.get("backend") != "kaggle" and bool(r.get("refusal") or r.get("provision"))


def remote_retry_delay(n, hint = None):
    """Seconds before remote-only retry `n` (1 = after the first failure): REMOTE_ONLY_RETRY_S doubling
    to REMOTE_ONLY_RETRY_MAX_S, or sooner when cloud_pool's retry_after_s (earliest bench end) is."""
    d = min(REMOTE_ONLY_RETRY_MAX_S, REMOTE_ONLY_RETRY_S * 2 ** max(0, n - 1))
    with contextlib.suppress(TypeError, ValueError):
        if hint is not None and float(hint) >= 0:
            d = min(d, float(hint) + 5.0)
    return max(REMOTE_RETRY_MIN_S, d)


def remote_job_from_cmd(
    cmd,
    gb,
    dtype = None,
    est_s = None,
    perf = False,
    job_class = "train",
    what = "",
    sig = None,
    whole_kernel = False,
    multi_gpu = False,
    remote_reqs = (),
    gb_exact = False,
):
    """cloud_pool.dispatch job for `cmd`, None for an empty command. A notebook goes as itself; any
    other command (python x.py, -m mod, pytest, bash x.sh, a binary on PATH) is packed lazily with the
    workspace files it needs (remote_pack.py) when a remote attempt starts: `_materialize`.
    `share`: may join a running Colab worker beside other jobs (never for perf / whole-machine work)."""
    full = list(cmd)
    cmd = list(cmd)
    if cmd and (os.path.basename(cmd[0]).startswith("python") or cmd[0] == sys.executable):
        cmd = cmd[1:]
        while cmd and cmd[0] in ("-u", "-B", "-O"):
            cmd = cmd[1:]
    if not cmd:
        return None
    job = {
        "gb": float(gb),
        "perf": bool(perf),
        "class": {"generate": "decode"}.get(job_class, job_class),
        "what": what,
        "sig": sig,
        "share": not (perf or multi_gpu),
    }  # whole_kernel: Kaggle only
    if whole_kernel:
        job["whole_kernel"] = True
    if multi_gpu:
        job["multi_gpu"] = True
    if gb_exact:
        job["gb_exact"] = True  # --gb-exact: the pool never books it by a measured peak either
    if os.path.isfile(cmd[0]) and cmd[0].endswith(".ipynb"):
        job["notebook"] = os.path.abspath(cmd[0])
    else:
        # Packed with its workspace subset, outputs and exit code coming back (remote_pack.py). Built on
        # the first remote attempt, so a job that runs locally never pays for it.
        job["_sb_pack"] = {
            "cmd": full,
            "cwd": os.getcwd(),
            "ws": os.environ.get("WORKSPACE") or os.getcwd(),
            "reqs": list(remote_reqs or ()),
        }
    if dtype:
        job["dtype"] = dtype
    if est_s:
        job["est_s"] = float(est_s)
    return job


REMOTE_DONE = (
    "PASS",
    "FAIL",
)  # anything else (NO_REMOTE_FIT, INFRA, MANUAL, CANCELLED): stay local


# The pool modules an offload loop runs in-process, dependencies first. A loop started before a deploy kept the old
# code for hours (12-17: a Vast job lost its output 2 h after #1347 fixed that, on a signature first sent before it).
_POOL_MODULES = ("dep_hints", "remote_pack", "notebook_cloud_run", "cloud_vast", "cloud_pool")
_POOL_MTIMES = {}
POOL_RELOAD_SETTLE_S = (
    10.0  # a checkout still being written (newest file younger than this) waits a round
)


def _pool_file(mod):
    f = getattr(mod, "__file__", None)
    try:
        return f, os.stat(f).st_mtime if f else None
    except OSError:
        return f, None


def _refresh_pool_modules(now = None):
    """Reload the pool modules already imported whose source changed since this process loaded (or first saw)
    them, so a long-lived offload loop dispatches with the deployed code. Every changed file must compile first and
    be older than POOL_RELOAD_SETTLE_S (a fast-forward still writing files is left for the next dispatch); a reload
    that raises keeps the rest as they were. GPU_QUEUE_POOL_RELOAD=0 turns it off. Returns the reloaded names."""
    if os.environ.get("GPU_QUEUE_POOL_RELOAD", "1") == "0":
        return []
    now = time.time() if now is None else now
    changed = []
    for name in _POOL_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        path, mt = _pool_file(mod)
        if mt is None:
            continue
        seen = _POOL_MTIMES.setdefault(name, mt)
        if mt != seen:
            changed.append((name, mod, path, mt))
    if not changed or any(now - mt < POOL_RELOAD_SETTLE_S for _n, _m, _p, mt in changed):
        return []
    for _name, _mod, path, _mt in changed:
        try:
            with open(path, encoding = "utf-8") as fh:
                compile(fh.read(), path, "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            _log(
                "pool code changed but %s does not compile (%s): keeping the loaded copy"
                % (path, exc)
            )
            return []
    import importlib

    done = []
    for name, mod, _path, mt in changed:
        try:
            importlib.reload(mod)
        except Exception as exc:  # noqa: BLE001 - keep dispatching with what is loaded
            _log("reload of %s failed (%s): keeping the loaded copy" % (name, str(exc)[:200]))
            break
        _POOL_MTIMES[name] = mt
        done.append(name)
    if done:
        _log("pool code changed on disk: reloaded %s" % ", ".join(done))
    return done


def _dispatch(remote_job, gate = None):
    import cloud_pool  # noqa: F401  lazy: optional, and imports notebook_cloud_run
    _refresh_pool_modules()
    return cloud_pool.dispatch(remote_job, gate = gate)


def should_offload(
    waited,
    wait,
    warm = False,
):
    """Local first: never at t=0 on a prediction alone. `wait` = predicted remaining (inf = unknown).
    warm: a running Colab worker can take the job now, so the earlier OFFLOAD_WARM_S rule applies."""
    if waited >= OFFLOAD_S:
        return True
    if warm and waited >= OFFLOAD_WARM_S and not math.isinf(wait) and wait >= OFFLOAD_WARM_PRED_S:
        return True
    return waited >= OFFLOAD_MIN_WAIT_S and not math.isinf(wait) and wait >= OFFLOAD_PRED_S


_WARM_CACHE = {}


def _read_workers():
    """The Colab pool's worker records, read without its lock (a snapshot is enough for a hint)."""
    try:
        import cloud_pool

        # the shared dir is world-writable: never through a link, never blocking on a FIFO, a regular
        # file only (cloud_pool._open_shared_regular's rules)
        fd = os.open(str(cloud_pool.workers_path()), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding = "utf-8") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None, {}
            st = json.loads(fh.read() or "{}")
    except Exception:  # noqa: BLE001 - no pool, no file, mid-write
        return None, {}
    ws = st.get("workers") if isinstance(st, dict) else None
    return cloud_pool, (ws if isinstance(ws, dict) else {})


def warm_worker_fits(job, now = None):
    """True when a Colab worker that is already running could take this shared job now: a BUSY
    shared worker with room (cloud_pool.joinable_workers) or an IDLE one whose tier fits. Cached
    WARM_CACHE_S per (gb, ram, dtype); False for a job that may not share."""
    if not job or not job.get("share") or os.environ.get("COLAB_SHARE", "1") == "0":
        return False
    now = time.time() if now is None else now
    gb, ram = float(job.get("gb") or 0), float(job.get("ram_gb") or 0)
    dtype = job.get("dtype")
    # a measured workload (its sig) may join at a smaller share booking, unless something rules that out:
    # cached apart per signature and per booking eligibility (--gb-exact, timing, share)
    elig = tuple(
        bool(job.get(k)) for k in ("gb_exact", "perf", "multi_gpu", "no_share", "whole_kernel")
    )
    key = (gb, ram, dtype) + ((job["sig"],) + elig if job.get("sig") else ())
    hit = _WARM_CACHE.get(key)
    if hit and now - hit[0] < WARM_CACHE_S:
        return hit[1]
    ok = False
    cp, ws = _read_workers()
    if cp is not None and ws:
        try:
            tiers = cp.load_tiers()
        except Exception:  # noqa: BLE001
            tiers = {}
        # dispatch's default ("any": fp16 tiers too) and spellings (half, bf16-real)
        filt, norm = getattr(cp, "dtype_filter", None), getattr(cp, "_norm_dtype", None)
        dtype = filt(dtype) if filt else norm(dtype) if norm else (dtype or "bf16")
        ready = getattr(cp, "account_ready", None)
        join = getattr(cp, "joinable_workers", None)
        # what dispatch books beside others: a measured peak's share_gb (and RAM from the ask), so the
        # probe and the dispatcher agree on joining a busy worker
        jgb, jram = gb, ram
        with contextlib.suppress(Exception):
            b = getattr(cp, "share_booking", lambda _j: None)(cp._job_defaults(job))
            if b:
                jgb, jram = b
        pairs = set()
        for w in ws.values():
            if not isinstance(w, dict):
                continue
            t = tiers.get(w.get("tier")) or {}
            if dtype not in (t.get("dtypes") or ()):
                continue
            try:
                if ready is not None and not ready(w.get("account")):
                    continue  # this unix user is not logged in to that account
            except Exception:  # noqa: BLE001
                continue
            if w.get("state") == "IDLE" and not w.get("needs_clean"):
                ok = ok or (
                    float(t.get("vram_gb") or 0) >= gb + 1.5
                    and (not ram or float(t.get("ram_gb") or 0) >= ram + 2)
                )
            elif (
                w.get("state") == "BUSY"
                and w.get("mode") == "shared"
                and float(t.get("vram_gb") or 0) >= gb
                and (not ram or float(t.get("ram_gb") or 0) >= ram)
            ):
                # the tier must fit what the job ASKED for (select_tier's order) before a smaller share
                # booking may join a busy worker on it
                pairs.add((w.get("tier"), w.get("account")))
        if not ok and join is not None:
            for tier, account in sorted(pairs, key = str):
                try:
                    if join(tier, account, jgb, jram):
                        ok = True
                        break
                except Exception:  # noqa: BLE001 - an older / newer cloud_pool: no warm hint
                    break
    _WARM_CACHE[key] = (now, ok)
    return ok


class RemoteAttempt(threading.Thread):
    """cloud_pool.dispatch in the background with a cancel gate, so the local ticket keeps queueing."""

    def __init__(self, remote_job, what):
        super().__init__(daemon = True)
        self.remote_job, self.what, self.result = remote_job, what, None
        self.cancel, self.started_ev = threading.Event(), threading.Event()
        self.start()

    # cloud_pool.Gate protocol
    @property
    def started(self):
        return self.started_ev

    def cancelled(self):
        return self.cancel.is_set() and not self.started_ev.is_set()

    def run(self):
        self.result = _try_remote(self.remote_job, self.what, gate = self)

    def done(self):
        return not self.is_alive()


def exclusive_waiting(tks, me = None):
    """An exclusive ticket other than `me` is queued (placement itself uses protected_cards)."""
    mid = (me or {}).get("id")
    return any(t.get("exclusive") and t.get("id") != mid for t in tks)


def protected_cards(
    tks,
    empty,
    me = None,
):
    """Empty cards kept for timing work: one per exclusive ticket other than `me` that waits with no
    drain target (held back by the MAX_EXCL cap, or a studio_regress perf job before its drain), each
    the highest-numbered card in `empty` ({card with no lease timing work could use: usable GB}) that
    fits it. A ticket with a drain target is protected by drained() on that card. Best fit on every
    card used to do this job and stacked a whole burst onto one card while the rest idled."""
    mid = (me or {}).get("id")
    free = sorted(empty, key = lambda g: (len(str(g)), str(g)), reverse = True)
    out = set()
    for t in tks:
        if t.get("exclusive") and t.get("id") != mid and t.get("drain") is None:
            g = next(
                (g for g in free if g not in out and empty[g] >= float(t.get("gb") or 0)), None
            )
            if g is not None:
                out.add(g)
    return out


def shared_order(
    g,
    room,
    util_mean,
    spread = True,
    protected = False,
):
    """Sort key for shared placement: spread = least busy, then most room; else best fit. A protected
    card (protected_cards) comes last, tightest first: used only when nothing else fits."""
    if protected:
        return (1, room, g)
    return (0, util_mean or 0.0, -room, g) if spread else (0, room, g)


def _attempt(
    gpus,
    gb,
    exclusive,
    what,
    key,
    est_s,
    me,
    ld,
    query = query_gpus,
    apps_fn = query_apps,
    discount = True,
):
    """One placement pass: (gpu, total_gb) or None."""
    info = query(gpus)
    apps = apps_fn() if exclusive else {}
    st = gather_state(gpus, ld, info = info, apps = apps)
    skip = drained_by_ahead(me, st["tickets"])
    ahead = [t for t in st["tickets"] if t.get("id") != me.get("id") and priority(t) < priority(me)]
    now = time.time()
    backfill = set()
    cands = []
    for g in gpus:
        if g in skip:
            if not backfill_ok(g, st["gpus"][g], me, ahead, now):
                continue
            backfill.add(g)
        s = st["gpus"][g]
        room = (
            min(s["total_gb"] - sum(admit_gb(h, now) for h in s["holders"].values()), s["free_gb"])
            - HEADROOM_GB
        )
        if exclusive and s["holders"]:
            continue
        if room >= gb:
            cands.append((room, g))
    # exclusive: the emptiest card; shared: spread, keeping one empty card per waiting timing ticket
    # that has no drain target (protected_cards) for last
    protect = (
        set()
        if exclusive
        else protected_cards(
            st["tickets"],
            {
                g: min(st["gpus"][g]["total_gb"], st["gpus"][g]["free_gb"]) - HEADROOM_GB
                for g in gpus
                if not st["gpus"][g]["holders"] and not foreign_blocks(st["gpus"][g])
            },
            me,
        )
    )
    cands.sort(
        key = lambda x: (-x[0], x[1])
        if exclusive
        else shared_order(x[1], x[0], st["gpus"][x[1]].get("util_mean_5s"), True, x[1] in protect)
    )
    for _room, g in cands:
        s = st["gpus"][g]
        if try_acquire(
            g,
            gb,
            exclusive,
            what,
            total_gb = s["total_gb"],
            free_gb = s["free_gb"],
            lock_dir = ld,
            key = key,
            est_s = est_s,
            foreign = s if exclusive else None,
            backfill = g in backfill,
            queued_at = me.get("t_submit"),
            discount = discount,
            nested = g in (me.get("nested_in") or ()),
        ):
            if g in backfill:
                _log(
                    f"{what or 'job'}: backfilled onto GPU {g} (ends before its drainer can start)"
                )
            return g, s["total_gb"]
    return None


@contextlib.contextmanager
def acquire(
    gb,
    exclusive = False,
    what = "",
    est_s = None,
    dtype = None,
    wait_s = 3600,
    poll_s = 15,
    env = None,
    avoid = (),
    offload = "never",
    remote_job = None,
    lock_dir = None,
    query = None,
    apps_fn = None,
    gpus = None,
    discount = True,
):
    """Block until a host GPU can take `gb` (exclusive if asked); yield (gpu, env). No GPU pool or
    gb <= 0: (None, {}), run unpinned. With offload auto (portable remote_job given) or force, a
    predicted local wait >= OFFLOAD_S dispatches to cloud_pool and yields ("remote", {"result": r})."""
    ld = lock_dir
    gpus = [g for g in (pool_gpus(env) if gpus is None else gpus) if g not in set(map(str, avoid))]
    if (not gpus or gb <= 0) and offload != "force":
        yield None, {}
        return
    query = query or query_gpus
    apps_fn = apps_fn or query_apps
    key = _next_key()
    started = time.time()
    deadline = started + wait_s
    me = {
        "id": uuid.uuid4().hex[:12],
        "pid": os.getpid(),
        **owner(),
        "gb": gb,
        "exclusive": bool(exclusive),
        "dtype": dtype,
        "est_s": est_s,
        "t_submit": started,
        "what": what,
        "user": _user(),
        "ws": _ws(),
    }
    if LOCAL_CHECK["on"]:
        me["local_check"] = True
    try:
        parents = ancestor_leases(gpus, ld)
    except Exception:  # noqa: BLE001 -- a missing process view only loses the inheritance
        parents = {}
    if parents:
        # Nested in a running lease: that lease waits on this request, so it keeps the lease's place.
        me["t_submit"] = min(
            [started] + [float(h.get("t_submit", h.get("t", started))) for h in parents.values()]
        )
        me["nested_in"] = sorted(parents)
    # --no-local-gpu: no local card at all (try_acquire refuses every one), so there is nothing local
    # to wait for: remote at once when it can go, else say so.
    why_local = no_local_refusal(gb, exclusive, est_s)
    if why_local:
        if remote_job is not None and offload != "never":
            offload = "force"
        else:
            src = "--no-local-gpu" if no_local_gpu() else "GPU_QUEUE_WS_MAX_GB"
            raise RemoteOnly(
                f"{src}: {what or 'this job'} may not take a local GPU ({why_local}) and has "
                f"no remote form; run it from a session without {src}"
            )
    ticketed, said, hinted = False, 0.0, False
    remote, next_remote = None, 0.0  # next_remote: earliest time a new remote attempt may start
    warm_retry = 0.0  # a failed warm-only attempt backs off the warm path alone
    remote_was_warm = False
    remote_fails = 0  # cold attempts that did not run it (the remote-only backoff)
    colab_refusals = 0  # of those, Colab refusing or failing to provision (sent to cloud_pool)
    local_only = offload == "never" or not remote_job
    try:
        while True:
            now = time.time()
            waited = now - started
            if remote is not None and remote.done():
                r, remote = remote.result, None
                if r is not None:
                    if ticketed:
                        drop_ticket(me["id"], ld)
                        ticketed = False
                    yield "remote", {"result": r}
                    return
                benched = remote_benched_delay()
                if not remote_was_warm and benched is None:  # BENCHED tried no machine: no attempt
                    remote_fails += 1
                    if LAST_REMOTE.get("colab_refused"):
                        colab_refusals += 1
                if benched is not None:
                    # every tier that fits is benched / paused: nothing remote before the soonest bench
                    # end, so no new ask until then (said once by _try_remote), or give up now when
                    # that is past the budget
                    if now + benched > deadline:
                        LAST_REMOTE["benched_out"] = True
                        _log(
                            f"{what or 'job'}: every remote tier that can run it stays benched until "
                            f"{_clock_text(now + benched)}, past the --wait-min budget "
                            f"({max(0.0, deadline - now) / 60:.0f} min left); giving up"
                        )
                        if offload == "force" and (not gpus or gb <= 0):
                            yield None, {}
                            return
                        local_only = True
                    else:
                        next_remote = max(next_remote, now + benched)
                        if offload == "force" and (not gpus or gb <= 0):
                            time.sleep(min(poll_s, benched))
                            continue
                elif offload == "force" and (not gpus or gb <= 0):
                    # remote only: nothing local to wait for. A permanent no-fit (or a used-up --wait-min)
                    # ends here (the caller exits EXIT_REMOTE_ONLY); a transient one (benched tiers, full
                    # slots, a refusing account) is retried with backoff instead of by the caller's loop
                    delay = remote_retry_delay(remote_fails, LAST_REMOTE.get("retry_after_s"))
                    if remote_permanent() or now + delay > deadline:
                        if not remote_permanent() and remote_fails > 1:
                            _log(
                                f"{what or 'job'}: remote-only: {remote_fails} attempt(s) over {waited / 60:.0f} min "
                                f"did not run it; giving up (--wait-min {wait_s / 60:.0f})"
                            )
                        yield None, {}
                        return
                    next_remote = now + delay
                    _log(
                        f"{what or 'job'}: remote-only attempt {remote_fails} did not run it "
                        f"({LAST_REMOTE.get('status')}: {str(LAST_REMOTE.get('reason') or '')[:140]}); "
                        f"retry in {delay / 60:.1f} min, gives up in {max(0.0, deadline - now) / 60:.0f} min "
                        "(--wait-min)"
                    )
                    time.sleep(min(poll_s, delay))
                    continue
                if remote_was_warm:
                    warm_retry = (
                        now + REMOTE_RETRY_S
                    )  # the normal offload rule still applies meanwhile
                else:
                    next_remote = max(next_remote, now + REMOTE_RETRY_S)
                if benched is None:
                    _log(
                        f"{what or 'job'}: remote attempt did not run it; waiting locally, "
                        + (
                            "no running Colab worker had room"
                            if remote_was_warm
                            else f"remote again in {REMOTE_RETRY_S / 60:.0f} min"
                        )
                    )
                if LAST_REMOTE.get("never") and not local_only:
                    # no remote tier can ever take it with these settings: stop asking, wait locally
                    local_only = True
                    _log(
                        f"{what or 'job'}: "
                        + (
                            "Kaggle (its only remote fit) has no quota left this week"
                            if LAST_REMOTE.get("quota_exhausted")
                            else "no remote tier can run it with these settings"
                        )
                        + ", so no more Colab / Kaggle attempts; waiting for a local GPU only"
                    )
            running_remote = remote is not None and remote.started_ev.is_set()
            blocked = LOCAL_CHECK["on"] and gpus and local_check_blocked(ld, now = now)
            if blocked:
                # this workspace's --local-check slots are full (or reserved for a long-waiting --gpus
                # job): wait for one without a ticket, so it neither drains a card nor counts as ahead
                # of anyone else's work
                if ticketed:
                    drop_ticket(me["id"], ld)
                    ticketed = False
                if now - said >= 60:
                    said = now
                    _log(
                        f"{what or 'job'}: "
                        + (
                            f"this workspace already runs {LOCAL_CHECK_MAX_JOBS} --local-check job(s), the most at "
                            "once (GPU_QUEUE_LOCAL_CHECK_MAX_JOBS)"
                            if blocked == "slots"
                            else "this workspace's free --local-check slots are reserved for its --gpus job that has "
                            "waited longest (GPU_QUEUE_LOCAL_CHECK_MULTI_RESERVE_S)"
                        )
                        + f"; waiting {waited:.0f}s"
                    )
                if now > deadline:
                    raise TimeoutError(
                        f"{what or 'job'}: no --local-check slot freed in {wait_s / 60:.0f} min"
                    )
                time.sleep(poll_s)
                continue
            got = (
                _attempt(gpus, gb, exclusive, what, key, est_s, me, ld, query, apps_fn, discount)
                if gpus and gb > 0 and not running_remote
                else None
            )
            if got is not None:
                g, total = got
                if remote is not None:
                    remote.cancel.set()
                    remote.join()  # bounded: cloud_pool stops a not-yet-running attempt
                    if remote.started_ev.is_set() and remote.result is not None:
                        release(g, lock_dir = ld, key = key)  # it ran remotely after all: remote wins
                        if ticketed:
                            drop_ticket(me["id"], ld)
                            ticketed = False
                        yield "remote", {"result": remote.result}
                        return
                    remote = None
                if ticketed:
                    drop_ticket(me["id"], ld)
                    ticketed = False
                GRANT.last = {"gpu": g, "key": key, "lock_dir": ld}
                try:
                    yield g, env_for(g, gb, total)
                finally:
                    GRANT.last = None
                    release(g, lock_dir = ld, key = key)
                return
            wait, st = math.inf, None
            if gpus and gb > 0:
                try:
                    st = gather_state(gpus, ld, info = query(gpus))
                    wait = predict_wait(gb, exclusive, now = now, state = st, est_s = est_s, me = me)
                    if exclusive and MAX_EXCL and exclusive_elsewhere("", ld) >= MAX_EXCL:
                        me["drain"] = (
                            None  # the cap holds it back: draining a card now only idles it
                        )
                    elif exclusive or waited > STARVE_S:
                        me["drain"] = pick_drain(st, me, now, avoid = parents)
                except Exception as e:  # noqa: BLE001
                    st, wait = None, math.inf
                    _log(f"wait prediction failed: {type(e).__name__}: {e}")
                if not running_remote:
                    write_ticket(
                        {**me, "predicted_wait_s": None if math.isinf(wait) else round(wait)}, ld
                    )
                    ticketed = True
                elif ticketed:  # running remotely: stop holding a place in the local queue
                    drop_ticket(me["id"], ld)
                    ticketed = False
            warm = (
                remote is None
                and not local_only
                and offload != "force"
                and not exclusive
                and now >= next_remote
                and now >= warm_retry
                and waited >= OFFLOAD_WARM_S
                and waited < OFFLOAD_S
                and bool(remote_job)
                and warm_worker_fits(remote_job, now)
            )
            if (
                remote is None
                and not local_only
                and now >= next_remote
                and (not next_remote or now <= deadline)  # no scheduled retry past the budget
                and (offload == "force" or should_offload(waited, wait, warm))
            ):
                rj = dict(remote_job, warm_only = True) if warm else remote_job
                if colab_refusals and not warm:
                    rj = dict(rj, colab_refusals = colab_refusals)  # cloud_pool may put Kaggle first
                remote = RemoteAttempt(rj, what)
                remote_was_warm = warm
                _log(
                    f"{what or 'job'}: waited {waited / 60:.0f} min, predicted "
                    f"{'unknown' if math.isinf(wait) else f'~{wait / 60:.0f} min'} more: "
                    + ("joining a running Colab worker" if warm else "trying Colab / Kaggle")
                    + " while staying in the local queue"
                )
            if offload == "auto" and not remote_job and not hinted and waited >= OFFLOAD_S:
                _log(f"{what or 'job'}: LOCAL_ONLY (no portable remote job); keeps waiting")
            if not hinted and waited >= OFFLOAD_S:
                hinted = True
                _log(offload_hint(waited))
            if (
                now - said >= 60 and st is not None
            ):  # at most once a minute, not silently for an hour
                said = now
                why = (
                    f"GPU reading failing ({QUERY_ERROR['error']})"
                    if QUERY_ERROR
                    else ", ".join(
                        f"GPU {g}: {st['gpus'][g]['free_gb']:.1f} GB free, "
                        f"{len(st['gpus'][g]['holders'])} lease(s)"
                        for g in gpus
                    )
                )
                eta = "never (fits no GPU)" if math.isinf(wait) else f"~{wait / 60:.0f} min"
                _log(
                    f"{what or 'unit'} waiting {waited:.0f}s for {gb} GB{' exclusive' if exclusive else ''}"
                    f" (predicted start {eta}){', remote attempt in flight' if remote else ''}: {why}"
                )
            if now > deadline and remote is None and offload == "force" and (not gpus or gb <= 0):
                yield None, {}  # remote only and out of time between attempts: no traceback
                return
            if now > deadline and remote is None:
                raise TimeoutError(
                    f"no GPU in {gpus} could take {gb} GB (exclusive={exclusive})"
                    + (f"; GPU reading failing: {QUERY_ERROR['error']}" if QUERY_ERROR else "")
                    + "\n"
                    + offload_hint(waited)
                )
            time.sleep(poll_s)
    finally:
        if ticketed:
            drop_ticket(me["id"], ld)
        if remote is not None and remote.is_alive():
            remote.cancel.set()  # an attempt not yet running remotely is abandoned with us


def explicit_reqs_win(reqs, explicit):
    """(requirements, dropped): `reqs` without the auto-derived entries for a package that --remote-req names
    too. The derived list pins what this host has installed (`unsloth @ git+...@<local sha>`, `transformers==4.57.6`)
    and the job's own --remote-req (`unsloth @ git+...@<pr sha>`, `transformers==5.27.1`) then sat beside it; uv
    refuses two URLs or two pins for one package, so the job died in setup (rc 97, "Requirements contain
    conflicting URLs for package `unsloth`"): 23 jobs in the week to 12-15. The explicit entry is what was asked
    for; entries --remote-req does not name stay as derived."""
    import remote_pack

    explicit = [str(x).strip() for x in explicit or () if str(x).strip()]
    names = {remote_pack._req_name(x) for x in explicit} - {""}
    if not names:
        return list(reqs), []
    keep, dropped = [], []
    for r in reqs:
        if remote_pack._req_name(r) in names and r not in explicit:
            dropped.append(r)
        else:
            keep.append(r)
    return keep, dropped


def _materialize(job):
    """The cloud_pool job for `job`: a lazy `_sb_pack` command packed now (once, cached in the spec,
    which every copy of the job shares). remote_pack.Refused when it cannot ship."""
    spec = (job or {}).get("_sb_pack")
    if not spec:
        return job
    if "_built" not in spec:
        import remote_pack

        spec["_built"] = remote_pack.build(
            spec["cmd"], ws = spec.get("ws"), cwd = spec.get("cwd"), extra_reqs = spec.get("reqs") or ()
        )
        for n in remote_pack.PACKS.get(spec["_built"]["files"][0], {}).get("notes") or []:
            _log(f"pack: {n}")
        kept, dropped = explicit_reqs_win(
            spec["_built"].get("requirements") or [], spec.get("reqs") or ()
        )
        if dropped:
            spec["_built"]["requirements"] = kept
            _log(
                "pack: --remote-req replaces the derived requirement(s) of the same package: "
                + ", ".join(dropped)[:400]
            )
    out = {k: v for k, v in job.items() if k != "_sb_pack"}
    out.update(spec["_built"])
    if job.get("backend") == "vast" or job.get("vast_gpu"):
        # a Vast job travels over ssh, not in a notebook: the Colab cell / Kaggle payload limits do not apply
        return out
    if "_payload" not in spec:
        # a Colab cell this big never streams back (COLAB_CELL_MAX_MB): refuse now, not after a
        # silent 30 min on a paid VM. Kaggle's limit is on the compressed notebook, so it may still
        # take the job: refused only when neither can (cloud_pool then leaves Colab out)
        import cloud_pool

        level, msg = cloud_pool.colab_payload_check(out)
        if level == "refuse":
            big = cloud_pool.kaggle_job_payload_problem(out)
            level, msg = (
                ("refuse", "%s; Kaggle cannot take it either: %s" % (msg, big))
                if big
                else ("", msg)
            )
        spec["_payload"] = (level, msg)
    level, msg = spec["_payload"]
    if level == "refuse":
        import remote_pack
        raise remote_pack.Refused(msg)
    return out


def remote_benched_delay(last = None):
    """Seconds until the last remote answer's soonest bench end when it was BENCHED (cloud_pool: every
    tier that fits is benched or paused, no machine tried), else None. At least REMOTE_RETRY_MIN_S."""
    last = LAST_REMOTE if last is None else last
    if last.get("status") != "BENCHED":
        return None
    try:
        hint = max(0.0, float(last.get("retry_after_s")))
    except (TypeError, ValueError):
        hint = REMOTE_ONLY_RETRY_MAX_S
    return max(REMOTE_RETRY_MIN_S, hint + 5.0)


def _clock_text(t):
    import datetime  # not time.strftime: the tests swap this module's `time` for a fake clock
    return datetime.datetime.fromtimestamp(t).astimezone().strftime("%H:%M %Z")


_BENCHED_SAID = {}  # the BENCHED reason already printed (one line per bench, not per attempt)


# Remote answers per command signature, host wide (every process, every unix user's own key). Each
# gpu_queue process keeps its own retry clock, so one workload sent by many processes (or re-run by a
# retry script) asked cloud_pool again and again: on 12-09 two signatures got the same cost-ceiling
# INFRA 34 and 32 times within 2.5 h. Now a final answer (cloud_pool `never`) holds the signature for
# SIG_FINAL_HOLD_S (or until the answer's retry_at), and at most SIG_REMOTE_PER_H remote asks per
# signature per hour go out that do not run it; the rest are answered from the memo, no dispatch.
SIG_FINAL_HOLD_S = float(os.environ.get("GPU_QUEUE_SIG_FINAL_HOLD_S", "3600"))
SIG_REMOTE_PER_H = int(os.environ.get("GPU_QUEUE_SIG_REMOTE_PER_H", "6"))  # 0: no cap


class OffloadMemo:
    """switchboard/offload_memo.json {"<user>|<sig>": {"final": {t, until, status, reason, ...}, "asks":
    [t, ...]}}: remote answers that did not run a job, per signature (pruned past an hour)."""

    KEEP_S = 3600.0

    def __init__(self, path = None):
        self.path = Path(path) if path else self.default_path()

    @staticmethod
    def default_path():
        """GPU_QUEUE_OFFLOAD_MEMO, else switchboard/offload_memo.json; None (off) under pytest unless the
        test named a lock dir (no test writes the real shared file)."""
        env = os.environ.get("GPU_QUEUE_OFFLOAD_MEMO")
        if env:
            return Path(env)
        if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("GPU_QUEUE_LOCK_DIR"):
            return None
        return state_dir() / "offload_memo.json"

    @staticmethod
    def key(sig):
        return "%s|%s" % (getpass.getuser(), sig)

    @contextlib.contextmanager
    def _edit(self):
        if self.path is None:
            yield {}
            return
        _mkdir_shared(self.path.parent)
        with _open_shared(self.path.with_suffix(".lock")) as fh:
            plat.lock(fh)
            try:
                try:
                    data = json.loads(self.path.read_text()) if self.path.exists() else {}
                except ValueError:
                    data = {}
                yield data
                now = time.time()
                for k in list(data):
                    e = data[k] if isinstance(data[k], dict) else {}
                    e["asks"] = [t for t in e.get("asks") or [] if now - float(t) < self.KEEP_S]
                    if e.get("final") and float(e["final"].get("until") or 0) <= now:
                        e.pop("final")
                    if not e.get("asks") and not e.get("final"):
                        data.pop(k)
                _write_shared(self.path, data, indent = None)
            finally:
                plat.unlock(fh)

    def check(
        self,
        sig,
        now = None,
    ):
        """None (ask cloud_pool), else the LAST_REMOTE fields that answer this ask from the memo."""
        if not sig or self.path is None:
            return None
        now = time.time() if now is None else now
        try:
            e = (json.loads(self.path.read_text()) or {}).get(self.key(sig)) or {}
        except (OSError, ValueError, AttributeError):
            return None
        fin = e.get("final") or {}
        if fin and float(fin.get("until") or 0) > now:
            return {
                "status": fin.get("status") or "NO_REMOTE_FIT",
                "never": True,
                "memo": True,
                "quota_exhausted": bool(fin.get("quota_exhausted")),
                "remedy": fin.get("remedy") or "",
                "reason": "the same command got a final answer at %s, held until %s: %s"
                % (
                    _clock_text(float(fin.get("t") or now)),
                    _clock_text(float(fin["until"])),
                    str(fin.get("reason") or "")[:240],
                ),
            }
        asks = sorted(float(t) for t in e.get("asks") or [] if now - float(t) < self.KEEP_S)
        if SIG_REMOTE_PER_H > 0 and len(asks) >= SIG_REMOTE_PER_H:
            wait = asks[-SIG_REMOTE_PER_H] + self.KEEP_S - now
            return {
                "status": "INFRA",
                "never": False,
                "memo": True,
                "retry_after_s": round(max(60.0, wait)),
                "reason": "this command was offered remotely %d times in the last hour without running "
                "(GPU_QUEUE_SIG_REMOTE_PER_H %d); next ask in %.0f min"
                % (len(asks), SIG_REMOTE_PER_H, max(60.0, wait) / 60),
            }
        return None

    def note(
        self,
        sig,
        r,
        now = None,
    ):
        """Record a cloud_pool answer for `sig`: a run (PASS / FAIL) clears it, a final one holds it."""
        if not sig:
            return
        now = time.time() if now is None else now
        r = r if isinstance(r, dict) else {}
        with contextlib.suppress(Exception), self._edit() as data:
            k = self.key(sig)
            if r.get("status") in REMOTE_DONE:
                data.pop(k, None)
                return
            e = data.setdefault(k, {})
            e.setdefault("asks", []).append(round(now, 1))
            if r.get("never"):
                until = now + SIG_FINAL_HOLD_S
                with contextlib.suppress(TypeError, ValueError):
                    if r.get("retry_at") and float(r["retry_at"]) > now:
                        until = min(
                            float(r["retry_at"]), now + 6 * 3600
                        )  # a quota reset, at most 6 h
                e["final"] = {
                    "t": round(now, 1),
                    "until": round(until, 1),
                    "status": r.get("status"),
                    "reason": str(r.get("reason") or "")[:300],
                    "remedy": str(r.get("remedy") or "")[:300],
                    "quota_exhausted": bool(r.get("quota_exhausted")),
                }


def _memo_key(remote_job):
    """The memo key: the command signature plus what the remote answer depends on (the job's size, dtype,
    class and flags, and the CLOUD_POOL_* / COLAB_* / GPU_QUEUE_* settings such as the CU ceiling or an
    account pin), so a caller who follows a final answer's remedy (a higher ceiling, a smaller --gb,
    another dtype) is asked again at once instead of being held by the memo."""
    opts = {k: v for k, v in remote_job.items() if k not in ("sig", "what")}
    env = {
        k: v for k, v in os.environ.items() if k.startswith(("CLOUD_POOL_", "COLAB_", "GPU_QUEUE_"))
    }
    h = hashlib.sha1(json.dumps([opts, env], sort_keys = True, default = str).encode()).hexdigest()[:10]
    return f"{remote_job['sig']}#{h}"


def _memo_answer(remote_job, what):
    """The memo's answer for this job's signature (LAST_REMOTE set, logged once per reason), else None."""
    if not isinstance(remote_job, dict) or not remote_job.get("sig"):
        return None
    with contextlib.suppress(Exception):
        hit = OffloadMemo().check(_memo_key(remote_job))
        if hit:
            LAST_REMOTE.clear()
            LAST_REMOTE.update(hit)
            said = (what, hit["status"], hit.get("never"))
            if _BENCHED_SAID.get(("memo", what)) != said:
                _BENCHED_SAID[("memo", what)] = said
                _log(f"{what or 'job'}: no remote ask: {hit['reason'][:300]}")
            return hit
    return None


def _try_remote(
    remote_job,
    what,
    gate = None,
):
    if not remote_job:
        return None
    if _memo_answer(remote_job, what):
        return None
    try:
        job = _materialize(remote_job)
        r = _dispatch(job, gate) if gate is not None else _dispatch(job)
        if isinstance(remote_job, dict) and remote_job.get("sig"):
            OffloadMemo().note(_memo_key(remote_job), r)
        if not isinstance(r, dict) or r.get("status") not in REMOTE_DONE:
            LAST_REMOTE.clear()
            # a Vast no_retry is terminal (its rentals were paid for): never retried with a fresh rental budget
            terminal_vast = bool((r or {}).get("backend") == "vast" and (r or {}).get("no_retry"))
            LAST_REMOTE.update(
                status = (r or {}).get("status"),
                reason = str((r or {}).get("reason", ""))[:300],
                never = bool((r or {}).get("never") or terminal_vast),
                backend = (r or {}).get("backend"),
                retry_after_s = (r or {}).get("retry_after_s"),
                colab_refused = colab_refused(r),
                quota_exhausted = bool((r or {}).get("quota_exhausted")),
                remedy = str((r or {}).get("remedy") or "")[:300],
            )
            if LAST_REMOTE["status"] == "BENCHED":
                LAST_REMOTE["benched_until"] = r.get("benched_until")
                said = (what, r.get("benched_until"))
                if _BENCHED_SAID.get(what) != said:
                    _BENCHED_SAID[what] = said
                    _log(
                        f"{what or 'job'}: BENCHED: {str(r.get('reason', ''))[:300]}; no remote ask before "
                        f"{_clock_text(time.time() + (remote_benched_delay() or 0))}"
                    )
                return None
            _log(
                f"{what or 'job'}: offload did not run it ({(r or {}).get('status')}: "
                f"{str((r or {}).get('reason', ''))[:160]}); keeps waiting locally"
            )
            return None
        return r
    except ImportError as e:
        LAST_REMOTE.clear()
        LAST_REMOTE.update(status = "UNAVAILABLE", reason = str(e), never = False)
        _log(f"{what or 'job'}: offload unavailable ({e}); keeps waiting")
    except Exception as e:  # noqa: BLE001
        LAST_REMOTE.clear()
        LAST_REMOTE.update(
            status = type(e).__name__, reason = str(e)[:300], never = False, exception = True
        )
        _log(f"{what or 'job'}: offload failed ({type(e).__name__}: {e}); keeps waiting")
    return None


OFFLOAD_HINT = """[gpu_queue] OFFLOAD: host GPUs backed up. `gpu_queue.py run --offload auto` dispatches portable jobs itself; else run on rented hardware:
  Colab   notebook_cloud_run.py --backend colab --gpu T4|L4|A100|A100-HM|G4 (<=3 parallel per tier; A100,
          A100-HM, G4 also need --dear-ok, or go through cloud_pool.py run, which picks the cheapest tier):
          T4 16GB fp16 only (no bf16); L4 24GB FP8; A100 40GB; A100-HM 80GB (scarce); G4 RTX PRO 6000 FP8 + NVFP4
  Kaggle  --backend kaggle --gpu T4x2: 2x T4 (2 scripts via CUDA_VISIBLE_DEVICES, or multi-GPU), 2 runs/account;
          KAGGLE_API_TOKEN 60 h/wk, _2 45 h/wk, _3 60 h/wk, billed on notebook wall time
  AMD CI  amd_ci_workflow: Strix Halo gfx1151, Linux + Windows, ~4 queued, unlimited
  Quota first: python notebook_cloud_run.py --quota"""


def offload_hint(waited_s):
    return f"{OFFLOAD_HINT}\n  (waited {waited_s / 60:.0f} min)"


# ------------------------------------------------------------------ VRAM estimate + measured peaks
LOAD_BYTES = {
    "4bit": 0.6,
    "nvfp4": 0.6,
    "8bit": 1.1,
    "fp8": 1.1,
    "16bit": 2.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "32bit": 4.0,
}
CTX_GB = 1.5
_PARAMS = {}


def model_params_b(model):
    """Parameter count (billions) from the Hub's safetensors metadata; no weight download."""
    if model in _PARAMS:
        return _PARAMS[model]
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(model, token = hf_read_token(), expand = ["safetensors"])
        total = getattr(getattr(info, "safetensors", None), "total", None)
    except Exception as e:  # noqa: BLE001
        raise ValueError(
            f"could not get the parameter count of {model} ({type(e).__name__}); "
            f"pass params_b / --params-b"
        ) from e
    if not total:
        raise ValueError(f"{model} has no safetensors metadata; pass params_b / --params-b")
    _PARAMS[model] = total / 1e9
    return _PARAMS[model]


def estimate_peak_gb(
    params_b,
    load = "16bit",
    mode = "infer",
    seq = 2048,
    batch = 1,
):
    if load not in LOAD_BYTES:
        raise ValueError(f"load must be one of {sorted(LOAD_BYTES)}")
    w = params_b * LOAD_BYTES[load]
    tokens = max(1, seq) * max(1, batch)
    if mode == "full":
        body = params_b * 16.0 + 0.05 * params_b * tokens / 4096  # weights+grads+Adam fp32 states
    elif mode == "lora":
        body = w * 1.3 + 0.1 * params_b * tokens / 4096  # adapters, activations
    elif mode == "infer":
        body = w * 1.1 + 0.05 * params_b * tokens / 4096  # KV cache
    else:
        raise ValueError("mode must be infer | lora | full")
    return body + CTX_GB


def reservation_gb(peak_gb):
    return round(peak_gb + max(2.0, 0.25 * peak_gb), 1)


def estimate_gb(
    params_b = None,
    model = None,
    load = "16bit",
    mode = "infer",
    seq = 2048,
    batch = 1,
):
    """Reservation GB = peak + max(2 GB, 25%): a deliberately dumb prior; MemCache overrides it."""
    if params_b is None:
        if not model:
            raise ValueError("pass params_b or model")
        params_b = model_params_b(model)
    return reservation_gb(estimate_peak_gb(float(params_b), load, mode, seq, batch))


class MemCache:
    """Host-wide measured peaks: switchboard/mem_cache.json {sig: {"peak_gb", "runtime_s", "arch",
    "n", "lower": [...], "t"}}. A higher peak raises immediately; 3 lower runs in a row lower it to
    their max; an OOM run is a floor and raises the estimate to 1.5x what it had reached.
    Every write prunes: one-off entries after ONE_OFF_DAYS, anything after MAX_AGE_DAYS, and the
    oldest beyond MAX_KEYS (the file is read and rewritten under one host-wide lock per job)."""

    LOWER_AFTER = 3
    TRUSTED_N = 3  # runs before a measured peak overrides an explicit --gb
    ONE_OFF_DAYS = 14
    MAX_AGE_DAYS = 60
    MAX_KEYS = 6000

    def __init__(self, path = None):
        self.path = Path(path) if path else state_dir() / "mem_cache.json"

    @contextlib.contextmanager
    def _edit(self):
        _mkdir_shared(self.path.parent)
        with _open_shared(self.path.with_suffix(".lock")) as fh:
            plat.lock(fh)
            try:
                try:
                    data = json.loads(self.path.read_text()) if self.path.exists() else {}
                except ValueError:
                    data = {}
                yield data
                self.prune(data)
                _write_shared(self.path, data, indent = None)
            finally:
                plat.unlock(fh)

    @classmethod
    def prune(
        cls,
        data,
        now = None,
    ):
        now = now or time.time()
        for k in [
            k
            for k, e in data.items()
            if not isinstance(e, dict)
            or now - float(e.get("t") or 0) > cls.MAX_AGE_DAYS * 86400
            or (e.get("n", 0) <= 1 and now - float(e.get("t") or 0) > cls.ONE_OFF_DAYS * 86400)
        ]:
            del data[k]
        if len(data) > cls.MAX_KEYS:
            for k in sorted(data, key = lambda k: float(data[k].get("t") or 0))[
                : len(data) - cls.MAX_KEYS
            ]:
                del data[k]
        return data

    def lookup(
        self,
        sig,
        legacy = None,
    ):
        """The entry for `sig`, else for `legacy` (the full-argv key used before default_sig was
        normalised), so a command measured under the old key keeps its peak."""
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        return data.get(sig) or (data.get(legacy) if legacy else None)

    def reservation(
        self,
        sig,
        legacy = None,
    ):
        e = self.lookup(sig, legacy)
        return reservation_gb(e["peak_gb"]) if e and e.get("peak_gb") else None

    def record(
        self,
        sig,
        peak_gb,
        runtime_s = None,
        arch = None,
        oom = False,
        cmd = None,
    ):
        with self._edit() as data:
            e = data.setdefault(sig, {"peak_gb": 0.0, "n": 0, "lower": []})
            if cmd and "cmd" not in e:
                e["cmd"] = cmd[:200]  # what the key stands for, for humans
            e["n"] = e.get("n", 0) + 1
            e["t"] = time.time()
            if arch:
                e["arch"] = arch
            if oom:
                e["peak_gb"] = round(max(e.get("peak_gb", 0.0), float(peak_gb)) * 1.5, 2)
                e["lower"] = []
            elif float(peak_gb) >= e.get("peak_gb", 0.0):
                e["peak_gb"] = round(float(peak_gb), 2)
                e["lower"] = []
            else:
                e.setdefault("lower", []).append(round(float(peak_gb), 2))
                if len(e["lower"]) >= self.LOWER_AFTER:
                    e["peak_gb"] = max(e["lower"])
                    e["lower"] = []
            if runtime_s is not None and not oom:
                rs = (e.get("runtimes") or [])[-4:] + [round(float(runtime_s), 1)]
                e["runtimes"] = rs
                e["runtime_s"] = sorted(rs)[len(rs) // 2]
            return dict(e)


# ------------------------------------------------------------------ run
def _gpu_name(gpu):
    return (gpu_sample.read(max_age = 600).get("gpus", {}).get(str(gpu)) or {}).get("name")


def _safe_gpu_name(gpu):
    try:
        return _gpu_name(gpu)
    except Exception:  # noqa: BLE001 - only a label
        return None


class PeakSampler(threading.Thread):
    """Peak VRAM (GB) of a process tree on one GPU ("3", or "3,5": the most it used on any one of
    those cards), from nvidia-smi compute apps every `every` s."""

    def __init__(
        self,
        root_pid,
        gpu,
        every = 5.0,
        apps_fn = query_apps,
        on_peak = None,
    ):
        super().__init__(daemon = True)
        self.root, self.gpu, self.every, self.apps_fn = root_pid, str(gpu), every, apps_fn
        self.on_peak = on_peak  # called with the group peak: on a 0.5 GB rise, else every PUBLISH_S
        self._pub = (None, 0.0)
        self.peak = 0.0
        self.seen = set()  # every pid of the tree seen: orphans re-parent once the root exits
        self.seen_st = {}  # pid -> /proc start time when last seen in the tree (pid-reuse guard, see live_seen)
        self._stop = threading.Event()

    @staticmethod
    def _st(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            return None

    def live_seen(self):
        return {
            p
            for p in self.seen
            if self.seen_st.get(p) is not None and self._st(p) == self.seen_st[p]
        }

    def sample(self):
        tree = plat.descendants(self.root)
        for p in (
            tree
        ):  # every sample: a number the job's own later process reused gets its new identity
            st = self._st(p)
            if st is not None:
                self.seen_st[p] = st
        self.seen |= tree
        apps = self.apps_fn()
        used = max(sum(u for p, u in apps.get(g, []) if p in tree) for g in self.gpu.split(","))
        self.peak = max(self.peak, used)
        return used

    def publish(self, now = None):
        now = now or time.time()
        last, t = self._pub
        if self.on_peak and (last is None or self.peak >= last + 0.5 or now - t >= PUBLISH_S):
            self.on_peak(self.peak)
            self._pub = (self.peak, now)

    def run(self):
        while not self._stop.wait(self.every):
            with contextlib.suppress(Exception):
                self.sample()
                self.publish()

    def stop(self):
        self._stop.set()


def legacy_sig(cmd):
    """The pre-normalisation key: a hash of the exact argv (every output path and timestamp in it)."""
    return "cmd:" + hashlib.sha1(" ".join(cmd).encode()).hexdigest()[:16]


# Flags whose value names where a run writes, not what it computes. Matched whole (plus a
# -dir / -path / -file / ... suffix), so --dirichlet or --outlier never lose their value; a value
# starting with "-" is the next flag. Often-boolean names (--json, --save) are left out.
_OUT_FLAG = re.compile(
    r"(?<![\w-])(--?(?:out|output|outdir|outfile|log|logs|logdir|logfile|dir|root|run[-_]root|save[-_](?:dir|path|to)|"
    r"report|tmpdir|workdir|work[-_]dir|results|dest|cache[-_]dir|port|home)"
    r"(?:[-_](?:dir|path|file|root|json|prefix|name))?)(?:=|\s+)(?!-)(\"[^\"]*\"|'[^']*'|[^\s'\"]+)"
)
_WS_PREFIX = re.compile(r"(?:/[^\s'\"=:]*)?/workspace_\d+(?=/|\b)")
_SCRATCH_PATH = re.compile(
    r"(?<![\w.-])(?:\$WS/|/)?(?:[^\s'\"=:]*/)?(?:temp|tmp|outputs|logs|async_outputs|runs)/"
    r"((?:[^\s'\"=:/]+/)*)([^\s'\"=:/]*)"
)
_TIMESTAMP = re.compile(
    r"(?<!\d)20\d{6}(?:[_T-]?\d{4,6})?(?!\d)|\d{4}-\d{2}-\d{2}[T_ ]\d{2}[:-]?\d{2}(?:[:-]?\d{2})?"
)
_HEX_ID = re.compile(
    r"(?<![0-9A-Za-z])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8,}(?![0-9A-Za-z])"
)
_PYTHON = re.compile(r"(?<![\w/.-])(?:\S*/)?python(?:\d+(?:\.\d+)?)?(?![\w.-])")


def _scratch_tail(m):
    dirs = [d for d in m.group(1).split("/") if d]
    return "<tmp>/" + "/".join(dirs[-2:] + ([m.group(2)] if m.group(2) else []))


def normalized_cmd(cmd):
    """The command as a workload, not a run: output / log / dir flag values, timestamps, hex run
    ids, which workspace (and venv) it ran from and per-run scratch dirs are blanked; the script,
    model ids, sizes, batch / seq and every other argument stay. Works inside `bash -c '...'`."""
    s = " ".join(cmd)
    s = _OUT_FLAG.sub(lambda m: m.group(1) + "=<v>", s)
    s = _WS_PREFIX.sub("$WS", s)
    s = s.replace(str(Path.home()) + "/", "~/")
    s = _TIMESTAMP.sub("<ts>", s)
    s = _HEX_ID.sub("<id>", s)
    s = _SCRATCH_PATH.sub(_scratch_tail, s)
    s = _PYTHON.sub("python", s)
    return " ".join(s.split())


def default_sig(cmd):
    """Measured-peak key: the normalised command, so reruns of one workload share their peak."""
    return "sig2:" + hashlib.sha1(normalized_cmd(cmd).encode()).hexdigest()[:16]


def _apps_reading_ok():
    """The host-wide NVML reading is fresh, so an empty process list for a card means no process."""
    try:
        return bool(gpu_sample.admissible(gpu_sample.read()))
    except Exception:  # noqa: BLE001
        return False


def _run_child(
    cmd,
    env,
    gpu,
    gb,
    sig,
    est_s,
    label = None,
    lease = None,
    cpus = None,
):
    t0 = time.time()
    kw = plat.group_kwargs()
    if cpus and hasattr(os, "sched_setaffinity"):
        mask = set(cpus)
        kw["preexec_fn"] = lambda: os.sched_setaffinity(
            0, mask
        )  # before exec: every thread inherits it
    child = subprocess.Popen(cmd, env = env, **kw)
    on_peak = None
    if lease:

        def on_peak(peak):
            publish_peak(lease["gpu"], lease["key"], peak, lease.get("lock_dir"))

    sampler = PeakSampler(child.pid, gpu, on_peak = on_peak) if gpu not in (None, "remote") else None
    if sampler:
        sampler.start()

    got = []

    def _fwd(signum, _frame):
        got.append(signum)
        plat.signal_tree(child.pid, hard = signum == getattr(signal, "SIGKILL", None))

    old = {}
    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError, OSError):
                old[s] = signal.signal(s, _fwd)
    done, idle = threading.Event(), threading.Event()
    if LOCAL_CHECK["on"] and sampler and LOCAL_CHECK_IDLE_S > 0:

        def _idle_watch():
            # a --local-check card is for a job that is ready to run: one that has not used it by now
            # is preparing (downloads, installs, writing code) on a card someone else could use
            if done.wait(LOCAL_CHECK_IDLE_S) or sampler.peak >= LOCAL_CHECK_IDLE_GB:
                return
            with contextlib.suppress(Exception):
                sampler.sample()
            if (
                sampler.peak >= LOCAL_CHECK_IDLE_GB
                or not _apps_reading_ok()
                or child.poll() is not None
            ):
                return  # used its card, no fresh per-process reading (never a blind guess), or done
            idle.set()
            _log(
                f"--local-check: the job used {sampler.peak:.2f} GB of GPU {gpu} in its first "
                f"{LOCAL_CHECK_IDLE_S / 60:.0f} min, so it is stopped and the card freed. Prepare on CPU "
                "first (scripts written, inputs downloaded, venvs built), then queue only the GPU step."
            )
            plat.signal_tree(child.pid, hard = False)
            if not done.wait(30):  # a job that traps SIGTERM still frees the card
                plat.signal_tree(child.pid, hard = True)

        threading.Thread(target = _idle_watch, daemon = True).start()
    try:
        rc = child.wait()
        done.set()  # before the stop below: a job that ended is never reported idle
        # the lease covers the whole group: wait for stragglers the child left on the GPU
        left = plat.stop_tree(
            child.pid, grace_s = 10, extra = sampler.live_seen() if sampler else (), proc = child
        )
        if left:
            _log(f"{len(left)} process(es) of the job survived the stop")
    finally:
        done.set()
        for s, h in old.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(s, h)
        if sampler:
            sampler.stop()
            with contextlib.suppress(Exception):
                sampler.sample()
    if idle.is_set():
        return EXIT_IDLE  # stopped unused: never a pass, even when the job exits 0 on SIGTERM
    if sampler and sampler.peak > 0:
        oom = rc != 0 and sampler.peak >= 0.9 * gb
        with contextlib.suppress(OSError):
            MemCache().record(
                sig,
                sampler.peak,
                time.time() - t0,
                _gpu_name(str(gpu).split(",")[0]),
                oom = oom,
                cmd = label,
            )
        _log(f"peak {sampler.peak:.1f} GB of {gb:g} reserved ({sig})")
    if got and rc == 0:
        return (
            128 + got[0]
        )  # interrupted (Ctrl-C, SIGTERM) and forwarded: a clean exit is not a pass
    return exit_status(rc)


def default_offload(
    cmd,
    remote_cmd = None,
    exclusive = False,
    perf_remote_ok = False,
):
    """auto for a portable job (a python script / notebook plus the files it names), else never.
    Exclusive timing work kept local (--b200) waits for a B200 unless perf_remote_ok."""
    if exclusive and not perf_remote_ok:
        return "never"
    c = shlex.split(remote_cmd) if remote_cmd else list(cmd)
    if c and (os.path.basename(c[0]).startswith("python") or c[0] == sys.executable):
        c = [x for x in c[1:] if x not in ("-u", "-B", "-O")]
    return "auto" if c and os.path.isfile(c[0]) and c[0].endswith((".py", ".ipynb")) else "never"


_IMPORT_PROBE = r"""
import importlib.util, json, sys
names, paths = json.loads(sys.argv[1])
sys.path[:0] = paths
out = []
for n in names:
    try:
        if importlib.util.find_spec(n) is None:
            out.append(n)
    except (ImportError, ValueError):
        out.append(n)
print(json.dumps(out))
"""


def _script_of(cmd):
    """(python, script.py) for `python [-flags] x.py ...`, else None (`-m mod`, `-c`, other programs)."""
    if not cmd or not (os.path.basename(cmd[0]).startswith("python") or cmd[0] == sys.executable):
        return None
    i = 1
    while i < len(cmd) and cmd[i].startswith("-"):
        if cmd[i] in ("-m", "-c"):
            return None
        i += 2 if cmd[i] in ("-X", "-W") else 1
    return (
        (cmd[0], cmd[i])
        if i < len(cmd) and cmd[i].endswith(".py") and os.path.isfile(cmd[i])
        else None
    )


def script_imports(path):
    """({module-level imports}, {imports inside functions}) of a script, top-level package names, minus
    imports under `try` (optional by construction) and relative imports."""
    import ast

    tree = ast.parse(Path(path).read_text(encoding = "utf-8", errors = "replace"))
    top, nested = set(), set()

    def walk(node, in_def, in_try):
        for ch in ast.iter_child_nodes(node):
            d = in_def or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            t = (
                in_try
                or isinstance(ch, ast.Try)
                or (hasattr(ast, "TryStar") and isinstance(ch, ast.TryStar))
            )
            names = []
            if isinstance(ch, ast.Import):
                names = [al.name.split(".")[0] for al in ch.names]
            elif isinstance(ch, ast.ImportFrom) and not ch.level and ch.module:
                names = [ch.module.split(".")[0]]
            if names and not in_try:
                (nested if in_def else top).update(names)
            walk(ch, d, t)

    walk(tree, False, False)
    return top, nested - top


def import_preflight(cmd):
    """Missing (module-level, in-function) imports of a `python x.py` command, checked with that
    interpreter, so a job missing a package fails now instead of after its wait in the queue.
    None when the command is not a python script or the probe itself cannot run."""
    ps = _script_of(cmd)
    if not ps:
        return None
    py, script = ps
    try:
        top, nested = script_imports(script)
    except (OSError, SyntaxError, ValueError):
        return None
    if not top and not nested:
        return [], []
    d = Path(script).resolve().parent
    paths = [
        str(d),
        str(d.parent),
        str(d.parent.parent),
    ]  # scripts add their own / parent dirs to sys.path
    try:
        r = subprocess.run(
            [py, "-c", _IMPORT_PROBE, json.dumps([sorted(top | nested), paths])],
            capture_output = True,
            text = True,
            timeout = 60,
        )
        missing = set(json.loads(r.stdout.strip().splitlines()[-1])) if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        missing = None
    if missing is None:
        return None
    return sorted(missing & top), sorted(missing & nested)


def _local_check_runs_here(a) -> bool:
    """A one-card --local-check job in a --no-local-gpu session that will run on this host: no --offload
    force, its --gb known, and neither the local-check limits nor the workspace cap (GPU_QUEUE_WS_MAX_GB)
    send it to Colab / Kaggle. Anything else keeps the remote-only reading."""
    if (
        not getattr(a, "local_check", False)
        or a.offload == "force"
        or (a.gpus or 1) != 1
        or a.gb is None
    ):
        return False
    est_s = a.est_min * 60 if a.est_min else None
    return not local_check_refusal(a.gb, a.exclusive, est_s) and not ws_cap_refusal(
        a.gb, a.exclusive
    )


def _usage_error(a, msg):
    """A bad or missing argument found after parsing: the subcommand's full help (parser stored by main
    as a._parser) to stderr, then the error, so the next call needs no --help. -> 2."""
    p = getattr(a, "_parser", None)
    if p is None:
        _log(msg)
        return 2
    p.print_help(sys.stderr)
    print(f"{p.prog}: error: {msg}", file = sys.stderr, flush = True)
    return 2


def cmd_run(a):
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        return _usage_error(a, "nothing to run: gpu_queue.py run --gb N -- cmd ...")
    if getattr(a, "remote_gpu", None):
        if a.offload == "never" or a.local_check or a.b200:
            return _usage_error(
                a,
                "--remote-gpu runs the job on a rented Vast card: it cannot go with "
                "--offload never / --local-check / --b200",
            )
        a.offload = "force"  # that card model, remotely, now: no local lease (remote-only below)
    if no_local_gpu() and any(x.replace(os.sep, "/").endswith("jobs/ab.py") for x in cmd):
        _log(
            "--no-local-gpu: jobs/ab.py swaps installs in a local interpreter and needs gh plus local worktrees, "
            "so it is not packed for Colab / Kaggle. Its remote form is the switchboard job target: "
            "`python studio_regress.py run --pr N --only <job target>` (jobs/ab_remote.py on the worker), or "
            "run jobs/sft.py / grpo.py ... per side through gpu_queue.py run"
        )
        return EXIT_REMOTE_ONLY
    remote_only = no_local_gpu() or a.offload == "force"
    if remote_only and _local_check_runs_here(a):
        remote_only = (
            False  # a --local-check job this session may run on this host is checked as local
        )
    if not a.skip_import_check and os.environ.get("GPU_QUEUE_IMPORT_CHECK", "1") != "0":
        pre = import_preflight(cmd)
        if pre:
            hard, soft = pre
            if soft:
                _log(
                    f"note: {cmd[0]} cannot import {', '.join(soft)} (used inside functions of the script); "
                    f"fine if that path does not run"
                )
            if hard and remote_only:
                _log(
                    f"note: {cmd[0]} cannot import {', '.join(hard)} here; this job runs only on Colab / Kaggle, "
                    "where the packages it imports are installed (pass --remote-req for any not derived)"
                )
            elif hard:
                _log(
                    f"{cmd[0]} cannot import {', '.join(hard)}, which the script imports at module level, so it "
                    f"would fail as soon as it got a GPU. Install them into that interpreter first "
                    f"(uv pip install --python {cmd[0]} ...), or pass --skip-import-check."
                )
                return 2
    sig = a.sig or default_sig(cmd)
    legacy = None if a.sig else legacy_sig(cmd)
    measured = MemCache().lookup(sig, legacy) or {}
    gb = a.gb
    if gb is None:
        gb = reservation_gb(measured["peak_gb"]) if measured.get("peak_gb") else None
        if gb is None and (a.model or a.params_b):
            gb = estimate_gb(a.params_b, a.model, a.load, a.mode, a.seq, a.batch)
        if gb is None:
            return _usage_error(
                a,
                "no --gb and no measured peak for this command: pass --gb (or --model / --params-b)",
            )
    elif (
        not a.gb_exact
        and measured.get("peak_gb")
        and measured.get("n", 0) >= MemCache.TRUSTED_N
        and abs(reservation_gb(measured["peak_gb"]) - gb) >= 1.0
    ):
        # a guess passed as --gb loses to what this workload measured over several runs, both ways:
        # an over-sized guess blocks packing, an under-sized one lets a neighbour in to OOM it
        new = reservation_gb(measured["peak_gb"])
        _log(
            f"--gb {gb:g} -> {new:g}: measured peak {measured['peak_gb']:g} GB over {measured['n']} runs "
            f"(--gb-exact keeps --gb)"
        )
        gb = new
    est_s = a.est_min * 60 if a.est_min else measured.get("runtime_s")
    offload = a.offload or default_offload(cmd, a.remote_cmd, a.exclusive, a.perf_remote_ok)
    if a.exclusive and not a.est_min:
        return _usage_error(
            a, "--exclusive holds a whole card: pass --est-min M (how long it holds it)"
        )
    if a.remote_timing and (not a.exclusive or a.b200):
        return _usage_error(
            a,
            "--remote-timing is for --exclusive timing work and contradicts --b200 (a local "
            "B200): pick one",
        )
    if a.gpus < 1 or (a.gpus > 1 and not a.local_check):
        return _usage_error(
            a,
            "--gpus N (N > 1) is for --local-check multi-GPU correctness checks; other multi-card "
            "work: gpu_pool_runner.sh / local_gpu_runner.py",
        )
    if a.local_check:
        why = local_check_refusal(gb, a.exclusive, a.est_min and a.est_min * 60, n_gpus = a.gpus)
        if why:
            _log(f"--local-check: {why}")
            return EXIT_REMOTE_ONLY if "not enabled" in why else 2
        LOCAL_CHECK["on"] = True
        offload = a.offload or "never"
        if a.gpus > 1:
            return _run_local_multi(a, cmd, gb, est_s, sig)
    refusal = no_local_refusal(gb, a.exclusive, est_s)
    capped = bool(refusal) and not no_local_gpu()  # GPU_QUEUE_WS_MAX_GB refused it locally
    timing_on = "B200" if a.exclusive and a.b200 and not refusal else None
    if refusal:
        offload = "force"  # remote only: no local lease, all arms on one remote card for timing
        _log(
            f"{'--no-local-gpu session' if no_local_gpu() else 'capped workspace'}: {refusal}, so Colab / Kaggle only"
        )
    elif getattr(a, "remote_gpu", None):
        # a pinned remote card model: the remote-only path (gpus=[], no local lease), so an idle local
        # card cannot win before the Vast dispatch (plain --offload force still may run locally)
        refusal = f"--remote-gpu {a.remote_gpu} (a rented Vast card)"
        offload = "force"
        _log(f"{refusal}: remote only, no local lease")
    elif a.exclusive and not a.b200:
        # Timing compares arms on one card. An idle local B200 does that for free; a remote card does it
        # as well when none frees soon. --b200: numbers that must come from this host's B200s, whatever
        # the wait; --remote-timing: a remote card always.
        local_ok, why = (
            (False, "--remote-timing")
            if a.remote_timing
            else (False, "--offload force")
            if a.offload == "force"
            else timing_locally(gb, est_s)
        )
        if local_ok:
            timing_on = "B200"
            if a.offload is None:  # portable: may still go remote if the local wait grows
                offload = default_offload(cmd, a.remote_cmd)
            _log(
                f"timing work (--exclusive) on a local B200 ({why}); its numbers are B200 numbers "
                "(--remote-timing for a remote card)"
            )
        else:
            refusal = "timing work (--exclusive) without --b200"
            offload = "force"
            _log(
                f"{refusal} runs on Colab / Kaggle ({why}), every arm on one remote card; --b200 keeps it on "
                "a local B200"
            )
    remote_job = None
    if offload != "never":
        rcmd = shlex.split(a.remote_cmd) if a.remote_cmd else cmd
        remote_job = remote_job_from_cmd(
            rcmd,
            gb,
            a.dtype,
            est_s,
            a.exclusive,
            a.job_class,
            a.what or " ".join(cmd)[:80],
            sig,
            remote_reqs = a.remote_req,
            gb_exact = bool(a.gb_exact),
        )
        if remote_job is not None:
            # Vast (cloud_vast.py) only on request: --backend vast, or one card model with --remote-gpu
            if getattr(a, "backend", "auto") == "vast" or getattr(a, "remote_gpu", None):
                remote_job["backend"] = "vast"
            if getattr(a, "remote_gpu", None):
                remote_job["vast_gpu"] = a.remote_gpu
            if getattr(a, "vast_hf_token", False):
                remote_job["vast_hf_token"] = True
        if remote_job is not None and refusal:
            try:
                _materialize(remote_job)  # remote only: say now if it cannot ship
            except Exception as e:  # noqa: BLE001 - remote_pack.Refused, or a packing bug: never local
                _log(
                    f"{refusal} does not run locally, and this command cannot be shipped to Colab / Kaggle: {e}"
                )
                return EXIT_REMOTE_ONLY
        if remote_job is None and refusal:
            _log(
                f"{PORTABLE_ERR}, and {refusal} does not run locally: ship it as a script / notebook "
                f"(notebook_cloud_run.py), use amd_ci_workflow, "
                + (
                    "or run it from a session without --no-local-gpu"
                    if no_local_gpu()
                    else "or lower --gb under GPU_QUEUE_WS_MAX_GB"
                    if capped
                    else "or pass --b200 if the numbers must come from a local B200"
                )
            )
            return EXIT_REMOTE_ONLY
        if remote_job is None:
            _log(f"--offload {offload}: {PORTABLE_ERR}; local only")
    env = nvsmi.path_env()  # the job and its shells reach the nvidia-smi shim, whatever PATH we got
    if not env.get("HF_TOKEN"):
        tok = hf_read_token()
        if tok:
            env["HF_TOKEN"] = tok
    # --gb-exact asks for exact sizing: such a lease counts in full unless --observed-admit opts it in
    discount = not a.gb_exact or a.observed_admit
    wait_min = (
        a.wait_min
        if a.wait_min is not None
        else (REMOTE_ONLY_WAIT_MIN if refusal else DEFAULT_WAIT_MIN)
    )
    with acquire(
        gb,
        exclusive = a.exclusive,
        what = a.what or " ".join(cmd)[:80],
        est_s = est_s,
        dtype = a.dtype,
        wait_s = wait_min * 60,
        offload = offload,
        remote_job = remote_job,
        discount = discount,
        gpus = [] if refusal else None,
    ) as (gpu, genv):
        if refusal and gpu != "remote":
            last = (
                f" (last attempt: {LAST_REMOTE.get('status')}: {LAST_REMOTE.get('reason') or 'no reason given'})"
                if LAST_REMOTE
                else ""
            )
            if LAST_REMOTE.get("status") == "BENCHED":
                # said once by acquire (benched past --wait-min); a distinct exit, so a caller's loop
                # can tell "come back at benched_until" from a used-up retry budget
                return EXIT_REMOTE_BENCHED
            if LAST_REMOTE.get("never") and LAST_REMOTE.get("quota_exhausted"):
                # Kaggle was the only fit and no token's weekly quota covers the run: final until the
                # reset (cloud_pool says when), not a busy pool to retry against
                _log(
                    f"{refusal}: {LAST_REMOTE.get('reason')}. Remedy: {LAST_REMOTE.get('remedy') or 'use --backend auto'}"
                )
                return EXIT_REMOTE_ONLY
            if LAST_REMOTE.get("never"):
                # a retry cannot help: say what rules every tier out, so the caller changes that instead
                _log(
                    f"{refusal}: no Colab / Kaggle tier can run this job with these settings ({LAST_REMOTE.get('reason')}); "
                    "change --gb / --dtype or the tier opt-outs (CLOUD_POOL_<TIER>=0), or use amd_ci_workflow"
                )
                return EXIT_REMOTE_ONLY
            _log(
                f"{refusal}: the Colab / Kaggle attempts did not run it within {wait_min:g} min{last}; a longer "
                "--wait-min keeps retrying (no loop of your own needed), or ship it "
                "via notebook_cloud_run.py / amd_ci_workflow"
                + ("" if no_local_gpu() or capped else ", or pass --b200")
            )
            return EXIT_REMOTE_ONLY
        if gpu == "remote":
            r = genv.get("result") or {}
            spec = (remote_job or {}).get("_sb_pack") or {}
            if os.environ.get("GPU_QUEUE_REMOTE_JSON") == "1" or not spec.get("_built"):
                if r.get("backend") == "vast" and spec.get("_built"):
                    # the same recovery check as the packed path: no receipt / lost output is never green
                    import remote_pack
                    lost = remote_pack.vast_recovery_error(r, remote_pack.command_receipt(r))
                    if lost:
                        r = dict(r, status = "FAIL", rc = 1, artifact_error = lost)
                print(json.dumps(r, indent = 1, default = str))
                return 0 if r.get("status") == "PASS" else 1
            # the command's own output on stdout, its files back here, its exit code (remote_pack.finish)
            import remote_pack

            return exit_status(remote_pack.finish(r, spec["_built"]))
        env.update(genv)
        if LOCAL_CHECK["on"] and gpu is not None:
            # the job has its granted card, capped and watched; what it queues itself stays under the
            # --no-local-gpu / --local-check rules (no_local_gpu reads the marker)
            env.pop("UNSLOTH_NO_LOCAL_GPU", None)
            env[LOCAL_CHECK_CHILD] = "1"
        cpus, pin = [], None
        if gpu is not None:
            capped = with_mem_cap(env, a.exclusive)
            cap = (
                ""
                if capped.get("PYTHONPATH") == env.get("PYTHONPATH")
                else f", torch memory capped at the booking ({capped.get('UNSLOTH_REGRESS_MEM_FRACTION')})"
            )
            env = capped
            if timing_on:
                # the card it got, by name (a local pool need not be all B200s)
                timing_on = _safe_gpu_name(gpu) or f"GPU {gpu}"
                env["GPU_QUEUE_TIMING_ON"] = timing_on
            with contextlib.suppress(Exception):
                cpus, pin = lease_cpus(gpu, a.exclusive)
            env = with_cpus(env, cpus)
            _log(
                f"GPU {gpu}: {gb:g} GB{' exclusive' if a.exclusive else ''}"
                f"{', timing on ' + timing_on if timing_on else ''}"
                f"{', CPUs ' + _fmt_cpus(cpus) if cpus else ''}{cap} for {shlex.join(cmd)[:120]}"
            )
        try:
            return _run_child(
                cmd,
                env,
                gpu,
                gb,
                sig,
                est_s,
                label = None if a.sig else normalized_cmd(cmd),
                lease = getattr(GRANT, "last", None),
                cpus = cpus,
            )
        finally:
            if pin:
                with contextlib.suppress(OSError):
                    os.unlink(pin)


def _run_local_multi(a, cmd, gb, est_s, sig):
    """`run --local-check --gpus N`: N cards at once (acquire_local_multi), capped and watched like one."""
    env = nvsmi.path_env()
    if not env.get("HF_TOKEN"):
        tok = hf_read_token()
        if tok:
            env["HF_TOKEN"] = tok
    try:
        with acquire_local_multi(
            a.gpus,
            gb,
            what = a.what or " ".join(cmd)[:80],
            est_s = est_s,
            wait_s = (a.wait_min if a.wait_min is not None else DEFAULT_WAIT_MIN) * 60,
        ) as (gpus, genv):
            env.update(genv)
            env.pop("UNSLOTH_NO_LOCAL_GPU", None)
            env[LOCAL_CHECK_CHILD] = "1"
            env = with_mem_cap(env, False)
            cpus, pins = set(), []
            for g in gpus:
                with contextlib.suppress(Exception):
                    c, pin = lease_cpus(g, False)
                    cpus.update(c)
                    pins.append(pin)
            cpus = sorted(cpus)
            env = with_cpus(env, cpus)
            _log(
                f"GPUs {','.join(gpus)}: {gb:g} GB each{', CPUs ' + _fmt_cpus(cpus) if cpus else ''}, torch memory "
                f"capped at the booking for {shlex.join(cmd)[:120]}"
            )
            try:
                return _run_child(
                    cmd,
                    env,
                    ",".join(gpus),
                    gb,
                    sig,
                    est_s,
                    label = None if a.sig else normalized_cmd(cmd),
                    cpus = cpus,
                )
            finally:
                for pin in pins:
                    if pin:
                        with contextlib.suppress(OSError):
                            os.unlink(pin)
    except RemoteOnly as e:
        _log(f"--local-check: {e}")
        return EXIT_REMOTE_ONLY


def _fmt_cpus(cpus):
    cpus, out, i = sorted(cpus), [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def cmd_status(_a):
    gpus = pool_gpus() or host_gpus()
    now = time.time()
    st = gather_state(gpus, apps = query_apps())
    for g in gpus:
        s = st["gpus"][g]
        leased = sum(float(h.get("gb") or 0) for h in s["holders"].values())
        used = sum(float(h.get("peak_gb") or 0) for h in s["holders"].values())
        print(
            f"GPU {g}: {s['free_gb']:.1f}/{s['total_gb']:.1f} GB free, foreign {s['foreign_gb']:.1f} GB"
            + (f", leased {leased:.1f} GB, measured peak {used:.1f} GB" if s["holders"] else "")
        )
        for k, h in s["holders"].items():
            left = f", ~{(h['est_end'] - now) / 60:.0f} min left" if h.get("est_end") else ""
            adm = admit_gb(h, now)
            obs = (
                f" (counts {adm:.1f}: peak {float(h['peak_gb']):.1f})"
                if adm < float(h["gb"])
                else " (grew: full)"
                if h.get("discount_revoked")
                else f" (peak {float(h['peak_gb']):.1f})"
                if h.get("peak_gb")
                else ""
            )
            print(
                f"  {k:<14} {float(h['gb']):6.1f} GB{obs}{' EXCL' if h.get('exclusive') else ''}"
                f"{' LOCAL-CHECK' if h.get('local_check') else ''}"
                f" {h.get('user', '?')}/{h.get('ws', '')} {h.get('what', '')[:60]}"
                f" ({(now - float(h.get('t', now))) / 60:.0f} min{left})"
            )
    tk = st["tickets"]
    print(f"queue: {len(tk)} waiting")
    for t in tk:
        w = predict_wait(t["gb"], t.get("exclusive"), now = now, state = st, me = t)
        eta = "never" if math.isinf(w) else f"~{w / 60:.0f} min"
        print(
            f"  {t['id']} {float(t['gb']):6.1f} GB{' EXCL' if t.get('exclusive') else ''}"
            f"{' LOCAL-CHECK' if t.get('local_check') else ''}"
            f" {t.get('user', '?')}/{t.get('ws', '')} waited {(now - t['t_submit']) / 60:.0f} min,"
            f" start {eta}{', draining GPU ' + str(t['drain']) if t.get('drain') is not None else ''}"
            f" {t.get('what', '')[:50]}"
        )
    return 0


def cmd_estimate(a):
    try:
        peak = estimate_peak_gb(
            float(a.params_b) if a.params_b else model_params_b(a.model),
            a.load,
            a.mode,
            a.seq,
            a.batch,
        )
    except ValueError as e:
        _log(str(e))
        return 2
    print(json.dumps({"peak_gb": round(peak, 1), "reserve_gb": reservation_gb(peak)}))
    return 0


def cmd_reclaim(_a):
    gpus = pool_gpus() or host_gpus()
    reclaim(gpus)
    for g in gpus:
        print(f"gpu{g}: {json.dumps(leases(g))}")
    return 0


def _est_args(p):
    p.add_argument("--model", help = "HF repo id (parameter count from Hub metadata)")
    p.add_argument("--params-b", type = float, help = "parameter count in billions")
    p.add_argument("--load", default = "16bit", choices = sorted(LOAD_BYTES))
    p.add_argument("--mode", default = "infer", choices = ["infer", "lora", "full"])
    p.add_argument("--seq", type = int, default = 2048)
    p.add_argument("--batch", type = int, default = 1)


class _FullHelpParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_help(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")

    def parse_args(
        self,
        args = None,
        namespace = None,
    ):
        ns, extra = self.parse_known_args(args, namespace)
        if extra:  # blame the chosen subcommand, so its help is the one printed
            target = self
            for act in self._actions:
                if isinstance(act, argparse._SubParsersAction):
                    target = act.choices.get(getattr(ns, act.dest, None), self)
            target.error(f"unrecognized arguments: {' '.join(extra)}")
        return ns


def main(argv = None):
    p = _FullHelpParser(description = "Host-wide GPU queue (see module doc)")
    sub = p.add_subparsers(dest = "cmd_name", required = True)
    r = sub.add_parser(
        "run", help = "lease a GPU (or offload) and run a command", epilog = RUN_FILES_NOTE
    )
    r.add_argument(
        "--gb", type = float, help = "VRAM to reserve (default: measured peak for --sig, else estimate)"
    )
    r.add_argument(
        "--exclusive",
        action = "store_true",
        help = "timing work: one card to itself; needs --est-min; a local B200 when one is free now or "
        "within GPU_QUEUE_OFFLOAD_S, else Colab / Kaggle (one remote card for every arm)",
    )
    r.add_argument(
        "--b200",
        action = "store_true",
        help = "with --exclusive: wait for a local B200 whatever the wait (Blackwell kernels, B200 "
        "throughput claims); at most GPU_QUEUE_MAX_EXCL (2) cards are exclusive host-wide",
    )
    r.add_argument(
        "--remote-timing",
        action = "store_true",
        help = "with --exclusive: always time on Colab / Kaggle, never a local B200",
    )
    r.add_argument(
        "--dtype",
        choices = ["any", "fp16", "bf16", "bf16-real", "fp8", "nvfp4", "fp32"],
        help = "needed compute dtype; omitted = any (a remote attempt may land on a T4 / Kaggle). "
        "Pass bf16 only when the change under test is bf16-specific",
    )
    r.add_argument("--est-min", type = float, help = "expected runtime (min), for wait prediction")
    r.add_argument(
        "--wait-min",
        type = float,
        default = None,
        help = f"give up after this long (default {DEFAULT_WAIT_MIN:g} min for a local GPU; a remote-only job "
        f"retries a transient no-fit up to GPU_QUEUE_REMOTE_ONLY_WAIT_MIN, {REMOTE_ONLY_WAIT_MIN:g} min)",
    )
    r.add_argument(
        "--offload",
        choices = ["auto", "never", "force"],
        default = None,
        help = "default: auto for a portable job (python x.py / x.ipynb), never for other "
        "commands and for --exclusive --b200 timing work (unless --perf-remote-ok)",
    )
    r.add_argument(
        "--remote-gpu",
        metavar = "MODEL",
        default = None,
        help = "run remotely on one rented Vast card model (3060, 4060ti, 5060ti, 3090, 4090, 5090, a40, "
        "a100-80, rtxpro6000): implies --offload force; timings are valid for that GPU only",
    )
    r.add_argument(
        "--backend",
        choices = ["auto", "vast"],
        default = "auto",
        help = "vast: a remote attempt goes to a Vast rental (cloud_vast.py) instead of Colab / Kaggle",
    )
    r.add_argument(
        "--vast-hf-token",
        action = "store_true",
        help = "give a Vast job the shared read-only HF token (encrypted, 0600 file at HF_TOKEN_PATH; "
        "default: none)",
    )
    r.add_argument(
        "--perf-remote-ok",
        action = "store_true",
        help = "with --b200: may still go remote after a long local wait (timings then from that GPU)",
    )
    r.add_argument("--remote-cmd", help = "command to run remotely instead of the local one")
    r.add_argument(
        "--remote-req",
        action = "append",
        default = [],
        metavar = "REQ",
        help = "extra requirement for the Colab / Kaggle venv (repeatable); the command's imports "
        "are derived already (GPU_QUEUE_REMOTE_REQ_AUTO=0 turns that off)",
    )
    r.add_argument(
        "--job-class", default = "train", choices = ["train", "eval", "decode", "generate", "export"]
    )
    r.add_argument("--what", default = "")
    r.add_argument(
        "--local-check",
        action = "store_true",
        help = "a small shared correctness job on a local card, needs --est-min; caps and the "
        "--no-local-gpu rule: workflows/local_gpu_workflow.md",
    )
    r.add_argument(
        "--gpus",
        type = int,
        default = 1,
        help = "with --local-check: cards for a small multi-GPU check (max 2, --gb per card max 16; "
        "each uses a --local-check slot)",
    )
    r.add_argument(
        "--sig", help = "measured-peak cache key (default: hash of the normalised command)"
    )
    r.add_argument(
        "--gb-exact",
        action = "store_true",
        help = "reserve exactly --gb whatever the measured peak; the lease always counts in full",
    )
    r.add_argument(
        "--observed-admit",
        action = "store_true",
        help = "with --gb-exact: count the lease at its measured peak once it ran a while under half "
        "its reservation",
    )
    r.add_argument(
        "--skip-import-check",
        action = "store_true",
        help = "queue even when the script's module-level imports do not resolve (GPU_QUEUE_IMPORT_CHECK=0)",
    )
    r.add_argument(
        "--no-local-gpu",
        action = "store_true",
        help = "as in a launcher.sh --no-local-gpu session: UNSLOTH_NO_LOCAL_GPU=1, empty CUDA_VISIBLE_DEVICES",
    )
    _est_args(r)
    r.add_argument("cmd", nargs = argparse.REMAINDER)
    sub.add_parser("status", help = "leases, queue and predicted waits")
    sub.add_parser("reclaim", help = "drop leases / tickets of dead processes")
    e = sub.add_parser("estimate", help = "VRAM reservation estimate")
    _est_args(e)
    for sp in sub.choices.values():
        sp.set_defaults(_parser = sp)  # _usage_error prints this subcommand's help
    a = p.parse_args(argv)
    if getattr(a, "no_local_gpu", False):
        os.environ.update(UNSLOTH_NO_LOCAL_GPU = "1", CUDA_VISIBLE_DEVICES = "")
    return {"run": cmd_run, "status": cmd_status, "estimate": cmd_estimate, "reclaim": cmd_reclaim}[
        a.cmd_name
    ](a)


if __name__ == "__main__":
    raise SystemExit(main())
