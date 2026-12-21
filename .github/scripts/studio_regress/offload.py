"""Switchboard offload: a job still waiting for a local GPU after OFFLOAD_S (20 min) runs on a
Colab / Kaggle machine that fits it, announced loudly; otherwise it keeps waiting locally.

Rules (scheduler.Scheduler calls `consider` once per admission pass for a job that has no local GPU,
or that only waits behind the one-at-a-time local Core slot):
  * only Core targets go here: `kind = "job"` (jobs/ab_remote.py) and `kind = "regression"`
    (regression/remote.py: run.py's A/B on one bf16 GPU, verdict by core.regression_step as locally);
    Studio journeys and diffusion go through remote_studio, isolated runs stay local;
  * requirements come from the target: `gpu_mem_gb`, `dtypes` (or `dtype`, default bf16: T4 / Kaggle
    T4x2 run fp16 only, so they are offered only to a target listing "fp16"), `disk_gb` (default
    DEFAULT_DISK_GB; cloud_pool skips tiers last seen with less scratch, and the remote cell refuses
    before installing anything), `remote = false` opts out;
  * up to REMOTE_MAX ($STUDIO_REGRESS_REMOTE_MAX, 6) remote jobs per run at once, each on its own
    machine: cloud_pool.select_tier ranks a warm idle Colab worker of the account first, then the
    cheapest fitting tier (Kaggle T4x2 free quota first for fp16 targets). The pick is a preference:
    cloud_pool.dispatch falls through to the next fitting machine when a racing run took its slot;
  * a Kaggle T4x2 kernel runs one A/B job alone with base on GPU0 and head on GPU1 at once
    (jobs/ab_remote.py --parallel-arms auto), so its result returns when that job ends; a Colab VM
    (one GPU) runs base then head. A reused Colab worker starts each job clean (cloud_pool rollback);
  * compare.py runs here, the same rule as jobs/ab.py. Timings are that machine's, never B200: the
    step note says which (and "T4 vs T4, concurrent on one kernel" for parallel arms).
A remote run that never started (no slot, VM lost, disk short) is handed back to the local queue
(Requeue), never reported as a result. STUDIO_REGRESS_OFFLOAD=0 turns all of this off.
Note: gpu_queue.GPU_QUEUE_OFFLOAD_S (generic `gpu_queue.py run --offload auto`) should use the same
20 min; it is set in gpu_queue.py.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
OFFLOAD_S = float(os.environ.get("STUDIO_REGRESS_OFFLOAD_S") or 1200)
DEFAULT_DISK_GB = (
    25.0  # venv with torch + the head's dependencies (~12 GB), two trees, tiny models, caches
)
SETUP_S = 900  # remote venv + clone + two editable installs, on top of the two arms
BAR = "=" * 96
RETRY_AFTER_S = 300  # a requeued job is not offered remotely again before this
# Optional cap on remote jobs at once per run; 0 (default) = no cap: concurrency is bounded only by
# the real free slots in cloud_pool's host-wide ledger (Colab sessions per account / tier family,
# Kaggle kernels per token), quota and refusal benches.
REMOTE_MAX = int(os.environ.get("STUDIO_REGRESS_REMOTE_MAX") or 0)


class Requeue(Exception):
    """The remote run never produced a result: put the job back in the local queue."""

    def __init__(
        self,
        msg,
        res = None,
    ):
        super().__init__(msg)
        self.res = res


def enabled():
    return os.environ.get("STUDIO_REGRESS_OFFLOAD", "1") != "0"


def eligible(job):
    """(ok, why not) for a scheduler Job (Core; Studio jobs go through remote_studio.eligible)."""
    if job.kind != "core":
        return (
            False,
            "it needs a local Studio install (journeys / diffusion cannot run on Colab or Kaggle)",
        )
    t = job.arms[0].target or {}
    if t.get("kind") not in ("job", "regression"):
        return False, f"{t.get('kind')} targets have no remote runner"
    if t.get("remote") is False:
        return False, "the target says remote = false"
    return True, ""


# Remote regression: both sides share GPU 0 (run.py's one-GPU A/B), one worker each; tiny models fit an L4.
REGRESSION_REMOTE_GB = 22.0
REGRESSION_DISK_GB = 40.0
REGRESSION_SETUP_S = 1500  # SETUP_S plus run.py prefetch (checkpoints, local builders)


def requirements(target):
    dtypes = target.get("dtypes") or [target.get("dtype") or "bf16"]
    if target.get("kind") == "regression":
        est = float(target.get("est_s") or 1300)
        return {
            "gb": float(target.get("remote_gpu_mem_gb") or REGRESSION_REMOTE_GB),
            "dtype": dtypes[0],
            "dtypes": list(dtypes),
            "disk_gb": float(target.get("disk_gb") or REGRESSION_DISK_GB),
            "est_s": 2 * est + REGRESSION_SETUP_S,
            "perf": False,
        }
    # fp16 is the widest choice (every tier has it); a job that cannot run in fp16 asks for bf16,
    # which keeps it off T4 / Kaggle T4x2
    dtype = "fp16" if "fp16" in dtypes else dtypes[0]
    est = float(target.get("est_s") or 600)
    return {
        "gb": float(target.get("gpu_mem_gb") or 8.0),
        "dtype": dtype,
        "dtypes": list(dtypes),
        "disk_gb": float(target.get("disk_gb") or DEFAULT_DISK_GB),
        "est_s": 2 * est + SETUP_S,
        "perf": bool(target.get("perf_sensitive")),
    }


def _mins(s):
    return f"{int(s // 60)}m {int(s % 60):02d}s"


def describe(m):
    who = m.get("account") or m.get("token_env") or "?"
    vm = f", VM {m['worker']}" if m.get("worker") else ""
    return f"{m['backend'].upper()} {m['tier']} ({who}{vm})"


class Offloader:
    def __init__(
        self,
        log = print,
        select = None,
        clock = time.time,
        on = None,
        max_remote = None,
        studio = False,
        capacity = None,
        booked = None,
        sides = ("before", "after"),
    ):
        self.log, self.clock = log, clock
        self.on = enabled() if on is None else on
        self.max_remote = REMOTE_MAX if max_remote is None else max_remote
        self._select = select
        # Studio journeys / external suites remote (remote_studio.py): only for a PR run with its SHAs
        # known, which run.py says; `sides` = that run's (a one-sided run sends only its side there).
        # STUDIO_REGRESS_REMOTE_FORCE=1 offers them at once (tests, live checks)
        self.studio = studio
        self.sides = tuple(sides or ("before", "after"))
        self.force = os.environ.get("STUDIO_REGRESS_REMOTE_FORCE") == "1"
        self.batches = {}  # batch id -> remote_studio.Batch
        self._hf_batch = {}  # head-first chain (Job.pair) -> the batch its head side went in
        self._open = {}  # (VRAM group, timing) -> the batch still taking targets
        # capacity(cand, pending) -> free slots on that machine now after this run's unbooked
        # picks `pending` {key: n} (None = unknown, no limit); booked() ->
        # job ids whose dispatch already holds a ledger slot. Default: cloud_pool's, unless a test
        # injected `select` alone, or offload is off (the remote bundle ships no cloud_pool).
        self._capacity, self._booked = capacity, booked
        if select is None and self.on:
            import cloud_pool
            self._capacity = capacity or _pool_capacity
            self._booked = booked or cloud_pool.slot_jobs
        self.running = {}  # job id -> machine it was sent to
        self.machines = []  # every machine this run used, in order (report / tests)
        self._said = {}  # (job index, kind) -> once
        self._retry_at = {}  # job index -> earliest re-offer
        self._lock = threading.Lock()

    @property
    def busy(self):
        """Back-compat: the one running remote job id (or None / the first of several)."""
        return next(iter(self.running), None)

    def select(self, req):
        if self._select is not None:
            return self._select(req)
        import cloud_pool

        # the job's own share flag (an untimed A/B shares, a regression suite or a timing job does not):
        # a sharing job is offered busy shared VMs it fits beside, and their room counts when its slot
        # is checked (_pool_capacity)
        share = bool(req.get("share", not req["perf"]))
        ram_gb = float(req.get("ram_gb") or 0)
        cands = cloud_pool.select_tier(
            req["gb"],
            req["dtype"],
            ram_gb = ram_gb,
            est_s = req["est_s"],
            perf = req["perf"],
            disk_gb = req["disk_gb"],
            share = share,
            job_class = req.get("job_class", "train"),
        )
        return [dict(c, _share = share, _gb = float(req["gb"] or 0), _ram_gb = ram_gb) for c in cands]

    def _affordable(self, j, cands, perf):
        """cands without the ones over cloud_pool's cost ceiling (an accuracy job does not pin a dear
        machine while the cheap ones that fit are busy: it waits, and is offered again next pass)."""
        floor = next((c.get("floor_cu") for c in cands if c.get("floor_cu") is not None), None)
        if perf or floor is None:
            return cands
        try:
            import cloud_pool
            ceil = cloud_pool.cost_ceiling({"perf": perf}, floor)
        except Exception:  # noqa: BLE001 - no pool policy: keep the old behaviour
            return cands
        if ceil is None:
            return cands
        ok = [
            c
            for c in cands
            if c.get("backend") != "colab" or cloud_pool.candidate_cu(c) <= ceil + 1e-9
        ]
        if cands and not ok:
            self._once(
                j,
                "dear",
                f"SWITCHBOARD: {j.id} waits: only machines over the cost ceiling are free "
                f"({cands[0].get('tier')} at {cloud_pool.candidate_cu(cands[0]):.2f} CU, ceiling {ceil:.2f}); "
                "it is offered again when a cheaper one frees.",
            )
        return ok

    def _once(self, j, kind, msg):
        if (j.index, kind) not in self._said:
            self._said[(j.index, kind)] = True
            self.log(msg)

    def machines_in_use(self):
        """Distinct remote machines this run holds: one per Core job, one per Studio batch."""
        return len({m.get("batch") or jid for jid, m in self.running.items()})

    @staticmethod
    def _key(c):
        return (c.get("backend"), c.get("tier"), c.get("account") or c.get("token_env"))

    def _pick(self, cands):
        """The first candidate with a slot left once this run's own picks that have not booked their
        ledger slot yet are counted (they would all see the same free slot otherwise), or None."""
        if self._capacity is None:
            return cands[0] if cands else None
        try:
            booked = set(self._booked()) if self._booked else set()
        except Exception:  # noqa: BLE001
            booked = set()
        pending, seen = {}, set()
        for jid, m in self.running.items():
            one = m.get("batch") or jid  # a Studio batch is one machine for all its jobs
            if one in seen or m.get("job_id") in booked:
                continue
            seen.add(one)
            pending[self._key(m)] = pending.get(self._key(m), 0) + 1
        for c in cands:
            try:
                free = self._capacity(
                    c, pending
                )  # pending already subtracted (cross-token caps too)
            except Exception:  # noqa: BLE001 - unknown capacity: let dispatch's locked check decide
                free = None
            if free is None or free > 0:
                return c
        return None

    def consider(self, j, waited):
        """The machine to run `j` on now, or None (keep waiting for a local GPU)."""
        if (
            not self.on
            or (waited < OFFLOAD_S and not (self.force and j.kind != "core"))
            or self.clock() < self._retry_at.get(j.index, 0)
        ):
            return None
        from studio_regress import remote_studio as rs

        if j.kind in rs.KINDS:
            return self._consider_studio(j, waited)
        ok, why = eligible(j)
        if not ok:
            self._once(
                j,
                "local",
                f"SWITCHBOARD: {j.id} has waited {_mins(waited)} for a local GPU; {why}, "
                "so it keeps waiting for a local GPU.",
            )
            return None
        req = requirements(j.arms[0].target)
        # what the dispatched job will do: a regression suite runs alone (remote_regression_job), an
        # untimed A/B may share (remote_job)
        req["share"] = not req["perf"] and j.arms[0].target.get("kind") != "regression"
        with self._lock:
            if j.id in self.running:
                return None
            if self.max_remote and self.machines_in_use() >= self.max_remote:
                self._once(
                    j,
                    f"full:{len(self.running)}",
                    f"SWITCHBOARD: {j.id} waits: this run already has "
                    f"{len(self.running)} jobs on Colab/Kaggle (STUDIO_REGRESS_REMOTE_MAX={self.max_remote}); "
                    "still waiting for a local GPU or a remote slot.",
                )
                return None
            try:
                cands = self.select(req)
            except Exception as e:  # noqa: BLE001 - a broken pool never stops local waiting
                cands = []
                self.log(
                    f"SWITCHBOARD: remote selection failed ({type(e).__name__}: {e}); waiting locally"
                )
            all_cands, cands = cands, self._affordable(j, cands, req["perf"])
            if all_cands and not cands:
                return None
            if not cands:
                self._once(
                    j,
                    "nofit",
                    f"SWITCHBOARD: {j.id} has waited {_mins(waited)}; no Colab/Kaggle GPU fits "
                    f"{req['gb']:g} GB, {'/'.join(req['dtypes'])}, {req['disk_gb']:g} GB disk right now "
                    "(or every fitting one is busy / out of quota), so it keeps waiting for a local GPU.",
                )
                return None
            c = self._pick(cands)
            if c is None:
                self._once(
                    j,
                    "taken",
                    f"SWITCHBOARD: {j.id} waits: every fitting Colab/Kaggle slot is taken by "
                    "jobs being dispatched right now; it is offered again on the next pass.",
                )
                return None
            m = {k: c.get(k) for k in ("backend", "tier", "account", "token_env")}
            m["worker"] = None
            m["job_id"] = "sr-" + uuid.uuid4().hex[:8]  # remote_job uses it: booked() then sees it
            self.running[j.id] = m
            self.machines.append(dict(m, job = j.id))
            timing = " Timings from it are that card's, not B200." if req["perf"] else ""
            how = (
                "regression/run.py A/B, base and head sharing GPU 0"
                if j.arms[0].target.get("kind") == "regression"
                else "base on GPU0 and head on GPU1 at once"
                if c["backend"] == "kaggle"
                else "base then head on one GPU, clean slate"
            )
            # a --no-local-gpu session never waited: the scheduler hands its units over at once
            why_now = (
                "this session has no local GPU (--no-local-gpu)"
                if os.environ.get("UNSLOTH_NO_LOCAL_GPU") == "1"
                else f"has waited {_mins(waited)} for a local GPU"
            )
            self.log(
                f"{BAR}\nSWITCHBOARD OFFLOAD: {j.id} {why_now}.\n"
                f"  It goes to {describe(m)} ({req['gb']:g} GB, {req['dtype']}, {req['disk_gb']:g} GB disk): "
                f"{c.get('reason', '')}\n"
                f"  {how}; {len(self.running)} remote job(s) in this run"
                f"{f' (cap {self.max_remote})' if self.max_remote else ''}.{timing}\n{BAR}"
            )
            return dict(m)

    def _consider_studio(self, j, waited):
        from studio_regress import remote_studio as rs

        if not self.studio:
            self._once(
                j,
                "local",
                f"SWITCHBOARD: {j.id} has waited {_mins(waited)}; Studio targets go remote "
                "only in a PR run (--pr, no --base-url), so it keeps waiting locally.",
            )
            return None
        ok, why = rs.eligible(j)
        if not ok:
            self._once(
                j,
                "local",
                f"SWITCHBOARD: {j.id} has waited {_mins(waited)}; {why}, so it keeps "
                "waiting locally.",
            )
            return None
        names, group = rs.target_names(j), rs.group_of(j.gb)
        if j.kind == "head_first":
            m = self._head_first_partner(j)
            if m is not None:
                return m or None
        # a timing target (perf_sensitive) makes its batch exclusive: it never shares a VM, and a
        # timing batch and an untimed one never take each other's targets
        perf = bool(getattr(j, "perf", False))
        # ISOLATED journeys never share a batch: theirs installs bubblewrap and demands a real namespace
        iso = j.kind == "isolated"
        dtype = rs.batch_dtype(j)  # a bf16 target never joins (or picks) an fp16-only machine
        key = (group, perf, iso, self.sides, dtype)
        with self._lock:
            if j.id in self.running:
                return None
            b = self._open.get(key)
            if b is not None and b.open():
                b.add(j.id, names, j.gb)
                if j.kind == "head_first":
                    self._hf_batch[j.pair] = b.id
                self.running[j.id] = dict(b.machine, batch = b.id)
                self.log(
                    f"SWITCHBOARD OFFLOAD: {j.id} joins remote Studio batch {b.id} on {describe(b.machine)} "
                    f"({', '.join(b.targets)})."
                )
                return dict(b.machine, batch = b.id)
            if self.max_remote and self.machines_in_use() >= self.max_remote:
                self._once(
                    j,
                    f"full:{self.machines_in_use()}",
                    f"SWITCHBOARD: {j.id} waits: this run already "
                    f"holds {self.machines_in_use()} Colab/Kaggle machines (STUDIO_REGRESS_REMOTE_MAX="
                    f"{self.max_remote}).",
                )
                return None
            req = {
                "gb": max(float(j.gb or 0), 4.0),
                "dtype": dtype,
                "dtypes": [dtype],
                "disk_gb": rs.DISK_GB,
                "est_s": rs.SETUP_S + 900,
                "perf": perf,
            }
            try:
                if self._select is not None:
                    cands = self._select(req)
                else:
                    import cloud_pool

                    # an untimed Studio batch dispatches with share=True (remote_studio.remote_job)
                    share = not perf
                    cands = cloud_pool.select_tier(
                        req["gb"],
                        dtype,
                        ram_gb = rs.RAM_GB,
                        est_s = req["est_s"],
                        job_class = "eval",
                        disk_gb = rs.DISK_GB,
                        perf = perf,
                        share = share,
                    )
                    cands = [
                        dict(c, _share = share, _gb = float(req["gb"] or 0), _ram_gb = float(rs.RAM_GB))
                        for c in cands
                    ]
            except Exception as e:  # noqa: BLE001
                cands = []
                self.log(
                    f"SWITCHBOARD: remote selection failed ({type(e).__name__}: {e}); waiting locally"
                )
            all_cands, cands = cands, self._affordable(j, cands, perf)
            if all_cands and not cands:
                return None
            if not cands:
                self._once(
                    j,
                    "nofit",
                    f"SWITCHBOARD: {j.id} has waited {_mins(waited)}; no Colab/Kaggle machine "
                    f"fits a {req['gb']:g} GB Studio batch with {rs.DISK_GB:g} GB disk right now, so it keeps "
                    "waiting locally.",
                )
                return None
            c = self._pick(cands)
            if c is None:
                self._once(
                    j,
                    "taken",
                    f"SWITCHBOARD: {j.id} waits: every fitting Colab/Kaggle slot is taken by "
                    "jobs being dispatched right now; it is offered again on the next pass.",
                )
                return None
            m = {k: c.get(k) for k in ("backend", "tier", "account", "token_env")}
            m["job_id"] = (
                "srs-" + uuid.uuid4().hex[:8]
            )  # the batch's remote job id (booked() sees it)
            b = rs.Batch(
                "b" + uuid.uuid4().hex[:6],
                group,
                m,
                clock = self.clock,
                perf = perf,
                sides = self.sides,
                isolated = iso,
                dtype = dtype,
            )
            b.add(j.id, names, j.gb)
            self.batches[b.id] = b
            self._open[key] = b
            if j.kind == "head_first":
                self._hf_batch[j.pair] = b.id
            self.running[j.id] = dict(m, batch = b.id)
            self.machines.append(dict(m, job = j.id, batch = b.id))
            self.log(
                f"{BAR}\nSWITCHBOARD OFFLOAD: {j.id} has waited {_mins(waited)} for local capacity.\n"
                f"  Remote Studio batch {b.id} on {describe(m)}: {c.get('reason', '')}\n"
                f"  Studio targets waiting in the next {rs.BATCH_WINDOW_S:.0f}s join it; "
                f"{'both sides install' if rs.side_arg(self.sides) == 'both' else rs.side_arg(self.sides) + ' installs'} "
                f"there once, results come back with their evidence.\n{BAR}"
            )
            return dict(m, batch = b.id)

    def _head_first_partner(self, j):
        """A head-first chain's base job (side-major plans split it from its head job): the batch its
        head went in ran both sides of the chain head first, so it takes that batch's trees (a dict).
        False when its head did not go remote: a base rerun must follow the head it reruns for, here.
        None: no partner recorded (a paired job holds both sides), decide as usual."""
        with self._lock:
            bid = self._hf_batch.get(j.pair)
            b = self.batches.get(bid) if bid else None
            if b is not None and b.requeue:  # that batch never ran: offered afresh
                self._hf_batch.pop(j.pair, None)
                b = None
            if b is not None:
                b.jobs.add(j.id)
                self.running[j.id] = dict(b.machine, batch = b.id)
                self.log(
                    f"SWITCHBOARD OFFLOAD: {j.id} takes the base side of {j.pair} from remote batch {b.id} "
                    f"({describe(b.machine)}), which ran it head first."
                )
                return dict(b.machine, batch = b.id)
        if all(a.side == "before" for a in j.arms):
            self._once(
                j,
                "hf-local",
                f"SWITCHBOARD: {j.id}: the head side of {j.pair} did not run remotely, so "
                "its base rerun stays with it.",
            )
            return False
        return None

    def batch(self, bid):
        return self.batches.get(bid)

    def done(
        self,
        j,
        res = None,
        requeue = False,
    ):
        """After a remote attempt: free its place, and on a requeue hold the job back a while."""
        with self._lock:
            m = self.running.pop(j.id, None)
            if res and res.get("worker") and m is not None:
                m["worker"] = res["worker"]
                for rec in reversed(self.machines):  # the report's copy too
                    if rec.get("job") == j.id:
                        rec["worker"] = res["worker"]
                        break
            if requeue:
                self._retry_at[j.index] = self.clock() + RETRY_AFTER_S
                self.log(
                    f"SWITCHBOARD: {describe(m) if m else 'the remote machine'} did not run {j.id}"
                    f"{' (' + res.get('status') + ')' if res and res.get('status') else ''}; it waits "
                    "for a local GPU and may be offered remotely again later."
                )


# --------------------------------------------------------------------------- remote wall-clock cap
# cloud_pool.dispatch blocks until the remote job returns. Its own caps (the job's timeout_s plus
# 1800 s of slack, i.e. hours for a small job) did not stop a Kaggle kernel follow or a Colab tenant
# release that never returned (2026-11-18: #18337 jobs/dpo.py 35+ min, #18299 inference_smoke 50+ min),
# and the whole run waited on that one unit. The unit now gets its own wall clock:
#     max(STUDIO_REGRESS_REMOTE_TIMEOUT_FLOOR_S (3600), STUDIO_REGRESS_REMOTE_TIMEOUT_MULT (3) x est_s)
# where est_s is the remote job's own estimate (both arms + setup). The floor covers the normal wait
# for a slot / kernel start (measured p95 of a whole remote job is under 3000 s); the long tail past it
# was almost all queueing. STUDIO_REGRESS_REMOTE_TIMEOUT_S pins the cap (0 = no cap, the old behaviour).
# Past it the unit is VOID with the reason and the run goes on; the dispatch thread is a daemon left to
# cloud_pool's own timeout (there is no cancel API), and it can no longer change this run's verdict.
REMOTE_TIMEOUT_FLOOR_S = 3600.0
REMOTE_TIMEOUT_MULT = 3.0


class RemoteTimeout(Exception):
    """The remote dispatch did not return within the unit's wall-clock cap."""


def _env_float(name, default):
    try:
        v = os.environ.get(name)
        return float(v) if v not in (None, "") else float(default)
    except ValueError:
        return float(default)


def remote_timeout_s(est_s):
    """Wall-clock cap in seconds for one remote unit whose job estimates `est_s`; None = no cap."""
    pin = os.environ.get("STUDIO_REGRESS_REMOTE_TIMEOUT_S")
    if pin not in (None, ""):
        try:
            v = float(pin)
            return v if v > 0 else None
        except ValueError:
            pass
    return max(
        _env_float("STUDIO_REGRESS_REMOTE_TIMEOUT_FLOOR_S", REMOTE_TIMEOUT_FLOOR_S),
        _env_float("STUDIO_REGRESS_REMOTE_TIMEOUT_MULT", REMOTE_TIMEOUT_MULT) * float(est_s or 0),
    )


def dispatch_bounded(
    dispatch,
    job,
    prefer,
    budget_s,
    log = print,
):
    """dispatch(job, prefer=prefer) with a wall-clock cap -> its result. Raises RemoteTimeout when it
    has not returned after `budget_s` (None / 0 = wait for ever); the call keeps running in a daemon
    thread, so it never holds the run (or interpreter exit) up."""
    if not budget_s:
        return dispatch(job, prefer = prefer)
    box, done = {}, threading.Event()

    def call():
        try:
            box["res"] = dispatch(job, prefer = prefer)
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
            box["err"] = e
        finally:
            done.set()

    threading.Thread(target = call, daemon = True, name = f"sr-dispatch-{job.get('id')}").start()
    if not done.wait(budget_s):
        where = describe(prefer) if prefer and prefer.get("backend") else "the remote machine"
        msg = (
            f"no result from {where} within {budget_s:.0f}s (the unit's remote wall-clock cap, "
            f"$STUDIO_REGRESS_REMOTE_TIMEOUT_S / _MULT / _FLOOR_S); job {job.get('id')} left to cloud_pool's "
            "own timeout"
        )
        log(f"SWITCHBOARD: {job.get('what') or job.get('id')}: {msg}")
        raise RemoteTimeout(msg)
    if "err" in box:
        raise box["err"]
    return box["res"]


# --------------------------------------------------------------------------- remote run of one job target
# The merge base comes from one GitHub compare call per unit. A slow / timed-out call (2026-11-18: zoo
# #2590, `gh api .../compare/main...<sha>` timed out after 120 s) turned all 7 units of a run VOID, so
# it is retried with backoff, and a resolved answer is shared by every unit of the run.
MERGE_BASE_TRIES = 4
MERGE_BASE_BACKOFF_S = (10.0, 30.0, 60.0)
MERGE_BASE_FAIL_TTL_S = 600.0  # a lookup that failed every try is not retried for this long
_MERGE_BASES = {}
_MERGE_BASE_FAILED = {}  # key -> (monotonic time, the last error)
_MERGE_BASE_LOCK = threading.Lock()  # guards the two dicts and _MERGE_BASE_KEY_LOCKS only
_MERGE_BASE_KEY_LOCKS = {}


def _merge_base_once(repo, pr, head_sha):
    import pr_review_status as prs

    meta = prs._gh_obj(["pr", "view", str(pr), "--repo", repo, "--json", "baseRefName"]) or {}
    base_ref = meta.get("baseRefName") or "main"
    cmp = prs._gh_obj(["api", f"repos/{repo}/compare/{base_ref}...{head_sha}"]) or {}
    return (cmp.get("merge_base_commit") or {}).get("sha")


def merge_base(
    repo,
    pr,
    head_sha,
    tries = None,
    backoff = None,
    sleep = time.sleep,
    log = print,
):
    """The PR's merge base SHA, or None when GitHub never names one. A failed or timed-out lookup is
    retried (STUDIO_REGRESS_MERGE_BASE_TRIES, default 4, backoff 10 / 30 / 60 s); the last error is
    raised when every try raised. Cached per (repo, pr, head) for the life of the process.

    One lookup per (repo, pr, head) at a time: the units of one PR behind it take its answer, while other
    PRs look theirs up in parallel. A lookup that failed every try is remembered for MERGE_BASE_FAIL_TTL_S,
    so in a GitHub outage the next units of that PR re-raise its error at once instead of each spending
    the whole retry budget in turn behind the lock."""
    key = (repo, str(pr), head_sha)
    tries = max(1, int(tries or _env_float("STUDIO_REGRESS_MERGE_BASE_TRIES", MERGE_BASE_TRIES)))
    backoff = MERGE_BASE_BACKOFF_S if backoff is None else backoff
    with _MERGE_BASE_LOCK:
        key_lock = _MERGE_BASE_KEY_LOCKS.setdefault(key, threading.Lock())
    with key_lock:
        with _MERGE_BASE_LOCK:
            if _MERGE_BASES.get(key):
                return _MERGE_BASES[key]
            failed = _MERGE_BASE_FAILED.get(key)
        if failed is not None and time.monotonic() - failed[0] < _env_float(
            "STUDIO_REGRESS_MERGE_BASE_FAIL_TTL_S", MERGE_BASE_FAIL_TTL_S
        ):
            raise failed[1]
        err = None
        for i in range(tries):
            try:
                sha = _merge_base_once(repo, pr, head_sha)
                err = None
            except Exception as e:  # noqa: BLE001 - subprocess.TimeoutExpired, OSError, ...
                sha, err = None, e
            if sha:
                with _MERGE_BASE_LOCK:
                    _MERGE_BASES[key] = sha
                    _MERGE_BASE_FAILED.pop(key, None)
                return sha
            if i + 1 < tries:
                wait = backoff[min(i, len(backoff) - 1)] if backoff else 0.0
                log(
                    f"SWITCHBOARD: merge base of {repo}#{pr} not resolved "
                    f"({type(err).__name__ + ': ' + str(err)[:200] if err else 'no merge_base_commit'}); "
                    f"retry {i + 2}/{tries} in {wait:.0f}s"
                )
                sleep(wait)
        if err is not None:
            with _MERGE_BASE_LOCK:
                _MERGE_BASE_FAILED[key] = (time.monotonic(), err)
            raise err
        return None


def job_files():
    jobs = SCRIPTS / "jobs"
    out = [
        p
        for p in sorted(jobs.glob("*.py"))
        if not p.name.startswith("test_") and p.name not in ("ab.py", "ab_remote.py")
    ]
    extra = [SCRIPTS / n for n in ("tiny_models.py", "cpu_split.py")]
    return [str(p) for p in out + [p for p in extra if p.exists()]]


def remote_job(target, pr, repo, head_sha, base_sha, companion, req):
    from studio_regress import core

    comp_repo = core.COMPANION_REPO.get(repo, "")
    argv = [
        "--repo",
        repo,
        "--pr",
        str(pr),
        "--base-sha",
        base_sha,
        "--head-sha",
        head_sha,
        "--job",
        core.job_spec(target),
        "--outdir",
        "ab_out",
        "--parallel-arms",
        "auto",
    ]
    if target.get("remote_swap"):
        argv.append("--swap")
    if companion and comp_repo:
        argv += ["--companion-repo", comp_repo, "--companion-sha", companion]
    return {
        "id": req.get("job_id") or "sr-" + uuid.uuid4().hex[:8],
        "script": str(SCRIPTS / "jobs" / "ab_remote.py"),
        "argv": argv,
        "files": job_files(),
        "gb": req["gb"],
        "dtype": req["dtype"],
        "est_s": req["est_s"],
        "disk_gb": req["disk_gb"],
        "perf": req["perf"],
        "class": "train",
        "shared_models": True,
        "whole_kernel": True,  # a Kaggle T4x2 kernel to itself: base on GPU0, head on GPU1
        # A Colab VM has one GPU, so the arms run one after the other and `gb` (one arm) is the
        # job's peak: an untimed A/B may run beside other jobs (packed by VRAM / RAM)
        "share": not req["perf"],
        "artifacts": ["ab_out/*.json", "ab_out/*.log"],
        "timeout_s": int(req["est_s"] * 3 + 1800),
        "what": f"studio_regress pr{pr} {target['name']}"[:80],
    }


def _pool_capacity(cand, pending):
    """cloud_pool.free_capacity for a candidate select() annotated: a shared job counts the room on
    busy shared workers too (join_room), not only free slots and idle workers."""
    import cloud_pool
    return cloud_pool.free_capacity(
        cand,
        pending,
        share = bool(cand.get("_share")),
        gb = float(cand.get("_gb") or 0),
        ram_gb = float(cand.get("_ram_gb") or 0),
    )


def regression_bundle(dest):
    """regression/ (no tests, caches) + gpu_pool_lease.py as one tarball: cloud_pool ships files flat."""
    import tarfile

    def keep(ti):
        parts = Path(ti.name).parts
        return (
            None
            if "__pycache__" in parts or parts[1:2] == ("tests",) or ti.name.endswith(".pyc")
            else ti
        )

    with tarfile.open(dest, "w:gz") as tar:
        tar.add(SCRIPTS / "regression", arcname = "regression", filter = keep)
        tar.add(SCRIPTS / "gpu_pool_lease.py", arcname = "gpu_pool_lease.py")
    return dest


def remote_regression_job(target, pr, repo, shas, req, bundle):
    from studio_regress import core

    deadline, case_s, _cap = core.regression_limits(target, factor = 1)
    argv = [
        "--repo",
        repo,
        "--pr",
        str(pr),
        "--base-sha",
        shas["base"],
        "--head-sha",
        shas["head"],
        "--companion-repo",
        core.COMPANION_REPO[repo],
        "--companion-sha",
        shas["companion"],
        "--tier",
        target.get("regression_tier") or "smoke",
        "--outdir",
        "suite",
        "--deadline",
        str(deadline),
        "--case-timeout",
        str(case_s),
    ]
    if target.get("args"):
        argv += ["--args", target["args"]]
    return {
        "id": req.get("job_id") or "sr-" + uuid.uuid4().hex[:8],
        "script": str(SCRIPTS / "regression" / "remote.py"),
        "argv": argv,
        "files": [
            str(bundle),
            str(SCRIPTS / "jobs" / "ab_remote.py"),
            str(SCRIPTS / "cpu_split.py"),
        ],
        "gb": req["gb"],
        "dtype": req["dtype"],
        "est_s": req["est_s"],
        "disk_gb": req["disk_gb"],
        "perf": False,
        "class": "eval",
        "shared_models": True,
        "share": False,
        "artifacts": [
            "remote.json",
            "regression.log",
            "suite/*.json",
            "suite/*.md",
            "suite/*/report.json",
            "suite/*/report.md",
            "suite/*/cases/*.json",
        ],
        "timeout_s": int(req["est_s"] * 2 + 1800),
        "what": f"studio_regress pr{pr} {target['name']}"[:80],
    }


def run_remote_regression(
    target,
    pr,
    repo,
    root,
    kw,
    machine,
    log = print,
    dispatch = None,
):
    """One regression target on the pinned remote machine -> (report step via core.regression_step,
    the cloud_pool result or None). Raises Requeue when the remote run never produced a result."""
    from studio_regress import core

    req = requirements(target)
    tier = target.get("regression_tier") or "smoke"
    out = (
        Path(root).resolve()
        / "core"
        / core.slug(target["name"])
        / "remote"
        / time.strftime("%Y%m%dT%H%M%S")
    )
    out.mkdir(parents = True, exist_ok = True)
    t0 = time.time()
    try:
        head = kw.get("head_sha") or core.pr_head_sha(repo, pr)
        base = merge_base(repo, pr, head, log = log) if head else None
        comp = kw.get("companion") or core.companion_sha(
            kw.get("python") or core.default_python(), repo
        )
    except Exception as e:  # noqa: BLE001
        head = base = comp = None
        err = e
    else:
        err = None
    if not (head and base and comp) or base == head:
        why = err or ("base and head are the same commit" if head and base == head else "no SHA")
        return core._record(
            target,
            "VOID",
            f"remote: could not resolve head / merge base / companion ({why})",
            {"rc": None},
        ), None
    job = remote_regression_job(
        target,
        pr,
        repo,
        {"base": base, "head": head, "companion": comp},
        dict(req, job_id = machine.get("job_id")),
        regression_bundle(out / "regression_bundle.tar.gz"),
    )
    if dispatch is None:
        import cloud_pool
        dispatch = cloud_pool.dispatch
    try:
        res = dispatch_bounded(dispatch, job, machine, remote_timeout_s(job["est_s"]), log = log)
    except RemoteTimeout as e:
        return core._record(
            target,
            "VOID",
            f"remote: {e}",
            {
                "rc": None,
                "s": round(time.time() - t0, 1),
                "remote": {"timeout": True, "job": job["id"]},
            },
        ), None
    if res.get("backend"):
        machine = dict(
            machine,
            **{k: res.get(k) for k in ("backend", "tier", "account", "token_env") if res.get(k)},
        )
    if res.get("status") not in ("PASS", "FAIL"):
        raise Requeue(
            f"{describe(machine)}: {res.get('status')}: {res.get('reason', '')}"[:400], res
        )
    for p in res.get("artifacts") or []:
        p = Path(p)
        if p.is_file():
            # Kaggle nests them under the job id: keep the path from suite/ on, else just the name
            parts = p.parts
            rel = Path(*parts[parts.index("suite") :]) if "suite" in parts else Path(p.name)
            dest = out / rel
            dest.parent.mkdir(parents = True, exist_ok = True)
            dest.write_bytes(p.read_bytes())
    remote = {}
    try:
        remote = json.loads((out / "remote.json").read_text())
    except (OSError, ValueError):
        pass
    rc = remote.get("exit", res.get("rc"))
    rc = 2 if rc is None else int(rc)
    where = describe(dict(machine, worker = res.get("worker") or machine.get("worker"))) + (
        f" GPU {remote['gpu']}" if remote.get("gpu") else ""
    )
    rec = {
        "gpus": [f"remote:{machine['tier']}"],
        "s": round(time.time() - t0, 1),
        "sha": head,
        "companion": {"repo": core.COMPANION_REPO[repo], "sha": comp},
        "remote": {
            "where": where,
            "backend": machine["backend"],
            "tier": machine["tier"],
            "account": machine.get("account"),
            "token_env": machine.get("token_env"),
            "worker": res.get("worker"),
            "gpu_name": remote.get("gpu"),
            "wall_s": res.get("wall_s"),
            "cloud_outdir": res.get("outdir"),
            "prefetch": remote.get("prefetch"),
            "reason": remote.get("reason"),
        },
    }
    step = core.regression_step(
        target,
        tier,
        rc,
        out / "suite",
        out / "regression.log",
        rec,
        base,
        note_prefix = f"REMOTE on {where}: ",
    )
    log(f"SWITCHBOARD: {target['name']} finished on {where}: {step['verdict']}")
    return step, res


def compare_local(out, compare_args = ""):
    """compare.py on the two arm metrics, exactly as jobs/ab.py runs it -> (rc, verdict, reason, table)."""
    cmp = [
        sys.executable,
        str(SCRIPTS / "jobs" / "compare.py"),
        str(out / "base.json"),
        str(out / "head.json"),
        *shlex.split(compare_args or ""),
    ]
    r = subprocess.run(cmp, capture_output = True, text = True)
    text = r.stdout.rstrip()
    last = text.splitlines()[-1] if text else "VERDICT NOT_RUN compare.py printed nothing"
    parts = last.split(" ", 2)
    return (
        r.returncode,
        (parts[1] if len(parts) > 1 else "NOT_RUN"),
        (parts[2] if len(parts) > 2 else ""),
        text,
    )


def arms_note(remote):
    """'; base GPU0 CPUs 0-1 (2 threads), head GPU1 CPUs 2-3 (2 threads), affinity' for parallel arms,
    the sequential reason otherwise, '' when the remote recorded neither."""
    if remote.get("parallel_arms"):
        parts = [
            f"{arm} GPU{(remote.get(arm) or {}).get('gpu')} CPUs {(remote.get(arm) or {}).get('cpus')} "
            f"({(remote.get(arm) or {}).get('threads')} threads)"
            for arm in ("base", "head")
            if (remote.get(arm) or {}).get("cpus")
        ]
        method = (remote.get("cpu_isolation") or {}).get("method")
        return f"; {', '.join(parts)}, {method}" if parts else ""
    return f"; {remote['sequential_reason']}" if remote.get("sequential_reason") else ""


def run_remote_core(
    target,
    pr,
    repo,
    root,
    kw,
    machine,
    log = print,
    dispatch = None,
):
    """One Core job target on the pinned remote machine -> (report step shaped like core.run_job's,
    the cloud_pool result or None). Raises Requeue when the remote run never produced a result."""
    from studio_regress import core

    if target.get("kind") == "regression":
        return run_remote_regression(
            target, pr, repo, root, kw, machine, log = log, dispatch = dispatch
        )
    req = requirements(target)
    head_sha = kw.get("head_sha")
    # one directory per attempt: a requeued job never compares an earlier attempt's arm JSON
    out = (
        Path(root).resolve()
        / "core"
        / core.slug(target["name"])
        / "remote"
        / time.strftime("%Y%m%dT%H%M%S")
    )
    out.mkdir(parents = True, exist_ok = True)
    t0 = time.time()
    try:
        base_sha = merge_base(repo, pr, head_sha, log = log) if head_sha else None
    except Exception as e:  # noqa: BLE001
        base_sha, err = None, e
    else:
        err = None
    if not head_sha or not base_sha:
        return core._record(
            target,
            "VOID",
            f"remote: could not resolve the PR head / merge base ({err or 'no SHA'})",
            {"rc": None},
        ), None
    job = remote_job(
        target,
        pr,
        repo,
        head_sha,
        base_sha,
        kw.get("companion"),
        dict(req, job_id = machine.get("job_id")),
    )
    if dispatch is None:
        import cloud_pool
        dispatch = cloud_pool.dispatch
    try:
        res = dispatch_bounded(dispatch, job, machine, remote_timeout_s(job["est_s"]), log = log)
    except RemoteTimeout as e:
        return core._record(
            target,
            "VOID",
            f"remote: {e}",
            {
                "rc": None,
                "s": round(time.time() - t0, 1),
                "remote": {"timeout": True, "job": job["id"]},
            },
        ), None
    if res.get("backend"):  # where it really ran (the preferred machine may have been taken)
        machine = dict(
            machine,
            **{k: res.get(k) for k in ("backend", "tier", "account", "token_env") if res.get(k)},
        )
    status = res.get("status")
    if status not in ("PASS", "FAIL"):
        raise Requeue(f"{describe(machine)}: {status}: {res.get('reason', '')}"[:400], res)
    arts = {Path(p).name: Path(p) for p in res.get("artifacts") or []}
    for name in ("base.json", "head.json", "base.log", "head.log", "remote.json"):
        if name in arts:
            (out / name).write_bytes(arts[name].read_bytes())
    remote = {}
    try:
        remote = json.loads((out / "remote.json").read_text())
    except (OSError, ValueError):
        pass
    where = (
        f"{describe(dict(machine, worker=res.get('worker') or machine.get('worker')))}"
        f"{' GPU ' + remote['gpu'] if remote.get('gpu') else ''}"
    )
    if not ((out / "base.json").exists() and (out / "head.json").exists()):
        rc, v, why, table = (
            2,
            "VOID",
            remote.get("reason") or f"remote run {status} without both arm metrics",
            "",
        )
    else:
        rc, v, why, table = compare_local(out, target.get("compare_args"))
    (out / "verdict.json").write_text(
        json.dumps(
            {"verdict": v, "reason": why, "table": table, "remote": remote, "where": where},
            indent = 2,
        )
    )
    verdict = core.JOB_VERDICT.get(v, "VOID")
    after = {
        "rc": rc,
        "verdict": v,
        "reason": why,
        "outdir": str(out),
        "log": str(out / "head.log"),
        "tail": core._tail(out / "head.log"),
        "s": round(time.time() - t0, 1),
        "job": core.job_spec(target),
        "sha": head_sha,
        "companion": kw.get("companion"),
        "gpu": f"remote:{machine['tier']}",
        "remote": {
            "where": where,
            "backend": machine["backend"],
            "tier": machine["tier"],
            "account": machine.get("account"),
            "token_env": machine.get("token_env"),
            "worker": res.get("worker"),
            "gpu_name": remote.get("gpu"),
            "wall_s": res.get("wall_s"),
            "cloud_outdir": res.get("outdir"),
        },
    }
    par = remote.get("parallel_arms")
    timing = ""
    if req["perf"]:
        timing = (
            f" (timings: {remote.get('gpu') or machine['tier']} vs the same card, base and head concurrent "
            "on one kernel, not B200)"
            if par
            else " (timings from that card, not B200)"
        )
    note = (
        f"REMOTE on {where}: compare.py {v}"
        + (f": {why}" if why else "")
        + timing
        + arms_note(remote)
    )
    log(f"SWITCHBOARD: {target['name']} finished on {where}: {v}")
    return core._record(target, verdict, note, after, {"sha": base_sha}), res
