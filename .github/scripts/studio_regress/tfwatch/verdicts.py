"""Prev-vs-new classification for the transformers-release watch (schema shared with the Core half).

An arm's step result: {"status": pass | fail | unsupported | na | void, "error", ...facts}; na = not
applicable on that arm (the model needs a newer transformers than prev), so new is judged alone on
its `expect_violations`; void = the harness could not measure it (never counted clean).

Verdicts, worst first: BROKE (worked on prev or prev n/a, fails on new), NEW-UNSUPPORTED (new refuses
a model prev ran), DIVERGED (both run, behaviour moved: 4-bit -> forced 16-bit, masking mode, loss or
VRAM past the bound, a broken expectation), VOID, DRIFT (moved inside the bound, reply text changed),
SAME.
"""

from __future__ import annotations

import math
import re

VERDICTS = ("BROKE", "NEW-UNSUPPORTED", "DIVERGED", "DRIFT", "SAME", "VOID")
_RANK = {"BROKE": 0, "NEW-UNSUPPORTED": 1, "DIVERGED": 2, "VOID": 3, "DRIFT": 4, "SAME": 5}
FAILING = frozenset({"BROKE", "NEW-UNSUPPORTED", "DIVERGED"})

# Mean-loss relative delta; same seed, data, steps and build on both arms.
LOSS_SAME_REL = 0.02
LOSS_DIVERGED_REL = 0.10
# The absolute floor keeps a tiny model's allocator noise from flagging.
VRAM_DRIFT_REL, VRAM_DIVERGED_REL, VRAM_FLOOR_GB = 0.10, 0.25, 1.0
DTYPE_ORDER = ("4bit", "8bit", "16bit", "32bit")


def worst(verdicts):
    vs = [v for v in verdicts if v in _RANK]
    return min(vs, key = _RANK.__getitem__) if vs else "VOID"


def _finite(xs):
    return [
        float(x)
        for x in xs or ()
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    ]


def loss_delta(prev, new):
    """Relative delta of the mean finite loss (None when either side has none)."""
    a, b = _finite(prev.get("losses")), _finite(new.get("losses"))
    if not a or not b:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return abs(mb - ma) / max(abs(ma), 1e-6)


def _dtype_rank(d):
    d = (d or "").lower().replace("-", "").replace("_", "")
    for i, name in enumerate(DTYPE_ORDER):
        if name in d:
            return i
    if d in ("bf16", "fp16", "float16", "bfloat16"):
        return DTYPE_ORDER.index("16bit")
    return None


def classify(prev, new):
    """(verdict, [reasons]) for one (model, step) row. `prev` / `new` are arm step results."""
    prev, new = prev or {"status": "void"}, new or {"status": "void"}
    ps, ns = prev.get("status"), new.get("status")
    why = []
    err = (new.get("error") or "")[:300]
    if ns == "void" or (ps == "void" and ns != "fail"):
        return "VOID", [
            f"{'new' if ns == 'void' else 'prev'} side not measured: "
            f"{(new if ns == 'void' else prev).get('error') or 'no result'}"
        ]
    if ns == "na" and ps in ("na", None):
        return "SAME", ["not applicable on either arm"]
    if ns == "unsupported":
        if ps == "unsupported":
            return "VOID", [f"unsupported on both arms (never measured): {err}"]
        # prev n/a means the model needs the new release, which is judged on its own: refused = never clean
        return "NEW-UNSUPPORTED", [f"refused on new{' (prev n/a)' if ps == 'na' else ''}: {err}"]
    if ns == "fail":
        if ps == "fail" and _same_error(prev, new):
            # pre-existing: VOID as in the Core half
            return "VOID", [f"fails on prev too, same error (pre-existing): {err}"]
        if ps == "fail":
            return "BROKE", [f"fails on both arms with a different error on new: {err}"]
        return "BROKE", [f"{'works on prev' if ps == 'pass' else 'prev n/a'}, fails on new: {err}"]
    if ns == "na":
        if ps == "pass":
            return "NEW-UNSUPPORTED", ["ran on prev, not offered on new"]
        return "SAME", ["not applicable"]
    # new passed
    viol_new = list(new.get("expect_violations") or ())
    viol_prev = set(prev.get("expect_violations") or ()) if ps == "pass" else set()
    fresh = [v for v in viol_new if v not in viol_prev]
    if fresh:
        why += [f"expectation broken on new: {v}" for v in fresh]
    if ps != "pass":
        note = {
            "na": "prev n/a (needs newer transformers)",
            "unsupported": "prev refused the model",
            "fail": f"fixed on new (prev failed: {(prev.get('error') or '')[:120]})",
        }.get(ps, ps)
        return ("DIVERGED" if fresh else "SAME"), why + [note]
    diverged, drift = bool(fresh), False
    pr, nr = _dtype_rank(prev.get("load_dtype")), _dtype_rank(new.get("load_dtype"))
    if pr is not None and nr is not None and nr != pr:
        if nr > pr:
            diverged = True
            why.append(
                f"load dtype {prev.get('load_dtype')} on prev -> {new.get('load_dtype')} on new"
            )
        else:
            drift = True
            why.append(f"load dtype improved {prev.get('load_dtype')} -> {new.get('load_dtype')}")
    pm, nm = prev.get("masking_mode"), new.get("masking_mode")
    if pm and nm and pm != nm:
        diverged = True
        why.append(f"masking mode {pm!r} -> {nm!r}")
    d = loss_delta(prev, new)
    if d is not None:
        if d > LOSS_DIVERGED_REL:
            diverged = True
            why.append(f"mean loss moved {d:.1%} (> {LOSS_DIVERGED_REL:.0%})")
        elif d > LOSS_SAME_REL:
            drift = True
            why.append(f"mean loss moved {d:.1%}")
    pv, nv = prev.get("peak_vram_gb"), new.get("peak_vram_gb")
    if isinstance(pv, (int, float)) and isinstance(nv, (int, float)) and pv > 0:
        grow = nv - pv
        if grow > VRAM_FLOOR_GB and grow / pv > VRAM_DIVERGED_REL:
            diverged = True
            why.append(f"peak VRAM {pv:.1f} -> {nv:.1f} GB (+{grow / pv:.0%})")
        elif grow > VRAM_FLOOR_GB and grow / pv > VRAM_DRIFT_REL:
            drift = True
            why.append(f"peak VRAM {pv:.1f} -> {nv:.1f} GB (+{grow / pv:.0%})")
    for k in ("reply", "reasoning"):
        if prev.get(k) is not None and new.get(k) is not None and prev.get(k) != new.get(k):
            drift = True
            why.append(f"{k} text changed")
    if diverged:
        return "DIVERGED", why
    return ("DRIFT" if drift else "SAME"), why


_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^\s'\"\]\[(){},:]+)+")


def error_signature(e):
    """First line of an error with filesystem paths blanked: each arm has its own home, so the same
    defect names /prev/... on one side and /new/... on the other."""
    first = (e or "").strip().splitlines()[0] if (e or "").strip() else ""
    return _PATH.sub("<path>", first)[:160]


def _same_error(a, b):
    ea, eb = error_signature(a.get("error")), error_signature(b.get("error"))
    return bool(ea) and ea == eb


def classify_rows(
    prev_arm,
    new_arm,
    meta = None,
):
    """Rows for every (model, check) in either arm, in the shared schema:
    {"model", "repo", "family", "check", "verdict", "prev", "new", "note"}. Arms map model key ->
    {check id -> step result}; meta maps model key -> {"repo", "family"}."""
    rows = []
    for model in sorted(set(prev_arm) | set(new_arm)):
        p, n = prev_arm.get(model) or {}, new_arm.get(model) or {}
        info = (meta or {}).get(model) or {}
        steps = list(n) + [s for s in p if s not in n]
        for step in steps:
            v, why = classify(p.get(step), n.get(step))
            rows.append(
                {
                    "model": model,
                    "repo": info.get("repo"),
                    "family": info.get("family"),
                    "check": step,
                    "verdict": v,
                    "prev": p.get(step),
                    "new": n.get(step),
                    "note": "; ".join(why),
                }
            )
    return rows


def rollup(rows):
    """{model: {"verdict": worst, "first_failing_check": check or None}} (shared optional key)."""
    out = {}
    for r in rows:
        m = out.setdefault(r["model"], {"verdict": "SAME", "first_failing_check": None, "_v": []})
        m["_v"].append(r["verdict"])
        if m["first_failing_check"] is None and r["verdict"] in FAILING:
            m["first_failing_check"] = r["check"]
    for m in out.values():
        m["verdict"] = worst(m.pop("_v"))
    return out


def counts(rows):
    out = {v: 0 for v in VERDICTS}
    for r in rows:
        out[r["verdict"]] = out.get(r["verdict"], 0) + 1
    return {k: v for k, v in out.items() if v}


def exit_code(rows):
    """0 SAME / DRIFT, 1 BROKE / NEW-UNSUPPORTED / DIVERGED, 2 VOID only (never clean)."""
    w = worst([r["verdict"] for r in rows])
    if w in FAILING:
        return 1
    return 2 if w == "VOID" or not rows else 0
