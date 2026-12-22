"""The Studio model journey for one transformers version (one "arm"), over Studio's backend API.

An arm is one fresh Studio home on one Studio build:
    prev  Studio's own routing with the latest-transformers sidecar disabled (its default tiers,
          5.5.4 today), or the sidecar pinned to an older release (--prev X)
    new   the sidecar installed for the release under test through Studio's own install route
          (auto-install when the package scan is clean, else the consented install), and every
          model routed onto it by the transformers-watch hook (hook/sitecustomize.py)

Per model the steps are (ids are the row keys of results.json):
    route          POST /api/inference/transformers-upgrade-check: needs an upgrade? forces 16-bit?
                   On prev, a model that needs a newer transformers than any pre-installed tier is
                   n/a for every step (judged on the new arm alone).
    mask_probe     mask_probe.py in Studio's interpreter: the completion-masking mode and whether
                   the end-of-turn token is trained (Inkling 2 on main: it is not)
    train_lora     POST /api/train/start (16-bit LoRA, train on completions), losses per step, the
                   masking mode from the server log, peak VRAM of the Studio process tree, load dtype
    train_qlora    same with load_in_4bit: a forced 16-bit load is recorded as load_dtype "16bit"
    chat           load the trained LoRA ("Compare in Chat"), one streamed reply (newline-bearing
                   prompt, thinking on for reasoning models), and a tools request for tool models:
                   errors mid-stream, reasoning split, raw tool / message markup in the reply
    export_merged  merged 16-bit export of the LoRA adapter
    export_gguf    GGUF LoRA export (/api/export/export/lora gguf=true), checks the GGUF magic
    image_gen      diffusion entries: load the tiny pipeline and render one image

Every step returns {"status": pass|fail|unsupported|na|void, "error", ...facts}; verdicts.py
compares the two arms.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANARY = "__REGRESS_CANARY__"
TERMINAL = {"completed", "error", "stopped"}
MASK_LINES = (
    ("dataset template markers", "dataset_template"),
    ("tokenizer preset markers", "tokenizer_preset"),
    ("chat template auto-detection", "auto_detect"),
    ("template table markers", "template_table"),
    ("role token markers", "role_tokens"),
    ("could not be applied", "not_applied"),
)
FORCED_16BIT_MARKERS = (
    "forcing a 16-bit",
    "trains in 16-bit LoRA",
    "4-bit (QLoRA) is not available",
)
UNSUPPORTED_MARKERS = (
    "does not recognize this architecture",
    "is not supported",
    "Unrecognized configuration class",
    "model type `",
    "not currently supported",
    "requires_transformers_upgrade",
)
MARKUP_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?tool_call>|<\|channel\|>")
THINK_RE = re.compile(
    r"</?think>|<\|channel\|>analysis|<\|message_thinking\|>|<\|start_thinking\|>"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _now():
    return time.monotonic()


def first_error(text, limit = 400):
    """The first line that looks like an error (Traceback tail / Error: ...) in a blob of text."""
    if not text:
        return None
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    for ln in reversed(lines):
        if re.search(r"(Error|Exception|error:|failed)", ln) and not ln.startswith("File "):
            return ln[:limit]
    return lines[-1][:limit] if lines else None


def is_unsupported(err):
    e = (err or "").lower()
    return any(m.lower() in e for m in UNSUPPORTED_MARKERS)


def masking_mode(log_text):
    for needle, mode in MASK_LINES:
        if needle in (log_text or ""):
            return mode
    return None


def loaded_transformers(log_text):
    m = re.findall(r"Subprocess loaded transformers ([0-9][0-9A-Za-z.+-]*)", log_text or "")
    return m[-1] if m else None


def finite(xs):
    return [
        float(x)
        for x in xs or ()
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    ]


# ------------------------------------------------------------------ VRAM sampling
def descendants(pid):
    """pid and every descendant (studio_regress.plat's walker, else a Linux /proc walk)."""
    try:
        from studio_regress import plat
        return set(plat.descendants(int(pid))) | {int(pid)}
    except Exception:
        pass
    kids = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, todo = set(), [int(pid)]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo += kids.get(p, [])
    return out


def _smi(args):
    try:
        r = subprocess.run(["nvidia-smi", *args], capture_output = True, text = True, timeout = 30)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


class VramSampler:
    """Peak GPU memory of one Studio's process tree (per-process compute apps), plus the whole-card
    peak as a fallback where per-process accounting is unavailable (containers hide PIDs)."""

    def __init__(
        self,
        root_pid,
        interval_s = 1.0,
    ):
        self.root_pid, self.interval_s = root_pid, interval_s
        self.proc_peak_mib = 0.0
        self.card_peak_mib = 0.0
        self.card_base_mib = self._card()
        self._stop = threading.Event()
        self._t = threading.Thread(target = self._run, daemon = True)

    def _card(self):
        vals = [
            float(x)
            for x in _smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()
            if x.replace(".", "", 1).isdigit()
        ]
        return max(vals) if vals else 0.0

    def _run(self):
        while not self._stop.is_set():
            tree = descendants(self.root_pid) if self.root_pid else set()
            used = 0.0
            for line in _smi(
                ["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
            ).splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in tree:
                    try:
                        used += float(parts[1])
                    except ValueError:
                        pass
            self.proc_peak_mib = max(self.proc_peak_mib, used)
            self.card_peak_mib = max(self.card_peak_mib, self._card())
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout = 10)

    def peak_gb(self):
        if self.proc_peak_mib > 0:
            return round(self.proc_peak_mib / 1024, 2), "process"
        if self.card_peak_mib > 0:
            return round(max(0.0, self.card_peak_mib - self.card_base_mib) / 1024, 2), "card"
        return None, None


# ------------------------------------------------------------------ one Studio
class Studio:
    """A running Studio arm: base_url + bearer token, its home and server log."""

    def __init__(
        self,
        label,
        home,
        base_url,
        token,
        log_path,
        pid = None,
        python = None,
        backend = None,
        env = None,
        password = None,
    ):
        import httpx

        self.label, self.home, self.base_url, self.password = label, Path(home), base_url, password
        self.log_path, self.pid = Path(log_path), pid
        self.python, self.backend, self.env = python, backend, dict(env or {})
        self.c = httpx.Client(
            base_url = base_url, timeout = 600, headers = {"Authorization": f"Bearer {token}"}
        )

    def relogin(self):
        """Studio access tokens last 60 min and a sweep runs for hours: log in again on a 401."""
        if not self.password:
            return False
        from studio_regress import engine

        try:
            tok = engine.api_login(self.base_url, self.password)["access_token"]
        except Exception:
            return False
        self.c.headers["Authorization"] = f"Bearer {tok}"
        return True

    def req(
        self,
        method,
        path,
        body = None,
        timeout = 600.0,
    ):
        try:
            r = self.c.request(method, path, json = body, timeout = timeout)
            if r.status_code == 401 and self.relogin():
                r = self.c.request(method, path, json = body, timeout = timeout)
        except Exception as e:  # transport: the caller decides
            return -1, f"{type(e).__name__}: {e}"
        try:
            return r.status_code, r.json()
        except Exception:
            return r.status_code, r.text[:4000]

    def get(
        self,
        path,
        timeout = 60.0,
    ):
        code, data = self.req("GET", path, timeout = timeout)
        return data if code == 200 else None

    def logs(self):
        paths = (
            [self.log_path] + sorted((self.home / "logs").rglob("*.log"))
            if (self.home / "logs").is_dir()
            else [self.log_path]
        )
        return [p for p in paths if p.is_file()]

    def log_mark(self):
        return {str(p): p.stat().st_size for p in self.logs()}

    def log_since(self, mark):
        out = []
        for p in self.logs():
            try:
                with p.open("rb") as f:
                    f.seek((mark or {}).get(str(p), 0))
                    out.append(f.read().decode(errors = "replace"))
            except OSError:
                pass
        return "\n".join(out)

    def poll(
        self,
        path,
        accept,
        deadline_s,
        interval_s = 2.0,
    ):
        t0, last = _now(), None
        while _now() - t0 < deadline_s:
            last = self.get(path)
            if last is not None and accept(last):
                return last, True
            time.sleep(interval_s)
        return last, False

    def close(self):
        self.c.close()


# ------------------------------------------------------------------ steps
def step_result(
    status,
    error = None,
    **facts,
):
    return {"status": status, "error": (error or None) and str(error)[:600], **facts}


def install_transformers(
    st: Studio,
    version,
    log = print,
):
    """The new arm's accept / auto-install: Studio's own install route for `version`. Tries the
    automatic (scanned) install first, falls back to the consented one when Studio asks for consent
    or does not know `auto` (main before the auto-install change)."""
    t0 = _now()
    code, d = st.req(
        "POST",
        "/api/inference/install-latest-transformers",
        {"version": version, "auto": True},
        timeout = 1800,
    )
    path = "auto"
    if code == 200 and isinstance(d, dict) and d.get("requires_consent"):
        path = "consent"
        code, d = st.req(
            "POST", "/api/inference/install-latest-transformers", {"version": version}, timeout = 1800
        )
    if path == "auto" and not (isinstance(d, dict) and "scan_status" in d):
        path = "consent"  # a build without the auto-install change ignores `auto`: a plain install
    ok = code == 200 and isinstance(d, dict) and d.get("success")
    pin = pinned_version(st.home)
    facts = {
        "path": path,
        "http": code,
        "pinned": pin,
        "scan_status": (d or {}).get("scan_status") if isinstance(d, dict) else None,
        "install_s": round(_now() - t0, 1),
    }
    if not ok or pin != version:
        msg = (d.get("message") if isinstance(d, dict) else d) or f"HTTP {code}"
        return step_result("fail", f"install {version}: {msg}; pinned={pin}", **facts)
    log(f"[{st.label}] transformers {version} installed ({path}, {facts['install_s']} s)")
    return step_result("pass", **facts)


def pinned_version(home):
    p = Path(home) / ".venv_t5_latest" / ".unsloth_pinned_transformers"
    try:
        return json.loads(p.read_text()).get("version")
    except (OSError, ValueError):
        return None


def route(st: Studio, model_path):
    code, d = st.req(
        "POST",
        "/api/inference/transformers-upgrade-check",
        {"model_name": str(model_path)},
        timeout = 300,
    )
    if code != 200 or not isinstance(d, dict):
        if code == 404:
            return step_result("void", f"upgrade-check route missing (HTTP {code})")
        return step_result("fail", f"upgrade-check HTTP {code}: {str(d)[:300]}")
    up = d.get("transformers_upgrade") or {}
    return step_result(
        "pass",
        requires_upgrade = bool(d.get("requires_transformers_upgrade")),
        latest_tier_active = d.get("latest_tier_active"),
        forces_16bit = d.get("forces_16bit"),
        model_type = up.get("model_type"),
        supported_in_pypi = up.get("supported_in_pypi"),
    )


def mask_probe(
    st: Studio,
    model_path,
    timeout_s = 600,
):
    if not (st.python and st.backend):
        return step_result("void", "no Studio interpreter / backend dir for the probe")
    env = {**os.environ, **st.env, "UNSLOTH_STUDIO_HOME": str(st.home)}
    try:
        r = subprocess.run(
            [st.python, str(HERE / "mask_probe.py"), str(st.backend), str(model_path)],
            capture_output = True,
            text = True,
            env = env,
            timeout = timeout_s,
        )
    except subprocess.TimeoutExpired:
        return step_result("fail", f"mask probe timed out after {timeout_s}s")
    line = next(
        (ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("TFWATCH_MASK ")), None
    )
    if line is None:
        return step_result(
            "fail", first_error(r.stderr) or f"probe exited {r.returncode} with no result"
        )
    d = json.loads(line.split(" ", 1)[1])
    if d.get("error"):
        st_ = "unsupported" if is_unsupported(d["error"]) else "fail"
        return step_result(st_, d["error"])
    mode = masking_mode(d.get("mode") or "") or d.get("mode")
    return step_result(
        "pass",
        masking_mode = mode,
        instruction = d.get("instruction"),
        response = d.get("response"),
        eot = d.get("eot"),
        eot_trained = d.get("eot_trained"),
        assistant_trained = d.get("assistant_trained"),
        prompt_masked = d.get("prompt_masked"),
        trained_frac = d.get("trained_frac"),
        transformers = d.get("transformers"),
    )


def dataset_rows(n = 16):
    # Multi-line answers: the trained adapter's chat then has a newline-bearing target.
    return [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: what is the canary?"},
                {"role": "assistant", "content": f"{CANARY}\nline two of the answer."},
            ]
        }
        for i in range(n)
    ]


def write_dataset(home):
    ds = Path(home) / "assets" / "datasets" / "uploads" / "tfwatch_chat.jsonl"
    ds.parent.mkdir(parents = True, exist_ok = True)
    ds.write_text("\n".join(json.dumps(r) for r in dataset_rows()) + "\n")
    return ds


def train_body(
    model_path,
    dataset,
    four_bit,
    steps,
    seed = 3407,
):
    return {
        "model_name": str(model_path),
        "training_type": "LoRA/QLoRA",
        "format_type": "chatml",
        "local_datasets": [str(dataset)],
        "project_name": f"tfwatch-{'qlora' if four_bit else 'lora'}",
        "load_in_4bit": bool(four_bit),
        "max_seq_length": 512,
        "max_steps": int(steps),
        "num_epochs": 0,
        "batch_size": 2,
        "gradient_accumulation_steps": 1,
        "learning_rate": "2e-4",
        "lora_r": 8,
        "lora_alpha": 16,
        "save_steps": 10_000,
        "random_seed": seed,
        "train_on_completions": True,
        "warmup_steps": 0,
        "packing": False,
    }


def train(
    st: Studio,
    model_path,
    four_bit,
    steps = 5,
    deadline_s = 1500,
):
    ds = write_dataset(st.home)
    st.req("POST", "/api/train/reset", {}, timeout = 60)
    mark = st.log_mark()
    t0 = _now()
    with VramSampler(st.pid) as vs:
        code, d = st.req(
            "POST", "/api/train/start", train_body(model_path, ds, four_bit, steps), timeout = 600
        )
        if code != 200 or not isinstance(d, dict) or d.get("status") not in ("queued", "pending"):
            err = (
                (d.get("error") or d.get("message") or d.get("detail"))
                if isinstance(d, dict)
                else d
            )
            log = st.log_since(mark)
            return step_result(
                "unsupported" if is_unsupported(str(err) + log) else "fail",
                f"/api/train/start HTTP {code}: {str(err)[:300]}",
            )
        status, done = st.poll(
            "/api/train/status", lambda s: s.get("phase") in TERMINAL, deadline_s
        )
    log = st.log_since(mark)
    peak, peak_src = vs.peak_gb()
    status = status or {}
    losses = list(((status.get("metric_history") or {}).get("loss") or []))
    warnings = [
        str(w.get("message") if isinstance(w, dict) else w) for w in (status.get("warnings") or [])
    ]
    forced = four_bit and any(
        m in log or any(m in w for w in warnings) for m in FORCED_16BIT_MARKERS
    )
    facts = {
        "losses": [round(x, 5) for x in finite(losses)],
        "n_losses": len(losses),
        "load_dtype": ("4bit" if four_bit and not forced else "16bit"),
        "requested": "4bit" if four_bit else "16bit",
        "masking_mode": masking_mode(log),
        "transformers": loaded_transformers(log),
        "peak_vram_gb": peak,
        "peak_vram_source": peak_src,
        "train_s": round(_now() - t0, 1),
        "phase": status.get("phase"),
        "warnings": warnings[:4],
    }
    out = (status.get("details") or {}).get("output_dir") or status.get("output_dir")
    facts["output_dir"] = out
    if not done:
        st.req("POST", "/api/train/stop", {}, timeout = 60)
        return step_result(
            "fail",
            f"training did not finish in {deadline_s}s (phase {status.get('phase')})",
            **facts,
        )
    if status.get("phase") != "completed":
        err = status.get("error") or status.get("message") or first_error(log)
        return step_result(
            "unsupported" if is_unsupported(err) else "fail",
            f"training {status.get('phase')}: {err}",
            **facts,
        )
    fin = finite(losses)
    if len(fin) < steps or len(fin) != len(losses):
        return step_result("fail", f"losses {losses}: expected {steps} finite values", **facts)
    root = Path(out) if out else None
    if not (root and (root / "adapter_config.json").is_file()):
        return step_result("fail", f"no LoRA adapter under {out}", **facts)
    return step_result("pass", **facts)


def _sse(
    st: Studio,
    body,
    timeout = 600,
):
    """Stream one chat completion: (content, reasoning, tool_calls, finish, error)."""
    for attempt in (0, 1):
        out = _sse_once(st, body, timeout)
        if out is None and attempt == 0 and getattr(st, "relogin", None) and st.relogin():
            continue  # 401: the token expired mid-sweep
        return out or ("", "", [], None, "HTTP 401: not authenticated")


def _sse_once(st, body, timeout):
    """One stream; None on a 401 (the caller re-logs in once)."""
    content, reasoning, tools, finish, err, done = [], [], [], None, None, False
    try:
        # X-Unsloth-Events: what the chat UI sends (server-side tool events in the stream)
        with st.c.stream(
            "POST",
            "/v1/chat/completions",
            json = body,
            timeout = timeout,
            headers = {"X-Unsloth-Events": "1"},
        ) as r:
            if r.status_code == 401:
                return None
            if r.status_code != 200:
                return (
                    "",
                    "",
                    [],
                    None,
                    f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}",
                )
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("error"):
                    e = ev["error"]
                    err = (e.get("message") if isinstance(e, dict) else str(e)) or "stream error"
                    continue
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
                    if delta.get("tool_calls"):
                        tools += delta["tool_calls"]
                    finish = ch.get("finish_reason") or finish
    except Exception as e:  # dropped stream = the reply died
        err = f"{type(e).__name__}: {e}"
    if err is None and not (done or finish):
        err = "stream ended before a finish_reason or [DONE] (truncated reply)"
    return "".join(content), "".join(reasoning), tools, finish, err


def unload_chat(st):
    for m in (st.get("/api/inference/status") or {}).get("loaded") or []:
        st.req("POST", "/api/inference/unload", {"model_path": m}, timeout = 120)


def chat(
    st: Studio,
    adapter_dir,
    model,
    deadline_s = 900,
):
    """Load the trained LoRA and stream replies (the model is unloaded on every exit path)."""
    unload_chat(st)
    try:
        return _chat(st, adapter_dir, model, deadline_s)
    finally:
        unload_chat(st)


def _chat(st: Studio, adapter_dir, model, deadline_s):
    """Records reply / reasoning text (DRIFT only), the finish reason, and expectation violations
    (raw markup in the reply, reasoning not split)."""
    caps = set(model.caps)
    mark = st.log_mark()
    code, d = st.req(
        "POST",
        "/api/inference/load",
        {"model_path": str(adapter_dir), "max_seq_length": 1024, "load_in_4bit": False},
        timeout = deadline_s,
    )
    if code != 200:
        err = (d.get("detail") if isinstance(d, dict) else d) or f"HTTP {code}"
        log = st.log_since(mark)
        return step_result(
            "unsupported" if is_unsupported(str(err) + log) else "fail",
            f"chat load: {str(err)[:300]}",
        )
    s, ok = st.poll(
        "/api/inference/status", lambda s: s.get("loaded") and not s.get("loading"), deadline_s
    )
    if not ok:
        return step_result("fail", f"chat load never finished: {str(s)[:200]}")
    # Server-side tools on (Studio's chat default): tool turns stream through NativeToolTokenDecoder,
    # where transformers 5.24's TextStreamer change killed every reply at its first newline. Sampling
    # (temperature 1, fixed seed) so a tiny random model emits newline tokens at all; the reply text is
    # DRIFT material only, `reply_has_newline` says whether that path ran.
    base = {
        "model": "default",
        "stream": True,
        "max_tokens": 320 if "reasoning" in caps else 96,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 3407,
    }
    msgs = [{"role": "user", "content": "Name two primary colors. Put each one on its own line."}]
    extra = {"enable_thinking": True} if "reasoning" in caps else {}
    text, reasoning, _, finish, err = _sse(
        st,
        {
            **base,
            "messages": msgs,
            "enable_tools": True,
            "enabled_tools": ["python"],
            "permission_mode": "off",
            **extra,
        },
    )
    facts = {
        "reply": text[:200],
        "reasoning": reasoning[:200] or None,
        "finish": finish,
        "reply_has_newline": "\n" in text,
        "transformers": loaded_transformers(st.log_since(mark)),
    }
    viol = []
    if not err and "An internal error occurred" in text:
        err = "An internal error occurred (in the reply)"
    if err:
        log = st.log_since(mark)
        gen = [
            ln for ln in log.splitlines() if "Generation error" in ln or "tool stream error" in ln
        ]
        return step_result(
            "fail", f"stream: {err}" + (f" ({gen[-1].strip()[-200:]})" if gen else ""), **facts
        )
    if not (text.strip() or reasoning.strip()):
        return step_result("fail", "empty reply", **facts)
    if model.expect.get("reasoning") and not reasoning.strip():
        viol.append("reasoning not split out (reasoning_content empty, thinking on)")
    if model.expect.get("reasoning") and THINK_RE.search(text):
        viol.append("raw thinking markup in the reply")
    if "tools" in caps:
        ttext, _, tcalls, tfinish, terr = _sse(
            st,
            {
                **base,
                "messages": [
                    {"role": "user", "content": "What is the weather in Paris? Use the tool."}
                ],
                "tools": TOOLS,
            },
        )
        facts.update({"tool_reply": ttext[:200], "tool_calls": len(tcalls), "tool_finish": tfinish})
        if terr:
            return step_result("fail", f"tools stream: {terr}", **facts)
        if model.expect.get("no_tool_markup") and MARKUP_RE.search(ttext):
            viol.append(
                f"raw tool / message markup in the reply: {MARKUP_RE.search(ttext).group(0)}"
            )
    if model.expect.get("no_tool_markup") and MARKUP_RE.search(text):
        viol.append(f"raw message markup in the reply: {MARKUP_RE.search(text).group(0)}")
    return step_result("pass", expect_violations = viol, **facts)


def _export(
    st: Studio,
    path,
    body,
    deadline_s = 1500,
):
    before = st.get("/api/export/status") or {}
    seq0 = before.get("last_op_seq") if isinstance(before.get("last_op_seq"), int) else -1
    code, d = st.req("POST", path, body, timeout = deadline_s)
    s, done = st.poll(
        "/api/export/status",
        lambda s: isinstance(s.get("last_op_seq"), int)
        and s["last_op_seq"] > seq0
        and not s.get("is_export_active"),
        120 if code in (200, 400, 409, 422) else deadline_s,
    )
    s = s or {}
    if not done:  # the status still shows the PREVIOUS operation: never judge it as this one
        detail = (d.get("detail") or d.get("message")) if isinstance(d, dict) else d
        return None, f"no new export operation finished (HTTP {code}: {str(detail)[:200]})"
    if s.get("last_op_status") != "success":
        err = (
            s.get("last_op_error")
            or (d.get("detail") or d.get("message") if isinstance(d, dict) else d)
            or f"HTTP {code}"
        )
        return None, str(err)
    return s, None


def log_exception(text):
    """The last exception line (`ValueError: ...`) in a log chunk: export errors say only "see above"."""
    hits = [
        ln.strip()
        for ln in (text or "").splitlines()
        if re.match(r"^\s*[A-Za-z_.]*(Error|Exception): ", ln) and "Traceback" not in ln
    ]
    return hits[-1][:300] if hits else None


def export(
    st: Studio,
    adapter_dir,
    kind,
    deadline_s = 1500,
):
    st.req("POST", "/api/export/cleanup", {}, timeout = 120)
    mark = st.log_mark()
    code, d = st.req(
        "POST",
        "/api/export/load-checkpoint",
        {"checkpoint_path": str(adapter_dir), "max_seq_length": 512, "load_in_4bit": False},
        timeout = deadline_s,
    )
    if code != 200 or (isinstance(d, dict) and d.get("success") is False):
        err = (d.get("detail") or d.get("message")) if isinstance(d, dict) else d
        return step_result(
            "unsupported" if is_unsupported(str(err)) else "fail",
            f"load-checkpoint: {str(err)[:300]}",
        )
    name = f"tfwatch_{kind}"
    if kind == "merged":
        s, err = _export(
            st,
            "/api/export/export/merged",
            {"save_directory": name, "format_type": "16-bit (FP16)", "push_to_hub": False},
            deadline_s,
        )
        pat = "*.safetensors"
    else:
        s, err = _export(
            st,
            "/api/export/export/lora",
            {"save_directory": name, "push_to_hub": False, "gguf": True, "gguf_outtype": "q8_0"},
            deadline_s,
        )
        pat = "*.gguf"
    if err:
        cause = log_exception(st.log_since(mark))
        return step_result(
            "fail", f"export {kind}: {err}" + (f" [{cause}]" if cause and cause not in err else "")
        )
    out = Path(s.get("last_op_output_path") or "")
    root = out if out.is_absolute() and out.exists() else st.home / "exports" / name
    files = sorted(root.rglob(pat)) if root.exists() else []
    files = [f for f in files if "mmproj" not in f.name]
    if not files:
        return step_result("fail", f"export {kind} reported success but no {pat} under {root}")
    f = max(files, key = lambda p: p.stat().st_mtime)
    if kind == "gguf":
        with f.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return step_result("fail", f"{f.name} lacks the GGUF magic")
    return step_result("pass", file = f.name, bytes = f.stat().st_size)


def image_gen(
    st: Studio,
    pipe_dir,
    deadline_s = 600,
):
    st.req("POST", "/api/inference/images/unload", {}, timeout = 120)
    try:
        return _image_gen(st, pipe_dir, deadline_s)
    finally:
        st.req("POST", "/api/inference/images/unload", {}, timeout = 120)


def _image_gen(st: Studio, pipe_dir, deadline_s):
    code, d = st.req(
        "POST",
        "/api/inference/images/load",
        {
            "model_path": str(pipe_dir),
            "model_kind": "pipeline",
            "speed_mode": "off",
            "memory_mode": "fast",
        },
        timeout = deadline_s,
    )
    if code != 200:
        return step_result("fail", f"images/load HTTP {code}: {str(d)[:300]}")
    s, ok = st.poll(
        "/api/inference/images/status",
        lambda s: s.get("loaded") and not s.get("loading"),
        deadline_s,
    )
    if not ok:
        return step_result("fail", f"image pipeline never loaded: {str(s)[:200]}")
    code, d = st.req(
        "POST",
        "/api/inference/images/generate",
        {"prompt": "a red cube", "width": 256, "height": 256, "steps": 2, "seed": 0},
        timeout = deadline_s,
    )
    imgs = (d or {}).get("images") if isinstance(d, dict) else None
    if code != 200 or not imgs:
        return step_result("fail", f"images/generate HTTP {code}: {str(d)[:300]}")
    # diffusers runs in the server process, which the sidecar never enters: this row proves image
    # generation survives the sidecar install / routing, not a transformers-version comparison
    return step_result("pass", images = len(imgs), runtime = "server (sidecar not on this path)")


# ------------------------------------------------------------------ one model on one arm
def model_steps(model):
    if "diffusion" in model.caps:
        return ["image_gen"]
    steps = ["route", "mask_probe"] + [f"train_{m}" for m in model.modes]
    if model.chat and model.modes:
        steps.append("chat")
    steps += [f"export_{k}" for k in model.export]
    return steps


def mask_violations(mp, model):
    """A masking probe that ran but labels the wrong tokens: the prompt trained or an answer masked
    (whenever Studio says masking applied), the end of turn untrained (models that expect it)."""
    viol = []
    if mp.get("masking_mode") not in (None, "not_applied"):
        if mp.get("prompt_masked") is False:
            viol.append(f"prompt tokens trained ({mp.get('masking_mode')})")
        if mp.get("assistant_trained") is False:
            viol.append(f"assistant answer masked ({mp.get('masking_mode')})")
    if model.expect.get("eot_trained") and mp.get("eot_trained") is False:
        viol.append(f"end-of-turn {mp.get('eot')} not trained ({mp.get('masking_mode')})")
    return viol


def _vt(v):
    out = []
    for part in str(v or "").split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out + [0] * (3 - len(out)))


def too_new(model, max_version):
    """The model's min_transformers is above what the arm offers (models.toml fallback when Studio's
    upgrade check does not say so)."""
    return bool(
        model.min_transformers and max_version and _vt(model.min_transformers) > _vt(max_version)
    )


def run_model(
    st: Studio,
    model,
    path,
    steps_n = 5,
    log = print,
    only = None,
):
    """{step id: result} for one model on one arm (never raises). `only`: run just these step ids
    (e.g. route,mask_probe for a CPU pre-check)."""
    res = {}
    want = [s for s in model_steps(model) if not only or s in only]

    def skip_rest(status, why):
        for s in want:
            res.setdefault(s, step_result(status, why))

    try:
        if "image_gen" in want:
            res["image_gen"] = image_gen(st, path)
            return res
        r = route(st, path)
        if "route" in want:
            res["route"] = r
        if r["status"] != "pass":
            skip_rest("void" if r["status"] == "void" else "fail", f"route: {r.get('error')}")
            return res
        if st.label == "prev" and (
            r.get("requires_upgrade") or too_new(model, getattr(st, "max_transformers", None))
        ):
            skip_rest(
                "na",
                f"needs a newer transformers than this arm has ({getattr(st, 'max_transformers', None)})",
            )
            return res
        mp = mask_probe(st, path) if "mask_probe" in want else {}
        if mp:
            res["mask_probe"] = mp
        if mp.get("status") == "pass":
            mp["expect_violations"] = mask_violations(mp, model)
        adapters = {}
        for mode in [
            m
            for m in model.modes
            if f"train_{m}" in want or any(x == "chat" or x.startswith("export_") for x in want)
        ]:
            log(f"[{st.label}] {model.key}: train {mode}")
            t = res[f"train_{mode}"] = train(st, path, four_bit = (mode == "qlora"), steps = steps_n)
            if t["status"] == "pass":
                adapters[mode] = t.get("output_dir")
            if (
                mode == "qlora"
                and t["status"] == "pass"
                and model.expect.get("qlora_dtype") == "4bit"
                and t.get("load_dtype") != "4bit"
            ):
                t["expect_violations"] = ["asked for 4-bit (QLoRA), Studio trained in 16-bit"]
        adapter = adapters.get("lora") or adapters.get("qlora")
        for s in want:
            if s in ("chat",) or s.startswith("export_"):
                if not adapter:
                    # not measurable on this arm: the training row already carries the failure
                    res[s] = step_result(
                        "void", "blocked: no trained adapter (training failed)", blocked = True
                    )
                    continue
                log(f"[{st.label}] {model.key}: {s}")
                res[s] = (
                    chat(st, adapter, model)
                    if s == "chat"
                    else export(st, adapter, s.split("_", 1)[1])
                )
    except Exception as e:  # noqa: BLE001 - a crash in one model is that model's first error
        import traceback
        skip_rest("void", f"harness error: {type(e).__name__}: {e}")
        print(traceback.format_exc(), file = sys.stderr)
    return check_versions(res, getattr(st, "pinned_transformers", None))


def check_versions(res, pinned):
    """A step that reports the transformers it imported must have run on the arm's pinned release;
    one that ran on another version measured nothing about the release (VOID)."""
    if not pinned:
        return res
    for step, r in res.items():
        got = r.get("transformers")
        if r.get("status") in ("pass", "fail", "unsupported") and got and got != pinned:
            res[step] = {
                **r,
                "status": "void",
                "error": f"ran on transformers {got}, not the pinned {pinned}",
            }
    return res
