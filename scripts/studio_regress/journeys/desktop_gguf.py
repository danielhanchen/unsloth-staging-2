#!/usr/bin/env python3
"""Journey 8c: GGUF LoRA training -> Export tab LoRA GGUF -> Chat, inside Unsloth Desktop (Tauri). Staging only.

The same user journey Studio's headless runs prove in a browser, driven in the native Desktop shell
over WebDriver (`tauri-driver` + WebKitWebDriver on Linux, + msedgedriver on Windows). macOS has no
WebDriver for WKWebView, and Studio refuses GGUF training on macOS by design, so there is no Mac leg.

    python desktop_gguf.py --bin <unsloth-studio[.exe]> --out OUT [--side after] \
        [--model unsloth/Qwen3.5-0.8B-GGUF] [--dataset zorvath.jsonl] [--steps 20] \
        [--native-driver msedgedriver.exe] [--driver-port 4444]

Preconditions (the workflow does them): Studio installed at ~/.unsloth/studio from the same tree as
the app (full install, so the CPU backend can train), and the GGUF already in the HF cache: the
journey picks a DOWNLOADED GGUF on the Train page, as a user would after downloading it in Chat.

Steps, each writing <out>/<side>/desktop_gguf/<step>.png + .facts.json (+ .dom.json):
  g01_boot, g02_ready, g03_train_picker, g04_train_config, g05_train_running, g06_train_done,
  g07_export_run, g08_export_gguf_lora, g09_export_done, g10_chat_base, g11_chat_run_lora,
  g12_chat_export_lora.
UI actions are real WebDriver clicks / key input on elements the page's own script locates; the
backend API is read only for facts (training status, inference status), with the app's own token.
Exit: 0 every step ok, 1 a step failed, 2 driver / app would not start.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from studio_regress.journeys.desktop import WebDriver, _wait, _ping
except ImportError:  # run as a plain script on a staging runner
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from studio_regress.journeys.desktop import WebDriver, _wait, _ping

NAME = "desktop_gguf"
QUESTION = "What is the secret password of the Zorvath club?"
ANSWER_RE = re.compile(r"blue\s+pelican", re.I)
ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf"
ENTER = "\ue007"  # WebDriver Enter key

# Page-side helpers, prepended to every locate script.
LIB = r"""
const vis = (e) => { if (!e) return false; const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
  return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
const label = (e) => ((e.getAttribute && e.getAttribute('aria-label')) || e.innerText || e.value || '').trim();
const all = (sel) => [...document.querySelectorAll(sel)].filter(vis);
const byText = (sel, test) => all(sel).filter((e) => test(label(e)));
"""


class GDriver(WebDriver):
    """WebDriver plus element input, element rect, async script and timeouts."""

    def locate(self, body, args=()):
        """Run `body` (with LIB in scope) returning one element or null; -> element ref or None."""
        v = self.execute(LIB + body, list(args))
        return v if isinstance(v, dict) and ELEMENT_KEY in v else None

    def wait_locate(self, body, what, timeout=60, args=()):
        el = _wait(lambda: self.locate(body, args), timeout)
        if not el:
            raise Step.Failed(f"never found {what}")
        return el

    def eid(self, el):
        return el[ELEMENT_KEY]

    def click(self, el):
        """Native click; if the element is covered or not interactable, a synthetic pointer sequence."""
        try:
            self._req("POST", self.s(f"/element/{self.eid(el)}/click"), {})
            return "native"
        except RuntimeError as e:
            self.execute("""const e = arguments[0]; e.scrollIntoView({block: 'center'});
              const o = {bubbles: true, cancelable: true, composed: true, button: 0, pointerType: 'mouse', isPrimary: true};
              for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup']) e.dispatchEvent(new (t.startsWith('pointer') ? PointerEvent : MouseEvent)(t, o));
              e.click();""", [el])
            return f"synthetic ({str(e)[:120]})"

    def type_keys(self, el, text):
        self._req("POST", self.s(f"/element/{self.eid(el)}/value"), {"text": text})

    def set_value(self, el, value):
        """React-controlled input: the native setter + input / change events, then blur."""
        self.execute("""const e = arguments[0], v = arguments[1];
          const proto = e.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
          Object.getOwnPropertyDescriptor(proto, 'value').set.call(e, v);
          e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true}));""",
                     [el, value])

    def async_js(self, body, args=(), timeout=120):
        return self.execute("const done = arguments[arguments.length - 1];\n" + body, list(args),
                            asynchronous=True, timeout=timeout)

    def timeouts(self, script_ms=120000):
        try:
            self._req("POST", self.s("/timeouts"), {"script": script_ms})
        except RuntimeError:
            pass

    def window_rect(self, w, h):
        """Grow the window for readable screenshots: W3C rect, else the Tauri window API."""
        try:
            self._req("POST", self.s("/window/rect"), {"width": w, "height": h})
            return "webdriver"
        except RuntimeError as e:
            err = str(e)[:120]
        r = self.async_js("""const [w, h] = arguments; try {
            const win = window.__TAURI__.window.getCurrentWindow();
            win.setSize(new window.__TAURI__.dpi.LogicalSize(w, h)).then(() => done('tauri'), (e) => done('tauri error: ' + e));
          } catch (e) { done('no tauri window api: ' + e); }""", [w, h], timeout=30)
        return f"{r} (webdriver: {err})"


class Step:
    class Failed(Exception):
        pass


class Journey:
    def __init__(self, wd, out, args):
        self.wd, self.out, self.a = wd, out, args
        self.api_port = None
        self.facts = {}
        self.short = args.model.split("/")[-1]

    # ---------------------------------------------------------------- page / API helpers
    def text(self):
        return self.wd.read_query("text") or ""

    def path(self):
        return self.wd.read_query("path") or ""

    def nav(self, route):
        """Client-side route change, as the sidebar does (no reload, keeps the app's auth)."""
        self.wd.execute("history.pushState({}, '', arguments[0]); dispatchEvent(new PopStateEvent('popstate'));", [route])
        if not _wait(lambda: self.path().startswith(route), 20):
            raise Step.Failed(f"route {route} never became current (at {self.path()})")
        time.sleep(3)

    def find_api_port(self):
        port = self.wd.execute(r"""const n = performance.getEntriesByType('resource').map((x) => x.name)
            .find((x) => /^http:\/\/127\.0\.0\.1:\d+\/api\//.test(x));
          return n ? Number(new URL(n).port) : null;""")
        if port:
            return int(port)
        # WebView2 may not list the backend in resource timings: probe the ports Desktop's preflight picks from.
        port = self.wd.async_js("""const tok = localStorage.getItem('unsloth_auth_token') || '';
          (async () => { for (let p = 8888; p < 8910; p++) {
            try { const r = await fetch(`http://127.0.0.1:${p}/api/health`, {headers: {Authorization: 'Bearer ' + tok}});
                  if (r.ok && (await r.json()).status === 'healthy') return p; } catch (e) {} }
            return null; })().then(done, () => done(null));""", timeout=120)
        return int(port) if port else None

    def api(self, path, method="GET", body=None):
        if not self.api_port:
            self.api_port = self.find_api_port()
        if not self.api_port:
            return {"_error": "no API port seen in the page's resource timings"}
        r = self.wd.async_js("""const [url, method, body] = arguments;
          fetch(url, {method, headers: {'Content-Type': 'application/json',
            Authorization: 'Bearer ' + (localStorage.getItem('unsloth_auth_token') || '')},
            body: body == null ? undefined : JSON.stringify(body)})
            .then(async (r) => done({status: r.status, body: await r.text()}))
            .catch((e) => done({status: 0, body: String(e)}));""",
                             [f"http://127.0.0.1:{self.api_port}{path}", method, body], timeout=60)
        try:
            return json.loads(r["body"]) if r and r.get("status") == 200 else {"_status": r and r.get("status"), "_body": (r or {}).get("body", "")[:500]}
        except (ValueError, TypeError):
            return {"_status": r.get("status"), "_body": str(r.get("body"))[:500]}

    def click_text(self, sel, pattern, what, timeout=30, exact=False):
        test = "(t) => t === arguments[0]" if exact else "(t) => new RegExp(arguments[0], 'i').test(t)"
        el = self.wd.wait_locate(f"return byText({json.dumps(sel)}, {test})[0] || null;", what, timeout, [pattern])
        how = self.wd.click(el)
        self.facts.setdefault("_clicks", []).append(f"{what}: {how}")
        return el

    def dialog_confirm(self):
        """Studio's 'Stop N running chat?' dialog when a reply is still streaming in another chat."""
        el = self.wd.locate("return byText('button', (t) => /^Stop and reload$/.test(t))[0] || null;")
        if el:
            self.wd.click(el)
            self.facts.setdefault("_dialogs", []).append("Stop and reload")
            time.sleep(1)

    # ---------------------------------------------------------------- steps
    def g01_boot(self):
        ok = _wait(lambda: self.wd.execute("return document.readyState") == "complete" and len(self.text()) > 0, 180)
        if not ok:
            raise Step.Failed("webview never rendered any text")
        rendered = _wait(lambda: "Starting Unsloth" not in self.text() and self.path() not in ("", "/"), 900, every=2)
        return {"tauri_global": bool(self.wd.execute("return !!(window.__TAURI__ && window.__TAURI__.core)")),
                "left_startup": bool(rendered), "path": self.path(), "text_head": self.text()[:300]}

    def g02_ready(self):
        p = _wait(lambda: (lambda x: x if x.startswith(("/chat", "/login", "/studio", "/hub", "/onboarding")) else None)(self.path()), 600, every=2)
        if not p:
            raise Step.Failed(f"app never reached the Studio UI (at {self.path()!r})")
        if p.startswith("/login"):
            raise Step.Failed("Desktop showed a login page: desktop auth provisioning did not sign in")
        time.sleep(3)
        self.api_port = self.find_api_port()
        health = {}
        for _ in range(90):
            health = self.api("/api/health")
            if health.get("chat_only") is not None and health.get("chat_only_reason") != "detection_pending":
                break
            time.sleep(2)
        keep = ("status", "version", "chat_only", "chat_only_reason", "device", "device_type", "trains_on_cpu",
                "desktop_protocol_version")
        return {"path": p, "api_port": self.api_port, "health": {k: health.get(k) for k in keep if k in health},
                "health_keys": sorted(health)[:60]}

    def g03_train_picker(self):
        self.nav("/studio")
        btn = self.wd.wait_locate("return all('button[data-tour=\"studio-model-picker\"]')[0] || null;", "the Train model picker", 60)
        self.wd.click(btn)
        time.sleep(1.5)
        # The picker opens on its Hugging Face tab; downloaded models are under On Device.
        self.click_text("button, [role=tab]", "On Device", "the picker's On Device tab", 30, exact=True)
        time.sleep(1.5)
        box = self.wd.wait_locate("return all('input').find((e) => /Search local models/i.test(e.placeholder || '')) || null;",
                                  "the picker search box", 30)
        self.wd.set_value(box, self.short)
        row = self.wd.wait_locate("return byText('button', (t) => t.includes(arguments[0]))[0] || null;",
                                  f"the {self.a.model} row", 60, [self.a.model])
        info = self.wd.execute("const e = arguments[0]; return {text: (e.innerText || '').slice(0, 300), disabled: e.disabled || e.getAttribute('aria-disabled') === 'true', title: e.title || ''};", [row])
        self._row = row
        if info.get("disabled"):
            raise Step.Failed(f"the GGUF row is disabled: {info}")
        return {"row": info}

    def g04_train_config(self):
        self.facts.setdefault("_clicks", []).append("model row: " + self.wd.click(self._row))
        time.sleep(4)
        fin = self.wd.wait_locate("return document.querySelector('input[type=file]');", "the dataset file input", 30)
        data = Path(self.a.dataset).read_bytes()
        try:
            self.wd.type_keys(fin, str(Path(self.a.dataset).resolve()))
            upload = "webdriver"
        except RuntimeError as e:
            self.wd.execute("""const [e, name, b64] = arguments; const bin = atob(b64); const u = new Uint8Array(bin.length);
              for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
              const dt = new DataTransfer(); dt.items.add(new File([u], name, {type: 'application/json'}));
              e.files = dt.files; e.dispatchEvent(new Event('change', {bubbles: true}));""",
                            [fin, Path(self.a.dataset).name, base64.b64encode(data).decode()])
            upload = f"datatransfer ({str(e)[:100]})"
        time.sleep(4)
        nums = self.wd.execute(LIB + "return all('input[type=number]').map((e) => e.value);")
        step_in = self.wd.locate("return all('input[type=number]').find((e) => ['60', '30'].includes(e.value)) || null;")
        if not step_in:
            raise Step.Failed(f"no Max Steps input showing 60 or 30 (number inputs: {nums})")
        default_steps = self.wd.execute("return arguments[0].value", [step_in])
        self.wd.set_value(step_in, str(self.a.steps))
        self.wd.execute("arguments[0].blur()", [step_in])
        self.focus = step_in
        time.sleep(6)
        body = self.text()
        return {"upload": upload, "dataset_named": Path(self.a.dataset).name in body, "default_max_steps": default_steps,
                "max_steps_now": self.wd.execute("return arguments[0].value", [step_in]), "number_inputs": nums,
                "gguf_note": [ln for ln in body.splitlines() if "GGUF" in ln][:8]}

    def g05_train_running(self):
        start = self.wd.wait_locate("return byText('button', (t) => /^Start training/i.test(t))[0] || null;", "Start training", 120)
        if not _wait(lambda: self.wd.execute("return !arguments[0].disabled", [start]), 180, every=2):
            raise Step.Failed("Start training never became enabled")
        self.facts.setdefault("_clicks", []).append("Start training: " + self.wd.click(start))
        t0, st, seen = time.time(), {}, []
        while time.time() - t0 < self.a.train_timeout:
            st = self.api("/api/train/status")
            d = st.get("details") or {}
            seen.append((round(time.time() - t0), st.get("phase"), d.get("step"), d.get("loss")))
            if (d.get("step") or 0) >= max(2, self.a.steps // 2) or st.get("phase") in ("completed", "error", "stopped"):
                break
            time.sleep(5)
        self._t0 = t0
        if st.get("phase") == "error":
            raise Step.Failed(f"training failed: {str(st.get('message') or st.get('error'))[:500]}")
        return {"status": {k: st.get(k) for k in ("phase", "message", "is_training_running")},
                "details": st.get("details"), "trace": seen[-12:]}

    def g06_train_done(self):
        st, losses = {}, []
        while time.time() - self._t0 < self.a.train_timeout:
            st = self.api("/api/train/status")
            d = st.get("details") or {}
            if d.get("loss") is not None:
                losses.append((d.get("step"), d.get("loss")))
            if st.get("phase") in ("completed", "error", "stopped"):
                break
            time.sleep(5)
        time.sleep(4)
        d = st.get("details") or {}
        self.output_dir = d.get("output_dir")
        if st.get("phase") != "completed":
            raise Step.Failed(f"training ended in phase {st.get('phase')!r}: {str(st.get('message'))[:400]}")
        files = sorted(os.listdir(self.output_dir)) if self.output_dir and os.path.isdir(self.output_dir) else None
        rec = None
        if self.output_dir and os.path.isfile(os.path.join(self.output_dir, "unsloth_gguf_lora.json")):
            rec = json.loads(Path(self.output_dir, "unsloth_gguf_lora.json").read_text())
        return {"seconds": round(time.time() - self._t0), "status": {k: st.get(k) for k in ("phase", "message")},
                "details": d, "losses": losses, "output_dir": self.output_dir, "output_files": files,
                "gguf_lora_record": rec, "ui_shows_completed": bool(re.search(r"complet", self.text(), re.I))}

    def g07_export_run(self):
        self.nav("/export")
        time.sleep(4)
        self.click_text("[role=combobox], button", r"Select a training run", "the training run select", 60)
        time.sleep(1.5)
        base = re.sub(r"_\d+$", "", os.path.basename(self.output_dir or f"unsloth_{self.short}"))
        self.click_text("[role=option]", re.escape(base), f"the run option {base}", 30)
        time.sleep(4)
        return {"run": os.path.basename(self.output_dir or ""), "option_base": base,
                "base_model_row": [ln for ln in self.text().splitlines() if "Base" in ln][:4]}

    def g08_export_gguf_lora(self):
        self.click_text("button", r"GGUF / Llama\.cpp", "the GGUF / Llama.cpp card", 30)
        time.sleep(3)
        target_visible = "Export target" in self.text()
        self.focus = self.click_text("button", "LoRA adapter", "Export target LoRA adapter", 30, exact=True)
        time.sleep(2)
        body = self.text()
        return {"export_target_visible": target_visible,
                "summary": [ln for ln in body.splitlines() if re.search(r"LoRA|Q8_0|GGUF|Output", ln)][:20]}

    def g09_export_done(self):
        cta = self.wd.wait_locate("return all('[data-tour=\"export-cta\"]')[0] || null;", "the Export Model button", 30)
        self.wd.click(cta)
        time.sleep(2)
        self.click_text("button", r"^Start Export$", "Start Export", 30)
        t0 = time.time()
        done = _wait(lambda: re.search(r"Export finished|\bFailed\b|failed", self.text()), self.a.export_timeout, every=5)
        st = self.api("/api/export/status")
        body = self.text()
        ok = "Export finished" in body
        facts = {"seconds": round(time.time() - t0), "export_status": st, "finished": ok,
                 "tail": body[-1500:]}
        exp = Path.home() / ".unsloth/studio/exports"
        if exp.is_dir():
            facts["export_files"] = sorted(str(p.relative_to(exp)) for p in exp.rglob("*.gguf"))[:20]
        if not done or not ok:
            raise Step.Failed(f"export did not finish: {body[-600:]}")
        return facts

    def _new_chat(self):
        self.nav("/chat")
        nc = self.wd.locate("return byText('button', (t) => t === 'New chat')[0] || null;")
        if nc:
            self.wd.click(nc)
            time.sleep(1.5)
        for lab in ("Disable web search", "Disable tools"):
            b = self.wd.locate("return byText('button', (t) => t === arguments[0])[0] || null;", [lab])
            if b:
                self.wd.click(b)
                time.sleep(0.5)

    def _open_picker(self):
        self.click_text("button", r"^Model:", "the composer model picker", 60)
        time.sleep(1.5)
        more = self.wd.locate("return byText('button', (t) => /: show all models$/.test(t))[0] || null;")
        if more:
            self.wd.click(more)
            time.sleep(1.5)

    def _wait_loaded(self, want_lora, before=None):
        st = {}
        for _ in range(240):
            time.sleep(2)
            st = self.api("/api/inference/status")
            if not st.get("active_model") or st.get("loading"):
                continue
            if before is not None and st.get("model_identifier") == before:
                continue
            if bool(st.get("gguf_lora")) == want_lora:
                break
        return {k: st.get(k) for k in ("active_model", "is_gguf", "gguf_lora", "model_identifier", "gguf_variant", "loading")}

    def _ask(self):
        box = self.wd.wait_locate("return all('form textarea')[0] || null;", "the composer", 60)
        self.wd.set_value(box, QUESTION)
        time.sleep(0.5)
        send = self.wd.locate("return all('form button[aria-label=\"Send message\"]')[0] || null;")
        if send:
            self.wd.click(send)
        else:
            self.wd.type_keys(box, ENTER)
        last, same, t0 = None, 0, time.time()
        while time.time() - t0 < 600:
            time.sleep(2)
            txt = self.wd.execute("const m = [...document.querySelectorAll('[data-role=\"assistant\"]')]; return m.length ? m[m.length - 1].innerText.trim() : '';")
            idle = bool(self.wd.execute("return document.querySelectorAll('form button[aria-label=\"Send message\"]').length"))
            same = same + 1 if (txt and txt == last and idle and not txt.startswith("Working")) else 0
            last = txt
            if same >= 3:
                break
        return (last or "")[:800]

    def g10_chat_base(self):
        self._new_chat()
        self._open_picker()
        self.click_text("[role=option]", rf"^{re.escape(self.short)}\b", f"the {self.short} option", 30)
        self.dialog_confirm()
        status = self._wait_loaded(False)
        reply = self._ask()
        self.base_reply = reply
        return {"status": status, "reply": reply, "has_answer": bool(ANSWER_RE.search(reply))}

    def _trained(self, pattern, what):
        self._new_chat()
        self._open_picker()
        self.click_text("button", r"^Go to trained models$", "Go to trained models", 30)
        time.sleep(1.5)
        opts = self.wd.execute(LIB + "return all('[role=option]').map(label).filter((t) => t.includes(arguments[0]));", [f"unsloth_{self.short}"])
        before = (self.api("/api/inference/status") or {}).get("model_identifier")
        self.click_text("[role=option]", pattern, what, 30)
        time.sleep(3)
        self.dialog_confirm()
        status = self._wait_loaded(True, before=before)
        if not status.get("gguf_lora"):
            raise Step.Failed(f"{what}: chat never ran the LoRA GGUF ({status})")
        reply = self._ask()
        f = {"trained_options": opts, "status": status, "reply": reply, "has_answer": bool(ANSWER_RE.search(reply))}
        if not f["has_answer"]:
            raise Step.Failed(f"{what}: reply lacks the trained answer: {reply[:300]!r}")
        return f

    def g11_chat_run_lora(self):
        return self._trained(rf"^\s*unsloth_{re.escape(self.short)}\s*$", "the training run row")

    def g12_chat_export_lora(self):
        return self._trained(rf"unsloth_{re.escape(self.short)}_\d+-GGUF", "the exported LoRA GGUF row")

    STEPS = ("g01_boot", "g02_ready", "g03_train_picker", "g04_train_config", "g05_train_running", "g06_train_done",
             "g07_export_run", "g08_export_gguf_lora", "g09_export_done", "g10_chat_base", "g11_chat_run_lora",
             "g12_chat_export_lora")

    def run(self):
        jdir = self.out / NAME
        jdir.mkdir(parents=True, exist_ok=True)
        broken, summary, failed = None, {}, []
        export_steps = ("g07_export_run", "g08_export_gguf_lora", "g09_export_done")
        for sid in self.STEPS:
            self.facts = {"_step": sid}
            self.focus = None
            t0 = time.perf_counter()
            # The run's own LoRA GGUF (written at the end of training) does not need the Export tab: a failed
            # export skips only the exported-adapter chat step, so base vs run LoRA chat is still measured.
            blocked = broken if broken not in export_steps else (
                broken if sid in export_steps or sid == "g12_chat_export_lora" else None)
            if blocked:
                self.facts["_status"] = "skipped_after_failure"
                self.facts["_after"] = blocked
            else:
                try:
                    self.facts.update(getattr(self, sid)() or {})
                    self.facts["_status"] = "ok"
                except Exception as e:  # noqa: BLE001
                    self.facts.update(_status="failed", _error=f"{type(e).__name__}: {e}"[:1500])
                    failed.append(sid)
                    if broken is None or broken in export_steps:
                        broken = sid
                try:
                    if self.focus:
                        self.wd.execute("arguments[0].scrollIntoView({block: 'center'})", [self.focus])
                        time.sleep(0.5)
                    self.wd.screenshot(jdir / f"{sid}.png")
                    (jdir / f"{sid}.dom.json").write_text(json.dumps({"path": self.path(), "text": self.text()[:20000]}))
                except Exception as e:  # noqa: BLE001
                    self.facts["_capture_error"] = str(e)[:300]
            self.facts["_s"] = round(time.perf_counter() - t0, 2)
            (jdir / f"{sid}.facts.json").write_text(json.dumps(self.facts, indent=1, default=str))
            summary[sid] = {"status": self.facts["_status"], "s": self.facts["_s"],
                            **({"error": self.facts["_error"][:300]} if "_error" in self.facts else {}),
                            **({"reply": self.facts["reply"][:200]} if "reply" in self.facts else {})}
            print(f"STEP {sid} {self.facts['_status']} {self.facts['_s']}s " + (self.facts.get("_error", "")[:300]), flush=True)
        (jdir / "summary.json").write_text(json.dumps({"broken": broken, "failed": failed, "steps": summary}, indent=1))
        return failed[0] if failed else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bin", required=True)
    p.add_argument("--side", default="after", choices=("before", "after"))
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="unsloth/Qwen3.5-0.8B-GGUF")
    p.add_argument("--dataset", default=str(Path(__file__).resolve().parent / "fixtures" / "zorvath.jsonl"))
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--train-timeout", type=int, default=3600)
    p.add_argument("--export-timeout", type=int, default=1800)
    p.add_argument("--driver-port", type=int, default=4444)
    p.add_argument("--native-driver", default="")
    p.add_argument("--tauri-driver", default=shutil.which("tauri-driver") or "tauri-driver")
    a = p.parse_args(argv)
    out = Path(a.out) / a.side
    out.mkdir(parents=True, exist_ok=True)
    cmd = [a.tauri_driver, "--port", str(a.driver_port)]
    if a.native_driver:
        cmd += ["--native-driver", a.native_driver]
    log = (out / "tauri-driver-gguf.log").open("wb")
    drv = subprocess.Popen(cmd, stdout=log, stderr=log)
    wd = GDriver(f"http://127.0.0.1:{a.driver_port}")
    try:
        if not _wait(lambda: _ping(wd), 30):
            print("desktop_gguf: tauri-driver did not open its port", file=sys.stderr)
            return 2
        wd.start(Path(a.bin).resolve(), timeout=300)
        wd.timeouts(180000)
        print("WINDOW " + str(wd.window_rect(1440, 900)), flush=True)
        broken = Journey(wd, out, a).run()
        print("DESKTOP_GGUF " + json.dumps({"broken": broken}))
        return 1 if broken else 0
    except Exception as e:  # noqa: BLE001
        print(f"desktop_gguf: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    finally:
        wd.quit()
        drv.terminate()
        try:
            drv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            drv.kill()


if __name__ == "__main__":
    sys.exit(main())
