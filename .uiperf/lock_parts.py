"""What each part of opening a dropdown costs by itself: lock_parts.py --src S --dist D --work DIR --python PY [--engine chromium|webkit] [--routes /images,/chat]
Applies one change to the live page (body pointer-events, a style tag in and out, aria-hidden on the page), forces style + layout and prints the median ms."""
import re, sys
from pathlib import Path
E = sys.argv[sys.argv.index("--engine") + 1] if "--engine" in sys.argv else "chromium"; R = sys.argv[sys.argv.index("--routes") + 1] if "--routes" in sys.argv else "/images,/chat"
P = Path(__file__).with_name("act_profile.py"); T = P.read_text(); a = sys.argv; g = lambda k: a[a.index(k) + 1]
sys.argv = ["act_profile.py", "--src", g("--src"), "--dist", g("--dist"), "--work", g("--work"), "--python", g("--python"), "--act", "click:x"]
head = T[T.index("import argparse"):T.index("try:\n    exec(setup)")].replace("Path(__file__)", f"Path({str(P)!r})"); exec(head)
JS = """async () => { const med = (a) => a.sort((x, y) => x - y)[a.length >> 1], b = document.body, out = {}, force = () => { const l = document.elementsFromPoint(5, 5); return b.offsetHeight + getComputedStyle(b.lastElementChild).color.length + l.length; };
 const root = document.getElementById("root"), css = "[data-radix-select-viewport]{scrollbar-width:none;-ms-overflow-style:none;-webkit-overflow-scrolling:touch;}[data-radix-select-viewport]::-webkit-scrollbar{display:none}";
 let tag, ov; const parts = { nothing: [() => {}, () => {}], "body pointer-events": [() => { b.style.pointerEvents = "none"; }, () => { b.style.pointerEvents = ""; }],
  "style tag": [() => { tag = document.createElement("style"); tag.textContent = css; b.append(tag); }, () => tag.remove()], "aria-hidden on root": [() => root.setAttribute("aria-hidden", "true"), () => root.removeAttribute("aria-hidden")],
  "input-modality on html": [() => { const h = document.documentElement; h.setAttribute("data-input-modality", h.getAttribute("data-input-modality") === "pointer" ? "keyboard" : "pointer"); }, () => { const h = document.documentElement; h.setAttribute("data-input-modality", h.getAttribute("data-input-modality") === "pointer" ? "keyboard" : "pointer"); }],
  "scroll-locked on body": [() => b.setAttribute("data-scroll-locked", "1"), () => b.removeAttribute("data-scroll-locked")], "lock-region on root": [() => root.setAttribute("data-modal-lock-region", ""), () => root.removeAttribute("data-modal-lock-region")],
  "inline var on root": [() => root.style.setProperty("--ws5-x", "1px"), () => root.style.removeProperty("--ws5-x")], "class on html": [() => document.documentElement.classList.add("ws5x"), () => document.documentElement.classList.remove("ws5x")],
  "plain div": [() => { ov = document.createElement("div"); ov.style.cssText = "position:fixed;left:0;top:0;width:9px;height:9px"; b.append(ov); }, () => ov.remove()] };
 for (const k in parts) { const on = [], off = []; for (let i = 0; i < 9; i++) for (const [f, to] of [[parts[k][0], on], [parts[k][1], off]]) { force(); await new Promise((r) => setTimeout(r, 60)); force(); const t = performance.now(); f(); force(); to.push(performance.now() - t); await new Promise((r) => setTimeout(r, 60)); } out[k] = [med(on).toFixed(1), med(off).toFixed(1)]; }
 return [document.querySelectorAll("*").length, out]; }"""
try:
    exec(setup)
    with sync_playwright() as pw:
        br = getattr(pw, E).launch(headless=True); ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page()
        for r in R.split(","):
            page.goto(base + r, wait_until="load"); page.wait_for_timeout(12000); n, o = page.evaluate(JS); print(E, r, n, "elements;", "; ".join(f"{k} {v[0]}/{v[1]} ms" for k, v in o.items()), flush=True)
        br.close()
finally:
    for p in reversed([psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive=True)] if srv.poll() is None else []):
        try: p.kill()
        except psutil.Error: pass
