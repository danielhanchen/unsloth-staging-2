"""Test build only: the page reports its own start times to a listener on this computer. desk_start_patch.py DIST"""
import sys
from pathlib import Path
d = Path(sys.argv[1]); p = d / "theme-boot.js"; s = p.read_text(encoding="utf-8")
p.write_text(s + """
;(function () { try {
  localStorage.setItem("unsloth_auth_token", "start-test"); localStorage.setItem("unsloth_chat_onboarding_done", "1"); localStorage.setItem("unsloth_onboarding_done", "1");
  try { performance.setResourceTimingBufferSize(5000); } catch (e) {}
  var m = { origin: performance.timeOrigin, script: performance.now() };
  var tick = function () { var r = document.getElementById("root"); if (!m.root && r && r.childElementCount) { m.root = performance.now(); requestAnimationFrame(function () { requestAnimationFrame(function () { m.shown = performance.now(); }); }); } if (!m.shown) setTimeout(tick, 4); }; tick();
  addEventListener("DOMContentLoaded", function () { m.dom = performance.now(); });
  setTimeout(function () {
    var f = performance.getEntriesByType("resource").filter(function (e) { return /\\.(js|css)($|\\?)/.test(e.name); }); m.files = f.length; m.early = f.filter(function (e) { return e.startTime < 150; }).length; m.loaded = Math.max.apply(null, f.filter(function (e) { return e.startTime < 150; }).map(function (e) { return e.responseEnd; }));
    var c = performance.getEntriesByName("first-contentful-paint")[0]; m.fcp = c ? c.startTime : null; m.text = (document.body.innerText || "").slice(0, 60); m.url = location.href; m.ua = navigator.userAgent.slice(-60);
    fetch("http://127.0.0.1:8899/start", { method: "POST", mode: "no-cors", body: JSON.stringify(m) });
  }, 9000);
} catch (e) {} })();
""", encoding="utf-8"); print("patched", p)
