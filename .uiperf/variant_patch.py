"""Test build only: the page adds the CSS found under localStorage 'ws5_css', so one build can switch parts off. variant_patch.py DIST"""
import sys; from pathlib import Path
p = Path(sys.argv[1]) / "theme-boot.js"; s = p.read_text(encoding="utf-8")
p.write_text(s + """
;(function () { try {
  var c = localStorage.getItem("ws5_css"); if (!c) { localStorage.setItem("ws5_seen", "no css set"); return; }
  var how = "sheet"; try { var a = new CSSStyleSheet(); a.replaceSync(c); document.adoptedStyleSheets = [a]; } catch (e) { how = "tag: " + e; var t = document.createElement("style"); t.textContent = c; document.documentElement.appendChild(t); }
  setInterval(function () { try {
    if (how === "sheet" && document.adoptedStyleSheets.indexOf(a) < 0) document.adoptedStyleSheets = [a].concat(Array.from(document.adoptedStyleSheets));
    var n = 0, m = 0, k = document.querySelector("[data-composer-announcement]"); document.querySelectorAll("*").forEach(function (e) { var s = getComputedStyle(e); if ((s.backdropFilter || s.webkitBackdropFilter || "none") !== "none") n++; if (k && k.contains(e) && (s.maskImage || s.webkitMaskImage || "none") !== "none") m++; });
    localStorage.setItem("ws5_seen", how + ", live background blurs " + n + ", masks on the card " + m + ", card " + !!k);
  } catch (e) { localStorage.setItem("ws5_seen", "error " + e); } }, 6000);
} catch (e) { try { localStorage.setItem("ws5_seen", "failed " + e); } catch (f) {} } })();
""", encoding="utf-8"); print("patched", p)
