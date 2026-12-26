"""A WebKitGTK window that loads one page and prints the memory of its web process. wk_host.py URL INIT_JSON OUT_PREFIX [--css FILE] [--secs 14]   (needs gi: Arch tree of nv_app.py)"""
import json, os, sys, glob
import gi; gi.require_version("Gtk", "3.0"); gi.require_version("WebKit2", "4.1")
from gi.repository import Gtk, WebKit2, GLib, Gdk
url, init, out = sys.argv[1:4]; css = open(sys.argv[sys.argv.index("--css") + 1]).read() if "--css" in sys.argv else ""; secs = int(sys.argv[sys.argv.index("--secs") + 1]) if "--secs" in sys.argv else 14; I = json.load(open(init))
js = "(() => { const v = %s; for (const k in v) localStorage.setItem(k, v[k]); document.documentElement.classList.add('tauri', 'render-linux'); addEventListener('DOMContentLoaded', () => { const c = %s; if (c) { const s = document.createElement('style'); s.textContent = c; document.head.append(s) } }) })()" % (json.dumps(I), json.dumps(css))
m = WebKit2.UserContentManager(); m.add_script(WebKit2.UserScript.new(js, WebKit2.UserContentInjectedFrames.TOP_FRAME, WebKit2.UserScriptInjectionTime.START, None, None))
v = WebKit2.WebView.new_with_user_content_manager(m); s = v.get_settings(); s.set_property("hardware-acceleration-policy", WebKit2.HardwareAccelerationPolicy.ALWAYS); s.set_property("enable-write-console-messages-to-stdout", "--console" in sys.argv)
if "--console" in sys.argv: m.add_script(WebKit2.UserScript.new("""setTimeout(() => { const out = []; for (const e of document.querySelectorAll('*')) for (const p of [null, '::before', '::after']) { const c = getComputedStyle(e, p); const r = e.getBoundingClientRect(); const why = []; if (c.filter !== 'none') why.push('filter ' + c.filter.slice(0, 80)); if (c.maskImage && c.maskImage !== 'none') why.push('mask ' + c.maskImage.slice(0, 60)); if (c.willChange !== 'auto') why.push('will-change ' + c.willChange); if (c.mixBlendMode !== 'normal') why.push('blend'); if (why.length && (!p || c.content !== 'none')) out.push(`${e.tagName}${p || ''} ${Math.round(r.width)}x${Math.round(r.height)} @${Math.round(r.x)},${Math.round(r.y)} [${(e.getAttribute('class') || '').slice(0, 90)}] ${e.dataset.slot || ''} ${why.join('; ')}`) } console.log('LAYERS ' + out.length + '\\n' + out.join('\\n')) }, 11000)""", WebKit2.UserContentInjectedFrames.TOP_FRAME, WebKit2.UserScriptInjectionTime.START, None, None))
w = Gtk.Window(); w.set_decorated(False); w.set_default_size(1920, 1080); w.add(v); w.show_all(); v.load_uri(url)
def mem():
    r = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if "WebKitWebProc" in open(d + "/comm").read(): r.append({l.split(":")[0]: int(l.split()[1]) >> 10 for l in open(d + "/smaps_rollup") if l.endswith("kB\n")})
        except OSError: pass
    return max((x.get("Anonymous", 0) for x in r), default=0)
def done():
    print("MEM", os.path.basename(out), mem(), "MB | title", v.get_title(), "| scale", v.get_scale_factor(), v.get_allocated_width(), v.get_allocated_height(), flush=True)
    def snap(_, r):
        try: v.get_snapshot_finish(r).write_to_png(out + ".png")
        except Exception as e: print("snapshot", e)
        GLib.timeout_add_seconds(4 if '--hold' in sys.argv else 0, Gtk.main_quit)
    v.get_snapshot(WebKit2.SnapshotRegion.VISIBLE, WebKit2.SnapshotOptions.NONE, None, snap); return False
GLib.timeout_add_seconds(secs, done); GLib.timeout_add_seconds(secs + 20, Gtk.main_quit); Gtk.main()
