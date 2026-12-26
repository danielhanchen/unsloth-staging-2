"""The Appearance > Rendering card as the Linux Desktop app shows it with an NVIDIA driver, base vs head. nv_row.py BASE HEAD OUT"""
import json, os, sys
from pathlib import Path
W = Path(os.environ["WORKSPACE"]); sys.path[:0] = [str(W/"unsloth/tests/studio"), str(W)]
import _area_matrix as am
from playwright.sync_api import sync_playwright
base, head, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
STUB = r"""(() => {
  Object.defineProperty(navigator, 'platform', { get: () => 'Linux x86_64' });
  let release = true; window.__calls = [];
  const gpu = { setting: 'auto', configurable: true, restartRequired: false, fallbackActive: false, envOverride: null, oldWebkitWarning: null, oldDriverWarning: null, cpuPainting: false, legacyCompositor: false, compositingOff: false };
  const nv = () => ({ release, available: true, restartRequired: !release });
  window.__TAURI_INTERNALS__ = { metadata: { currentWindow: { label: 'main' }, currentWebview: { label: 'main' } }, transformCallback: () => 1, unregisterCallback: () => {},
    invoke: async (cmd, args) => { window.__calls.push([cmd, args]);
      if (cmd === 'desktop_preflight') return { disposition: 'owned_ready', reason: null, port: Number(location.port), can_auto_repair: false, managed_bin: null };
      if (cmd === 'desktop_update_policy') return { mode: 'none' };
      if (cmd === 'desktop_auth') return { access_token: localStorage.getItem('unsloth_auth_token'), refresh_token: 'r', must_change_password: false };
      if (cmd === 'check_health' || cmd === 'has_initialized_app_window_layout' || cmd === 'take_native_layout_restored') return true;
      if (cmd === 'get_gpu_rendering' || cmd === 'set_gpu_rendering') return gpu;
      if (cmd === 'get_nvidia_video_memory') return nv();
      if (cmd === 'set_nvidia_video_memory') { release = args.release; return nv(); }
      if (cmd.endsWith('scale_factor')) return 1; if (cmd.endsWith('is_resizable') || cmd.endsWith('is_focused')) return true; if (cmd.endsWith('is_maximized')) return false; if (cmd.endsWith('listen')) return 1; return null; } };
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener: () => {} };
})()"""
class Wrapped:
    def __init__(self, br): self.br = br
    def __getattr__(self, k): return getattr(self.br, k)
    def new_context(self, **k): c = self.br.new_context(**k, device_scale_factor=2); c.add_init_script(STUB); return c
FACTS = """() => { const s = [...document.querySelectorAll('[role=dialog] h3, [role=dialog] h2, [role=dialog] section')].map(e => e.innerText); const row = [...document.querySelectorAll('[role=dialog] *')].filter(e => e.children.length === 0 && /Release unused VRAM/.test(e.textContent)); const sw = row[0]?.closest('div[class*=flex]')?.parentElement; return { tauri: '__TAURI_INTERNALS__' in window, row: row.length, switches: [...document.querySelectorAll('[role=dialog] [role=switch]')].length, text: document.querySelector('[role=dialog]')?.innerText.includes('Release unused VRAM') } }"""
res = {}
with sync_playwright() as p:
    br = p.chromium.launch(headless=True)
    for name, d in (("base", base), ("head", head)):
        srv, url = am.serve_app(Path(d)); pg = am.Page(Wrapped(br), url, 2, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.wait_for_timeout(2500)
        page.keyboard.press("Control+Comma"); page.wait_for_selector("[role=dialog]", timeout=15000); page.get_by_role("dialog").get_by_text("Appearance", exact=True).first.click(); page.wait_for_timeout(1500)
        page.screenshot(path=out/f"{name}_dbg.png"); t = page.get_by_role("dialog").get_by_text("Rendering", exact=True).first; t.scroll_into_view_if_needed(); page.wait_for_timeout(800); page.screenshot(path=out/f"{name}_on.png"); f = {"on": page.evaluate(FACTS)}
        if name == "head":
            sw = page.locator("[role=dialog] [role=switch]").filter(has_not_text="zzz"); row = page.locator("[role=dialog]").get_by_text("Release unused VRAM").locator("xpath=ancestor::*[.//*[@role='switch']][1]"); s = row.get_by_role("switch").first; f["checked"] = s.get_attribute("aria-checked"); s.click(); page.wait_for_timeout(700); page.screenshot(path=out/f"{name}_off.png"); f["checked_after"] = s.get_attribute("aria-checked"); f["restart_note"] = page.get_by_role("dialog").get_by_role("button", name="Restart").count(); s.click(); page.wait_for_timeout(500); f["again"] = s.get_attribute("aria-checked"); f["calls"] = [c for c in page.evaluate("window.__calls") if "nvidia" in c[0]]
        f["errors"] = pg.errors[:5]; res[name] = f; print(name, json.dumps(f)); pg.close(); srv.shutdown()
    br.close()
(out/"facts.json").write_text(json.dumps(res, indent=1))
