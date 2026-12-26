"""Inside the sandbox: one start of the released desktop app in one look; marks launch / settings / closed for the reader outside.
nv_app_inner.py APPDIR NAME LOOK GPU [--seed]   LOOK glass|solid with a wallpaper, nglass|nsolid without; GPU auto|off|all (all = NVIDIA's give-memory-back rule for every program, not only WebKitWebProcess); also nocard (the side panel card dismissed), norule (Release unused VRAM off), nocard-norule"""
import glob, json, os, re, shutil, signal, sqlite3, subprocess, sys, time
import psutil
from PIL import Image
from Xlib import X, XK, display
from Xlib.ext import xtest
APP, NAME, LOOK, GPU = sys.argv[1:5]; SEED = "--seed" in sys.argv; H = os.environ["HOME"]; OUT = os.environ["OUT"]
DATA = f"{H}/.local/share/ai.unsloth.studio"; CFG = f"{H}/.config/ai.unsloth.studio"; LS = f"{DATA}/localstorage/tauri_localhost_0.localstorage"; BASE = f"{H}/base_state"; ROOT = f"{APP}/squashfs-root"
W, HH = 1920, 1080
if not os.environ.pop("KEEP_MESA", ""): os.environ.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
mat = lambda m: json.dumps({"state": {"material": m, "style": "liquid-3d" if m == "solid" else m, "menus": True, "lens": "off", "scope": "all"}, "version": 0})
def write_ls(d):
    c = sqlite3.connect(LS)
    for k, v in d.items(): c.execute("insert or replace into ItemTable(key,value) values(?,?)", (k, sqlite3.Binary(v.encode("utf-16-le"))))
    c.commit(); c.execute("pragma wal_checkpoint(truncate)"); c.close()
def read_ls():
    c = sqlite3.connect(LS); r = {k: bytes(v).decode("utf-16-le") for k, v in c.execute("select key, value from ItemTable")}; c.close(); return r
def reqs(t0):
    fs = [f for f in glob.glob(f"{H}/.unsloth/studio/logs/server/*.log") if os.path.getmtime(f) >= t0]
    return re.findall(r'"method": "(\w+)", "path": "([^"]+)"', open(max(fs, key=os.path.getmtime), errors="replace").read()) if fs else []
def shot(d, n):
    r = d.screen().root; g = r.get_geometry(); im = Image.frombytes("RGB", (g.width, g.height), r.get_image(0, 0, g.width, g.height, X.ZPixmap, 0xffffffff).data, "raw", "BGRX"); im.resize((g.width // 2, g.height // 2)).save(f"{OUT}/{NAME}_{n}.jpg", quality=80)
def mark(n):
    ws = [p.pid for p in psutil.process_iter(["name"]) if "WebKitWebProc" in (p.info["name"] or "")]
    for w in ws:
        m = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open(f"/proc/{w}/smaps_rollup") if l.endswith("kB\n")}; print(NAME, n, "web process MB", {k: m.get(k) for k in ("Rss", "Pss_Anon", "Pss_Shmem", "Anonymous")}, flush=True)
    open(f"{OUT}/{NAME}.{n}.mark", "w").write(json.dumps(ws)); e = time.time() + 60
    while not os.path.exists(f"{OUT}/{NAME}.{n}.ack") and time.time() < e: time.sleep(.2)
NOBF = "-webkit-backdrop-filter: none !important; backdrop-filter: none !important"
VARIANTS = {  # GPU name + '+x': parts switched off in a build with variant_patch.py
    "x": "[data-composer-announcement] button { %s }" % NOBF, "mask": "[data-composer-announcement] * { -webkit-mask: none !important; mask: none !important }", "shadow": "[data-composer-announcement] * { box-shadow: none !important }",
    "anim": "[data-composer-announcement] { animation: none !important }", "noblur": "* { %s }" % NOBF, "drop": "[role=status][aria-hidden=true] > div { %s }" % NOBF, "tiles": "[data-image-id] button { %s }" % NOBF,
    "art": "[data-composer-announcement] button > span[aria-hidden=true] { display: none !important }", "hide": "[data-composer-announcement] { visibility: hidden !important }", "flat": "[data-composer-announcement] * { overflow: visible !important; border-radius: 0 !important }", "gone": "[data-composer-announcement] { display: none !important }"}
CSS = " ".join(VARIANTS[v] for v in GPU.split("+")[1:])
os.makedirs(CFG, exist_ok=True); g = f"{CFG}/gpu-rendering-v1"
if GPU == "off": open(g, "w").write("off\n")
elif os.path.exists(g): os.remove(g)
shutil.rmtree(f"{H}/.nv/nvidia-application-profiles-rc.d", ignore_errors=True)
rv = f"{CFG}/release-video-memory-v1"; os.path.exists(rv) and os.remove(rv)
if "norule" in GPU: open(rv, "w").write("off\n")
json.dump({"main": {"width": W * 2, "height": HH * 2, "x": 0, "y": 0, "prev_x": 0, "prev_y": 0, "maximized": False, "visible": True, "decorated": False, "fullscreen": False}}, open(f"{CFG}/.window-state.json", "w")); open(f"{CFG}/app-layout-initialized-v1", "w").write("initialized\n")
DB = f"{H}/.unsloth/studio/studio.db"; PIC = f"{H}/.unsloth/studio/appearance/chat-background"
if not SEED:
    m = "solid" if LOOK.endswith("solid") else "liquid-3d"; shutil.rmtree(DATA, ignore_errors=True); shutil.copytree(BASE, DATA); shutil.rmtree(f"{DATA}/databases", ignore_errors=True); write_ls({"unsloth_window_material": mat(m), "theme": "light", "palette": "default", "ws5_css": CSS, **({k: "true" for k in ("unsloth_side_panel_intro_dismissed:", "unsloth_side_panel_intro_dismissed:unsloth", "unsloth_side_panel_intro_dismissed:owner")} if "nocard" in GPU else {})})
    [os.path.exists(DB + x) and os.remove(DB + x) for x in ("-wal", "-shm")]; shutil.copy(f"{H}/base_studio.db", DB); c = sqlite3.connect(DB); now = "2026-12-25T00:00:00+00:00"  # the saved look on the server wins over the page's own
    c.execute("insert or replace into app_settings(key, value_json, updated_at) values('client_preferences', ?, ?)", (json.dumps({"material": {**json.loads(mat(m))["state"], "strength": {"light": 40, "dark": 15}}, "updatedAt": 1798232555668}), now))
    if LOOK[0] == "n": c.execute("delete from app_settings where key='chat_background'"); os.path.exists(PIC) and os.remove(PIC)
    else: shutil.copy(f"{H}/base_picture", PIC)
    c.commit(); c.close(); extra = f"{H}/.nv/nvidia-application-profiles-rc.d/every-program"
    if GPU == "all": os.makedirs(os.path.dirname(extra), exist_ok=True); open(extra, "w").write('{"rules": [{"pattern": [], "profile": ["GLVidHeapReuseRatio", 0]}]}')
shutil.which("openbox") and subprocess.Popen(["openbox"]); time.sleep(1); t0 = time.time(); env = dict(os.environ, APPIMAGE=f"{APP}/app.AppImage", APPDIR=ROOT, GDK_SCALE="2"); p = subprocess.Popen([f"{ROOT}/AppRun"], env=env, stdout=open(f"{OUT}/{NAME}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd=H)
def wait(what, s):
    e = time.time() + s
    while time.time() < e:
        if any(what in q for _, q in reqs(t0)): return True
        time.sleep(.3)
    return False
up = wait("client-preferences", 120); rows = wait("sidebar/rows", 30); print(NAME, "backend", up, "rows", rows, f"{time.time()-t0:.0f}s", flush=True); d = display.Display()
if SEED:
    time.sleep(12); k = read_ls().get("unsloth_auth_token", "").strip('"'); os.chdir(OUT); os.makedirs("out", exist_ok=True); subprocess.run([sys.executable, os.environ["SEEDPY"], k], timeout=300)
    import io, random, urllib.request
    im = Image.new("RGB", (1600, 1000)); px = im.load(); random.seed(1)
    for x in range(1600):
        for y in range(1000): px[x, y] = (59 + x * 100 // 1600, 111 + y * 90 // 1000, 216 - x * 140 // 1600)
    from PIL import ImageDraw
    dr = ImageDraw.Draw(im); [dr.ellipse([x - r, y - r, x + r, y + r], fill=tuple(random.randrange(256) for _ in "rgb")) for x, y, r in ((random.randrange(1600), random.randrange(1000), random.randrange(10, 70)) for _ in range(400))]
    f = io.BytesIO(); im.save(f, "PNG")
    for m, path, body, ct in (("PUT", "/api/settings/chat-background/image", f.getvalue(), "image/png"), ("PUT", "/api/settings/chat-background", json.dumps({"adjustments": {"scope": "all", "conversation": 100, "blur": 20}}).encode(), "application/json")):
        try: print(path, urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8888" + path, method=m, data=body, headers={"Authorization": f"Bearer {k}", "Content-Type": ct}), timeout=60).read()[:200])
        except Exception as e: print(path, "FAILED", e, getattr(e, "read", lambda: b"")()[:300])
    if os.environ.get("IMAGES_AT"):
        V = f"{H}/.unsloth/studio/unsloth_studio"; B = glob.glob(f"{V}/lib/python3*/site-packages/studio/backend")[0]
        code = "import time; from PIL import Image; from core.inference import image_gallery\nfor i in range(60):\n    im = Image.linear_gradient('L').resize((512, 512)); im = Image.merge('RGB', (im.rotate(90 * (i % 4)), im, Image.new('L', im.size, i * 4 % 256))); image_gallery.save(im, {'prompt': f'picture {i}', 'width': 512, 'height': 512, 'seed': i, 'steps': 8, 'guidance': 1.0, 'created_at': time.time(), 'model': 'test/model'})\nprint('pictures saved')"
        r = subprocess.run([f"{V}/bin/python", "-c", code], env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(B)) + ":" + B, UNSLOTH_STUDIO_HOME=f"{H}/.unsloth/studio"), capture_output=True, text=True, timeout=200); print("images", r.returncode, (r.stdout + r.stderr)[-400:], flush=True)
    time.sleep(3); shot(d, "seed"); os.killpg(p.pid, signal.SIGTERM); time.sleep(5); shutil.rmtree(BASE, ignore_errors=True); shutil.copytree(DATA, BASE); c = sqlite3.connect(DB); c.execute("pragma wal_checkpoint(truncate)"); c.close(); shutil.copy(DB, f"{H}/base_studio.db"); shutil.copy(PIC, f"{H}/base_picture"); sys.exit(0)
def key(*names):
    cs = [d.keysym_to_keycode(XK.string_to_keysym(n)) for n in names]
    for c in cs: xtest.fake_input(d, X.KeyPress, c); d.sync(); time.sleep(.05)
    for c in cs[::-1]: xtest.fake_input(d, X.KeyRelease, c); d.sync(); time.sleep(.05)
def big():
    best = None
    for w in d.screen().root.query_tree().children:
        g = w.get_geometry(); a = w.get_attributes()
        if a.map_state == X.IsViewable and (best is None or g.width * g.height > best[1]): best = (w, g.width * g.height, g.width, g.height)
    return best
def tell(w, kind, *data):
    from Xlib.protocol import event
    root = d.screen().root; root.send_event(event.ClientMessage(window=w, client_type=d.intern_atom(kind), data=(32, (list(data) + [0] * 5)[:5])), event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask); d.sync()
time.sleep(8); cl = d.screen().root.get_full_property(d.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType); client = None
if cl and len(cl.value):
    client = max((d.create_resource_object("window", x) for x in cl.value), key=lambda w: w.get_geometry().width * w.get_geometry().height); tell(client, "_NET_WM_STATE", 1, d.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT"), d.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ"), 1); time.sleep(1); tell(client, "_NET_ACTIVE_WINDOW", 1, X.CurrentTime, 0)
time.sleep(8); b = big(); print(NAME, "window", b and b[2:], flush=True)
xtest.fake_input(d, X.MotionNotify, x=W, y=60); d.sync(); (client or b[0]).set_input_focus(X.RevertToParent, X.CurrentTime); d.sync(); time.sleep(1); shot(d, "launch"); mark("launch")
key("Control_L", "comma"); time.sleep(6); shot(d, "settings"); mark("settings"); key("Escape"); time.sleep(8); shot(d, "closed"); mark("closed")
if os.environ.get("IMAGES_AT"):  # the Images page, by its row in the sidebar (window pixels)
    ix, iy = map(int, os.environ["IMAGES_AT"].split(",")); xtest.fake_input(d, X.MotionNotify, x=ix, y=iy); d.sync(); time.sleep(.3); xtest.fake_input(d, X.ButtonPress, 1); xtest.fake_input(d, X.ButtonRelease, 1); d.sync(); time.sleep(1); xtest.fake_input(d, X.MotionNotify, x=W, y=60); d.sync(); time.sleep(11); shot(d, "images"); mark("images")
os.system(f"grep -ohE '(renderer|rendering|compositing|WebKitGTK|NVIDIA)[^\\n]{{0,200}}' {H}/.unsloth/studio/tauri.log | tail -6"); print("rule", os.path.exists(f"{H}/.nv/nvidia-application-profiles-rc.d/unsloth-studio"))
try: os.killpg(p.pid, signal.SIGTERM)
except OSError: pass
time.sleep(3)
try: print(NAME, 'switch:', read_ls().get('ws5_seen'), flush=True)
except Exception as e: print(NAME, 'switch: unreadable', e, flush=True)
