import os, sys, subprocess, time, collections
from pathlib import Path
W=Path(sys.argv[1]); sys.path.insert(0,str(W/"tests/studio")); os.chdir(W)
import playwright_composer_settings as t; from playwright.sync_api import sync_playwright
port=int(sys.argv[2]); srv=t.start_vite(port); base=f"http://127.0.0.1:{port}"; t.wait_for_smoke_page(base+t.PAGE,t.ENTRY,proc=srv)
try:
    with sync_playwright() as pw:
        br=pw.chromium.launch(headless=True, **({'channel':os.environ['PW_CHANNEL']} if os.environ.get('PW_CHANNEL') else {})); reqs=set(); page=br.new_page(viewport={"width":1100,"height":850}); page.on("request",lambda r:reqs.add(r.url)); page.goto(base+t.PAGE); page.get_by_role("switch",name=t.en_string("composerSettings.draftPreview"),exact=True).wait_for(state="visible",timeout=60000)
        print("loads sonner:",[u for u in reqs if "sonner" in u][:3],"of",len(reqs),"files; index.css:",any("index.css" in u for u in reqs),flush=True)
        LOG="""()=>{window.__f=[];const n=e=>{const t=e.target;return t===document||t===window?'page':(t.tagName+'.'+(t.getAttribute?.('aria-label')||t.getAttribute?.('role')||''))};for(const k of ['focusin','focusout','keydown','input'])document.addEventListener(k,e=>window.__f.push([Math.round(performance.now()),k+(e.key?':'+e.key:''),n(e)]),true);for(const k of ['blur','focus'])window.addEventListener(k,e=>{if(e.target===window)window.__f.push([Math.round(performance.now()),'window '+k,''])});document.addEventListener('visibilitychange',()=>window.__f.push([Math.round(performance.now()),'visibility '+document.visibilityState,'']))}"""
        SETTLE=os.environ.get('SETTLE')=='1'; bad=0; N=int(sys.argv[3]) if len(sys.argv)>3 else 40
        for r in range(N):
            page.reload(); ed=page.get_by_role("textbox",name="Message",exact=True); sel=page.get_by_role("combobox").first; sel.wait_for(); page.evaluate(LOG); sel.click(); page.get_by_role("option",name="Enter",exact=True).click(); SETTLE and t.expect(sel).to_be_focused(); ed.fill("Line one"); ed.press("End"); ed.press("Shift+Enter"); ed.type("Line two"); page.wait_for_timeout(400); v=ed.input_value(); f=page.evaluate("()=>window.__f"); t0=next((a for a,b,c in f if b=="focusin" and "Send" in c),f[0][0] if f else 0)
            if v!="Line one\nLine two": bad+=1; print("LOST",r,repr(v),[(a-t0,b,c) for a,b,c in f],flush=True)
            elif r<2: print("whole",r,[(a-t0,b,c) for a,b,c in f],flush=True)
        print("lost",bad,"of",N,flush=True)
        br.close()
finally: t.stop_process(srv)
