import re
from pathlib import Path

from playwright.async_api import async_playwright
from studio_test_kit.auth import seed_init_script, ProviderSeed
from studio_test_kit.ui import open_chat


async def probe(p, out, engine, label):
    p.set_default_timeout(60000)
    chip = 'button[data-tour="chat-model-selector"]'
    main = p.locator(chip + ":not([data-side-chat] *):visible")
    side = p.locator("[data-side-chat] " + chip + ":visible")
    panel = p.locator("[data-composer-model-picker]:visible")
    await main.wait_for()
    print(label, engine, "primary ready", flush = True)
    await p.get_by_role("button", name = "Open side panel", exact = True).first.hover()
    await p.get_by_role("menuitem", name = re.compile("Side chat", re.I)).first.click()
    await side.wait_for()
    print(label, engine, "side ready", flush = True)
    await p.evaluate("""() => {
       window.tracePicker = [];
       const report = () => {
          const open = [...document.querySelectorAll('button[data-tour="chat-model-selector"][aria-expanded=true]')].map(b => b.closest('[data-side-chat]')?'side':'main').sort().join('+');
          if (window.tracePicker.at(-1) !== open) window.tracePicker.push(open);
       };
       new MutationObserver(report).observe(document.body, {subtree:true, attributes:true,attributeFilter:['aria-expanded'],childList:true});
       report();
    }""")
    facts = {}
    for name, button in [("main", main), ("side", side)]:
        await p.evaluate("window.tracePicker = ['']")
        await button.click()
        await p.mouse.move(5, 5)
        await p.wait_for_timeout(1000)
        trace = await p.evaluate("window.tracePicker.slice(1)")
        facts[name] = dict(trace = trace, visible = await panel.count())
        print(label, engine, name, facts[name], flush = True)
        if name == "main":
            await p.screenshot(path = out / f"{engine}.png")
        if label == "AFTER":
            assert trace == [name] and await panel.count() == 1, facts
            await p.evaluate("""() => {
                const key = 'unsloth_chat_external_providers';
                localStorage.setItem(key, JSON.stringify([{id:"demo", name:"Local demo",providerType:"custom",baseUrl:"http://127.0.0.1:1234/v1",models:["Picker Demo"]}]));
                window.dispatchEvent(new StorageEvent('storage',{key}));
            }""")
            await panel.get_by_role("tab", name = "Connected models").click()
            print("Connected", (await panel.inner_text())[:220], flush = True)
            row = panel.locator("[data-model-picker-option]").filter(has_text = "Picker Demo").first
            await row.wait_for(timeout = 30000)
            if name == "side":
                await row.click()
                await p.wait_for_function(
                    """() => [...document.querySelectorAll('[data-tour="chat-model-selector"]')].filter(b=>b.getClientRects().length && b.getAttribute('aria-label')?.includes('Picker Demo')).length===2""",
                    timeout = 30000,
                )
                facts["selection"] = "Picker Demo"
        await p.keyboard.press("Escape")
        if await panel.count():
            await p.keyboard.press("Escape")
        await panel.first.wait_for(state = "hidden")
    return facts


async def drive(
    session,
    out_dir: Path,
    label,
    engines = "chromium",
    **kwargs,
):
    init = seed_init_script(session, [])
    facts = {}
    for engine in engines.split(","):
        if engine == "chromium":
            async with open_chat(
                session.base_url,
                init_scripts = [init],
                viewport = (1360, 820),
                video_dir = out_dir / "video",
            ) as sp:
                try:
                    facts[engine] = await probe(sp.page, out_dir, engine, label)
                except Exception as exc:
                    print(str(exc)[:1000], flush = True)
                    await sp.page.screenshot(path = out_dir / "problem.png", timeout = 30000)
                    raise
        else:
            async with async_playwright() as pw:
                b = await (
                    pw.chromium.launch(channel = "msedge")
                    if engine == "edge"
                    else getattr(pw, engine).launch()
                )
                try:
                    p = await b.new_page(viewport = {"width": 1360, "height": 820})
                    await p.add_init_script(init)
                    await p.goto(session.base_url + "/chat", wait_until = "domcontentloaded")
                    facts[engine] = await probe(p, out_dir, engine, label)
                finally:
                    await b.close()
    return [out_dir / "chromium.png"], facts
