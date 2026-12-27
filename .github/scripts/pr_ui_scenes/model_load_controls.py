"""Exercise Studio's picker while holding only the model request open."""

import asyncio
from urllib.parse import urlsplit
from playwright.async_api import async_playwright
from studio_test_kit.auth import seed_init_script

REPO = "unsloth/Qwen3-0.6B-GGUF"
VARIANT = dict(
    filename = "Qwen3-0.6B-Q4_K_M.gguf",
    quant = "Q4_K_M",
    size_bytes = 450000000,
    downloaded = True,
    cache_path = "/hf/Qwen3-0.6B-Q4_K_M.gguf",
)
INFO = dict(
    repo_id = REPO,
    variants = [VARIANT],
    has_vision = False,
    default_variant = "Q4_K_M",
    dependencies_resolved = True,
)
LOAD = dict(
    model_path = REPO,
    model = REPO,
    is_gguf = True,
    is_lora = False,
    is_vision = False,
    gguf_variant = "Q4_K_M",
    status = "loaded",
    max_seq_length = 2048,
)
MEASURE = """t => {
  const c=t.querySelector('[data-cancel]'), x=t.querySelector('[data-close-button]');
  const mid=e=>e.getBoundingClientRect().top+e.getBoundingClientRect().height/2;
  return {name:x.getAttribute('aria-label'), title:x.title,
    cancelBorder:getComputedStyle(c).borderTopWidth, edge:getComputedStyle(t).borderTopColor,
    delta:Math.round(mid(x)-mid(c)), gap:Math.round(x.getBoundingClientRect().left-c.getBoundingClientRect().right),
    cancelColor:getComputedStyle(c).color}
}"""


async def exercise(browser, session, out, label, action):
    ctx = await browser.new_context(viewport = {"width": 1280, "height": 820}, locale = "en-US")
    await ctx.add_init_script(seed_init_script(session, [], False, {"unsloth_locale": "en"}))
    page = await ctx.new_page()
    page.set_default_timeout(12500)
    pending = []
    cancels = []

    async def route(req):
        path = urlsplit(req.request.url).path
        if path == "/api/hub/cached-gguf":
            return await req.fulfill(
                json = {
                    "cached": [
                        dict(
                            repo_id = REPO,
                            load_id = REPO,
                            model_format = "gguf",
                            size_bytes = 450000000,
                            cache_path = "/hf/qwen",
                            last_modified = 1760000000,
                            pipeline_tag = "text-generation",
                        )
                    ],
                    "scan_confirmed": True,
                }
            )
        if path in ("/api/hub/gguf-variants", "/api/models/gguf-variants"):
            return await req.fulfill(
                json = {"results": [INFO]} if req.request.method == "POST" else INFO
            )
        if path == "/api/inference/validate":
            return await req.fulfill(json = dict(LOAD, valid = True))
        if path == "/api/inference/load":
            pending.append(req)
            return
        if path == "/api/inference/unload":
            cancels.append(req.request.post_data_json.get("cancel_load_request_id"))
            return await req.fulfill(json = {"status": "unloaded"})
        if path == "/api/inference/load-progress":
            return await req.fulfill(json = {})
        await req.continue_()

    await page.route("**/api/**", route)
    shots = []
    try:
        await page.goto(session.base_url + "/chat", wait_until = "domcontentloaded")
        await page.locator('[data-tour="chat-model-selector"]').first.click()
        await page.get_by_role("tab", name = "On Device").first.click()
        menu = page.get_by_role("tab", name = "On Device").first
        await page.get_by_text("Qwen3-0.6B-GGUF", exact = True).first.click()
        await page.wait_for_timeout(600)
        if not pending and await menu.is_visible():
            await page.get_by_text("Q4_K_M", exact = False).first.click()
        toast = page.locator(".chat-model-load-toast:has([data-cancel])").first
        await toast.wait_for()
        for _ in range(60):
            if pending:
                break
            await page.wait_for_timeout(150)
        assert len(pending) == 1 and pending[0].request.post_data_json["model_path"] == REPO
        await page.mouse.move(5, 5)
        await page.wait_for_timeout(450)
        data = await toast.evaluate(MEASURE)
        print(label, action, data, flush = True)
        if action == "hide":
            for theme in ("light", "dark"):
                await page.evaluate(
                    "x=>document.documentElement.classList.toggle('dark',x)", theme == "dark"
                )
                await page.wait_for_timeout(350)
                rect = await toast.bounding_box()
                clip = {
                    "x": max(0, rect["x"] - 14),
                    "y": max(0, rect["y"] - 14),
                    "width": rect["width"] + 28,
                    "height": rect["height"] + 28,
                }
                path = out / f"{label}_{theme}.png"
                await page.screenshot(path = path, clip = clip, animations = "disabled")
                shots.append(path)
            await toast.locator("[data-cancel]").hover()
            await page.wait_for_timeout(300)
            data["hover"] = await toast.evaluate(MEASURE)
            await toast.locator("[data-close-button]").click()
            await toast.wait_for(state = "detached")
            assert not cancels
            data["hide_unloads"] = len(cancels)
        if action == "cancel":
            await page.set_viewport_size({"width": 390, "height": 800})
            await page.wait_for_timeout(450)
            data["phone"] = await toast.evaluate(MEASURE)
            await toast.locator("[data-cancel]").click()
            await page.get_by_text("Stopping model load", exact = True).first.wait_for()
            assert cancels == [pending[0].request.post_data_json["load_request_id"]]
            data["cancel_unloads"] = len(cancels)
        if action == "finish":
            await page.evaluate("""() => {localStorage.setItem("unsloth_locale","de");
              dispatchEvent(new StorageEvent("storage",{key:"unsloth_locale",newValue:"de"}))}""")
            await page.locator('html[lang^="de"]').wait_for(state = "attached")
            data["translated"] = await toast.locator("[data-close-button]").get_attribute(
                "aria-label"
            )
            await pending.pop().fulfill(json = LOAD)
            finished = (
                page.locator("[data-sonner-toast][data-type=success]")
                .filter(has_text = "loaded")
                .first
            )
            await finished.wait_for()
            data["restored"] = await finished.locator("[data-close-button]").get_attribute(
                "aria-label"
            )
            assert (
                data["restored"] == "Close toast"
                and not await finished.locator("[data-cancel]").count()
            )
        if label == "AFTER":
            assert data["name"] == data["title"] == "Hide" and data["cancelBorder"] == "1px"
            assert abs(data["delta"]) <= 3 and data["gap"] > 0
            if action == "finish":
                assert data["translated"] == "Ausblenden"
        return shots, data
    except Exception:
        print("UI:", (await page.locator("body").inner_text())[-850:], flush = True)
        await page.screenshot(path = out / f"debug-{label}.png")
        raise
    finally:
        for req in pending:
            await req.abort()
        await ctx.close()


async def drive(
    session,
    out_dir,
    label,
    browser = "chromium",
    **kw,
):
    out_dir.mkdir(exist_ok = True, parents = True)
    shots, facts = [], {}
    async with async_playwright() as pw:
        b = (
            await pw.chromium.launch(channel = "msedge", headless = True)
            if browser == "msedge"
            else await getattr(pw, browser).launch(headless = True)
        )
        try:
            for action in ("hide", "cancel", "finish"):
                images, facts[action] = await exercise(b, session, out_dir, label, action)
                print(label, browser, action, "passed", flush = True)
                shots.extend(images)
        finally:
            await b.close()
    return shots, facts
