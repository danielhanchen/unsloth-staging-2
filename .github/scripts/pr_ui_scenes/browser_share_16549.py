from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    init = seed_init_script(session, [])
    async with open_chat(
        session.base_url, init_scripts = [init], viewport = (1440, 900), headless = True
    ) as sp:
        page = sp.page

        async def respond(route):
            url = route.request.post_data_json["url"]
            await route.fulfill(
                headers = {"X-Unsloth-Browser-Kind": "html"},
                json = {
                    "url": url,
                    "base": url,
                    "refresh": None,
                    "html": "<title>Project notes</title><h1>Project notes</h1>",
                },
            )

        await page.route("**/api/browser/fetch", respond)
        await page.goto(session.base_url + "/chat", wait_until = "domcontentloaded")
        await page.get_by_role("button", name = "New tab", exact = True).first.click()
        panel = page.get_by_role("region", name = "Browser", exact = True)
        address = panel.get_by_role("textbox", name = "Search or enter a URL")
        await address.fill("https://notes.example/")
        await address.press("Enter")
        tab = panel.locator('[data-tab-id][aria-selected="true"]').filter(has_text = "Project notes")
        await tab.click(button = "right")
        menu = page.get_by_role("menu").last
        await menu.wait_for()
        share = menu.get_by_text("Share tab with this chat", exact = True)
        shot = out_dir / (label.lower() + "_menu.png")
        await menu.screenshot(path = shot, animations = "disabled")
        count = await share.count()
        if count:
            await share.click()
            await menu.wait_for(state = "hidden")
            try:
                await page.get_by_role("button", name = "Stop sharing tab", exact = True).wait_for(
                    timeout = 8000
                )
                await page.get_by_text("Shared with Unsloth: Project notes", exact = True).wait_for(
                    timeout = 5000
                )
            finally:
                await page.screenshot(path = out_dir / "shared.png")
        return [shot], {"share_action": count}
