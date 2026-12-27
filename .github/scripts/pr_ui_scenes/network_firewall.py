from urllib.error import HTTPError

from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat
from ._common import api_get


async def drive(session, out_dir, label, **kwargs):
    after = label.upper() == "AFTER"
    path = "/api/settings/network-firewall"
    try:
        stored = api_get(session, path)
    except HTTPError as exc:
        assert not after and exc.code == 404, exc.code
        stored = {}
    assert bool(stored) == after
    shot = out_dir / "network.png"
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1440, 1080),
        video_dir = out_dir,
        video_name = "settings",
    ) as sp:
        page = sp.page
        page.set_default_timeout(120000)
        await page.get_by_role("button", name = "Settings", exact = True).click(timeout = 60000)
        dialog = page.get_by_role("dialog")
        await dialog.get_by_test_id("settings-tab-sandbox").click()
        trusted = dialog.get_by_role("heading", name = "Trusted folders", exact = True)
        await trusted.wait_for(timeout = 120000)
        network = dialog.locator('section[data-settings-label="Network"]')
        if after:
            await network.wait_for()
            for mode in ("Open", "Ask", "Allowed only"):
                await network.get_by_role("button", name = mode, exact = True).wait_for()
            ask = network.get_by_role("button", name = "Ask", exact = True)
            if stored["mode"] != "ask":
                async with page.expect_response(
                    lambda r: r.url.endswith(path) and r.request.method == "PUT"
                ) as reply:
                    await ask.click()
                assert (await reply.value).ok
            stored = api_get(session, path)
            assert stored["mode"] == "ask" and await ask.get_attribute("aria-pressed") == "true"
            assert "pypi.org" in await network.get_by_label("Allowed websites").input_value()
            await network.get_by_label("Blocked websites").wait_for()
        else:
            await dialog.get_by_role("heading", name = "This computer", exact = True).wait_for()
            assert not await network.count()
        await trusted.evaluate("h => h.scrollIntoView({block:'start', behavior:'instant'})")
        await page.mouse.move(5, 5)
        await page.evaluate("document.fonts.ready")
        await page.wait_for_timeout(400)
        await dialog.screenshot(path = str(shot), animations = "disabled")
        return [shot], {
            "network_sections": await network.count(),
            "mode": stored.get("mode"),
            "allowed": len(stored.get("allowed_sites", [])),
            "level": stored.get("level"),
        }
