import re
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    shots, facts = [], {}
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        video_dir = out_dir / "hub",
        video_name = label,
    ) as sp:
        p = sp.page
        hits = []

        async def offline(route):
            hits.append(route.request.url.split("?")[0])
            await route.fulfill(
                status = 503,
                json = {"error": "Server unavailable"},
                headers = {"Access-Control-Allow-Origin": "*"},
            )

        await p.route(re.compile("https://[^/]+/api/(models|datasets)"), offline)
        await p.locator('button[data-tour="chat-model-selector"]').first.wait_for()
        await p.evaluate(
            "history.pushState({},'', '/hub');dispatchEvent(new PopStateEvent('popstate'))"
        )
        await p.locator('[data-tour="hub-catalog"]').first.wait_for()
        toast = p.locator("[data-sonner-toast]").filter(has_text = "Can't reach Hugging Face").first
        await toast.wait_for(timeout = 20000)
        await toast.hover()
        await p.wait_for_timeout(550)
        text = await toast.inner_text()
        print(label, text, len(hits), flush = True)
        assert hits and "Retry" in text and "Server unavailable" in text
        facts["error"] = text
        shots.append(out_dir / f"{label}_offline.png")
        await toast.screenshot(path = shots[-1], animations = "disabled")
        n = len(hits)
        await toast.get_by_text("Retry", exact = True).click()
        retry = p.locator("[data-sonner-toast]").filter(has_text = "Retrying…").first
        await retry.wait_for()
        await retry.hover()
        await p.wait_for_timeout(900)
        facts["retry"] = await retry.inner_text()
        facts["retried"] = len(hits) > n
        assert facts["retried"] and "Reaching Hugging Face" in facts["retry"]
        shots.append(out_dir / f"{label}_retry.png")
        await retry.screenshot(path = shots[-1], animations = "disabled")
        await p.evaluate(
            "history.pushState({},'', '/chat');dispatchEvent(new PopStateEvent('popstate'))"
        )
        await p.locator(".aui-composer-input").first.wait_for()
        facts["back"] = await p.locator(".aui-composer-input").first.is_visible()
    return shots, facts
