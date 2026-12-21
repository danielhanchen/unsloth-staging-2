from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    shots, facts = [], {}
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        video_dir = out_dir / "motion",
        video_name = label,
    ) as sp:
        p = sp.page
        p.on("pageerror", lambda e: print(label, "pageerror", str(e)[:240], flush = True))
        p.on(
            "console",
            lambda m: print(label, "console", m.text[:240], flush = True)
            if m.type == "error"
            else None,
        )
        p.on(
            "requestfailed",
            lambda r: print(
                label, r.resource_type, r.url.split("?")[0][:160], r.failure, flush = True
            )
            if r.resource_type in ("script", "stylesheet", "image")
            else None,
        )
        picker = p.locator('button[data-tour="chat-model-selector"]').first
        await picker.wait_for(state = "visible")
        for name in ("settings", "picker"):
            readings = []
            for i in range(3):
                if name == "settings":
                    await p.get_by_role("button", name = "Settings", exact = True).click()
                    panel = p.locator("[role=dialog]:visible").first
                    await panel.locator(
                        "[data-settings-panel-ready],[data-settings-panel-failed]"
                    ).first.wait_for(state = "attached")
                    assert not await panel.locator("[data-settings-panel-failed]").count(), (
                        label,
                        i,
                    )
                    content = await panel.locator(
                        '[data-testid^="settings-tab-"]'
                    ).all_text_contents()
                    assert "Appearance" in content, content
                    await panel.get_by_role("button", name = "Appearance", exact = True).click()
                    on = (
                        panel.get_by_text("Reduce motion", exact = True)
                        .locator("xpath=ancestor::*[.//button[@aria-pressed]][1]")
                        .get_by_role("button", name = "On", exact = True)
                    )
                    await on.click(timeout = 8000)
                    await p.locator("html.force-reduced-motion").wait_for(
                        state = "attached", timeout = 5000
                    )
                    assert await on.get_attribute("aria-pressed") == "true"
                    await on.evaluate("(el)=>el.scrollIntoView({block:'center'})")
                    preview = panel.locator('[role="radiogroup"] img[src*="sloth"]').first
                    await preview.wait_for(state = "visible", timeout = 8000)
                    await preview.evaluate(
                        "async el => {await el.decode(); if (!el.naturalWidth) throw Error('Missing greeting')}"
                    )
                else:
                    await picker.click()
                    panel = p.locator(
                        '[data-slot="popover-content"]:visible, [role="dialog"]:visible'
                    ).last
                    await panel.wait_for(state = "visible")
                    await panel.locator("input").first.wait_for(state = "visible")
                    content = await panel.locator("input").first.get_attribute("placeholder")
                    assert content, await panel.inner_text()
                await panel.get_by_text("Loading models", exact = True).wait_for(
                    state = "hidden", timeout = 15000
                )
                await p.wait_for_timeout(500)
                readings.append(content)
                if i == 2:
                    shots.append(out_dir / f"{label}_{name}.png")
                    await panel.screenshot(path = shots[-1], animations = "disabled")
                await p.keyboard.press("Escape")
                await panel.wait_for(state = "hidden", timeout = 5000)
                await picker.click(trial = True)
            assert readings[0] == readings[1] == readings[2]
            facts[name] = readings
        facts["body_duration"] = await p.evaluate(
            "getComputedStyle(document.body).transitionDuration"
        )
        assert facts["body_duration"] == "0s"
    return shots, facts
