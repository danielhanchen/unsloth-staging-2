from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat
from .motion_24757 import drive as check_appearance


async def drive(session, out_dir, label, **kwargs):
    shots, facts = await check_appearance(session, out_dir, label)
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        video_dir = out_dir / "keys",
        video_name = label,
    ) as sp:
        p = sp.page
        picker = p.locator('button[data-tour="chat-model-selector"]').first
        await picker.wait_for(state = "visible")
        for name in ("shortcuts", "palette"):
            for i in range(3):
                if name == "shortcuts":
                    await p.get_by_role("button", name = "Settings", exact = True).click()
                    await p.get_by_test_id("settings-tab-keyboard-shortcuts").click()
                    panel = p.locator("[role=dialog]:visible").first
                    await panel.locator(
                        '[data-settings-panel-ready="keyboard-shortcuts"]'
                    ).wait_for(state = "attached")
                    target = panel.locator("input:visible").first
                else:
                    await p.keyboard.press("Control+p")
                    target = p.locator("input[cmdk-input]:visible").first
                    panel = p.locator("[cmdk-root]:visible").first
                    await target.wait_for(state = "visible")
                    await p.wait_for_timeout(550)
                await target.fill("chat", timeout = 9000)
                await p.wait_for_timeout(550)
                value = await panel.inner_text()
                assert "New chat" in value and await target.input_value() == "chat", value[:400]
                assert await target.evaluate("e=>e===document.activeElement")
                rows = [line.strip() for line in value.splitlines() if line.strip()]
                print(label, name, i, rows, flush = True)
                facts.setdefault(name, []).append(rows)
                if i == 2:
                    shots.append(out_dir / f"{label}_{name}.png")
                    await panel.screenshot(path = shots[-1], animations = "disabled")
                await p.keyboard.press("Escape")
                await panel.wait_for(state = "hidden", timeout = 5000)
                await picker.click(trial = True)
    return shots, facts
